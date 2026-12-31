"""Metal fast paths for the pinned KNP3 trainer. No changes to the bitstream."""
import json
from pathlib import Path
import torch
from trainer import models, psy, optimize

HERE = Path(__file__).resolve().parent
REFERENCE_MEASURE = psy.Opsin.measure
REFERENCE_BITS = models.LaplaceBits
REFERENCE_BLUR = psy._Blur.run
gpu = None


def blur(x, k):
    if x.device.type != "mps" or x.shape[0] != 1 or len(k) != 9 or x.dtype != torch.float32:
        return REFERENCE_BLUR(x, k)
    _, channels, h, w = x.shape
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    gpu.gaussian(x.contiguous(), k.contiguous(), out, w, h,
                 threads=[256*((w+31)//32), (h+7)//8, channels], group_size=[256, 1, 1])
    return out


class Moments(torch.autograd.Function):
    """Return [channel, mean/fourth, metric] sums per 32-pixel SIMD group."""
    @staticmethod
    def forward(ctx, x, ref, mean, var, b):
        n = x.numel() // 3
        groups = (n+31)//32
        partial = x.new_empty((3, groups, 2, 4))
        ctx.save_for_backward(x, ref, mean, var, b)
        gpu.reduce_maps(x, ref, mean, var, b, partial, n,
                        threads=[groups*32, 3], group_size=[32, 1])
        return partial.sum(1) / n

    @staticmethod
    def backward(ctx, grad):
        x, ref, mean, var, b = ctx.saved_tensors
        dx, db = torch.empty_like(x), torch.empty_like(b)
        n = x.numel() // 3
        gpu.backward_maps(x, ref, mean, var, b, (grad/n).contiguous(), dx, db, n, threads=3*n)
        return dx, None, None, None, db


class TileMoments(torch.autograd.Function):
    """Reduce four Gaussian features together. Save inputs only, recompute in reverse."""
    @staticmethod
    def forward(ctx, x, ref, mean, var, taps):
        h, w = x.shape[-2:]
        cols = (w + 31) // 32
        ctx.grid = dict(threads=[256 * cols, (h + 7) // 8, 3], group_size=[256, 1, 1])
        ctx.save_for_backward(x, ref, mean, var, taps)
        partial = x.new_empty((3, h * cols, 2, 4))
        gpu.tile_reduce(x, ref, mean, var, taps, partial, w, h, **ctx.grid)
        return partial.sum(1) / (h * w)

    @staticmethod
    def backward(ctx, grad):
        x, ref, mean, var, taps = ctx.saved_tensors
        h, w = x.shape[-2:]
        dx, db = torch.empty_like(x), x.new_empty((3, h, w, 4))
        gpu.tile_gradient(x, ref, mean, var, taps, (grad / (h * w)).contiguous(),
                          dx, db, w, h, **ctx.grid)
        gpu.tile_adjoint(x, ref, taps, db, dx, w, h, **ctx.grid)
        return dx, None, None, None, None


def tiled_measure(self, rgb, s2, xcn, xcn_peak=0.0):
    return measure(self, rgb, s2, xcn, xcn_peak, tiled=True)


def measure(self, rgb, s2, xcn, xcn_peak=0.0, *, tiled=False):
    if (rgb.device.type != "mps" or rgb.dtype != torch.float32 or not self.ref
            or rgb.shape[:2] != (1, 3) or len(self.taps) != 9):
        return REFERENCE_MEASURE(self, rgb, s2, xcn, xcn_peak)
    lin = self.linear(rgb)
    scales = []
    for s, (ref, mean, var) in enumerate(self.ref):
        if s:
            lin = self.halve(lin)
        x = self.xyb(lin).contiguous()
        ref, mean, var = ref.contiguous(), mean.contiguous(), var.contiguous()
        if tiled:
            scales.append(TileMoments.apply(x, ref, mean, var, self.taps.contiguous()))
        else:
            b = psy._Blur.apply(torch.cat((x, x*x, ref*x, (x-ref).square()), 1), self.taps)
            scales.append(Moments.apply(x, ref, mean, var, b))
    # One small reduction for all six scales; no per-scale scalar synchronisation.
    means, fourth = torch.stack(scales, 1).unbind(2)
    norms = fourth.clamp(min=1e-24).pow(0.25)
    weights = self.s2w[:, :len(scales)]
    return (s2 * (weights[:, :, 0] * means[..., :3] + weights[:, :, 1] * norms[..., :3]).sum()
            + (self.xcnw[:, :len(scales)] * (xcn * means[..., 3] + xcn_peak * norms[..., 3])).sum())


class Bits(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, mu, lb, lat, lo):
        y, mu, lb, lat = [x.contiguous() for x in (y, mu, lb, lat)]
        ctx.lo = float(lo)
        ctx.save_for_backward(y, mu, lb, lat)
        out = torch.empty_like(y)
        gpu.bits(y, mu, lb, out, ctx.lo, threads=y.numel())
        return out

    @staticmethod
    def backward(ctx, grad):
        y, mu, lb, lat = ctx.saved_tensors
        dm, dl, dt = (torch.empty_like(y) for _ in range(3))
        gpu.backward_bits(y, mu, lb, lat, grad.contiguous(), dm, dl, dt, ctx.lo, threads=y.numel())
        return None, dm, dl, dt, None


REFERENCE_EVALUATE = optimize.Rdoq.evaluate


def evaluate(self, p, values, f):
    if p >= 3 or values.device.type != 'mps' or self.st.cfg.arm_h1 != 8:
        return REFERENCE_EVALUATE(self, p, values, f)
    arm, a = self.st.arm, self.aw
    if getattr(self, '_detail_source', None) is not a:
        first = torch.cat((a['arm_m_w1'], a['arm_m_sm'][:, None], a['arm_m_sl'][:, None]), 1)
        last = torch.stack((a['arm_h1_wm'], a['arm_h1_wl']), 1)
        self._detail_weights = torch.cat((first.flatten(), a['arm_m_b1'], a['bo'][1],
                                          a['arm_h1_w2'].flatten(), a['arm_h1_b2'], last.flatten()))
        self._detail_source = a
    h, w = self.ly.shapes[p]
    sym = values.new_empty((3, h*w), dtype=torch.int32)
    cost = values.new_empty(h*w)
    gpu.detail(self.s, f.contiguous(), values.contiguous(), self._detail_weights,
               arm.sign_bits, arm.tail_bits, sym, cost, w, h, p, *map(int, self.cal[p]), threads=h*w)
    return sym.unbind(), cost


def install(*, validating=False):
    """Enable Metal in a dedicated encoder process after device validation."""
    global gpu
    decision = HERE/'fit.json'
    if not validating and not decision.is_file():
        raise ValueError("run trainer.check_metal on this device before enabling Metal")
    gpu = torch.mps.load_metallib(HERE / "metrics.metallib")
    if gpu.reduce_maps.thread_execution_width != 32:
        raise RuntimeError("expected 32-wide Metal SIMD groups")
    psy._Blur.run = staticmethod(blur)
    enabled = json.loads(decision.read_text()) if decision.exists() else {}
    psy.Opsin.measure = tiled_measure if enabled.get('tiles') else measure
    models.LaplaceBits = Bits
    optimize.Rdoq.evaluate = evaluate
    return enabled

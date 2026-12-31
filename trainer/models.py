"""KNP3 networks in PyTorch: the synthesis decoder (`KinoSynth`) and the context model (`KinoArm`).

Both work on one flat vector that holds every latent plane (plane 0 first, each in raster order) and on dictionaries of
named weights in real units, so training, coefficient search and weight refits share the same code. Nothing here loops
over pixels or moves data to the host.

`KinoArm(..., exact=True)` rounds every activation exactly like the integer decoder and passes gradients straight
through. Real units keep this exact in f32: a Q7 integer times 2^-7 is still the same 24-bit significand.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from . import spec_codec as spec
from .psy import luma, luma_weights
from .spec_codec import Config

UP_INIT = (0.0, 0.0, -0.0234375, 0.2265625, 0.8671875, -0.0703125, 0.0, 0.0)
LOG_SCALE_MIN, LOG_SCALE_MAX = -3.25, 4.0
INV_LN2 = 1.0 / math.log(2.0)
TAIL = 1 << 15  # magnitudes in the cost table; latents stay below 16,000


class Layout:
    """Offsets of the planes inside the flat latent vector."""

    def __init__(self, cfg: Config):
        self.shapes = [cfg.plane_shape(p) for p in range(cfg.planes)]
        self.sizes = [h * w for h, w in self.shapes]
        self.offset = [0, *np.cumsum(self.sizes).tolist()]
        self.total = self.offset[-1]
        self.norm = [2.0 ** -min(s, 4) for s in cfg.scale_of]

    def split(self, flat: Tensor) -> list[Tensor]:
        return [a.view(s) for a, s in zip(torch.split(flat, self.sizes), self.shapes)]

    def per_cell(self, values: Tensor) -> Tensor:
        """Repeats one value per plane over the plane's cells."""
        return torch.cat([v.expand(n) for v, n in zip(values.unbind(), self.sizes)])

    def per_plane(self, cells: Tensor) -> Tensor:
        """Sum over the cells of every plane."""
        return torch.stack([a.sum() for a in torch.split(cells, self.sizes)])


# ---------------------------------------------------------------------------------------------------------------------
# Synthesis (SPEC.md section 7)
# ---------------------------------------------------------------------------------------------------------------------
def pointwise(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    return F.conv2d(x, weight[:, :, None, None], bias)


def depthwise(x: Tensor, k: Tensor, b: Tensor, repeat_edges: bool = True) -> Tensor:
    """One square filter per channel, same size out. Beyond the edges the input repeats, or is zero."""
    c, ks = k.shape[0], math.isqrt(k.shape[1])
    if repeat_edges:
        x = F.pad(x, (ks // 2,) * 4, mode="replicate")
    return F.conv2d(x, k.view(c, 1, ks, ks), b, padding=0 if repeat_edges else ks // 2, groups=c)


def bilinear(x: Tensor, size: tuple[int, int]) -> Tensor:
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def upsample2x(x: Tensor, k: Tensor, size: tuple[int, int]) -> Tensor:
    """Separable 8-tap interpolation of [1, C, h, w]; odd samples use the mirrored kernel."""
    pair = torch.stack((k, k.flip(0)))
    x = x.transpose(0, 1)
    y = F.conv2d(F.pad(x, (4, 4, 0, 0), mode="replicate"), pair.view(2, 1, 1, 8))
    y = torch.stack((y[:, 0, :, :-1], y[:, 1, :, 1:]), -1).flatten(-2)[:, None, :, : size[1]]
    y = F.conv2d(F.pad(y, (0, 0, 4, 4), mode="replicate"), pair.view(2, 1, 8, 1))
    y = torch.stack((y[:, 0, :-1], y[:, 1, 1:]), -2).flatten(1, 2)[:, None, : size[0]]
    return y.transpose(0, 1)


class KinoSynth:
    """Latents to RGB for every profile. Weights use the tensor names of SPEC.md section 5."""

    def __init__(self, cfg: Config):
        self.cfg, self.layout = cfg, Layout(cfg)
        self.hw = [(h, w) for w, h in cfg.dims]
        self.lum: Tensor | None = None

    def pyramid(self, lat: Tensor, w: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        """(quarter-resolution linear planes, the four subbands, all linear inputs of the half-resolution stage)"""
        ly, s = self.layout, self.cfg.scales
        n = ly.sizes[0]
        own, *coarse = torch.split(lat, [4 * n, *ly.sizes[4:]])
        own = own.view(1, 4, *ly.shapes[0]) * ly.norm[0]
        coarse = [c.view(1, 1, *ly.shapes[p]) * ly.norm[p] for p, c in enumerate(coarse, 4)]
        cur = coarse[-1]
        for sc in range(s - 1, 2, -1):
            cur = torch.cat((coarse[sc - 3], upsample2x(cur, w["up"][sc - 2], self.hw[sc - 1])), 1)
        return cur, own, own if self.cfg.half_own else torch.cat((own, upsample2x(cur, w["up"][0], self.hw[1])), 1)

    @staticmethod
    def _stage(x: Tensor, w: dict[str, Tensor], tag: str) -> Tensor:
        value, gate = pointwise(
            x, torch.cat((w["a" + tag], w["g" + tag])), torch.cat((w[f"a{tag}b"], w[f"g{tag}b"]))
        ).chunk(2, 1)
        t = F.hardswish(value) * gate
        t = t + F.hardswish(depthwise(t, w["d" + tag], w[f"d{tag}b"]))
        return pointwise(t, w["v" + tag], w[f"v{tag}b"])

    def features(self, lin2: Tensor, lin1: Tensor, w: dict[str, Tensor]) -> tuple[Tensor | None, Tensor]:
        """Quarter- and half-resolution stages: (f_q, f_h)."""
        f_q = None
        if self.cfg.q_ch:
            f_q = self._stage(lin2, w, "2")
            lin1 = torch.cat((lin1, bilinear(f_q, lin1.shape[-2:])), 1)
        return f_q, self._stage(lin1, w, "1")

    @staticmethod
    def patterns(own: Tensor, atoms: Tensor, size: tuple[int, int], groups: int = 4) -> Tensor:
        """Transposed stride-2 patterns on a canvas two pixels larger on every side. atoms: [out, in / groups, 6, 6]."""
        own, h, w = F.pad(own, (2, 2, 2, 2), mode="replicate"), size[0] + 4, size[1] + 4
        # conv_transpose2d places tap j at 2 i + j, hence the flip
        z = F.conv_transpose2d(own, atoms.flip(2, 3), stride=2, padding=4, groups=groups)
        return z if z.shape[-2:] == (h, w) else z[..., :h, :w]  # one row or column too many at odd sizes

    def canvas(self, own: Tensor, f_h: Tensor, w: dict[str, Tensor], size: tuple[int, int]) -> tuple[Tensor, Tensor]:
        """([., 12, h + 4, w + 4] inputs of the full-resolution stage, [., 4, h, w] weights of the luma filters)"""
        f, mix = bilinear(torch.cat((f_h, pointwise(f_h, w["dya"], w["dyab"])), 1), size).split([8, 4], 1)
        z = self.patterns(own, w["atom"].view(4, 1, 6, 6), size)
        return torch.cat((z, F.pad(f, (2, 2, 2, 2), mode="replicate")), 1), mix

    def full(self, own: Tensor, f_h: Tensor, w: dict[str, Tensor], size: tuple[int, int]) -> Tensor:
        """Full-resolution stage. Everything stays on the larger canvas, whose outer ring is meaningless after the
        depthwise filter, and only the few output channels are cropped."""
        x0, mix = self.canvas(own, f_h, w, size)
        dt, low = w["b3"].dtype, torch.is_autocast_enabled(own.device.type)
        parts = [(w["a0"], w["a0b"])]
        if self.cfg.cross_gate:  # the gate sees the features only
            parts.append((F.pad(w["g0"], (4, 0)), w["g0b"]))
        if not low:  # the linear colour joins the same product, unless that runs in reduced precision
            parts.append((w["ws"], w["b3"]))
        rows, bias = zip(*parts)
        x = pointwise(x0, torch.cat(rows), torch.cat(bias)).split([len(r) for r in rows], 1)
        t = F.hardswish(x[0]) * x[1] if self.cfg.cross_gate else F.hardswish(x[0])
        t = t + F.hardswish(depthwise(t, w["d0"], w["d0b"], repeat_edges=False))
        e = F.hardswish(pointwise(t, w["w2"], w["w2b"]))
        with torch.autocast(own.device.type, enabled=False):  # the output sum accumulates in f32
            base = pointwise(x0.to(dt), w["ws"], w["b3"]) if low else x[-1]
            base = base + pointwise(e.to(dt), w["w3"])
            if self.lum is None or (self.lum.device, self.lum.dtype) != (base.device, dt):
                self.lum = luma_weights(base)
            edges = F.conv2d(F.pad(luma(base, self.lum), (-1,) * 4), w["dy"].view(4, 1, 3, 3))
            return F.pad(base, (-2,) * 4) + (edges * mix.to(dt)).sum(1, keepdim=True)

    def forward(
        self, lat: Tensor, w: dict[str, Tensor], amp: torch.dtype | None = None, preview: str = ""
    ) -> tuple[Tensor, Tensor | None]:
        """([1, 3, H, W], preview). preview: "" none, "planes" from coarse planes only (training), "full" as decoded."""
        with torch.autocast(lat.device.type, dtype=amp or torch.bfloat16, enabled=amp is not None):
            lin2, own, lin1 = self.pyramid(lat, w)
            f_q, f_h = self.features(lin2, lin1, w)
            rgb = self.full(own, f_h, w, self.hw[0])
        if not preview:
            return rgb, None
        x = lin2 if preview == "planes" or f_q is None else torch.cat((lin2, f_q), 1)
        return rgb, pointwise(x.to(w["r4"].dtype), w["r4"][:, : x.shape[1]], w["r4b"])

    __call__ = forward


def synth_init(cfg: Config, mean_rgb: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Starting weights of the synthesis network."""
    u = lambda s, *shape: rng.uniform(-s, s, shape)
    t = {"up": np.tile(UP_INIT, (cfg.n2, 1)), "b3": np.asarray(mean_rgb, float)}
    i1 = (4 if cfg.half_own else 4 + cfg.n2) + (8 if cfg.q_ch else 0)
    for tag, c, i in ((("2", cfg.q_ch, cfg.n2),) if cfg.q_ch else ()) + (("1", cfg.h_ch, i1),):
        t |= {
            f"a{tag}": u(math.sqrt(2 / i) * 0.45, c, i),
            f"a{tag}b": np.full(c, 0.02),
            f"g{tag}": u(0.05, c, i),
            f"g{tag}b": np.ones(c),
            f"d{tag}": u(0.02, c, 25),
            f"d{tag}b": np.zeros(c),
            f"v{tag}": u(math.sqrt(2 / c) * 0.2, 8, c),
            f"v{tag}b": np.zeros(8),
        }
    # four patterns: horizontal, vertical and diagonal detail, then a tent for the low-pass plane
    x = np.arange(6) - 2.5
    g = np.exp(-((x / 1.1) ** 2))
    low, tent = 1.4 * g / g.sum(), np.maximum(0, 1 - np.abs(x) / 2)
    high = low * np.sign(x) * np.minimum(2 * np.abs(x), 1)
    t["atom"] = np.stack(
        [2 * np.outer(high, low), 2 * np.outer(low, high), 2 * np.outer(high, high), np.outer(tent, tent)]
    ).reshape(4, 36)
    f = cfg.f_ch
    t |= {
        "a0": u(math.sqrt(2 / 12) * 0.45, f, 12),
        "a0b": np.full(f, 0.02),
        "d0": u(0.03, f, 9),
        "d0b": np.zeros(f),
        "w2": u(math.sqrt(2 / f) * 0.45, 8, f),
        "w2b": np.full(8, 0.02),
        "w3": u(math.sqrt(1 / 8) * 0.18, 3, 8),
        "ws": np.concatenate((u(0.06, 3, 1), u(0.14, 3, 11)), 1),
        "dy": u(0.01, 4, 9),
        "dya": u(0.1, 4, 8),
        "dyab": np.zeros(4),
    }
    if cfg.cross_gate:
        t |= {"g0": u(0.05, f, 8), "g0b": np.ones(f)}
    if cfg.preview:
        t |= {"r4": np.full((3, cfg.preview_inputs), 0.05), "r4b": np.asarray(mean_rgb, float)}
    return t


# ---------------------------------------------------------------------------------------------------------------------
# Rounding with straight-through gradients (SPEC.md section 4.3, in real units)
# ---------------------------------------------------------------------------------------------------------------------
class _RoundTo(torch.autograd.Function):
    """floor(x * 2^bits + 1/2) / 2^bits"""

    @staticmethod
    def forward(ctx, x, bits):
        return torch.floor(x * 2.0**bits + 0.5) * 2.0**-bits

    @staticmethod
    def backward(ctx, g):
        return g, None


class _HardswishQ7(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z):
        ctx.save_for_backward(z)
        q = z * 128.0
        return torch.floor((q * (q + 384.0).clamp(0.0, 768.0) + 384.5) * (1.0 / 768.0)) * (1.0 / 128.0)

    @staticmethod
    def backward(ctx, g):
        (z,) = ctx.saved_tensors
        return g * ((2.0 * z + 3.0) / 6.0 * (z > -3.0)).masked_fill(z >= 3.0, 1.0)


class _SoftQ6(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r):
        q = (r * 512.0).clamp(max=8191.0)
        ctx.save_for_backward(q)
        return torch.floor((256.0 * q + 0.5) / (2048.0 + q)) * (1.0 / 64.0)

    @staticmethod
    def backward(ctx, g):
        (q,) = ctx.saved_tensors
        return g * (q < 8191.0) / (1.0 + q * (0.25 / 512.0)) ** 2


def soft(r: Tensor, exact: bool) -> Tensor:
    """r / (1 + r / 4): a bounded measure of local activity."""
    return _SoftQ6.apply(r) if exact else r / (1.0 + 0.25 * r)


# ---------------------------------------------------------------------------------------------------------------------
# Smooth rate for training
# ---------------------------------------------------------------------------------------------------------------------
class LaplaceBits(torch.autograd.Function):
    """Bits per cell for values y under a Laplace density with mean mu and log scale lb, integrated over unit cells.

    With a = |y - mu| and beta = exp(-lb) a cell costs -log(1 - (e^-(1/2 - a)beta + e^-(1/2 + a)beta) / 2) nats up to
    a = 1/2 and grows by beta per unit beyond, with a continuous slope. The gradient with respect to `lat` is the finite
    difference over one cell around lat, which stays informative after rounding. At the limits of the log scale only
    gradients that lead back inside pass.
    """

    @staticmethod
    def forward(ctx, y, mu, lb, lat, lo):
        d = y - mu
        beta = torch.exp(-lb.clamp(lo, LOG_SCALE_MAX))
        step = torch.exp(-beta)  # ratio of the masses of neighbouring cells
        edge = math.log(2.0) - torch.log1p(-step)  # cost at a = 1/2
        a = d.abs()
        near = torch.exp((a.clamp(max=0.5) - 0.5) * beta)
        rest = 0.5 * (near + step / near)  # mass outside the cell
        ctx.lo = lo
        ctx.save_for_backward(d, mu, lb, lat, beta, step, edge, near, rest)
        inside = -torch.log((1.0 - rest).clamp(min=1e-7))
        return torch.where(a < 0.5, inside, edge + (a - 0.5) * beta) * INV_LN2

    @staticmethod
    def backward(ctx, g):
        d, mu, lb, lat, beta, step, edge, near, rest = ctx.saved_tensors
        a, slope = d.abs(), beta * INV_LN2
        inside = a < 0.5
        ratio = 0.5 * slope / (1.0 - rest).clamp(min=1e-7)
        pull = ratio * 2.0 * (near - rest)
        d_lb = torch.where(inside, ratio * rest - a * pull, slope * (step / (1.0 - step) + 0.5 - a))
        d_lb = d_lb.masked_fill(((lb <= ctx.lo) & (d_lb > 0)) | ((lb >= LOG_SCALE_MAX) & (d_lb < 0)), 0.0)
        d_mu = -g * torch.sign(d) * torch.where(inside, pull, slope)
        d_lat = None
        if ctx.needs_input_grad[3]:  # both ends of the cell in one expression; it reaches beta where |lat - mu| = 1
            v = lat - mu
            u = v.abs().clamp(max=1.0) * beta
            x = torch.exp(-u)
            d_lat = g * INV_LN2 * torch.sign(v) * (edge + u + torch.log((1.0 - 0.5 * (x + step / x)).clamp(min=1e-7)))
        return None, d_mu, g * d_lb, d_lat, None


# ---------------------------------------------------------------------------------------------------------------------
# Context model (SPEC.md section 4.4)
# ---------------------------------------------------------------------------------------------------------------------
class KinoArm:
    """Probability parameters of every latent. Inputs are channel-first, [inputs, cells]."""

    def __init__(self, cfg: Config, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32):
        self.cfg, self.device, self.layout = cfg, torch.device(device), Layout(cfg)
        ly, P = self.layout, cfg.planes
        self.first = ly.offset[3]  # causal planes (LL and coarser) are one contiguous region
        self.causal_cells = ly.total - self.first
        own, parent = [], []
        for p in range(3, P):
            t = spec.causal_taps(cfg, p)
            own.append(np.where(t < 0, self.causal_cells, t + ly.offset[p] - self.first))
            t = spec.parent_taps(cfg, p)
            parent.append(
                np.full((ly.sizes[p], 5), self.causal_cells) if t is None else t + ly.offset[p + 1] - self.first
            )
        as_index = lambda a: torch.from_numpy(np.ascontiguousarray(np.concatenate(a).T, np.int32)).to(self.device)
        self.own, self.parent = as_index(own), as_index(parent)  # the appended last cell reads zero
        target, source = zip(*((t, q) for t in range(P) for q in range(t + 1, P)))
        self.pair = (torch.tensor(target, device=self.device), torch.tensor(source, device=self.device))
        self.norm = torch.cat([torch.full((n,), k) for n, k in zip(ly.sizes, ly.norm)]).to(self.device, dtype)
        self.ring = torch.tensor(
            [[0.375, 0.5, 0.375], [0.5, 0.0, 0.5], [0.375, 0.5, 0.375]], device=self.device, dtype=dtype
        )[None, None]
        self.inv = torch.tensor([1.0 / k for k in ly.norm], device=self.device, dtype=dtype)
        # differences and weights of the activity features, as small matrices: one product instead of a dozen kernels
        const = lambda rows: torch.tensor(rows, device=self.device, dtype=dtype)
        near = np.zeros((8, 12))
        for row, (i, j) in enumerate(((0, 1), (0, 2), (1, 2), (1, 3), (0, 4), (1, 5), (0, None), (1, None))):
            near[row, i] = 1.0
            if j is not None:
                near[row, j] = -1.0
        self.near, self.near_weight = const(near), const([[0.25] * 4 + [0.125] * 4])
        self.relative = const(np.eye(5) - np.outer([0, 1, 1, 1, 1], [1, 0, 0, 0, 0]))  # parent, then differences to it
        self.relative_weight = const([[0.0, 0.25, 0.25, 0.25, 0.25]])
        around = np.zeros((6, 3, 3))
        around[:4, 1, 1] = 1.0
        for row, (y, x) in enumerate(((1, 0), (1, 2), (0, 1), (2, 1))):
            around[row, y, x] = -1.0
        around[4, 1, 0], around[4, 1, 2], around[5, 0, 1], around[5, 2, 1] = 1.0, -1.0, 1.0, -1.0
        self.around = const(around)[:, None]
        self.around_weight = const([[0, 0, 0, 0, 0.5, 0], [0, 0, 0, 0, 0, 0.5], [0.25, 0.25, 0.25, 0.25, 0, 0]])
        self.none = torch.zeros(ly.sizes[0], device=self.device, dtype=dtype)
        self._tables()

    def normalise(self, lat: Tensor) -> Tensor:
        """Context values: scaled by the plane's normalisation and limited to +-64."""
        return (lat * self.norm).clamp(-64.0, 64.0)

    # ---- inputs
    def ifce_matrix(self, w: dict[str, Tensor]) -> Tensor:
        """[target, source, 3] weights of the inter-plane features."""
        m = w["ifce_w"].new_zeros(self.cfg.planes, self.cfg.planes, 3)
        return m.index_put(self.pair, w["ifce_w"].view(-1, 3))

    def ifce_sums(self, planes: list[Tensor], w: dict[str, Tensor]) -> list[Tensor]:
        """Inter-plane features before rounding: [3, h, w] of planes P - 1 down to 4, then [12, h, w] of planes 0 to 3.

        planes holds context values. Running sums go from coarse to fine: one doubling per scale.
        """
        m, P = self.ifce_matrix(w), self.cfg.planes
        bias, out, acc = w["ifce_b"].view(3 * P, 1, 1).split([12] + [3] * (P - 4)), [], None
        double = lambda a, hw: F.interpolate(a[None], scale_factor=2, mode="nearest")[0, :, : hw[0], : hw[1]]
        for q in range(P - 1, 3, -1):
            own = m[:q, q].reshape(3 * q, 1, 1) * planes[q]
            if acc is None:
                out.append(bias[q - 3].expand(3, *planes[q].shape))
                acc = own
            else:
                rest, mine = double(acc, planes[q].shape).split([3 * q, 3])
                out.append(mine + bias[q - 3])
                acc = rest + own
        shape = planes[0].shape
        siblings = torch.stack(planes[1:4]).view(3, -1)  # D2, D3, LL; the matrix is zero where a source comes later
        half = torch.addmm(bias[0].view(12, 1), m[:4, 1:4].permute(0, 2, 1).reshape(12, 3), siblings).view(12, *shape)
        return [*out, half + double(acc, shape)]

    def ifce_planes(self, s: Tensor, w: dict[str, Tensor]) -> list[Tensor]:
        """The same sums as one [3, h, w] tensor per plane, plane 0 first."""
        *coarse, half = self.ifce_sums(self.layout.split(s), w)
        return [*half.view(4, 3, *half.shape[1:]).unbind(), *coarse[::-1]]

    def causal_inputs(self, own: Tensor, parent: Tensor, ifce: Tensor, exact: bool) -> Tensor:
        """[22, n] from [12, n] own-plane taps, [5, n] parent taps and [3, n] features."""
        relative = self.relative @ parent
        activity = torch.cat((self.near_weight @ (self.near @ own).abs(), self.relative_weight @ relative.abs()))
        return torch.cat((own, relative.clamp(-64.0, 64.0), ifce, soft(activity, exact)))

    def low_pass_features(self, ll: Tensor, exact: bool) -> Tensor:
        """[3, n] gradients and contrast of the finished low-pass plane."""
        steps = F.conv2d(F.pad(ll[None, None], (1, 1, 1, 1), mode="replicate"), self.around)
        return soft(self.around_weight @ steps.abs().view(6, -1), exact)

    def magnitude_features(self, d: Tensor, exact: bool) -> Tensor:
        """[k, 2, n] centre and neighbourhood magnitude of k finished detail planes [k, 1, h, w]."""
        a = d.abs()
        ring = F.conv2d(F.pad(a, (1, 1, 1, 1), mode="replicate"), self.ring)
        return soft(torch.cat((a, ring), 1).flatten(2), exact)

    def mlp(self, c: Tensor, w: dict[str, Tensor], head: int, exact: bool) -> Tensor:
        """[2, n]: mean and log scale before the plane's gain and offset."""
        a, b = (("arm_c", "arm_h0"), ("arm_m", "arm_h1"))[head]
        act = (lambda z: _HardswishQ7.apply(_RoundTo.apply(z, 7))) if exact else F.hardswish
        first = torch.cat((w[a + "_w1"], w[a + "_sm"][:, None], w[a + "_sl"][:, None]), 1).t()
        z, direct = torch.addmm(torch.cat((w[a + "_b1"], w["bo"][head]))[:, None], first, c).split([len(first) - 2, 2])
        h1 = act(z)
        h2 = h1 + act(torch.addmm(w[b + "_b2"][:, None], w[b + "_w2"].t(), h1))
        return torch.addmm(direct, torch.stack((w[b + "_wm"], w[b + "_wl"])), h2)

    def context(self, s: Tensor, w: dict[str, Tensor], exact: bool = False) -> tuple[Tensor, Tensor]:
        """Network inputs of all detail cells (planes 0, 1, 2) and of all causal cells."""
        planes = self.layout.split(s)
        *coarse, half = self.ifce_sums(planes, w)
        if exact:
            *coarse, half = (_RoundTo.apply(f, 6) for f in (*coarse, half))
        detail_ifce, own_ifce = half.flatten(1).split([9, 3])
        # causal cells: LL first, then the coarse planes; one more cell reads zero
        region = torch.cat([*(a.reshape(-1) for a in planes[3:]), self.none[:1]])
        take = lambda index: region.index_select(0, index.view(-1)).view(index.shape)
        ifce = torch.cat([own_ifce, *(f.flatten(1) for f in coarse[::-1])], 1)
        causal = self.causal_inputs(take(self.own), take(self.parent), ifce, exact)
        # detail cells: ten features of three planes, gathered row by row in a single copy
        low = self.low_pass_features(planes[3], exact).unbind()
        d2, d2_ring, d3, d3_ring = (
            self.magnitude_features(torch.stack(planes[1:3])[:, None], exact).flatten(0, 1).unbind()
        )
        f, o = detail_ifce.unbind(), self.none
        rows = [f[3 * p + k] for k in range(3) for p in range(3)] + [r for r in low for _ in range(3)]
        rows += [d2, d3, o, d2_ring, d3_ring, o, d3, o, o, d3_ring, o, o]
        return torch.cat(rows).view(10, -1), causal

    def forward(self, s: Tensor, w: dict[str, Tensor], exact: bool = False) -> Tensor:
        """[2, cells] raw outputs of every plane."""
        detail, causal = self.context(s, w, exact)
        return torch.cat((self.mlp(detail, w, 1, exact), self.mlp(causal, w, 0, exact)), 1)

    __call__ = forward

    def plane(self, p: int, s: Tensor, ifce: Tensor, w: dict[str, Tensor]) -> Tensor:
        """[2, cells of p] exact raw outputs of one plane; ifce holds its unrounded feature sums [3, h, w]."""
        ly, f = self.layout, _RoundTo.apply(ifce, 6).flatten(1)
        if p >= 3:
            a, b = ly.offset[p] - self.first, ly.offset[p + 1] - self.first
            region = F.pad(s[self.first :], (0, 1))
            take = lambda index: region.index_select(0, index[:, a:b].reshape(-1)).view(-1, b - a)
            return self.mlp(self.causal_inputs(take(self.own), take(self.parent), f, True), w, 0, True)
        n, shape = ly.sizes[0], ly.shapes[0]
        view = lambda q: s[q * n : (q + 1) * n].view(shape)
        mags = [
            self.magnitude_features(view(q)[None, None], True)[0] if q < 3 else f.new_zeros(2, n)
            for q in (p + 1, p + 2)
        ]
        return self.mlp(torch.cat((f, self.low_pass_features(view(3), True), *mags)), w, 1, True)

    # ---- rates
    def bits(
        self, raw: Tensor, w: dict[str, Tensor], y: Tensor, lat: Tensor, lo: float = LOG_SCALE_MIN, exact: bool = False
    ) -> Tensor:
        """Smooth, differentiable bits per cell."""
        mu, lb = raw.unbind()
        mu = mu * self.layout.per_cell(w["gain"] * self.inv)
        lb = lb + self.layout.per_cell(w["bias"])
        if exact:
            mu, lb = _RoundTo.apply(mu, 5), _RoundTo.apply(lb, 3)
        return LaplaceBits.apply(y, mu, lb, lat, lo)

    def _tables(self):
        """Costs of the sign symbol and of the magnitude [scale, |e|] that follows it."""
        as_t = lambda a, dt=torch.float32: torch.from_numpy(np.ascontiguousarray(a)).to(self.device, dt)
        zero, neg, pos = (-np.log2(f / 4096.0) for f in (spec.F0, spec.FN, spec.FP))
        self.sign_bits = as_t(np.stack((neg, zero, pos), -1).reshape(-1))  # [scale, offset, sign + 1]
        escapes, digit = np.divmod(np.arange(TAIL - 1), 14)
        digits = spec.GEO_BITS[spec.QR[: spec.LBN]]
        self.tail_bits = as_t(np.pad(escapes * digits[:, 14:] + digits[:, digit], ((0, 0), (1, 0))).reshape(-1))

    def symbols(self, raw: Tensor, p: int, gain: int, bias: int) -> tuple[Tensor, Tensor, Tensor]:
        """Integer (rounded mean, offset index, log-scale index) of plane p, bit-exact with the decoder.

        raw holds multiples of 2^-15, so the conversion is exact. The product fits 32 bits in every valid file.
        """
        m, l = (raw * 32768.0).int().unbind()
        k = 17 - min(self.cfg.scale_of[p], 4)
        mu = (m * gain + (1 << (k - 1))) >> k
        mi = (mu + 16) >> 5
        return mi, mu - (mi << 5) + 16, (((l + (bias << 10) + 2048) >> 12) - spec.LBMIN).clamp(0, spec.LBN - 1)

    def coded_bits(self, q: Tensor, sym: tuple[Tensor, Tensor, Tensor], floor: int) -> Tensor:
        """Exact rANS cost per cell of integer latents q."""
        mi, d, lb = sym
        e = q.int() - mi
        sign = self.sign_bits.index_select(0, (lb * 32 + d) * 3 + e.sign() + 1)
        return sign + self.tail_bits.index_select(0, lb.clamp(min=floor) * TAIL + e.abs().clamp(max=TAIL - 1))

    def calibrate(
        self, q: Tensor, raw: Tensor, p: int, gain: float, bias: float, limit: int = 1 << 18
    ) -> tuple[int, int, int]:
        """Best (gain, bias, floor) of plane p by coordinate search, on an even subsample when the plane is large."""
        stride = max(1, q.numel() // limit) | 1
        q, raw = q.reshape(-1)[::stride], raw[:, ::stride]
        clip = lambda v, lo, hi: int(min(max(round(v), lo), hi))
        g0, b0 = clip(gain, 0, 255), clip(bias, -127, 127)

        def pick(options):
            cost = torch.stack([self.coded_bits(q, self.symbols(raw, p, g, b), f).sum() for g, b, f in options])
            return options[int(cost.argmin())]

        _, b, _ = pick([(g0, clip(b0 + d, -127, 127), 0) for d in (0, -24, -16, -8, -4, -2, -1, 1, 2, 4, 8, 16, 24)])
        g, _, _ = pick([(clip(g0 + d, 0, 255), b, 0) for d in (0, -16, -8, -4, -2, 2, 4, 8, 16)])
        return pick([(g, b, f) for f in (0, *range(10, 38, 2))])


def arm_init(cfg: Config, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Starting weights of the context model: left and top neighbours predict the mean, local activity the scale."""
    u = lambda s, *shape: rng.uniform(-s, s, shape)
    k = math.sqrt(2 / 16) * 0.25
    t = {}
    for first, head, ni, a in (("arm_c", "arm_h0", 22, cfg.arm_h0), ("arm_m", "arm_h1", 10, cfg.arm_h1)):
        t |= {
            f"{first}_w1": u(k, ni, a),
            f"{first}_b1": np.zeros(a),
            f"{first}_sm": np.zeros(ni),
            f"{first}_sl": np.zeros(ni),
            f"{head}_w2": u(math.sqrt(2 / a) * 0.14, a, a),
            f"{head}_b2": np.zeros(a),
            f"{head}_wm": np.zeros(a),
            f"{head}_wl": u(math.sqrt(1 / a) * 0.15, a),
        }
    t["arm_c_w1"][[12, 13, 14, 15, 16, 21]] *= math.sqrt(16 / 22)
    t["arm_c_sm"][:3] = 0.40, 0.40, -0.18
    t["arm_c_sl"][20:] = 0.45 / 2
    t["arm_m_sl"][3:] = 0.45 / 7
    pairs = cfg.planes * (cfg.planes - 1) // 2
    pick = lambda table, rest: np.array([table[s] if s < len(table) else rest for s in cfg.scale_of], float)
    return t | {
        "ifce_w": u(0.12, 3 * pairs),
        "ifce_b": np.zeros(3 * cfg.planes),
        "bo": np.zeros((2, 2)),
        "gain": pick((0.35, 0.55, 0.75), 0.90),
        "bias": pick((-1.50, -0.60, 0.15, 0.80, 1.35, 1.90), 2.30),
    }

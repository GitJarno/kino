"""Everything that improves a file after its networks are trained, without touching the format.

coarsen_steps      picks each weight tensor's quantiser step by its effect on distortion + rate
refit_context      Newton refit of the context model on the fixed integer latents, projected back onto the weight grid
refit_synthesis    the same for the synthesis network, with the decoder's clipping in the loss
Rdoq / refine      moves latents by one step wherever that lowers distortion + rate, on every plane at once
solve_preview      closed-form quarter-resolution preview head

All of them score with exact quantities: rates come from the integer context model and the rANS tables, and a change
is kept only when the true objective falls.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from . import spec_codec as spec
from .models import (
    LOG_SCALE_MAX,
    LOG_SCALE_MIN,
    KinoArm,
    KinoSynth,
    LaplaceBits,
    arm_init,
    bilinear,
    pointwise,
    synth_init,
)
from .psy import LUMA, PERCEPTUAL, Distortion, Opsin, Terms, s2_score
from .spec_codec import Config


# ---------------------------------------------------------------------------------------------------------------------
# Parameters and encoder state
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Slot:
    """One named tensor inside a flat parameter vector."""

    name: str
    shape: tuple[int, ...]
    offset: int
    q_idx: int | None = None  # step index when the tensor travels as rANS symbols
    frac: int | None = None  # 7 or 8 for integer tensors of the context model
    grid: tuple[float, float, float] | None = None  # (step, lowest, highest integer) of the other rounded fields

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    @property
    def span(self) -> slice:
        return slice(self.offset, self.offset + self.size)

    def rounding(self) -> tuple[float, float, float]:
        """(step, lowest, highest); step 0 means verbatim."""
        if self.q_idx is None:
            return self.grid or (0.0, 0.0, 0.0)
        limit = 31000 if self.frac is None else 2047 >> (self.frac - self.q_idx // 2)
        return spec.q_step(self.q_idx), -limit, limit


class Params:
    """Named tensors in one flat vector, so that optimisers launch one kernel instead of dozens."""

    def __init__(self, slots: list[Slot], values: dict[str, np.ndarray], device):
        self.slots = {s.name: s for s in slots}
        self.flat = torch.from_numpy(
            np.concatenate([np.asarray(values[s.name], np.float32).reshape(-1) for s in slots])
        ).to(device)
        self.sizes = [s.size for s in slots]
        self._grid()

    def _grid(self):
        rows = np.concatenate([np.tile(s.rounding(), (s.size, 1)) for s in self.slots.values()]).astype(np.float32)
        self.step, self.lo, self.hi = torch.from_numpy(rows).to(self.flat.device).unbind(1)
        self.rounded = self.step > 0
        self.safe_step = torch.where(self.rounded, self.step, torch.ones_like(self.step))

    def set_q(self, name: str, q_idx: int):
        s = self.slots[name]
        s.q_idx = q_idx
        step, lo, hi = s.rounding()
        self.step[s.span] = self.safe_step[s.span] = step
        self.lo[s.span], self.hi[s.span] = lo, hi

    def quantised(self, flat: Tensor | None = None) -> Tensor:
        """The flat vector on the transmitted grid."""
        flat = self.flat if flat is None else flat
        q = torch.minimum(torch.maximum(torch.round(flat / self.safe_step), self.lo), self.hi)
        if "up" in self.slots:
            s = self.slots["up"]
            q[s.span] = unit_sum_round(flat[s.span].view(s.shape), spec.q_step(s.q_idx)).view(-1)
        return torch.where(self.rounded, q * self.safe_step, flat)

    def views(self, flat: Tensor | None = None) -> dict[str, Tensor]:
        parts = torch.split(self.flat if flat is None else flat, self.sizes)
        return {s.name: p.view(s.shape) for s, p in zip(self.slots.values(), parts)}

    def ints(self, name: str, flat: Tensor | None = None) -> np.ndarray:
        """Integer symbols of a quantised tensor."""
        s = self.slots[name]
        x = (self.quantised() if flat is None else flat)[s.span].cpu().double().numpy()
        return np.rint(x / s.rounding()[0]).astype(np.int64).reshape(s.shape)

    @property
    def coded(self) -> list[Slot]:
        return [s for s in self.slots.values() if s.q_idx is not None]


def exact_sum(x: Tensor) -> float:
    """Sum in double precision where the device has it."""
    return float(x.sum(dtype=torch.float32 if x.device.type == "mps" else torch.float64))


def unit_sum_round(k: Tensor, step: float) -> Tensor:
    """Rows of interpolation taps rounded to integers whose sum still stands for one (largest remainders first)."""
    x = k / step
    q = torch.round(x)
    miss = round(1.0 / step) - q.sum(1, keepdim=True)
    rank = ((q - x) * torch.sign(miss)).argsort(1).argsort(1)
    return q + torch.sign(miss) * (rank < miss.abs())


class State:
    """One image being encoded: target, networks, weights, latents and the per-plane entropy calibration."""

    def __init__(
        self,
        cfg: Config,
        target: Tensor,
        lam: float,
        terms: Terms = Terms(),
        alpha: Tensor | None = None,
        seed: int = 0,
        init: dict | None = None,
        like: State | None = None,
    ):
        self.cfg, self.lam, self.device = cfg, lam, target.device
        self.target, self.alpha, self.px = target, alpha, cfg.width * cfg.height
        self.dist = Distortion(target, terms, alpha)
        same = like is not None and (like.cfg, like.device) == (cfg, self.device)  # index tables can be shared
        self.synth, self.arm = (like.synth, like.arm) if same else (KinoSynth(cfg), KinoArm(cfg, self.device))
        rng = np.random.default_rng(seed)
        weight = target.new_ones(1) if alpha is None else alpha
        mean = (target * weight).sum((0, 2, 3)) / (weight.expand_as(target[:, :1]).sum() + 1e-6)
        mean = mean.cpu().double().numpy()
        net, ctx = synth_init(cfg, mean, rng), arm_init(cfg, rng)
        for values, start in ((net, init and init.get("net")), (ctx, init and init.get("ctx"))):
            for k, v in (start or {}).items():
                if k in values and np.shape(v) == np.shape(values[k]) and k not in ("b3", "r4b"):
                    values[k] = np.asarray(v, float)
        shapes = {s.name: s for s in spec.tensor_specs(cfg)}

        def slots(values, extra):
            out, at = [], 0
            for name, v in values.items():
                s = shapes.get(name)
                out.append(
                    Slot(
                        name,
                        np.shape(v),
                        at,
                        (18 if name in ("up", "w3") else 16) if s and s.frac is None else s and s.max_q_idx,
                        s and s.frac,
                        extra.get(name),
                    )
                )
                at += out[-1].size
            return out

        self.net = Params(slots(net, {}), net, self.device)
        self.ctx = Params(
            slots(ctx, {"bo": (2.0**-15, -(2.0**23), 2.0**23), "gain": (1 / 128, 0, 255), "bias": (1 / 32, -127, 127)}),
            ctx,
            self.device,
        )
        self.lat = torch.zeros(self.synth.layout.total, device=self.device)
        self.floors = [0] * cfg.planes

    # ---- shared weights, for warm starts
    def weights(self) -> dict[str, dict[str, np.ndarray]]:
        return {
            k: {n: v.detach().cpu().numpy().copy() for n, v in p.views().items()}
            for k, p in (("net", self.net), ("ctx", self.ctx))
        }

    # ---- evaluation on the transmitted grid
    @torch.no_grad()
    def rgb(self, q: Tensor | None = None, preview: str = "") -> tuple[Tensor, Tensor | None]:
        return self.synth(self.lat if q is None else q, self.net.views(self.net.quantised()), preview=preview)

    @torch.no_grad()
    def raw(self, q: Tensor | None = None, w: dict[str, Tensor] | None = None) -> Tensor:
        return self.arm(
            self.arm.normalise(self.lat if q is None else q), w or self.ctx.views(self.ctx.quantised()), exact=True
        )

    def calibration(self, flat: Tensor | None = None) -> list[tuple[int, int, int]]:
        flat = self.ctx.quantised().cpu() if flat is None else flat
        return [
            (int(g), int(b), f)
            for g, b, f in zip(self.ctx.ints("gain", flat), self.ctx.ints("bias", flat), self.floors)
        ]

    @torch.no_grad()
    def cell_bits(self, q: Tensor | None = None, raw: Tensor | None = None) -> Tensor:
        """Exact rANS bits of every latent."""
        q = self.lat if q is None else q
        raw, ly = self.raw(q) if raw is None else raw, self.synth.layout
        out = []
        for p, (g, b, f) in enumerate(self.calibration()):
            s = slice(ly.offset[p], ly.offset[p + 1])
            out.append(self.arm.coded_bits(q[s], self.arm.symbols(raw[:, s], p, g, b), f))
        return torch.cat(out)

    @torch.no_grad()
    def calibrate(self):
        """Refits (gain, bias, floor) of every plane to the present latents and weights."""
        raw, ly, v = self.raw(), self.synth.layout, self.ctx.views()
        for p, (g, b, _) in enumerate(self.calibration()):
            s = slice(ly.offset[p], ly.offset[p + 1])
            if bool(self.lat[s].any()):
                g, b, self.floors[p] = self.arm.calibrate(self.lat[s], raw[:, s], p, g, b)
                v["gain"][p], v["bias"][p] = g / 128, b / 32

    def weight_bits(self) -> float:
        return sum(
            spec.weight_bits(p.ints(s.name, flat))[0]
            for p in (self.net, self.ctx)
            for flat in (p.quantised().cpu(),)
            for s in p.coded
        )

    def round_latents(self):
        self.lat = torch.round(self.lat).clamp(-16000, 16000)

    def objective(self) -> dict[str, float]:
        """Distortion + rate of the file as it stands."""
        with torch.no_grad():
            d, bits, wb = float(self.dist(self.rgb()[0])), exact_sum(self.cell_bits()), self.weight_bits()
        return dict(j=d + self.lam * (bits + wb) / self.px, d=d, latent_bytes=bits / 8, weight_bytes=wb / 8)

    def export(self) -> spec.Model:
        # Transfer each buffer once instead of waiting separately for every
        # tensor and plane. Split views and materialize symbols on the host.
        net, ctx = self.net.quantised().cpu(), self.ctx.quantised().cpu()
        q = {s.name: p.ints(s.name, f) for p, f in ((self.net, net), (self.ctx, ctx)) for s in p.coded}
        verbatim = {k: v.cpu().numpy().astype(np.float32) for k, v in self.net.views(net).items() if k in ("b3", "r4b")}
        planes = [a.cpu().numpy().astype(np.int64) for a in self.synth.layout.split(self.lat.cpu())]
        steps = {s.name: s.q_idx for p in (self.net, self.ctx) for s in p.coded}
        return spec.Model(
            self.cfg,
            q,
            steps,
            verbatim["b3"],
            self.ctx.ints("bo", ctx),
            self.calibration(ctx),
            planes,
            verbatim.get("r4b"),
        )


# ---------------------------------------------------------------------------------------------------------------------
# Per-tensor weight steps
# ---------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def coarsen_steps(st: State, down: int = 8, *, reuse: bool = True) -> dict[str, int]:
    """Coarsens the step of one weight tensor at a time while distortion + lambda * all bits falls.

    Runs when the latents have just been frozen, so the steps that follow adapt the weights to the grids chosen here.
    Trained steps are 2 to 16 times finer than the larger tensors need; this typically removes 20 to 40 % of the weight
    bytes. Integer tensors of the context model must keep an even step index.
    """
    q = torch.round(st.lat)
    s = st.arm.normalise(q)

    def distortion(flat):
        return st.dist(st.synth(q, st.net.views(flat))[0])

    def latent_rate(flat):
        w = st.ctx.views(flat)
        return st.lam / st.px * exact_sum(st.arm.bits(st.arm(s, w, exact=True), w, q, q, exact=True))

    for params, cost, stride in ((st.net, distortion, 1), (st.ctx, latent_rate, 2)):
        incumbent = None
        for slot in params.coded:
            if slot.name == "r4":
                continue  # solved in closed form at the end
            gap = 2 if slot.name == "up" else stride  # an even index lets the taps sum to exactly one
            first, best, worse = slot.q_idx, None, 0
            for qi in range(first, max(first - down, 0) - 1, -gap):
                # The last winner is the first trial for the next tensor. Only
                # its per-tensor symbol cost changes. Keep the candidate on device.
                if reuse and qi == first and incumbent is not None:
                    raw, flat = incumbent
                else:
                    params.set_q(slot.name, qi)
                    flat = params.quantised()
                    raw = float(cost(flat))
                symbols = params.ints(slot.name, flat if reuse else None)
                j = raw + st.lam / st.px * spec.weight_bits(symbols)[0]
                if best is None or j < best[0]:
                    best, worse = (j, qi, raw, flat), 0
                else:
                    worse += 1
                    if worse == 3:
                        break
            params.set_q(slot.name, best[1])
            incumbent = best[2:]
    return {s.name: s.q_idx for p in (st.net, st.ctx) for s in p.coded}


# ---------------------------------------------------------------------------------------------------------------------
# Quadratic models on the integer weight grid
# ---------------------------------------------------------------------------------------------------------------------
def _magnitude_bits(limit: int = 8192) -> np.ndarray:
    """[table row, magnitude] bits of one weight symbol."""
    a = np.arange(1, limit)
    k = (a - 1) // 14
    tail = spec.GEO_BITS[spec.QR]
    zero = -np.log2((4096 - 2 * spec.WFN) / 4096.0)
    return np.concatenate(
        (zero[:, None], -np.log2(spec.WFN / 4096.0)[:, None] + k * tail[:, 14:15] + tail[:, a - 1 - 14 * k]), 1
    )


_WBITS = _magnitude_bits()


class GridProblem:
    """Minimises g.d + d.A.d / 2 + lam * bits(v) over integers v with d = v * step - x0.

    Tensors with step 0 stay continuous. The largest improvements are applied first; r = g + A d is kept current.
    """

    def __init__(self, A: np.ndarray, g: np.ndarray, x0: np.ndarray, slots: list[Slot], lam: float):
        self.A, self.g, self.x0, self.lam = A, g, x0, lam
        self.slots, self.at = [replace(s) for s in slots], np.cumsum([0] + [s.size for s in slots])
        self.diag = np.maximum(A.diagonal(), 1e-30)
        self.step, self.limit, self.row, self.v = (np.zeros(len(g)) for _ in range(4))
        self.x, self.bits = x0.copy(), np.zeros(len(slots))
        for k, s in enumerate(self.slots):
            self.load(k, s.q_idx)
        self.r = g + A @ (self.x - x0)

    def span(self, k: int) -> slice:
        return slice(self.at[k], self.at[k + 1])

    def load(self, k: int, q_idx: int | None):
        """Rounds tensor k to the grid of q_idx."""
        s = self.span(k)
        self.slots[k].q_idx = q_idx
        if q_idx is None:
            return
        self.step[s], _, self.limit[s] = self.slots[k].rounding()
        self.v[s] = np.clip(np.rint(self.x[s] / self.step[s]), -self.limit[s], self.limit[s])
        self.x[s] = self.v[s] * self.step[s]
        self.measure(k)

    def measure(self, k: int):
        """Bits of tensor k and the table row that codes it best."""
        self.bits[k], row = spec.weight_bits(self.v[self.span(k)])
        self.row[self.span(k)] = min(row, 95)

    def cost(self) -> float:
        return float((self.x - self.x0) @ (0.5 * (self.r + self.g))) + self.lam * float(self.bits.sum())

    def solve(self, rounds: int = 3):
        """Descends, then alternates between coarser grids and descents for as long as that pays."""
        self.descend()
        for _ in range(rounds):
            before = self.cost()
            self.search_steps()
            self.descend()
            if self.cost() > before - 2 * self.lam:
                break

    def descend(self, only: int | None = None, passes: int = 6):
        """Single-weight moves, in all tensors or in one, until none helps."""
        s, tensors = (slice(None), range(len(self.slots))) if only is None else (self.span(only), [only])
        A, r, h, step = self.A[s][:, s], self.r[s].copy(), self.diag[s], self.step[s]
        v, x, lim, start = self.v[s], self.x[s], self.limit[s], self.x[s].copy()
        on_grid = step > 0
        unit = np.where(on_grid, step, 1.0)
        for _ in range(passes):
            row = self.row[s].astype(int)
            price = lambda v: self.lam * _WBITS[row, np.minimum(np.abs(v), _WBITS.shape[1] - 1).astype(int)]
            moved = False
            for _ in range(2 * len(v)):
                target = -r / (h * unit)
                now, best, move = price(v), np.zeros(len(v)), np.zeros(len(v))
                for m in (np.sign(target), np.rint(target), -v):
                    nv = np.clip(v + m, -lim, lim)
                    d = (nv - v) * unit
                    e = d * r + 0.5 * d * d * h + price(nv) - now
                    better = on_grid & (e < best)
                    best, move = np.where(better, e, best), np.where(better, nv - v, move)
                best, move = np.where(on_grid, best, -0.5 * r * r / h), np.where(on_grid, move, -r / h)
                first = np.argpartition(best, 31)[:32] if len(best) > 32 else np.arange(len(best))
                first = first[np.argsort(best[first])]
                if best[first[0]] > -1e-13:
                    break
                for i, r_i in zip(first, r[first]):
                    d = move[i] * unit[i]
                    if best[i] + d * (r[i] - r_i) > min(0.5 * best[i], -1e-13):
                        continue  # an earlier move of this batch already took most of the gain
                    v[i] += move[i] if on_grid[i] else 0.0
                    x[i] += d
                    r += A[i] * d
                    moved = True
            for k in tensors if moved else ():
                if self.slots[k].q_idx is not None:
                    self.measure(k)
            if not moved or np.array_equal(self.row[s], row):
                break
        self.r = self.r + (x - start) @ self.A[s]

    def search_steps(self, down: int = 2):
        """Tries coarser grids tensor by tensor, re-solving that tensor each time."""
        for k, slot in enumerate(self.slots):
            if slot.q_idx is None:
                continue
            gap, s, better = 2 if slot.frac is not None else 1, self.span(k), True
            while better and slot.q_idx - gap >= 2:
                q_idx, before, r, bits, better = slot.q_idx, self.cost(), self.r, self.bits[k], False
                keep = [a[s].copy() for a in (self.v, self.x, self.step, self.limit, self.row)]
                for qi in range(q_idx - gap, max(q_idx - max(down, gap), 2) - 1, -gap):
                    self.load(k, qi)
                    self.r = r + (self.x[s] - keep[1]) @ self.A[s]
                    self.descend(k, 2)
                    if self.cost() < before - 1e-13:
                        better = True
                        break
                    slot.q_idx, self.r, self.bits[k] = q_idx, r, bits
                    for a, old in zip((self.v, self.x, self.step, self.limit, self.row), keep):
                        a[s] = old


def newton_refit(
    x: Tensor, grid: Tensor, slots: list[Slot], loss, grad, curvature, lam: float, mu: float, iters: int
) -> tuple[Tensor, dict[str, int]]:
    """Newton steps that land on the weight grid.

    Every step minimises g.d + d.(A + mu I).d / 2 + lam * bits(x + d) over grid points, coarser grids included, so
    rounding, rate and loss are settled together and each accepted point can be transmitted as it is. The first step may
    leave from unrounded weights x; `grid` is the rounded state to beat. loss(x) and grad(x) see the whole image.
    curvature(x, i) is a Gauss-Newton matrix, on large images from a new sample each time. Its scale is matched to the
    measured change of the gradient over rounding-sized moves, which accounts for terms the matrix leaves out; mu grows
    whenever it still predicts badly.
    """
    eye, floor = np.eye(len(x)), mu / 4
    rate = lambda p: lam * float(p.bits.sum())
    p = GridProblem(eye, np.zeros(len(x)), grid.cpu().double().numpy(), slots, lam)
    best = (float(loss(grid)) + rate(p), grid, slots)
    for i in range(iters):
        A, g = curvature(x, i).cpu().double().numpy(), grad(x).cpu().double().numpy()
        value, x0 = float(loss(x)), x.cpu().double().numpy()
        probe = p.step * np.random.default_rng(i).choice((-0.25, 0.25), len(x0))
        step = torch.from_numpy(probe).to(x)
        A *= min(
            max(
                float(probe @ (grad(x + step) - grad(x - step)).cpu().double().numpy())
                / (2 * float(probe @ A @ probe) + 1e-30),
                0.5,
            ),
            5.0,
        )
        A[np.diag_indices(len(A))] *= 1 + 2e-6  # covers the rounding of single-precision products
        for _ in range(3):
            p = GridProblem(A + mu * eye, g, x0, slots, lam)
            p.solve()
            new, d = torch.from_numpy(p.x).to(x), p.x - x0
            actual = float(loss(new))
            miss, gain = actual - value - float(d @ (g + 0.5 * (A @ d))), best[0] - actual - rate(p)
            if gain > 0:
                break
            mu *= 6
        else:
            break
        mu = max(mu / 4, floor) if miss < 0.3 * gain else mu * 3 if miss > gain else mu
        x, slots, best = new, p.slots, (best[0] - gain, new, p.slots)
        if gain < 2e-3 * best[0]:
            break
    return best[1], {s.name: s.q_idx for s in best[2]}


def _apply_refit(st: State, params: Params, slots: list[Slot], solve, objective) -> bool:
    """Runs a refit and keeps it only if the true objective of the quantised file falls."""
    index = torch.cat([torch.arange(s.offset, s.offset + s.size) for s in slots]).to(st.device)
    old, steps, floors = params.flat, {s.name: s.q_idx for s in slots}, list(st.floors)
    before = objective()
    x, chosen = solve(index)
    for name, qi in chosen.items():
        params.set_q(name, qi)
    params.flat = old.index_copy(0, index, x.to(old))
    if params is st.ctx:
        st.calibrate()
    if objective() < before:
        return True
    params.flat, st.floors = old, floors
    for name, qi in steps.items():
        if qi is not None:
            params.set_q(name, qi)
    return False


# ---- context model ---------------------------------------------------------------------------------------------------
def _dhswish(z: Tensor) -> Tensor:
    return ((2 * z + 3) / 6 * (z > -3)).masked_fill(z >= 3, 1.0)


@torch.no_grad()
def _context_curvature(st: State, slots: list[Slot], w: dict[str, Tensor], seed: int, per_plane: int = 32768) -> Tensor:
    """Expected Fisher information of the coded bits with respect to the weights of the context model."""
    arm, ly, P = st.arm, st.synth.layout, st.cfg.planes
    s = arm.normalise(st.lat)
    detail, causal = arm.context(s, w)
    at = dict(zip([t.name for t in slots], np.cumsum([0] + [t.size for t in slots]).tolist()))
    n = sum(t.size for t in slots)
    A = torch.zeros(n, n, device=st.device, dtype=torch.float64 if st.device.type != "mps" else torch.float32)
    gen = torch.Generator().manual_seed(seed)
    planes = ly.split(s)
    offs = torch.arange(-8, 9, device=st.device, dtype=torch.float32)[:, None]
    gain, bias = w["gain"], w["bias"]
    for p in range(P):
        head, size = int(p < 3), ly.sizes[p]
        first, second = (("arm_c", "arm_h0"), ("arm_m", "arm_h1"))[head]
        inputs, base, ifce_at = ((causal, ly.offset[3], 17), (detail, 0, 0))[head]
        pick = torch.randperm(size, generator=gen)[:per_plane] if size > per_plane else torch.arange(size)
        for part in pick.split(16384):
            part = part.to(st.device)
            c = inputs[:, ly.offset[p] - base + part]
            m = c.shape[1]
            z1 = torch.addmm(w[first + "_b1"][:, None], w[first + "_w1"].t(), c)
            h1 = F.hardswish(z1)
            z2 = torch.addmm(w[second + "_b2"][:, None], w[second + "_w2"].t(), h1)
            h2 = h1 + F.hardswish(z2)
            J = torch.zeros(2, n, m, device=st.device)
            scale = float(gain[p] * arm.inv[p])
            out = []
            for r, (skip, last, k) in enumerate(
                ((first + "_sm", second + "_wm", scale), (first + "_sl", second + "_wl", 1.0))
            ):
                e2 = w[last][:, None] * _dhswish(z2)
                e1 = (w[last][:, None] + w[second + "_w2"] @ e2) * _dhswish(z1)
                ec = w[skip][ifce_at : ifce_at + 3, None] + w[first + "_w1"][ifce_at : ifce_at + 3] @ e1
                put = lambda name, v: J[r, at[name] : at[name] + v.shape[0]].copy_(v * k)
                put(first + "_w1", (c[:, None] * e1[None]).flatten(0, 1))
                put(first + "_b1", e1)
                put(skip, c)
                put(second + "_w2", (h1[:, None] * e2[None]).flatten(0, 1))
                put(second + "_b2", e2)
                put(last, h2)
                J[r, at["bo"] + 2 * head + r] = k
                J[r, at["ifce_b"] + 3 * p : at["ifce_b"] + 3 * p + 3] = ec * k
                yy, xx = torch.div(part, ly.shapes[p][1], rounding_mode="floor"), part % ly.shapes[p][1]
                o = at["ifce_w"] + st.cfg.ifce_offset(p)
                for i, q in enumerate(range(p + 1, P)):
                    sh = st.cfg.scale_of[q] - st.cfg.scale_of[p]
                    J[r, o + 3 * i : o + 3 * i + 3] = ec * planes[q][yy >> sh, xx >> sh] * k
                out.append(w["bo"][head, r] + w[skip] @ c + w[last] @ h2)
            mu, lb = out[0] * scale, (out[1] + bias[p]).clamp(LOG_SCALE_MIN, LOG_SCALE_MAX)
            # expected outer product of the score over the symbols around the mean, on a grid that widens with the scale
            wide = torch.ceil(torch.exp(lb) / 2).clamp(min=1)
            y = torch.round(mu) + offs * wide
            with torch.enable_grad():
                mm, ll = mu.expand_as(y).clone().requires_grad_(), lb.expand_as(y).clone().requires_grad_()
                nll = LaplaceBits.apply(y, mm, ll, y, LOG_SCALE_MIN)
                dm, dl = torch.autograd.grad(nll.sum(), (mm, ll))
            prob = torch.exp2(-nll) * wide * math.log(2.0) * (size / len(pick))
            f11, f12, f22 = (prob * dm * dm).sum(0) + 1e-9, (prob * dm * dl).sum(0), (prob * dl * dl).sum(0)
            l11 = f11.sqrt()
            l21 = f12 / l11
            l22 = (f22 - l21 * l21).clamp(min=1e-9).sqrt()
            for K in (l11 * J[0] + l21 * J[1], l22 * J[1]):
                A += (K @ K.t()).to(A)
    return A


def refit_context(st: State, iters: int = 3) -> bool:
    """Newton refit of the context model on the fixed integer latents. Both heads at once, since they share tensors."""
    slots = [s for s in st.ctx.slots.values() if s.name not in ("gain", "bias")]
    s, q = st.arm.normalise(st.lat), st.lat
    if not bool(q.any()):
        return False
    full = st.ctx.quantised()
    fixed = {k: v for k, v in st.ctx.views(full).items() if k in ("gain", "bias")}

    def nll(flat):
        w = st.ctx.views(flat) | fixed
        return st.arm.bits(st.arm(s, w), w, q, q).sum()

    def solve(index):
        place = lambda x: full.index_copy(0, index, x)

        def grad(x):
            x = x.detach().requires_grad_()
            nll(place(x)).backward()
            return x.grad

        loss = torch.no_grad()(lambda x: nll(place(x)))
        start = min((full[index], st.ctx.flat[index]), key=lambda x: float(loss(x)))
        curvature = lambda x, i: _context_curvature(st, slots, st.ctx.views(place(x)) | fixed, i)
        return newton_refit(start, full[index], slots, loss, grad, curvature, 1.0, 6.0, iters)

    own = lambda: (
        exact_sum(st.cell_bits()) + sum(spec.weight_bits(st.ctx.ints(s.name))[0] for s in slots if s.q_idx is not None)
    )
    return _apply_refit(st, st.ctx, slots, solve, own)


# ---- synthesis -------------------------------------------------------------------------------------------------------
def _windows(x: Tensor, k: int) -> Tensor:
    """[..., h, w] to [k * k, ..., h - k + 1, w - k + 1]: every k x k neighbourhood, taps in raster order."""
    return x.unfold(-2, k, 1).unfold(-2, k, 1).flatten(-2).movedim(-1, 0)


def _filter(kernel: Tensor, s: Tensor, out: Tensor | None = None) -> Tensor:
    """Pixel-dependent k x k filters: kernel [k*k, B, c, h, w] on s [n, B, h+k-1, w+k-1] gives [n, B, c, h, w]."""
    k, (h, w) = math.isqrt(len(kernel)), kernel.shape[-2:]
    for t, tap in enumerate(kernel):
        part = s[:, :, None, t // k : t // k + h, t % k : t % k + w]
        out = part * tap if out is None else out.addcmul_(part, tap)
    return out


class _Stage:
    """Values of one gated depthwise stage, and how its hidden channels answer to weights and inputs."""

    def __init__(self, x: Tensor, w: dict[str, Tensor], tag: str, gate_x: Tensor | None = None, pad: bool = True):
        first, gate, d = "a" + tag, "g" + tag, "d" + tag
        self.names, self.x, self.gate_x = (first, gate, d), x, x if gate_x is None else gate_x
        self.k, self.pad, self.d = math.isqrt(w[d].shape[1]), pad, w[d]
        value = pointwise(x, w[first], w[first + "b"])
        self.gated = gate in w
        g = pointwise(self.gate_x, w[gate], w[gate + "b"]) if self.gated else torch.ones_like(value)
        self.act, self.through = F.hardswish(value), _dhswish(value) * g  # change of t per change of gate and of value
        self.t = self.act * g
        dw = self.local(self.wide(self.t)) + w[d + "b"][:, None, None]
        self.slope, crop = _dhswish(dw), 0 if pad else self.k // 2
        self.inner = lambda a: a[..., crop : a.shape[-2] - crop, crop : a.shape[-1] - crop]
        self.h = self.inner(self.t) + F.hardswish(dw)

    def local(self, a: Tensor) -> Tensor:
        return F.conv2d(a, self.d.view(len(self.d), 1, self.k, self.k), groups=len(self.d))

    def wide(self, a: Tensor) -> Tensor:
        return F.pad(a, (self.k // 2,) * 4, mode="replicate") if self.pad else a

    def by_weight(self, j: int) -> tuple[list[tuple[str, int, int]], Tensor]:
        """Change of hidden channel j by each weight that feeds it: ([(tensor, first element, count)], fields)."""
        one = lambda x: torch.cat((x, torch.ones_like(x[:, :1])), 1).transpose(0, 1)
        (first, gate, d), n, m = self.names, self.x.shape[1], self.gate_x.shape[1]
        s = one(self.x) * self.through[:, j]
        rows = [(first, j * n, n), (first + "b", j, 1)]
        if self.gated:
            s, rows = torch.cat((s, one(self.gate_x) * self.act[:, j])), rows + [(gate, j * m, m), (gate + "b", j, 1)]
        around = self.wide(s)
        s = self.inner(s) + self.slope[:, j] * F.conv2d(
            around.flatten(0, 1)[:, None], self.d[j].view(1, 1, self.k, self.k)
        ).view(*s.shape[:2], *self.h.shape[-2:])
        taps = _windows(self.wide(self.t[:, j]), self.k)
        return rows + [(d, j * self.k**2, self.k**2), (d + "b", j, 1)], torch.cat(
            (s, self.slope[:, j] * taps, self.slope[:, j][None])
        )

    def by_input(self, out: Tensor, first: Tensor, gate: Tensor | None) -> Tensor:
        """Filters from each input field to each output, [taps, B, outputs, h, w, inputs].

        out is [B, outputs, hidden, h, w]; first and gate are the columns of the weights that belong to the inputs.
        """
        kernel = self.slope[None] * self.d.t()[:, None, :, None, None]
        kernel[self.k**2 // 2] += 1.0
        total = torch.einsum(
            "bcihw,tbihw,tbihw,iu->tbchwu", out, kernel, _windows(self.wide(self.through), self.k), first
        )
        if gate is not None:
            total += torch.einsum(
                "bcihw,tbihw,tbihw,iu->tbchwu", out, kernel, _windows(self.wide(self.act), self.k), gate
            )
        return total


@torch.no_grad()
def synthesis_jacobian(
    synth: KinoSynth, w: dict[str, Tensor], lin2: Tensor, own: Tensor, lin1: Tensor, size: tuple[int, int], put
):
    """Exact derivative of the unclipped picture by every weight except the interpolation taps and the preview head.

    Calls put(tensor, first element, [n, B, 3, H, W]). Written out by hand because the network is sparse in its weights:
    nearly all of them act through one hidden channel, so a weight costs one scalar field and a small pixel-dependent
    filter instead of a pass through the network.
    """
    cfg, dev = synth.cfg, own.device
    lum = torch.tensor(LUMA, device=dev, dtype=own.dtype)
    ones = lambda a: torch.ones_like(a[:, :1])
    if cfg.q_ch:
        q = _Stage(lin2, w, "2")
        lin1 = torch.cat((lin1, bilinear(pointwise(q.h, w["v2"], w["v2b"]), lin1.shape[-2:])), 1)
    h = _Stage(lin1, w, "1")
    x0, mix = synth.canvas(own, pointwise(h.h, w["v1"], w["v1b"]), w, size)
    f = _Stage(x0, w, "0", x0[:, 4:], pad=False)
    before = pointwise(f.h, w["w2"], w["w2b"])
    late = torch.cat((F.hardswish(before), f.inner(x0), ones(f.h)), 1).transpose(
        0, 1
    )  # everything w3, ws and b3 multiply
    base = pointwise(late[:-1].transpose(0, 1), torch.cat((w["w3"], w["ws"]), 1), w["b3"])
    luma = torch.einsum("bchw,c->bhw", base, lum)
    edges = F.conv2d(luma[:, None], w["dy"].view(4, 1, 3, 3))  # [B, 4, H, W]
    sharpen = torch.einsum("bkhw,kt->tbhw", mix, w["dy"])[:, :, None]
    finish = lambda d: d[..., 1:-1, 1:-1] + _filter(sharpen, torch.einsum("nbchw,c->nbhw", d, lum))
    grey = lambda s: s[:, :, None].expand(-1, -1, 3, -1, -1)
    # late linear layers and the luma filters
    crop, soft = late[..., 1:-1, 1:-1], _filter(sharpen, late)
    for c in range(3):
        d = lum[c] * soft.expand(-1, -1, 3, -1, -1)
        d[:, :, c] += crop
        put("w3", 8 * c, d[:8]), put("ws", 12 * c, d[8:20]), put("b3", c, d[20:])
    hidden = torch.cat((f.h, ones(f.h)), 1).transpose(0, 1)
    slope = _dhswish(before)
    for k in range(8):
        d = finish((hidden * slope[:, k])[:, :, None] * w["w3"][:, k].view(3, 1, 1))
        put("w2", k * cfg.f_ch, d[:-1]), put("w2b", k, d[-1:])
    for k in range(4):
        put("dy", 9 * k, grey(_windows(luma, 3) * mix[:, k]))
        (
            put("dya", 8 * k, grey(x0[:, 4:, 2:-2, 2:-2].transpose(0, 1) * edges[:, k])),
            put("dyab", k, grey(edges[None, :, k])),
        )
    # full-resolution stage
    colour = torch.einsum("ck,bkhw,ki->bcihw", w["w3"], slope, w["w2"])
    for j in range(cfg.f_ch):
        rows, s = f.by_weight(j)
        d = finish(s[:, :, None] * colour[:, :, j])
        for (name, first, _), part in zip(rows, d.split([r[2] for r in rows])):
            put(name, first, part)
    # fields that enter as one of the 12 inputs of that stage
    kernel = f.by_input(colour, w["a0"], F.pad(w["g0"], (4, 0)) if cfg.cross_gate else None)
    kernel[4] += w["ws"].view(3, 1, 1, 12)
    for m in range(4):
        s = synth.patterns(
            own[:, m : m + 1], torch.eye(36, device=dev, dtype=own.dtype).view(1, 36, 6, 6), size, 1
        ).transpose(0, 1)
        put("atom", 36 * m, finish(_filter(kernel[..., m], s)))
    up = lambda s, hw: F.pad(bilinear(s, hw), (2, 2, 2, 2), mode="replicate")

    def from_half(s: Tensor, v: Tensor) -> Tensor:
        """Half-resolution fields s [n, B, h, w] that enter the eight features with weights v."""
        s = up(s, size)
        return finish(_filter(kernel[..., 4:] @ v, s)) + grey(
            s[..., 2:-2, 2:-2] * torch.einsum("bkhw,k->bhw", edges, w["dya"] @ v)
        )

    unit = torch.eye(8, device=dev, dtype=own.dtype)
    hidden = torch.cat((h.h, ones(h.h)), 1).transpose(0, 1)
    for c in range(8):
        d = from_half(hidden, unit[c])
        put("v1", c * cfg.h_ch, d[:-1]), put("v1b", c, d[-1:])
    for j in range(cfg.h_ch):
        rows, s = h.by_weight(j)
        for (name, first, _), part in zip(rows, from_half(s, w["v1"][:, j]).split([r[2] for r in rows])):
            put(name, first, part)
    if not cfg.q_ch:
        return
    # fields that enter as one of the eight quarter-resolution features change all eight half-resolution features
    spread = h.by_input(
        w["v1"][None, :, :, None, None].expand(len(own), -1, -1, *own.shape[-2:]), w["a1"][:, -8:], w["g1"][:, -8:]
    )

    def from_quarter(s: Tensor, v: Tensor) -> Tensor:
        s = _filter(spread @ v, up(s, own.shape[-2:]))  # [n, B, 8, h, w]
        n, s = len(s), up(s.flatten(0, 1), size)
        t = pointwise(s, w["a0"][:, 4:]).view(n, -1, cfg.f_ch, *s.shape[-2:]) * f.through
        if f.gated:
            t.addcmul_(pointwise(s, w["g0"]).view_as(t), f.act)
        d = (f.inner(t) + f.slope * f.local(t.flatten(0, 1)).view(n, *f.slope.shape))[:, :, None]
        s = f.inner(s)
        out = pointwise(s, w["ws"][:, 4:]).view(n, -1, 3, *s.shape[-2:])
        for j in range(cfg.f_ch):
            out.addcmul_(d[:, :, :, j], colour[:, :, j])
        return finish(out) + grey(
            torch.einsum("nbuhw,bkhw,ku->nbhw", s.view(n, -1, 8, *s.shape[-2:])[..., 1:-1, 1:-1], edges, w["dya"])
        )

    hidden = torch.cat((q.h, ones(q.h)), 1).transpose(0, 1)
    for c in range(8):
        d = from_quarter(hidden, unit[c])
        put("v2", c * cfg.q_ch, d[:-1]), put("v2b", c, d[-1:])
    for j in range(cfg.q_ch):
        rows, s = q.by_weight(j)
        for (name, first, _), part in zip(rows, from_quarter(s, w["v2"][:, j]).split([r[2] for r in rows])):
            put(name, first, part)


@torch.no_grad()
def _synthesis_curvature(st: State, t: Terms, slots: list[Slot], place, x: Tensor, pixels: int, seed: int) -> Tensor:
    """Gauss-Newton matrix of the MSE, chroma and block-SSIM terms on sampled windows."""
    synth, w, dev, n = st.synth, st.net.views(place(x)), st.device, len(x)
    lin2, own, lin1 = synth.pyramid(st.lat, w)
    H, W = synth.hw[0]
    inner, margin = 16, 4
    cells = (inner + 2 * margin) // 4  # side of a window at quarter resolution
    alpha = torch.ones_like(st.target[:, :1]) if st.dist.alpha is None else st.dist.alpha
    parts, size, cut = (lin2, own, lin1, st.target, alpha), (H, W), slice(0, None)
    if H * W > pixels and min(H, W) // 4 > cells:
        # Many small windows on an even, shifted pattern: the matrix has to see every kind of content in the picture.
        # Their inner parts lie on the 8 x 8 block grid, so windows start on odd cells.
        spots = np.arange(pixels // inner**2)[:, None] * (0.7548776662466927, 0.5698402909980532)
        spots = (spots + np.random.default_rng(seed).random(2)) % 1
        ys, xs = ((s * ((side // 4 - cells + 1) // 2)).astype(int) * 2 + 1 for s, side in zip(spots.T, (H, W)))
        crop = lambda a, k: torch.cat(
            [a[..., y * k : (y + cells) * k, xx * k : (xx + cells) * k] for y, xx in zip(ys, xs)]
        )
        parts = tuple(crop(a, k) for a, k in zip(parts, (1, 2, 2, 4, 4)))
        size, cut = (4 * cells, 4 * cells), slice(margin, margin + inner)
    at = {s.name: o for s, o in zip(slots, np.cumsum([0] + [s.size for s in slots]).tolist())}
    A, lum, seen = torch.zeros(n, n, device=dev), torch.tensor(LUMA, device=dev), 0
    weigh = lambda M, k: A.add_(M @ M.t(), alpha=k)
    step = max(
        1, int((6e8 if dev.type == "cuda" else 6e7) // (3 * n * size[0] * size[1]))
    )  # windows whose Jacobian is held at once
    for i in range(0, len(parts[0]), step):
        l2, ow, l1, tgt, al = (a[i : i + step] for a in parts)
        rgb = synth.full(ow, synth.features(l2, l1, w)[1], w, size)[..., cut, cut]
        tgt, al = tgt[..., cut, cut], al[..., cut, cut]
        live, J = ((rgb > 0) & (rgb < 1)) * al, rgb.new_zeros(n, *rgb.shape)  # clipped values have no gradient

        def put(name: str, first: int, d: Tensor):
            if name in at:
                torch.mul(d[..., cut, cut], live, out=J[at[name] + first : at[name] + first + len(d)])

        with torch.backends.nnpack.flags(enabled=False):  # on a CPU the plain kernels are several times faster here
            synthesis_jacobian(synth, w, l2, ow, l1, size, put)
        seen += tgt[:, 0].numel()
        y = torch.einsum("nbchw,c->nbhw", J, lum)
        weigh(J.flatten(1), 2.0 * t.mse / 3.0)
        if t.chroma:
            weigh(((J[:, :, 2] - y) / 1.772).flatten(1), t.chroma)
            weigh(((J[:, :, 0] - y) / 1.402).flatten(1), t.chroma)
        hb, wb = y.shape[-2] // 8 * 8, y.shape[-1] // 8 * 8
        if t.ssim and hb and wb:
            blocks = lambda a: (
                a[..., :hb, :wb].unflatten(-1, (-1, 8)).unflatten(-3, (-1, 8)).transpose(-3, -2).flatten(-2)
            )
            a, b, jy = *(blocks(torch.einsum("bchw,c->bhw", v, lum)) for v in (rgb.clamp(0, 1), tgt)), blocks(y)
            wm, wv = 1 / (a.mean(-1) ** 2 + b.mean(-1) ** 2 + 1e-4), 1 / (a.var(-1) + b.var(-1) + 9e-4)
            jm = jy.mean(-1)
            weigh(
                torch.cat(
                    ((jm * wm.sqrt())[..., None], (jy - jm[..., None]) * (wv.sqrt() / math.sqrt(63))[..., None]), -1
                ).flatten(1),
                128.0 * t.ssim,
            )
    return A / seen


def refit_synthesis(
    st: State, iters: int = 2, pixels: int = 65536, dist: Distortion | None = None, lam: float | None = None
) -> bool:
    """Newton refit of the synthesis network on the fixed integer latents, clipping like the decoder.

    The interpolation taps are left alone (they are already optimal) and the preview head is solved separately.
    """
    dist, price, net = dist or st.dist, (lam or st.lam) / st.px, st.net
    slots = [s for s in net.slots.values() if s.name not in ("up", "r4", "r4b")]
    full, lat = net.quantised(), st.lat

    def solve(index):
        place = lambda x: full.index_copy(0, index, x)
        value = lambda x: dist(st.synth(lat, net.views(place(x)))[0], hard_clamp=True)

        def grad(x):
            x = x.detach().requires_grad_()
            value(x).backward()
            return x.grad

        loss = torch.no_grad()(value)
        start = min((full[index], net.flat[index]), key=lambda x: float(loss(x)))
        return newton_refit(
            start,
            full[index],
            slots,
            loss,
            grad,
            lambda x, i: _synthesis_curvature(st, dist.terms, slots, place, x, pixels, i),
            price,
            1.2e-5,
            iters,
        )

    @torch.no_grad()
    def own():
        return float(dist(st.rgb()[0])) + price * sum(
            spec.weight_bits(net.ints(s.name))[0] for s in slots if s.q_idx is not None
        )

    return _apply_refit(st, net, slots, solve, own)


# ---------------------------------------------------------------------------------------------------------------------
# Rate-distortion optimised quantisation of the latents
# ---------------------------------------------------------------------------------------------------------------------
class Rdoq:
    """Moves latents by one step on all planes, for any differentiable distortion.

    propose  Sites are visited on lattices so coarse that no two sites share an affected cell: the symbol itself, the
             cells that use it as context, and every finer plane it conditions. The direction of each move comes from
             what is known already. One run of the context model then gives the exact dR of all moves of the lattice,
             and those with g d + H d^2 / 2 + lambda dR < 0 are made. g comes from autograd through the quantised
             decoder, H from probes at the true step size, and after each lattice g is updated with the plane's
             measured 9 x 9 Hessian stencil.
             Two parts of dR are approximate. In the top row of a causal tile, where borders repeat, two sites can
             share a cell. And the effect of coarse planes on distant ones is computed once per round, not after
             every move.
    verify   a second gradient g' with all proposals applied. A move stays only if (g + g') d / 2 + lambda dR < 0, which
             charges it for half of its interaction with all the others. Without this step slow errors are repaired
             many times over.

    Detail planes have no causal successors of their own, so their sweeps need only the planes decoded after them.
    """

    REACH = 4  # radius of the Hessian stencil

    def __init__(self, st: State, dist: Distortion, lam: float, log=None):
        self.st, self.dist, self.lam, self.log = st, dist, lam, log or (lambda *_: None)
        self.ly, self.P, self.px = st.synth.layout, st.cfg.planes, st.px
        self.H: Tensor | None = None
        self.readers: dict[int, Tensor] = {}
        self.refresh()

    def refresh(self):
        st, self.far = self.st, {}
        self.w, self.aw, self.cal = st.net.views(st.net.quantised()), st.ctx.views(st.ctx.quantised()), st.calibration()
        with torch.no_grad():
            self.mix = st.arm.ifce_matrix(self.aw)

    def grad(self, q: Tensor) -> Tensor:
        q = q.detach().requires_grad_()
        with torch.enable_grad():
            d = self.dist(self.st.synth(q, self.w)[0])
        return torch.autograd.grad(d, q)[0]

    def objective(self, q: Tensor) -> tuple[float, float, float]:
        with torch.no_grad():
            d = float(self.dist(self.st.synth(q, self.w)[0]))
        bits = exact_sum(self.st.cell_bits(q))
        return d + self.lam * bits / self.px, d, bits

    # ---- curvature
    def curvature(self, q: Tensor):
        """Diagonal and stencil of the Hessian per plane, from random-sign probes. Planes far apart share a probe."""
        ly, R = self.ly, self.REACH
        g0, gen = self.grad(q), torch.Generator().manual_seed(7)
        z = torch.randint(0, 2, (ly.total,), generator=gen).to(q) * 2 - 1
        num, hit = torch.zeros_like(q), torch.zeros_like(q)
        stencil = [q.new_zeros(2 * R + 1, 2 * R + 1) for _ in range(self.P)]
        groups = [[p for p in range(self.P) if (p if p < 5 else (p - 5) % 3) == k] for k in range(5)]
        for group in groups:
            for cy, cx in ((0, 0), (2, 2), (1, 4)):
                mask = torch.zeros_like(q)
                for p in group:
                    ly.split(mask)[p][cy::4, cx::5] = 1.0
                move = mask * z
                dg = self.grad(q + move) - g0
                num += dg * move
                hit += mask
                for p in group:
                    a, b = ly.split(dg)[p], ly.split(move)[p]
                    pad = F.pad(a, (R, R, R, R)).unfold(0, 2 * R + 1, 1).unfold(1, 2 * R + 1, 1)
                    stencil[p] += torch.einsum("hwij,hw->ij", pad, b)
        k = torch.tensor([1.0, 2, 3, 4, 3, 2, 1], device=q.device)
        k = torch.outer(k, k)[None, None]
        spread = lambda a: F.conv2d(a[None, None], k, padding=3)[0, 0]
        H = []
        for a, n in zip(ly.split(num), ly.split(hit)):
            known = n > 0
            floor = 0.1 * a[known].abs().median().clamp(min=1e-20)
            a = a.clamp(min=float(floor)) * known
            H.append(
                torch.where(known, a, spread(a) / spread(known.to(a)).clamp(min=1e-6)).clamp(min=float(floor)).view(-1)
            )
        self.H = torch.cat(H)
        self.K = [(s / s[R, R].clamp(min=1e-30)).clamp(-1, 1) for s in stencil]

    # ---- cached rates
    def load(self, q: Tensor):
        """Working copies of the latents, context values, inter-plane features and costs."""
        self.q = q.clone()
        self.s = self.st.arm.normalise(self.q)
        self.f = list(self.st.arm.ifce_planes(self.s, self.aw))
        self.cost: list[Tensor | None] = [None] * self.P
        self.sym: list = [None] * self.P

    def span(self, p: int) -> slice:
        return slice(self.ly.offset[p], self.ly.offset[p + 1])

    def evaluate(self, p: int, values: Tensor, f: Tensor) -> tuple[tuple[Tensor, Tensor, Tensor], Tensor]:
        """Symbol parameters of plane p in the present context, and the cost of `values` with them."""
        g, b, floor = self.cal[p]
        sym = self.st.arm.symbols(self.st.arm.plane(p, self.s, f, self.aw), p, g, b)
        return sym, self.st.arm.coded_bits(values, sym, floor)

    def current(self, p: int) -> Tensor:
        if self.cost[p] is None:
            self.sym[p], self.cost[p] = self.evaluate(p, self.q[self.span(p)], self.f[p])
        return self.cost[p]

    def enlarge(self, d: Tensor, p: int, r: int) -> Tensor:
        """Repeats every cell of plane p over the cells of the finer plane r below it."""
        k = 1 << (self.st.cfg.scale_of[p] - self.st.cfg.scale_of[r])
        (h, w), d = self.ly.shapes[r], d.view(self.ly.shapes[p])
        return d.repeat_interleave(k, 0)[:h].repeat_interleave(k, 1)[:, :w] if k > 1 else d

    def spread(self, delta: Tensor, p: int, r: int) -> Tensor:
        """Effect of a change of plane p's context values on the features of the finer plane r."""
        return self.mix[r, p].view(3, 1, 1) * self.enlarge(delta, p, r)

    def pool(self, delta: Tensor, p: int, r: int) -> Tensor:
        """Cost change of plane r summed over the cells below each cell of plane p."""
        k = 1 << (self.st.cfg.scale_of[p] - self.st.cfg.scale_of[r])
        (h, w), d = self.ly.shapes[p], delta.view(self.ly.shapes[r])
        if k == 1:
            return d
        return F.pad(d, (0, w * k - d.shape[1], 0, h * k - d.shape[0])).view(h, k, w, k).sum((1, 3))

    def value(self, q: Tensor, p: int) -> Tensor:
        return (q * self.ly.norm[p]).clamp(-64.0, 64.0)

    def readers_of(self, p: int) -> Tensor:
        """[20, cells] of a causal plane: the site of each lattice that a cell is or reads, else the number of cells."""
        if p not in self.readers:
            h, w = self.ly.shapes[p]
            n, a = h * w, self.ly.offset[p] - self.st.arm.first
            cell = torch.arange(n, dtype=torch.int32, device=self.q.device)
            lattice = torch.div(cell, w, rounding_mode="floor") % 4 * 5 + cell % w % 5
            # MPS can corrupt long int32 vectors in constant_pad_nd. Append the
            # no-reader sentinel explicitly so every scatter index stays in 0..20.
            lattice = torch.cat((lattice, lattice.new_full((1,), 20)))
            out = torch.full((21, n), n, dtype=torch.int32, device=self.q.device)
            for tap in (*(self.st.arm.own[:, a : a + n] - a).clamp(max=n), cell):  # the cell itself comes last and wins
                out.scatter_(0, lattice.index_select(0, tap)[None].long(), tap[None])
            self.readers[p] = out[:20]
        return self.readers[p]

    @torch.no_grad()
    def distant(self, p: int) -> Tensor:
        """[2, cells of p] bits that a step down or up costs the planes which see p only through one feature.

        Each of their cells depends on one cell of p, so a single run of the context model covers all steps.
        """
        if p not in self.far:
            here, now, out = self.q[self.span(p)], self.s[self.span(p)], []
            for d in (-1.0, 1.0):
                shift, total = self.value(here + d, p) - now, torch.zeros(self.ly.shapes[p], device=here.device)
                for r in range(p - 1):
                    moved = self.evaluate(r, self.q[self.span(r)], self.f[r] + self.spread(shift, p, r))[1]
                    total = total + self.pool(moved - self.current(r), p, r)
                out.append(total.view(-1))
            self.far[p] = torch.stack(out)
        return self.far[p]

    # ---- search
    @torch.no_grad()
    def propose(self, p: int, lattices: list[int], g: Tensor) -> list[tuple[Tensor, Tensor, Tensor]]:
        """Visits some lattices of plane p. Returns [(cell index, step, bits)] with step 0 where nothing moves."""
        arm, dev, span, (h, w) = self.st.arm, self.q.device, self.span(p), self.ly.shapes[p]
        n, causal, scale, floor = h * w, p >= 3, self.lam / self.px, self.cal[p][2]
        ny, nx = (4, 5) if causal else (3, 3)
        near = [p - 1] if p >= 4 else list(range(p))  # planes whose context reaches beyond the co-located cell
        far = self.distant(p) if p >= 4 else None
        q, s, H, g = self.q[span], self.s[span], self.H[span], g[span].clone()  # q and s are views of the state
        root, kernel, start = H.sqrt(), self.K[p].flip(0, 1)[None, None], s.clone()
        for r in (p, *near):
            self.current(r)
        out = []
        for lattice in lattices:
            cy, cx = divmod(lattice, nx)
            if cy >= h or cx >= w:
                continue
            site = (torch.arange(cy, h, ny, device=dev)[:, None] * w + torch.arange(cx, w, nx, device=dev)).view(-1)
            here, slope, sym = q[site], g[site], [a[site] for a in self.sym[p]]
            own = torch.stack([arm.coded_bits(here + d, sym, floor) for d in (-1.0, 1.0)])
            known = own if far is None else own + far[:, site]
            up = 2.0 * slope + scale * (known[1] - known[0]) < 0
            pick = lambda pair: torch.where(up, pair[1], pair[0])
            step = up * 2.0 - 1.0

            # the whole lattice moves
            before, move = s.clone(), torch.zeros(n, device=dev).index_copy_(0, site, step)
            s.copy_(self.value(q + move, p))
            trial = {r: self.evaluate(r, self.q[self.span(r)], self.f[r] + self.spread(s - before, p, r)) for r in near}
            if causal:
                owner = self.readers_of(p)[lattice]
                trial[p] = self.evaluate(p, q + move, self.f[p])
                bits = torch.zeros(n + 1, device=dev).index_add_(0, owner, trial[p][1] - self.cost[p])[site]
                bits = bits if far is None else bits + pick(far[:, site])
            else:
                bits = pick(own) - self.cost[p][site]
            if near:
                around = sum(self.pool(trial[r][1] - self.cost[r], p, r) for r in near)
                bits = bits + 9.0 * F.avg_pool2d(around[None, None], 3, 1, 1).view(-1)[site]
            step = step * (slope * step + 0.5 * H[site] + scale * bits < 0)

            # the moves that pay stay
            move = torch.zeros(n, device=dev).index_copy_(0, site, step)
            q += move
            s.copy_(self.value(q, p))
            grown = F.max_pool2d(move.abs().view(1, 1, h, w), 3, 1, 1)[0, 0]
            for r, (new, cost) in trial.items():
                near_moves = F.pad(move, (0, 1)).index_select(0, owner) if r == p else self.enlarge(grown, p, r)
                taken = near_moves.reshape(-1) != 0
                self.cost[r] = torch.where(taken, cost, self.cost[r])
                self.sym[r] = tuple(torch.where(taken, a, b) for a, b in zip(new, self.sym[r]))
            for r in near:
                self.f[r] = self.f[r] + self.spread(s - before, p, r)
            if not causal:
                self.cost[p][site] = torch.where(step != 0, pick(own), self.cost[p][site])
            g += root * F.conv2d((root * move).view(1, 1, h, w), kernel, padding=self.REACH).view(-1)
            out.append((site + span.start, step, bits))
        for r in range(p - 1) if p >= 4 else ():
            self.f[r] = self.f[r] + self.spread(s - start, p, r)
            self.cost[r] = None
        return out

    def sweep(self, q: Tensor, planes: list[int], groups: int = 4) -> tuple[Tensor, int, int]:
        """One round over `planes`: every lattice once, with a fresh pair of gradients per group."""
        proposed = kept = 0
        order, self.far = [(i * 7) % 20 for i in range(20)], {}
        for i in range(groups):
            g = self.grad(q)
            self.load(q)
            for p in planes if i == 0 else ():
                if p >= 4:
                    self.distant(p)
            moves = []
            for p in sorted(planes, reverse=True):
                if p >= 3:
                    lattices = [(c + 3 * p) % 20 for c in order[i::groups]]
                else:
                    lattices = [(c * 4 + p) % 9 for c in range(i, 9, groups)]
                moves += self.propose(p, lattices, g)
            if not moves:
                continue
            at, step, bits = (torch.cat(x) for x in zip(*moves))
            g2 = self.grad(self.q)
            back = (0.5 * (g[at] + g2[at]) * step + self.lam / self.px * bits >= 0) & (step != 0)
            q = self.q.index_add(0, at, -step * back)
            proposed += int((step != 0).sum())
            kept += int((step != 0).sum() - back.sum())
        return q, proposed, kept


def refine(
    st: State,
    mode: str = "perceptual",
    schedule: tuple[str, ...] = ("coarse", "all", "all"),
    target_bits: float | None = None,
    search: Rdoq | None = None,
    log=None,
    target_s2: float | None = None,
    max_bits: float | None = None,
) -> Rdoq:
    """Re-quantises the latents in place and returns the search for later passes.

    psnr        MSE + SSIM at the training lambda: rate and distortion both fall.
    perceptual  adds SSIMULACRA2, XCN, XCN_L4 peak, HfSharp and chroma terms. Those need a larger lambda for the same
                size, by a factor that differs per picture, so the first call steers lambda until the latents cost what
                they cost before (or until `target_s2` is reached when closed-loop quality targeting is enabled).
    With target_bits lambda is steered to that cost instead, in as many extra rounds as it takes. Lambda never changes
    inside a round, and a round that raises the objective is undone.
    """
    if mode not in ("perceptual", "psnr"):
        raise ValueError(f"unknown RDOQ mode {mode}")
    hold = search is None and mode == "perceptual"
    if search is None:
        if hold:
            t = st.dist.terms
            merged = replace(
                t,
                s2=max(t.s2, PERCEPTUAL["s2"]),
                xcn=max(t.xcn, PERCEPTUAL["xcn"]),
                xcn_peak=max(t.xcn_peak, PERCEPTUAL["xcn_peak"]),
                hf_sharp=max(t.hf_sharp, PERCEPTUAL["hf_sharp"]),
                chroma=max(t.chroma, PERCEPTUAL["chroma"]),
            )
            dist = Distortion(st.target, merged, st.alpha)
            already_psy = t.s2 > 0 or t.xcn > 0
            search = Rdoq(st, dist, st.lam * (1.15 if already_psy else 1.6), log)
        else:
            search = Rdoq(st, st.dist, st.lam, log)
    else:
        search.refresh()
    q = torch.round(st.lat)
    if search.H is None:
        search.curvature(q)
    j, d, bits = search.objective(q)
    goal = target_bits or (None if target_s2 else (bits if hold else None))
    # A ceiling alone must never spend spare bits on an under-budget pass.
    if max_bits and goal is not None:
        goal = min(goal, max_bits)
    slack, extra, power, pace = (0.01, 8, 2.0, 1.7) if (target_bits or (max_bits and bits > max_bits)) else (0.02, 2, 1.5, 1.25)
    coarse = [p for p in range(st.cfg.planes) if p >= 4]
    s2_opsin = (search.dist.opsin or Opsin(st.target)) if target_s2 else None

    def cur_s2(lat_q: Tensor) -> float:
        with torch.no_grad():
            rgb = st.synth(lat_q, st.net.views(st.net.quantised()))[0].clamp(0.0, 1.0)
            return s2_score(float(s2_opsin.measure(rgb, 1.0, 0.0)))

    done = 0
    max_rounds = len(schedule) + (6 if target_s2 else (extra if goal or max_bits else 0))
    while done < max_rounds:
        if done >= len(schedule):
            if max_bits and bits > max_bits:
                pass  # allow the increased rate penalty to take effect
            elif target_s2:
                s2_now = cur_s2(q)
                if s2_now >= target_s2 or (max_bits and bits >= max_bits * 0.98):
                    break
            elif not (goal and abs(bits / goal - 1) > slack):
                break
        name = schedule[min(done, len(schedule) - 1)]
        done += 1
        new, proposed, kept = search.sweep(q, coarse if name == "coarse" else list(range(st.cfg.planes)))
        j2, d2, bits2 = search.objective(new)
        ok = j2 < j
        outcome = f"J {j:.6e} -> {j2:.6e}, D {d2:.6e}, {bits2 / 8:.0f} B{'' if ok else ', undone'}"
        search.log(f"rdoq {name}: {outcome}, lambda {search.lam:.3e}, moves {kept}/{proposed}")
        if ok:
            q, j, d, bits = new, j2, d2, bits2
        elif not goal and not target_s2 and not (max_bits and bits > max_bits):
            break
        if target_s2 and name != "coarse":
            s2_now = cur_s2(q)
            search.log(f"  s2 check: {s2_now:.2f} (target {target_s2:.2f}, {bits / 8:.0f} B)")
            if max_bits and bits > max_bits:
                search.lam *= min((bits / max_bits) ** 1.5, 1.8)
                j = d + search.lam * bits / st.px
            elif s2_now < target_s2 - 0.2:
                # Loosen lambda to spend more bits on faces/fine texture until target SSIMULACRA2 is hit
                gap = min(max(target_s2 - s2_now, 0.5), 10.0)
                search.lam *= max(0.55, 1.0 - 0.08 * gap)
                j = d + search.lam * bits / st.px
        elif max_bits and bits > max_bits and name != "coarse":
            search.lam *= min((bits / max_bits) ** power, pace)
            j = d + search.lam * bits / st.px
        elif goal and name != "coarse" and abs(bits / goal - 1) > slack / 2:
            search.lam *= min(max((bits / goal) ** power, 1 / pace), pace)
            j = d + search.lam * bits / st.px
    st.lat = q
    st.calibrate()
    return search


# ---------------------------------------------------------------------------------------------------------------------
# Preview head
# ---------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def solve_preview(st: State, max_bytes: int = 54) -> float:
    """Least-squares quarter-resolution RGB head on the finished coarse planes, within max_bytes including its bias.

    Never touches the main picture. Returns the head's PSNR against the box-averaged original.
    """
    if not st.cfg.preview:
        return float("nan")
    q = st.lat.clone()
    q[: st.synth.layout.offset[4]] = 0.0
    lin2, _, lin1 = st.synth.pyramid(q, w := st.net.views(st.net.quantised()))
    f_q = st.synth.features(lin2, lin1, w)[0]
    x = (lin2 if f_q is None else torch.cat((lin2, f_q), 1)).flatten(2)[0].cpu().double()
    y = F.avg_pool2d(st.target, 4, ceil_mode=True).flatten(2)[0].cpu().double()
    mx, my = x.mean(1, keepdim=True), y.mean(1, keepdim=True)
    cov, cross = (x - mx) @ (x - mx).t() / x.shape[1], (x - mx) @ (y - my).t() / x.shape[1]
    cov += torch.eye(len(cov)) * (1e-4 * float(cov.diagonal().mean()) + 1e-9)
    exact = torch.linalg.solve(cov, cross).t().numpy()  # [3, inputs]
    slot = st.net.slots["r4"]
    budget = 8.0 * (max_bytes - 12 - 2)
    A = np.kron(np.eye(3), cov.numpy())
    for qi in range(18, 1, -1):
        part = replace(slot, q_idx=qi, offset=0)
        p = GridProblem(A, np.zeros(A.shape[0]), exact.reshape(-1), [part], 1e-9)
        p.descend()
        if p.bits[0] <= budget:
            break
    st.net.set_q("r4", qi)
    head = p.x.reshape(slot.shape)
    v = st.net.views()
    v["r4"].copy_(torch.from_numpy(head).to(v["r4"]))
    v["r4b"].copy_(torch.from_numpy((my.numpy() - head @ mx.numpy())[:, 0]).to(v["r4b"]))
    err = torch.from_numpy(head) @ (x - mx) - (y - my)
    return -10.0 * math.log10(max(float((err**2).mean()), 1e-10))

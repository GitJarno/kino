"""Encodes one picture to `.kino`.

    python -m trainer.train input.png output.kino --profile u3+ --lam 0.0016 --steps 1200 --rdoq perceptual --bcn

A neural picture is trained from scratch (or from shared starting weights), rounded, optimised and packed. Pictures with
at most 256 colours go to the lossless palette mode, and pictures with transparency get a palette-coded alpha plane next
to colours that are trained only where they can be seen. Every file is decoded again before it is accepted.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from . import spec_codec as spec
from .optimize import Params, State, coarsen_steps, refine, refit_context, refit_synthesis, solve_preview
from .psy import Terms, metrics
from .spec_codec import PROFILES, Config


# ---------------------------------------------------------------------------------------------------------------------
# Optimisers
# ---------------------------------------------------------------------------------------------------------------------
class FlatOptimiser:
    """Muon on matrices and Adam on the rest, over one flat vector.

    All matrices share one zero-padded batch, so the five Newton-Schulz iterations cost a handful of kernels per step
    however many tensors there are. In the quantisation-aware stage every weight uses Adam, with updates limited to a
    quarter of its quantiser step.
    """

    def __init__(
        self,
        params: Params,
        rate: dict[str, float],
        decay: dict[str, float],
        matrices: dict[str, tuple[int, int]],
        sparse: set[str],
        muon_scale: float = 0.8,
    ):
        self.p, dev = params, params.flat.device
        slots, n = list(params.slots.values()), params.flat.numel()
        fill = lambda f: torch.cat([torch.full((s.size,), float(f(s))) for s in slots]).to(dev)
        self.rate, self.decay = fill(lambda s: rate.get(s.name, 1.0)), fill(lambda s: decay.get(s.name, 0.0))
        self.is_matrix = fill(lambda s: s.name in matrices) > 0
        self.t, (self.m, self.v, self.buf) = 0, torch.zeros(3, n, device=dev)
        # padded batch: rows <= columns, index n is an appended zero
        shapes = [(params.slots[k].offset, *rc) for k, rc in matrices.items()]
        R, C = max(min(r, c) for _, r, c in shapes), max(max(r, c) for _, r, c in shapes)
        index, back, k = np.full((len(shapes), R, C), n), np.zeros(n, np.int64), []
        for b, (o, r, c) in enumerate(shapes):
            e = o + np.arange(r * c).reshape(r, c)
            e = e if r <= c else e.T
            index[b, : e.shape[0], : e.shape[1]] = e
            back[e] = b * R * C + np.arange(e.shape[0])[:, None] * C + np.arange(e.shape[1])
            k.append(muon_scale * math.sqrt(max(r, c)))
        self.index, self.back = torch.from_numpy(index).to(dev), torch.from_numpy(back).to(dev)
        self.gain = torch.tensor(k, device=dev, dtype=torch.float32)[:, None, None]
        ids = [torch.full((s.size,), i) for i, s in enumerate(slots)]
        self.tensor_id, self.count = torch.cat(ids).to(dev), torch.tensor([float(s.size) for s in slots], device=dev)
        self.sparse = fill(lambda s: s.name in sparse)

    def reset(self):
        for a in (self.m, self.v, self.buf):
            a.zero_()
        self.t = 0

    def rate_pull(self, g: Tensor, lam: float) -> Tensor:
        """Adds the gradient of a smooth estimate of the weights' own bits."""
        w, step = self.p.flat, self.p.safe_step
        mean = (torch.zeros_like(self.count).index_add_(0, self.tensor_id, w.abs()) / self.count)[self.tensor_id]
        bits_per_unit = self.sparse / (math.log(2.0) * torch.maximum(mean, 1.5 * step))
        return g + lam * bits_per_unit * w / torch.sqrt(w * w + (0.25 * step) ** 2)

    def _orthogonal(self, g: Tensor) -> Tensor:
        x = F.pad(g, (0, 1))[self.index]
        x = x / x.flatten(1).norm(dim=1).clamp(min=1e-7)[:, None, None]
        for _ in range(5):
            a = x @ x.mT
            x = 3.4445 * x + (2.0315 * (a @ a) - 4.7750 * a) @ x
        return (x * self.gain).flatten()[self.back]

    def step(self, g: Tensor, lr: float, frozen: bool):
        self.t += 1
        w, rate = self.p.flat, self.rate * lr
        adam = g if frozen else g.masked_fill(self.is_matrix, 0.0)
        self.m.mul_(0.9).add_(adam, alpha=0.1)
        self.v.mul_(0.999).addcmul_(adam, adam, value=0.001)
        u = self.m / (1 - 0.9**self.t) / (torch.sqrt(self.v / (1 - 0.999**self.t)) + 1e-8)
        if not frozen:
            self.buf.mul_(0.95).add_(g)
            u = torch.where(self.is_matrix, self._orthogonal((g + 0.95 * self.buf) * self.is_matrix), u)
        u = rate * (u + self.decay * w)
        if frozen:
            limit = torch.where(self.p.rounded, 0.25 * self.p.step, torch.full_like(w, 1e9))
            u = torch.minimum(torch.maximum(u, -limit), limit)
        self.p.flat = w - u


def make_optimisers(st: State) -> tuple[FlatOptimiser, FlatOptimiser]:
    """One for the synthesis network, one for the context model."""
    net = {s.name: s.shape for s in st.net.slots.values() if len(s.shape) == 2 and s.name != "up"}
    ctx = {s.name: s.shape for s in st.ctx.slots.values() if s.name.endswith(("_w1", "_w2"))}
    ctx["ifce_w"] = (st.ctx.slots["ifce_w"].size // 3, 3)
    decayed = [*ctx, "arm_h0_wm", "arm_h0_wl", "arm_h1_wm", "arm_h1_wl"]
    rates = {"ifce_w": 1.2, "ifce_b": 1.2, "gain": 1.5, "bias": 1.5}
    return (
        FlatOptimiser(st.net, {"up": 0.25, "b3": 0.5, "r4b": 0.5}, {}, net, set(net)),
        FlatOptimiser(st.ctx, rates, dict.fromkeys(decayed, 1e-4), ctx, {*decayed, "arm_c_sm", "arm_c_sl"}),
    )


# ---------------------------------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Recipe:
    """Schedule of one encode. Fractions are of all steps.

    noisy   soft-rounded latents with shrinking noise, growing sharpness and falling learning rates
    steep   the rounding ramp becomes nearly vertical, then latents are rounded for real ("hard")
    frozen  latents are integers; the weights train on their quantised values with the decoder's exact arithmetic
    """

    steps: int = 1200
    synth_lr: float = 2.0
    arm_lr: float = 2.0
    lat_lr: float = 0.7
    freeze_noise: float = 0.78  # the noisy stage ends here
    freeze_latents: float = 0.88  # the frozen stage starts here
    preview: float = 0.005  # weight of the quarter-resolution loss
    coarsen: bool = True
    amp: str = "off"  # "bf16" or "tf32" for the noisy stage on CUDA; everything after it runs in f32
    compile: bool = False
    reuse: bool = True


@dataclass
class Phase:
    """What one step does."""

    stage: str
    lat_lr: float
    ctx_lr: float
    net_lr: float
    sharpness: float = 0.0  # of soft rounding
    noise: float = 0.0
    hard: bool = True  # latents are rounded for real
    ramp: float = 1.0  # rate weight, relative to lambda
    details: float = 1.0  # learning rate of the detail planes, relative to the others
    lowest: float = -3.25  # lower limit of the log scale
    pull: bool = False  # weights also feel their own bits

    @staticmethod
    def at(r: Recipe, step: int) -> Phase:
        a, b, done = int(r.steps * r.freeze_noise), int(r.steps * r.freeze_latents), step / r.steps
        fall = lambda low, span, t: low + span * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))
        common = dict(
            ramp=min(1.0, 0.25 + 0.75 * done / 0.08), lowest=-1.8325815 if done < 0.15 else -3.25, pull=done >= 0.6
        )
        if step < a:
            t = done / r.freeze_noise
            lr = (r.lat_lr * fall(2e-3, 0.077, t), r.arm_lr * fall(1.5e-3, 0.0105, t), r.synth_lr * fall(1e-3, 8e-3, t))
            details = min(1.0, 0.25 + 0.75 * done / 0.2)
            return Phase("noisy", *lr, 2.5 * 6.4**t, 1.0 - 0.35 * t, hard=False, details=details, **common)
        if step < b:
            t = (step - a) / (b - a)
            weights = (r.arm_lr * fall(1.5e-4, 2.5e-3, t), r.synth_lr * fall(1e-4, 1.5e-3, t))
            if t >= 0.75:
                return Phase("steep", r.lat_lr * fall(5e-5, 6e-4, t), *weights, **common)
            u = t / 0.75
            return Phase(
                "steep",
                r.lat_lr * fall(5e-4, 2.5e-3, u),
                *weights,
                16.0 * 5.0**u,
                0.65 - 0.57 * u,
                hard=False,
                **common,
            )
        t, ease = (step - b) / (r.steps - b), min(1.0, (step - b + 1) / 16)
        return Phase("frozen", 0.0, ease * fall(4e-5, 5.6e-4, t), ease * fall(1e-5, 1.4e-4, t))


def soft_round(y: Tensor, sharpness: float) -> Tensor:
    f = torch.floor(y)
    return f + 0.5 + torch.tanh(sharpness * (y - f - 0.5)) * (0.5 / math.tanh(0.5 * sharpness))


class LatentOptimiser:
    """Adam over all latents, faster on coarse planes, whose latents are small next to their effect."""

    def __init__(self, st: State):
        ly = st.synth.layout
        inverse = torch.tensor([1.0 / k for k in ly.norm], device=st.device)
        self.rate = {name: ly.per_cell(inverse.clamp(max=limit)) for name, limit in (("noisy", 8.0), ("steep", 3.0))}
        self.m, self.v, self.t, self.details = torch.zeros_like(st.lat), torch.zeros_like(st.lat), 0, ly.offset[3]

    def step(self, lat: Tensor, g: Tensor, now: Phase) -> Tensor:
        self.t += 1
        self.m.mul_(0.9).add_(g, alpha=0.1)
        self.v.mul_(0.999).addcmul_(g, g, value=0.001)
        u = self.m / (1 - 0.9**self.t) / (torch.sqrt(self.v / (1 - 0.999**self.t)) + 1e-8) * self.rate[now.stage]
        if now.hard:  # slope of the rounding ramp at each latent: those near a boundary move, the others rest
            slope = torch.tanh(5.0 * (lat - torch.floor(lat) - 0.5))
            u *= (5.0 * (1 - slope * slope) / (2 * math.tanh(2.5))).clamp(0.06, 2.2)
        u[: self.details] *= now.details
        return lat - now.lat_lr * u


class Best:
    """Keeps the best state seen without ever waiting for the device."""

    def __init__(self):
        self.score, self.saved = None, []

    def offer(self, score: Tensor, tensors: list[Tensor]):
        if self.score is None:
            self.score, self.saved = score.clone(), [t.clone() for t in tensors]
            return
        better = score < self.score
        self.score = torch.where(better, score, self.score)
        self.saved = [torch.where(better, t, s) for t, s in zip(tensors, self.saved)]


def cells_per_weight(st: State) -> Tensor:
    """How many cells use each weight of the context model. Its gradients are averaged over them."""
    sizes, P = st.synth.layout.sizes, st.cfg.planes
    own = {
        "ifce_w": [n for p, n in enumerate(sizes) for _ in range(3 * (P - 1 - p))],
        "ifce_b": [n for n in sizes for _ in range(3)],
        "gain": sizes,
        "bias": sizes,
    }
    counts = [own.get(s.name, [sum(sizes)] * s.size) for s in st.ctx.slots.values()]
    return torch.tensor([float(n) for c in counts for n in c], device=st.device)


def fit(st: State, recipe: Recipe, log: int = 0) -> dict[str, float]:
    """Trains weights and latents together. Ends with integer latents and quantisation-aware weights.

    No step reads anything back from the device, so the host can queue work ahead of the GPU. log > 0 prints, and
    therefore waits, every so many steps.
    """
    r, arm, px, lat = recipe, st.arm, st.px, st.lat
    opt_net, opt_ctx = make_optimisers(st)
    opt_lat, users = LatentOptimiser(st), cells_per_weight(st)
    small = F.avg_pool2d(st.target, 4, ceil_mode=True)
    up, cuda = st.net.slots["up"], st.device.type == "cuda"
    synth, context = st.synth.forward, arm.forward
    if r.compile:
        synth, context = torch.compile(synth, dynamic=False), torch.compile(context, dynamic=False)
    best, stage, since = {"steep": Best(), "frozen": Best()}, "noisy", 0
    safe_ring: list[list[Tensor]] = []
    safe_d, safe_b, best_safe_j, lr_mul = float("inf"), float("inf"), float("inf"), 1.0
    best_safe: list[Tensor] = []
    leaf = lambda x, on=True: x.detach().requires_grad_(on)
    clock = time.perf_counter()
    for step in range(r.steps):
        now = Phase.at(r, step)
        noisy, frozen = now.stage == "noisy", now.stage == "frozen"
        if now.stage != stage:
            stage, since = now.stage, step
            if now.stage == "steep":
                opt_lat.m.zero_(), opt_net.reset(), opt_ctx.reset()
            else:
                if best["steep"].saved and (not best_safe or float(best["steep"].score) <= best_safe_j * 1.5):
                    st.net.flat, st.ctx.flat, lat = best["steep"].saved
                elif best_safe:
                    st.net.flat, st.ctx.flat, lat = [t.clone() for t in best_safe]
                opt_net.m.zero_(), opt_ctx.m.zero_()
                st.lat = lat
                if r.coarsen:
                    coarsen_steps(st, reuse=r.reuse)
        if cuda:
            tf32 = r.amp == "tf32" and noisy
            torch.backends.cudnn.allow_tf32 = tf32
            torch.backends.cuda.matmul.allow_tf32 = tf32

        # latents as the networks see them: input of the synthesis, context, and the value that is coded
        with torch.no_grad():
            if now.hard:
                seen = context_value = coded = torch.round(lat)
            else:
                y, noise = soft_round(lat, now.sharpness), (torch.rand_like(lat) - 0.5) * now.noise
                seen = soft_round(y + noise, now.sharpness).clamp(-16000, 16000)
                context_value, coded = seen.masked_fill(seen.abs() < 0.015, 0.0), y + 0.5 * noise
        seen, context_value, own = leaf(seen, not frozen), leaf(context_value, not frozen), leaf(lat, not frozen)
        net, ctx = (leaf(p.quantised() if frozen else p.flat) for p in (st.net, st.ctx))
        w_net, w_ctx = st.net.views(net), st.ctx.views(ctx)

        lam = st.lam * now.ramp
        # Ramp perceptual opsin/sharpness terms smoothly over 15%..35% of training so early latent
        # placement converges cleanly while final 65% + steep + frozen shape weights for human vision.
        psy_scale = min(1.0, max(0.0, (step / max(r.steps, 1) - 0.15) / 0.20))
        amp = torch.bfloat16 if r.amp == "bf16" and cuda and noisy else None
        rgb, small_rgb = synth(seen, w_net, amp, "planes" if st.cfg.preview and r.preview else "")
        dist = st.dist(rgb, psy_scale=psy_scale)
        raw = context(arm.normalise(context_value), w_ctx, frozen)
        bits = arm.bits(raw, w_ctx, coded, own, now.lowest, frozen).sum()
        loss = dist + lam / px * bits
        if small_rgb is not None:
            loss = loss + r.preview * ((small_rgb - small) ** 2).mean()
        loss.backward()

        with torch.no_grad():
            if not frozen and step >= 40 and step % 40 == 0:
                d_val, b_val = float(dist.detach()), float(bits.detach()) / px
                j_val = d_val + st.lam * b_val
                spiked = (
                    not math.isfinite(d_val)
                    or not math.isfinite(b_val)
                    or (safe_ring and (d_val > max(0.005, 2.5 * safe_d) or b_val > max(2.5, 3.0 * safe_b)))
                )
                if spiked and safe_ring:
                    snap = safe_ring[0]  # roll back two checkpoints to escape any pre-spike drift
                    st.net.flat, st.ctx.flat, lat = [t.clone() for t in snap]
                    opt_lat.m.zero_(), opt_lat.v.zero_(), opt_net.reset(), opt_ctx.reset()
                    lr_mul = max(lr_mul * 0.5, 0.125)
                    if log:
                        print(f"  step {step:5d}  spike rollback (D={d_val:.4f} bpp={b_val:.3f}) -> lr_mul={lr_mul:.3f}", file=sys.stderr, flush=True)
                    continue
                if math.isfinite(d_val) and math.isfinite(b_val) and d_val <= max(0.008, 1.2 * safe_d):
                    snap = [st.net.flat.clone(), st.ctx.flat.clone(), lat.clone()]
                    safe_ring.append(snap)
                    if len(safe_ring) > 2:
                        safe_ring.pop(0)
                    safe_d, safe_b = min(safe_d, d_val), min(safe_b, b_val)
                    if j_val < best_safe_j:
                        best_safe_j, best_safe = j_val, [t.clone() for t in snap]
            last = step + 1 == r.steps or Phase.at(r, step + 1).stage != stage
            if now.hard and ((step - since) % (4 if frozen else 8) == 0 or last):
                state = [st.net.flat, st.ctx.flat] if frozen else [st.net.flat, st.ctx.flat, lat]
                best[stage].offer(dist.detach() + st.lam / px * bits.detach(), state)
            if log and (step % log == 0 or step + 1 == r.steps):
                numbers = f"D {float(dist.detach()):.6f}  {float(bits.detach()) / px:.4f} bpp"
                print(f"  step {step:5d}  {numbers}  {time.perf_counter() - clock:.1f} s", file=sys.stderr, flush=True)
            if not frozen:
                step_now = now if lr_mul == 1.0 else Phase(**(now.__dict__ | {"lat_lr": now.lat_lr * lr_mul}))
                lat = opt_lat.step(lat, (seen.grad + context_value.grad + own.grad) * (px / 1e5), step_now)
            # context model: gradients of bits per cell
            ctx_lr = now.ctx_lr * (1.0 if frozen else lr_mul)
            net_lr = now.net_lr * (1.0 if frozen else lr_mul)
            g = ctx.grad * (px / lam) / users
            opt_ctx.step(opt_ctx.rate_pull(g, 0.8 / lat.numel()) if now.pull else g, ctx_lr, frozen)
            w = st.ctx.views()
            w["bo"][:, 0] *= 1 - min(0.5 * ctx_lr, 0.02)
            w["gain"].clamp_(0.0, 1.98), w["bias"].clamp_(-3.9, 3.9)
            # synthesis; the interpolation taps keep a sum of one
            g = opt_net.rate_pull(net.grad, st.lam * 0.85 / px) if now.pull else net.grad.clone()
            taps = g[up.span].view(up.shape)
            taps -= taps[:, 4:5].clone()
            taps[:, 4].zero_()
            opt_net.step(g, net_lr, frozen)
            taps = st.net.flat[up.span].view(up.shape)
            taps[:, 4].zero_()
            taps[:, 4] = 1.0 - taps.sum(1)
    if best["frozen"].saved:
        st.net.flat, st.ctx.flat = best["frozen"].saved
    st.lat = lat.detach()
    st.round_latents()
    st.calibrate()
    if cuda:
        torch.cuda.synchronize()
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    return dict(train_seconds=round(time.perf_counter() - clock, 3), steps=r.steps)


# ---------------------------------------------------------------------------------------------------------------------
# Shared starting weights
# ---------------------------------------------------------------------------------------------------------------------
def adapt_weights(w: dict, old: Config, new: Config) -> dict:
    """Carries starting weights to a pyramid with more or fewer scales. Planes the source lacks start as by default."""
    if old.scales == new.scales:
        return w
    net, ctx, n, P, Q = dict(w["net"]), dict(w["ctx"]), min(old.n2, new.n2), old.planes, new.planes

    def columns(name, lead, fresh=0.0):
        if name in net:
            a = np.asarray(net[name])
            out = np.full((a.shape[0], a.shape[1] - old.n2 + new.n2), fresh)
            out[:, : lead + n] = a[:, : lead + n]
            out[:, lead + new.n2 :] = a[:, lead + old.n2 :]
            net[name] = out

    net["up"] = np.concatenate((np.asarray(net["up"])[:n], np.tile(np.asarray(net["up"])[-1:], (new.n2 - n, 1))))
    for name in ("a2", "g2", "r4"):
        columns(name, 0)
    if not old.half_own:
        columns("a1", 4), columns("g1", 4)
    a, b = np.asarray(ctx["ifce_w"]).reshape(-1, 3), np.zeros((Q * (Q - 1) // 2, 3))
    k = min(P, Q)
    for t in range(k):
        i, j = old.ifce_offset(t) // 3, new.ifce_offset(t) // 3
        b[j : j + k - 1 - t] = a[i : i + k - 1 - t]
    ctx["ifce_w"] = b.reshape(-1)
    for name, size in (("ifce_b", 3), ("gain", 1), ("bias", 1)):
        v = np.asarray(ctx[name])
        ctx[name] = np.concatenate((v[: size * k], np.tile(v[-size:], Q - k)))
    return dict(net=net, ctx=ctx)


def load_start(path: str | Path, cfg: Config, lam: float) -> dict:
    """Starting weights for `cfg` from a checkpoint of meta_init.py or --save-weights, at the nearest rate."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("format") != "kino-start-1":
        raise ValueError(f"{path} is not a starting-weight checkpoint")
    src = Config(**ck["config"])
    if (src.q_ch, src.h_ch, src.f_ch, src.cross_gate, src.half_own) != (
        cfg.q_ch,
        cfg.h_ch,
        cfg.f_ch,
        cfg.cross_gate,
        cfg.half_own,
    ):
        raise ValueError(f"{path} was trained for another profile")
    best = min(ck["rates"], key=lambda r: abs(math.log(r["lam"] / lam)))
    return adapt_weights({k: {n: t.numpy() for n, t in best[k].items()} for k in ("net", "ctx")}, src, cfg)


def save_start(path: str | Path, cfg: Config, rates: list[tuple[float, dict]], sources: list[str] = ()):
    """`sources` are pixel digests of the training pictures."""
    as_t = lambda d: {k: torch.from_numpy(np.asarray(v, np.float32).copy()) for k, v in d.items()}
    torch.save(
        dict(
            format="kino-start-1",
            config=asdict(cfg),
            sources=list(sources),
            rates=[dict(lam=float(l), net=as_t(w["net"]), ctx=as_t(w["ctx"])) for l, w in rates],
        ),
        path,
    )


# ---------------------------------------------------------------------------------------------------------------------
# Transparency and palettes
# ---------------------------------------------------------------------------------------------------------------------
def fill_hidden(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Spreads visible colours smoothly into transparent areas (push-pull), so the network never codes the outline.

    rgb [H, W, 3] and alpha [H, W] are floats in [0, 1].
    """
    colour, weight = [rgb * alpha[..., None]], [alpha[..., None]]
    halve = lambda a: 0.25 * (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2])
    even = lambda a: np.pad(a, ((0, a.shape[0] % 2), (0, a.shape[1] % 2), (0, 0)), mode="edge")
    while min(colour[-1].shape[:2]) > 1:
        colour.append(halve(even(colour[-1])))
        weight.append(halve(even(weight[-1])))
    c = colour[-1] / np.maximum(weight[-1], 1e-6)
    for q, z in zip(colour[-2::-1], weight[-2::-1]):
        h, w = q.shape[:2]
        up = (
            F.interpolate(
                torch.from_numpy(c.astype(np.float32)).permute(2, 0, 1)[None],
                scale_factor=2,
                mode="bilinear",
                align_corners=False,
            )[0]
            .permute(1, 2, 0)
            .numpy()[:h, :w]
        )
        k = np.minimum(4 * z, 1)
        c = q / np.maximum(z, 1e-6) * k + up * (1 - k)
    return np.clip(np.where(alpha[..., None] > 0.25, rgb, c), 0, 1).astype(np.float32)


def alpha_plane(a8: np.ndarray, levels: int = 40, smooth: int = 120) -> spec.Alpha:
    """Alpha as at most `levels` values, 0 and 255 exact. Smoothing is kept only when it brings the result closer."""
    count = np.bincount(a8.reshape(-1), minlength=256).astype(float)
    used = np.flatnonzero(count)
    if len(used) <= levels:
        table = np.union1d(used, (0, 255))
    else:
        v, inner = np.arange(256.0), count.copy()
        inner[[0, 255]] = 0
        table = np.concatenate(([0], np.quantile(v[inner > 0], np.linspace(0.02, 0.98, levels - 2)), [255]))
        for _ in range(40):
            near = np.abs(v[:, None] - table).argmin(1)
            for k in range(1, levels - 1):
                m = near == k
                if inner[m].sum() > 0:
                    table[k] = (v[m] * inner[m]).sum() / inner[m].sum()
            table.sort()
        table = np.unique(np.concatenate(([0], np.round(table), [255])))
    nearest = np.abs(np.arange(256.0)[:, None] - table).argmin(1)
    nearest[0], nearest[255] = 0, len(table) - 1
    out = spec.Alpha(table.astype(np.uint8), nearest[a8].astype(np.uint8), 0)
    if smooth and len(used) > len(table):
        soft = replace(out, smooth=smooth)
        error = lambda a: float(((a.render().astype(float) - a8) ** 2).mean())
        out = soft if error(soft) < error(out) else out
    return out


def palette_of(pixels: np.ndarray, colours: int = 256) -> tuple[np.ndarray, np.ndarray, bool]:
    """(index map, palette, exact) of [H, W, 3 or 4] bytes, frequent colours first."""
    h, w, ch = pixels.shape
    flat = pixels.reshape(-1, ch)
    code = flat.astype(np.uint32) @ (np.uint32(1) << np.arange(0, 8 * ch, 8, dtype=np.uint32))
    code, inverse, count = np.unique(code, return_inverse=True, return_counts=True)
    table = (code[:, None] >> np.arange(0, 8 * ch, 8, dtype=np.uint32) & 255).astype(np.uint8)
    inverse, exact = inverse.reshape(-1), len(table) <= colours
    if not exact:  # the most frequent colours stay exact, the rest come from weighted k-means
        order, u = np.argsort(-count), table.astype(np.float32)
        c = u[order[: colours // 2]]
        d = np.full(len(u), np.inf, np.float32)
        for x in c:
            d = np.minimum(d, ((u - x) ** 2).sum(1))
        while len(c) < colours:
            x = u[int(np.argmax(d * np.sqrt(count)))]
            c, d = np.vstack((c, x)), np.minimum(d, ((u - x) ** 2).sum(1))
        for _ in range(12):
            near = np.concatenate(
                [((part[:, None] - c) ** 2).sum(-1).argmin(1) for part in np.array_split(u, max(1, len(u) // 4096))]
            )
            size = np.bincount(near, count, colours)
            for k in range(colours // 2, colours):
                if size[k]:
                    c[k] = (u[near == k] * count[near == k][:, None]).sum(0) / size[k]
        near = np.concatenate(
            [
                ((part[:, None] - np.round(c)) ** 2).sum(-1).argmin(1)
                for part in np.array_split(u, max(1, len(u) // 4096))
            ]
        )
        table, inverse = np.round(c).astype(np.uint8), near[inverse]
        count = np.bincount(inverse, minlength=len(table))
    keep = np.argsort(-count, kind="stable")[: int((count > 0).sum())]
    rank = np.zeros(len(table), np.int64)
    rank[keep] = np.arange(len(keep))
    return rank[inverse].reshape(h, w).astype(np.uint8), table[keep], exact


# ---------------------------------------------------------------------------------------------------------------------
# One picture
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Options:
    mode: str = "auto"  # auto, neural, flat, alpha
    profile: str = "auto"  # auto, u2+, u3+, u3+max
    lam: float = 0.0016
    ssim: float = 0.006
    psy_train: float = 0.0  # >0 enables calibrated Psy-λ + XCN_L4 peak + HfSharp during training
    rdoq: str = "perceptual"  # perceptual, psnr, none
    bcn: bool = True
    bcn_rounds: int = 2
    dither: bool = True
    preview: bool = True
    scales: int = 0
    tile_width: int = 0
    seed: int = 0
    init_weights: str = ""
    target_bytes: int = 0
    target_s2: float = 0.0
    max_bytes: int = 0
    colours: int = 256
    alpha_levels: int = 40
    device: str = "auto"
    verify: bool = True  # decode back after packing to verify 0 symbol errors
    verify_rows: int = 0  # rows of the float comparison after packing; 0 picks a number by size
    refit_pixels: int = 65536
    native_cli: str = ""
    bounded: bool = False


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def make_config(width: int, height: int, o: Options, primaries: int = 0) -> Config:
    px, side = width * height, max(width, height)
    name = o.profile if o.profile != "auto" else "u2+" if px < 500_000 else "u3+"
    scales = o.scales or next((s for s, least in ((8, 768), (7, 384), (6, 192), (5, 96), (4, 48)) if side >= least), 3)
    tile = o.tile_width or (400 if name != "u2+" else 200 if px >= 250_000 else 128)
    return Config(
        width, height, scales, **PROFILES[name], preview=o.preview, dither=o.dither, tile_w=tile, primaries=primaries
    )


def optimise(st: State, o: Options, log, reserved: int = 0) -> dict[str, float]:
    """The passes after training: coefficient search and Newton refits in turn, each seeing what the other changed.

    `reserved` counts bytes outside the neural part that --target-bytes has to leave room for.
    """
    clock, start, search = time.perf_counter(), st.objective(), None

    def pass_rdoq(*rounds, last=False):
        nonlocal search
        if o.rdoq == "none":
            return
        budget = None
        cap_bits = None
        if (last and o.target_bytes) or o.max_bytes:
            # Rate steering only needs the grid costs, never a copy of the latent planes.
            fixed = reserved + spec.HEADER_BYTES + spec.weight_bytes_from_bits(st.cfg, st.weight_bits()) + 18
        if last and o.target_bytes:
            # latent symbols get what is left once weights, chunk headers and decoder states are paid
            budget = 8 / 1.01 * max(o.target_bytes - fixed, 64)
        if o.max_bytes:
            cap_bits = 8 / 1.01 * max(o.max_bytes - fixed, 64)
        search = refine(
            st,
            o.rdoq,
            rounds,
            budget,
            search,
            log,
            target_s2=(o.target_s2 or None) if last else None,
            max_bits=cap_bits,
        )

    turns = o.bcn_rounds if o.bcn else 0
    pass_rdoq("coarse", "all", last=not turns)
    for i in range(turns):
        ctx = refit_context(st)
        net = refit_synthesis(st, pixels=o.refit_pixels, dist=search and search.dist, lam=search and search.lam)
        said = {True: "better", False: "kept"}
        log(f"newton refit: context {said[ctx]}, synthesis {said[net]}, weights {st.weight_bits() / 8:.0f} B")
        pass_rdoq("all", last=i + 1 == turns)
    # Prune near-empty detail planes whose few stray non-zeros cost more in Stage 3 state framing than they save.
    ly = st.synth.layout
    with torch.no_grad():
        base_d = float(st.dist(st.rgb()[0]))
        base_bits = st.cell_bits()
        for p in (0, 1, 2):
            sl = slice(ly.offset[p], ly.offset[p + 1])
            nz = int((st.lat[sl] != 0).sum())
            if 0 < nz <= max(64, int(ly.sizes[p] * 0.0005)):
                saved_q = st.lat[sl].clone()
                st.lat[sl] = 0.0
                new_d = float(st.dist(st.rgb()[0]))
                new_bits = st.cell_bits()
                # If all three detail planes become empty, Stage 3 also avoids its GPU state header overhead.
                det_empty = all(not bool(st.lat[ly.offset[q] : ly.offset[q + 1]].any()) for q in (0, 1, 2))
                min_det = 512 if st.px >= 1_000_000 else 256 if st.px >= 250_000 else 64 if st.px >= 16_384 else 16
                overhead_bits = (min_det * 5 * 8) if det_empty else 0.0
                old_j = base_d + st.lam * (float(base_bits.sum()) + overhead_bits) / st.px
                new_j = new_d + st.lam * float(new_bits.sum()) / st.px
                if new_j <= old_j:
                    base_d, base_bits = new_d, new_bits
                else:
                    st.lat[sl] = saved_q
    head = solve_preview(st)
    st.calibrate()
    end = st.objective()
    return dict(
        optimise_seconds=round(time.perf_counter() - clock, 3),
        objective_before=start["j"],
        objective_after=end["j"],
        preview_psnr=None if math.isnan(head) else round(head, 3),
    )


def bounded_search(state: State, ssim: float):
    """One curvature estimate, six calibrated sweeps, no Newton or rate steering."""
    from . import optimize, psy

    dist = psy.Distortion(state.target, Terms(ssim=ssim, **psy.PERCEPTUAL), state.alpha)
    search = optimize.Rdoq(state, dist, 0.00080)
    for _ in range(6):
        optimize.refine(state, "perceptual", ("all",), search=search)
    solve_preview(state)


def encode_neural(
    rgb8: np.ndarray,
    o: Options,
    recipe: Recipe,
    a8: np.ndarray | None = None,
    primaries: int = 0,
    log=None,
    every: int = 0,
) -> tuple[bytes, dict, State]:
    """Mode 0, or Mode 2 when an 8-bit alpha plane is given."""
    if o.bounded and (o.target_s2 or o.max_bytes or o.target_bytes or o.rdoq != "perceptual"):
        raise ValueError("bounded search requires perceptual RDOQ without quality or byte targets")
    clock, dev = time.perf_counter(), pick_device(o.device)
    verbose = log is not None
    log = log or (lambda *_: None)
    h, w = rgb8.shape[:2]
    cfg = make_config(w, h, o, primaries)
    colour, plane, alpha = rgb8.astype(np.float32) / 255, None, None
    if a8 is not None:
        plane = alpha_plane(a8, o.alpha_levels)
        shown = plane.render().astype(np.float32) / 255
        colour = fill_hidden(colour, a8.astype(np.float32) / 255)
        alpha = torch.from_numpy(shown).to(dev)[None, None]
    target = torch.from_numpy(colour).permute(2, 0, 1)[None].contiguous().to(dev)
    torch.manual_seed(o.seed)
    start = load_start(o.init_weights, cfg, o.lam) if o.init_weights else None
    terms = (
        Terms(
            ssim=o.ssim,
            s2=0.014 * o.psy_train * o.lam,
            xcn=7.0 * o.psy_train * o.lam,
            xcn_peak=2.5 * o.psy_train * o.lam,
            hf_sharp=0.12 * o.psy_train,
            chroma=0.7 * o.psy_train,
        )
        if o.psy_train > 0
        else Terms(ssim=o.ssim)
    )
    st = State(cfg, target, o.lam, terms, alpha, o.seed, start)
    report = fit(st, recipe, every)
    if verbose:
        log(f"trained {recipe.steps} steps in {report['train_seconds']:.1f} s: {st.objective()}")
    if o.bounded:
        start_search = time.perf_counter()
        bounded_search(st, o.ssim)
        report.update(bounded=True, optimise_seconds=round(time.perf_counter() - start_search, 3))
    else:
        reserved = len(plane.encode()) if plane and (o.target_bytes or o.max_bytes) else 0
        report |= optimise(st, o, log, reserved)
    pack = time.perf_counter()
    model = st.export()
    if o.native_cli:
        from . import native_pack
        packed = native_pack.encode(model, plane, o.native_cli)
        report["packer"] = "rust"
    else:
        packed = spec.encode_neural(model, plane)
    if o.target_bytes and abs(len(packed.data) / o.target_bytes - 1) > 0.03:
        change = "larger" if len(packed.data) > o.target_bytes else "smaller"
        log(f"target missed: {len(packed.data)} B instead of {o.target_bytes} B; train with a {change} --lam")
    rows = o.verify_rows or (h if h * w <= 600_000 else 64)
    if o.verify:
        check = spec.check_roundtrip(packed.data, model, plane, rows)
    else:
        check = dict(peak=packed.peak, wrong_symbols=None, clean_end=None, max_pixel_diff=None, rows_checked=0)
    shown = spec.to_u8(st.rgb()[0][0].permute(1, 2, 0).cpu().numpy(), cfg.dither)
    out = torch.from_numpy(shown.astype(np.float32) / 255).permute(2, 0, 1)[None].to(dev)
    truth = torch.from_numpy(rgb8.astype(np.float32) / 255).permute(2, 0, 1)[None].to(dev)
    quality = metrics(out, truth, alpha)
    if a8 is not None:
        e = plane.render().astype(float) - a8
        quality["alpha_psnr"] = round(10 * math.log10(255**2 / max(float((e**2).mean()), 1e-6)), 3)
    report = dict(
        mode="neural+alpha" if plane else "neural",
        profile=next(k for k, v in PROFILES.items() if all(getattr(cfg, a) == b for a, b in v.items())),
        width=w,
        height=h,
        scales=cfg.scales,
        tile_width=cfg.tile_w,
        lam=o.lam,
        **quality,
        total_bytes=len(packed.data),
        bpp=round(8 * len(packed.data) / st.px, 5),
        header_bytes=spec.HEADER_BYTES,
        weight_bytes=packed.weights,
        stage1_bytes=packed.stages[0],
        stage2_bytes=packed.stages[1],
        stage3_bytes=packed.stages[2],
        alpha_bytes=packed.alpha,
        first_paint_bytes=spec.HEADER_BYTES + packed.weights + packed.stages[0],
        max_partial_sum=check.pop("peak"),
        max_partial_sum_limit=spec.EXACT_F32,
        **check,
        **report,
        pack_seconds=round(time.perf_counter() - pack, 3),
        encode_seconds=round(time.perf_counter() - clock, 3),
        **(dict(target_bytes=o.target_bytes) if o.target_bytes else {}),
        device=torch.cuda.get_device_name() if dev.type == "cuda" else dev.type,
    )
    return packed.data, report, st


def encode_flat(pixels: np.ndarray, o: Options, primaries: int = 0) -> tuple[bytes, dict]:
    clock = time.perf_counter()
    if pixels.shape[2] == 4 and (pixels[..., 3] == 255).all():
        pixels = pixels[..., :3]
    index, table, exact = palette_of(pixels, o.colours)
    data = spec.encode_flat(index, table, primaries)
    back = spec.decode(data)
    assert (back.pixels() == table[index]).all() and (not exact or (back.pixels() == pixels).all()), (
        "flat file does not decode to its source"
    )
    mse = float(((back.pixels().astype(float) - pixels) ** 2).mean())
    return data, dict(
        mode="flat",
        width=pixels.shape[1],
        height=pixels.shape[0],
        colours=len(table),
        lossless=exact,
        psnr=99.0 if mse == 0 else round(10 * math.log10(255**2 / mse), 4),
        total_bytes=len(data),
        bpp=round(8 * len(data) / index.size, 5),
        wrong_symbols=0,
        encode_seconds=round(time.perf_counter() - clock, 3),
    )


def load_pixels(path: str | Path) -> tuple[np.ndarray, int]:
    """([H, W, 3 or 4] bytes, primaries). Applies the stored rotation and converts other colour spaces to sRGB."""
    from PIL import Image, ImageCms, ImageOps
    import io

    im = ImageOps.exif_transpose(Image.open(path))
    icc = im.info.get("icc_profile") or b""
    has_alpha = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
    im = im.convert("RGBA" if has_alpha else "RGB")
    wide = b"Display P3" in icc or "Display P3".encode("utf-16-be") in icc
    if icc and not wide:
        im = (
            ImageCms.profileToProfile(
                im, ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile("sRGB"), outputMode=im.mode
            )
            or im
        )
    return np.asarray(im).copy(), int(wide)


def encode_image(
    pixels: np.ndarray, o: Options, recipe: Recipe, primaries: int = 0, log=None, every: int = 0
) -> tuple[bytes, dict, State | None]:
    """Picks the mode and encodes [H, W, 3 or 4] bytes."""
    a8 = pixels[..., 3] if pixels.shape[2] == 4 and (pixels[..., 3] < 255).any() else None
    mode = o.mode
    if mode == "auto":
        few = (
            len(
                np.unique(
                    pixels.reshape(-1, pixels.shape[2])[:: max(1, pixels.shape[0] * pixels.shape[1] // 65536)], axis=0
                )
            )
            <= 256
        )
        if few and not palette_of(pixels)[2]:
            few = False
        mode = "flat" if few else "neural" if a8 is None else "alpha"
    if mode == "flat":
        return *encode_flat(pixels, o, primaries), None
    if mode == "alpha" and a8 is None:
        a8 = np.full(pixels.shape[:2], 255, np.uint8)
    return encode_neural(pixels[..., :3], o, recipe, a8 if mode == "alpha" else None, primaries, log, every)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m trainer.train",
        description="Encode a picture as .kino",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    flag = argparse.BooleanOptionalAction
    ap.add_argument("input", help="any picture Pillow can read")
    ap.add_argument("output", help="path of the .kino file")
    ap.add_argument(
        "--mode",
        choices=("auto", "neural", "flat", "alpha"),
        default="auto",
        help="auto: flat up to 256 colours, alpha with transparency, else neural",
    )
    ap.add_argument("--profile", choices=("auto", *PROFILES), default="auto", help="auto: u2+ below 0.5 MP, else u3+")
    ap.add_argument("--lam", type=float, default=0.0016, help="rate weight: larger means smaller files")
    ap.add_argument("--steps", type=int, default=1200, help="training steps")
    ap.add_argument("--ssim", type=float, default=0.006, help="weight of 1 - SSIM in the training loss")
    ap.add_argument(
        "--psy-train",
        type=float,
        default=0.0,
        help="calibrated Psy-λ + Butteraugli-peak + high-frequency sharpness training strength (0=MSE, 1=frontier)",
    )
    ap.add_argument(
        "--rdoq",
        "--rdoq-mode",
        choices=("perceptual", "psnr", "none"),
        default="perceptual",
        help="objective of the coefficient search",
    )
    ap.add_argument("--bcn", action=flag, default=True, help="Newton refits of the weights with step selection")
    ap.add_argument("--bcn-rounds", type=int, default=2, help="number of alternating BCN RDOQ + Newton refit rounds")
    ap.add_argument("--dither", action=flag, default=True, help="ask decoders for blue-noise dither (no bytes)")
    ap.add_argument("--preview", action=flag, default=True, help="quarter-resolution first-paint head")
    ap.add_argument(
        "--target-bytes",
        type=int,
        default=0,
        help="steer the coefficient search to this file size. Pick --lam so that the file would be about that size or "
        "larger: a search can shrink a file a lot but hardly grow it",
    )
    ap.add_argument(
        "--target-s2",
        type=float,
        default=0.0,
        help="closed-loop perceptual floor: loosen RDOQ lambda until SSIMULACRA2 reaches this target",
    )
    ap.add_argument("--max-bytes", type=int, default=0, help="advisory byte ceiling during coefficient search")
    ap.add_argument("--init-weights", default="", help="shared starting weights (.pt)")
    ap.add_argument("--save-weights", default="", help="write this picture's trained weights as a starting point")
    ap.add_argument("--scales", type=int, default=0, help="pyramid scales 3 to 8, 0 = by size")
    ap.add_argument("--tile-width", type=int, default=0, help="skewed-tile width of the low-pass plane, 0 = by profile")
    ap.add_argument("--colours", type=int, default=256, help="palette size of --mode flat")
    ap.add_argument("--alpha-levels", type=int, default=40, help="alpha values kept in Mode 2")
    ap.add_argument("--synth-lr", type=float, default=2.0)
    ap.add_argument("--arm-lr", type=float, default=2.0)
    ap.add_argument("--lat-lr", type=float, default=0.7)
    ap.add_argument(
        "--amp", choices=("off", "bf16", "tf32"), default="off", help="reduced precision of the noisy stage on CUDA"
    )
    ap.add_argument(
        "--compile",
        action="store_true",
        help="torch.compile both networks. Compiling can take minutes, so only long runs gain",
    )
    ap.add_argument("--metal", action="store_true", help="use validated Apple Silicon kernels on MPS")
    ap.add_argument("--native-cli", default="", help="path to kino for native packing and cross-thread validation")
    ap.add_argument("--bounded", action="store_true", help="six perceptual sweeps instead of Newton refits")
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ap.add_argument("--verify", action=flag, default=True, help="decode back after packing to check bit-exactness")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default="", help="also write the report here")
    ap.add_argument("--quiet", action="store_true")
    return ap


def run(a: argparse.Namespace) -> tuple[bytes, dict, State | None]:
    """Encodes `a.input` with parsed command-line options."""
    names = set(Options.__dataclass_fields__)
    o = Options(**{k: v for k, v in vars(a).items() if k in names})
    recipe = Recipe(
        steps=a.steps,
        synth_lr=a.synth_lr,
        arm_lr=a.arm_lr,
        lat_lr=a.lat_lr,
        amp=a.amp,
        compile=a.compile,
        preview=0.005 if a.preview else 0.0,
    )
    if a.metal:
        from . import metal_encoder
        if pick_device(o.device).type != "mps" or not (metal_encoder.HERE / "fit.json").exists():
            raise ValueError("--metal requires MPS and a successful trainer.check_metal run")
        recipe.reuse = metal_encoder.install().get("coarsen", False)
    pixels, primaries = load_pixels(a.input)
    log = None if a.quiet else lambda s: print(s, file=sys.stderr, flush=True)
    return encode_image(pixels, o, recipe, primaries, log, 0 if a.quiet else max(1, a.steps // 10))


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    data, report, st = run(a)
    Path(a.output).write_bytes(data)
    if a.save_weights and st:
        save_start(a.save_weights, st.cfg, [(a.lam, st.weights())])
    text = json.dumps(report, indent=1)
    if a.json:
        Path(a.json).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

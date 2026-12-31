# Portions adapted from the JPEG XL project's SSIMULACRA2 implementation.
# Copyright (c) the JPEG XL Project Authors. All rights reserved.
# See LICENSES/libjxl-BSD-3-Clause.txt for terms and NOTICE for sources.

"""Differentiable distortion measures. They steer the encoder only; no decoder ever evaluates them.

    D = MSE + ssim * (1 - SSIM8) + s2 * S2raw + xcn * XCN + chroma * (Cb^2 + Cr^2) / 2

MSE     mean squared RGB error after clamping to [0, 1], as the decoder clamps. Charging for overshoot that is clipped
        anyway wastes bits wherever a picture touches pure black or white.
SSIM8   structural similarity on 8 x 8 luma blocks.
S2raw   SSIMULACRA2's weighted sum of 108 sub-scores before its final polynomial (0 = identical). Weights, opsin matrix
        and blur are those of the published metric in libjxl (BSD 3-clause). Report scores with the official tool;
        this port exists to provide gradients.
XCN     contrast-normalised XYB error on six octaves. It is masked by the original's variance alone, so added noise
        cannot lower it, and no chroma octave has weight zero.

An alpha plane scales every error by the pixel's opacity, so invisible pixels cost nothing (Mode 2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

LUMA = (0.299, 0.587, 0.114)


class _Clamp01(torch.autograd.Function):
    """Clamps the value but keeps the gradient: a pixel beyond the range is still pulled towards an interior target."""

    @staticmethod
    def forward(ctx, x):
        return x.clamp(0.0, 1.0)

    @staticmethod
    def backward(ctx, g):
        return g


clamp01 = _Clamp01.apply


def luma_weights(like: Tensor) -> Tensor:
    """Filter for `luma`. Copying it to a GPU makes the host wait, so code that runs every step keeps one."""
    return like.new_tensor(LUMA).view(1, 3, 1, 1)


def luma(rgb: Tensor, weights: Tensor | None = None) -> Tensor:
    """[., 1, h, w]"""
    return F.conv2d(rgb, luma_weights(rgb) if weights is None else weights)


class BlockSsim:
    """Mean of 1 - SSIM over non-overlapping luma blocks of a fixed reference. Partial blocks count by their area."""

    def __init__(self, ref: Tensor, size: int = 8):
        self.ref, self.pixels = ref, ref.shape[-2] * ref.shape[-1]
        self.pool = lambda x: F.avg_pool2d(x, size, ceil_mode=True)
        self.count = F.avg_pool2d(torch.ones_like(ref[:1, :1]), size, ceil_mode=True, divisor_override=1)
        self.mean, square = self.pool(torch.cat((ref, ref * ref), 1)).chunk(2, 1)
        self.c2 = 0.0009 * (self.count - 1).clamp(min=1.0) / self.count
        self.spread = square - self.mean**2 + self.c2

    def __call__(self, a: Tensor) -> Tensor:
        mean, square, cross = self.pool(torch.cat((a, a * a, a * self.ref), 1)).chunk(3, 1)
        light = (2 * mean * self.mean + 1e-4) / (mean * mean + self.mean**2 + 1e-4)
        shape = (2 * (cross - mean * self.mean) + self.c2) / (square - mean * mean + self.spread)
        return (self.count * (1.0 - light * shape)).sum() / self.pixels


# ---------------------------------------------------------------------------------------------------------------------
# SSIMULACRA2 and XCN share the same opsin pyramid
# ---------------------------------------------------------------------------------------------------------------------
# rows: X, Y, B-Y times six octaves; columns: mean of (ssim, ringing, blur) maps, then their fourth-power norms
S2_WEIGHTS = np.array(
    [
        0.0,
        0.0007376606707406586,
        0.0,
        0.0,
        0.0007793481682867309,
        0.0,
        0.0,
        0.0004371155730107379,
        0.0,
        1.1041726426657346,
        0.00066284834129271,
        0.00015231632783718752,
        0.0,
        0.0016406437456599754,
        0.0,
        1.8422455520539298,
        11.441172603757666,
        0.0,
        0.0007989109436015163,
        0.000176816438078653,
        0.0,
        1.8787594979546387,
        10.94906990605142,
        0.0,
        0.0007289346991508072,
        0.9677937080626833,
        0.0,
        0.00014003424285435884,
        0.9981766977854967,
        0.00031949755934435053,
        0.0004550992113792063,
        0.0,
        0.0,
        0.0013648766163243398,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        7.466890328078848,
        0.0,
        17.445833984131262,
        0.0006235601634041466,
        0.0,
        0.0,
        6.683678146179332,
        0.00037724407979611296,
        1.027889937768264,
        225.20515300849274,
        0.0,
        0.0,
        19.213238186143016,
        0.0011401524586618361,
        0.001237755635509985,
        176.39317598450694,
        0.0,
        0.0,
        24.43300999870476,
        0.28520802612117757,
        0.0004485436923833408,
        0.0,
        0.0,
        0.0,
        34.77906344483772,
        44.835625328877896,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0008680556573291698,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0005313191874358747,
        0.0,
        0.00016533814161379112,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0004179171803251336,
        0.0017290828234722833,
        0.0,
        0.0020827005846636437,
        0.0,
        0.0,
        8.826982764996862,
        23.19243343998926,
        0.0,
        95.1080498811086,
        0.9863978034400682,
        0.9834382792465353,
        0.0012286405048278493,
        171.2667255897307,
        0.9807858872435379,
        0.0,
        0.0,
        0.0,
        0.0005130064588990679,
        0.0,
        0.00010854057858411537,
    ]
).reshape(3, 6, 2, 3)
# contrast sensitivity of XCN over the same octaves, normalised to sum 1
XCN_WEIGHTS = np.array(
    [[0.2, 0.5, 1.0, 1.0, 0.7, 0.35], [0.6, 1.6, 3.0, 3.0, 1.8, 0.9], [0.1, 0.3, 0.7, 0.9, 0.8, 0.4]]
)
XCN_WEIGHTS = XCN_WEIGHTS / XCN_WEIGHTS.sum()
OPSIN_BIAS = 0.0037930732552754493
OPSIN = ((0.30, 0.622, 0.078), (0.23, 0.692, 0.078), (0.24342268924547819, 0.20476744424496821, 0.55180986650955360))
C2 = 0.0009


def _recursive_gaussian_taps(sigma: float = 1.5) -> np.ndarray:
    """Impulse response of the metric's recursive Gaussian: nine symmetric taps, zero outside the image."""
    radius = math.floor(3.2795 * sigma + 0.2546 + 0.5)
    om = np.array([1, 3, 5]) * math.pi / (2 * radius)
    sign = np.array([1, -1, 1])
    p, r = sign / np.tan(om / 2), sign * (1 / np.tan(om / 2)) ** 2 / np.sin(om)
    rho = np.exp(-0.5 * sigma**2 * om**2) / radius
    det = lambda i, j: p[i] * r[j] - r[i] * p[j]
    z = np.array([det(1, 2) / det(0, 1), det(2, 0) / det(0, 1), 1.0])
    beta = np.linalg.solve(np.stack((p, r, z)), np.array([1.0, radius**2 - sigma**2, z @ rho]))
    n = np.arange(-radius + 1, radius)
    # closed form of the three second-order sections: a windowed sum of cosines
    x = np.zeros(4 * radius + 9)
    x[2 * radius + 4] = 1.0
    out, prev, prev2 = np.zeros_like(x), np.zeros(3), np.zeros(3)
    for t in range(-radius + 1, len(x)):
        s = (x[t - radius - 1] if t > radius else 0.0) + (x[t + radius - 1] if t + radius - 1 < len(x) else 0.0)
        cur = -s * beta * np.cos(om * (radius + 1)) + 2 * np.cos(om) * prev - prev2
        prev, prev2 = cur, prev
        if t >= 0:
            out[t] = cur.sum()
    return out[2 * radius + 4 + n]


class _Blur(torch.autograd.Function):
    """Separable symmetric blur with zero borders. It is its own adjoint, so the backward pass is the blur again."""

    @staticmethod
    def run(x, k):
        y, r = x.transpose(0, 1) if x.shape[0] == 1 else x, len(k) // 2
        y = F.conv2d(F.conv2d(y, k.view(1, 1, 1, -1), padding=(0, r)), k.view(1, 1, -1, 1), padding=(r, 0))
        return y.transpose(0, 1)

    @staticmethod
    def forward(ctx, x, k):
        ctx.k = k
        return _Blur.run(x, k)

    @staticmethod
    def backward(ctx, g):
        return _Blur.run(g, ctx.k), None


class Opsin:
    """Pyramid of the reference in XYB with its local means and variances; evaluates both opsin-space measures."""

    def __init__(self, ref: Tensor, scales: int = 6):
        dev, dt = ref.device, ref.dtype
        self.m = torch.tensor(OPSIN, device=dev, dtype=dt).view(3, 3, 1, 1)
        self.taps = torch.tensor(_recursive_gaussian_taps(), device=dev, dtype=dt)
        self.s2w = torch.tensor(S2_WEIGHTS, device=dev, dtype=dt)
        self.xcnw = torch.tensor(XCN_WEIGHTS, device=dev, dtype=dt)
        self.ref = []
        with torch.no_grad():
            lin = self.linear(ref)
            for s in range(scales):
                if s:
                    lin = self.halve(lin)
                if min(lin.shape[-2:]) < 8:
                    break
                x = self.xyb(lin)
                mean, square = _Blur.apply(torch.cat((x, x * x), 1), self.taps).chunk(2, 1)
                self.ref.append((x, mean, square - mean * mean))

    @staticmethod
    def linear(x: Tensor) -> Tensor:
        x = clamp01(x)
        return torch.where(x <= 0.04045, x / 12.92, ((x.clamp(min=0.04) + 0.055) / 1.055) ** 2.4)

    @staticmethod
    def halve(x: Tensor) -> Tensor:
        h, w = x.shape[-2:]
        return F.avg_pool2d(F.pad(x, (0, w & 1, 0, h & 1), mode="replicate") if (h | w) & 1 else x, 2)

    def xyb(self, lin: Tensor) -> Tensor:
        l, m, s = ((F.conv2d(lin, self.m) + OPSIN_BIAS).clamp(min=1e-9) ** (1 / 3) - OPSIN_BIAS ** (1 / 3)).chunk(3, 1)
        y = 0.5 * (l + m)
        return torch.cat((7.0 * (l - m) + 0.42, y + 0.01, s - y + 0.55), 1)

    def measure(self, rgb: Tensor, s2: float, xcn: float, xcn_peak: float = 0.0) -> Tensor:
        """s2 * S2raw + xcn * XCN + xcn_peak * XCN_L4"""
        lin, total = self.linear(rgb), rgb.new_zeros(())
        need_xcn = bool(xcn or xcn_peak)
        for s, (x1, mu1, v1) in enumerate(self.ref):
            if s:
                lin = self.halve(lin)
            x2 = self.xyb(lin)
            e = x2 - x1
            blurred = _Blur.apply(
                torch.cat((x2, *((x2 * x2, x1 * x2) if s2 else ()), *((e * e,) if need_xcn else ())), 1), self.taps
            ).split(3, 1)
            mu2 = blurred[0]
            d_mu2 = (mu2 - mu1) ** 2
            gain = (x2 - mu2).abs()
            if s2:
                v2, cov = blurred[1] - mu2 * mu2, blurred[2] - mu1 * mu2
                ssim = (1.0 - (1.0 - d_mu2) * (2.0 * cov + C2) / (v1 + v2 + C2)).clamp(min=0.0)
                ratio = (1.0 + gain) / (1.0 + (x1 - mu1).abs()) - 1.0
                for j, d in enumerate((ssim, ratio.clamp(min=0.0), (-ratio).clamp(min=0.0))):
                    norm4 = (d**4).mean((0, 2, 3)).clamp(min=1e-24) ** 0.25
                    total = total + s2 * (self.s2w[:, s, 0, j] @ d.mean((0, 2, 3)) + self.s2w[:, s, 1, j] @ norm4)
            if need_xcn:
                inv = 1.0 / (2.0 * v1.clamp(min=0.0) + C2)
                added = (gain - (x1 - mu1).abs()).clamp(min=0.0)  # structure the original does not have
                d = 4.0 * d_mu2 + ((blurred[-1] - d_mu2).clamp(min=0.0) + 0.5 * added**2) * inv
                if xcn:
                    total = total + xcn * (self.xcnw[:, s] @ d.mean((0, 2, 3)))
                if xcn_peak:
                    # 4th-power spatial norm of contrast-masked XYB error hunts localized Butteraugli spikes
                    # (e.g. eyes, cheek scars, fine faces surrounded by smooth sky) without overflowing f32.
                    d_cap = d.clamp(max=25.0)
                    peak = (d_cap**4).mean((0, 2, 3)).clamp(min=1e-24) ** 0.25
                    total = total + xcn_peak * (self.xcnw[:, s] @ peak)
        return total


class HfSharp:
    """Asymmetric multi-scale high-frequency sharpness retention on luma (scales 1:1 and 1:2).

    Penalises only lost local Laplacian RMS energy (`e_rec < e_orig`) so neural smoothing/waxiness on
    skin pores, stubble, hair, and fine textures is prevented without ever rewarding artificial ringing.
    """

    def __init__(self, ref_luma: Tensor):
        k = ref_luma.new_tensor([[0.0, -0.25, 0.0], [-0.25, 1.0, -0.25], [0.0, -0.25, 0.0]]).view(1, 1, 3, 3)
        self.k = k
        with torch.no_grad():
            self.e0 = self._energy(ref_luma)
            self.e1 = self._energy(F.avg_pool2d(ref_luma, 2)) if min(ref_luma.shape[-2:]) >= 16 else None

    def _energy(self, y: Tensor) -> Tensor:
        padding = "reflect" if min(y.shape[-2:]) > 1 else "replicate"
        lap = F.conv2d(F.pad(y, (1, 1, 1, 1), mode=padding), self.k)
        return torch.sqrt(F.avg_pool2d(lap * lap, 5, stride=1, padding=2) + 1e-6)

    def __call__(self, y: Tensor) -> Tensor:
        loss = F.relu(self.e0 - self._energy(y)).pow(2).mean()
        if self.e1 is not None:
            loss = 0.65 * loss + 0.35 * F.relu(self.e1 - self._energy(F.avg_pool2d(y, 2))).pow(2).mean()
        return loss


def s2_score(raw: float) -> float:
    """The metric's published 0..100 mapping of S2raw."""
    x = raw * 0.9562382616834844
    x = 2.326765642916932 * x - 0.020884521182843837 * x * x + 6.248496625763138e-05 * x**3
    return 100.0 - 10.0 * x**0.6276336467831387 if x > 0 else 100.0


# ---------------------------------------------------------------------------------------------------------------------
# The objective
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Terms:
    """Weights of the distortion terms."""

    ssim: float = 0.006
    s2: float = 0.0
    xcn: float = 0.0
    xcn_peak: float = 0.0
    hf_sharp: float = 0.0
    chroma: float = 0.0
    mse: float = 1.0


# fixed weights for perceptual coefficient search + BCN refit on finished encodes
PERCEPTUAL = dict(s2=6e-5, xcn=0.03, xcn_peak=0.012, hf_sharp=0.25, chroma=2.0)


class Distortion:
    """D(rgb) against a fixed target. rgb and target are [1, 3, H, W] in display-referred [0, 1]."""

    def __init__(self, target: Tensor, terms: Terms, alpha: Tensor | None = None):
        self.target, self.terms, self.alpha = target, terms, None if alpha is None else alpha.clamp(min=0.02)
        self.lum = luma_weights(target)
        ref_y = luma(target, self.lum) if (terms.ssim or terms.hf_sharp) else None
        self.ssim = BlockSsim(ref_y) if terms.ssim else None
        self.hf = HfSharp(ref_y) if terms.hf_sharp else None
        self.opsin = Opsin(target) if (terms.s2 or terms.xcn or terms.xcn_peak) else None

    def __call__(self, rgb: Tensor, hard_clamp: bool = False, psy_scale: float = 1.0) -> Tensor:
        """hard_clamp drops the gradient of clipped values, which makes value and gradient agree (weight refits)."""
        t = self.terms
        x = rgb.clamp(0.0, 1.0) if hard_clamp else clamp01(rgb)
        if self.alpha is not None:
            x = torch.lerp(self.target, x, self.alpha)
        d = t.mse * F.mse_loss(x, self.target)
        y_x = luma(x, self.lum) if (self.ssim or (self.hf and psy_scale > 0)) else None
        if self.ssim:
            d = d + t.ssim * self.ssim(y_x)
        if psy_scale > 0:
            if self.hf and t.hf_sharp:
                d = d + (t.hf_sharp * psy_scale) * self.hf(y_x)
            if t.chroma:
                e = x - self.target
                y = luma(e, self.lum)
                d = d + (t.chroma * psy_scale) * 0.5 * (((e[:, 2:] - y) / 1.772) ** 2 + ((e[:, :1] - y) / 1.402) ** 2).mean()
            if self.opsin:
                d = d + self.opsin.measure(x, t.s2 * psy_scale, t.xcn * psy_scale, t.xcn_peak * psy_scale)
        return d


def ms_ssim(a: Tensor, b: Tensor) -> Tensor:
    """Multi-scale SSIM of two luma planes [1, 1, H, W] (Wang et al. 2003), with fewer octaves on small pictures."""
    x = torch.arange(11, device=a.device, dtype=a.dtype) - 5
    k = torch.exp(-(x**2) / (2 * 1.5**2))
    k = k / k.sum()
    weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
    levels = max(1, min(5, int(math.log2(max(min(a.shape[-2:]) / 11, 1))) + 1))
    blur = lambda z: F.conv2d(F.conv2d(z.transpose(0, 1), k.view(1, 1, 1, -1)), k.view(1, 1, -1, 1)).transpose(0, 1)
    if min(a.shape[-2:]) < 11:
        return 1.0 - BlockSsim(b)(a)
    out = a.new_ones(())
    for i in range(levels):
        ma, mb, aa, bb, ab = blur(torch.cat((a, b, a * a, b * b, a * b), 1)).unbind(1)
        cs = (2 * (ab - ma * mb) + 9e-4) / (aa - ma * ma + bb - mb * mb + 9e-4)
        s = cs * (2 * ma * mb + 1e-4) / (ma * ma + mb * mb + 1e-4) if i == levels - 1 else cs
        out = out * s.mean().clamp(min=1e-6) ** (weights[i] / sum(weights[:levels]))
        a, b = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
    return out


@torch.no_grad()
def metrics(rgb: Tensor, target: Tensor, alpha: Tensor | None = None) -> dict[str, float]:
    """PSNR, block SSIM, MS-SSIM and the SSIMULACRA2 estimate of an 8-bit result. alpha blends both over white."""
    if alpha is not None:
        rgb, target = rgb * alpha + 1 - alpha, target * alpha + 1 - alpha
    ya, yb = luma(rgb), luma(target)
    mse = float(((rgb - target) ** 2).mean())
    out = dict(
        psnr=99.0 if mse == 0 else round(-10 * math.log10(mse), 4),
        ssim_y=round(1 - float(BlockSsim(yb)(ya)), 6),
        ms_ssim_y=round(float(ms_ssim(ya, yb)), 6),
    )
    if min(target.shape[-2:]) >= 8:
        out["ssimulacra2_estimate"] = round(s2_score(float(Opsin(target).measure(rgb, 1.0, 0.0))), 3)
    return out

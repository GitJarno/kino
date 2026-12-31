"""Reference codec for the `.kino` (KNP3) version 1 bitstream, in NumPy and plain Python.

This module is the executable form of SPEC.md: section numbers in the comments refer to it. It has no PyTorch
dependency, reads nothing but the bytes of a file, and is written for clarity first. The trainer uses it to write
every file and to decode the result again before it is accepted.

    python -m trainer.spec_codec info   image.kino
    python -m trainer.spec_codec verify image.kino
    python -m trainer.spec_codec decode image.kino out.png [--stage 1|2|3]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

MAGIC, VERSION, HEADER_BYTES = b"KNP3", 1, 32
MODE_NEURAL, MODE_FLAT, MODE_NEURAL_ALPHA = 0, 1, 2
FLAG_PREVIEW, FLAG_DITHER, FLAG_CROSS_GATE, FLAG_HALF_OWN = 0x01, 0x02, 0x10, 0x20
FLAGS_KNOWN = FLAG_PREVIEW | FLAG_DITHER | FLAG_CROSS_GATE | FLAG_HALF_OWN
TILE_H = 128
EXACT_F32 = 1 << 24  # integers below this are exact in f32, whatever the order of summation


class KinoError(ValueError):
    """The bytes are not a valid KNP3 version 1 file, or a model cannot be written as one."""


# ---------------------------------------------------------------------------------------------------------------------
# Probability tables (section 4.1)
# ---------------------------------------------------------------------------------------------------------------------
LBMIN, LBN, WLBN, DN = -26, 59, 96, 32


def _laplace_tables():
    ib = np.exp(-(LBMIN + np.arange(WLBN)) / 8.0)
    d = (np.arange(DN) - 16) / 32.0
    a = ib[:LBN, None]
    fn = np.clip(np.floor(0.5 * np.exp(-(0.5 + d) * a) * 4096.0 + 0.5), 1, 4094).astype(np.int64)
    fp = np.minimum(np.maximum(np.floor(0.5 * np.exp(-(0.5 - d) * a) * 4096.0 + 0.5), 1), 4095 - fn).astype(np.int64)
    wfn = np.clip(np.floor(0.5 * np.exp(-0.5 * ib) * 4096.0 + 0.5), 1, 2047).astype(np.int64)
    qr = np.clip(np.floor(np.minimum(np.exp(-ib), 0.996) * 4096.0 + 0.5), 0, 4080).astype(np.int64)
    return fn, fp, wfn, qr


def _geometric_tables():
    qr = np.arange(4081)
    pn, rem = np.maximum(4096 - qr, 1), np.full(4081, 4081)
    gf = np.empty((4081, 15), np.int64)
    for s in range(14):
        t = np.minimum((rem * pn + 2048) >> 12, rem)
        rem = rem - t
        gf[:, s] = t + 1
    gf[:, 14] = rem + 1
    return gf, np.concatenate((np.zeros((4081, 1), np.int64), np.cumsum(gf, 1)), 1)


FN, FP, WFN, QR = _laplace_tables()
F0 = 4096 - FN - FP
GF, GC = _geometric_tables()
GEO_BITS = -np.log2(GF / 4096.0)


def q_step(q_idx: int) -> float:
    """Step size of a transmitted tensor (section 5)."""
    return 2.0 ** -(q_idx >> 1) * (math.sqrt(0.5) if q_idx & 1 else 1.0)


# ---------------------------------------------------------------------------------------------------------------------
# Configuration, geometry and tensor order (sections 2, 3 and 5)
# ---------------------------------------------------------------------------------------------------------------------
PROFILES = {
    "u2+": dict(q_ch=0, h_ch=24, f_ch=16, cross_gate=False),
    "u3+": dict(q_ch=24, h_ch=24, f_ch=12, cross_gate=True),
    "u3+max": dict(q_ch=24, h_ch=24, f_ch=16, cross_gate=True),
}


@dataclass(frozen=True)
class Config:
    """The header fields that shape a neural image."""

    width: int
    height: int
    scales: int
    q_ch: int = 24
    h_ch: int = 24
    f_ch: int = 12
    cross_gate: bool = True
    half_own: bool = False
    preview: bool = True
    dither: bool = True
    arm_h0: int = 16
    arm_h1: int = 8
    tile_w: int = 400
    primaries: int = 0

    def __post_init__(self):
        def need(ok, what):
            if not ok:
                raise KinoError(f"unsupported configuration: {what}")

        need(1 <= self.width <= 16384 and 1 <= self.height <= 16384, f"size {self.width}x{self.height}")
        need(3 <= self.scales <= 8, f"scales {self.scales}")
        need(self.q_ch in (0, 16, 24), f"q_ch {self.q_ch}")
        need(self.h_ch in (16, 24, 32), f"h_ch {self.h_ch}")
        need(self.f_ch in (12, 16, 24), f"f_ch {self.f_ch}")
        need(all(h % 4 == 0 and 4 <= h <= 60 for h in (self.arm_h0, self.arm_h1)), "context model width")
        need(1 <= self.tile_w <= 65535, f"tile_w {self.tile_w}")
        need(self.primaries in (0, 1), f"primaries {self.primaries}")

    @property
    def flags(self) -> int:
        return (
            FLAG_PREVIEW * self.preview
            | FLAG_DITHER * self.dither
            | FLAG_CROSS_GATE * self.cross_gate
            | FLAG_HALF_OWN * self.half_own
        )

    @cached_property
    def dims(self) -> list[tuple[int, int]]:
        """(w, h) of every scale."""
        d = [(self.width, self.height)]
        while len(d) < self.scales:
            d.append(((d[-1][0] + 1) >> 1, (d[-1][1] + 1) >> 1))
        return d

    @property
    def planes(self) -> int:
        return self.scales + 2

    @cached_property
    def scale_of(self) -> list[int]:
        """Planes 0..3 are D1, D2, D3 and LL at half resolution, then one plane per coarser scale."""
        return [1, 1, 1, 1] + [p - 2 for p in range(4, self.planes)]

    def plane_shape(self, p: int) -> tuple[int, int]:
        w, h = self.dims[self.scale_of[p]]
        return h, w

    @property
    def n2(self) -> int:
        """Planes at scale 2 and coarser."""
        return self.scales - 2

    @property
    def preview_inputs(self) -> int:
        return self.n2 + (8 if self.q_ch else 0)

    def ifce_offset(self, p: int) -> int:
        return sum((self.planes - 1 - i) * 3 for i in range(p))

    def tile_width(self, p: int) -> int:
        sc = self.scale_of[p]
        return self.tile_w if sc == 1 else min(self.tile_w, {2: 256, 3: 128}.get(sc, 64))

    def tile_grid(self, p: int) -> tuple[int, int]:
        """(columns, rows) of the skewed tiles of a causal plane."""
        h, w = self.plane_shape(p)
        return -(-(w + 3 * (TILE_H - 1)) // self.tile_width(p)), -(-h // TILE_H)

    def stage_planes(self, stage: int) -> list[int]:
        """Planes of progressive stage 1, 2 or 3 in decoding order."""
        return {1: list(range(self.planes - 1, 3, -1)), 2: [3], 3: [2, 1, 0]}[stage]


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    frac: int | None = None  # None: synthesis tensor. 7 or 8: integer tensor of the context model in Q7 / Q8.

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    @property
    def max_q_idx(self) -> int:
        return 30 if self.frac is None else 2 * self.frac


def tensor_specs(cfg: Config) -> list[TensorSpec]:
    """Every quantised tensor in canonical stream order (section 5, item 3)."""
    q, h, f, n2, p = cfg.q_ch, cfg.h_ch, cfg.f_ch, cfg.n2, cfg.planes
    i1 = (4 if cfg.half_own else 4 + n2) + (8 if q else 0)
    t = [("up", (n2, 8))]
    if q:
        t += [
            ("a2", (q, n2)),
            ("a2b", (q,)),
            ("g2", (q, n2)),
            ("g2b", (q,)),
            ("d2", (q, 25)),
            ("d2b", (q,)),
            ("v2", (8, q)),
            ("v2b", (8,)),
        ]
    t += [
        ("a1", (h, i1)),
        ("a1b", (h,)),
        ("g1", (h, i1)),
        ("g1b", (h,)),
        ("d1", (h, 25)),
        ("d1b", (h,)),
        ("v1", (8, h)),
        ("v1b", (8,)),
    ]
    t += [("atom", (4, 36)), ("a0", (f, 12)), ("a0b", (f,))]
    if cfg.cross_gate:
        t += [("g0", (f, 8)), ("g0b", (f,))]
    t += [
        ("d0", (f, 9)),
        ("d0b", (f,)),
        ("w2", (8, f)),
        ("w2b", (8,)),
        ("w3", (3, 8)),
        ("ws", (3, 12)),
        ("dy", (4, 9)),
        ("dya", (4, 8)),
        ("dyab", (4,)),
    ]
    if cfg.preview:
        t.append(("r4", (3, cfg.preview_inputs)))
    out = [TensorSpec(n, s) for n, s in t]
    for first, head, ni, a in (("arm_c", "arm_h0", 22, cfg.arm_h0), ("arm_m", "arm_h1", 10, cfg.arm_h1)):
        out += [
            TensorSpec(f"{first}_w1", (ni, a), 7),
            TensorSpec(f"{first}_b1", (a,), 8),
            TensorSpec(f"{first}_sm", (ni,), 8),
            TensorSpec(f"{first}_sl", (ni,), 8),
            TensorSpec(f"{head}_w2", (a, a), 7),
            TensorSpec(f"{head}_b2", (a,), 8),
            TensorSpec(f"{head}_wm", (a,), 8),
            TensorSpec(f"{head}_wl", (a,), 8),
        ]
    return out + [TensorSpec("ifce_w", (3 * p * (p - 1) // 2,), 7), TensorSpec("ifce_b", (3 * p,), 7)]


@dataclass
class Model:
    """Everything a neural file carries, as integers and verbatim floats."""

    cfg: Config
    q: dict[str, np.ndarray]  # integer symbols of every tensor in tensor_specs(cfg)
    q_idx: dict[str, int]  # step index of every tensor
    b3: np.ndarray  # [3] f32 output bias
    bo: np.ndarray  # [2, 2] Q15 output bias of the causal and the detail head
    cal: list[tuple[int, int, int]]  # (gain, bias, floor) per plane
    planes: list[np.ndarray] = field(default_factory=list)  # integer latents, [h, w] per plane
    r4b: np.ndarray | None = None  # [3] f32 preview bias

    def floats(self, dtype=np.float32) -> dict[str, np.ndarray]:
        """Synthesis tensors as the decoder uses them."""
        t = {
            s.name: (self.q[s.name].astype(np.float64) * q_step(self.q_idx[s.name])).astype(dtype)
            for s in tensor_specs(self.cfg)
            if s.frac is None
        }
        t["b3"] = np.asarray(self.b3, np.float32).astype(dtype)
        if self.cfg.preview:
            t["r4b"] = np.asarray(self.r4b, np.float32).astype(dtype)
        return t

    def arm_ints(self) -> dict[str, np.ndarray]:
        """Context-model tensors in Q7 / Q8 (section 5, item 2)."""
        out = {}
        for s in tensor_specs(self.cfg):
            if s.frac is None:
                continue
            qi = self.q_idx[s.name]
            if qi & 1 or not 0 <= qi <= s.max_q_idx:
                raise KinoError(f"{s.name}: step index {qi} is not allowed for an integer tensor")
            v = self.q[s.name].astype(np.int64) << (s.frac - qi // 2)
            if np.abs(v).max(initial=0) > 2047:
                raise KinoError(f"{s.name}: integer weight outside [-2047, 2047]")
            out[s.name] = v
        return out


# ---------------------------------------------------------------------------------------------------------------------
# Header (section 2)
# ---------------------------------------------------------------------------------------------------------------------
_HEADER = struct.Struct("<4sBBBBHHBBBBHBBIII")


def pack_header(
    mode: int, cfg: Config | None, width: int, height: int, ends: tuple[int, int, int], primaries: int = 0
) -> bytes:
    c = cfg
    shape = (c.flags, c.scales) if c else (0, 0)
    nets = (
        (c.q_ch, c.h_ch, c.f_ch, (c.arm_h1 // 4) << 4 | c.arm_h0 // 4, c.tile_w, c.primaries)
        if c
        else (0, 0, 0, 0, 0, primaries)
    )
    return _HEADER.pack(MAGIC, VERSION, mode, *shape, width, height, *nets, 0, *ends)


@dataclass(frozen=True)
class Header:
    mode: int
    width: int
    height: int
    primaries: int
    ends: tuple[int, int, int]
    cfg: Config | None


def parse_header(data: bytes) -> Header:
    if len(data) < HEADER_BYTES:
        raise KinoError("file is shorter than its 32-byte header")
    magic, version, mode, flags, scales, w, h, qc, hc, fc, arm, tile_w, prim, reserved, *ends = _HEADER.unpack_from(
        data
    )
    if magic != MAGIC or version != VERSION:
        raise KinoError("not a KNP3 version 1 file")
    if mode > 2 or flags & ~FLAGS_KNOWN or reserved:
        raise KinoError("reserved header bits or an unknown mode are set")
    if mode == MODE_FLAT:  # every other field of the neural modes is ignored
        if scales or prim > 1 or not (1 <= w <= 16384 and 1 <= h <= 16384):
            raise KinoError("invalid header of a palette image")
        if set(ends) != {len(data)}:
            raise KinoError("file length does not match its header")
        return Header(mode, w, h, prim, tuple(ends), None)
    if not HEADER_BYTES <= ends[0] <= ends[1] <= ends[2]:
        raise KinoError("stage offsets are not ascending")
    cfg = Config(
        w,
        h,
        scales,
        qc,
        hc,
        fc,
        bool(flags & FLAG_CROSS_GATE),
        bool(flags & FLAG_HALF_OWN),
        bool(flags & FLAG_PREVIEW),
        bool(flags & FLAG_DITHER),
        (arm & 15) * 4,
        (arm >> 4) * 4,
        tile_w,
        prim,
    )
    return Header(mode, w, h, prim, tuple(ends), cfg)


class Reader:
    """Little-endian cursor that refuses to read past its end."""

    def __init__(self, data: bytes, pos: int = 0, end: int | None = None):
        self.data, self.pos, self.end = data, pos, len(data) if end is None else end
        if self.end > len(data):
            raise KinoError("file is truncated")

    def take(self, fmt: str):
        n = struct.calcsize("<" + fmt)
        if self.pos + n > self.end:
            raise KinoError("section is truncated")
        v = struct.unpack_from("<" + fmt, self.data, self.pos)
        self.pos += n
        return v

    def array(self, dtype: str, count: int) -> np.ndarray:
        n = np.dtype(dtype).itemsize * count
        if self.pos + n > self.end:
            raise KinoError("section is truncated")
        a = np.frombuffer(self.data, dtype, count, self.pos)
        self.pos += n
        return a


# ---------------------------------------------------------------------------------------------------------------------
# rANS with 16-bit renormalisation, 12-bit frequencies and states that start at zero (section 4.2)
# ---------------------------------------------------------------------------------------------------------------------
SCALAR_LIMIT = 200_000  # below this many symbols plain integers beat array calls


def symbol_ops(
    e: np.ndarray, fn: np.ndarray, fp: np.ndarray, qr: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(steps per value, freq, cum) of the coding steps of signed values e, in decoding order: sign, then magnitude."""
    mag, f0 = np.abs(e), 4096 - fn - fp
    escapes = np.maximum(mag - 1, 0) // 14
    count = 1 + np.where(mag > 0, escapes + 1, 0)
    first = np.cumsum(count) - count
    freq, cum = np.empty(int(count.sum()), np.int64), np.empty(int(count.sum()), np.int64)
    r = np.repeat(qr, count)
    freq[:], cum[:] = GF[r, 14], GC[r, 14]  # escapes, unless overwritten below
    freq[first] = np.where(e == 0, f0, np.where(e < 0, fn, fp))
    cum[first] = np.where(e == 0, 0, np.where(e < 0, f0, f0 + fn))
    nz = np.flatnonzero(mag)
    last, sym = first[nz] + count[nz] - 1, mag[nz] - 1 - 14 * escapes[nz]
    freq[last], cum[last] = GF[qr[nz], sym], GC[qr[nz], sym]
    return count, freq, cum


def _rans_encode_numba_impl(state, freq, cum, n):
    o = np.argsort(state, kind="stable")
    length = np.bincount(state, minlength=n)
    end = np.cumsum(length)
    st = np.zeros(n, np.int64)
    total = int(len(state))
    words = np.empty(total + n + 4, np.uint16)
    offsets = np.zeros(n + 1, np.int64)
    pos = 0
    for s in range(n):
        v = np.int64(0)
        start = int(end[s] - length[s])
        stop = int(end[s])
        w0 = pos
        for k in range(stop - 1, start - 1, -1):
            idx = o[k]
            f = freq[idx]
            c = cum[idx]
            if v >= (f << 20):
                words[pos] = np.uint16(v & 0xFFFF)
                pos += 1
                v >>= 16
            v = ((v // f) << 12) + (v % f) + c
        st[s] = v
        # reverse this state's emitted words in place
        a, b = w0, pos - 1
        while a < b:
            tmp = words[a]
            words[a] = words[b]
            words[b] = tmp
            a += 1
            b -= 1
        offsets[s + 1] = pos
    return st, words[:pos], offsets


try:
    from numba import njit as _njit

    _rans_encode_jit = _njit(cache=True)(_rans_encode_numba_impl)
except Exception:
    _rans_encode_jit = None


def rans_encode(state: np.ndarray, freq: np.ndarray, cum: np.ndarray, n: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """Codes steps given in decoding order. Returns the n final states and the words of every state in reading order."""
    if len(state) < SCALAR_LIMIT:
        st, out = [0] * n, [[] for _ in range(n)]
        for i, f, c in zip(state[::-1].tolist(), freq[::-1].tolist(), cum[::-1].tolist()):
            v = st[i]
            if v >= f << 20:
                out[i].append(v & 0xFFFF)
                v >>= 16
            st[i] = ((v // f) << 12) + v % f + c
        return np.array(st, np.int64), [np.array(w[::-1], np.uint16) for w in out]
    if _rans_encode_jit is not None:
        st, words, offsets = _rans_encode_jit(
            np.ascontiguousarray(state, np.int64),
            np.ascontiguousarray(freq, np.int64),
            np.ascontiguousarray(cum, np.int64),
            int(n),
        )
        return st, [words[int(offsets[i]) : int(offsets[i + 1])].copy() for i in range(n)]
    # states are independent: code the k-th step of all of them together
    o = np.argsort(state, kind="stable")
    length = np.bincount(state, minlength=n)
    end = np.cumsum(length)
    by_length = np.argsort(-length, kind="stable")
    st, used = np.zeros(n, np.int64), np.zeros(n, np.int64)
    buf = np.zeros((n, int(length.max()) + 1), np.uint16)
    freq, cum = freq[o], cum[o]
    for k in range(int(length.max())):
        i = by_length[: np.searchsorted(-length[by_length], -k)]
        j = end[i] - 1 - k
        f, v = freq[j], st[i]
        full = v >= (f << 20)
        w = i[full]
        buf[w, used[w]] = v[full] & 0xFFFF
        used[w] += 1
        v = np.where(full, v >> 16, v)
        st[i] = ((v // f) << 12) + v % f + cum[j]
    return st, [buf[i, : used[i]][::-1] for i in range(n)]


_GC_ROWS: list[list[int]] = []


class RansDecoder:
    """Reads symbols in decoding order. `values` takes any number; each state sees its own in the given order."""

    def __init__(self, states: np.ndarray, lengths: np.ndarray, words: np.ndarray, symbols: int):
        end = np.cumsum(lengths)
        self.scalar = symbols <= SCALAR_LIMIT
        as_kind = (lambda a: a.tolist()) if self.scalar else (lambda a: a)
        self.st, self.end, self.pos = as_kind(states.astype(np.int64)), as_kind(end), as_kind(end - lengths)
        self.words = as_kind(np.append(words.astype(np.int64), 0))
        if self.scalar and not _GC_ROWS:
            _GC_ROWS.extend(GC.tolist())

    def values(
        self, i: np.ndarray, fn: np.ndarray, fp: np.ndarray, qr: np.ndarray, group: np.ndarray | None = None
    ) -> np.ndarray:
        """Signed values on states i. group: ascending labels of runs of distinct states (None: one run)."""
        if self.scalar:
            return self._sequential(i, fn, fp, qr)
        if group is None:
            return self._together(i, fn, fp, qr)
        cuts = np.flatnonzero(np.diff(group)) + 1
        return np.concatenate(
            [self._together(i[a:b], fn[a:b], fp[a:b], qr[a:b]) for a, b in zip([0, *cuts], [*cuts, len(i)])]
        )

    def _sequential(self, i, fn, fp, qr) -> np.ndarray:
        st, pos, end, words, out = self.st, self.pos, self.end, self.words, []
        for j, n, p, r in zip(i.tolist(), fn.tolist(), fp.tolist(), qr.tolist()):
            v = st[j]
            c, f0 = v & 4095, 4096 - n - p
            f, cum, sign = (f0, 0, 0) if c < f0 else (n, f0, -1) if c < f0 + n else (p, f0 + n, 1)
            mag, more = 0, True
            while True:
                v = f * (v >> 12) + c - cum
                if v < 65536 and pos[j] < end[j]:
                    v = v << 16 | words[pos[j]]
                    pos[j] += 1
                if not sign or not more:
                    break
                row, c = _GC_ROWS[r], v & 4095
                k = bisect_right(row, c, 0, 15) - 1
                f, cum = row[k + 1] - row[k], row[k]
                more = k == 14
                mag += 14 if more else k + 1
            st[j] = v
            out.append(sign * mag)
        return np.array(out, np.int64)

    def _advance(self, i, freq, cum):
        v = self.st[i]
        v = freq * (v >> 12) + (v & 4095) - cum
        more = (v < 65536) & (self.pos[i] < self.end[i])
        j = i[more]
        v[more] = (v[more] << 16) | self.words[self.pos[j]]
        self.pos[j] += 1
        self.st[i] = v

    def _together(self, i, fn, fp, qr) -> np.ndarray:
        f0 = 4096 - fn - fp
        c = self.st[i] & 4095
        zero, neg = c < f0, (c >= f0) & (c < f0 + fn)
        self._advance(i, np.where(zero, f0, np.where(neg, fn, fp)), np.where(zero, 0, np.where(neg, f0, f0 + fn)))
        mag = np.zeros(len(i), np.int64)
        j = np.flatnonzero(~zero)
        while len(j):
            r = qr[j]
            k = (GC[r, 1:15] <= (self.st[i[j]] & 4095)[:, None]).sum(1)
            self._advance(i[j], GF[r, k], GC[r, k])
            mag[j] += np.where(k < 14, k + 1, 14)
            j = j[k == 14]
        return np.where(neg, -mag, mag)

    def clean(self) -> bool:
        """Every state ended at zero with all of its words read."""
        return not np.any(self.st) and np.array_equal(self.pos, self.end)


def laplace_bits(e: np.ndarray, lb: np.ndarray, d: np.ndarray, floor: int) -> np.ndarray:
    """Exact cost in bits of coding e with the tables above."""
    fn, fp, a = FN[lb, d], FP[lb, d], np.abs(e)
    r, k = QR[np.maximum(lb, floor)], np.maximum(a - 1, 0) // 14
    tail = k * GEO_BITS[r, 14] + GEO_BITS[r, np.maximum(a - 1, 0) - 14 * k]
    return np.where(e == 0, -np.log2((4096 - fn - fp) / 4096.0), -np.log2(np.where(e < 0, fn, fp) / 4096.0) + tail)


# ---------------------------------------------------------------------------------------------------------------------
# WeightBlock (section 5)
# ---------------------------------------------------------------------------------------------------------------------
_W_ZERO = -np.log2((4096 - 2 * WFN) / 4096.0)
_W_SIGN = -np.log2(WFN / 4096.0)


def weight_bits(symbols: np.ndarray) -> tuple[float, int]:
    """(bits, lb_idx) of one tensor at its best table row, without the two descriptor bytes."""
    a = np.abs(np.asarray(symbols, np.int64).reshape(-1))
    nz = a[a > 0]
    if not len(nz):
        return 0.0, 255
    k = (nz - 1) // 14
    last = np.bincount(nz - 1 - 14 * k, minlength=14)
    bits = (
        (len(a) - len(nz)) * _W_ZERO + len(nz) * _W_SIGN + k.sum() * GEO_BITS[QR, 14] + GEO_BITS[QR][:, :14] @ last[:14]
    )
    lb = int(np.argmin(bits))
    return float(bits[lb]), lb


def weight_block_bytes(model: Model) -> int:
    """Estimated size of the whole block (exact to within a word or two)."""
    bits = sum(weight_bits(model.q[s.name])[0] for s in tensor_specs(model.cfg))
    return weight_bytes_from_bits(model.cfg, bits)


def weight_bytes_from_bits(cfg: Config, bits: float) -> int:
    fixed = 28 + 3 * cfg.planes + 12 * cfg.preview + 2 * len(tensor_specs(cfg)) + 8
    return fixed + math.ceil(bits / 8)


def encode_weights(model: Model) -> bytes:
    cfg, specs = model.cfg, tensor_specs(model.cfg)
    out = [
        struct.pack("<3f", *np.asarray(model.b3, np.float32)),
        struct.pack("<4i", *(int(v) for v in np.asarray(model.bo).reshape(-1))),
    ]
    if any(not 0 <= g <= 255 or not -127 <= b <= 127 or not 0 <= f < LBN for g, b, f in model.cal):
        raise KinoError("plane parameters outside their range")
    out += [struct.pack("<BbB", *c) for c in model.cal]
    if cfg.preview:
        out.append(struct.pack("<3f", *np.asarray(model.r4b, np.float32)))
    rows = []
    for s in specs:
        v = np.asarray(model.q[s.name], np.int64).reshape(-1)
        if v.size != s.size or not 0 <= model.q_idx[s.name] <= s.max_q_idx:
            raise KinoError(f"{s.name}: wrong size or step index")
        lb = weight_bits(v)[1]
        out.append(struct.pack("<BB", model.q_idx[s.name], lb))
        if lb != 255:
            rows.append((v, lb))
    e = np.concatenate([v for v, _ in rows] or [np.zeros(0, np.int64)])
    lb = np.concatenate([np.full(len(v), k) for v, k in rows] or [np.zeros(0, np.int64)])
    _, freq, cum = symbol_ops(e, WFN[lb], WFN[lb], QR[lb])
    st, runs = rans_encode(np.zeros(len(freq), np.int64), freq, cum, 1)
    return b"".join(out) + struct.pack("<II", int(st[0]), len(runs[0])) + runs[0].astype("<u2").tobytes()


def decode_weights(r: Reader, cfg: Config) -> Model:
    b3 = np.array(r.take("3f"), np.float32)
    bo = np.array(r.take("4i"), np.int64).reshape(2, 2)
    cal = [r.take("BbB") for _ in range(cfg.planes)]
    if any(b == -128 or f >= LBN for _, b, f in cal):
        raise KinoError("plane parameters outside their range")
    r4b = np.array(r.take("3f"), np.float32) if cfg.preview else None
    specs = tensor_specs(cfg)
    desc = [r.take("BB") for _ in specs]
    state, n = r.take("II")
    dec = RansDecoder(np.array([state]), np.array([n]), r.array("<u2", n), 0)
    q, q_idx = {}, {}
    for s, (qi, lb) in zip(specs, desc):
        known = qi <= s.max_q_idx and not (s.frac is not None and qi & 1)
        if lb != 255 and (lb >= WLBN or not known):
            raise KinoError(f"{s.name}: invalid descriptor")
        row = np.full(s.size, 0 if lb == 255 else lb)
        v = np.zeros(s.size, np.int64) if lb == 255 else dec.values(0 * row, WFN[row], WFN[row], QR[row])
        q[s.name], q_idx[s.name] = v.reshape(s.shape), qi if known else 0  # the step of an all-zero tensor is ignored
    if not dec.clean():
        raise KinoError("weight stream does not end cleanly")
    return Model(cfg, q, q_idx, b3, bo, cal, [], r4b)


# ---------------------------------------------------------------------------------------------------------------------
# Integer context model (sections 4.3 and 4.4)
# ---------------------------------------------------------------------------------------------------------------------
C12 = ((-1, 0), (0, -1), (-1, -1), (1, -1), (-2, 0), (0, -2), (-2, -1), (2, -1), (-1, -2), (1, -2), (-3, 0), (0, -3))
CROSS = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
Q6_LIMIT = 4096


def rshift_round(x, s: int):
    """floor(x / 2^s + 1/2)"""
    return (x + (1 << (s - 1))) >> s


def hswish_q7(z):
    return (z * np.clip(z + 384, 0, 768) + 384) // 768


def soft_q9(r):
    r = np.minimum(r, 8191)
    return (r << 8) // (2048 + r)


def causal_taps(cfg: Config, p: int) -> np.ndarray:
    """[cells, 12] raster index of every own-plane tap inside its skewed tile, -1 where the tap reads zero."""
    h, w = cfg.plane_shape(p)
    tw = cfg.tile_width(p)
    y, x = np.divmod(np.arange(h * w), w)
    band, r = y // TILE_H, y % TILE_H
    col, t = (x + 3 * r) // tw, (x + 3 * r) % tw
    out = np.empty((h * w, 12), np.int64)
    for k, (dx, dy) in enumerate(C12):
        r2 = np.maximum(r + dy, 0)
        xs = col * tw - 3 * r2
        f_min, e_max = np.maximum(0, -xs), np.minimum(tw - 1, w - 1 - xs)
        t3 = np.minimum(np.maximum(t + dx + 3 * dy, f_min), np.maximum(e_max, f_min))
        out[:, k] = np.where((e_max >= f_min) & (t3 < t), (band * TILE_H + r2) * w + xs + t3, -1)
    return out


def parent_taps(cfg: Config, p: int) -> np.ndarray | None:
    """[cells, 5] raster index into plane p + 1 of the parent and its cross, mirrored by the cell's phase."""
    if p == cfg.planes - 1:
        return None
    h, w = cfg.plane_shape(p)
    hq, wq = cfg.plane_shape(p + 1)
    y, x = np.divmod(np.arange(h * w), w)
    mx, my = 2 * (x & 1) - 1, 2 * (y & 1) - 1
    return np.stack(
        [np.clip((y >> 1) + my * dy, 0, hq - 1) * wq + np.clip((x >> 1) + mx * dx, 0, wq - 1) for dx, dy in CROSS], 1
    )


def lanes_per_tile(cfg: Config, p: int, states: int) -> int:
    """Largest power of two that fits: every tile of plane p owns this many states."""
    tiles = math.prod(cfg.tile_grid(p))
    if states < tiles:
        raise KinoError(f"plane {p} needs at least {tiles} states")
    return 1 << (min(states // tiles, TILE_H).bit_length() - 1)


def causal_order(cfg: Config, p: int, states: int) -> tuple[np.ndarray, np.ndarray]:
    """(state, rank) of every cell. Cells of equal rank sit on different states; TILE_H / lanes ranks make one step."""
    h, w = cfg.plane_shape(p)
    tw, nc, lanes = cfg.tile_width(p), cfg.tile_grid(p)[0], lanes_per_tile(cfg, p, states)
    y, x = np.divmod(np.arange(h * w), w)
    r = y % TILE_H
    u = x + 3 * r
    return ((y // TILE_H) * nc + u // tw) * lanes + r % lanes, (u % tw) * (TILE_H // lanes) + r // lanes


def on_threads(f, items) -> list:
    """[f(x) for x in items]. NumPy lets other threads run while it works on large arrays."""
    items = list(items)
    if len(items) < 2:
        return [f(x) for x in items]
    with ThreadPoolExecutor(min(len(items), os.cpu_count() or 1)) as pool:
        return list(pool.map(f, items))


class IntModel:
    """The context model as integers."""

    def __init__(self, cfg: Config, ints: dict[str, np.ndarray], bo: np.ndarray):
        self.cfg, self.t, self.bo = cfg, ints, np.asarray(bo, np.int64).reshape(2, 2)
        self.peaks = [0]  # one bound per batch of sums; appending is safe on several threads
        self.f = {k: v.astype(np.float64) for k, v in ints.items()}  # f64 products are exact far beyond 2^24

    @classmethod
    def of(cls, model: Model) -> IntModel:
        return cls(model.cfg, model.arm_ints(), model.bo)

    @property
    def peak(self) -> int:
        """Largest |bias| + sum of |terms| of any sum so far. No partial sum exceeds it, in whatever order they add."""
        return max(self.peaks)

    def _sum(self, bias: np.ndarray, half: int, *terms: tuple[np.ndarray, str, int]) -> np.ndarray:
        """bias plus the products of (inputs, weight name, factor). half is the constant that rounding adds later."""
        total, size = bias, np.abs(bias) + float(half)
        for a, name, k in terms:
            a, w = a.astype(np.float64, copy=False), self.f[name]
            total = total + k * (a @ w).astype(np.int64)
            size = size + k * (np.abs(a) @ np.abs(w))
        self.peaks.append(int(np.max(size, initial=0)))
        return total

    def q6(self, plane: np.ndarray, p: int) -> np.ndarray:
        return np.clip(plane.astype(np.int64) << (6 - min(self.cfg.scale_of[p], 4)), -Q6_LIMIT, Q6_LIMIT)

    def ifce(self, p: int, planes: list[np.ndarray]) -> np.ndarray:
        """[cells, 3] linear features from every coarser plane."""
        cfg = self.cfg
        h, w = cfg.plane_shape(p)
        f = np.tile(self.t["ifce_b"][3 * p : 3 * p + 3] << 6, (h, w, 1))
        mag, off = np.abs(f) + 64, cfg.ifce_offset(p)
        for q in range(p + 1, cfg.planes):
            sh = cfg.scale_of[q] - cfg.scale_of[p]
            hq, wq = cfg.plane_shape(q)
            z = self.q6(planes[q], q)[np.minimum(np.arange(h) >> sh, hq - 1)][
                :, np.minimum(np.arange(w) >> sh, wq - 1), None
            ]
            k = self.t["ifce_w"][off + 3 * (q - p - 1) : off + 3 * (q - p)]
            f = f + z * k
            mag = mag + np.abs(z * k)
        self.peaks.append(int(mag.max()))
        return rshift_round(f, 7).reshape(-1, 3)

    def causal_static(self, p: int, planes: list[np.ndarray]) -> np.ndarray:
        """[cells, 9]: parent, its four differences, three plane features, parent activity: known before the plane."""
        h, w = self.cfg.plane_shape(p)
        taps = parent_taps(self.cfg, p)
        v = np.zeros((h * w, 5), np.int64) if taps is None else self.q6(planes[p + 1], p + 1).reshape(-1)[taps]
        d = np.clip(v[:, 1:] - v[:, :1], -Q6_LIMIT, Q6_LIMIT)
        act = soft_q9(2 * np.abs(v[:, 1:] - v[:, :1]).sum(1))
        return np.concatenate((v[:, :1], d, self.ifce(p, planes), act[:, None]), 1)

    @staticmethod
    def causal_inputs(s: np.ndarray, static: np.ndarray) -> np.ndarray:
        """[n, 22] from the 12 own-plane taps (Q6) and the static part."""
        a = np.abs
        act = (
            2 * (a(s[:, 0] - s[:, 1]) + a(s[:, 0] - s[:, 2]) + a(s[:, 1] - s[:, 2]) + a(s[:, 1] - s[:, 3]))
            + a(s[:, 0] - s[:, 4])
            + a(s[:, 1] - s[:, 5])
            + a(s[:, 0])
            + a(s[:, 1])
        )
        return np.concatenate((s, static[:, :8], soft_q9(act)[:, None], static[:, 8:]), 1)

    def own_taps(self, p: int, plane: np.ndarray, taps: np.ndarray) -> np.ndarray:
        return np.append(self.q6(plane, p).reshape(-1), 0)[taps]  # index -1 is the appended zero

    def detail_inputs(self, p: int, planes: list[np.ndarray]) -> np.ndarray:
        """[cells, 10] for D3, D2 or D1, from finished half-resolution planes only."""
        h, w = self.cfg.plane_shape(p)

        def ring(q):
            z = np.pad(self.q6(planes[q], q), 1, mode="edge")
            return {(dx, dy): z[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] for dy in (-1, 0, 1) for dx in (-1, 0, 1)}

        near, corner = ((-1, 0), (1, 0), (0, -1), (0, 1)), ((-1, -1), (1, -1), (-1, 1), (1, 1))
        c = ring(3)
        f = [
            4 * np.abs(c[-1, 0] - c[1, 0]),
            4 * np.abs(c[0, -1] - c[0, 1]),
            2 * sum(np.abs(c[0, 0] - c[t]) for t in near),
        ]
        for q in (p + 1, p + 2):
            if q < 3:
                m = {t: np.abs(v) for t, v in ring(q).items()}
                f += [8 * m[0, 0], 4 * sum(m[t] for t in near) + 3 * sum(m[t] for t in corner)]
            else:
                f += [np.zeros((h, w), np.int64)] * 2
        return np.concatenate((self.ifce(p, planes), np.stack([soft_q9(v).reshape(-1) for v in f], 1)), 1)

    def raw(self, c: np.ndarray, head: int) -> tuple[np.ndarray, np.ndarray]:
        """(m_raw, l_raw) in Q15 from Q6 inputs. head 0: causal planes, 1: detail planes."""
        a, b = (("arm_c", "arm_h0"), ("arm_m", "arm_h1"))[head]
        c = c.astype(np.float64)
        h1 = hswish_q7(rshift_round(self._sum(self.t[a + "_b1"] << 5, 32, (c, a + "_w1", 1)), 6))
        h2 = h1 + hswish_q7(rshift_round(self._sum(self.t[b + "_b2"] << 6, 64, (h1, b + "_w2", 1)), 7))
        m = self._sum(self.bo[head, 0], 0, (c, a + "_sm", 2), (h2, b + "_wm", 1))
        l = self._sum(self.bo[head, 1], 0, (c, a + "_sl", 2), (h2, b + "_wl", 1))
        return m, l

    def params(self, p: int, m: np.ndarray, l: np.ndarray, gain: int, bias: int):
        """(rounded mean, offset index, log-scale index)"""
        k = 17 - min(self.cfg.scale_of[p], 4)
        mu = (m * gain + (1 << (k - 1))) >> k
        mi = (mu + 16) >> 5
        return mi, mu - (mi << 5) + 16, np.clip(((l + (bias << 10) + 2048) >> 12) - LBMIN, 0, LBN - 1)

    def plane_raw(self, p: int, planes: list[np.ndarray], chunk: int = 1 << 16) -> tuple[np.ndarray, np.ndarray]:
        """(m_raw, l_raw) of a whole plane whose context is all known: any plane in the encoder, details in decoders."""
        if p < 3:
            c = self.detail_inputs(p, planes)
            part = lambda i: self.raw(c[i : i + chunk], 1)
        else:
            c, taps = self.causal_static(p, planes), causal_taps(self.cfg, p)
            part = lambda i: self.raw(
                self.causal_inputs(self.own_taps(p, planes[p], taps[i : i + chunk]), c[i : i + chunk]), 0
            )
        m, l = zip(*on_threads(part, range(0, len(c), chunk)))
        return np.concatenate(m), np.concatenate(l)


def fit_calibration(
    im: IntModel, p: int, plane: np.ndarray, m: np.ndarray, l: np.ndarray, gain: int, bias: int
) -> tuple[float, tuple[int, int, int]]:
    """Coordinate search for the (gain, bias, floor) of one plane that minimises its exact rANS bits."""
    v = plane.reshape(-1).astype(np.int64)

    def cost(g, b, f):
        mi, d, lb = im.params(p, m, l, g, b)
        return float(laplace_bits(v - mi, lb, d, f).sum())

    gain, bias = int(np.clip(gain, 0, 255)), int(np.clip(bias, -127, 127))
    best = (cost(gain, bias, 0), (gain, bias, 0))
    for db in (-16, -8, -4, -2, -1, 1, 2, 4, 8, 16):
        b = int(np.clip(bias + db, -127, 127))
        best = min(best, (cost(gain, b, 0), (gain, b, 0)))
    for dg in (-16, -8, -4, -2, 2, 4, 8, 16):
        g = int(np.clip(gain + dg, 0, 255))
        best = min(best, (cost(g, best[1][1], 0), (g, best[1][1], 0)))
    g, b, _ = best[1]
    for f in range(10, 38, 2):
        best = min(best, (cost(g, b, f), (g, b, f)))
    return best


# ---------------------------------------------------------------------------------------------------------------------
# Progressive stage chunks (section 6)
# ---------------------------------------------------------------------------------------------------------------------
def auto_states(cfg: Config, planes: list[int], coded_bytes: float) -> int:
    """States balancing wire framing (~0.5-1%) against full GPU thread occupancy."""
    px = cfg.width * cfg.height
    budget = max(1, int(coded_bytes * 0.01 / 2))
    if planes and planes[0] < 3:
        floor = 512 if px >= 1_000_000 else 256 if px >= 250_000 else 64 if px >= 16_384 else 16
        return min(1024, max(floor, 1 << (budget.bit_length() - 1)))
    tiles = max((math.prod(cfg.tile_grid(p)) for p in planes), default=1)
    lanes = max(1, min(8, budget // tiles))
    return min(tiles << (lanes.bit_length() - 1), max(tiles, 4096))


def encode_stage(
    im: IntModel, stage: int, planes: list[np.ndarray], cal, states: int | None = None
) -> tuple[bytes, float]:
    """(chunk, exact bits of its symbols before stream overhead)"""
    cfg, order = im.cfg, im.cfg.stage_planes(stage)
    skip = sum(1 << k for k, p in enumerate(order) if not planes[p].any())
    todo, bits = [], 0.0
    for p in (p for p in order if planes[p].any()):
        m, l = im.plane_raw(p, planes)
        if max(np.abs(m).max() * max(cal[p][0], 1), np.abs(l).max()) >= (1 << 31) - (1 << 18):
            raise KinoError(f"plane {p}: model output does not fit 32-bit arithmetic")
        mi, d, lb = im.params(p, m, l, *cal[p][:2])
        e = planes[p].reshape(-1).astype(np.int64) - mi
        bits += float(laplace_bits(e, lb, d, cal[p][2]).sum())
        todo.append((p, e, FN[lb, d], FP[lb, d], QR[np.maximum(lb, cal[p][2])]))
    if im.peak >= EXACT_F32:
        raise KinoError(f"context model partial sum {im.peak} reaches 2^24")
    n = states or auto_states(cfg, [t[0] for t in todo], bits / 8)
    if stage < 3:
        n = max([n] + [math.prod(cfg.tile_grid(t[0])) for t in todo])
    parts = []
    for p, e, fn, fp, qr in todo:
        state, rank = causal_order(cfg, p, n) if p >= 3 else (np.arange(len(e)) % n, np.arange(len(e)))
        o = np.argsort(rank, kind="stable")
        count, freq, cum = symbol_ops(e[o], fn[o], fp[o], qr[o])
        parts.append((np.repeat(state[o], count), freq, cum))
    st, runs = (
        rans_encode(*(np.concatenate(x) for x in zip(*parts)), n)
        if parts
        else (np.zeros(n, np.int64), [np.zeros(0, np.uint16)] * n)
    )
    length = np.array([len(r) for r in runs])
    if length.max() > 65535:
        raise KinoError(f"stage {stage} needs more than {n} states")
    size = lambda mean: int((1 + 2 * (np.abs(length - mean) > 127)).sum())
    mean = min((int(round(float(length.mean()))), int(np.median(length))), key=size)
    table = b"".join(
        struct.pack("<b", v - mean) if abs(v - mean) <= 127 else struct.pack("<bH", -128, v) for v in length.tolist()
    )
    words = np.concatenate(runs).astype("<u2").tobytes()
    return struct.pack("<HHH", n, skip, mean) + st.astype("<u4").tobytes() + table + words, bits


def decode_stage(im: IntModel, stage: int, planes: list[np.ndarray], cal, r: Reader) -> bool:
    """Fills `planes` in place from one chunk. Returns whether every state ended at zero with all words read."""
    cfg = im.cfg
    n, skip, mean = r.take("HHH")
    if not n or skip >> len(cfg.stage_planes(stage)):
        raise KinoError(f"stage {stage}: no states, or a skipped plane that does not exist")
    states = r.array("<u4", n)
    length = np.empty(n, np.int64)
    for i in range(n):
        d = r.take("b")[0]
        length[i] = r.take("H")[0] if d == -128 else mean + d
    if length.min() < 0:
        raise KinoError("negative run length")
    todo = [p for k, p in enumerate(cfg.stage_planes(stage)) if not skip >> k & 1]
    dec = RansDecoder(
        states, length, r.array("<u2", int(length.sum())), sum(math.prod(cfg.plane_shape(p)) for p in todo)
    )
    for p in todo:
        out = planes[p].reshape(-1)
        g, b, f = cal[p]
        if p < 3:
            mi, d, lb = im.params(p, *im.plane_raw(p, planes), g, b)
            k = np.arange(len(out))
            out[:] = mi + dec.values(k % n, FN[lb, d], FP[lb, d], QR[np.maximum(lb, f)], k // n)
            continue
        state, rank = causal_order(cfg, p, n)
        steps = np.argsort(rank, kind="stable")
        cuts = np.flatnonzero(np.diff(rank[steps] // (TILE_H // lanes_per_tile(cfg, p, n)))) + 1
        static, taps, q6 = im.causal_static(p, planes), causal_taps(cfg, p), np.zeros(len(out) + 1, np.int64)
        sh = 6 - min(cfg.scale_of[p], 4)
        for i in np.split(steps, cuts):  # one step of every tile: contexts come from earlier steps only
            mi, d, lb = im.params(p, *im.raw(im.causal_inputs(q6[taps[i]], static[i]), 0), g, b)
            v = mi + dec.values(state[i], FN[lb, d], FP[lb, d], QR[np.maximum(lb, f)], rank[i])
            out[i] = v
            q6[i] = np.clip(v << sh, -Q6_LIMIT, Q6_LIMIT)
    return dec.clean()


# ---------------------------------------------------------------------------------------------------------------------
# Float synthesis (section 7). Arrays are [h, w, channels].
# ---------------------------------------------------------------------------------------------------------------------
def hswish(x):
    return x * np.clip(x + 3, 0, 6) * x.dtype.type(1 / 6)


def upsample2x(x: np.ndarray, k: np.ndarray, w_out: int, h_out: int) -> np.ndarray:
    """Separable 8-tap interpolation, horizontal then vertical, mirrored taps on odd samples (7.1)."""
    for axis, n_out in ((1, w_out), (0, h_out)):
        o = np.arange(n_out)
        odd, base = (o & 1).astype(bool), (o >> 1) + np.where(o & 1, -3, -4)
        shape = [1, 1, 1]
        shape[axis] = n_out
        y = 0
        for j in range(8):
            y = y + np.where(odd, k[7 - j], k[j]).astype(x.dtype).reshape(shape) * np.take(
                x, np.clip(base + j, 0, x.shape[axis] - 1), axis
            )
        x = y
    return x


def bilinear(x: np.ndarray, w_out: int, h_out: int, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Clamp-to-edge bilinear sampling at the centres of output pixels xs, ys (which may lie outside the image)."""

    def taps(o, n_out, n_in):
        u = (o + 0.5) / n_out * n_in - 0.5
        i = np.floor(u).astype(np.int64)
        return np.clip(i, 0, n_in - 1), np.clip(i + 1, 0, n_in - 1), (u - i).astype(x.dtype)

    x0, x1, fx = taps(xs, w_out, x.shape[1])
    y0, y1, fy = taps(ys, h_out, x.shape[0])
    fx, fy = fx[None, :, None], fy[:, None, None]
    top, bottom = x[y0], x[y1]
    return (1 - fy) * ((1 - fx) * top[:, x0] + fx * top[:, x1]) + fy * ((1 - fx) * bottom[:, x0] + fx * bottom[:, x1])


def depthwise(x: np.ndarray, k: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-channel K x K filter with edge clamping."""
    ks = math.isqrt(k.shape[1])
    r = ks // 2
    h, w, _ = x.shape
    p = np.pad(x, ((r, r), (r, r), (0, 0)), mode="edge")
    y = np.broadcast_to(b, x.shape).copy()
    for j in range(ks):
        for i in range(ks):
            y += k[:, j * ks + i] * p[j : j + h, i : i + w]
    return y


def _gated_stage(x, t, tag):
    """hs(A x + a) * (G x + g), a residual 5 x 5 depthwise filter, then the linear feature head (7.2, 7.3)."""
    h = hswish(x @ t["a" + tag].T + t[f"a{tag}b"]) * (x @ t["g" + tag].T + t[f"g{tag}b"])
    h = h + hswish(depthwise(h, t["d" + tag], t[f"d{tag}b"]))
    return h @ t["v" + tag].T + t[f"v{tag}b"]


class Synthesis:
    """Float decoder for one model. Rows are rendered on demand, so a check can look at a part of a large image."""

    def __init__(self, model: Model, planes: list[np.ndarray] | None = None, dtype=np.float32):
        cfg = self.cfg = model.cfg
        t = self.t = model.floats(dtype)
        planes = model.planes if planes is None else planes
        norm = lambda p: planes[p].astype(dtype)[..., None] * dtype(2.0 ** -min(cfg.scale_of[p], 4))
        cur = norm(cfg.planes - 1)
        for s in range(cfg.scales - 1, 2, -1):
            cur = np.concatenate((norm(s + 1), upsample2x(cur, t["up"][s - 2], *cfg.dims[s - 1])), -1)
        self.lin2, self.own1 = cur, np.concatenate([norm(p) for p in range(4)], -1)
        w1, h1 = cfg.dims[1]
        x1 = [self.own1] if cfg.half_own else [self.own1, upsample2x(cur, t["up"][0], w1, h1)]
        self.f_q = None
        if cfg.q_ch:
            self.f_q = _gated_stage(cur, t, "2")
            x1.append(bilinear(self.f_q, w1, h1, np.arange(w1), np.arange(h1)))
        self.f_h = _gated_stage(np.concatenate(x1, -1), t, "1")
        self.a_h = self.f_h @ t["dya"].T + t["dyab"]

    def preview(self) -> np.ndarray:
        """Quarter-resolution RGB of the linear preview head, which needs the coarse planes only (7.2, item 4)."""
        x = self.lin2 if self.f_q is None else np.concatenate((self.lin2, self.f_q), -1)
        return x @ self.t["r4"].T + self.t["r4b"]

    def first_paint(self) -> np.ndarray:
        """[H, W, 3] picture of stage 1: the preview head, or the whole network if the file has none."""
        w, h = self.cfg.dims[0]
        return bilinear(self.preview(), w, h, np.arange(w), np.arange(h)) if self.cfg.preview else self.rgb()

    def rows(self, y0: int, y1: int) -> np.ndarray:
        """[y1 - y0, W, 3] of the full-resolution stage, evaluated two pixels beyond every edge and cropped (7.4)."""
        cfg, t, dt = self.cfg, self.t, self.own1.dtype
        ys, xs = np.arange(y0 - 2, y1 + 2), np.arange(-2, cfg.width + 2)
        z = np.zeros((len(ys), len(xs), 4), dt)
        h1, w1, _ = self.own1.shape
        for ty in range(-3, 3):
            iy = np.flatnonzero((ys + ty) % 2 == 0)
            cy = np.clip((ys[iy] + ty) >> 1, 0, h1 - 1)
            for tx in range(-3, 3):
                ix = np.flatnonzero((xs + tx) % 2 == 0)
                cx = np.clip((xs[ix] + tx) >> 1, 0, w1 - 1)
                z[iy[:, None], ix] += t["atom"][:, (ty + 3) * 6 + tx + 3] * self.own1[cy[:, None], cx]
        f = bilinear(self.f_h, cfg.width, cfg.height, xs, ys)
        x0 = np.concatenate((z, f), -1)
        h = hswish(x0 @ t["a0"].T + t["a0b"])
        if cfg.cross_gate:
            h = h * (f @ t["g0"].T + t["g0b"])
        h = (h + hswish(depthwise(h, t["d0"], t["d0b"])))[1:-1, 1:-1]
        e = hswish(h @ t["w2"].T + t["w2b"])
        base = t["b3"] + e @ t["w3"].T + x0[1:-1, 1:-1] @ t["ws"].T
        luma = base @ np.array([0.299, 0.587, 0.114], dt)
        n, w = y1 - y0, cfg.width
        a = bilinear(self.a_h, w, cfg.height, np.arange(w), np.arange(y0, y1))
        delta = np.zeros((n, w), dt)
        for j in range(3):
            for i in range(3):
                delta += (a @ t["dy"][:, j * 3 + i]) * luma[j : j + n, i : i + w]
        return base[1:-1, 1:-1] + delta[..., None]

    def rgb(self, strip: int = 256) -> np.ndarray:
        h = self.cfg.height
        return np.concatenate([self.rows(y, min(y + strip, h)) for y in range(0, h, strip)])


def dither_offsets(width: int, y0: int, y1: int) -> np.ndarray:
    """[rows, W, 3] triangular R2 offsets in units of one 8-bit level (7.5)."""
    x, y = np.arange(width, dtype=np.uint64), np.arange(y0, y1, dtype=np.uint64)[:, None]
    u = x * np.uint64(3242174889) + y * np.uint64(2447445414)
    c = np.arange(3, dtype=np.uint64) * np.uint64(1431655765)
    f = ((u[..., None] + c) & np.uint64(0xFFFFFFFF)).astype(np.float32) * np.float32(2.3283064365386963e-10)
    return np.where(f < 0.5, np.sqrt(2 * f) - 1, 1 - np.sqrt(np.maximum(2 - 2 * f, 0))).astype(np.float32)


def to_u8(rgb: np.ndarray, dither: bool, y0: int = 0) -> np.ndarray:
    if dither:
        rgb = rgb + (dither_offsets(rgb.shape[1], y0, y0 + rgb.shape[0]) / np.float32(255)).astype(rgb.dtype)
    return np.floor(np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------------------------
# Flat index coder (section 8.1): adaptive binary logistic mixing on integers.
# The same source runs as plain Python on lists or, when numba is installed, as machine code on arrays.
# ---------------------------------------------------------------------------------------------------------------------
try:
    from numba import njit as _njit

    _jit, JIT = _njit(cache=True), True
except ImportError:
    _jit, JIT = (lambda f: f), False

M32 = 0xFFFFFFFF


def _logistic_tables():
    p = (np.arange(4096) + 0.5) / 4096.0
    stretch = np.floor(256.0 * np.log(p / (1.0 - p)) + 0.5).astype(np.int64)
    k = np.arange(2817)
    return stretch, np.clip(np.floor(65536.0 / (1.0 + np.exp(-(k - 1408) / 128.0)) + 0.5), 1, 65535).astype(np.int64)


STRETCH, SQUASH = _logistic_tables()


@_jit
def _hash(h, v):
    t = ((h ^ ((v + 0x9E3779B9) & 0xFFFFFFFF)) * 0x2C1B3C6D) & 0xFFFFFFFF
    return t ^ (t >> 15)


@_jit
def _code_bit(kind, cx, bit, dec, prob, count, wt, s, at, rc, buf, stretch, squash):
    """One adaptive binary decision. rc = [x1, x2, xx, position]; `bit` is ignored when decoding."""
    dot = 0
    for i in range(7):
        j = (i << 20) + (_hash(cx[i], kind * 31 + i) & 0xFFFFF)
        at[i] = j
        n = int(count[j]) * 10
        v = int(stretch[int(prob[j]) >> 4]) * n
        s[i] = v // (n + 6) if v >= 0 else -(-v // (n + 6))
        dot += wt[kind * 8 + i] * s[i]
    s[7] = 77
    dot += wt[kind * 8 + 7] * 77
    q = int(squash[min(max((dot >> 11) + 1408, 0), 2816)])
    x1, x2 = rc[0], rc[1]
    xm = x1 + (((x2 - x1) * q) >> 16)
    if dec:
        bit = 1 if rc[2] <= xm else 0
    if bit:
        x2 = xm
    else:
        x1 = xm + 1
    while ((x1 ^ x2) & 0xFF000000) == 0:
        k = rc[3]
        if dec:
            rc[2] = ((rc[2] << 8) & 0xFFFFFFFF) | (int(buf[k]) if k < len(buf) else 0)
        elif k < len(buf):
            buf[k] = x2 >> 24
        rc[3] = k + 1
        x1 = (x1 << 8) & 0xFFFFFFFF
        x2 = ((x2 << 8) & 0xFFFFFFFF) | 255
    rc[0], rc[1] = x1, x2
    err = (bit << 16) - q
    for i in range(8):
        wt[kind * 8 + i] = min(max(wt[kind * 8 + i] + ((err * s[i]) >> 19), -16384), 16384)
    for i in range(7):
        j = at[i]
        p, n = int(prob[j]), int(count[j])
        v = ((65535 if bit else 0) - p) * 10
        prob[j] = p + (v // (n * 10 + 16) if v >= 0 else -(-v // (n * 10 + 16)))
        if n < 250:
            count[j] = n + 1
    return bit


@_jit
def _flat_pass(dec, x, w, h, prob, count, wt, last, cx, s, at, seen, rc, buf, stretch, squash):
    """Codes (dec = 0) or decodes (dec = 1) the raster index map x in place."""
    ml = run = 0
    for i in range(w * h):
        px, py = i % w, i // w

        l1, l2, l3, r1, r2, r3 = px >= 1, px >= 2, px >= 3, px + 1 < w, px + 2 < w, px + 3 < w
        a = int(x[i - 1]) if l1 else 256
        e = int(x[i - 2]) if l2 else 256
        west3 = int(x[i - 3]) if l3 else 256
        b = c = d = u = v = ne3 = nw3 = g = z = t = 256
        if py >= 1:
            k = i - w
            b = int(x[k])
            if l1:
                c = int(x[k - 1])
            if r1:
                d = int(x[k + 1])
            if r2:
                u = int(x[k + 2])
            if l2:
                v = int(x[k - 2])
            if r3:
                ne3 = int(x[k + 3])
            if l3:
                nw3 = int(x[k - 3])
        if py >= 2:
            k = i - 2 * w
            g = int(x[k])
            if r1:
                z = int(x[k + 1])
            if l1:
                t = int(x[k - 1])
        h2 = _hash(_hash(1, a), b)
        h4 = _hash(_hash(h2, c), d)
        h6 = _hash(_hash(h4, e), g)
        h10 = _hash(_hash(_hash(_hash(h6, u), v), z), t)
        slot_m = _hash(_hash(_hash(h10, west3), ne3), nw3) & 0x3FFFF
        at_m = int(last[slot_m])
        pr = int(x[at_m]) if at_m >= 0 else 257
        if pr == 257:
            ml = 0
        sym = int(x[i])
        same = (a == b) + 2 * (b == d) + 4 * (a == c) + 8 * (b == c) + 16 * (a == e) + 32 * (b == g)
        hit, slot = -1, 0
        for k in range(6):
            cand = a if k == 0 else b if k == 1 else c if k == 2 else d if k == 3 else e if k == 4 else g
            if cand > 255:
                continue
            dup = False
            for j in range(slot):
                if seen[j] == cand:
                    dup = True
            if dup:
                continue
            seen[slot] = cand
            m = (pr == cand) * 2 + (pr == 257)
            cx[0], cx[1], cx[2], cx[3] = _hash(h2, slot), _hash(h4, slot), _hash(h6, slot), _hash(h10, slot)
            cx[4] = _hash(_hash(7, min(run, 31) * 8 + slot), a)
            cx[5] = _hash(_hash(9, m * 8 + slot), min(ml, 15))
            cx[6] = _hash(_hash(11, cand), same)
            if _code_bit(slot, cx, 1 if sym == cand else 0, dec, prob, count, wt, s, at, rc, buf, stretch, squash):
                hit = cand
                break
            slot += 1
        if hit < 0:
            node = 1
            for k in range(7, -1, -1):
                cx[0], cx[1] = _hash(_hash(21, node), a), _hash(_hash(22, node), b)
                cx[2], cx[3] = _hash(_hash(_hash(23, node), a), b), _hash(24, node)
                cx[4], cx[5] = _hash(_hash(25, node), pr), _hash(_hash(_hash(26, node), h4), 0)
                cx[6] = _hash(_hash(27, node), d)
                node = node * 2 + _code_bit(
                    8 + (1 if k > 3 else 0), cx, (sym >> k) & 1, dec, prob, count, wt, s, at, rc, buf, stretch, squash
                )
            hit = node & 255
        x[i] = hit
        ml = ml + 1 if pr == hit else 0
        run = run + 1 if a == hit else 0
        last[slot_m] = i


def _flat_run(dec: int, x, w: int, h: int, rc, buf):
    cells = 7 << 20
    weights = ([358] * 7 + [0]) * 16
    if JIT:
        arr = lambda v: np.asarray(v, np.int64)
        rc = arr(rc)
        _flat_pass(
            dec,
            x,
            w,
            h,
            np.full(cells, 32768, np.uint16),
            np.zeros(cells, np.uint8),
            arr(weights),
            np.full(1 << 18, -1, np.int64),
            arr([0] * 7),
            arr([0] * 8),
            arr([0] * 7),
            arr([0] * 6),
            rc,
            buf,
            STRETCH,
            SQUASH,
        )
    else:
        _flat_pass(
            dec,
            x,
            w,
            h,
            [32768] * cells,
            bytearray(cells),
            weights,
            [-1] * (1 << 18),
            [0] * 7,
            [0] * 8,
            [0] * 7,
            [0] * 6,
            rc,
            buf,
            STRETCH.tolist(),
            SQUASH.tolist(),
        )
    return rc


def flat_flush(x1: int) -> bytes:
    """Two closing bytes naming a number inside the final interval; the sum carries into the first of them."""
    return struct.pack(">H", (x1 >> 16) + 1)


def flat_encode(index: np.ndarray) -> bytes:
    """Lossless code of an [H, W] map of byte-sized indices."""
    h, w = index.shape
    size = 3 * w * h + 1024
    while True:
        x = index.astype(np.uint8).reshape(-1).copy()
        buf = np.zeros(size, np.uint8) if JIT else bytearray(size)
        rc = _flat_run(0, x if JIT else bytearray(x.tobytes()), w, h, [0, M32, 0, 0], buf)
        if rc[3] <= size:
            return bytes(buf[: rc[3]]) + flat_flush(int(rc[0]))
        size = 29 * w * h + 1024  # no map can need more: 14 decisions of at most 16 bits per pixel


def flat_decode(data: bytes, w: int, h: int) -> np.ndarray:
    xx = int.from_bytes(data[:4].ljust(4, b"\0"), "big")
    if JIT:
        x = np.zeros(w * h, np.uint8)
        _flat_run(
            1, x, w, h, [0, M32, xx, 4], np.frombuffer(data, np.uint8).copy()
        )  # compiled code needs a writable buffer
        return x.reshape(h, w)
    x = bytearray(w * h)
    _flat_run(1, x, w, h, [0, M32, xx, 4], data)
    return np.frombuffer(bytes(x), np.uint8).reshape(h, w)


def encode_flat(index: np.ndarray, palette: np.ndarray, primaries: int = 0) -> bytes:
    """Mode 1 file from an [H, W] index map and a [K, 3 or 4] byte palette."""
    k, ch = palette.shape
    h, w = index.shape
    if not 1 <= k <= 256 or ch not in (3, 4) or int(index.max()) >= k:
        raise KinoError("palette must hold 1 to 256 RGB or RGBA colours")
    coded = flat_encode(index)
    body = struct.pack("<HB", k, ch == 4) + palette.astype(np.uint8).tobytes() + struct.pack("<I", len(coded)) + coded
    end = HEADER_BYTES + len(body)
    return pack_header(MODE_FLAT, None, w, h, (end, end, end), primaries) + body


# ---------------------------------------------------------------------------------------------------------------------
# Alpha plane of Mode 2 (section 8.2)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Alpha:
    levels: np.ndarray  # ascending u8 values, first 0 and last 255
    index: np.ndarray  # [H, W] level of every pixel
    smooth: int = 120

    def encode(self) -> bytes:
        k = len(self.levels)
        if (
            not 2 <= k <= 255
            or (np.diff(self.levels.astype(int)) <= 0).any()
            or int(self.index.max()) >= k
            or not 0 <= self.smooth <= 255
        ):
            raise KinoError("alpha needs 2 to 255 ascending levels")
        coded = flat_encode(self.index)
        return (
            struct.pack("<BB", k, self.smooth)
            + self.levels.astype(np.uint8).tobytes()
            + struct.pack("<I", len(coded))
            + coded
        )

    @staticmethod
    def decode(r: Reader, w: int, h: int) -> Alpha:
        k, smooth = r.take("BB")
        levels = r.array("u1", k).copy()
        a = Alpha(levels, flat_decode(r.array("u1", r.take("I")[0]).tobytes(), w, h), smooth)
        if k < 2 or int(a.index.max()) >= k:
            raise KinoError("alpha index outside its levels")
        return a

    def render(self) -> np.ndarray:
        """8-bit alpha after interval-clamped smoothing: soft ramps lose their steps, hard edges and flat areas stay."""
        lv, idx, k = self.levels.astype(np.float32), self.index.astype(np.int64), len(self.levels)
        h, w = idx.shape
        a = lv[idx]
        if self.smooth:
            near = lambda v: [
                np.pad(v, 1, mode="edge")[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
            ]
            n = np.stack(near(idx))
            soft = (idx > 0) & (idx < k - 1) & (n.max(0) - n.min(0) <= 1)
            mid = 0.5 * (lv[:-1] + lv[1:])
            lo, hi = np.append(np.float32(0), mid)[idx], np.append(mid, np.float32(255))[idx]
            for _ in range(self.smooth if soft.any() else 0):
                a = np.where(soft, np.clip(sum(near(a)) * np.float32(1 / 9), lo, hi), a)
        return np.floor(np.clip(a, 0, 255) + 0.5).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------------------------
# Whole files
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Packed:
    data: bytes
    weights: int  # bytes of the WeightBlock
    stages: tuple[int, int, int]  # bytes of the three latent chunks
    alpha: int  # bytes of the AlphaPayload
    bits: tuple[float, float, float] | None  # pre-framing bits, unavailable for native packing
    peak: int  # largest possible context-model partial sum


def encode_neural(
    model: Model, alpha: Alpha | None = None, states: tuple[int | None, int | None, int | None] = (None, None, None)
) -> Packed:
    """Mode 0 file, or Mode 2 when an alpha plane is given."""
    cfg = model.cfg
    for p, a in enumerate(model.planes):
        if a.shape != cfg.plane_shape(p):
            raise KinoError(f"plane {p} has shape {a.shape}, expected {cfg.plane_shape(p)}")
    im = IntModel.of(model)
    weights = encode_weights(model)
    chunks, bits = zip(*on_threads(lambda s: encode_stage(im, s, model.planes, model.cal, states[s - 1]), (1, 2, 3)))
    ends = np.cumsum([HEADER_BYTES + len(weights) + len(chunks[0]), len(chunks[1]), len(chunks[2])]).tolist()
    tail = alpha.encode() if alpha else b""
    head = pack_header(MODE_NEURAL_ALPHA if alpha else MODE_NEURAL, cfg, cfg.width, cfg.height, tuple(ends))
    return Packed(
        head + weights + b"".join(chunks) + tail, len(weights), tuple(len(c) for c in chunks), len(tail), bits, im.peak
    )


@dataclass
class Decoded:
    header: Header
    model: Model | None = None
    alpha: Alpha | None = None
    index: np.ndarray | None = None
    palette: np.ndarray | None = None
    peak: int = 0
    stage: int = 3

    def pixels(self) -> np.ndarray:
        """[H, W, 3 or 4] bytes, exactly as a conformant decoder shows them. Stages 1 and 2 are opaque."""
        if self.index is not None:
            return self.palette[self.index]
        net = Synthesis(self.model)
        rgb = to_u8(net.first_paint() if self.stage == 1 else net.rgb(), self.model.cfg.dither)
        return np.dstack((rgb, self.alpha.render())) if self.alpha else rgb


def decode(data: bytes, stage: int = 3) -> Decoded:
    """Reads a file. stage 1 stops after the coarse planes, 2 after the low-pass plane; planes not read stay zero."""
    head = parse_header(data)
    if head.mode == MODE_FLAT:
        r = Reader(data, HEADER_BYTES)
        k, has_alpha = r.take("HB")
        if not 1 <= k <= 256 or has_alpha > 1:
            raise KinoError("invalid palette header")
        pal = r.array("u1", k * (3 + has_alpha)).reshape(k, -1).copy()
        idx = flat_decode(r.array("u1", r.take("I")[0]).tobytes(), head.width, head.height)
        if int(idx.max()) >= k or r.pos != len(data):
            raise KinoError("flat payload does not match its header")
        return Decoded(head, index=idx, palette=pal)
    cfg = head.cfg
    r = Reader(data, HEADER_BYTES, head.ends[0])
    model = decode_weights(r, cfg)
    model.planes = [np.zeros(cfg.plane_shape(p), np.int64) for p in range(cfg.planes)]
    im = IntModel.of(model)
    for s in range(1, stage + 1):
        r = r if s == 1 else Reader(data, head.ends[s - 2], head.ends[s - 1])
        if not decode_stage(im, s, model.planes, model.cal, r) or r.pos != r.end:
            raise KinoError(f"stage {s} does not end cleanly")
    out = Decoded(head, model, peak=im.peak, stage=stage)
    if head.mode == MODE_NEURAL_ALPHA and stage == 3:
        r = Reader(data, head.ends[2])
        out.alpha = Alpha.decode(r, cfg.width, cfg.height)
    if stage == 3 and r.pos != len(data):
        raise KinoError("bytes left over after the last section")
    return out


def check_roundtrip(data: bytes, model: Model, alpha: Alpha | None = None, rows: int | None = None) -> dict:
    """Decodes a freshly written file from its bytes alone and compares every symbol, weight and pixel with the source.

    rows limits the float comparison to that many image rows, which keeps the check quick on large images.
    """
    got = decode(data)
    wrong = sum(int((a != b).sum()) for a, b in zip(got.model.planes, model.planes))
    wrong += sum(int((got.model.q[k].reshape(-1) != np.asarray(v).reshape(-1)).sum()) for k, v in model.q.items())
    if alpha:
        wrong += int((got.alpha.index != alpha.index).sum()) + int((got.alpha.levels != alpha.levels).sum())
    assert wrong == 0, f"{wrong} symbols differ after decoding"
    assert got.model.q_idx == model.q_idx and list(got.model.cal) == [tuple(c) for c in model.cal], (
        "tensor descriptors differ"
    )
    source, result = on_threads(Synthesis, (model, got.model))
    h = model.cfg.height
    n = h if rows is None else min(rows, h)
    y0 = (h - n) // 2
    diff = 0.0
    for y in range(y0, y0 + n, 256):
        x, z = on_threads(lambda net: net.rows(y, min(y + 256, y0 + n)), (source, result))
        diff = max(diff, float(np.abs(x - z).max()))
    assert diff == 0.0, f"pixels differ by {diff} after decoding"
    assert got.peak < EXACT_F32, f"partial sum {got.peak} reaches 2^24"
    return dict(wrong_symbols=wrong, clean_end=True, max_pixel_diff=diff, rows_checked=n, peak=got.peak)


def info(data: bytes) -> dict:
    h = parse_header(data)
    out = dict(
        bytes=len(data),
        mode=("neural", "flat", "neural+alpha")[h.mode],
        width=h.width,
        height=h.height,
        bpp=round(8 * len(data) / (h.width * h.height), 4),
        primaries=("sRGB", "Display P3")[h.primaries],
    )
    if h.cfg:
        c = h.cfg
        out |= dict(
            scales=c.scales,
            q_ch=c.q_ch,
            h_ch=c.h_ch,
            f_ch=c.f_ch,
            tile_w=c.tile_w,
            preview=c.preview,
            dither=c.dither,
            cross_gate=c.cross_gate,
            stage1_end=h.ends[0],
            stage2_end=h.ends[1],
            stage3_end=h.ends[2],
            alpha_bytes=len(data) - h.ends[2],
        )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Reference decoder for .kino (KNP3) files")
    ap.add_argument("command", choices=("info", "verify", "decode"))
    ap.add_argument("input")
    ap.add_argument("output", nargs="?")
    ap.add_argument("--stage", type=int, default=3, choices=(1, 2, 3), help="decode only the first progressive stages")
    o = ap.parse_args(argv)
    with open(o.input, "rb") as f:
        data = f.read()
    if o.command == "info":
        print(json.dumps(info(data), indent=1))
    elif o.command == "verify":
        d = decode(data)
        print(json.dumps(dict(ok=True, peak=d.peak, **info(data)), indent=1))
    else:
        from PIL import Image

        if not o.output:
            ap.error("decode needs an output path")
        Image.fromarray(decode(data, o.stage).pixels()).save(o.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())

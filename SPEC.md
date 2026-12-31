# `.kino` (KNP3) Image Format Specification — Version 1.0

**Status:** Draft Reference Specification (`KNP3`, version `1`)
**File Extension:** `.kino`
**MIME Type:** `image/kino` (experimental)

---

## 1. Overview & Design Goals

`.kino` (`KNP3`) is a compact, progressive, GPU-native web image format combining:

1. **Hierarchical Subband Overfitted Neural Synthesis (`U2+` / `U3+`):** Eliminates full-resolution autoregressive latents in favor of four co-located half-resolution subband planes (`[D1, D2, D3, LL]`) plus a single-channel coarse pyramid (`1/4, 1/8, ..., 1/2^(S-1)`), synthesized through gated depthwise stages, centered `6×6` stride-2 transposed patterns, and per-pixel oriented `3×3` luma filters.
2. **Normative Bit-Exact Parallel Entropy Coding (`m/r<TW>x128/rB+h8`):** All probability-model arithmetic is defined over exact integers (representable exactly in IEEE-754 `f32`, with partial sums strictly `< 2^24`). Detail subbands (`D3, D2, D1`) use zero same-plane causal context and decode in a single GPU pass each; `LL` and coarse planes decode inside independent skewed parallelogram tiles with replicated tile borders.
3. **Scale-First 3-Stage Progressive Streaming:** Bitstreams are ordered `[Header + Weights] -> [Stage 1: Coarse] -> [Stage 2: LL] -> [Stage 3: Details]`, allowing a first paint from the first TCP congestion window (`<= 14 KB`) via an optional `<= 54 B` quarter-resolution linear preview head, while decoding end-to-end in a single WebGPU `queue.submit()` when fully buffered.
4. **Universal Web Modes:**
   - **Mode `0` (`Neural`):** Opaque photography (`U2+`, `U3+`, `U3+ Max`).
   - **Mode `1` (`Flat Palette`):** Lossless indexed-palette adaptive binary logistic context coder for UI screenshots, typography, icons, and vector graphics.
   - **Mode `2` (`Neural + Flat Alpha`):** Neural RGB (trained on visible pixels) paired with a Mode-1 palette alpha plane and interval-clamped soft-alpha decoder smoothing.
5. **Zero-Byte Anti-Banding:** Deterministic triangular-PDF R2 quasi-random blue-noise dithering applied at 8-bit quantization (default on, 0 bitstream bytes).

All multi-byte integers and IEEE-754 floats in the binary format are **little-endian**.

---

## 2. File Layout & 32-Byte Header

### 2.1 Top-Level Framing

| Mode | Sections in Byte Order |
|---|---|
| `0` (`Neural`) | `Header (32 B)` \| `WeightBlock` \| `Stage1 (Coarse)` \| `Stage2 (LL)` \| `Stage3 (Details)` |
| `1` (`Flat Palette`) | `Header (32 B)` \| `FlatPayload` |
| `2` (`Neural + Flat Alpha`) | `Header (32 B)` \| `WeightBlock` \| `Stage1 (Coarse)` \| `Stage2 (LL)` \| `Stage3 (Details)` \| `AlphaPayload` |

### 2.2 Fixed 32-Byte Header

| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| `0` | 4 | `[u8; 4]` | `magic` | ASCII `"KNP3"` (`0x4B, 0x4E, 0x50, 0x33`) |
| `4` | 1 | `u8` | `version` | Format version; MUST be `1` |
| `5` | 1 | `u8` | `mode` | `0` = Neural, `1` = Flat Palette, `2` = Neural + Flat Alpha |
| `6` | 1 | `u8` | `flags` | Bitfield (see §2.3) |
| `7` | 1 | `u8` | `scales` | Pyramid scales `S` (`3..=8`, Mode 0/2; `0` in Mode 1). Total planes `P = S + 2`. |
| `8` | 2 | `u16` | `width` | Image width `W` (`1..=16384`) |
| `10` | 2 | `u16` | `height` | Image height `H` (`1..=16384`) |
| `12` | 1 | `u8` | `q_ch` | Quarter-res stage width (`0` = disabled / `U2+`; `16` or `24` = `U3+`; multiple of 4) |
| `13` | 1 | `u8` | `h_ch` | Half-res stage width (`16`, `24`, or `32`; multiple of 4; default `24`) |
| `14` | 1 | `u8` | `f_ch` | Full-res stage width (`12`, `16`, or `24`; multiple of 4; `0` reserved for future pixel-shuffle) |
| `15` | 1 | `u8` | `arm_h` | Packed ARM hidden widths: `arm_h0 = (arm_h & 0x0F) * 4` (causal head, default `16`), `arm_h1 = (arm_h >> 4) * 4` (detail head, default `8`). Default byte: `0x24`. |
| `16` | 2 | `u16` | `tile_w` | Skewed-tile width `TW` for `LL` (e.g., `128`, `200`, `400`, `800`). Tile height `TH` is fixed at `128`. |
| `18` | 1 | `u8` | `primaries` | `0` = sRGB, `1` = Display P3 |
| `19` | 1 | `u8` | `reserved` | MUST be `0` |
| `20` | 4 | `u32` | `stage1_end` | Byte offset from byte `0` to end of Stage 1 (`Header + Weights + Coarse`). In Mode 1: equals total file length. |
| `24` | 4 | `u32` | `stage2_end` | Byte offset from byte `0` to end of Stage 2 (`LL`). In Mode 1: equals total file length. |
| `28` | 4 | `u32` | `stage3_end` | Byte offset from byte `0` to end of Stage 3 (`D3, D2, D1`). In Mode 0: equals total file length. In Mode 2: start of `AlphaPayload`. |

### 2.3 Header `flags` Bitfield

| Bit | Mask | Name | Meaning |
|---:|---:|---|---|
| 0 | `0x01` | `HAS_PREVIEW_HEAD` | Quarter-resolution linear RGB preview head (`r4`, `r4b`) present in WeightBlock. |
| 1 | `0x02` | `DITHER` | Apply triangular R2 dither before 8-bit quantization (recommended `1`). |
| 2 | `0x04` | `RESERVED_RESTORE` | Reserved (`0` in v1). |
| 3 | `0x08` | `RESERVED_MICRO_TEX` | Reserved optional deterministic micro-texture flag (`0` in v1). |
| 4 | `0x10` | `FULL_CROSS_GATE` | Full-res stage uses features-only cross-gating (`U3+` / `U3+ Max` = `1`; `U2+` = `0`). |
| 5 | `0x20` | `HALF_OWN_ONLY` | Half-res stage reads only its 4 own subband planes + quarter features (`1`), instead of full upsampled linear pyramid (`0`). |
| 6..7 | `0xC0` | `RESERVED` | MUST be `0`. |

---

## 3. Pyramid Geometry & Plane Indexing (Modes 0 & 2)

For image dimensions `(W, H)` and `scales = S`:

1. Scale dimensions `dims[s] = (w_s, h_s)` for `s = 0..S-1`:
   - `dims[0] = (W, H)`
   - `dims[s] = ((w_{s-1} + 1) >> 1, (h_{s-1} + 1) >> 1)` for `s >= 1`.
2. Plane count `P = S + 2`, with scale assignment `scale_of[p]`:
   - `p = 0`: `D1` (detail 1), `scale_of[0] = 1`
   - `p = 1`: `D2` (detail 2), `scale_of[1] = 1`
   - `p = 2`: `D3` (detail 3), `scale_of[2] = 1`
   - `p = 3`: `LL` (low-pass), `scale_of[3] = 1`
   - `p = 4..P-1`: coarse planes, `scale_of[p] = p - 2` (covering scales `2..S-1`).
3. Per-scale normalization factor:
   - `NORM[s] = 2^(-min(s, 4))` (`1.0, 0.5, 0.25, 0.125, 0.0625, 0.0625, ...`).
   - In integer `Q6` (`FI = 6`), a latent integer `q` at scale `s` scales to `Q6` via exact left-shift: `q << (6 - min(s, 4))`, clamped to `[-4096, 4096]` (`±64` in `Q6`).
4. **Decoding Order:** Strictly descending plane index: `p = P - 1` down to `0`:
   - **Stage 1 (Coarse):** `p = P - 1` down to `4`.
   - **Stage 2 (Low-Pass):** `p = 3` (`LL`).
   - **Stage 3 (Details):** `p = 2` (`D3`), then `p = 1` (`D2`), then `p = 0` (`D1`).

---

## 4. Normative Entropy Coding & Probability Tables

### 4.1 Discretized Laplace & Geometric Tail Tables

All frequencies sum to `M_PROB = 4096` (`12` bits). Constants: `LBMIN = -26`, `LBN = 59` (for ARM log-scales `i = 0..58`, covering `(-26 + i) / 8 ∈ [-3.25, +4.00]`), `WLBN = 96` (extended symmetric table for weight coding `i = 0..95`), `DN = 32` (fractional mean offsets `d = (j - 16) / 32` for `j = 0..31`).

For `i = 0..WLBN-1` (`ib = exp(-(LBMIN + i) / 8.0)` in IEEE-754 `f64`):
- For `i < 59` and `j = 0..31` (`d = (j - 16) / 32.0`):
  - `FN[i][j] = clamp(floor(0.5 * exp(-(0.5 + d) * ib) * 4096.0 + 0.5), 1, 4094)`
  - `FP[i][j] = min(max(floor(0.5 * exp(-(0.5 - d) * ib) * 4096.0 + 0.5), 1), 4095 - FN[i][j])`
  - `F0[i][j] = 4096 - FN[i][j] - FP[i][j]` (guaranteed `>= 1`).
- For weight coding (`i = 0..95`, symmetric `d = 0`):
  - `WFN[i] = clamp(floor(0.5 * exp(-0.5 * ib) * 4096.0 + 0.5), 1, 2047)` (and `WFP[i] = WFN[i]`, `WF0[i] = 4096 - 2 * WFN[i]`).
- Geometric decay parameter for `i = 0..WLBN-1`:
  - `QR[i] = clamp(floor(min(exp(-ib), 0.996) * 4096.0 + 0.5), 0, 4080)`.
- 15-symbol geometric tail PMF/CDF for each `qr ∈ 0..4080`:
  - `pn = max(4096 - qr, 1)`, `rem = 4096 - 15 = 4081`
  - For `s = 0..13`: `t = min((rem * pn + 2048) >> 12, rem)`; `rem -= t`; `GF[qr][s] = t + 1`
  - `GF[qr][14] = rem + 1` (escape symbol representing `+14` magnitude and another geometric draw)
  - `GC[qr][0] = 0`; `GC[qr][s+1] = GC[qr][s] + GF[qr][s]` (`GC[qr][15] == 4096`).

*Symmetry property:* For `i < 59` and `1 <= |dd| <= 15`, `FN[i][16 - dd] == FP[i][16 + dd]`, allowing GPU storage in a single compact `59 × 17` (`4 KB`) table.

### 4.2 Zero-Start 32-bit rANS16 Stream Primitive

Every rANS stream uses 32-bit state `st: u32`, 16-bit renormalization, and 12-bit frequencies:
- **Encode (reverse decoding order):** Start each state at `st = 0` (NOT `1 << 16`). To put `(freq, cum)`:
  ```
  if st >= (freq << 20):
      emit_u16(st & 0xFFFF)
      st >>= 16
  st = ((st / freq) << 12) + (st % freq) + cum
  ```
  After encoding all symbols in reverse order, reverse each state's emitted `u16` word sequence so the decoder reads forward.
- **Decode (forward order):** Initialize `(st, pos, end)` for each state from the chunk header. To advance with `(freq, cum)`:
  ```
  st = freq * (st >> 12) + (st & 4095) - cum
  if st < 65536 && pos < end:
      st = (st << 16) | words[pos]
      pos += 1
  ```
  A valid stream finishes with `st == 0` and `pos == end` for every state.
- **Signed Symbol Decode given `(mi, d_idx, lb, floor)`:**
  1. Look up `fn = FN[lb][d_idx]`, `fp = FP[lb][d_idx]`, `f0 = 4096 - fn - fp`.
  2. Let `c = st & 4095`.
     - If `c < f0`: advance `(f0, 0)`, return `mi`.
     - Else if `c < f0 + fn`: `neg = true`, advance `(fn, f0)`.
     - Else: `neg = false`, advance `(fp, f0 + fn)`.
  3. Let `qr = QR[max(lb, floor)]`, `mag = 0`. Loop:
     - Let `c = st & 4095`. Find largest `k ∈ 0..14` such that `GC[qr][k] <= c`.
     - Advance `(GF[qr][k], GC[qr][k])`.
     - If `k < 14`: `mag += k + 1`; break.
     - Else: `mag += 14`.
  4. Return `mi + (neg ? -mag : mag)`.

### 4.3 Normative Integer-in-`f32` ARM Arithmetic

Every ARM computation MUST match exact `int64` arithmetic. All intermediate dot products stay strictly below `2^24` (`~2^19.8` typical), so IEEE-754 `f32` matrix multiplies are bit-exact across all CPUs and GPUs (no FMA sensitivity, no `exp()`).

Helper definitions (exact integer):
- `rs(x, s) = (x + (1 << (s - 1))) >> s` (arithmetic right shift after adding `2^(s-1)` = `floor(x / 2^s + 0.5)`).
- `hsw(z) = (z * clamp(z + 384, 0, 768) + 384) // 768` (Euclidean floor division; in `f32`: `floor((z * clamp(z + 384.0, 0.0, 768.0) + 384.5) * (1.0 / 768.0))`, exact in `f32` for all `|z| <= 2^18`, which dot-product sums `< 2^24` guarantee).
- `soft(r) = (min(r, 8191) << 8) // (2048 + min(r, 8191))` where `r` is in `Q9` (sum of integer multiples of `1/8` times `|Q6 diff|`, clipped to `[0, 8191]`; in `f32`: `floor((256.0 * r + 0.5) / (2048.0 + r))`, output in `Q6`).

Given `Q6` integer input vector `c[0..ni-1]`, first-layer weights `(w1[ni, A] Q7, b1[A] Q8, sm[ni] Q8, sl[ni] Q8)`, and head weights `(w2[A, A] Q7, b2[A] Q8, wm[A] Q8, wl[A] Q8, bo[2] Q15)`:
```
h1[j] = hsw( rs( sum_i(c[i] * w1[i,j]) + (b1[j] << 5), 6 ) )
h2[j] = h1[j] + hsw( rs( sum_i(h1[i] * w2[i,j]) + (b2[j] << 6), 7 ) )
m_raw = bo[0] + 2 * sum_i(c[i] * sm[i]) + sum_j(h2[j] * wm[j])
l_raw = bo[1] + 2 * sum_i(c[i] * sl[i]) + sum_j(h2[j] * wl[j])
```
Per-plane parameter mapping given `sc = scale_of[p]`, `gain ∈ 0..255`, `bias ∈ -127..127` (`m_raw * gain` MUST be computed in `i32`/`i64`, and encoders MUST keep `|m_raw * gain| < 2^31`):
```
k_sh = 17 - min(sc, 4)
mu   = (m_raw * gain + (1 << (k_sh - 1))) >> k_sh      # Q5 mean (units of 1/32)
mi   = (mu + 16) >> 5                                 # rounded integer mean
d_idx = mu - (mi << 5) + 16                           # 0..31
lb   = clamp(((l_raw + (bias << 10) + 2048) >> 12) - LBMIN, 0, 58)
```

### 4.4 Context Templates (`c12p5` and `m`) & Skewed Tiles

#### 4.4.1 Cross-Plane Linear IFCE Features (`3` values, shared by all planes)
For plane `p` at cell `(x, y)` (scale `sc = scale_of[p]`):
```
f[0..3] = ifce_b[3*p .. 3*p+3] << 6        # Q13
off = sum_{pp=0..p-1} (P - 1 - pp) * 3
for q in (p+1 .. P-1):
    sq = scale_of[q]; sh = sq - sc; (wq, hq) = dims[sq]
    z = clamp(Q[q][min(y >> sh, hq - 1), min(x >> sh, wq - 1)] << (6 - min(sq, 4)), -4096, 4096)
    f[k] += z * ifce_w[off + 3*(q - p - 1) + k]    # k = 0, 1, 2
ifce[k] = rs(f[k], 7)                              # Q6
```

#### 4.4.2 Causal Planes (`p = P-1 .. 3`: Coarse + `LL`) — Skewed-Tile Template `c12p5`
- Tile height `TH = 128`. Tile width `TW_p`:
  - `p == 3` (`LL`, `sc == 1`): `TW_p = tile_w`
  - `sc == 2`: `TW_p = min(tile_w, 256)`
  - `sc == 3`: `TW_p = min(tile_w, 128)`
  - `sc >= 4`: `TW_p = min(tile_w, 64)`.
- For plane dimensions `(w, h)`, grid of tiles has `nc = ceil((w + 3 * (TH - 1)) / TW_p)` columns and `nr = ceil(h / TH)` rows.
- Cell `(x, y)` belongs to band `tb = y / TH`, local row `r = y % TH`, skewed coordinate `u = x + 3 * r`, tile column `tc = u / TW_p`, tile index `ti = tb * nc + tc`, and step `t = u % TW_p`.
- **12 causal own-plane taps `C12`:**
  `(-1,0), (0,-1), (-1,-1), (1,-1), (-2,0), (0,-2), (-2,-1), (2,-1), (-1,-2), (1,-2), (-3,0), (0,-3)`.
  **Replicated skewed-tile border rule:** For tap `(dx, dy)` at cell `(x, y)` in tile `(tb, tc)` at `(r, t)`:
  ```
  r2 = max(r + dy, 0)
  xs = tc * TW_p - 3 * r2
  f_min = max(0, -xs)
  e_max = min(TW_p - 1, w - 1 - xs)
  t3 = clamp(t + dx + 3 * dy, f_min, max(e_max, f_min))
  valid = (e_max >= f_min) && (t3 < t)
  s_own = valid ? clamp(Q[p][tb * TH + r2, xs + t3] << (6 - min(sc, 4)), -4096, 4096) : 0
  ```
- **5 parent-cross taps (`P1` = plane with `scale == sc + 1`, or `0` if `p == P - 1`):**
  Let `sh = 1`, `px = x >> 1`, `py = y >> 1`, `mx = 2 * (x & 1) - 1`, `my = 2 * (y & 1) - 1`.
  Tap coordinates in `P1` (clamped to `[0, wq-1] × [0, hq-1]`):
  - `P0 = P1[py, px]` (shifted to `Q6`, clamped `[-4096, 4096]`)
  - `P1..P4` at `(px + mx*dx, py + my*dy)` for `(dx, dy) ∈ {(-1,0), (1,0), (0,-1), (0,1)}`, each stored as `clamp(P_k - P0, -4096, 4096)`.
- **22-element input vector `c[0..21]` (fed to `c12p5` first layer + Head `H[0]`):**
  - `c[0..11]`: 12 own-plane taps `S[0..11]`
  - `c[12..16]`: `P0, clamp(P1-P0), clamp(P2-P0), clamp(P3-P0), clamp(P4-P0)`
  - `c[17..19]`: `ifce[0..2]`
  - `c[20]`: `soft(ACT12)` where `ACT12 = 2*|S0-S1| + 2*|S0-S2| + 2*|S1-S2| + 2*|S1-S3| + |S0-S4| + |S1-S5| + |S0| + |S1|` (Q9: coefficients `8 × {0.25, 0.25, 0.25, 0.25, 0.125, 0.125, 0.125, 0.125}` = `{2, 2, 2, 2, 1, 1, 1, 1}`)
  - `c[21]`: `soft(2*|P1-P0| + 2*|P2-P0| + 2*|P3-P0| + 2*|P4-P0|)`.
- **State assignment inside Stage 1 / Stage 2:**
  Given chunk state count `M_stage`, states per tile `S_tile = largest power of 2 <= min(M_stage / (nc * nr), TH)`. Tile `ti` owns states `ti * S_tile .. ti * S_tile + S_tile - 1`. At step `t`, row `r` decodes on state `ti * S_tile + (r % S_tile)` in strictly increasing order of `r` (so lane `l` decodes rows `l, l + S_tile, ...` at step `t` before step `t + 1`).

#### 4.4.3 Detail Planes (`p = 2, 1, 0`: `D3, D2, D1`) — 1-Pass Parallel Template `m`
Detail planes have **no same-plane context**; all cells in a detail plane evaluate their probability parameters in parallel from already-finished half-res planes:
- Source planes (all scale 1, shifted `<< 5`, clamped `[-4096, 4096]`, border-clamped `3×3` neighborhood `R3 = [(0,0), (-1,0), (1,0), (0,-1), (0,1), (-1,-1), (1,-1), (-1,1), (1,1)]`):
  - `L = Q[3]` (`LL`)
  - `d1 = Q[p+1]` if `p < 2` else `0` (`D3` for `p=1`; `D2` for `p=0`)
  - `d2 = Q[p+2]` if `p == 0` else `0` (`D3` for `p=0`)
- **10-element input vector `c[0..9]` (fed to `m` first layer + Head `H[1]`):**
  - `c[0..2]`: `ifce[0..2]`
  - `c[3]`: `soft(4 * |L[-1,0] - L[1,0]|)` (horizontal `LL` gradient)
  - `c[4]`: `soft(4 * |L[0,-1] - L[0,1]|)` (vertical `LL` gradient)
  - `c[5]`: `soft(2*|L[0,0]-L[-1,0]| + 2*|L[0,0]-L[1,0]| + 2*|L[0,0]-L[0,-1]| + 2*|L[0,0]-L[0,1]|)` (`LL` cross contrast)
  - `c[6]`: `soft(8 * |d1[0,0]|)`
  - `c[7]`: `soft(4*(|d1[-1,0]|+|d1[1,0]|+|d1[0,-1]|+|d1[0,1]|) + 3*(|d1[-1,-1]|+|d1[1,-1]|+|d1[-1,1]|+|d1[1,1]|))`
  - `c[8]`: `soft(8 * |d2[0,0]|)`
  - `c[9]`: `soft(4*(|d2[-1,0]|+|d2[1,0]|+|d2[0,-1]|+|d2[0,1]|) + 3*(|d2[-1,-1]|+|d2[1,-1]|+|d2[-1,1]|+|d2[1,1]|))`
- **State assignment inside Stage 3:** Given `M_det` states, cell raster index `k = y * w + x` decodes from state `k % M_det` in ascending `k` order (first `D3`, then `D2`, then `D1`).

---

## 5. WeightBlock Binary Layout (Modes 0 & 2)

Starting at byte offset `32`:

1. **Verbatim Header Fields:**
   - `b3: [f32; 3]` (`12 B`)
   - `arm_bo0: [i32; 2]` (`8 B`, `Q15`)
   - `arm_bo1: [i32; 2]` (`8 B`, `Q15`)
   - For `p = 0..P-1`: `(gain: u8, bias: i8, floor: u8)` (`3 * P` bytes)
   - If `flags & HAS_PREVIEW_HEAD`: `r4b: [f32; 3]` (`12 B`)
2. **Quantized Tensor Descriptors (`N_t` × 2 bytes):**
   Each tensor descriptor is `(q_idx: u8, lb_idx: u8)`:
   - Step size `step(q_idx) = 2^(-(q_idx >> 1)) * ((q_idx & 1) ? sqrt(0.5) : 1.0)` (`q_idx ∈ 0..30`).
   - If `lb_idx == 255`: tensor is all zeros (`q_idx` is ignored; no symbols coded in the weight rANS stream).
   - Otherwise `lb_idx ∈ 0..95`: each element is decoded as a symmetric zero-mean Laplace symbol (`mi = 0, d = 0, WFN[lb_idx], QR[lb_idx]`).
   - For synthesis tensors, float value is `q_int * step(q_idx)`.
   - For ARM integer tensors (`q_idx` MUST be even):
     - `Q7` tensors (`w1, w2, ifce_w, ifce_b`): `q_idx <= 14`, integer weight = `q_int << (7 - q_idx / 2)` (MUST lie in `[-2047, 2047]`).
     - `Q8` tensors (`b1, b2, sm, sl, wm, wl`): `q_idx <= 16`, integer weight = `q_int << (8 - q_idx / 2)` (MUST lie in `[-2047, 2047]`).
3. **Canonical Tensor Order (Row-Major):**
   Let `n2 = S - 2`, `i1 = (HALF_OWN_ONLY ? 4 : 4 + n2) + (q_ch > 0 ? 8 : 0)`, `A0 = arm_h0`, `A1 = arm_h1`.
   - `up`: `[S - 2, 8]` (upsample filters for `s = 1..S-2`; `up[0]` upsamples scale `2 -> 1`, ..., `up[S-3]` upsamples scale `S-1 -> S-2`)
   - If `q_ch > 0`: `a2 [q_ch, n2]`, `a2b [q_ch]`, `g2 [q_ch, n2]`, `g2b [q_ch]`, `d2 [q_ch, 25]`, `d2b [q_ch]`, `v2 [8, q_ch]`, `v2b [8]`
   - `a1 [h_ch, i1]`, `a1b [h_ch]`, `g1 [h_ch, i1]`, `g1b [h_ch]`, `d1 [h_ch, 25]`, `d1b [h_ch]`, `v1 [8, h_ch]`, `v1b [8]`
   - `atom [4, 36]`, `a0 [f_ch, 12]`, `a0b [f_ch]`
   - If `FULL_CROSS_GATE`: `g0 [f_ch, 8]`, `g0b [f_ch]`
   - `d0 [f_ch, 9]`, `d0b [f_ch]`, `w2 [8, f_ch]`, `w2b [8]`, `w3 [3, 8]`, `ws [3, 12]`, `dy [4, 9]`, `dya [4, 8]`, `dyab [4]`
   - If `HAS_PREVIEW_HEAD`: `r4 [3, n2 + (q_ch > 0 ? 8 : 0)]`
   - Causal ARM (`c12p5`, `ni0 = 22`, `A0`): `arm_c_w1 [22, A0]` (`Q7`), `arm_c_b1 [A0]` (`Q8`), `arm_c_sm [22]` (`Q8`), `arm_c_sl [22]` (`Q8`), `arm_h0_w2 [A0, A0]` (`Q7`), `arm_h0_b2 [A0]` (`Q8`), `arm_h0_wm [A0]` (`Q8`), `arm_h0_wl [A0]` (`Q8`)
   - Detail ARM (`m`, `ni1 = 10`, `A1`): `arm_m_w1 [10, A1]` (`Q7`), `arm_m_b1 [A1]` (`Q8`), `arm_m_sm [10]` (`Q8`), `arm_m_sl [10]` (`Q8`), `arm_h1_w2 [A1, A1]` (`Q7`), `arm_h1_b2 [A1]` (`Q8`), `arm_h1_wm [A1]` (`Q8`), `arm_h1_wl [A1]` (`Q8`)
   - IFCE: `ifce_w [3 * P * (P - 1) / 2]` (`Q7`), `ifce_b [3 * P]` (`Q7`).
4. **Weight rANS Stream:**
   - `init_state: u32`
   - `num_words: u32`
   - `words: [u16; num_words]` (single-state zero-start rANS16 encoding all non-skipped tensors in canonical order).

---

## 6. Progressive Latent Stage Chunks (Stages 1, 2, 3)

Each stage chunk (`Stage 1: p = P-1..4`, `Stage 2: p = 3`, `Stage 3: p = 2..0`) uses the identical binary framing:

| Field | Type | Description |
|---|---|---|
| `num_states` | `u16` | Number of interleaved rANS states `M` (`>= 1`). For causal stages, MUST be `>= max(nc * nr)` over non-skipped planes in the stage. |
| `skip_mask` | `u16` | Bit `k` (`1 << k`) set means the `k`-th plane in this stage (in descending plane order) is identically zero and omitted from coding. |
| `mean_len` | `u16` | Baseline `u16` word-run length per state. |
| `states` | `[u32; M]` | Initial 32-bit rANS states (`M * 4` bytes). |
| `len_deltas` | variable | For each state `m = 0..M-1`: `d: i8`. If `d != -128`, `len[m] = mean_len + d`; else followed by `len[m]: u16`. |
| `words` | `[u16; sum(len)]` | Concatenated `u16` word runs for states `0..M-1`. |

*Note:* Stage boundaries are stored in header fields `stage1_end`, `stage2_end`, `stage3_end`. When `Stage 1` completes, a progressive decoder can immediately synthesize a quarter-resolution preview via `r4` (`20.4 dB` typical) or full-graph zero-filled fallback. When `Stage 2` completes, it can render with `D3=D2=D1=0`. When `Stage 3` completes, it synthesizes the final full-resolution frame.

---

## 7. Synthesis Network Specification (`U2+` / `U3+` / `U3+ Max`)

All synthesis activations use Hard-Swish: `hs(x) = x * clamp(x + 3, 0, 6) / 6`.
Depthwise convolutions (`DW5×5`, `DW3×3`) use correlation layout — offset `(dx, dy)` is indexed at `(dy + r) * k + (dx + r)` — with per-channel bias added inside `hs(DW(t) + b)`.
Half-res and quarter-res operations may execute in `f16` on GPU; the final RGB output sum (`b3 + w3*e + ws*x0 + dynf`) MUST accumulate in `f32` to guarantee `<= 1 LSB` cross-platform agreement on trained models.

### 7.1 Separable 8-Tap 2× Linear Pyramid Upsampling
For scales `s = S - 1` down to `2`, recursively upsample `cur` (`dims[s]` → `dims[s-1]`) using `up[s-2]` (`8` taps `k[0..7]`):
- Horizontal pass (`w_in -> w_out`): for output `x`, `odd = x & 1`, `base = (x >> 1) + (odd ? -3 : -4)`, weights `w[j] = odd ? k[7 - j] : k[j]`, sample index `clamp(base + j, 0, w_in - 1)`.
- Vertical pass (`h_in -> h_out`): identical rule along `y`.
- Concatenate the scale `s - 1` plane(s) scaled by `NORM[s - 1]` in front of the upsampled coarse tensor:
  - At scale `s = 2`: `lin2` has `n2 = S - 2` channels `[p4*NORM[2], up(p5), ..., up(p_{P-1})]`.
  - At scale `s = 1`: `own1` has 4 channels `[D1, D2, D3, LL] * NORM[1]`; if `HALF_OWN_ONLY`, `lin1 = own1`, else `lin1 = concat(own1, up2x(lin2))`.

### 7.2 Quarter-Resolution Stage (when `q_ch > 0`, at `dims[2]`)
1. `t = hs(a2 * lin2 + a2b) * (g2 * lin2 + g2b)` (`q_ch` channels).
2. `h = t + hs(DW5x5_clamp(t, d2, d2b))` (replicate edge padding).
3. `f_q = v2 * h + v2b` (`8` channels).
4. **Progressive Stage 1 Preview (`HAS_PREVIEW_HEAD`):**
   - `pv_in = (q_ch > 0) ? concat(lin2, f_q) : lin2`
   - `rgb_q = r4 * pv_in + r4b` at `dims[2]`, upsampled to `(W, H)` via §7.3 center-aligned bilinear (`uv = (coord + 0.5) / dst_size`) and quantized with the same §7.5 dither flag as the final image.

### 7.3 Half-Resolution Stage (at `dims[1]`)
1. `x1 = (q_ch > 0) ? concat(lin1, bil2x(f_q, dims[1])) : lin1`
   where `bil2x` is standard center-aligned (`align_corners=False`, WebGPU `textureSampleLevel` linear clamp-to-edge) 2× bilinear upsampling: `uv = (coord + 0.5) / dst_size`.
2. `t = hs(a1 * x1 + a1b) * (g1 * x1 + g1b)` (`h_ch` channels).
3. `h = t + hs(DW5x5_clamp(t, d1, d1b))`.
4. `f_h = v1 * h + v1b` (`8` channels) and `a_h = dya * f_h + dyab` (`4` filter-weight channels).

### 7.4 Full-Resolution Stage & Unified Edge-Repeat-Then-Crop Rule (at `dims[0]`)
Let reach `R = 1 + 1 = 2` pixels (`k0 = 3 -> r0 = 1`, `dynk = 3 -> rd = 1`). Evaluate on an extended canvas `(X, Y) ∈ [-R .. W-1+R] × [-R .. H-1+R]` and crop `[0..W-1] × [0..H-1]` at the end:
1. **Centered `6×6` Stride-2 Transposed Atoms (`z[0..3]`):**
   For canvas pixel `(X, Y)` and channel `m ∈ 0..3` (`own1` at `dims[1] = (w1, h1)`):
   ```
   z[m](X, Y) = sum_{ty=-3..2, (Y+ty) even} sum_{tx=-3..2, (X+tx) even}
                  atom[m, (ty+3)*6 + (tx+3)] * own1[clamp((Y+ty)>>1, 0, h1-1), clamp((X+tx)>>1, 0, w1-1), m]
   ```
   *(Arithmetic right shift `>> 1` = floor division by 2.)*
2. **Bilinear Features (`f[0..7]`):** `f(X, Y) = bil2x_clamp(f_h, (X, Y))` at UV `((X + 0.5)/W, (Y + 0.5)/H)` with clamp-to-edge; `x0 = concat(z, f)` (`12` channels).
3. **Full-Res Gated/Ungated Mixing + `DW3×3` + `h2 = 8` Head:**
   - If `FULL_CROSS_GATE`: `t = hs(a0 * x0 + a0b) * (g0 * f + g0b)` (gate sees features `f` only).
   - Else: `t = hs(a0 * x0 + a0b)`.
   - `h = t + hs(DW3x3(t, d0, d0b))` (over the extended canvas).
   - `e = hs(w2 * h + w2b)` (`8` channels).
   - `rgb_base = b3 + w3 * e + ws * x0` (**accumulated in `f32`**).
4. **Per-Pixel Oriented `3×3` Luma Filters (over the extended canvas, cropped to `[0..W-1]×[0..H-1]`):**
   - `Y_luma = 0.299 * rgb_base.r + 0.587 * rgb_base.g + 0.114 * rgb_base.b`.
   - For `k ∈ 0..3`: `filt[k] = sum_{dy=-1..1, dx=-1..1} dy[k, (dy+1)*3 + (dx+1)] * Y_luma(X+dx, Y+dy)`.
   - `w_dyn = bil2x_clamp(a_h, (X, Y))` (`4` weights).
   - `rgb_out = rgb_base + dot(filt, w_dyn)` (scalar delta added to all 3 RGB channels, in `f32`).

### 7.5 Zero-Byte Triangular R2 Blue-Noise Dither & 8-Bit Quantization
If `flags & DITHER`:
```
u = wrapping_u32(x * 3242174889u + y * 2447445414u)
f_c = f32(wrapping_u32(u + c * 1431655765u)) * 2.3283064365386963e-10    # c = 0(R), 1(G), 2(B)
tri(f) = (f < 0.5) ? (sqrt(2.0 * f) - 1.0) : (1.0 - sqrt(max(2.0 - 2.0 * f, 0.0)))
rgb_dithered[c] = rgb_out[c] + tri(f_c) / 255.0
```
Final 8-bit sRGB/P3 output: `u8 = floor(clamp(rgb_final, 0.0, 1.0) * 255.0 + 0.5)`.

---

## 8. Mode 1 (`Flat Palette`) & Mode 2 (`Neural + Flat Alpha`)

### 8.1 `FlatPayload` (Mode 1 — Palette UI, Typography, Icons & Vector Graphics)
Starting at byte offset `32`:
- `palette_len: u16` (`1..=256`)
- `has_alpha: u8` (`0` = RGB palette `[u8; 3 * K]`, `1` = RGBA palette `[u8; 4 * K]`)
- `palette`: `K * (3 or 4)` bytes
- `coded_len: u32`
- `coded_bytes: [u8; coded_len]`: 1-byte-per-pixel index map `X[0..W*H-1]` coded by the normative **Integer Adaptive Binary Logistic Context Mixer** (100% bit-exact across C, Rust, WASM, Python, and JavaScript):
  - **Normative Lookup Tables (computed in `f64`, zero half-integer ambiguity — min margin `> 9.8e-5`):**
    - `STRETCH[k]` for `k ∈ 0..4095` (`i16`, `Q8` logit): `round(256.0 * ln(((k + 0.5) / 4096.0) / (1.0 - (k + 0.5) / 4096.0)))`
    - `SQUASH[k]` for `k ∈ 0..2816` (`u16`, `1..=65535`): `clamp(round(65536.0 / (1.0 + exp(-(k - 1408) / 128.0))), 1, 65535)`
  - **Range Coder:** 32-bit binary range coder (`x1 = 0, x2 = 0xFFFFFFFF`), `xm = x1 + (((u64(x2 - x1) * u64(q)) >> 16) as u32)`; decode `bit = (xx <= xm)`; update `if bit { x2 = xm } else { x1 = xm + 1 }`; while `((x1 ^ x2) & 0xFF00_0000) == 0`, emit `x2 >> 24` (or shift in next byte, 0 at EOF), `x1 <<= 8`, `x2 = (x2 << 8) | 0xFF`. Preload 4 bytes on decode; on encode flush 2 bytes with carry: `v = (x1 >> 16).wrapping_add(1); emit [(v >> 8) as u8, (v & 0xFF) as u8]`.
  - **Context State:** `NC = 7` tables of `2^20` cells (`Cell { p: u16 = 32768, n: u16 = 0 }`), `16` weight rows `WT[16][8]: i32` initialized to `WT[k][0..7] = 358` (`≈ 0.35 * 1024`), `WT[k][7] = 0`, and last-match table `last[1 << 18]: i32 = -1`.
  - **Hash:** `H(h, v) = { let t = (h ^ v.wrapping_add(0x9e37_79b9)).wrapping_mul(0x2c1b_3c6d); t ^ (t >> 15) }` (`u32`).
  - **Integer `bitmix(kind, ctx[0..7], bit)`:**
    1. For `i = 0..7`: `cell = &mut T[i][H(ctx[i], kind * 31 + i) & 0xFFFFF]`; `s[i] = (STRETCH[cell.p >> 4] as i32 * (cell.n as i32 * 10)) / (cell.n as i32 * 10 + 6)` (truncating integer division toward zero); `dot += WT[kind][i] * s[i]`.
    2. `s[7] = 77` (`≈ 0.3 * 256`); `dot += WT[kind][7] * s[7]`.
    3. `idx = clamp((dot >> 11) + 1408, 0, 2816)` (`dot` is `Q18`, `>> 11` converts to `Q7` covering `[-11.0, +11.0]`). `q = SQUASH[idx]`.
    4. Code/decode `bit` with probability `q`.
    5. Weight update: `err = ((bit as i32) << 16) - (q as i32)` (`Q16`); for `i = 0..8`: `WT[kind][i] = clamp(WT[kind][i] + ((err * s[i]) >> 19), -16384, 16384)` (step `≈ 0.0156 ≈ 0.02`, clamped for stability).
    6. Cell update: for `i = 0..7`: `target = if bit != 0 { 65535i32 } else { 0 }`; `cell.p = (cell.p as i32 + ((target - cell.p as i32) * 10) / (cell.n as i32 * 10 + 16)) as u16`; `if cell.n < 250 { cell.n += 1 }`.
  - **Per-Pixel Raster Loop `(x, y)`:** Gather 10 causal neighbors `a..t` (`a=(-1,0), b=(0,-1), c=(-1,-1), d=(1,-1), e=(-2,0), g=(0,-2), u=(2,-1), v=(-2,-1), z=(1,-2), t=(-1,-2)`, out-of-bounds = `256`), hashes `h2 = H(H(1,a),b)`, `h4 = H(H(h2,c),d)`, `h6 = H(H(h4,e),g)`, `h10 = H(H(H(H(h6,u),v),z),t)`, `hm = H(H(H(h10, G(-3,0)), G(3,-1)), G(-3,-1))`, `L = &mut last[hm & 0x3ffff]`, `pr = if *L >= 0 { X[*L] } else { 257 }` (reset `ml = 0` if `pr == 257`).
    - Candidate test (`slot = 0..5`, incremented for each unique valid `<= 255` candidate among `{a, b, c, d, e, g}`):
      `m = (pr == cand) * 2 + (pr == 257)`;
      `cx = [H(h2, slot), H(h4, slot), H(h6, slot), H(h10, slot), H(H(7, min(run, 31) * 8 + slot), a), H(H(9, m * 8 + slot), min(ml, 15)), H(H(11, cand), (a==b) + 2*(b==d) + 4*(a==c) + 8*(b==c) + 16*(a==e) + 32*(b==g))]`;
      call `bitmix(slot, cx, s == cand)`.
    - Escape 8-bit MSB-first binary tree (`node = 1`, `k = 7..=0`):
      `cx = [H(H(21, node), a), H(H(22, node), b), H(H(H(23, node), a), b), H(24, node), H(H(25, node), pr), H(H(H(26, node), h4), 0), H(H(27, node), d)]`;
      `node = node * 2 + bitmix(8 + (k > 3 ? 1 : 0), cx, (s >> k) & 1)`; `hit = node & 255`.
    - Update `X[i] = hit`, `ml = (pr == hit) ? ml + 1 : 0`, `run = (a == hit) ? run + 1 : 0`, `*L = i`.

### 8.2 `AlphaPayload` (Mode 2 — Neural RGB + Smoothed Flat Alpha)
Starting at byte offset `stage3_end`:
- `num_levels: u8` (`2..=255`; recommended `~40` levels, `levels[0] == 0`, `levels[K-1] == 255`)
- `smooth_iters: u8` (`0..=255`; recommended `120` for soft shadows, `0` for hard alpha)
- `levels: [u8; num_levels]` (strictly ascending quantized alpha values)
- `coded_len: u32`
- `coded_bytes: [u8; coded_len]` (Mode-1 adaptive binary logistic context coder on the `W×H` alpha level indices `idx ∈ 0..K-1`).
- **Decoder Interval-Clamped Soft-Alpha Smoothing (when `smooth_iters > 0`):**
  - Interval bounds per level `k`: `mid[k] = 0.5 * (levels[k] + levels[k+1])`; `lo[0] = 0`, `lo[k] = mid[k-1]`; `hi[K-1] = 255`, `hi[k] = mid[k]`.
  - Soft mask: `soft(x, y) = (idx > 0) && (idx < K - 1) && (max_3x3(idx) - min_3x3(idx) <= 1)` (edge-clamped `3×3` neighborhood; hard edges and solid/clear regions remain exact).
  - Initialize `a = f32(levels[idx])`. Repeat `smooth_iters` times using double-buffered (Jacobi) passes reading only the previous pass: where `soft`, `a_next = clamp(mean_3x3(a), lo[idx], hi[idx])`.
  - Final alpha `u8 = floor(clamp(a, 0.0, 255.0) + 0.5)`. During progressive stages 1–2 (before `AlphaPayload` arrives), output alpha is opaque (`255`).

---

## 9. Conformance & Reference Profiles

| Profile | Typical Size | `q_ch` | `h_ch` | `f_ch` | `FULL_CROSS_GATE` | `tile_w` | Target Decode |
|---|---|---:|---:|---:|---:|---:|---:|
| **`U2+`** | `< 0.5 MP` (web heroes, cards) | `0` | `24` | `16` | `0` | `128–200` | `~6.5–8.5 ms` WebGPU at 4.32 MP (`~1.5–2.5 ms` hero) |
| **`U3+`** | `>= 0.5 MP` (photos, 4.32 MP) | `24` | `24` | `12` | `1` | `400` | `~8.0–10.5 ms` WebGPU at 4.32 MP |
| **`U3+ Max`** | High-efficiency photos | `24` | `24` | `16` | `1` | `400` | `~8.5–11.0 ms` WebGPU at 4.32 MP |
| **`Flat`** | UI, text, icons, vectors | — | — | — | — | — | `~2.5 ms` warm icon (`64×48`), `~110 ms` 1 MP in CPU/WASM (28 MB context tables) |

A conformant decoder MUST:
1. Reject malformed inputs cleanly without panicking (invalid magic/version/mode/reserved bits, `bias == -128`, `floor > 58`, zero `arm_h` nibble, `tile_w == 0`, out-of-range `skip_mask` bits, trailing bytes beyond payload, or unsupported stage widths; in Mode 1 `scales` MUST be `0` and other neural header fields are written `0` and ignored on read).
2. Produce **bit-exact (`0` symbol errors)** decoded latent planes and Flat Mode indices against the reference integer specification.
3. Produce **`<= 1 LSB` (out of 255)** maximum pixel difference on `100%` of pixels (including all borders) on trained models between `f16` WebGPU synthesis (`f32` final sum) and the `f32` Rust CPU reference decoder.

## Independent lossless web profile

The experimental [KNL1 profile](docs/KNL1.md) uses a separate four-byte
signature and a separate decoder for 8-bit sRGB graphics and photographs.
The KNP3 wire layout and mode numbers are unchanged. Implementations must
dispatch on the signature and reject unsupported profiles.

The experimental [KNA1 profile](docs/KNA1.md) carries an existing VP8
key frame and a separately compressed exact alpha plane. It has its own
signature and a distinct input contract.

The experimental [KNL3 profile](docs/KNL3.md) compresses exact sRGB
samples with an integer predictor trained per image. All weights and
tables are in the file. The reference decoder and the streaming WebAssembly
implementation must agree on every retained sample.

The experimental [KNL4 profile](docs/KNL4.md) carries four independently
decodable horizontal bands with one shared KNL3 predictor. It covers
opaque three-plane images up to 2,097,152 pixels. Dispatch by signature
before interpreting either header.

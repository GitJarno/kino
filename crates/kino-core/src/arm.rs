//! §4.3 and §4.4: the integer probability model and the order in which it visits cells.
//!
//! Decoding and encoding share the traversal: a [`Coder`] either reads a cell's value from a rANS
//! lane or records the known value. Dot products use i32 only where the complete sum fits.

use crate::bytes::filled;
use crate::header::Geometry;
use crate::tables::{LB_COUNT, LB_MIN, Tables};
use crate::weights::{PlaneParams, TensorId, Weights};
use crate::{Error, Header, rans::Signed};
use alloc::vec::Vec;
use core::ops::Range;

/// Height of a skewed tile.
const TILE_H: usize = 128;
/// Bound of every `Q6` context value (±64).
const Q6_MAX: i32 = 4096;
/// `C12`: the causal taps in a cell's own plane, as `(dx, dy)`.
const OWN_TAPS: [(i32, i32); 12] = [
    (-1, 0),
    (0, -1),
    (-1, -1),
    (1, -1),
    (-2, 0),
    (0, -2),
    (-2, -1),
    (2, -1),
    (-1, -2),
    (1, -2),
    (-3, 0),
    (0, -3),
];

/// Rounding right shift: `floor(x / 2^s + 1/2)`.
fn rs(x: i64, s: u32) -> i64 {
    (x + (1 << (s - 1))) >> s
}

/// Hard-swish in `Q7`: `floor((z * clamp(z + 384, 0, 768) + 384) / 768)`.
///
/// The curve is 0 up to -384 and the identity from 384. In between, 48 * 768 keeps the dividend
/// positive so that truncation is a floor.
fn hsw(z: i64) -> i64 {
    let t = z.clamp(-384, 384) as i32;
    i64::from((t * (t + 384) + 384 + 48 * 768) / 768 - 48) + (z - 384).max(0)
}

/// Soft compression of a `Q9` activity `r >= 0` to `Q6`, below 256.
fn soft(r: i32) -> i32 {
    let r = r.min(8191);
    (r << 8) / (2048 + r)
}

/// A latent at scale `s` as a clamped `Q6` context value.
fn to_q6(q: i32, s: usize) -> i16 {
    ((q.clamp(-Q6_MAX, Q6_MAX) << (6 - s.min(4))).clamp(-Q6_MAX, Q6_MAX)) as i16
}

/// Finished planes as `Q6` context values, indexed by plane.
pub(crate) struct Context(Vec<Vec<i16>>);

impl Context {
    pub(crate) fn new(geometry: &Geometry) -> Self {
        Self((0..geometry.planes()).map(|_| Vec::new()).collect())
    }

    pub(crate) fn set(&mut self, p: usize, scale: usize, plane: &[i32]) {
        self.0[p] = plane.iter().map(|&q| to_q6(q, scale)).collect();
    }
}

/// The distribution of a cell: its rounded mean and how values spread around it.
#[derive(Clone, Copy)]
pub(crate) struct Dist<'a> {
    pub(crate) mean: i64,
    pub(crate) residual: Signed<'a>,
}

/// Reads or records the value of each cell the model visits.
pub(crate) trait Coder {
    /// Codes the cell at raster index `cell` on `lane`, both relative to what the coder was given.
    fn code(&mut self, lane: usize, cell: usize, dist: Dist<'_>) -> Result<i32, Error>;

    /// Sees every batch of predictions before it is used.
    fn audit(&mut self, _model: &Model, _context: &Context, _batch: &Batch) {}
}

/// Cells predicted together: the rows of a tile at one step, or a run of detail cells.
const BATCH: usize = TILE_H;

/// The inputs and activations of a batch, one array per input or hidden unit.
pub(crate) struct Batch {
    /// Plane and coordinates of the cells.
    plane: usize,
    cells: Vec<(usize, usize)>,
    inputs: Vec<[i32; BATCH]>,
    h1: Vec<[i32; BATCH]>,
    h2: Vec<[i64; BATCH]>,
    /// Raw mean and log-scale (`Q15`).
    raw: [[i64; BATCH]; 2],
}

impl Batch {
    fn new(plane: usize, net: &Net) -> Self {
        let (inputs, units) = (net.skip[0].len(), net.b1.len());
        Self {
            plane,
            cells: Vec::with_capacity(BATCH),
            inputs: alloc::vec![[0; BATCH]; inputs],
            h1: alloc::vec![[0; BATCH]; units],
            h2: alloc::vec![[0; BATCH]; units],
            raw: [[0; BATCH]; 2],
        }
    }

    /// Adds a cell whose inputs from index `first` on are `values`.
    fn push(&mut self, cell: (usize, usize), first: usize, values: &[i32]) {
        let k = self.cells.len();
        for (input, &v) in self.inputs[first..].iter_mut().zip(values) {
            input[k] = v;
        }
        self.cells.push(cell);
    }
}

/// A two-layer residual perceptron with linear skip connections to both outputs.
struct Net {
    /// First layer, one row of input weights per unit.
    w1: Vec<i32>,
    b1: Vec<i32>,
    /// Second layer, one row of unit weights per unit.
    w2: Vec<i32>,
    b2: Vec<i32>,
    /// For the mean and the log-scale: doubled input weights, unit weights and bias.
    skip: [Vec<i32>; 2],
    out: [Vec<i32>; 2],
    bo: [i32; 2],
}

impl Net {
    fn new(weights: &Weights, ids: [TensorId; 8], bo: [i32; 2]) -> Self {
        let [w1, b1, sm, sl, w2, b2, wm, wl] = ids.map(|id| weights.ints(id));
        let units = b1.len();
        let [w1, w2] = [w1, w2].map(|w| {
            let mut rows = alloc::vec![0; w.len()];
            for (i, &w_ij) in w.iter().enumerate() {
                rows[i % units * (w.len() / units) + i / units] = w_ij;
            }
            rows
        });
        let skip = [sm, sl].map(|s| s.iter().map(|w| 2 * w).collect());
        Self {
            w1,
            b1,
            w2,
            b2,
            skip,
            out: [wm, wl],
            bo,
        }
    }

    /// Fills in the activations and raw outputs of `batch`.
    fn eval(&self, batch: &mut Batch) {
        let Batch {
            cells,
            inputs,
            h1,
            h2,
            raw,
            ..
        } = batch;
        let len = cells.len();
        // Cross-plane features may exceed Q6. Include the bias and every
        // possible term in the bound before using the vectorized inner loop.
        let mut sums32 = [0i32; BATCH];
        let mut sums = [0i64; BATCH];
        let max_input = inputs
            .iter()
            .flat_map(|x| &x[..len])
            .map(|x| x.unsigned_abs())
            .max()
            .unwrap_or(0);
        let narrow = fits_i32(max_input, inputs.len(), 5);
        let mut max_h1 = 0;
        for ((h1, w), &b) in h1
            .iter_mut()
            .zip(self.w1.chunks_exact(inputs.len()))
            .zip(&self.b1)
        {
            if narrow {
                sums32[..len].fill(b << 5);
                add_products_i32(&mut sums32[..len], inputs, w);
                for (h, &sum) in h1.iter_mut().zip(&sums32[..len]) {
                    *h = hsw(rs(i64::from(sum), 6)) as i32;
                    max_h1 = max_h1.max(h.unsigned_abs());
                }
            } else {
                sums[..len].fill(i64::from(b) << 5);
                add_products(&mut sums[..len], inputs, w, |term| term);
                for (h, &sum) in h1.iter_mut().zip(&sums[..len]) {
                    *h = hsw(rs(sum, 6)) as i32;
                    max_h1 = max_h1.max(h.unsigned_abs());
                }
            }
        }
        let h2_fits_i32 = fits_i32(max_h1, h1.len(), 6);
        for (j, (h2, w)) in h2
            .iter_mut()
            .zip(self.w2.chunks_exact(h1.len()))
            .enumerate()
        {
            if h2_fits_i32 {
                let s32 = &mut sums32[..len];
                s32.fill(self.b2[j] << 6);
                add_products_i32(s32, h1, w);
                for ((h2, &h1), &sum) in h2.iter_mut().zip(&h1[j]).zip(&*s32) {
                    *h2 = i64::from(h1) + hsw((i64::from(sum) + 64) >> 7);
                }
            } else {
                let sums = &mut sums[..len];
                sums.fill(i64::from(self.b2[j]) << 6);
                add_products(sums, h1, w, |term| term);
                for ((h2, &h1), &sum) in h2.iter_mut().zip(&h1[j]).zip(&*sums) {
                    *h2 = i64::from(h1) + hsw(rs(sum, 7));
                }
            }
        }
        for (k, raw) in raw.iter_mut().enumerate() {
            let raw = &mut raw[..len];
            raw.fill(self.bo[k].into());
            add_products(raw, inputs, &self.skip[k], |term| term);
            add_products(raw, h2, &self.out[k], |term| term);
        }
    }

    /// The largest `|bias| + Σ|term|` among the sums of `eval` for any cell of `batch`.
    fn peak(&self, batch: &Batch) -> i64 {
        let Batch {
            cells,
            inputs,
            h1,
            h2,
            ..
        } = batch;
        let mut sums = [0; BATCH];
        let sums = &mut sums[..cells.len()];
        let mut peak = 0;
        for j in 0..h1.len() {
            sums.fill((i64::from(self.b1[j]).abs() << 5) + 32);
            add_products(
                sums,
                inputs,
                &self.w1[j * inputs.len()..][..inputs.len()],
                i64::abs,
            );
            peak = sums.iter().copied().fold(peak, i64::max);
            sums.fill((i64::from(self.b2[j]).abs() << 6) + 64);
            add_products(sums, h1, &self.w2[j * h1.len()..][..h1.len()], i64::abs);
            peak = sums.iter().copied().fold(peak, i64::max);
        }
        for k in 0..2 {
            sums.fill(i64::from(self.bo[k]).abs());
            add_products(sums, inputs, &self.skip[k], i64::abs);
            add_products(sums, h2, &self.out[k], i64::abs);
            peak = sums.iter().copied().fold(peak, i64::max);
        }
        peak
    }
}

// Integer weights and biases are bounded by 2047 (weights::Tensor::check).
fn fits_i32(max_input: u32, width: usize, bias_shift: u32) -> bool {
    (u64::from(max_input) * width as u64 + (1 << bias_shift)) * 2047 <= i32::MAX as u64
}

/// Exact `i32` inner product for `eval()` layers 1 & 2, with safe WebAssembly `i32x4` SIMD128.
#[inline(never)]
fn add_products_i32(sums: &mut [i32], x: &[[i32; BATCH]], w: &[i32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let n = sums.len();
        for (x, w) in x.chunks_exact(4).zip(w.chunks_exact(4)) {
            if let ([a, b, c, d], &[wa, wb, wc, wd]) = (x, w) {
                let (vwa, vwb, vwc, vwd) = (
                    i32x4_splat(wa),
                    i32x4_splat(wb),
                    i32x4_splat(wc),
                    i32x4_splat(wd),
                );
                let mut s_it = sums[..n].chunks_exact_mut(4);
                let mut a_it = a[..n].chunks_exact(4);
                let mut b_it = b[..n].chunks_exact(4);
                let mut c_it = c[..n].chunks_exact(4);
                let mut d_it = d[..n].chunks_exact(4);
                for ((((s, a), b), c), d) in (&mut s_it)
                    .zip(&mut a_it)
                    .zip(&mut b_it)
                    .zip(&mut c_it)
                    .zip(&mut d_it)
                {
                    let mut v = i32x4(s[0], s[1], s[2], s[3]);
                    v = i32x4_add(v, i32x4_mul(vwa, i32x4(a[0], a[1], a[2], a[3])));
                    v = i32x4_add(v, i32x4_mul(vwb, i32x4(b[0], b[1], b[2], b[3])));
                    v = i32x4_add(v, i32x4_mul(vwc, i32x4(c[0], c[1], c[2], c[3])));
                    v = i32x4_add(v, i32x4_mul(vwd, i32x4(d[0], d[1], d[2], d[3])));
                    s[0] = i32x4_extract_lane::<0>(v);
                    s[1] = i32x4_extract_lane::<1>(v);
                    s[2] = i32x4_extract_lane::<2>(v);
                    s[3] = i32x4_extract_lane::<3>(v);
                }
                for ((((s, &a), &b), &c), &d) in s_it
                    .into_remainder()
                    .iter_mut()
                    .zip(a_it.remainder())
                    .zip(b_it.remainder())
                    .zip(c_it.remainder())
                    .zip(d_it.remainder())
                {
                    *s = s
                        .wrapping_add(a.wrapping_mul(wa))
                        .wrapping_add(b.wrapping_mul(wb))
                        .wrapping_add(c.wrapping_mul(wc))
                        .wrapping_add(d.wrapping_mul(wd));
                }
            }
        }
        let rest = x.len() % 4;
        for (x, &w) in x[x.len() - rest..].iter().zip(&w[w.len() - rest..]) {
            let vw = i32x4_splat(w);
            let mut s_it = sums[..n].chunks_exact_mut(4);
            let mut x_it = x[..n].chunks_exact(4);
            for (s, x) in (&mut s_it).zip(&mut x_it) {
                let v = i32x4_add(
                    i32x4(s[0], s[1], s[2], s[3]),
                    i32x4_mul(vw, i32x4(x[0], x[1], x[2], x[3])),
                );
                s[0] = i32x4_extract_lane::<0>(v);
                s[1] = i32x4_extract_lane::<1>(v);
                s[2] = i32x4_extract_lane::<2>(v);
                s[3] = i32x4_extract_lane::<3>(v);
            }
            for (s, &x) in s_it.into_remainder().iter_mut().zip(x_it.remainder()) {
                *s = s.wrapping_add(x.wrapping_mul(w));
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for (x, w) in x.chunks_exact(4).zip(w.chunks_exact(4)) {
            if let ([a, b, c, d], &[wa, wb, wc, wd]) = (x, w) {
                for ((((sum, &a), &b), &c), &d) in sums.iter_mut().zip(a).zip(b).zip(c).zip(d) {
                    *sum = sum
                        .wrapping_add(a.wrapping_mul(wa))
                        .wrapping_add(b.wrapping_mul(wb))
                        .wrapping_add(c.wrapping_mul(wc))
                        .wrapping_add(d.wrapping_mul(wd));
                }
            }
        }
        let rest = x.len() % 4;
        for (x, &w) in x[x.len() - rest..].iter().zip(&w[w.len() - rest..]) {
            for (sum, &x) in sums.iter_mut().zip(x) {
                *sum = sum.wrapping_add(x.wrapping_mul(w));
            }
        }
    }
}

/// `sums[k] += Σ_i term(x[i][k] * w[i])` for every cell `k` of a batch.
#[inline(never)]
fn add_products<T: Copy + Into<i64>>(
    sums: &mut [i64],
    x: &[[T; BATCH]],
    w: &[i32],
    term: impl Fn(i64) -> i64,
) {
    let term = |x: T, w: i32| term(x.into() * i64::from(w));
    // Four terms per pass save most loads and stores.
    for (x, w) in x.chunks_exact(4).zip(w.chunks_exact(4)) {
        if let ([a, b, c, d], &[wa, wb, wc, wd]) = (x, w) {
            for ((((sum, &a), &b), &c), &d) in sums.iter_mut().zip(a).zip(b).zip(c).zip(d) {
                *sum += term(a, wa) + term(b, wb) + term(c, wc) + term(d, wd);
            }
        }
    }
    let rest = x.len() % 4;
    for (x, &w) in x[x.len() - rest..].iter().zip(&w[w.len() - rest..]) {
        for (sum, &x) in sums.iter_mut().zip(x) {
            *sum += term(x, w);
        }
    }
}

/// Everything needed to predict any cell of any plane.
pub(crate) struct Model {
    pub(crate) geometry: Geometry,
    tables: Tables,
    tile_w: usize,
    causal: Net,
    detail: Net,
    /// Cross-plane weights: for each plane, three per higher plane.
    ifce_w: Vec<[i32; 3]>,
    ifce_b: Vec<[i32; 3]>,
    params: Vec<PlaneParams>,
}

impl Model {
    pub(crate) fn new(header: &Header, weights: &Weights, tables: Tables) -> Self {
        use TensorId::*;
        let causal = [
            ArmCW1, ArmCB1, ArmCSm, ArmCSl, ArmH0W2, ArmH0B2, ArmH0Wm, ArmH0Wl,
        ];
        let detail = [
            ArmMW1, ArmMB1, ArmMSm, ArmMSl, ArmH1W2, ArmH1B2, ArmH1Wm, ArmH1Wl,
        ];
        let triples = |id| {
            weights
                .ints(id)
                .chunks_exact(3)
                .map(|w| [w[0], w[1], w[2]])
                .collect()
        };
        Self {
            geometry: header.geometry(),
            tables,
            tile_w: header.tile_w.into(),
            causal: Net::new(weights, causal, weights.arm_bo[0]),
            detail: Net::new(weights, detail, weights.arm_bo[1]),
            ifce_w: triples(IfceW),
            ifce_b: triples(IfceB),
            params: weights.planes.clone(),
        }
    }

    /// The three cross-plane features (§4.4.1) of every cell of `batch`, with `term` applied to each
    /// product and to the bias. At most 9 products below 2^23 are summed, so `i32` is exact.
    fn ifce(
        &self,
        context: &Context,
        batch: &Batch,
        term: impl Fn(i32) -> i32,
    ) -> [[i32; BATCH]; 3] {
        let (p, planes) = (batch.plane, self.geometry.planes());
        let first = (0..p).map(|lower| planes - 1 - lower).sum::<usize>();
        let scale = self.geometry.scale_of(p);
        let mut f = self.ifce_b[p].map(|b| [term(b << 6) + 64; BATCH]);
        for (q, w) in (p + 1..planes).zip(&self.ifce_w[first..]) {
            let source = &context.0[q];
            let (wq, hq) = self.geometry.plane_dims(q);
            let shift = self.geometry.scale_of(q) - scale;
            let mut z = [0; BATCH];
            for (z, &(x, y)) in z.iter_mut().zip(&batch.cells) {
                *z = source[(y >> shift).min(hq - 1) * wq + (x >> shift).min(wq - 1)].into();
            }
            let z = &z[..batch.cells.len()];
            for (f, &w) in f.iter_mut().zip(w) {
                f.iter_mut().zip(z).for_each(|(f, z)| *f += term(z * w));
            }
        }
        f
    }

    /// Completes a batch that has all inputs but the cross-plane features, which go to inputs
    /// `first..first + 3`, and evaluates `net` on it.
    fn predict(&self, context: &Context, net: &Net, first: usize, batch: &mut Batch) {
        let features = self.ifce(context, batch, |term| term);
        for (input, f) in batch.inputs[first..].iter_mut().zip(features) {
            *input = f.map(|f| f >> 7);
        }
        net.eval(batch);
    }

    /// The inputs of the causal net (§4.4.2) except the cross-plane features `17..20`, given the 12
    /// own-plane taps.
    fn causal_inputs(
        &self,
        context: &Context,
        p: usize,
        x: usize,
        y: usize,
        own: [i32; 12],
    ) -> [i32; 22] {
        let mut c = [0; 22];
        c[..12].copy_from_slice(&own);
        if p + 1 < self.geometry.planes() {
            let parent = &context.0[p + 1];
            let (w, h) = self.geometry.plane_dims(p + 1);
            let tap = |x: usize, y: usize| i32::from(parent[y.min(h - 1) * w + x.min(w - 1)]);
            let (px, py) = (x >> 1, y >> 1);
            // The parent's neighbour across from the cell's half of it, then the one next to it.
            let sides = |v: usize, odd: bool| {
                let (before, after) = (v.saturating_sub(1), v + 1);
                if odd {
                    (before, after)
                } else {
                    (after, before)
                }
            };
            let (x1, x2) = sides(px, x & 1 == 1);
            let (y3, y4) = sides(py, y & 1 == 1);
            let centre = tap(px, py);
            c[12] = centre;
            for (c, v) in
                c[13..17]
                    .iter_mut()
                    .zip([tap(x1, py), tap(x2, py), tap(px, y3), tap(px, y4)])
            {
                *c = (v - centre).clamp(-Q6_MAX, Q6_MAX);
            }
        }
        let d = |a: usize, b: usize| (own[a] - own[b]).abs();
        let act = 2 * (d(0, 1) + d(0, 2) + d(1, 2) + d(1, 3)) + d(0, 4) + d(1, 5);
        c[20] = soft(act + own[0].abs() + own[1].abs());
        c[21] = soft(2 * c[13..17].iter().map(|v| v.abs()).sum::<i32>());
        c
    }

    /// The inputs of the detail net (§4.4.3) that follow the three cross-plane features.
    fn detail_inputs(&self, context: &Context, p: usize, x: usize, y: usize) -> [i32; 7] {
        let (w, h) = self.geometry.dims(1);
        let (west, east) = (x.saturating_sub(1), (x + 1).min(w - 1));
        let rows = [y.saturating_sub(1), y, (y + 1).min(h - 1)].map(|y| y * w);
        let [north, here, south] = rows;

        let low = &context.0[3];
        let at = |i: usize| i32::from(low[i]);
        let centre = at(here + x);
        let [lw, le, ln, ls] = [here + west, here + east, north + x, south + x].map(at);
        let contrast = [lw, le, ln, ls]
            .iter()
            .map(|v| (centre - v).abs())
            .sum::<i32>();

        // Magnitude at the cell, and weighted over its eight neighbours.
        let energy = |q: usize| {
            let plane = &context.0[q];
            let at = |i: usize| i32::from(plane[i]).abs();
            let cross = at(here + west) + at(here + east) + at(north + x) + at(south + x);
            let diagonal =
                at(north + west) + at(north + east) + at(south + west) + at(south + east);
            [soft(8 * at(here + x)), soft(4 * cross + 3 * diagonal)]
        };
        let [d1, r1] = if p < 2 { energy(p + 1) } else { [0; 2] };
        let [d2, r2] = if p == 0 { energy(p + 2) } else { [0; 2] };
        let gradient = [soft(4 * (lw - le).abs()), soft(4 * (ln - ls).abs())];
        [gradient[0], gradient[1], soft(2 * contrast), d1, r1, d2, r2]
    }

    /// Maps the raw outputs of cell `k` to its distribution.
    fn dist(&self, batch: &Batch, k: usize) -> Dist<'_> {
        let p = batch.plane;
        let [m_raw, l_raw] = [batch.raw[0][k], batch.raw[1][k]];
        let PlaneParams { gain, bias, floor } = self.params[p];
        let mean_shift = 17 - self.geometry.scale_of(p).min(4) as u32;
        let mu = rs(m_raw * i64::from(gain), mean_shift);
        let mean = (mu + 16) >> 5;
        let offset = (mu - (mean << 5) + 16) as usize;
        let lb = ((l_raw + (i64::from(bias) << 10) + 2048) >> 12) - i64::from(LB_MIN);
        let lb = lb.clamp(0, LB_COUNT as i64 - 1) as usize;
        let residual = Signed {
            below: self.tables.below[lb][offset],
            above: self.tables.above[lb][offset],
            tail: &self.tables.tail[lb.max(floor.into())],
        };
        Dist { mean, residual }
    }

    /// Codes tile `ti` of the causal plane `p` on the coder's `lanes` lanes and returns the
    /// values in tile coordinates: `rows` runs of the tile's width.
    pub(crate) fn code_tile(
        &self,
        context: &Context,
        p: usize,
        tiles: &Tiles,
        ti: usize,
        lanes: usize,
        coder: &mut impl Coder,
    ) -> Result<Vec<i32>, Error> {
        let scale = self.geometry.scale_of(p);
        let (y0, rows) = tiles.rows_of(ti);
        let spans: Vec<_> = (0..rows).map(|r| tiles.span(ti, r)).collect();
        let tw = tiles.tw as usize;
        let mut q6 = filled(0i16, rows * tw)?;
        let mut values = filled(0i32, rows * tw)?;
        let mut batch = Batch::new(p, &self.causal);
        for t in 0..tiles.tw {
            // Rows with 0 <= x = u - 3r < w. They only read earlier steps.
            let u = tiles.column(ti) * tiles.tw + t;
            let first = (u - tiles.w + 3).div_euclid(3).max(0);
            batch.cells.clear();
            for r in first..=(u / 3).min(rows as i32 - 1) {
                let own = OWN_TAPS.map(|(dx, dy)| {
                    let row = (r + dy).max(0) as usize;
                    let (lo, hi) = spans[row];
                    let tap = (t + dx + 3 * dy).clamp(lo, hi.max(lo));
                    if hi >= lo && tap < t {
                        q6[row * tw + tap as usize].into()
                    } else {
                        0
                    }
                });
                let (x, y) = ((u - 3 * r) as usize, y0 + r as usize);
                batch.push((x, y), 0, &self.causal_inputs(context, p, x, y, own));
            }
            self.predict(context, &self.causal, 17, &mut batch);
            coder.audit(self, context, &batch);
            for (k, &(x, y)) in batch.cells.iter().enumerate() {
                let r = first as usize + k;
                let cell = y * tiles.w as usize + x;
                let value = coder.code(r % lanes, cell, self.dist(&batch, k))?;
                let at = r * tw + t as usize;
                q6[at] = to_q6(value, scale);
                values[at] = value;
            }
        }
        Ok(values)
    }

    /// Codes the cells of detail plane `p` that belong to `lanes` out of `states` interleaved
    /// states, and returns their values in raster order.
    pub(crate) fn code_detail(
        &self,
        context: &Context,
        p: usize,
        lanes: Range<usize>,
        states: usize,
        coder: &mut impl Coder,
    ) -> Result<Vec<i32>, Error> {
        let (w, h) = self.geometry.dims(1);
        let cells = w * h;
        let mut values = Vec::new();
        let share = cells / states * lanes.len() + (cells % states).min(lanes.len());
        values
            .try_reserve_exact(share)
            .map_err(|_| Error::OutOfMemory)?;
        let mut batch = Batch::new(p, &self.detail);
        for turn in (0..cells).step_by(states) {
            let run = turn + lanes.start..(turn + lanes.end).min(cells);
            for start in run.clone().step_by(BATCH) {
                batch.cells.clear();
                for cell in start..(start + BATCH).min(run.end) {
                    let (x, y) = (cell % w, cell / w);
                    batch.push((x, y), 3, &self.detail_inputs(context, p, x, y));
                }
                self.predict(context, &self.detail, 0, &mut batch);
                coder.audit(self, context, &batch);
                for k in 0..batch.cells.len() {
                    let lane = start + k - run.start;
                    values.push(coder.code(lane, start + k, self.dist(&batch, k))?);
                }
            }
        }
        Ok(values)
    }
}

/// How close the integer model comes to the limits of `f32` and `i32` shader arithmetic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArmRange {
    /// Largest `|bias| + Σ|term|` of any sum: an upper bound for every partial sum, whatever the
    /// order of evaluation. Exact in `f32` below `2^24`.
    pub sum: i64,
    /// Largest `|raw mean * gain|`, which shaders compute in `i32`.
    pub mean_product: i64,
}

impl ArmRange {
    /// Whether `f32` sums and an `i32` mean product reproduce the model exactly.
    pub const fn is_exact(&self) -> bool {
        self.sum < 1 << 24 && self.mean_product < i32::MAX as i64 - (1 << 16)
    }

    /// Widens the range to include every cell of `batch`.
    pub(crate) fn include(&mut self, model: &Model, context: &Context, batch: &Batch) {
        let n = batch.cells.len();
        let net = if batch.plane >= 3 {
            &model.causal
        } else {
            &model.detail
        };
        let ifce = model.ifce(context, batch, i32::abs);
        let ifce = ifce
            .iter()
            .flat_map(|f| &f[..n])
            .fold(0, |peak, &f| peak.max(f));
        self.sum = self.sum.max(ifce.into()).max(net.peak(batch));
        let gain = i64::from(model.params[batch.plane].gain);
        let means = batch.raw[0][..n].iter().map(|mean| (mean * gain).abs());
        self.mean_product = means.fold(self.mean_product, i64::max);
    }
}

/// The skewed tiles of one causal plane (§4.4.2).
pub(crate) struct Tiles {
    w: i32,
    h: usize,
    tw: i32,
    columns: usize,
    bands: usize,
}

impl Tiles {
    pub(crate) fn new(model: &Model, p: usize) -> Self {
        let (w, h) = model.geometry.plane_dims(p);
        let tw = match model.geometry.scale_of(p) {
            1 => model.tile_w,
            2 => model.tile_w.min(256),
            3 => model.tile_w.min(128),
            _ => model.tile_w.min(64),
        };
        let columns = (w + 3 * (TILE_H - 1)).div_ceil(tw);
        Self {
            w: w as i32,
            h,
            tw: tw as i32,
            columns,
            bands: h.div_ceil(TILE_H),
        }
    }

    pub(crate) fn count(&self) -> usize {
        self.columns * self.bands
    }

    /// States each tile owns when a chunk has `states`, or `None` if there are too few.
    pub(crate) fn lanes(&self, states: usize) -> Option<usize> {
        let share = (states / self.count()).min(TILE_H);
        share.checked_ilog2().map(|log| 1 << log)
    }

    fn column(&self, ti: usize) -> i32 {
        (ti % self.columns) as i32
    }

    /// First plane row and number of rows of tile `ti`.
    fn rows_of(&self, ti: usize) -> (usize, usize) {
        let y0 = ti / self.columns * TILE_H;
        (y0, (self.h - y0).min(TILE_H))
    }

    /// First and last step of tile row `r` that lie inside the plane; empty if `last < first`.
    fn span(&self, ti: usize, r: usize) -> (i32, i32) {
        let start = self.column(ti) * self.tw - 3 * r as i32;
        ((-start).max(0), (self.tw - 1).min(self.w - 1 - start))
    }

    /// Copies the values `code_tile` returned for tile `ti` to their place in the plane.
    pub(crate) fn scatter(&self, ti: usize, values: &[i32], plane: &mut [i32]) {
        let (y0, _) = self.rows_of(ti);
        for (r, run) in values.chunks_exact(self.tw as usize).enumerate() {
            let (lo, hi) = self.span(ti, r);
            if lo <= hi {
                let x = self.column(ti) * self.tw - 3 * r as i32 + lo;
                let to = (y0 + r) * self.w as usize + x as usize;
                let run = &run[lo as usize..=hi as usize];
                plane[to..to + run.len()].copy_from_slice(run);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_dot_products_include_input_range_and_layer_width() {
        assert!(fits_i32(4096, 22, 5));
        assert!(fits_i32(60000, 16, 6));
        assert!(!fits_i32(590000, 22, 5));
        assert!(!fits_i32(60000, 60, 6));
    }

    /// The integer definitions of §4.3, next to the `f32` forms shaders use.
    #[test]
    fn activations_match_their_definitions_and_f32_forms() {
        // Sums below 2^24 give |z| <= 2^18 after the first rounding shift.
        for z in -(1i64 << 18)..=1 << 18 {
            let want = (z * (z + 384).clamp(0, 768) + 384).div_euclid(768);
            assert_eq!(hsw(z), want, "hsw({z})");
            let f = z as f32;
            let shader = ((f * (f + 384.0).clamp(0.0, 768.0) + 384.5) * (1.0 / 768.0)).floor();
            assert_eq!(shader as i64, want, "f32 hsw({z})");
        }
        for r in 0..=20_000 {
            let clipped = r.min(8191);
            assert_eq!(soft(r), (clipped << 8) / (2048 + clipped));
            let f = clipped as f32;
            assert_eq!(
                ((256.0 * f + 0.5) / (2048.0 + f)).floor() as i32,
                soft(r),
                "soft({r})"
            );
        }
        for x in -5000..5000 {
            assert_eq!(rs(x, 6), (x as f64 / 64.0 + 0.5).floor() as i64);
        }
        assert_eq!(to_q6(i32::MIN, 1), -4096);
        assert_eq!(
            [to_q6(3, 1), to_q6(3, 4), to_q6(-3, 7), to_q6(200, 1)],
            [96, 12, -12, 4096]
        );
    }

    /// Every cell belongs to exactly one tile, at a step inside that row's span.
    #[test]
    fn tiles_partition_the_plane() {
        for (w, h, tw) in [
            (1, 1, 128),
            (33, 24, 16),
            (40, 300, 128),
            (700, 129, 400),
            (5, 7, 1),
        ] {
            let columns = (w as usize + 381usize).div_ceil(tw as usize);
            let tiles = Tiles {
                w,
                h,
                tw,
                columns,
                bands: h.div_ceil(TILE_H),
            };
            let mut plane = alloc::vec![0; w as usize * h];
            for ti in 0..tiles.count() {
                let (_, rows) = tiles.rows_of(ti);
                let ones = alloc::vec![1; rows * tw as usize];
                let mut one = alloc::vec![0; plane.len()];
                tiles.scatter(ti, &ones, &mut one);
                plane.iter_mut().zip(one).for_each(|(p, o)| *p += o);
            }
            assert!(plane.iter().all(|&n| n == 1), "{w}x{h}, width {tw}");
        }
    }
}

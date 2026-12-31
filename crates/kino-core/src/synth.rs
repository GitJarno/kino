//! §7: the synthesis network, evaluated in `f32` one row at a time.
//!
//! Feature maps are planar within each row: sample `(x, y)` of channel `c` is at
//! `(y * channels + c) * width + x`. Only the half- and quarter-resolution features are kept for the
//! whole image; everything at full resolution lives in short windows of rows. Sums run in the order
//! the specification writes them, without fused operations, so every target and every number of
//! threads produces the same bits.

use crate::bytes::filled;
use crate::header::{Geometry, flags, norm};
use crate::latents::Latents;
use crate::math::sqrt;
use crate::weights::{TensorId, Weights};
use crate::{Error, Header, par};
use alloc::vec::Vec;

/// Horizontal padding of the rows a depthwise convolution reads, and the reach `R` of the
/// full-resolution stage.
const PAD: usize = 2;
/// Channels of the features that the lower stages pass up.
const FEATURES: usize = 8;
/// Per-pixel oriented filters.
const FILTERS: usize = 4;
/// Inputs of the full-resolution stage: 4 atom channels and the features.
const FULL_INPUTS: usize = 4 + FEATURES;

/// Hard-swish.
fn hs(x: f32) -> f32 {
    x * (x + 3.0).clamp(0.0, 6.0) / 6.0
}

/// `dst += Σ_i k[i] * src(i)`, term by term from `i = 0`.
///
/// Four terms per pass save most loads and stores. Each addition rounds as if done on its own.
fn add_scaled<'a>(dst: &mut [f32], k: &[f32], src: impl Fn(usize) -> &'a [f32]) {
    let quads = k.chunks_exact(4);
    let rest = quads.remainder();
    let first = k.len() - rest.len();
    for (n, k) in quads.enumerate() {
        add_four(dst, k, [0, 1, 2, 3].map(|i| src(4 * n + i)));
    }
    for (i, &k) in rest.iter().enumerate() {
        for (d, s) in dst.iter_mut().zip(src(first + i)) {
            *d += k * s;
        }
    }
}

/// Nearly all of the synthesis time is spent here, so there is a single copy.
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(never)]
fn add_four(dst: &mut [f32], k: &[f32], [a, b, c, d]: [&[f32]; 4]) {
    let &[ka, kb, kc, kd] = k else { return };
    for ((((o, a), b), c), d) in dst.iter_mut().zip(a).zip(b).zip(c).zip(d) {
        *o = *o + ka * a + kb * b + kc * c + kd * d;
    }
}

/// Explicit safe WebAssembly SIMD128 (`f32x4`) inner loop, preserving exact left-to-right IEEE-754
/// addition order so every bit matches the scalar reference.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
fn add_four(dst: &mut [f32], k: &[f32], [a, b, c, d]: [&[f32]; 4]) {
    use core::arch::wasm32::*;
    let &[ka, kb, kc, kd] = k else { return };
    let n = dst.len().min(a.len()).min(b.len()).min(c.len()).min(d.len());
    let (vka, vkb, vkc, vkd) = (
        f32x4_splat(ka),
        f32x4_splat(kb),
        f32x4_splat(kc),
        f32x4_splat(kd),
    );
    let mut o_it = dst[..n].chunks_exact_mut(4);
    let mut a_it = a[..n].chunks_exact(4);
    let mut b_it = b[..n].chunks_exact(4);
    let mut c_it = c[..n].chunks_exact(4);
    let mut d_it = d[..n].chunks_exact(4);
    for ((((o, a), b), c), d) in (&mut o_it)
        .zip(&mut a_it)
        .zip(&mut b_it)
        .zip(&mut c_it)
        .zip(&mut d_it)
    {
        let mut v = f32x4(o[0], o[1], o[2], o[3]);
        v = f32x4_add(v, f32x4_mul(vka, f32x4(a[0], a[1], a[2], a[3])));
        v = f32x4_add(v, f32x4_mul(vkb, f32x4(b[0], b[1], b[2], b[3])));
        v = f32x4_add(v, f32x4_mul(vkc, f32x4(c[0], c[1], c[2], c[3])));
        v = f32x4_add(v, f32x4_mul(vkd, f32x4(d[0], d[1], d[2], d[3])));
        o[0] = f32x4_extract_lane::<0>(v);
        o[1] = f32x4_extract_lane::<1>(v);
        o[2] = f32x4_extract_lane::<2>(v);
        o[3] = f32x4_extract_lane::<3>(v);
    }
    for ((((o, a), b), c), d) in o_it
        .into_remainder()
        .iter_mut()
        .zip(a_it.remainder())
        .zip(b_it.remainder())
        .zip(c_it.remainder())
        .zip(d_it.remainder())
    {
        *o = *o + ka * a + kb * b + kc * c + kd * d;
    }
}

/// Sets each `width`-sample row of `dst` to its bias.
fn fill(dst: &mut [f32], width: usize, bias: &[f32]) {
    for (row, &b) in dst.chunks_exact_mut(width).zip(bias) {
        row.fill(b);
    }
}

/// `dst += m * src` over channels. `dst` rows are `width` samples; `src` rows are `stride` samples,
/// of which `width` from `offset` are read.
fn mix(dst: &mut [f32], width: usize, m: &[f32], src: &[f32], stride: usize, offset: usize) {
    let inputs = src.len() / stride;
    for (row, m) in dst.chunks_exact_mut(width).zip(m.chunks_exact(inputs)) {
        add_scaled(row, m, |i| &src[i * stride + offset..][..width]);
    }
}

/// `dst = t + hs(kernel * t + bias)` for a depthwise convolution over `rows`, whose number is the
/// kernel size. The rows are padded by half the kernel on both sides.
fn depthwise(dst: &mut [f32], width: usize, kernel: &[f32], bias: &[f32], rows: &[&[f32]]) {
    let size = rows.len();
    let stride = width + size - 1;
    let kernels = kernel.chunks_exact(size * size);
    for (c, ((dst, kernel), &b)) in dst
        .chunks_exact_mut(width)
        .zip(kernels)
        .zip(bias)
        .enumerate()
    {
        dst.fill(b);
        add_scaled(dst, kernel, |i| {
            &rows[i / size][c * stride + i % size..][..width]
        });
        let centre = &rows[size / 2][c * stride + size / 2..][..width];
        for (d, t) in dst.iter_mut().zip(centre) {
            *d = t + hs(*d);
        }
    }
}

/// Repeats the edge samples of every padded row into its padding.
fn pad_edges(rows: &mut [f32], stride: usize) {
    for row in rows.chunks_exact_mut(stride) {
        let (first, last) = (row[PAD], row[stride - 1 - PAD]);
        row[..PAD].fill(first);
        row[stride - PAD..].fill(last);
    }
}

/// A feature map for the whole image.
struct Map {
    channels: usize,
    width: usize,
    height: usize,
    data: Vec<f32>,
}

impl Map {
    fn new(channels: usize, (width, height): (usize, usize)) -> Result<Self, Error> {
        Ok(Self {
            channels,
            width,
            height,
            data: filled(0.0, channels * width * height)?,
        })
    }

    fn row(&self, y: usize, channel: usize) -> &[f32] {
        &self.data[(y * self.channels + channel) * self.width..][..self.width]
    }
}

/// The most recent rows of a sliding window. Rows `y` and `y + len` share a slot.
struct Window {
    slots: Vec<(isize, Vec<f32>)>,
}

impl Window {
    fn new(len: usize, samples: usize) -> Result<Self, Error> {
        let mut slots = Vec::new();
        for _ in 0..len {
            slots.push((isize::MIN, filled(0.0, samples)?));
        }
        Ok(Self { slots })
    }

    fn slot(&self, y: isize) -> usize {
        y.rem_euclid(self.slots.len() as isize) as usize
    }

    /// The slot for row `y` if the window does not hold that row yet. The caller must fill it.
    fn missing(&mut self, y: isize) -> Option<&mut [f32]> {
        let slot = self.slot(y);
        let (held, row) = &mut self.slots[slot];
        (core::mem::replace(held, y) != y).then_some(row)
    }

    fn row(&self, y: isize) -> &[f32] {
        &self.slots[self.slot(y)].1
    }
}

/// Sample positions of a centre-aligned bilinear resize along one axis, for the coordinates
/// `-reach..dst + reach`: two clamped source indices and the weight of the second.
struct Axis {
    reach: usize,
    taps: Vec<(usize, usize, f32)>,
}

impl Axis {
    fn new(dst: usize, src: usize, reach: usize) -> Self {
        let (dst, src, r) = (dst as i64, src as i64, reach as i64);
        let taps = (-r..dst + r)
            .map(|x| {
                // (x + 0.5) * src / dst - 0.5 as an exact fraction.
                let (n, d) = ((2 * x + 1) * src - dst, 2 * dst);
                let (cell, rest) = (n.div_euclid(d), n.rem_euclid(d));
                let clamped = |i: i64| i.clamp(0, src - 1) as usize;
                (clamped(cell), clamped(cell + 1), rest as f32 / d as f32)
            })
            .collect();
        Self { reach, taps }
    }
}

/// Bilinear resampling of some channels of a map, row by row.
struct Resampler<'a> {
    map: &'a Map,
    first: usize,
    channels: usize,
    columns: &'a Axis,
    lines: &'a Axis,
    /// The horizontally resampled source rows around the current line.
    rows: Window,
}

impl<'a> Resampler<'a> {
    fn new(
        map: &'a Map,
        first: usize,
        channels: usize,
        columns: &'a Axis,
        lines: &'a Axis,
    ) -> Result<Self, Error> {
        let rows = Window::new(2, channels * columns.taps.len())?;
        Ok(Self {
            map,
            first,
            channels,
            columns,
            lines,
            rows,
        })
    }

    /// Writes line `y` to rows of `stride` samples, starting at `offset` in each.
    fn line(&mut self, y: isize, out: &mut [f32], stride: usize, offset: usize) {
        let width = self.columns.taps.len();
        let (upper, lower, f) = self.lines.taps[(y + self.lines.reach as isize) as usize];
        for source in [upper, lower] {
            let Some(rows) = self.rows.missing(source as isize) else {
                continue;
            };
            for (c, row) in rows.chunks_exact_mut(width).enumerate() {
                let src = self.map.row(source, self.first + c);
                for (o, &(a, b, f)) in row.iter_mut().zip(&self.columns.taps) {
                    *o = src[a] * (1.0 - f) + src[b] * f;
                }
            }
        }
        let (upper, lower) = (self.rows.row(upper as isize), self.rows.row(lower as isize));
        for c in 0..self.channels {
            let out = &mut out[c * stride + offset..][..width];
            let (upper, lower) = (&upper[c * width..], &lower[c * width..]);
            for ((o, a), b) in out.iter_mut().zip(upper).zip(lower) {
                *o = a * (1.0 - f) + b * f;
            }
        }
    }
}

/// The gated mixing, depthwise residual and output matrices of one stage.
struct Stage {
    a: Vec<f32>,
    ab: Vec<f32>,
    /// Empty when the stage is not gated.
    g: Vec<f32>,
    gb: Vec<f32>,
    d: Vec<f32>,
    db: Vec<f32>,
}

impl Stage {
    fn new(weights: &Weights, ids: [TensorId; 6]) -> Self {
        let [a, ab, g, gb, d, db] = ids.map(|id| weights.floats(id));
        Self {
            a,
            ab,
            g,
            gb,
            d,
            db,
        }
    }

    fn channels(&self) -> usize {
        self.ab.len()
    }

    /// `t = hs(a * x + ab) * (g * gate + gb)` for whole rows of `stride` samples.
    fn activate(&self, t: &mut [f32], x: &[f32], gate: &[f32], stride: usize, scratch: &mut [f32]) {
        fill(t, stride, &self.ab);
        mix(t, stride, &self.a, x, stride, 0);
        t.iter_mut().for_each(|t| *t = hs(*t));
        if !self.gb.is_empty() {
            fill(scratch, stride, &self.gb);
            mix(scratch, stride, &self.g, gate, stride, 0);
            t.iter_mut().zip(scratch).for_each(|(t, g)| *t *= *g);
        }
    }
}

/// The sources that make up the input rows of the quarter- or half-resolution stage, in order.
struct StageInput<'a> {
    /// Size of the stage's maps.
    size: (usize, usize),
    /// Latent planes 0 to 3, or none.
    own: Option<&'a Latents>,
    /// A map of the stage's size.
    same: Option<&'a Map>,
    /// Coarse planes that still need the vertical pass of the upsampling to scale 1.
    wide: Option<&'a Map>,
    /// Features of the stage below, resampled bilinearly.
    features: Option<&'a Map>,
}

impl StageInput<'_> {
    fn channels(&self) -> usize {
        let maps = [self.same, self.wide, self.features];
        let own = if self.own.is_some() { 4 } else { 0 };
        own + maps.iter().flatten().map(|map| map.channels).sum::<usize>()
    }
}

/// The synthesis network of one file.
pub(crate) struct Synthesis<'a> {
    header: &'a Header,
    geometry: Geometry,
    weights: &'a Weights,
    /// `up`: the filter at index `s - 1` upsamples scale `s + 1` to scale `s`.
    up: Vec<f32>,
}

impl<'a> Synthesis<'a> {
    pub(crate) fn new(header: &'a Header, weights: &'a Weights) -> Self {
        Self {
            header,
            geometry: header.geometry(),
            weights,
            up: weights.floats(TensorId::Up),
        }
    }

    /// Renders opaque RGBA8, either through the preview head or through the full network.
    pub(crate) fn render(
        &self,
        latents: &Latents,
        stage: u8,
        threads: usize,
        out: &mut [u8],
    ) -> Result<(), Error> {
        latents.check(&self.geometry)?;
        let low = self.linear_pyramid(latents)?;
        let quarter = self.quarter_stage(&low, threads)?;
        if stage == 1 && self.header.has(flags::HAS_PREVIEW_HEAD) {
            return self.preview(&low, quarter.as_ref(), out);
        }
        let half = self.half_stage(latents, &low, quarter.as_ref(), threads)?;
        drop((low, quarter));
        self.full_stage(latents, &half, threads, out)
    }

    /// Writes line `y` of plane `p`, scaled by its `NORM`.
    fn latent_row(&self, latents: &Latents, p: usize, y: usize, out: &mut [f32]) {
        let (w, _) = self.geometry.plane_dims(p);
        let norm = norm(self.geometry.scale_of(p));
        for (o, &q) in out.iter_mut().zip(&latents.plane(p)[y * w..][..w]) {
            *o = q as f32 * norm;
        }
    }

    /// §7.1: `lin2`, the coarse planes upsampled to scale 2.
    fn linear_pyramid(&self, latents: &Latents) -> Result<Map, Error> {
        let g = &self.geometry;
        let top = g.scales() - 1;
        let mut current = Map::new(0, g.dims(top))?;
        for s in (2..=top).rev() {
            let wide = if s < top {
                Some(self.widen(&current, s)?)
            } else {
                None
            };
            let mut next = Map::new(current.channels + 1, g.dims(s))?;
            let width = next.width;
            for (i, row) in next.data.chunks_exact_mut(width).enumerate() {
                let (y, c) = (i / next.channels, i % next.channels);
                match &wide {
                    Some(wide) if c > 0 => self.upsample_line(wide, s, y, c - 1, row),
                    _ => self.latent_row(latents, s + 2, y, row),
                }
            }
            current = next;
        }
        Ok(current)
    }

    /// Horizontal pass of the upsampling to scale `s`: doubles the width of `map`.
    fn widen(&self, map: &Map, s: usize) -> Result<Map, Error> {
        let k = &self.up[(s - 1) * 8..][..8];
        let mut out = Map::new(map.channels, (self.geometry.dims(s).0, map.height))?;
        let mut padded = filled(0.0, map.width + 8)?;
        let rows = map.data.chunks_exact(map.width);
        for (src, dst) in rows.zip(out.data.chunks_exact_mut(out.width)) {
            padded[..4].fill(src[0]);
            padded[4..4 + map.width].copy_from_slice(src);
            padded[4 + map.width..].fill(src[map.width - 1]);
            for (dst, src) in dst.chunks_mut(2).zip(padded.windows(9)) {
                dst[0] = (0..8).fold(0.0, |sum, j| sum + k[j] * src[j]);
                if let Some(odd) = dst.get_mut(1) {
                    *odd = (0..8).fold(0.0, |sum, j| sum + k[7 - j] * src[j + 1]);
                }
            }
        }
        Ok(out)
    }

    /// Vertical pass of the upsampling to scale `s`: line `y` of channel `c` of the widened map.
    fn upsample_line(&self, wide: &Map, s: usize, y: usize, c: usize, out: &mut [f32]) {
        let mut k = [0.0; 8];
        k.copy_from_slice(&self.up[(s - 1) * 8..][..8]);
        let odd = y % 2;
        if odd == 1 {
            k.reverse();
        }
        out.fill(0.0);
        add_scaled(out, &k, |j| {
            wide.row((y / 2 + odd + j).saturating_sub(4).min(wide.height - 1), c)
        });
    }

    /// §7.2: the 8 quarter-resolution features, or `None` without the stage.
    fn quarter_stage(&self, low: &Map, threads: usize) -> Result<Option<Map>, Error> {
        use TensorId::*;
        if self.header.q_ch == 0 {
            return Ok(None);
        }
        let input = StageInput {
            size: (low.width, low.height),
            own: None,
            same: Some(low),
            wide: None,
            features: None,
        };
        let stage = Stage::new(self.weights, [A2, A2b, G2, G2b, D2, D2b]);
        self.run_stage(&stage, &input, &[(V2, V2b)], threads)
            .map(Some)
    }

    /// §7.3: the 8 half-resolution features followed by the 4 filter weights.
    fn half_stage(
        &self,
        latents: &Latents,
        low: &Map,
        quarter: Option<&Map>,
        threads: usize,
    ) -> Result<Map, Error> {
        use TensorId::*;
        let own_only = self.header.has(flags::HALF_OWN_ONLY);
        let wide = if own_only {
            None
        } else {
            Some(self.widen(low, 1)?)
        };
        let input = StageInput {
            size: self.geometry.dims(1),
            own: Some(latents),
            same: None,
            wide: wide.as_ref(),
            features: quarter,
        };
        let stage = Stage::new(self.weights, [A1, A1b, G1, G1b, D1, D1b]);
        self.run_stage(&stage, &input, &[(V1, V1b), (Dya, Dyab)], threads)
    }

    /// Evaluates a quarter- or half-resolution stage over its whole map. The output matrices
    /// `heads` each read the output of the one before.
    fn run_stage(
        &self,
        stage: &Stage,
        input: &StageInput<'_>,
        heads: &[(TensorId, TensorId)],
        threads: usize,
    ) -> Result<Map, Error> {
        let (width, height) = input.size;
        let mut matrices = Vec::new();
        let mut outputs = 0;
        for &(matrix, bias) in heads {
            let bias = self.weights.floats(bias);
            outputs += bias.len();
            matrices.push((self.weights.floats(matrix), bias));
        }
        let axes = input.features.map(|map| {
            (
                Axis::new(width, map.width, 0),
                Axis::new(height, map.height, 0),
            )
        });

        let mut out = Map::new(outputs, input.size)?;
        let stride = width + 2 * PAD;
        let units = stage.channels();
        let band = height.div_ceil(threads.max(1));
        let jobs = out.data.chunks_mut(band * outputs * width).enumerate();
        par::map(threads, jobs, |(i, lines)| {
            let mut features = match (input.features, &axes) {
                (Some(map), Some((columns, lines))) => {
                    Some(Resampler::new(map, 0, FEATURES, columns, lines)?)
                }
                _ => None,
            };
            let mut x = filled(0.0, input.channels() * stride)?;
            let mut scratch = filled(0.0, units * stride)?;
            let mut h = filled(0.0, units * width)?;
            let mut window = Window::new(2 * PAD + 1, units * stride)?;
            for (y, line) in (i * band..).zip(lines.chunks_exact_mut(outputs * width)) {
                let near = [0, 1, 2, 3, 4].map(|i| (y + i).saturating_sub(PAD).min(height - 1));
                for y in near {
                    if let Some(t) = window.missing(y as isize) {
                        self.input_rows(input, features.as_mut(), y, &mut x, stride);
                        stage.activate(t, &x, &x, stride, &mut scratch);
                    }
                }
                let rows = near.map(|y| window.row(y as isize));
                depthwise(&mut h, width, &stage.d, &stage.db, &rows);
                let (mut source, mut rest) = (&h[..], line);
                for (matrix, bias) in &matrices {
                    let (head, tail) = rest.split_at_mut(bias.len() * width);
                    fill(head, width, bias);
                    mix(head, width, matrix, source, width, 0);
                    (source, rest) = (head, tail);
                }
            }
            Ok(())
        })?;
        Ok(out)
    }

    /// Writes line `y` of every input channel of a stage, with the edges repeated into the padding.
    fn input_rows(
        &self,
        input: &StageInput<'_>,
        features: Option<&mut Resampler<'_>>,
        y: usize,
        x: &mut [f32],
        stride: usize,
    ) {
        let mut rows = x.chunks_exact_mut(stride);
        if let Some(latents) = input.own {
            for (p, row) in rows.by_ref().take(4).enumerate() {
                self.latent_row(latents, p, y, &mut row[PAD..]);
            }
        }
        if let Some(map) = input.same {
            for (c, row) in rows.by_ref().take(map.channels).enumerate() {
                row[PAD..stride - PAD].copy_from_slice(map.row(y, c));
            }
        }
        if let Some(map) = input.wide {
            for (c, row) in rows.by_ref().take(map.channels).enumerate() {
                self.upsample_line(map, 1, y, c, &mut row[PAD..stride - PAD]);
            }
        }
        if let Some(features) = features {
            let first = x.len() - FEATURES * stride;
            features.line(y as isize, &mut x[first..], stride, PAD);
        }
        pad_edges(x, stride);
    }

    /// §7.2 item 4: the linear preview, resampled bilinearly to the image size.
    fn preview(&self, low: &Map, quarter: Option<&Map>, out: &mut [u8]) -> Result<(), Error> {
        let (w, h) = self.geometry.dims(0);
        let matrix = self.weights.floats(TensorId::R4);
        let inputs = low.channels + quarter.map_or(0, |map| map.channels);
        let mut small = Map::new(3, (low.width, low.height))?;
        for (y, line) in small.data.chunks_exact_mut(3 * low.width).enumerate() {
            fill(line, low.width, &self.weights.r4b);
            for (row, m) in line
                .chunks_exact_mut(low.width)
                .zip(matrix.chunks_exact(inputs))
            {
                add_scaled(row, m, |c| match quarter {
                    Some(quarter) if c >= low.channels => quarter.row(y, c - low.channels),
                    _ => low.row(y, c),
                });
            }
        }
        let (columns, lines) = (Axis::new(w, low.width, 0), Axis::new(h, low.height, 0));
        let mut resampler = Resampler::new(&small, 0, 3, &columns, &lines)?;
        let mut rgb = filled(0.0, 3 * w)?;
        for (y, line) in out.chunks_exact_mut(4 * w).enumerate() {
            resampler.line(y as isize, &mut rgb, w, 0);
            self.quantize(y, &rgb, line);
        }
        Ok(())
    }

    /// §7.4: the full-resolution stage.
    ///
    /// Rows shrink as the network consumes their borders: atoms, features and `t` cover
    /// `-2..W + 2`, the base colour and luma `-1..W + 1`, and the filtered output `0..W`.
    fn full_stage(
        &self,
        latents: &Latents,
        half: &Map,
        threads: usize,
        out: &mut [u8],
    ) -> Result<(), Error> {
        use TensorId::*;
        let weights = |id| self.weights.floats(id);
        let (w, h) = self.geometry.dims(0);
        let stage = Stage::new(self.weights, [A0, A0b, G0, G0b, D0, D0b]);
        let [atom, w2, w2b, w3, ws, dy] = [Atom, W2, W2b, W3, Ws, Dy].map(weights);
        let (outer, inner) = (w + 4, w + 2);
        let (columns, lines) = (
            Axis::new(w, half.width, PAD),
            Axis::new(h, half.height, PAD),
        );

        let band = h.div_ceil(threads.max(1));
        let jobs = out.chunks_mut(band * 4 * w).enumerate();
        par::map(threads, jobs, |(i, pixels)| {
            let mut features = Resampler::new(half, 0, FEATURES, &columns, &lines)?;
            let mut blend = Resampler::new(half, FEATURES, FILTERS, &columns, &lines)?;
            // `x0` and `t` of the lines around the current one.
            let mut lower = Window::new(3, (FULL_INPUTS + stage.channels()) * outer)?;
            // Base colour and luma.
            let mut base = Window::new(3, 4 * inner)?;
            let mut cells = filled(0.0, half.width + 2 * PAD)?;
            let mut scratch = filled(0.0, stage.channels() * outer)?;
            let mut hidden = filled(0.0, stage.channels() * inner)?;
            let mut e = filled(0.0, FEATURES * inner)?;
            let mut w_dyn = filled(0.0, FILTERS * outer)?;
            let mut filtered = filled(0.0, w)?;
            let mut delta = filled(0.0, w)?;
            let mut rgb = filled(0.0, 3 * w)?;

            for (y, line) in (i * band..).zip(pixels.chunks_exact_mut(4 * w)) {
                let y = y as isize;
                for y in y - 1..=y + 1 {
                    let Some(base) = base.missing(y) else {
                        continue;
                    };
                    for y in y - 1..=y + 1 {
                        let Some(rows) = lower.missing(y) else {
                            continue;
                        };
                        let (x0, t) = rows.split_at_mut(FULL_INPUTS * outer);
                        let (z, f) = x0.split_at_mut(4 * outer);
                        self.atoms(latents, &atom, y, z, &mut cells);
                        features.line(y, f, outer, 0);
                        stage.activate(t, x0, &x0[4 * outer..], outer, &mut scratch);
                    }
                    let t = [y - 1, y, y + 1].map(|y| &lower.row(y)[FULL_INPUTS * outer..]);
                    depthwise(&mut hidden, inner, &stage.d, &stage.db, &t);
                    fill(&mut e, inner, &w2b);
                    mix(&mut e, inner, &w2, &hidden, inner, 0);
                    e.iter_mut().for_each(|e| *e = hs(*e));

                    let (rgb, luma) = base.split_at_mut(3 * inner);
                    fill(rgb, inner, &self.weights.b3);
                    mix(rgb, inner, &w3, &e, inner, 0);
                    mix(
                        rgb,
                        inner,
                        &ws,
                        &lower.row(y)[..FULL_INPUTS * outer],
                        outer,
                        1,
                    );
                    luma.fill(0.0);
                    mix(luma, inner, &[0.299, 0.587, 0.114], rgb, inner, 0);
                }

                blend.line(y, &mut w_dyn, outer, 0);
                delta.fill(0.0);
                for (filter, weight) in dy.chunks_exact(9).zip(w_dyn.chunks_exact(outer)) {
                    filtered.fill(0.0);
                    add_scaled(&mut filtered, filter, |i| {
                        &base.row(y - 1 + i as isize / 3)[3 * inner + i % 3..][..w]
                    });
                    for ((d, f), w) in delta.iter_mut().zip(&filtered).zip(&weight[PAD..]) {
                        *d += f * w;
                    }
                }
                let base = base.row(y).chunks_exact(inner);
                for (rgb, base) in rgb.chunks_exact_mut(w).zip(base) {
                    for ((o, b), d) in rgb.iter_mut().zip(&base[1..]).zip(&delta) {
                        *o = b + d;
                    }
                }
                self.quantize(y as usize, &rgb, line);
            }
            Ok(())
        })
        .map(drop)
    }

    /// §7.4 item 1: the four transposed-convolution channels at line `y`, for `x` in `-2..W + 2`.
    ///
    /// The output rows `z` are `W + 4` samples; `cells` is scratch space for one padded plane row.
    fn atoms(&self, latents: &Latents, atom: &[f32], y: isize, z: &mut [f32], cells: &mut [f32]) {
        let (w1, h1) = self.geometry.dims(1);
        let odd = y.rem_euclid(2) as usize;
        let stride = z.len() / 4;
        for (m, (z, atom)) in z
            .chunks_exact_mut(stride)
            .zip(atom.chunks_exact(36))
            .enumerate()
        {
            z.fill(0.0);
            for n in 0..3 {
                // ty = 2n - 2 on even lines and 2n - 3 on odd ones.
                let row = ((y >> 1) + n as isize - 1).clamp(0, h1 as isize - 1) as usize;
                let k = &atom[(2 * n + 1 - odd) * 6..][..6];
                self.latent_row(latents, m, row, &mut cells[PAD..PAD + w1]);
                pad_edges(cells, w1 + 2 * PAD);
                for (z, s) in z.chunks_mut(2).zip(cells.windows(3)) {
                    z[0] = z[0] + k[1] * s[0] + k[3] * s[1] + k[5] * s[2];
                    if let Some(odd) = z.get_mut(1) {
                        *odd = *odd + k[0] * s[0] + k[2] * s[1] + k[4] * s[2];
                    }
                }
            }
        }
    }

    /// §7.5: dithers and quantizes line `y` of planar `rgb` to opaque RGBA8.
    fn quantize(&self, y: usize, rgb: &[f32], out: &mut [u8]) {
        let width = out.len() / 4;
        let dithered = self.header.has(flags::DITHER);
        for (x, pixel) in out.chunks_exact_mut(4).enumerate() {
            for c in 0..3 {
                let mut v = rgb[c * width + x];
                if dithered {
                    v += dither(x as u32, y as u32, c as u32);
                }
                pixel[c] = to_u8(v.clamp(0.0, 1.0) * 255.0);
            }
            pixel[3] = 255;
        }
    }
}

/// Triangular R2 blue noise in units of the output range.
fn dither(x: u32, y: u32, c: u32) -> f32 {
    let u = x
        .wrapping_mul(3_242_174_889)
        .wrapping_add(y.wrapping_mul(2_447_445_414));
    let f = u.wrapping_add(c.wrapping_mul(1_431_655_765)) as f32 / 4_294_967_296.0;
    let triangle = if f < 0.5 {
        sqrt(2.0 * f) - 1.0
    } else {
        1.0 - sqrt((2.0 - 2.0 * f).max(0.0))
    };
    triangle / 255.0
}

/// Rounds `v` in `0..=255` to the nearest integer, halves up.
pub(crate) fn to_u8(v: f32) -> u8 {
    let whole = v as u8;
    whole + u8::from(v - f32::from(whole) >= 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_is_half_up() {
        let cases = [
            (0.0, 0),
            (0.499_999_97, 0),
            (0.5, 1),
            (1.5, 2),
            (2.5, 3),
            (254.49, 254),
        ];
        for (v, want) in cases {
            assert_eq!(to_u8(v), want, "{v}");
        }
        assert_eq!((to_u8(255.0), to_u8(f32::NAN)), (255, 0));
    }

    #[test]
    fn dither_is_triangular_and_unbiased() {
        let mut samples: Vec<f32> = (0..256)
            .flat_map(|y| (0..256).map(move |x| dither(x, y, 1) * 255.0))
            .collect();
        let n = samples.len() as f32;
        assert!(samples.iter().all(|v| v.abs() <= 1.0));
        assert!((samples.iter().sum::<f32>() / n).abs() < 1e-3);
        // The variance of a triangular distribution on [-1, 1] is 1/6.
        assert!((samples.iter().map(|v| v * v).sum::<f32>() / n - 1.0 / 6.0).abs() < 1e-3);
        samples.sort_by(f32::total_cmp);
        assert!(samples[samples.len() / 2].abs() < 1e-3);
    }

    #[test]
    fn bilinear_positions_are_centre_aligned() {
        let axis = Axis::new(4, 2, 1);
        let want = [
            (0, 0, 0.25),
            (0, 0, 0.75),
            (0, 1, 0.25),
            (0, 1, 0.75),
            (1, 1, 0.25),
            (1, 1, 0.75),
        ];
        assert_eq!(axis.taps, want);
        let axis = Axis::new(3, 2, 0);
        assert_eq!(axis.taps[1], (0, 1, 0.5));
    }
}

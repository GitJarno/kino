//! §8.1: palette images and the adaptive binary logistic context coder behind them.

use crate::bytes::{Reader, filled};
use crate::header::HEADER_LEN;
use crate::math::{exp, ln};
use crate::{Error, Header, Mode};
use alloc::vec::Vec;

/// Number of hashed context tables.
const TABLES: usize = 7;
/// Log2 of the cells per table.
const CELL_BITS: u32 = 20;
/// Weight sets: one per candidate slot (0..6) and two for the escape tree (8, 9).
const KINDS: usize = 16;
/// Value of a neighbour outside the image.
const OUTSIDE: u32 = 256;
/// Predicted value when a context has not been seen before.
const NO_MATCH: u32 = 257;

fn hash(h: u32, v: u32) -> u32 {
    let t = (h ^ v.wrapping_add(0x9e37_79b9)).wrapping_mul(0x2c1b_3c6d);
    t ^ (t >> 15)
}

/// `STRETCH[k]`: the `Q8` logit of the probability `(k + 0.5) / 4096`.
fn stretch_table() -> Vec<i16> {
    let logit = |k: u32| 256.0 * ln(f64::from(2 * k + 1) / f64::from(8191 - 2 * k));
    (0..4096).map(|k| round(logit(k)) as i16).collect()
}

/// `SQUASH[k]`: the `Q16` probability of the `Q7` logit `k - 1408`.
fn squash_table() -> Vec<u16> {
    let logistic = |k: i32| 65536.0 / (1.0 + exp(f64::from(1408 - k) / 128.0));
    (0..=2816)
        .map(|k| round(logistic(k)).clamp(1, 65535) as u16)
        .collect()
}

fn round(x: f64) -> i32 {
    (if x < 0.0 { x - 0.5 } else { x + 0.5 }) as i32
}

/// One side of the binary arithmetic coder. `q` is the probability of a one, out of 65536.
trait BinaryCoder {
    /// Encoders code `bit` and return it; decoders ignore it and return the decoded bit.
    fn code(&mut self, bit: bool, q: u16) -> bool;
}

/// The interval both coder sides narrow.
struct Interval {
    x1: u32,
    x2: u32,
}

impl Interval {
    const FULL: Self = Self {
        x1: 0,
        x2: u32::MAX,
    };

    fn split(&self, q: u16) -> u32 {
        self.x1 + ((u64::from(self.x2 - self.x1) * u64::from(q)) >> 16) as u32
    }

    /// Keeps the half that `bit` selects and passes every settled leading byte to `shift`.
    fn narrow(&mut self, split: u32, bit: bool, mut shift: impl FnMut(u8)) {
        if bit {
            self.x2 = split;
        } else {
            self.x1 = split + 1;
        }
        while (self.x1 ^ self.x2) >> 24 == 0 {
            shift((self.x2 >> 24) as u8);
            self.x1 <<= 8;
            self.x2 = self.x2 << 8 | 0xFF;
        }
    }
}

struct Encoder {
    interval: Interval,
    out: Vec<u8>,
}

impl BinaryCoder for Encoder {
    fn code(&mut self, bit: bool, q: u16) -> bool {
        let split = self.interval.split(q);
        self.interval.narrow(split, bit, |byte| self.out.push(byte));
        bit
    }
}

impl Encoder {
    /// Two bytes that, followed by zeros, fall inside the final interval.
    ///
    /// `x1` and `x2` differ in their top byte, so rounding `x1` up to a multiple of `2^16` stays
    /// below `x2`. The carry can reach the first byte.
    fn finish(mut self) -> Vec<u8> {
        let v = (self.interval.x1 >> 16) + 1;
        self.out.extend([(v >> 8) as u8, v as u8]);
        self.out
    }
}

struct Decoder<'a> {
    interval: Interval,
    value: u32,
    rest: core::slice::Iter<'a, u8>,
}

impl<'a> Decoder<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        let mut rest = bytes.iter();
        let value = (0..4).fold(0, |v, _| {
            v << 8 | u32::from(rest.next().copied().unwrap_or(0))
        });
        Self {
            interval: Interval::FULL,
            value,
            rest,
        }
    }
}

impl BinaryCoder for Decoder<'_> {
    fn code(&mut self, _: bool, q: u16) -> bool {
        let split = self.interval.split(q);
        let bit = self.value <= split;
        let (value, rest) = (&mut self.value, &mut self.rest);
        self.interval.narrow(split, bit, |_| {
            *value = *value << 8 | u32::from(rest.next().copied().unwrap_or(0));
        });
        bit
    }
}

/// Mixes the predictions of seven hashed contexts and adapts to every coded bit.
struct Mixer {
    stretch: Vec<i16>,
    squash: Vec<u16>,
    /// `TABLES << CELL_BITS` cells: probability in the low half (biased so that zero means one
    /// half), count in the high half.
    cells: Vec<u32>,
    weights: [[i32; TABLES + 1]; KINDS],
}

impl Mixer {
    fn new() -> Result<Self, Error> {
        let mut weights = [[358; TABLES + 1]; KINDS];
        weights.iter_mut().for_each(|w| w[TABLES] = 0);
        Ok(Self {
            stretch: stretch_table(),
            squash: squash_table(),
            cells: filled(0, TABLES << CELL_BITS)?,
            weights,
        })
    }

    fn code(
        &mut self,
        coder: &mut impl BinaryCoder,
        kind: usize,
        contexts: [u32; TABLES],
        bit: bool,
    ) -> bool {
        let slots: [usize; TABLES] = core::array::from_fn(|i| {
            let cell = hash(contexts[i], (kind * 31 + i) as u32) & ((1 << CELL_BITS) - 1);
            i << CELL_BITS | cell as usize
        });
        let mut s = [77; TABLES + 1];
        for (s, &slot) in s.iter_mut().zip(&slots) {
            let (p, n) = unpack(self.cells[slot]);
            *s = i32::from(self.stretch[(p >> 4) as usize]) * (n * 10) / (n * 10 + 6);
        }
        let weights = &mut self.weights[kind];
        let dot: i32 = weights.iter().zip(&s).map(|(w, s)| w * s).sum();
        let q = self.squash[((dot >> 11) + 1408).clamp(0, 2816) as usize];

        let bit = coder.code(bit, q);

        let error = (i32::from(bit) << 16) - i32::from(q);
        for (w, s) in weights.iter_mut().zip(s) {
            *w = (*w + ((error * s) >> 19)).clamp(-16384, 16384);
        }
        let target = if bit { 65535 } else { 0 };
        for slot in slots {
            let (p, n) = unpack(self.cells[slot]);
            let p = p + (target - p) * 10 / (n * 10 + 16);
            self.cells[slot] = (p as u32 ^ 0x8000) | ((n + 1).min(250) as u32) << 16;
        }
        bit
    }
}

/// Probability and count of a cell.
fn unpack(cell: u32) -> (i32, i32) {
    (((cell & 0xFFFF) ^ 0x8000) as i32, (cell >> 16) as i32)
}

/// Codes `pixels` in raster order. Encoders read them; decoders fill them in.
fn code_indices(
    coder: &mut impl BinaryCoder,
    width: usize,
    pixels: &mut [u8],
) -> Result<(), Error> {
    let mut mixer = Mixer::new()?;
    // One past the last position at which each context hash occurred, or 0.
    let mut last = filled(0u32, 1 << 18)?;
    let (mut matched, mut run) = (0u32, 0u32);
    for i in 0..pixels.len() {
        let (x, y) = (i % width, i / width);
        let at = |dx: isize, dy: usize| match x.checked_add_signed(dx) {
            Some(x) if x < width && dy <= y => u32::from(pixels[(y - dy) * width + x]),
            _ => OUTSIDE,
        };
        let [a, b, c, d] = [at(-1, 0), at(0, 1), at(-1, 1), at(1, 1)];
        let [e, g, u, v] = [at(-2, 0), at(0, 2), at(2, 1), at(-2, 1)];
        let [z, t] = [at(1, 2), at(-1, 2)];
        let extend = |h, values: &[u32]| values.iter().fold(h, |h, &v| hash(h, v));
        let h2 = extend(1, &[a, b]);
        let h4 = extend(h2, &[c, d]);
        let h6 = extend(h4, &[e, g]);
        let h10 = extend(h6, &[u, v, z, t]);
        let hm = extend(h10, &[at(-3, 0), at(3, 1), at(-3, 1)]);
        let seen = &mut last[(hm & 0x3_FFFF) as usize];
        let predicted = match *seen {
            0 => {
                matched = 0;
                NO_MATCH
            }
            next => u32::from(pixels[next as usize - 1]),
        };

        let actual = u32::from(pixels[i]);
        let mut value = None;
        let mut candidates = [OUTSIDE; 6];
        let mut slot = 0;
        for cand in [a, b, c, d, e, g] {
            if cand == OUTSIDE || candidates[..slot].contains(&cand) {
                continue;
            }
            candidates[slot] = cand;
            let n = slot as u32;
            let m = u32::from(predicted == cand) * 2 + u32::from(predicted == NO_MATCH);
            let pattern = [a == b, b == d, a == c, b == c, a == e, b == g];
            let pattern = pattern
                .iter()
                .rev()
                .fold(0, |bits, &set| bits << 1 | u32::from(set));
            let contexts = [
                hash(h2, n),
                hash(h4, n),
                hash(h6, n),
                hash(h10, n),
                hash(hash(7, run.min(31) * 8 + n), a),
                hash(hash(9, m * 8 + n), matched.min(15)),
                hash(hash(11, cand), pattern),
            ];
            if mixer.code(coder, slot, contexts, actual == cand) {
                value = Some(cand);
                break;
            }
            slot += 1;
        }
        let value = value.unwrap_or_else(|| {
            let mut node = 1;
            for k in (0..8).rev() {
                let contexts = [
                    hash(hash(21, node), a),
                    hash(hash(22, node), b),
                    hash(hash(hash(23, node), a), b),
                    hash(24, node),
                    hash(hash(25, node), predicted),
                    hash(hash(hash(26, node), h4), 0),
                    hash(hash(27, node), d),
                ];
                let bit = mixer.code(
                    coder,
                    8 + usize::from(k > 3),
                    contexts,
                    actual >> k & 1 == 1,
                );
                node = node * 2 + u32::from(bit);
            }
            node & 255
        });
        pixels[i] = value as u8;
        matched = if predicted == value { matched + 1 } else { 0 };
        run = if a == value { run + 1 } else { 0 };
        *seen = i as u32 + 1;
    }
    Ok(())
}

/// Codes a plane of indices, `width` per row.
pub(crate) fn encode_indices(width: usize, indices: &[u8]) -> Result<Vec<u8>, Error> {
    let mut encoder = Encoder {
        interval: Interval::FULL,
        out: Vec::new(),
    };
    code_indices(&mut encoder, width, &mut indices.to_vec())?;
    Ok(encoder.finish())
}

/// Decodes `count` indices, `width` per row. Any input decodes to something.
pub(crate) fn decode_indices(bytes: &[u8], width: usize, count: usize) -> Result<Vec<u8>, Error> {
    let mut indices = filled(0, count)?;
    code_indices(&mut Decoder::new(bytes), width, &mut indices)?;
    Ok(indices)
}

/// A palette image (mode 1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlatImage {
    /// Image width.
    pub width: u16,
    /// Image height.
    pub height: u16,
    /// `0` for sRGB, `1` for Display P3.
    pub primaries: u8,
    /// `1..=256` RGBA colours. Alpha is only stored if some entry is not opaque.
    pub palette: Vec<[u8; 4]>,
    /// One palette index per pixel, row-major.
    pub indices: Vec<u8>,
}

impl FlatImage {
    fn check(&self) -> Result<(), Error> {
        let colours = self.palette.len();
        if !(1..=256).contains(&colours) || self.indices.iter().any(|&i| usize::from(i) >= colours)
        {
            return Err(Error::InvalidPalette);
        }
        Ok(())
    }

    /// Encodes the file.
    pub fn encode(&self) -> Result<Vec<u8>, Error> {
        let mut header = Header::flat(self.width, self.height, self.primaries);
        header.validate()?;
        self.check()?;
        if self.indices.len() != header.pixels() {
            return Err(Error::InvalidInput);
        }
        let has_alpha = self.palette.iter().any(|c| c[3] != 255);
        let mut out = alloc::vec![0; HEADER_LEN];
        out.extend((self.palette.len() as u16).to_le_bytes());
        out.push(has_alpha.into());
        for colour in &self.palette {
            out.extend(&colour[..if has_alpha { 4 } else { 3 }]);
        }
        let coded = encode_indices(self.width.into(), &self.indices)?;
        out.extend((coded.len() as u32).to_le_bytes());
        out.extend(coded);
        header.stage_end = [out
            .len()
            .try_into()
            .map_err(|_| Error::InvalidStageOffsets)?; 3];
        out[..HEADER_LEN].copy_from_slice(&header.to_bytes());
        Ok(out)
    }

    /// Decodes a complete mode 1 file.
    pub fn decode(bytes: &[u8]) -> Result<Self, Error> {
        let header = Header::parse(bytes)?;
        if header.mode != Mode::Flat {
            return Err(Error::WrongMode);
        }
        let end = header.stage_end[2] as usize;
        if bytes.len() != end {
            return Err(if bytes.len() < end {
                Error::Truncated
            } else {
                Error::InvalidStageOffsets
            });
        }
        let mut r = Reader::at(bytes, HEADER_LEN);
        let colours = usize::from(r.u16()?);
        let channels = match r.u8()? {
            0 => 3,
            1 => 4,
            _ => return Err(Error::InvalidPalette),
        };
        let palette = r.take(colours * channels)?.chunks_exact(channels);
        let palette = palette
            .map(|c| [c[0], c[1], c[2], c.get(3).copied().unwrap_or(255)])
            .collect();
        let indices = coded_plane(&mut r, &header)?;
        let Header {
            width,
            height,
            primaries,
            ..
        } = header;
        let image = Self {
            width,
            height,
            primaries,
            palette,
            indices,
        };
        image.check()?;
        Ok(image)
    }

    /// Writes the pixels as RGBA8 to `out` (`width * height * 4` bytes).
    pub fn write_rgba(&self, out: &mut [u8]) -> Result<(), Error> {
        self.check()?;
        if out.len() != self.indices.len() * 4 {
            return Err(Error::InvalidInput);
        }
        for (pixel, &i) in out.chunks_exact_mut(4).zip(&self.indices) {
            pixel.copy_from_slice(&self.palette[usize::from(i)]);
        }
        Ok(())
    }
}

/// Reads `coded_len` and an index plane of the image's size that must end the file.
pub(crate) fn coded_plane(r: &mut Reader<'_>, header: &Header) -> Result<Vec<u8>, Error> {
    let len = r.u32()? as usize;
    let coded = r.take(len)?;
    if !r.is_empty() {
        return Err(Error::InvalidStageOffsets);
    }
    decode_indices(coded, header.width.into(), header.pixels())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logistic_tables_match_their_definition() {
        let (stretch, squash) = (stretch_table(), squash_table());
        assert_eq!((stretch.len(), squash.len()), (4096, 2817));
        let mut margin = f64::MAX;
        let mut check = |exact: f64, got: f64| {
            margin = margin.min((exact - exact.floor() - 0.5).abs());
            assert_eq!(got, exact.round());
        };
        for (k, &v) in stretch.iter().enumerate() {
            let p = (k as f64 + 0.5) / 4096.0;
            check(256.0 * (p / (1.0 - p)).ln(), v.into());
            assert_eq!(v, -stretch[4095 - k]);
        }
        for (k, &v) in squash.iter().enumerate() {
            let exact = 65536.0 / (1.0 + (-(k as f64 - 1408.0) / 128.0).exp());
            check(exact, v.into());
            assert_eq!(u32::from(v) + u32::from(squash[2816 - k]), 65536);
        }
        assert_eq!((squash[0], squash[1408], squash[2816]), (1, 32768, 65535));
        assert!(
            margin > 9.8e-5,
            "closest entry is {margin:e} from a boundary"
        );
    }

    fn noise(seed: u32, n: usize, colours: u32) -> Vec<u8> {
        (0..n as u32)
            .map(|i| (hash(hash(seed, i), 5) % colours) as u8)
            .collect()
    }

    #[test]
    fn index_planes_round_trip() {
        for (w, h) in [(1, 1), (1, 9), (9, 1), (2, 2), (3, 5), (67, 53)] {
            for colours in [1, 2, 7, 256] {
                let pixels = noise(w as u32, w * h, colours);
                let coded = encode_indices(w, &pixels).unwrap();
                assert_eq!(
                    decode_indices(&coded, w, w * h).unwrap(),
                    pixels,
                    "{w}x{h}, {colours}"
                );
            }
        }
    }

    /// When the second byte of `x1` is 255, the final carry reaches the first flushed byte. Writing
    /// the two bytes independently would then end the stream below the interval.
    #[test]
    fn the_final_carry_propagates() {
        let mut carries = 0;
        for seed in 0..2000 {
            let pixels = noise(seed, 12, 5);
            let mut encoder = Encoder {
                interval: Interval::FULL,
                out: Vec::new(),
            };
            code_indices(&mut encoder, 4, &mut pixels.clone()).unwrap();
            let x1 = encoder.interval.x1;
            let mut independent = encoder.out.clone();
            independent.extend([(x1 >> 24) as u8, ((x1 >> 16).wrapping_add(1)) as u8]);
            let coded = encoder.finish();
            assert_eq!(
                decode_indices(&coded, 4, 12).unwrap(),
                pixels,
                "seed {seed}"
            );
            if coded != independent {
                assert_eq!(x1 >> 16 & 0xFF, 0xFF);
                assert_ne!(
                    decode_indices(&independent, 4, 12).unwrap(),
                    pixels,
                    "seed {seed}"
                );
                carries += 1;
            }
        }
        assert!(carries > 0, "no seed exercised the carry");
    }
}

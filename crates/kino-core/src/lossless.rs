//! Independent KNL1 decoder. KNP3 has a different header and rANS convention.

use crate::Error;
use crate::bytes::{Reader, filled};
use alloc::vec::Vec;
use core::fmt;

const OPAQUE: u8 = 1;
const GRAY: u8 = 2;
const HIDDEN: u8 = 4;
const EDGE: u8 = 8;
const MAX_SIDE: u16 = 8192;
const MAX_PIXELS: usize = 8_388_608;
const GROUP_PIXELS: usize = 8192;
const CONTEXTS: usize = 4 * 2 * 9 * 9;
const LEVELS: usize = 4096;
const INITIAL: u32 = 1 << 16;

/// A rejected KNL1 file or an allocation failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LosslessError {
    /// An input read or allocation failed.
    Input(Error),
    /// The fixed header is invalid or describes an unsupported size.
    Header,
    /// The file length or checksum does not match.
    Integrity,
    /// Context runs or symbol frequencies are invalid.
    Model,
    /// A group has invalid framing, unused words or an invalid rANS state.
    Group,
}

impl From<Error> for LosslessError {
    fn from(e: Error) -> Self {
        Self::Input(e)
    }
}

impl fmt::Display for LosslessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Input(e) => return e.fmt(f),
            Self::Header => "invalid KNL1 header or dimensions",
            Self::Integrity => "KNL1 length or checksum mismatch",
            Self::Model => "invalid KNL1 entropy model",
            Self::Group => "invalid KNL1 row group",
        })
    }
}

impl core::error::Error for LosslessError {}

/// A decoded KNL1 image with straight (unpremultiplied) sRGB samples.
#[derive(Debug)]
pub struct LosslessImage {
    /// Image width in pixels.
    pub width: u16,
    /// Image height in pixels.
    pub height: u16,
    /// Row-major RGBA8. Transparent pixels are black unless hidden colours were stored.
    pub rgba: Vec<u8>,
}

impl LosslessImage {
    /// Upper bound for a complete KNL1 file, including the header.
    pub const MAX_FILE_SIZE: usize = 8192 + 16 * MAX_PIXELS;

    /// Decode exactly one complete KNL1 image. Both sides are limited to 8192
    /// and the pixel count to 8,388,608. This entry point never accepts KNP3.
    pub fn decode(bytes: &[u8]) -> Result<Self, LosslessError> {
        let mut input = Reader::at(bytes, 0);
        if input.take(4)? != b"KNL1" {
            return Err(LosslessError::Header);
        }
        let width = input.u16()?;
        let height = input.u16()?;
        let flags = input.u8()?;
        let count = input.u8()? as usize;
        let header = input.u16()? as usize;
        let total = input.u32()? as usize;
        let checksum = input.u32()?;
        if !(1..=MAX_SIDE).contains(&width)
            || !(1..=MAX_SIDE).contains(&height)
            || flags >= 64
            || !(1..=32).contains(&count)
            || !(21..=4096).contains(&header)
        {
            return Err(LosslessError::Header);
        }
        let w = width as usize;
        let pixels = w * height as usize;
        if pixels > MAX_PIXELS || !(header + 8..=8192 + 16 * pixels).contains(&total) {
            return Err(LosslessError::Header);
        }
        if total != bytes.len() || checksum != adler32(bytes) {
            return Err(LosslessError::Integrity);
        }
        let model = Model::parse(input.take(header - 20)?, count)?;

        // Two rows with permanent border samples. Opaque also fixes the virtual
        // alpha neighbours to 255. Gray fixes both chroma differences to zero.
        let alpha = if flags & OPAQUE != 0 { 255 } else { 0 };
        let bias = if flags & GRAY != 0 { 128 } else { 0 };
        let init = Sample {
            value: [alpha, 0, bias, bias],
            bits: [0; 4],
        };
        let mut prev = filled(init, w + 2)?;
        let mut row = filled(init, w + 2)?;
        let mut rgba = filled(0u8, pixels * 4)?;
        let rows_per_group = GROUP_PIXELS / w;
        for group in rgba.chunks_mut(4 * w * rows_per_group) {
            let size = input.u32()? as usize;
            if size < 8 || size % 2 != 0 {
                return Err(LosslessError::Group);
            }
            let mut words = Reader::at(input.take(size - 4)?, 0);
            let state = words.u32()?;
            if state < INITIAL {
                return Err(LosslessError::Group);
            }
            let mut stream = Stream {
                model: &model,
                state,
                words,
            };
            for out in group.chunks_exact_mut(4 * w) {
                decode_row(&mut stream, flags, &prev, &mut row, out)?;
                core::mem::swap(&mut row, &mut prev);
            }
            if stream.state != INITIAL || !stream.words.is_empty() {
                return Err(LosslessError::Group);
            }
        }
        if !input.is_empty() {
            return Err(LosslessError::Group);
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }
}

// Exclude the four-byte checksum field. Reducing every 4096 bytes keeps
// 65520 + 4096*65520 + 255*4096*4097/2 below u32::MAX.
fn adler32(bytes: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for part in [&bytes[..16], &bytes[20..]] {
        for block in part.chunks(4096) {
            for &byte in block {
                a += u32::from(byte);
                b += a;
            }
            a %= 65521;
            b %= 65521;
        }
    }
    (b << 16) | a
}

#[derive(Clone, Copy, Default)]
struct Slot {
    token: u8,
    frequency: u16,
    rank: u16,
}

struct Model {
    contexts: [u8; CONTEXTS],
    slots: Vec<Slot>,
}

impl Model {
    fn parse(bytes: &[u8], count: usize) -> Result<Self, LosslessError> {
        let mut input = Reader::at(bytes, 0);
        let mut contexts = [0; CONTEXTS];
        let mut pos = 0;
        while pos < CONTEXTS {
            let run = input.u8()?;
            let next = pos + 1 + (run >> 5) as usize;
            let index = run & 31;
            if next > CONTEXTS || index as usize >= count {
                return Err(LosslessError::Model);
            }
            contexts[pos..next].fill(index);
            pos = next;
        }
        let mut slots = filled(Slot::default(), count * LEVELS)?;
        for table in slots.chunks_exact_mut(LEVELS) {
            let mut mask = input.u32()?;
            if mask == 0 || mask >= 1 << 28 {
                return Err(LosslessError::Model);
            }
            let mut start = 0;
            while mask != 0 {
                let token = mask.trailing_zeros() as u8;
                mask &= mask - 1;
                // The last occupied token receives the entire remaining mass.
                let frequency = if mask == 0 {
                    LEVELS - start
                } else {
                    let byte = input.u8()?;
                    let mut n = 1 + (byte & 127) as usize;
                    if byte >= 128 {
                        let high = input.u8()?;
                        if high == 0 {
                            return Err(LosslessError::Model);
                        }
                        n += 128 * high as usize;
                    }
                    if start + n >= LEVELS {
                        return Err(LosslessError::Model);
                    }
                    n
                };
                for rank in 0..frequency {
                    table[start + rank] = Slot {
                        token,
                        frequency: frequency as u16,
                        rank: rank as u16,
                    };
                }
                start += frequency;
            }
        }
        if !input.is_empty() {
            return Err(LosslessError::Model);
        }
        Ok(Self { contexts, slots })
    }
}

struct Stream<'a> {
    model: &'a Model,
    state: u32,
    words: Reader<'a>,
}

impl Stream<'_> {
    fn normalize(&mut self) -> Result<(), LosslessError> {
        if self.state < INITIAL {
            self.state = (self.state << 16) | u32::from(self.words.u16()?);
        }
        Ok(())
    }

    fn residual(&mut self, ctx: usize) -> Result<u8, LosslessError> {
        let table = self.model.contexts[ctx] as usize;
        let slot = self.model.slots[table * LEVELS + (self.state as usize % LEVELS)];
        // frequency <= 4096 and rank < frequency, so the result fits u32.
        self.state = (self.state >> 12) * u32::from(slot.frequency) + u32::from(slot.rank);
        self.normalize()?;
        if slot.token < 8 {
            return Ok(slot.token);
        }
        let n = (slot.token >> 2) - 1;
        let base = (4 + (slot.token & 3)) << n;
        let low = (self.state as u8) & ((1 << n) - 1);
        self.state >>= n;
        self.normalize()?;
        Ok(base | low)
    }
}

#[derive(Clone, Copy)]
struct Sample {
    value: [u8; 4],
    bits: [u8; 4],
}

fn bit_length(v: u8) -> u8 {
    (u8::BITS - v.leading_zeros()) as u8
}

fn decode_row(
    stream: &mut Stream<'_>,
    flags: u8,
    prev: &[Sample],
    row: &mut [Sample],
    rgba: &mut [u8],
) -> Result<(), LosslessError> {
    let skip_hidden = flags & HIDDEN == 0;
    let planes = if flags & GRAY != 0 { 2 } else { 4 };
    for ch in (flags & OPAQUE) as usize..planes {
        for x in 1..row.len() - 1 {
            let alpha = row[x].value[0];
            if ch != 0 && skip_hidden && alpha == 0 {
                row[x].value[ch] = 0;
                row[x].bits[ch] = 0;
                continue;
            }
            let (mut l, mut t, mut nw) =
                (row[x - 1].value[ch], prev[x].value[ch], prev[x - 1].value[ch]);
            if ch != 0 && skip_hidden {
                if row[x - 1].value[0] == 0 {
                    l = if prev[x].value[0] != 0 {
                        t
                    } else if prev[x + 1].value[0] != 0 {
                        prev[x + 1].value[ch]
                    } else {
                        128
                    };
                }
                if prev[x].value[0] == 0 {
                    t = l;
                }
                if prev[x - 1].value[0] == 0 {
                    nw = t;
                }
            }
            let low = l.min(t);
            let high = l.max(t);
            let pred = if ch == 0 && flags & EDGE != 0 {
                if l.abs_diff(nw) > t.abs_diff(nw) {
                    l
                } else {
                    t
                }
            } else {
                // Clamp l + t - nw between its two axial neighbours.
                low + (high - nw.clamp(low, high))
            };
            let spread = high.max(nw) - low.min(nw);
            let kind = if ch == 0 {
                pred != 0 && pred != 255
            } else {
                alpha < 255
            };
            let prior = row[x - 1].bits[ch].max(prev[x].bits[ch]);
            let ctx =
                ((2 * ch + kind as usize) * 9 + bit_length(spread) as usize) * 9 + prior as usize;
            let z = stream.residual(ctx)?;
            let delta = (z >> 1) ^ (z & 1).wrapping_neg();
            row[x].bits[ch] = bit_length(z);
            row[x].value[ch] = pred.wrapping_add(delta);
        }
    }
    for (out, sample) in rgba.chunks_exact_mut(4).zip(&row[1..]) {
        let [alpha, base, red, blue] = sample.value;
        if skip_hidden && alpha == 0 {
            continue;
        }
        let (r, b) = (i32::from(red) - 128, i32::from(blue) - 128);
        let pivot = flags >> 4;
        let y = if pivot == 3 {
            (77 * r + 29 * b + 128) >> 8
        } else {
            0
        };
        let g = i32::from(base) - y;
        let (r, g, b) = ((g + r) as u8, g as u8, (g + b) as u8);
        out.copy_from_slice(&match pivot {
            1 => [g, r, b, alpha],
            2 => [r, b, g, alpha],
            _ => [r, g, b, alpha],
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    // A hand-built 1x1 opaque gray image. All 648 contexts select the sole
    // table, which assigns all probability to token 27. The state carries
    // five more bits (all ones), giving residual 255, unfolded to -128.
    fn example() -> Vec<u8> {
        let mut data = b"KNL1\x01\0\x01\0\x03\x01\x69\0\x71\0\0\0".to_vec();
        data.extend(0x79a6_4926u32.to_le_bytes());
        data.extend([0xe0; 81]);
        data.extend((1u32 << 27).to_le_bytes());
        data.extend(8u32.to_le_bytes());
        data.extend(((INITIAL << 5) | 31).to_le_bytes());
        data
    }

    fn seal(data: &mut [u8]) {
        let len = data.len() as u32;
        data[12..16].copy_from_slice(&len.to_le_bytes());
        let sum = adler32(data);
        data[16..20].copy_from_slice(&sum.to_le_bytes());
    }

    #[test]
    fn known_color_and_framing() {
        let mut data = example();
        let image = LosslessImage::decode(&data).unwrap();
        assert_eq!((image.width, image.height), (1, 1));
        assert_eq!(image.rgba, [128, 128, 128, 255]);
        assert_eq!(crate::decode(&data), Err(Error::BadMagic));
        for n in 0..data.len() {
            assert!(LosslessImage::decode(&data[..n]).is_err());
        }
        // This would be another valid shade if the checksum were ignored.
        data[109] ^= 1;
        assert_eq!(
            LosslessImage::decode(&data).unwrap_err(),
            LosslessError::Integrity
        );
        data[109] ^= 1;
        data.extend([0, 0]);
        seal(&mut data);
        assert_eq!(LosslessImage::decode(&data).unwrap_err(), LosslessError::Group);
        data[105] = 10;
        seal(&mut data);
        assert_eq!(LosslessImage::decode(&data).unwrap_err(), LosslessError::Group);
    }

    #[test]
    fn prediction_carries_across_independent_groups() {
        // A 4097-pixel row leaves no room in the group for another row.
        // Token 2 adds one to the prediction without consuming any extra bits.
        let mut data = example();
        data[4..8].copy_from_slice(&[1, 16, 2, 0]);
        data[101..105].copy_from_slice(&(1u32 << 2).to_le_bytes());
        data[109..113].copy_from_slice(&INITIAL.to_le_bytes());
        data.extend_from_within(105..113);
        seal(&mut data);
        let image = LosslessImage::decode(&data).unwrap();
        let mut rows = image.rgba.chunks_exact(4097 * 4);
        assert_eq!(&rows.next().unwrap()[..4], &[1, 1, 1, 255]);
        assert_eq!(&rows.next().unwrap()[..4], &[2, 2, 2, 255]);

        data[117] = 1; // The second rANS state no longer terminates at 65536.
        seal(&mut data);
        assert_eq!(LosslessImage::decode(&data).unwrap_err(), LosslessError::Group);
    }

    #[test]
    fn reject_invalid_header_and_ans_state_even_with_valid_checksum() {
        for (i, v) in [
            (0, 0),
            (4, 0),
            (7, 33),
            (8, 64),
            (9, 0),
            (9, 33),
            (10, 20),
            (20, 0xe1),
            (104, 0),
            (104, 16),
            (105, 7),
            (105, 9),
            (111, 0),
            (111, 33),
        ] {
            let mut data = example();
            data[i] = v;
            seal(&mut data);
            assert!(LosslessImage::decode(&data).is_err(), "byte {i} -> {v}");
        }
        let mut data = example();
        data[4..8].copy_from_slice(&[0, 32, 1, 4]); // 8192 x 1025
        seal(&mut data);
        assert_eq!(
            LosslessImage::decode(&data).unwrap_err(),
            LosslessError::Header
        );
    }

    #[test]
    fn reject_noncanonical_or_overfull_frequency_and_extra_table_bytes() {
        // Tokens 0 and 1 are present. One frequency is explicit.
        let mut data = vec![0xe0; 81];
        data.extend([3, 0, 0, 0]);
        for bad in [&[128, 0][..], &[255, 31], &[128, 32], &[0, 0]] {
            let mut model = data.clone();
            model.extend(bad);
            assert!(matches!(Model::parse(&model, 1), Err(LosslessError::Model)));
        }
        data.extend([254, 31]); // 4095 + an implicit 1
        assert!(Model::parse(&data, 1).is_ok());
    }
}

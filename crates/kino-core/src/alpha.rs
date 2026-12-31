//! §8.2: the palette-coded alpha plane of mode 2 and its interval-clamped smoothing.

use crate::bytes::{Reader, filled};
use crate::flat::{coded_plane, encode_indices};
use crate::synth::to_u8;
use crate::{Error, Header, Mode};
use alloc::vec::Vec;

/// A quantized alpha plane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlphaPlane {
    /// `2..=255` strictly ascending alpha values.
    pub levels: Vec<u8>,
    /// Smoothing passes the decoder runs over soft regions.
    pub smooth_iters: u8,
    /// One index into `levels` per pixel, row-major.
    pub indices: Vec<u8>,
}

impl AlphaPlane {
    fn check(&self) -> Result<(), Error> {
        let count = self.levels.len();
        let ascending = self.levels.windows(2).all(|w| w[0] < w[1]);
        let known = |&i: &u8| usize::from(i) < count;
        if !(2..=255).contains(&count) || !ascending || !self.indices.iter().all(known) {
            return Err(Error::InvalidAlphaLevels);
        }
        Ok(())
    }

    /// Reads the plane that follows stage 3 of a complete mode 2 file.
    pub fn decode(bytes: &[u8]) -> Result<Self, Error> {
        let header = Header::parse(bytes)?;
        if header.mode != Mode::NeuralAlpha {
            return Err(Error::WrongMode);
        }
        let mut r = Reader::at(bytes, header.stage_end[2] as usize);
        let (count, smooth_iters) = (r.u8()?, r.u8()?);
        let levels = r.take(count.into())?.to_vec();
        let plane = Self {
            levels,
            smooth_iters,
            indices: coded_plane(&mut r, &header)?,
        };
        plane.check()?;
        Ok(plane)
    }

    /// Turns a neural file (mode 0, or mode 2 whose alpha is replaced) into a mode 2 file.
    pub fn attach(&self, neural: &[u8]) -> Result<Vec<u8>, Error> {
        let mut header = Header::parse(neural)?;
        if header.mode == Mode::Flat {
            return Err(Error::WrongMode);
        }
        self.check()?;
        if self.indices.len() != header.pixels() {
            return Err(Error::InvalidInput);
        }
        header.mode = Mode::NeuralAlpha;
        let colour = neural
            .get(..header.stage_end[2] as usize)
            .ok_or(Error::Truncated)?;
        let mut out = colour.to_vec();
        out[..header.to_bytes().len()].copy_from_slice(&header.to_bytes());
        out.extend([self.levels.len() as u8, self.smooth_iters]);
        out.extend(&self.levels);
        let coded = encode_indices(header.width.into(), &self.indices)?;
        out.extend((coded.len() as u32).to_le_bytes());
        out.extend(coded);
        Ok(out)
    }

    /// The final 8-bit alpha values for rows of `width` pixels.
    pub fn render(&self, width: usize) -> Result<Vec<u8>, Error> {
        self.check()?;
        if width == 0 || self.indices.len() % width != 0 {
            return Err(Error::InvalidInput);
        }
        let level = |i: u8| f32::from(self.levels[usize::from(i)]);
        let mut now = filled(0.0, self.indices.len())?;
        for (a, &i) in now.iter_mut().zip(&self.indices) {
            *a = level(i);
        }
        if self.smooth_iters > 0 {
            self.smooth(width, &mut now)?;
        }
        Ok(now.iter().map(|a| to_u8(a.clamp(0.0, 255.0))).collect())
    }

    /// Repeatedly averages soft pixels over their 3x3 neighbourhood, keeping each inside the
    /// interval of values that quantize to its level. Every pass reads only the previous one.
    fn smooth(&self, width: usize, now: &mut Vec<f32>) -> Result<(), Error> {
        let height = self.indices.len() / width;
        let near = |i: usize, n: usize| [i.saturating_sub(1), i, (i + 1).min(n - 1)];
        let middle = |k: usize| 0.5 * (f32::from(self.levels[k]) + f32::from(self.levels[k + 1]));

        // Soft pixels: strictly between the outer levels, with neighbours at most one level apart.
        let mut soft: Vec<(u32, u32)> = Vec::new();
        for y in 0..height {
            let rows = near(y, height).map(|y| &self.indices[y * width..][..width]);
            for x in 0..width {
                let i = rows[1][x];
                if i == 0 || usize::from(i) + 1 == self.levels.len() {
                    continue;
                }
                let around = || {
                    near(x, width)
                        .into_iter()
                        .flat_map(|x| rows.map(|row| row[x]))
                };
                let (low, high) = around().fold((i, i), |(l, h), v| (l.min(v), h.max(v)));
                if high - low <= 1 {
                    soft.push((x as u32, y as u32));
                }
            }
        }

        let mut next = now.clone();
        for _ in 0..self.smooth_iters {
            for &(x, y) in &soft {
                let (x, y) = (x as usize, y as usize);
                let columns = near(x, width);
                let sum = near(y, height)
                    .map(|y| &now[y * width..][..width])
                    .iter()
                    .flat_map(|row| columns.map(|x| row[x]))
                    .fold(0.0, |sum, a| sum + a);
                let k = usize::from(self.indices[y * width + x]);
                next[y * width + x] = (sum / 9.0).max(middle(k - 1)).min(middle(k));
            }
            core::mem::swap(now, &mut next);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hard_edges_and_flat_regions_are_exact() {
        // Steps of more than one level, around a uniform half-transparent block.
        let indices: Vec<u8> = (0..16 * 8)
            .map(|i| [0, 0, 4, 4, 2, 2, 2, 2][i % 16 / 2])
            .collect();
        let levels = alloc::vec![0, 64, 128, 192, 255];
        let plane = AlphaPlane {
            levels,
            smooth_iters: 120,
            indices,
        };
        let alpha = plane.render(16).unwrap();
        for (a, &i) in alpha.iter().zip(&plane.indices) {
            assert_eq!(*a, plane.levels[usize::from(i)]);
        }
    }

    #[test]
    fn ramps_are_smoothed_within_their_intervals() {
        let levels: Vec<u8> = (0..=17).map(|k| k * 15).collect();
        let truth: Vec<f32> = (0..200).map(|x| x as f32 * 255.0 / 199.0).collect();
        let nearest = |v: f32| ((v + 7.5) / 15.0) as u8;
        let row: Vec<u8> = truth.iter().map(|&v| nearest(v)).collect();
        let plane = |smooth_iters| AlphaPlane {
            levels: levels.clone(),
            smooth_iters,
            indices: row.repeat(9),
        };
        let error = |alpha: &[u8]| {
            alpha
                .iter()
                .zip(&truth)
                .map(|(&a, t)| (f32::from(a) - t).abs())
                .sum::<f32>()
        };
        let (hard, smooth) = (
            plane(0).render(200).unwrap(),
            plane(120).render(200).unwrap(),
        );
        assert!(error(&smooth[800..1000]) < 0.4 * error(&hard[800..1000]));
        for (&a, &h) in smooth.iter().zip(&hard) {
            assert!((i16::from(a) - i16::from(h)).abs() <= 8);
        }
    }
}

//! RGBA8 images and their PNG form.

use crate::Failure;
use png::{ColorType, SrgbRenderingIntent, Transformations, chunk};
use std::io::Cursor;

/// `cICP` code point of the Display P3 primaries (H.273: P3 with a D65 white point).
const P3: u8 = 12;

/// A straight-alpha RGBA8 image.
pub(crate) struct Pixels {
    pub(crate) width: u16,
    pub(crate) height: u16,
    /// `0` for sRGB, `1` for Display P3.
    pub(crate) primaries: u8,
    pub(crate) rgba: Vec<u8>,
}

impl Pixels {
    /// Decodes any still PNG. 16-bit samples keep their high byte.
    pub(crate) fn from_png(path: &str, bytes: &[u8]) -> Result<Self, Failure> {
        let fail = |e: &dyn std::fmt::Display| format!("{path}: {e}");
        let mut decoder = png::Decoder::new(Cursor::new(bytes));
        decoder
            .set_transformations(Transformations::normalize_to_color8() | Transformations::ALPHA);
        let mut reader = decoder.read_info().map_err(|e| fail(&e))?;
        let info = reader.info();
        let dimension = |v: u32| {
            u16::try_from(v)
                .ok()
                .filter(|&v| v <= kino_core::MAX_DIMENSION)
        };
        let (Some(width), Some(height)) = (dimension(info.width), dimension(info.height)) else {
            return Err(fail(&"the image is larger than 16384 pixels").into());
        };
        let tagged = info
            .coding_independent_code_points
            .map(|c| c.color_primaries == P3);
        let named = info.icc_profile.as_deref().map(names_display_p3);
        let primaries = tagged.or(named).unwrap_or(false).into();

        let mut data = vec![
            0;
            reader
                .output_buffer_size()
                .ok_or_else(|| fail(&"too large"))?
        ];
        let frame = reader.next_frame(&mut data).map_err(|e| fail(&e))?;
        data.truncate(frame.buffer_size());
        let rgba = match frame.color_type {
            ColorType::Rgba => data,
            ColorType::GrayscaleAlpha => data
                .chunks_exact(2)
                .flat_map(|c| [c[0], c[0], c[0], c[1]])
                .collect(),
            other => return Err(fail(&format!("unexpected colour type {other:?}")).into()),
        };
        Ok(Self {
            width,
            height,
            primaries,
            rgba,
        })
    }

    /// Encodes a PNG tagged with the image's colour space.
    pub(crate) fn to_png(&self) -> Result<Vec<u8>, Failure> {
        let mut out = Vec::new();
        let mut encoder = png::Encoder::new(&mut out, self.width.into(), self.height.into());
        encoder.set_color(ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        if self.primaries == 0 {
            encoder.set_source_srgb(SrgbRenderingIntent::Perceptual);
        }
        let mut writer = encoder.write_header()?;
        if self.primaries == 1 {
            // P3 primaries, sRGB transfer, RGB, full range.
            writer.write_chunk(chunk::cICP, &[P3, 13, 0, 1])?;
        }
        writer.write_image_data(&self.rgba)?;
        writer.finish()?;
        Ok(out)
    }

    pub(crate) fn colors(&self) -> Vec<[u8; 4]> {
        self.rgba
            .chunks_exact(4)
            .map(|c| [c[0], c[1], c[2], c[3]])
            .collect()
    }
}

/// Whether an ICC profile describes itself as Display P3, in ASCII or UTF-16.
fn names_display_p3(profile: &[u8]) -> bool {
    let name = b"Display P3";
    let wide: Vec<u8> = name.iter().flat_map(|&b| [0, b]).collect();
    let contains = |needle: &[u8]| profile.windows(needle.len()).any(|w| w == needle);
    contains(name) || contains(&wide)
}

/// Colour as it appears over black, so that the hidden colour of clear pixels does not count.
pub(crate) fn premultiplied(rgba: &[u8]) -> Vec<u8> {
    let over_black = |c: &[u8]| {
        let scale = |v: u8| ((u32::from(v) * u32::from(c[3]) + 127) / 255) as u8;
        [scale(c[0]), scale(c[1]), scale(c[2]), c[3]]
    };
    rgba.chunks_exact(4).flat_map(over_black).collect()
}

/// Difference between two equally long byte sequences.
pub(crate) struct ByteError {
    pub(crate) max: u8,
    mean_square: f64,
}

impl ByteError {
    /// PSNR in decibels as a JSON number, or `null` if there is no error.
    pub(crate) fn psnr(&self) -> String {
        if self.max == 0 {
            return "null".into();
        }
        format!("{:.2}", 10.0 * (255.0 * 255.0 / self.mean_square).log10())
    }
}

pub(crate) fn error(a: &[u8], b: &[u8]) -> ByteError {
    let differences = || a.iter().zip(b).map(|(a, b)| a.abs_diff(*b));
    let squares: f64 = differences().map(|d| f64::from(d).powi(2)).sum();
    ByteError {
        max: differences().max().unwrap_or(0),
        mean_square: squares / a.len() as f64,
    }
}

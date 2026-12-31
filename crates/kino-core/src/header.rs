//! §2 and §3: the fixed header and the pyramid geometry it implies.

use crate::Error;
use crate::bytes::Reader;

/// Length of the fixed header in bytes.
pub const HEADER_LEN: usize = 32;
/// Largest width and height the format allows.
pub const MAX_DIMENSION: u16 = 16384;

/// Bits of [`Header::flags`].
pub mod flags {
    /// The weights include the quarter-resolution preview head (`r4`, `r4b`).
    pub const HAS_PREVIEW_HEAD: u8 = 0x01;
    /// Triangular R2 dither is applied before 8-bit quantization.
    pub const DITHER: u8 = 0x02;
    /// The full-resolution stage is gated by the bilinear features.
    pub const FULL_CROSS_GATE: u8 = 0x10;
    /// The half-resolution stage does not read the upsampled linear pyramid.
    pub const HALF_OWN_ONLY: u8 = 0x20;
    pub(crate) const RESERVED: u8 = 0xCC;
}

/// What a file contains.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    /// Opaque neural image.
    Neural = 0,
    /// Lossless palette image.
    Flat = 1,
    /// Neural colour with a palette-coded alpha plane.
    NeuralAlpha = 2,
}

/// The fixed 32-byte header (§2.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    /// What the file contains.
    pub mode: Mode,
    /// Bit field, see [`flags`].
    pub flags: u8,
    /// Pyramid scales `S`: `3..=8`, or `0` for [`Mode::Flat`].
    pub scales: u8,
    /// Image width in pixels.
    pub width: u16,
    /// Image height in pixels.
    pub height: u16,
    /// Quarter-resolution stage width; `0` disables the stage.
    pub q_ch: u8,
    /// Half-resolution stage width.
    pub h_ch: u8,
    /// Full-resolution stage width.
    pub f_ch: u8,
    /// Packed ARM hidden widths, see [`Header::arm_hidden`].
    pub arm_h: u8,
    /// Skewed-tile width of the `LL` plane.
    pub tile_w: u16,
    /// `0` for sRGB, `1` for Display P3.
    pub primaries: u8,
    /// Byte offsets at which stages 1, 2 and 3 end.
    pub stage_end: [u32; 3],
}

impl Header {
    /// The `U2+` profile: no quarter-resolution stage, 16 full-resolution channels.
    pub const fn u2_plus(width: u16, height: u16, scales: u8) -> Self {
        Self {
            mode: Mode::Neural,
            flags: flags::DITHER,
            scales,
            width,
            height,
            q_ch: 0,
            h_ch: 24,
            f_ch: 16,
            arm_h: 0x24,
            tile_w: 128,
            primaries: 0,
            stage_end: [0; 3],
        }
    }

    /// The `U3+` profile: a quarter-resolution stage and a gated full-resolution stage.
    pub const fn u3_plus(width: u16, height: u16, scales: u8) -> Self {
        Self {
            flags: flags::DITHER | flags::FULL_CROSS_GATE,
            q_ch: 24,
            f_ch: 12,
            tile_w: 400,
            ..Self::u2_plus(width, height, scales)
        }
    }

    /// The `U3+ Max` profile: `U3+` with 16 full-resolution channels.
    pub const fn u3_max(width: u16, height: u16, scales: u8) -> Self {
        Self {
            f_ch: 16,
            ..Self::u3_plus(width, height, scales)
        }
    }

    pub(crate) const fn flat(width: u16, height: u16, primaries: u8) -> Self {
        Self {
            mode: Mode::Flat,
            flags: 0,
            scales: 0,
            q_ch: 0,
            h_ch: 0,
            f_ch: 0,
            arm_h: 0,
            tile_w: 0,
            primaries,
            ..Self::u2_plus(width, height, 0)
        }
    }

    /// Parses and validates the header at the start of `bytes`.
    ///
    /// Only the header itself is needed, so this also works on the first bytes of a stream.
    pub fn parse(bytes: &[u8]) -> Result<Self, Error> {
        let mut r = Reader::at(bytes, 0);
        if r.take(4)? != b"KNP3" {
            return Err(Error::BadMagic);
        }
        if r.u8()? != 1 {
            return Err(Error::UnsupportedVersion);
        }
        let header = Self {
            mode: match r.u8()? {
                0 => Mode::Neural,
                1 => Mode::Flat,
                2 => Mode::NeuralAlpha,
                _ => return Err(Error::InvalidMode),
            },
            flags: r.u8()?,
            scales: r.u8()?,
            width: r.u16()?,
            height: r.u16()?,
            q_ch: r.u8()?,
            h_ch: r.u8()?,
            f_ch: r.u8()?,
            arm_h: r.u8()?,
            tile_w: r.u16()?,
            primaries: r.u8()?,
            stage_end: {
                if r.u8()? != 0 {
                    return Err(Error::ReservedBits);
                }
                [r.u32()?, r.u32()?, r.u32()?]
            },
        };
        header.validate()?;
        let [a, b, c] = header.stage_end;
        let ordered = HEADER_LEN as u32 <= a && a <= b && b <= c;
        if !ordered || (header.mode == Mode::Flat && a != c) {
            return Err(Error::InvalidStageOffsets);
        }
        Ok(header)
    }

    /// Checks every field except the stage offsets, which only exist once a file is assembled.
    pub fn validate(&self) -> Result<(), Error> {
        if self.flags & flags::RESERVED != 0 {
            return Err(Error::ReservedBits);
        }
        let valid = 1..=MAX_DIMENSION;
        if !valid.contains(&self.width) || !valid.contains(&self.height) {
            return Err(Error::InvalidDimensions);
        }
        if self.primaries > 1 {
            return Err(Error::InvalidPrimaries);
        }
        if self.mode == Mode::Flat {
            // The stage widths mean nothing here; encoders write zeros and decoders ignore them.
            return if self.scales == 0 {
                Ok(())
            } else {
                Err(Error::InvalidScales)
            };
        }
        if !(3..=8).contains(&self.scales) {
            return Err(Error::InvalidScales);
        }
        let widths = matches!(self.q_ch, 0 | 16 | 24)
            && matches!(self.h_ch, 16 | 24 | 32)
            && matches!(self.f_ch, 12 | 16 | 24);
        if !widths || self.arm_hidden().contains(&0) {
            return Err(Error::InvalidChannels);
        }
        if self.tile_w == 0 {
            return Err(Error::InvalidTileWidth);
        }
        Ok(())
    }

    /// Serializes the header.
    pub fn to_bytes(&self) -> [u8; HEADER_LEN] {
        let mut b = [0; HEADER_LEN];
        b[..4].copy_from_slice(b"KNP3");
        b[4] = 1;
        b[5] = self.mode as u8;
        b[6] = self.flags;
        b[7] = self.scales;
        b[8..10].copy_from_slice(&self.width.to_le_bytes());
        b[10..12].copy_from_slice(&self.height.to_le_bytes());
        b[12] = self.q_ch;
        b[13] = self.h_ch;
        b[14] = self.f_ch;
        b[15] = self.arm_h;
        b[16..18].copy_from_slice(&self.tile_w.to_le_bytes());
        b[18] = self.primaries;
        for (field, end) in b[20..].chunks_exact_mut(4).zip(self.stage_end) {
            field.copy_from_slice(&end.to_le_bytes());
        }
        b
    }

    /// Whether `flag` (one of [`flags`]) is set.
    pub const fn has(&self, flag: u8) -> bool {
        self.flags & flag != 0
    }

    /// Hidden widths of the causal and the detail ARM.
    pub const fn arm_hidden(&self) -> [usize; 2] {
        [
            (self.arm_h & 0x0F) as usize * 4,
            (self.arm_h >> 4) as usize * 4,
        ]
    }

    /// Number of pixels.
    pub const fn pixels(&self) -> usize {
        self.width as usize * self.height as usize
    }

    /// The pyramid geometry of a neural image. The header must be valid and not [`Mode::Flat`].
    pub fn geometry(&self) -> Geometry {
        Geometry::new(self.width.into(), self.height.into(), self.scales.into())
    }
}

/// Dimensions of the latent pyramid (§3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    scales: usize,
    dims: [(usize, usize); 8],
}

impl Geometry {
    fn new(width: usize, height: usize, scales: usize) -> Self {
        let mut dims = [(width, height); 8];
        for s in 1..8 {
            let (w, h) = dims[s - 1];
            dims[s] = (w.div_ceil(2), h.div_ceil(2));
        }
        Self { scales, dims }
    }

    /// Number of pyramid scales `S`.
    pub const fn scales(&self) -> usize {
        self.scales
    }

    /// Number of latent planes `P = S + 2`.
    pub const fn planes(&self) -> usize {
        self.scales + 2
    }

    /// Width and height at scale `s`, where scale 0 is the image.
    pub const fn dims(&self, s: usize) -> (usize, usize) {
        self.dims[s]
    }

    /// Scale of plane `p`: 1 for `D1, D2, D3, LL`, then 2, 3, ... for the coarse planes.
    pub const fn scale_of(&self, p: usize) -> usize {
        if p < 4 { 1 } else { p - 2 }
    }

    /// Width and height of plane `p`.
    pub const fn plane_dims(&self, p: usize) -> (usize, usize) {
        self.dims[self.scale_of(p)]
    }

    /// The stage (1, 2 or 3) that carries plane `p`.
    pub const fn stage_of(&self, p: usize) -> u8 {
        match p {
            0..=2 => 3,
            3 => 2,
            _ => 1,
        }
    }

    /// Planes coded in `stage` (1, 2 or 3) in decoding order.
    pub fn stage_planes(&self, stage: u8) -> core::iter::Rev<core::ops::Range<usize>> {
        match stage {
            1 => 4..self.planes(),
            2 => 3..4,
            _ => 0..3,
        }
        .rev()
    }
}

/// `NORM[s]` (§3): the factor a latent at scale `s` is multiplied by.
pub(crate) fn norm(s: usize) -> f32 {
    1.0 / (1u32 << s.min(4)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_round_trips_and_rejects_bad_fields() {
        let mut h = Header::u3_max(801, 1203, 8);
        h.stage_end = [100, 200, 300];
        let bytes = h.to_bytes();
        assert_eq!(Header::parse(&bytes), Ok(h));
        assert_eq!(&bytes[..8], b"KNP3\x01\x00\x12\x08");

        let with = |at: usize, value: u8| {
            let mut b = bytes;
            b[at] = value;
            Header::parse(&b)
        };
        assert_eq!(with(0, b'k'), Err(Error::BadMagic));
        assert_eq!(with(4, 2), Err(Error::UnsupportedVersion));
        assert_eq!(with(5, 3), Err(Error::InvalidMode));
        for bit in [0x04, 0x08, 0x40, 0x80] {
            assert_eq!(with(6, bit), Err(Error::ReservedBits));
        }
        assert_eq!(with(7, 2), Err(Error::InvalidScales));
        assert_eq!(with(7, 9), Err(Error::InvalidScales));
        assert_eq!(with(9, 0x40), Err(Error::InvalidDimensions));
        assert_eq!(with(12, 20), Err(Error::InvalidChannels));
        assert_eq!(with(14, 0), Err(Error::InvalidChannels));
        assert_eq!(with(15, 0x20), Err(Error::InvalidChannels));
        assert_eq!(with(18, 2), Err(Error::InvalidPrimaries));
        assert_eq!(with(19, 1), Err(Error::ReservedBits));
        assert_eq!(with(20, 31), Err(Error::InvalidStageOffsets));
        assert_eq!(with(24, 99), Err(Error::InvalidStageOffsets));
        for n in 0..HEADER_LEN {
            assert_eq!(Header::parse(&bytes[..n]), Err(Error::Truncated));
        }
    }

    #[test]
    fn geometry_follows_the_ceiling_rule() {
        let g = Header::u2_plus(67, 53, 6).geometry();
        assert_eq!(
            (0..6).map(|s| g.dims(s)).collect::<alloc::vec::Vec<_>>(),
            [(67, 53), (34, 27), (17, 14), (9, 7), (5, 4), (3, 2)]
        );
        assert_eq!(g.planes(), 8);
        assert_eq!(
            (0..8)
                .map(|p| g.scale_of(p))
                .collect::<alloc::vec::Vec<_>>(),
            [1, 1, 1, 1, 2, 3, 4, 5]
        );
        assert!(g.stage_planes(1).eq([7, 6, 5, 4]));
        assert!(g.stage_planes(3).eq([2, 1, 0]));
        assert!((1..=3).all(|s| g.stage_planes(s).all(|p| g.stage_of(p) == s)));
        assert_eq!(
            [norm(0), norm(1), norm(4), norm(7)],
            [1.0, 0.5, 0.0625, 0.0625]
        );
    }
}

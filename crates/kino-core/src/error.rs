use core::fmt;

/// Everything that can go wrong while parsing, decoding or encoding a stream.
///
/// The discriminants are stable: the WebAssembly module returns them negated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[repr(u8)]
pub enum Error {
    /// The input ends before the data its framing promises.
    Truncated = 1,
    /// The first four bytes are not `KNP3`.
    BadMagic = 2,
    /// The version byte is not `1`.
    UnsupportedVersion = 3,
    /// The mode byte is not `0`, `1` or `2`.
    InvalidMode = 4,
    /// A reserved flag or byte is not zero.
    ReservedBits = 5,
    /// Width or height is outside `1..=16384`.
    InvalidDimensions = 6,
    /// The number of pyramid scales does not fit the mode.
    InvalidScales = 7,
    /// A synthesis stage or ARM width is not one the format defines.
    InvalidChannels = 8,
    /// The skewed-tile width is zero.
    InvalidTileWidth = 9,
    /// The colour primaries are not `0` (sRGB) or `1` (Display P3).
    InvalidPrimaries = 10,
    /// The stage offsets are out of order or do not match the sections they delimit.
    InvalidStageOffsets = 11,
    /// A plane's bias or scale floor is out of range.
    InvalidPlaneParams = 12,
    /// A tensor descriptor or a dequantized integer weight is out of range.
    InvalidTensor = 13,
    /// A latent chunk's framing is inconsistent, or it has too few rANS states.
    InvalidChunk = 14,
    /// A rANS state did not finish at zero with all of its words consumed.
    CorruptStream = 15,
    /// A decoded symbol does not fit a 32-bit integer.
    SymbolRange = 16,
    /// The palette size, alpha marker or an index into the palette is invalid.
    InvalidPalette = 17,
    /// The alpha levels are not `2..=255` strictly ascending values, or an index exceeds them.
    InvalidAlphaLevels = 18,
    /// The requested stage is not `1`, `2` or `3`.
    InvalidStage = 19,
    /// The operation does not apply to this file's mode.
    WrongMode = 20,
    /// An encoder input or an output buffer has the wrong size or contents.
    InvalidInput = 21,
    /// An ARM sum reaches `2^24`, so `f32` decoders could not reproduce it exactly.
    ArmRange = 22,
    /// A buffer could not be allocated.
    OutOfMemory = 23,
}

impl Error {
    /// The stable numeric code of this error (`1..`).
    pub const fn code(self) -> u8 {
        self as u8
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Truncated => "the input ends before the data its framing promises",
            Self::BadMagic => "not a KNP3 file",
            Self::UnsupportedVersion => "unsupported KNP3 version",
            Self::InvalidMode => "unknown mode",
            Self::ReservedBits => "reserved header bits are set",
            Self::InvalidDimensions => "width and height must be 1..=16384",
            Self::InvalidScales => "the number of pyramid scales does not fit the mode",
            Self::InvalidChannels => "a stage or ARM width is not one the format defines",
            Self::InvalidTileWidth => "the tile width must not be zero",
            Self::InvalidPrimaries => "unknown colour primaries",
            Self::InvalidStageOffsets => "the stage offsets do not match the sections they delimit",
            Self::InvalidPlaneParams => "a plane's bias or scale floor is out of range",
            Self::InvalidTensor => "a tensor descriptor or integer weight is out of range",
            Self::InvalidChunk => "a latent chunk is framed inconsistently or has too few states",
            Self::CorruptStream => "a rANS state did not finish cleanly",
            Self::SymbolRange => "a symbol does not fit 32 bits",
            Self::InvalidPalette => "the palette or an index into it is invalid",
            Self::InvalidAlphaLevels => "the alpha levels or an index into them are invalid",
            Self::InvalidStage => "the stage must be 1, 2 or 3",
            Self::WrongMode => "the operation does not apply to this file's mode",
            Self::InvalidInput => "an input or output buffer has the wrong size or contents",
            Self::ArmRange => "an ARM sum reaches 2^24 and would not be exact in f32",
            Self::OutOfMemory => "out of memory",
        })
    }
}

impl core::error::Error for Error {}

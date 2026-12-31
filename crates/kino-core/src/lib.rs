//! Reference codec for `.kino` (KNP3, version 1).
//! For independent KNL1 streams use [`LosslessImage`] and [`LosslessError`].
//!
//! The crate implements the format specification literally: integer probability arithmetic is
//! exact, synthesis runs in `f32` in the order the specification writes it, and malformed KNP3
//! input returns an [`Error`]. This `no_std` crate needs only `alloc` and contains no `unsafe` code.
//!
//! ```
//! # fn main() -> Result<(), kino_core::Error> {
//! use kino_core::{FlatImage, Header, decode_stage};
//!
//! let checker = FlatImage {
//!     width: 2,
//!     height: 2,
//!     primaries: 0,
//!     palette: vec![[0, 0, 0, 255], [255, 255, 255, 255]],
//!     indices: vec![0, 1, 1, 0],
//! };
//! let file = checker.encode()?;
//! assert_eq!(Header::parse(&file)?.width, 2);
//! assert_eq!(&decode_stage(&file, 3)?[..8], [0, 0, 0, 255, 255, 255, 255, 255]);
//! # Ok(())
//! # }
//! ```
//!
//! # Features
//!
//! - `std`: uses the platform's square root.
//! - `parallel`: decodes tiles, detail lanes and pixel rows on scoped threads.
//!
//! Neither changes a single output bit.
#![no_std]
#![forbid(unsafe_code)]
#![warn(unreachable_pub)]

extern crate alloc;
#[cfg(any(feature = "std", test))]
extern crate std;

mod alpha;
mod arm;
mod bytes;
mod error;
mod flat;
mod header;
mod latents;
mod lossless;
mod math;
mod neural;
mod par;
mod rans;
mod synth;
mod tables;
mod weights;

pub use alpha::AlphaPlane;
pub use arm::ArmRange;
pub use error::Error;
pub use flat::FlatImage;
pub use header::{Geometry, HEADER_LEN, Header, MAX_DIMENSION, Mode, flags};
pub use latents::Latents;
pub use lossless::{LosslessError, LosslessImage};
pub use neural::{Layout, NeuralDecoder, NeuralImage};
pub use weights::{
    ALL_ZERO, AUTO_SCALE, PlaneParams, Tensor, TensorId, TensorSpec, Weights, tensor_layout,
};

use alloc::vec::Vec;

/// Exports functions under their own names with the C calling convention.
///
/// Fixing a symbol's name counts as unsafe code, because two definitions of one name are undefined
/// behaviour. This macro contains that attribute, so that a module can export functions and still
/// forbid unsafe code; the bodies are checked as usual.
#[doc(hidden)]
#[macro_export]
macro_rules! export_c {
    ($($(#[$meta:meta])* fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? $body:block)*) => {$(
        $(#[$meta])*
        #[unsafe(no_mangle)]
        pub extern "C" fn $name($($arg: $ty),*) $(-> $ret)? $body
    )*};
}

/// Decodes a complete file to straight (not premultiplied) RGBA8, row-major.
pub fn decode(bytes: &[u8]) -> Result<Vec<u8>, Error> {
    decode_stage(bytes, 3)
}

/// Decodes a file as far as `max_stage` (1, 2 or 3) to straight RGBA8.
///
/// Only the bytes up to the end of that stage are needed:
///
/// 1. the preview head resampled to the full size, or the full network with every half-resolution
///    plane at zero if the file has no preview head;
/// 2. the full network with the three detail planes at zero;
/// 3. the final image, including the alpha plane of [`Mode::NeuralAlpha`].
///
/// Stages 1 and 2 are opaque. [`Mode::Flat`] has no stages and always needs the complete file.
///
/// A small file can describe an image of 16384 x 16384 pixels. To limit memory and time for
/// untrusted files, check the size that [`Header::parse`] returns first.
pub fn decode_stage(bytes: &[u8], max_stage: u8) -> Result<Vec<u8>, Error> {
    let mut out = bytes::filled(0, Header::parse(bytes)?.pixels() * 4)?;
    decode_into(bytes, max_stage, 1, &mut out)?;
    Ok(out)
}

/// [`decode_stage`] into a caller-provided buffer of `width * height * 4` bytes, on up to `threads`
/// threads. More than one needs the `parallel` feature.
pub fn decode_into(
    bytes: &[u8],
    max_stage: u8,
    threads: usize,
    out: &mut [u8],
) -> Result<(), Error> {
    if !(1..=3).contains(&max_stage) {
        return Err(Error::InvalidStage);
    }
    let header = Header::parse(bytes)?;
    if header.mode == Mode::Flat {
        return FlatImage::decode(bytes)?.write_rgba(out);
    }
    let decoder = NeuralDecoder::new(bytes)?;
    let latents = decoder.latents(max_stage, threads)?;
    decoder.render(&latents, max_stage, threads, out)?;
    if header.mode == Mode::NeuralAlpha && max_stage == 3 {
        let alpha = AlphaPlane::decode(bytes)?.render(header.width.into())?;
        for (pixel, a) in out.chunks_exact_mut(4).zip(alpha) {
            pixel[3] = a;
        }
    }
    Ok(())
}

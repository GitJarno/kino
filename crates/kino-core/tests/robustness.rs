//! Hostile input: every outcome must be a value or an [`Error`], never a panic. Test builds check
//! arithmetic overflow, so this also covers it.

mod common;

use common::Rng;
use kino_core::{Error, HEADER_LEN, Header, NeuralDecoder, decode, decode_stage, flags};

/// One small file of every mode.
fn samples() -> Vec<Vec<u8>> {
    let u3 = Header::u3_plus(24, 18, 4);
    let u3 = Header {
        flags: u3.flags | flags::HAS_PREVIEW_HEAD,
        tile_w: 32,
        ..u3
    };
    let neural = common::neural(u3, 21).encode().unwrap();
    let alpha = common::alpha(24, 18, 12, 4).attach(&neural).unwrap();
    vec![
        neural,
        common::flat(24, 18, true, 22).encode().unwrap(),
        alpha,
    ]
}

/// Decodes a random stage, unless the header asks for far more pixels than the samples have.
fn try_decode(rng: &mut Rng, bytes: &[u8]) -> Result<Vec<u8>, Error> {
    if Header::parse(bytes).is_ok_and(|h| h.pixels() > 1 << 14) {
        return Err(Error::InvalidDimensions);
    }
    decode_stage(bytes, 1 + rng.below(3) as u8)
}

#[test]
fn every_truncation_is_reported() {
    for bytes in samples() {
        assert!(decode(&bytes).is_ok());
        for n in 0..bytes.len() {
            assert_eq!(
                decode(&bytes[..n]),
                Err(Error::Truncated),
                "{n} of {}",
                bytes.len()
            );
        }
        let longer = [&bytes[..], &[0]].concat();
        assert_eq!(decode(&longer), Err(Error::InvalidStageOffsets));
    }
}

#[test]
fn earlier_stages_decode_from_a_prefix() {
    let bytes = &samples()[0];
    let ends = Header::parse(bytes)
        .unwrap()
        .stage_end
        .map(|end| end as usize);
    for (stage, end) in (1..=3).zip(ends) {
        let prefix = decode_stage(&bytes[..end], stage).unwrap();
        assert_eq!(prefix, decode_stage(bytes, stage).unwrap());
        assert_eq!(
            decode_stage(&bytes[..end - 1], stage),
            Err(Error::Truncated)
        );
    }
    assert_eq!(decode_stage(bytes, 0), Err(Error::InvalidStage));
    assert_eq!(decode_stage(bytes, 4), Err(Error::InvalidStage));
}

#[test]
fn damaged_bytes_never_panic() {
    let mut rng = Rng(23);
    for bytes in samples() {
        let mut rejected = 0;
        for _ in 0..1200 {
            let mut damaged = bytes.clone();
            for _ in 0..=rng.below(3) {
                let at = rng.below(bytes.len() as u64) as usize;
                damaged[at] = match rng.below(3) {
                    0 => rng.next() as u8,
                    1 => damaged[at] ^ 1 << rng.below(8),
                    _ => [0, 127, 128, 255][rng.below(4) as usize],
                };
            }
            rejected += u32::from(try_decode(&mut rng, &damaged).is_err());
        }
        assert!(rejected > 0);
    }
}

/// Damages only the header and the framing, where one byte changes sizes and offsets.
#[test]
fn every_single_byte_of_the_framing_can_be_anything() {
    let mut rng = Rng(27);
    // Header, verbatim weight fields and tensor descriptors of the neural sample.
    let framing = HEADER_LEN + 28 + 3 * 6 + 12 + 2 * 50;
    for bytes in samples() {
        for at in 0..framing.min(bytes.len()) {
            for value in [0, 1, 2, 5, 16, 127, 128, 254, 255] {
                let mut damaged = bytes.clone();
                damaged[at] = value;
                _ = try_decode(&mut rng, &damaged);
            }
        }
    }
}

#[test]
fn random_payloads_never_panic() {
    let mut rng = Rng(24);
    for bytes in samples() {
        for n in 0..300 {
            let mut noise = bytes.clone();
            let from = HEADER_LEN + rng.below((bytes.len() - HEADER_LEN) as u64) as usize;
            noise[from..]
                .iter_mut()
                .for_each(|b| *b = if n % 4 == 0 { 255 } else { rng.next() as u8 });
            _ = try_decode(&mut rng, &noise);
        }
    }
}

/// Extreme but well-formed integer weights must not overflow the `i64` model.
#[test]
fn extreme_models_decode_without_overflow() {
    let mut rng = Rng(25);
    let header = Header {
        arm_h: 0xFF,
        tile_w: 40,
        ..Header::u2_plus(20, 16, 8)
    };
    let bytes = {
        let mut image = common::neural(header, 26);
        image.states = [40, 40, 40];
        image.encode().unwrap()
    };
    let decoder = NeuralDecoder::new(&bytes).unwrap();
    let end = HEADER_LEN + decoder.layout().unwrap().weight_bytes;
    for sign in [0x7FFF_FFFF_u32, 0x8000_0000] {
        let mut extreme = kino_core::NeuralImage {
            header,
            weights: decoder.weights().clone(),
            latents: decoder.latents(3, 1).unwrap(),
            states: [40; 3],
        };
        extreme.weights.arm_bo = [[sign as i32; 2]; 2];
        for t in extreme
            .weights
            .tensors
            .iter_mut()
            .filter(|t| t.id.fraction_bits().is_some())
        {
            t.q_idx = 14;
            t.lb_idx = kino_core::AUTO_SCALE;
            let limit = if t.id.fraction_bits() == Some(7) {
                2047
            } else {
                1023
            };
            t.q.iter_mut()
                .for_each(|q| *q = if rng.below(8) == 0 { -limit } else { limit });
        }
        // Such a model cannot be written, because it exceeds the exact range of `f32`.
        assert_eq!(extreme.encode(), Err(Error::ArmRange));
        // A file that carries it anyway still decodes or fails cleanly.
        let mut forged = extreme.weights.to_bytes(&header).unwrap();
        forged.splice(..0, bytes[..HEADER_LEN].iter().copied());
        let shift = forged.len() as i64 - end as i64;
        forged.extend(&bytes[end..]);
        for at in [20, 24, 28] {
            let old = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            let new = (i64::from(old) + shift) as u32;
            forged[at..at + 4].copy_from_slice(&new.to_le_bytes());
        }
        assert!(decode(&forged).is_err());
    }
}

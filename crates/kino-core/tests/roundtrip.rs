//! Encoding, both decoders and both threading modes must agree on every kind of file.

mod common;
mod reference;

use kino_core::{
    ALL_ZERO, AlphaPlane, Error, FlatImage, Header, Latents, NeuralDecoder, NeuralImage, decode,
    decode_into, decode_stage, flags,
};
use reference::Reference;

/// Encodes `image`, decodes it with the crate and with the transcription of the specification, and
/// compares latents, weights and every rendered stage.
fn check(name: &str, image: &NeuralImage) {
    let bytes = image.encode().unwrap_or_else(|e| panic!("{name}: {e}"));
    let decoder = NeuralDecoder::new(&bytes).unwrap();
    for (got, want) in decoder.weights().tensors.iter().zip(&image.weights.tensors) {
        assert_eq!(
            (got.id, got.q_idx, &got.q),
            (want.id, want.q_idx, &want.q),
            "{name}"
        );
    }
    let latents = decoder.latents(3, 1).unwrap();
    assert!(latents == image.latents, "{name}: latents differ");
    let range = decoder.arm_range(&latents).unwrap();
    assert!(range.is_exact(), "{name}: {range:?}");

    let preview = image.header.has(flags::HAS_PREVIEW_HEAD);
    for stage in 1..=3 {
        let reference = Reference::decode(&bytes, stage.into());
        let latents = decoder.latents(stage, 1).unwrap();
        let same = latents.planes().iter().zip(&reference.q);
        for (p, (got, want)) in same.enumerate() {
            assert!(
                got.iter().map(|&q| i64::from(q)).eq(want.iter().copied()),
                "{name}: plane {p}"
            );
        }

        let pixels = decode_stage(&bytes, stage).unwrap();
        let exact = reference.render(preview && stage == 1);
        let mut worst = 0.0f64;
        for (pixel, exact) in pixels.chunks_exact(4).zip(&exact) {
            assert_eq!(pixel[3], 255);
            for (&got, want) in pixel.iter().zip(exact) {
                worst = worst.max((f64::from(got) - want).abs());
            }
        }
        // Half a step of rounding plus the error of `f32` arithmetic.
        assert!(worst < 0.505, "{name}: stage {stage} is off by {worst}");

        for threads in [2, 3, 8] {
            assert!(
                decoder.latents(stage, threads).unwrap() == latents,
                "{name}: {threads} threads"
            );
            let mut threaded = vec![0; pixels.len()];
            decode_into(&bytes, stage, threads, &mut threaded).unwrap();
            assert!(
                threaded == pixels,
                "{name}: stage {stage} with {threads} threads"
            );
        }
    }
}

fn with(header: Header, flags: u8) -> Header {
    Header { flags, ..header }
}

#[test]
fn u2_plus_round_trips_at_odd_sizes() {
    check("67x53", &common::neural(Header::u2_plus(67, 53, 5), 1));
    check("1x1", &common::neural(Header::u2_plus(1, 1, 3), 2));
    check("2x3", &common::neural(Header::u2_plus(2, 3, 8), 3));
    check(
        "33x1",
        &common::neural(with(Header::u2_plus(33, 1, 4), flags::HAS_PREVIEW_HEAD), 4),
    );
}

#[test]
fn u3_plus_round_trips_with_preview_and_dither() {
    let preview = flags::DITHER | flags::FULL_CROSS_GATE | flags::HAS_PREVIEW_HEAD;
    check(
        "64x48",
        &common::neural(with(Header::u3_plus(64, 48, 6), preview), 5),
    );
    check(
        "max",
        &common::neural(with(Header::u3_max(67, 53, 7), preview), 6),
    );
    check(
        "no dither",
        &common::neural(with(Header::u3_plus(37, 41, 3), preview ^ flags::DITHER), 7),
    );
}

#[test]
fn every_header_option_round_trips() {
    let base = Header {
        q_ch: 16,
        h_ch: 32,
        f_ch: 24,
        ..Header::u3_plus(45, 38, 5)
    };
    check(
        "widths",
        &common::neural(
            Header {
                arm_h: 0x32,
                tile_w: 17,
                ..base
            },
            8,
        ),
    );
    let own_only = flags::HALF_OWN_ONLY | flags::HAS_PREVIEW_HEAD;
    check(
        "own only",
        &common::neural(
            Header {
                h_ch: 16,
                ..with(base, own_only)
            },
            9,
        ),
    );
    let own_only = Header {
        arm_h: 0x11,
        ..with(Header::u2_plus(30, 31, 4), flags::HALF_OWN_ONLY)
    };
    check("own only, no quarter stage", &common::neural(own_only, 10));
    check(
        "one-step tiles",
        &common::neural(
            Header {
                tile_w: 1,
                ..Header::u2_plus(20, 9, 3)
            },
            11,
        ),
    );
}

/// Planes taller than one band and wider than one tile, with every way to share the states.
#[test]
fn tall_and_wide_planes_round_trip() {
    let tall = Header {
        tile_w: 64,
        ..Header::u2_plus(18, 540, 4)
    };
    let mut image = common::neural(tall, 12);
    check("tall, automatic states", &image);
    // 7 columns by 3 bands of LL tiles: 1, 4 and 128 states each, with some to spare.
    for states in [[21, 21, 1], [90, 100, 77], [2700, 2700, 5000]] {
        image.states = states;
        check("tall", &image);
    }
    image.states = [21, 20, 1];
    assert_eq!(image.encode(), Err(Error::InvalidChunk));
    check(
        "wide",
        &common::neural(
            Header {
                tile_w: 200,
                ..Header::u2_plus(700, 14, 4)
            },
            13,
        ),
    );
}

/// Values far beyond the context clamp, which take up to thousands of escape symbols.
#[test]
fn large_magnitudes_round_trip() {
    let mut image = common::neural(Header::u3_plus(50, 40, 5), 19);
    let outliers = [
        (6, 3, -300),
        (4, 60, 1_000),
        (3, 77, 230),
        (3, 200, -400),
        (2, 499, 5_000),
        (0, 5, -100_003),
    ];
    for (p, at, value) in outliers {
        common::set_latent(&mut image, p, at, value);
    }
    let bytes = image.encode().unwrap();
    let latents = NeuralDecoder::new(&bytes).unwrap().latents(3, 1).unwrap();
    assert!(latents == image.latents);
    let reference = Reference::decode(&bytes, 3);
    for (got, want) in latents.planes().iter().zip(&reference.q) {
        assert!(got.iter().map(|&q| i64::from(q)).eq(want.iter().copied()));
    }
}

#[test]
fn zero_planes_and_tensors_are_skipped() {
    let mut image = common::neural(Header::u3_plus(40, 30, 5), 14);
    let zero = |image: &mut NeuralImage, planes: &[usize]| {
        let geometry = image.header.geometry();
        let mut all = image.latents.planes().to_vec();
        planes.iter().for_each(|&p| all[p].fill(0));
        image.latents = Latents::new(&geometry, all).unwrap();
    };
    zero(&mut image, &[0, 2, 5]);
    image.weights.tensors[3].q.fill(0);
    check("some planes", &image);
    let bytes = image.encode().unwrap();
    let decoder = NeuralDecoder::new(&bytes).unwrap();
    assert_eq!(decoder.layout().unwrap().skipped, [0b010, 0, 0b101]);
    assert_eq!(decoder.weights().tensors[3].lb_idx, ALL_ZERO);

    zero(&mut image, &[0, 1, 2, 3, 4, 5, 6]);
    check("all planes", &image);
    // One empty state per stage: a 6-byte frame, the state and its length.
    let bytes = image.encode().unwrap();
    let ends = Header::parse(&bytes).unwrap().stage_end;
    assert_eq!([ends[1] - ends[0], ends[2] - ends[1]], [11, 11]);
}

#[test]
fn the_encoder_rejects_models_that_f32_cannot_reproduce() {
    use kino_core::TensorId::*;
    let image = common::neural(Header::u2_plus(64, 64, 4), 15);
    let mut wide = image.clone();
    for t in wide
        .weights
        .tensors
        .iter_mut()
        .filter(|t| matches!(t.id, ArmCW1 | ArmH0W2))
    {
        t.q_idx = 14;
        t.q.iter_mut().for_each(|q| *q = 2047);
    }
    assert_eq!(wide.encode(), Err(Error::ArmRange));

    let set = |f: &dyn Fn(&mut NeuralImage)| {
        let mut image = image.clone();
        f(&mut image);
        image.encode()
    };
    let arm = |image: &mut NeuralImage, q_idx: u8, q: i32| {
        let t = image
            .weights
            .tensors
            .iter_mut()
            .find(|t| t.id == ArmCW1)
            .unwrap();
        (t.q_idx, t.q[0]) = (q_idx, q);
    };
    assert_eq!(set(&|i| arm(i, 11, 1)), Err(Error::InvalidTensor));
    assert_eq!(set(&|i| arm(i, 16, 1)), Err(Error::InvalidTensor));
    assert_eq!(set(&|i| arm(i, 14, 2048)), Err(Error::InvalidTensor));
    assert_eq!(set(&|i| arm(i, 10, 512)), Err(Error::InvalidTensor));
    assert!(set(&|i| arm(i, 14, -2047)).is_ok());
    assert_eq!(
        set(&|i| i.weights.planes[0].bias = -128),
        Err(Error::InvalidPlaneParams)
    );
    assert_eq!(
        set(&|i| i.weights.planes[0].floor = 96),
        Err(Error::InvalidPlaneParams)
    );
    assert_eq!(
        set(&|i| drop(i.weights.tensors.pop())),
        Err(Error::InvalidTensor)
    );
}

#[test]
fn flat_images_round_trip() {
    for (w, h, transparent) in [
        (64, 48, false),
        (67, 53, true),
        (1, 1, false),
        (300, 7, true),
    ] {
        let image = common::flat(w, h, transparent, 16);
        let bytes = image.encode().unwrap();
        assert_eq!(FlatImage::decode(&bytes).unwrap(), image);
        let pixels = decode(&bytes).unwrap();
        for (pixel, &i) in pixels.chunks_exact(4).zip(&image.indices) {
            assert_eq!(pixel, image.palette[usize::from(i)]);
        }
        assert_eq!(decode_stage(&bytes, 1).unwrap(), pixels);
    }
    let mut image = common::flat(9, 9, false, 17);
    image.indices[4] = 24;
    assert_eq!(image.encode(), Err(Error::InvalidPalette));
}

#[test]
fn alpha_files_round_trip() {
    for (levels, smooth_iters) in [(2, 0), (40, 120), (255, 3)] {
        let neural = common::neural(Header::u2_plus(67, 53, 4), 18)
            .encode()
            .unwrap();
        let plane = common::alpha(67, 53, levels, smooth_iters);
        let bytes = plane.attach(&neural).unwrap();
        assert_eq!(AlphaPlane::decode(&bytes).unwrap(), plane);

        let (colour, pixels) = (decode(&neural).unwrap(), decode(&bytes).unwrap());
        let alpha = plane.render(67).unwrap();
        for ((colour, pixel), alpha) in colour
            .chunks_exact(4)
            .zip(pixels.chunks_exact(4))
            .zip(alpha)
        {
            assert_eq!((&pixel[..3], pixel[3]), (&colour[..3], alpha));
        }
        // Stages before the alpha plane are opaque and need none of its bytes.
        let end = Header::parse(&bytes).unwrap().stage_end[1] as usize;
        assert_eq!(
            decode_stage(&bytes[..end], 2).unwrap(),
            decode_stage(&neural, 2).unwrap()
        );
        // Attaching again replaces the plane.
        assert_eq!(plane.attach(&bytes).unwrap(), bytes);
    }
}

//! Golden vectors in `tests/vectors`, for checking other implementations against this one.
//!
//! `KINO_BLESS=1 cargo test -p kino-core --test golden` writes them again.

mod common;

use kino_core::{FlatImage, Header, NeuralDecoder, decode, decode_stage, flags};
use std::{fs, path::PathBuf};

/// Compares `bytes` with the stored vector, or stores them when blessing.
fn golden(name: &str, bytes: &[u8]) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/vectors")
        .join(name);
    if std::env::var_os("KINO_BLESS").is_some() {
        fs::write(&path, bytes).unwrap();
    }
    let stored = fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert!(stored == bytes, "{name} differs from the stored vector");
}

/// `U3+` with a preview head, dither, a full-width linear pyramid and several LL tiles.
fn u3() -> Vec<u8> {
    let profile = Header::u3_plus(64, 48, 6);
    let flags = profile.flags | flags::HAS_PREVIEW_HEAD;
    let mut image = common::neural(
        Header {
            flags,
            tile_w: 128,
            ..profile
        },
        101,
    );
    image.states = [0, 32, 64];
    // Clamped as a context value, yet small enough for `f16` synthesis to stay within one step.
    common::set_latent(&mut image, 3, 9 * 32 + 20, 130);
    image.encode().unwrap()
}

/// `U2+` at odd dimensions with dither.
fn u2() -> Vec<u8> {
    common::neural(Header::u2_plus(67, 53, 5), 102)
        .encode()
        .unwrap()
}

#[test]
fn u3_64x48() {
    let bytes = u3();
    let latents = NeuralDecoder::new(&bytes).unwrap().latents(3, 1).unwrap();
    let dump: Vec<u8> = latents
        .planes()
        .iter()
        .flatten()
        .flat_map(|q| q.to_le_bytes())
        .collect();
    golden("u3_64x48.kino", &bytes);
    golden("u3_64x48.lat.bin", &dump);
    golden("u3_64x48.rgba", &decode(&bytes).unwrap());
    golden("u3_64x48.stage1.rgba", &decode_stage(&bytes, 1).unwrap());
}

#[test]
fn u2_67x53() {
    let bytes = u2();
    golden("u2_67x53.kino", &bytes);
    golden("u2_67x53.rgba", &decode(&bytes).unwrap());
}

#[test]
fn flat_64x48() {
    let image: FlatImage = common::flat(64, 48, true, 103);
    let bytes = image.encode().unwrap();
    golden("flat_64x48.kino", &bytes);
    golden("flat_64x48.rgba", &decode(&bytes).unwrap());
}

/// The `U3+` image above with 40 alpha levels and the recommended smoothing.
#[test]
fn alpha_64x48() {
    let bytes = common::alpha(64, 48, 40, 120).attach(&u3()).unwrap();
    golden("alpha_64x48.kino", &bytes);
    golden("alpha_64x48.rgba", &decode(&bytes).unwrap());
}

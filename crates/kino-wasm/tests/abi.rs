//! The pointer checks of the exported functions. `smoke.mjs` covers decoding, because only a
//! WebAssembly host can write to the buffers.

use kino_wasm::{kino_alloc, kino_decode_rgba, kino_decode_stage, kino_free, kino_probe};

const TRUNCATED: i32 = -1;
const BAD_MAGIC: i32 = -2;
const INVALID_INPUT: i32 = -21;

#[test]
fn only_pointers_from_kino_alloc_are_accepted() {
    let (input, output) = (kino_alloc(64), kino_alloc(32));
    assert!(!input.is_null() && !output.is_null());
    // The buffers are zeroed, so they are valid but do not hold a file.
    assert_eq!(kino_probe(input, 64, output), BAD_MAGIC);
    assert_eq!(kino_decode_rgba(input, 64, output, 32), BAD_MAGIC);
    assert_eq!(kino_decode_stage(input, 0, 1, output, 32), TRUNCATED);

    assert_eq!(kino_probe(input.wrapping_add(1), 63, output), INVALID_INPUT);
    assert_eq!(kino_probe(input, 65, output), INVALID_INPUT);
    assert_eq!(kino_probe(input, 64, std::ptr::null()), INVALID_INPUT);
    assert_eq!(kino_decode_rgba(input, 64, output, 33), INVALID_INPUT);
    assert_eq!(kino_decode_rgba(input, 64, input, 64), INVALID_INPUT);

    kino_free(input, 64);
    kino_free(input, 64);
    assert_eq!(kino_probe(input, 64, output), INVALID_INPUT);
    kino_free(output, 32);
}

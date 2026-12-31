//! The `.kino` decoder as a WebAssembly module without imports or generated JavaScript.
//!
//! ```js
//! const { instance } = await WebAssembly.instantiate(wasm);
//! const { memory, kino_alloc, kino_free, kino_probe, kino_decode_rgba } = instance.exports;
//! const input = kino_alloc(file.length), info = kino_alloc(32);
//! new Uint8Array(memory.buffer, input, file.length).set(file);
//! if (kino_probe(input, file.length, info) < 0) throw new Error("not a .kino file");
//! const [width, height] = new Uint32Array(memory.buffer.slice(info, info + 32));
//! const size = width * height * 4, output = kino_alloc(size);
//! if (kino_decode_rgba(input, file.length, output, size) < 0) throw new Error("damaged file");
//! const pixels = new Uint8ClampedArray(memory.buffer, output, size).slice();
//! kino_free(input, file.length); kino_free(info, 32); kino_free(output, size);
//! ```
//!
//! Every function that can fail returns `0` or a negated [`kino_core::Error`] code; `-1` means that
//! more bytes are needed. Pointers must come from [`kino_alloc`]: the module keeps track of its
//! buffers and rejects any other pointer with `-21`. Any call may grow the memory, so create views
//! of `memory.buffer` after it.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
// Only native builds, which exist for the tests, get their allocator and panic handler from `std`.
#[cfg(not(target_arch = "wasm32"))]
extern crate std;

use alloc::vec::Vec;
use kino_core::{Error, Header, decode_into};
use spin::Mutex;

#[cfg(target_arch = "wasm32")]
#[global_allocator]
static ALLOCATOR: talc::wasm::WasmDynamicTalc = talc::wasm::new_wasm_dynamic_allocator();

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    core::arch::wasm32::unreachable()
}

/// Every live buffer. Looking pointers up here is what makes them safe to use.
static BUFFERS: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// The first `len` bytes of the buffer at `ptr`.
fn find(buffers: &[Vec<u8>], ptr: *const u8, len: usize) -> Result<&[u8], Error> {
    let buffer = buffers.iter().find(|b| b.as_ptr() == ptr);
    buffer.and_then(|b| b.get(..len)).ok_or(Error::InvalidInput)
}

/// Runs `work` on the input `(ptr, len)` and the output `(ptr, len)`.
fn run(
    input: (*const u8, usize),
    output: (*const u8, usize),
    work: impl FnOnce(&[u8], &mut [u8]) -> Result<(), Error>,
) -> i32 {
    let mut buffers = BUFFERS.lock();
    let Some(slot) = buffers.iter().position(|b| b.as_ptr() == output.0) else {
        return status(Err(Error::InvalidInput));
    };
    // The output leaves the list while the input is borrowed from it. Its address does not change.
    let mut out = core::mem::take(&mut buffers[slot]);
    let result = find(&buffers, input.0, input.1)
        .and_then(|bytes| work(bytes, out.get_mut(..output.1).ok_or(Error::InvalidInput)?));
    buffers[slot] = out;
    status(result)
}

fn status(result: Result<(), Error>) -> i32 {
    result.map_or_else(|e| -i32::from(e.code()), |()| 0)
}

kino_core::export_c! {
    /// Allocates `len` zeroed bytes. Returns null if memory runs out.
    fn kino_alloc(len: usize) -> *const u8 {
        let mut buffer = Vec::new();
        // At least one byte, so that every buffer has its own address.
        if buffer.try_reserve_exact(len.max(1)).is_err() {
            return core::ptr::null();
        }
        buffer.resize(len, 0);
        let ptr = buffer.as_ptr();
        BUFFERS.lock().push(buffer);
        ptr
    }

    /// Frees a buffer. The length is ignored; unknown pointers do nothing.
    fn kino_free(ptr: *const u8, _len: usize) {
        BUFFERS.lock().retain(|b| b.as_ptr() != ptr);
    }

    /// Validates the header and writes eight little-endian `u32`s to `out`: width, height, mode,
    /// flags, colour primaries, and the byte offsets at which stages 1, 2 and 3 end.
    ///
    /// Needs only the first 32 bytes of a file.
    fn kino_probe(ptr: *const u8, len: usize, out: *const u8) -> i32 {
        run((ptr, len), (out, 32), |bytes, out| {
            let h = Header::parse(bytes)?;
            let [a, b, c] = h.stage_end;
            let words = [h.width.into(), h.height.into(), h.mode as u32, h.flags.into()];
            let words = words.into_iter().chain([h.primaries.into(), a, b, c]);
            for (field, word) in out.chunks_exact_mut(4).zip(words) {
                field.copy_from_slice(&word.to_le_bytes());
            }
            Ok(())
        })
    }

    /// Decodes a complete file to straight RGBA8. `out_len` must be `width * height * 4`.
    fn kino_decode_rgba(ptr: *const u8, len: usize, out: *const u8, out_len: usize) -> i32 {
        kino_decode_stage(ptr, len, 3, out, out_len)
    }

    /// Decodes stage 1, 2 or 3 of a file to straight RGBA8, given at least the bytes up to the end
    /// of that stage.
    fn kino_decode_stage(
        ptr: *const u8,
        len: usize,
        stage: u32,
        out: *const u8,
        out_len: usize,
    ) -> i32 {
        run((ptr, len), (out, out_len), |bytes, out| {
            decode_into(bytes, stage.try_into().unwrap_or(0), 1, out)
        })
    }
}

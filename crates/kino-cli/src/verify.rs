//! The `verify` command: two independent decodes that must agree.

use crate::json::Object;
use crate::{Arguments, Failure, at, read, summary, threads};
use kino_core::{FlatImage, Header, Mode, NeuralDecoder, NeuralImage, decode_into};
use std::time::Instant;

pub(crate) fn command(mut args: Arguments) -> Result<Object, Failure> {
    let path = args.next("file.kino")?;
    args.finish()?;
    check(&path, &read(&path)?, None)
}

/// Runs `work` and returns its result with the elapsed milliseconds as a JSON number.
fn timed<T>(work: impl FnOnce() -> T) -> (T, String) {
    let start = Instant::now();
    let result = work();
    (
        result,
        format!("{:.2}", start.elapsed().as_secs_f64() * 1e3),
    )
}

/// Decodes `bytes` on one thread and on all threads and compares the results.
///
/// Decoding fails unless every rANS state ends at zero with all of its words consumed, so a
/// successful decode is the check of clean termination.
pub(crate) fn check(
    path: &str,
    bytes: &[u8],
    source: Option<&NeuralImage>,
) -> Result<Object, Failure> {
    let h = at(path, Header::parse(bytes))?;
    let threads = threads().max(2);
    let mut report = summary(&h, bytes.len());
    let mut times = Object::default();

    if h.mode == Mode::Flat {
        let (image, ms) = timed(|| FlatImage::decode(bytes));
        let image = at(path, image)?;
        report = report.value("symbols", image.indices.len());
        times = times.value("symbols", ms);
    } else {
        let decoder = at(path, NeuralDecoder::new(bytes))?;
        let (one, one_ms) = timed(|| decoder.latents(3, 1));
        let (all, all_ms) = timed(|| decoder.latents(3, threads));
        let (one, all) = (at(path, one)?, at(path, all)?);
        if let Some(image) = source {
            let weights = decoder.weights();
            let original = &image.weights;
            // lb_idx is selected during packing. Compare the actual symbols and steps.
            let different = weights.tensors.iter().zip(&original.tensors).any(|(a, b)| {
                a.q != b.q || (a.q_idx != b.q_idx && a.q.iter().any(|&v| v != 0))
            });
            if one != image.latents
                || weights.planes != original.planes
                || weights.arm_bo != original.arm_bo
                || weights.b3 != original.b3
                || (h.has(kino_core::flags::HAS_PREVIEW_HEAD) && weights.r4b != original.r4b)
                || weights.tensors.len() != original.tensors.len()
                || different
            {
                return Err(format!("{path}: symbols changed during packing").into());
            }
            report = report.value("weight_bytes", at(path, decoder.layout())?.weight_bytes);
        }
        let symbols = || {
            one.planes()
                .iter()
                .flatten()
                .zip(all.planes().iter().flatten())
        };
        let different = symbols().filter(|(a, b)| a != b).count();
        if different != 0 {
            return Err(
                format!("{path}: {different} symbols depend on the number of threads").into(),
            );
        }
        let range = at(path, decoder.arm_range(&one))?;
        if !range.is_exact() {
            return Err(format!("{path}: {} ({range:?})", kino_core::Error::ArmRange).into());
        }
        let peak_log2 = if range.sum > 0 {
            format!("{:.2}", (range.sum as f64).log2())
        } else {
            "null".to_string()
        };
        report = report
            .value("symbols", symbols().count())
            .value("symbol_differences", different)
            .value("clean_termination", true)
            .value("arm_peak_sum", range.sum)
            .value("arm_peak_log2", peak_log2);
        times = times
            .value("latents_1_thread", one_ms)
            .value("latents_all_threads", all_ms);
        // pack-state already decoded both latent grids. Render those directly
        // instead of running entropy decoding twice more. Keep verify's full
        // decode timings and the mode 2 alpha composition checks intact.
        if source.is_some() && h.mode == Mode::Neural {
            let mut first = vec![0; h.pixels() * 4];
            let mut second = vec![0; first.len()];
            let (a, serial) = timed(|| decoder.render(&one, 3, 1, &mut first));
            let (b, parallel) = timed(|| decoder.render(&all, 3, threads, &mut second));
            at(path, a.and(b))?;
            if first != second {
                return Err(format!("{path}: pixels depend on the number of threads").into());
            }
            times = times
                .value("render_1_thread", serial)
                .value("render_all_threads", parallel);
            return Ok(report
                .value("pixel_differences", 0)
                .value("threads", threads)
                .value("ms", times));
        }
    }

    let mut one = vec![0; h.pixels() * 4];
    let mut all = one.clone();
    let (first, one_ms) = timed(|| decode_into(bytes, 3, 1, &mut one));
    let (second, all_ms) = timed(|| decode_into(bytes, 3, threads, &mut all));
    at(path, first.and(second))?;
    let different = one.iter().zip(&all).filter(|(a, b)| a != b).count();
    if different != 0 {
        return Err(format!("{path}: {different} samples depend on the number of threads").into());
    }
    times = times
        .value("total_1_thread", one_ms)
        .value("total_all_threads", all_ms);
    Ok(report
        .value("pixel_differences", different)
        .value("threads", threads)
        .value("ms", times))
}

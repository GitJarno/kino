//! `kino`: inspect, decode, verify and assemble KNP3 images and decode KNL1 lossless images.
//!
//! Every command prints one JSON object to standard output. Errors go to standard error and set
//! the exit status to 1.
#![forbid(unsafe_code)]

mod json;
mod kstate;
mod palette;
mod pixels;
mod verify;

use json::Object;
use kino_core::{
    AlphaPlane, FlatImage, Header, Latents, LosslessImage, Mode, NeuralDecoder, decode, decode_into,
    flags,
};
use pixels::Pixels;
use std::{collections::VecDeque, env, fs, path::Path, process::ExitCode, str::FromStr, thread};

const USAGE: &str = "\
usage: kino <command>

  info <file.kino>
      Summarize the header, stages and profile.
  decode <file.kino> <out.png|out.rgba> [--stage 1|2|3] [--dump-latents out.i32]
      Decode to PNG or raw RGBA8. The latent dump holds planes D1, D2, D3, LL and the coarse
      planes in this order, row-major, as little-endian 32-bit integers.
  decode-lossless <file.kino> <out.png|out.rgba>
      Validate and decode a KNL1 file to sRGB PNG or straight RGBA8.
  verify <file.kino>
      Decode with one thread and with all threads, check that every stream ends cleanly and that
      both results are identical, and report timings.
  encode-flat <in.png> <out.kino> [--max-colors 256]
      Encode a palette image. Lossless if the image has at most that many colours.
  encode-alpha <in.png> <neural.kino> <out.kino> [--levels 40] [--smooth-iters 120]
      Add the alpha channel of the PNG to a neural file. Smoothing defaults to 0 when the levels
      represent the alpha channel exactly.
  pack-state <state.kstate> <out.kino>
      Assemble a neural file from quantized weights and latents, and verify it.
";

/// Any failure, ready to be printed.
type Failure = Box<dyn std::error::Error>;

fn main() -> ExitCode {
    match run(env::args().skip(1).collect()) {
        Ok(report) => {
            println!("{report}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("kino: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(arguments: Vec<String>) -> Result<Object, Failure> {
    let mut args = Arguments::parse(arguments)?;
    match args.next("command")?.as_str() {
        "info" => info(args),
        "decode" => decode_file(args),
        "decode-lossless" => decode_lossless(args),
        "verify" => verify::command(args),
        "encode-flat" => encode_flat(args),
        "encode-alpha" => encode_alpha(args),
        "pack-state" => pack_state(args),
        other => Err(format!("unknown command '{other}'\n\n{USAGE}").into()),
    }
}

/// Positional arguments and `--name value` options.
struct Arguments {
    positional: VecDeque<String>,
    options: Vec<(String, String)>,
}

impl Arguments {
    fn parse(arguments: Vec<String>) -> Result<Self, Failure> {
        let mut parsed = Self {
            positional: VecDeque::new(),
            options: Vec::new(),
        };
        let mut rest = arguments.into_iter();
        while let Some(argument) = rest.next() {
            match argument.strip_prefix("--") {
                Some("help") => return Err(USAGE.into()),
                Some(name) => {
                    let value = rest
                        .next()
                        .ok_or_else(|| format!("--{name} needs a value"))?;
                    parsed.options.push((name.to_owned(), value));
                }
                None => parsed.positional.push_back(argument),
            }
        }
        Ok(parsed)
    }

    fn next(&mut self, name: &str) -> Result<String, Failure> {
        self.positional
            .pop_front()
            .ok_or_else(|| format!("missing <{name}>\n\n{USAGE}").into())
    }

    fn option<T: FromStr>(&mut self, name: &str) -> Result<Option<T>, Failure> {
        let Some(at) = self.options.iter().position(|(n, _)| n == name) else {
            return Ok(None);
        };
        let (_, value) = self.options.remove(at);
        let parsed = value
            .parse()
            .map_err(|_| format!("invalid value '{value}' for --{name}"))?;
        Ok(Some(parsed))
    }

    /// Reports arguments the command did not ask for. Called before a command does any work.
    fn finish(self) -> Result<(), Failure> {
        let unknown = self
            .options
            .into_iter()
            .map(|(name, _)| format!("--{name}"));
        match self.positional.into_iter().chain(unknown).next() {
            Some(extra) => Err(format!("unexpected argument '{extra}'").into()),
            None => Ok(()),
        }
    }
}

fn read(path: &str) -> Result<Vec<u8>, Failure> {
    fs::read(path).map_err(|e| format!("{path}: {e}").into())
}

fn write(path: &str, bytes: &[u8]) -> Result<(), Failure> {
    fs::write(path, bytes).map_err(|e| format!("{path}: {e}").into())
}

/// Attaches the path to an error of the codec.
fn at<T>(path: &str, result: Result<T, kino_core::Error>) -> Result<T, Failure> {
    result.map_err(|e| format!("{path}: {e}").into())
}

fn threads() -> usize {
    thread::available_parallelism().map_or(1, Into::into)
}

/// The profile of §9 that a header matches.
fn profile(h: &Header) -> &'static str {
    match (
        h.mode,
        h.q_ch,
        h.h_ch,
        h.f_ch,
        h.has(flags::FULL_CROSS_GATE),
    ) {
        (Mode::Flat, ..) => "Flat",
        (_, 0, 24, 16, false) => "U2+",
        (_, 24, 24, 12, true) => "U3+",
        (_, 24, 24, 16, true) => "U3+ Max",
        _ => "custom",
    }
}

fn mode(h: &Header) -> &'static str {
    match h.mode {
        Mode::Neural => "neural",
        Mode::Flat => "flat",
        Mode::NeuralAlpha => "neural+alpha",
    }
}

/// The fields every report about a file starts with.
fn summary(h: &Header, bytes: usize) -> Object {
    Object::default()
        .text("mode", mode(h))
        .text("profile", profile(h))
        .value("width", h.width)
        .value("height", h.height)
        .value("bytes", bytes)
        .value(
            "bpp",
            format!("{:.4}", bytes as f64 * 8.0 / h.pixels() as f64),
        )
}

fn info(mut args: Arguments) -> Result<Object, Failure> {
    let path = args.next("file.kino")?;
    args.finish()?;
    let bytes = read(&path)?;
    let h = at(&path, Header::parse(&bytes))?;
    let report = summary(&h, bytes.len()).value("version", 1).text(
        "primaries",
        if h.primaries == 0 {
            "srgb"
        } else {
            "display-p3"
        },
    );
    if h.mode == Mode::Flat {
        let image = at(&path, FlatImage::decode(&bytes))?;
        return Ok(report
            .value("colors", image.palette.len())
            .value("transparent", image.palette.iter().any(|c| c[3] != 255)));
    }

    let decoder = at(&path, NeuralDecoder::new(&bytes))?;
    let layout = at(&path, decoder.layout())?;
    let geometry = h.geometry();
    let mut start = kino_core::HEADER_LEN + layout.weight_bytes;
    let stages: Vec<_> = (0..3)
        .map(|i| {
            let end = h.stage_end[i] as usize;
            let planes = geometry.stage_planes(i as u8 + 1).enumerate();
            let coded = planes
                .filter(|(k, _)| layout.skipped[i] >> k & 1 == 0)
                .map(|(_, p)| p);
            let stage = Object::default()
                .value("bytes", end.saturating_sub(start))
                .value("end", end)
                .value("states", layout.states[i])
                .list("coded_planes", coded);
            start = end;
            stage
        })
        .collect();
    let [causal, detail] = h.arm_hidden();
    let report = report
        .value("scales", h.scales)
        .value("planes", geometry.planes())
        .value("q_ch", h.q_ch)
        .value("h_ch", h.h_ch)
        .value("f_ch", h.f_ch)
        .list("arm_hidden", [causal, detail])
        .value("tile_w", h.tile_w)
        .value("preview_head", h.has(flags::HAS_PREVIEW_HEAD))
        .value("dither", h.has(flags::DITHER))
        .value("full_cross_gate", h.has(flags::FULL_CROSS_GATE))
        .value("half_own_only", h.has(flags::HALF_OWN_ONLY))
        .value("weight_bytes", layout.weight_bytes)
        .list("stages", stages);
    if h.mode == Mode::Neural {
        return Ok(report);
    }
    let alpha = at(&path, AlphaPlane::decode(&bytes))?;
    let alpha = Object::default()
        .value("bytes", bytes.len() - start)
        .value("levels", alpha.levels.len())
        .value("smooth_iters", alpha.smooth_iters);
    Ok(report.value("alpha", alpha))
}

fn output_is_png(out: &str) -> Result<bool, Failure> {
    match Path::new(out).extension().and_then(|e| e.to_str()) {
        Some("png") => Ok(true),
        Some("rgba") => Ok(false),
        _ => Err(format!("{out}: the output must end in .png or .rgba").into()),
    }
}

fn decode_file(mut args: Arguments) -> Result<Object, Failure> {
    let (path, out) = (args.next("file.kino")?, args.next("out.png|out.rgba")?);
    let stage = args.option("stage")?.unwrap_or(3);
    let dump: Option<String> = args.option("dump-latents")?;
    args.finish()?;
    let png = output_is_png(&out)?;
    let bytes = read(&path)?;
    let h = at(&path, Header::parse(&bytes))?;
    let mut rgba = vec![0; h.pixels() * 4];
    at(&path, decode_into(&bytes, stage, threads(), &mut rgba))?;
    let image = Pixels {
        width: h.width,
        height: h.height,
        primaries: h.primaries,
        rgba,
    };
    write(&out, &if png { image.to_png()? } else { image.rgba })?;
    let mut report = summary(&h, bytes.len()).value("stage", stage);
    if let Some(dump) = dump {
        let latents = at(
            &path,
            NeuralDecoder::new(&bytes).and_then(|d| d.latents(stage, threads())),
        )?;
        let values: Vec<u8> = dump_order(&latents).flat_map(i32::to_le_bytes).collect();
        write(&dump, &values)?;
        report = report.value("latents", values.len() / 4);
    }
    Ok(report)
}

fn decode_lossless(mut args: Arguments) -> Result<Object, Failure> {
    use std::io::Read;
    let (path, out) = (args.next("file.kino")?, args.next("out.png|out.rgba")?);
    args.finish()?;
    let png = output_is_png(&out)?;
    let mut bytes = Vec::new();
    fs::File::open(&path)
        .and_then(|file| {
            file.take(LosslessImage::MAX_FILE_SIZE as u64 + 1)
                .read_to_end(&mut bytes)
        })
        .map_err(|e| format!("{path}: {e}"))?;
    let LosslessImage {
        width,
        height,
        rgba,
    } = LosslessImage::decode(&bytes).map_err(|e| format!("{path}: {e}"))?;
    let image = Pixels {
        width,
        height,
        primaries: 0,
        rgba,
    };
    write(&out, &if png { image.to_png()? } else { image.rgba })?;
    Ok(Object::default()
        .text("profile", "KNL1")
        .value("width", width)
        .value("height", height)
        .value("bytes", bytes.len()))
}

/// Planes `0..P` one after the other.
fn dump_order(latents: &Latents) -> impl Iterator<Item = i32> {
    latents.planes().iter().flatten().copied()
}

fn encode_flat(mut args: Arguments) -> Result<Object, Failure> {
    let (path, out) = (args.next("in.png")?, args.next("out.kino")?);
    let max_colors = args.option("max-colors")?.unwrap_or(256);
    args.finish()?;
    if !(1..=256).contains(&max_colors) {
        return Err("--max-colors must be 1..=256".into());
    }
    let source = Pixels::from_png(&path, &read(&path)?)?;
    let quantized = palette::build(&source.colors(), max_colors);
    let bytes = at(&path, palette::encode(&source, &quantized))?;

    // What the palette promises must be what a decoder produces.
    let decoded = at(&out, decode(&bytes))?;
    if quantized.exact && decoded != source.rgba {
        return Err(format!("{out}: the lossless round trip failed").into());
    }
    let error = pixels::error(
        &pixels::premultiplied(&source.rgba),
        &pixels::premultiplied(&decoded),
    );
    write(&out, &bytes)?;
    let h = at(&out, Header::parse(&bytes))?;
    let colors = at(&out, FlatImage::decode(&bytes))?.palette.len();
    Ok(summary(&h, bytes.len())
        .value("colors", colors)
        .value("lossless", quantized.exact)
        .value("max_error", error.max)
        .value("psnr", error.psnr()))
}

fn encode_alpha(mut args: Arguments) -> Result<Object, Failure> {
    let (path, neural) = (args.next("in.png")?, args.next("neural.kino")?);
    let out = args.next("out.kino")?;
    let levels = args.option("levels")?.unwrap_or(40);
    let smooth_iters: Option<u8> = args.option("smooth-iters")?;
    args.finish()?;
    if !(2..=255).contains(&levels) {
        return Err("--levels must be 2..=255".into());
    }
    let source = Pixels::from_png(&path, &read(&path)?)?;
    let colour = read(&neural)?;
    let h = at(&neural, Header::parse(&colour))?;
    if (h.width, h.height) != (source.width, source.height) {
        return Err(format!("{path} is not {}x{} like {neural}", h.width, h.height).into());
    }
    let alpha: Vec<u8> = source.rgba.chunks_exact(4).map(|c| c[3]).collect();
    let (levels, indices, exact) = palette::alpha_levels(&alpha, levels);
    let smooth_iters = smooth_iters.unwrap_or(if exact { 0 } else { 120 });
    let plane = AlphaPlane {
        levels,
        smooth_iters,
        indices,
    };
    let bytes = at(&neural, plane.attach(&colour))?;

    let decoded = at(&out, decode(&bytes))?;
    if at(&out, AlphaPlane::decode(&bytes))? != plane {
        return Err(format!("{out}: the alpha round trip failed").into());
    }
    write(&out, &bytes)?;
    let decoded: Vec<u8> = decoded.chunks_exact(4).map(|c| c[3]).collect();
    let error = pixels::error(&alpha, &decoded);
    let h = at(&out, Header::parse(&bytes))?;
    Ok(summary(&h, bytes.len())
        .value("alpha_bytes", bytes.len() - h.stage_end[2] as usize)
        .value("levels", plane.levels.len())
        .value("smooth_iters", smooth_iters)
        .value("lossless_alpha", error.max == 0)
        .value("max_error", error.max)
        .value("psnr", error.psnr()))
}

fn pack_state(mut args: Arguments) -> Result<Object, Failure> {
    let (path, out) = (args.next("state.kstate")?, args.next("out.kino")?);
    args.finish()?;
    let (image, alpha) = kstate::parse(&read(&path)?).map_err(|e| format!("{path}: {e}"))?;
    let mut bytes = at(&path, image.encode())?;
    if let Some(alpha) = &alpha {
        bytes = at(&path, alpha.attach(&bytes))?;
    }

    if let Some(expected) = &alpha {
        if at(&out, AlphaPlane::decode(&bytes))? != *expected {
            return Err(format!("{out}: alpha plane changed during packing").into());
        }
    }
    let report = verify::check(&out, &bytes, Some(&image))?;
    write(&out, &bytes)?;
    Ok(report.value("symbol_errors", 0))
}

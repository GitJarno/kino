//! Runs the `kino` binary on the golden vectors and on generated PNG files.

use kino_core::{AlphaPlane, FlatImage, Header, NeuralDecoder, Weights, decode};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::{env, fs, process};

fn vector(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/vectors")
        .join(name)
}

/// A directory of one test's output files, removed at its end.
struct Scratch(PathBuf);

impl Scratch {
    fn new(test: &str) -> Self {
        let path = env::temp_dir().join(format!("kino-cli-{test}-{}", process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        _ = fs::remove_dir_all(&self.0);
    }
}

fn kino(args: &[&dyn AsRef<Path>]) -> Output {
    let args = args.iter().map(|a| a.as_ref().as_os_str());
    Command::new(env!("CARGO_BIN_EXE_kino"))
        .args(args)
        .output()
        .unwrap()
}

/// Runs a command that must succeed and returns its report.
fn report(args: &[&dyn AsRef<Path>]) -> String {
    let output = kino(args);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

/// Runs a command that must fail and returns its message.
fn failure(args: &[&dyn AsRef<Path>]) -> String {
    let output = kino(args);
    assert_eq!((output.status.code(), output.stdout.len()), (Some(1), 0));
    String::from_utf8(output.stderr).unwrap()
}

fn has(report: &str, fields: &[&str]) {
    for field in fields {
        assert!(report.contains(field), "no {field} in {report}");
    }
}

fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) {
    let mut encoder = png::Encoder::new(fs::File::create(path).unwrap(), width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder
        .write_header()
        .unwrap()
        .write_image_data(rgba)
        .unwrap();
}

fn read_png(path: &Path) -> Vec<u8> {
    let decoder = png::Decoder::new(std::io::BufReader::new(fs::File::open(path).unwrap()));
    let mut reader = decoder.read_info().unwrap();
    let mut rgba = vec![0; reader.output_buffer_size().unwrap()];
    reader.next_frame(&mut rgba).unwrap();
    rgba
}

#[test]
fn info_and_verify_accept_every_vector() {
    let fields: [(&str, &[&str]); 4] = [
        (
            "u3_64x48",
            &[
                r#""profile":"U3+""#,
                r#""preview_head":true"#,
                r#""coded_planes":[7,6,5,4]"#,
            ],
        ),
        (
            "u2_67x53",
            &[
                r#""profile":"U2+""#,
                r#""width":67,"height":53"#,
                r#""q_ch":0"#,
            ],
        ),
        (
            "flat_64x48",
            &[
                r#""mode":"flat""#,
                r#""colors":24"#,
                r#""transparent":true"#,
            ],
        ),
        (
            "alpha_64x48",
            &[
                r#""mode":"neural+alpha""#,
                r#""levels":40,"smooth_iters":120"#,
            ],
        ),
    ];
    for (name, fields) in fields {
        let file = vector(&format!("{name}.kino"));
        has(&report(&[&"info", &file]), fields);
        has(&report(&[&"verify", &file]), &[r#""pixel_differences":0"#]);
    }
    let verified = report(&[&"verify", &vector("u3_64x48.kino")]);
    has(
        &verified,
        &[r#""symbol_differences":0"#, r#""clean_termination":true"#],
    );
}

#[test]
fn decode_reproduces_the_vectors() {
    let scratch = Scratch::new("decode");
    let (rgba, png, dump) = (
        scratch.path("o.rgba"),
        scratch.path("o.png"),
        scratch.path("o.i32"),
    );
    for name in ["u3_64x48", "u2_67x53", "flat_64x48", "alpha_64x48"] {
        let (file, want) = (
            vector(&format!("{name}.kino")),
            vector(&format!("{name}.rgba")),
        );
        let want = fs::read(want).unwrap();
        report(&[&"decode", &file, &rgba]);
        assert!(fs::read(&rgba).unwrap() == want, "{name}");
        report(&[&"decode", &file, &png]);
        assert!(read_png(&png) == want, "{name} as PNG");
    }
    let file = vector("u3_64x48.kino");
    report(&[
        &"decode",
        &file,
        &rgba,
        &"--stage",
        &"1",
        &"--dump-latents",
        &dump,
    ]);
    assert!(fs::read(&rgba).unwrap() == fs::read(vector("u3_64x48.stage1.rgba")).unwrap());
    report(&[&"decode", &file, &rgba, &"--dump-latents", &dump]);
    assert!(fs::read(&dump).unwrap() == fs::read(vector("u3_64x48.lat.bin")).unwrap());
}

#[test]
fn mistakes_are_reported_without_writing_output() {
    let scratch = Scratch::new("mistakes");
    let (out, damaged) = (scratch.path("o.png"), scratch.path("damaged.kino"));
    let file = vector("u3_64x48.kino");
    has(&failure(&[]), &["usage: kino"]);
    has(
        &failure(&[&"decode", &file, &out, &"--stages", &"1"]),
        &["unexpected argument '--stages'"],
    );
    has(
        &failure(&[&"decode", &file, &out, &"--stage", &"4"]),
        &["must be 1, 2 or 3"],
    );
    has(
        &failure(&[&"decode", &file, &out, &"--stage", &"x"]),
        &["invalid value 'x'"],
    );
    has(
        &failure(&[&"decode", &file, &scratch.path("o.jpg")]),
        &[".png or .rgba"],
    );

    let mut bytes = fs::read(&file).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    fs::write(&damaged, &bytes).unwrap();
    has(
        &failure(&[&"verify", &damaged]),
        &["damaged.kino", "did not finish cleanly"],
    );
    fs::write(&damaged, &bytes[..last]).unwrap();
    has(&failure(&[&"decode", &damaged, &out]), &["ends before"]);
    assert!(!out.exists());
}

#[test]
fn encode_flat_is_lossless_up_to_the_colour_limit() {
    let scratch = Scratch::new("flat");
    let (source, out) = (scratch.path("in.png"), scratch.path("out.kino"));
    let few: Vec<u8> = (0..60 * 40)
        .flat_map(|i| [i as u8 % 11 * 20, 0, 80, 255 - i as u8 % 3])
        .collect();
    write_png(&source, 60, 40, &few);
    let lossless = report(&[&"encode-flat", &source, &out]);
    has(
        &lossless,
        &[
            r#""lossless":true"#,
            r#""colors":33"#,
            r#""max_error":0,"psnr":null"#,
        ],
    );
    assert!(decode(&fs::read(&out).unwrap()).unwrap() == few);

    let limited = report(&[&"encode-flat", &source, &out, &"--max-colors", &"16"]);
    has(&limited, &[r#""lossless":false"#]);
    let image = FlatImage::decode(&fs::read(&out).unwrap()).unwrap();
    assert!(image.palette.len() <= 16);
    has(
        &failure(&[&"encode-flat", &source, &out, &"--max-colors", &"257"]),
        &["1..=256"],
    );
}

#[test]
fn encode_alpha_attaches_the_alpha_channel() {
    let scratch = Scratch::new("alpha");
    let (source, out) = (scratch.path("in.png"), scratch.path("out.kino"));
    let neural = vector("u2_67x53.kino");
    let with_alpha = |alpha: &dyn Fn(usize, usize) -> u8| {
        let pixel = |i: usize| [9, 9, 9, alpha(i % 67, i / 67)];
        write_png(
            &source,
            67,
            53,
            &(0..67 * 53).flat_map(pixel).collect::<Vec<_>>(),
        );
    };
    // A hard mask is exact and needs no smoothing.
    with_alpha(&|x, y| if (x / 9 + y / 7) % 2 == 0 { 255 } else { 0 });
    let hard = report(&[&"encode-alpha", &source, &neural, &out]);
    has(
        &hard,
        &[r#""levels":2,"smooth_iters":0,"lossless_alpha":true"#],
    );
    let (pixels, colour) = (
        decode(&fs::read(&out).unwrap()).unwrap(),
        vector("u2_67x53.rgba"),
    );
    for (i, (pixel, colour)) in pixels
        .chunks(4)
        .zip(fs::read(colour).unwrap().chunks(4))
        .enumerate()
    {
        let alpha = if (i % 67 / 9 + i / 67 / 7) % 2 == 0 {
            255
        } else {
            0
        };
        assert_eq!((&pixel[..3], pixel[3]), (&colour[..3], alpha));
    }
    // A ramp is quantized and smoothed.
    with_alpha(&|x, y| (x * 3 + y) as u8);
    let soft = report(&[&"encode-alpha", &source, &neural, &out, &"--levels", &"30"]);
    has(
        &soft,
        &[r#""levels":30,"smooth_iters":120,"lossless_alpha":false"#],
    );
    let options: [&dyn AsRef<Path>; 6] = [
        &"encode-alpha",
        &source,
        &neural,
        &out,
        &"--smooth-iters",
        &"7",
    ];
    has(&report(&options), &[r#""levels":40,"smooth_iters":7"#]);

    write_png(&source, 1, 1, &[0; 4]);
    has(
        &failure(&[&"encode-alpha", &source, &neural, &out]),
        &["is not 67x53"],
    );
}

/// Writes a decoded file in the documented `.kstate` layout.
fn kstate(bytes: &[u8]) -> Vec<u8> {
    let decoder = NeuralDecoder::new(bytes).unwrap();
    let Weights {
        b3,
        arm_bo,
        planes,
        r4b,
        tensors,
    } = decoder.weights();
    let mut out = b"KST1".to_vec();
    out.extend(&bytes[..32]);
    out.extend(
        decoder
            .layout()
            .unwrap()
            .states
            .iter()
            .flat_map(|n| n.to_le_bytes()),
    );
    out.extend(b3.iter().flat_map(|v| v.to_le_bytes()));
    out.extend(arm_bo.iter().flatten().flat_map(|v| v.to_le_bytes()));
    out.extend(planes.iter().flat_map(|p| [p.gain, p.bias as u8, p.floor]));
    if Header::parse(bytes)
        .unwrap()
        .has(kino_core::flags::HAS_PREVIEW_HEAD)
    {
        out.extend(r4b.iter().flat_map(|v| v.to_le_bytes()));
    }
    for t in tensors {
        out.extend([t.q_idx, t.lb_idx]);
        out.extend(t.q.iter().flat_map(|q| q.to_le_bytes()));
    }
    let latents = decoder.latents(3, 1).unwrap();
    out.extend(
        latents
            .planes()
            .iter()
            .flatten()
            .flat_map(|q| q.to_le_bytes()),
    );
    if let Ok(alpha) = AlphaPlane::decode(bytes) {
        out.extend([alpha.levels.len() as u8, alpha.smooth_iters]);
        out.extend(&alpha.levels);
        out.extend(&alpha.indices);
    }
    out
}

#[test]
fn pack_state_rebuilds_the_vectors_bit_for_bit() {
    let scratch = Scratch::new("pack");
    let (state, out) = (scratch.path("in.kstate"), scratch.path("out.kino"));
    for name in ["u3_64x48.kino", "u2_67x53.kino", "alpha_64x48.kino"] {
        let bytes = fs::read(vector(name)).unwrap();
        fs::write(&state, kstate(&bytes)).unwrap();
        has(
            &report(&[&"pack-state", &state, &out]),
            &[r#""symbol_errors":0"#],
        );
        assert!(fs::read(&out).unwrap() == bytes, "{name}");
    }
    let whole = kstate(&fs::read(vector("u3_64x48.kino")).unwrap());
    let cut = |n: usize, message: &str| {
        fs::write(&state, &whole[..n]).unwrap();
        has(&failure(&[&"pack-state", &state, &out]), &[message]);
    };
    cut(3, "inside the magic");
    cut(40, "inside the state counts");
    cut(200, "inside tensor");
    cut(whole.len() - 1, "inside latent plane 7 [2, 2]");
    fs::write(&state, [&whole[..], &[0]].concat()).unwrap();
    has(
        &failure(&[&"pack-state", &state, &out]),
        &["1 unexpected bytes"],
    );
}

#[test]
fn knl1_has_an_explicit_decoder_and_checks_before_writing() {
    let scratch = Scratch::new("decode-lossless");
    let file = vector("web/knl1_67x47.kino");
    let rgba = scratch.path("o.rgba");
    let png = scratch.path("o.png");
    let want = fs::read(vector("web/knl1_67x47.rgba")).unwrap();
    let json = report(&[&"decode-lossless", &file, &rgba]);
    has(&json, &[r#""profile":"KNL1""#, r#""width":67,"height":47"#]);
    assert!(fs::read(&rgba).unwrap() == want);
    report(&[&"decode-lossless", &file, &png]);
    assert!(read_png(&png) == want);
    let unused = scratch.path("unused.rgba");
    failure(&[&"decode", &file, &unused]);
    failure(&[&"decode-lossless", &vector("flat_64x48.kino"), &unused]);
    failure(&[&"decode-lossless", &file, &unused, &"--stage", &"1"]);
    let mut bytes = fs::read(&file).unwrap();
    bytes[16] ^= 1;
    let damaged = scratch.path("damaged.kino");
    fs::write(&damaged, &bytes).unwrap();
    has(
        &failure(&[&"decode-lossless", &damaged, &unused]),
        &["checksum"],
    );
    assert!(!unused.exists());
}

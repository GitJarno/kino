//! `.kstate`: a neural image as a trainer holds it, before entropy coding.
//!
//! All values are little-endian and packed without padding. `P` and the tensor list follow from
//! the header, exactly as in a `.kino` file (specification §2, §3 and §5).
//!
//! | Field | Type | Contents |
//! |---|---|---|
//! | `magic` | `[u8; 4]` | `"KST1"` |
//! | `header` | `[u8; 32]` | a `.kino` header with mode 0 or 2; the stage offsets are ignored |
//! | `states` | `[u16; 3]` | rANS states for stages 1, 2 and 3; `0` picks a number |
//! | `b3` | `[f32; 3]` | |
//! | `arm_bo0`, `arm_bo1` | `[i32; 4]` | `Q15` |
//! | `planes` | `P` × `(u8, i8, u8)` | `gain`, `bias`, `floor` of planes `0..P` |
//! | `r4b` | `[f32; 3]` | only with `HAS_PREVIEW_HEAD` |
//! | tensors | see below | every tensor of §5 item 3, in that order |
//! | latents | `[i32]` | planes `0..P` (`D1, D2, D3, LL`, coarse), each row-major |
//! | alpha | see below | only in mode 2 |
//!
//! A tensor is `q_idx: u8`, `lb_idx: u8` (`254` picks the cheapest scale) and all of its elements
//! as `[i32]`, quantized but not multiplied by the step. An alpha plane is `num_levels: u8`,
//! `smooth_iters: u8`, `levels: [u8; num_levels]` and one level index per pixel as `[u8; W * H]`.
//!
//! In Python, with `tensors` as `(q_idx, integer array)` pairs in canonical order:
//!
//! ```python
//! out = b"KST1" + header + struct.pack("<3H", 0, 0, 0)
//! out += struct.pack("<3f4i", *b3, *arm_bo0, *arm_bo1)
//! out += b"".join(struct.pack("<BbB", *p) for p in planes)
//! if preview: out += struct.pack("<3f", *r4b)
//! for q_idx, q in tensors: out += bytes([q_idx, 254]) + q.astype("<i4").tobytes()
//! for plane in latents: out += plane.astype("<i4").tobytes()
//! ```

use kino_core::{
    AlphaPlane, HEADER_LEN, Header, Latents, Mode, NeuralImage, PlaneParams, Tensor, Weights,
    flags, tensor_layout,
};

const MAGIC: &[u8] = b"KST1";

struct Fields<'a>(&'a [u8]);

impl<'a> Fields<'a> {
    /// The next `n` bytes, or an error that names the missing field.
    fn take(&mut self, n: usize, field: &str) -> Result<&'a [u8], String> {
        let (taken, rest) = self
            .0
            .split_at_checked(n)
            .ok_or_else(|| format!("the file ends inside {field}"))?;
        self.0 = rest;
        Ok(taken)
    }

    /// The next `n` 32-bit values.
    fn words(&mut self, n: usize, field: &str) -> Result<impl Iterator<Item = [u8; 4]>, String> {
        Ok(self
            .take(4 * n, field)?
            .chunks_exact(4)
            .map(|w| [w[0], w[1], w[2], w[3]]))
    }

    fn floats(&mut self, field: &str) -> Result<[f32; 3], String> {
        let mut out = [0.0; 3];
        for (v, word) in out.iter_mut().zip(self.words(3, field)?) {
            *v = f32::from_le_bytes(word);
        }
        Ok(out)
    }

    fn ints(&mut self, n: usize, field: &str) -> Result<Vec<i32>, String> {
        Ok(self.words(n, field)?.map(i32::from_le_bytes).collect())
    }
}

/// Parses a state into an image and, for mode 2, its alpha plane.
pub(crate) fn parse(bytes: &[u8]) -> Result<(NeuralImage, Option<AlphaPlane>), String> {
    let mut fields = Fields(bytes);
    if fields.take(4, "the magic")? != MAGIC {
        return Err("not a .kstate file".into());
    }
    let mut raw = fields.take(HEADER_LEN, "the header")?.to_vec();
    // Offsets that satisfy the parser, because a state has none.
    raw[20..].copy_from_slice(&[(HEADER_LEN as u32).to_le_bytes(); 3].concat());
    let mut header = Header::parse(&raw).map_err(|e| format!("header: {e}"))?;
    let transparent = match header.mode {
        Mode::Neural => false,
        Mode::NeuralAlpha => true,
        Mode::Flat => return Err("a state describes a neural image, not a flat one".into()),
    };
    header.mode = Mode::Neural;

    let states = fields.take(6, "the state counts")?;
    let states = [0, 2, 4].map(|i| u16::from_le_bytes([states[i], states[i + 1]]));
    let b3 = fields.floats("b3")?;
    let bo = fields.ints(4, "arm_bo")?;
    let geometry = header.geometry();
    let planes = fields.take(3 * geometry.planes(), "the plane parameters")?;
    let planes = planes.chunks_exact(3);
    let planes = planes
        .map(|p| PlaneParams {
            gain: p[0],
            bias: p[1] as i8,
            floor: p[2],
        })
        .collect();
    let r4b = if header.has(flags::HAS_PREVIEW_HEAD) {
        fields.floats("r4b")?
    } else {
        [0.0; 3]
    };

    let mut tensors = Vec::new();
    for spec in tensor_layout(&header) {
        let name = &format!("tensor {:?} [{}, {}]", spec.id, spec.rows, spec.cols);
        let descriptor = fields.take(2, name)?;
        let q = fields.ints(spec.rows * spec.cols, name)?;
        tensors.push(Tensor {
            id: spec.id,
            q_idx: descriptor[0],
            lb_idx: descriptor[1],
            q,
        });
    }
    let mut latents = Vec::new();
    for p in 0..geometry.planes() {
        let (w, h) = geometry.plane_dims(p);
        latents.push(fields.ints(w * h, &format!("latent plane {p} [{h}, {w}]"))?);
    }
    let alpha = if transparent {
        let counts = fields.take(2, "the alpha header")?;
        Some(AlphaPlane {
            levels: fields.take(counts[0].into(), "the alpha levels")?.to_vec(),
            smooth_iters: counts[1],
            indices: fields.take(header.pixels(), "the alpha indices")?.to_vec(),
        })
    } else {
        None
    };
    if !fields.0.is_empty() {
        return Err(format!("{} unexpected bytes at the end", fields.0.len()));
    }

    let arm_bo = [[bo[0], bo[1]], [bo[2], bo[3]]];
    let weights = Weights {
        b3,
        arm_bo,
        planes,
        r4b,
        tensors,
    };
    let latents = Latents::new(&geometry, latents).map_err(|e| e.to_string())?;
    Ok((
        NeuralImage {
            header,
            weights,
            latents,
            states,
        },
        alpha,
    ))
}

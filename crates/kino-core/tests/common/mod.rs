//! Deterministic synthetic images. Weights and latents are random but scaled so that the output
//! stays mostly inside the displayable range, where errors in any part of the network show.
#![allow(dead_code, reason = "each test binary uses a different part")]

use kino_core::{
    AUTO_SCALE, AlphaPlane, FlatImage, Header, Latents, NeuralImage, PlaneParams, Tensor, TensorId,
    TensorSpec, Weights, tensor_layout,
};

/// SplitMix64.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ self.0 >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ z >> 31
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// Uniform in `-n..=n`.
    pub fn spread(&mut self, n: i32) -> i32 {
        self.below(2 * n as u64 + 1) as i32 - n
    }

    /// Signed geometric with decay `decay / 256`.
    pub fn laplace(&mut self, decay: u64) -> i32 {
        let mut magnitude = 0;
        while self.below(256) < decay {
            magnitude += 1;
        }
        if self.below(2) == 0 {
            magnitude
        } else {
            -magnitude
        }
    }
}

fn tensor(rng: &mut Rng, spec: &TensorSpec) -> Tensor {
    use TensorId::*;
    // Step index and largest quantized magnitude.
    let (q_idx, limit) = match spec.id {
        Up => (13, 0),
        A2 => (7, 3),
        A1 => (9, 3),
        G2 => (9, 4),
        G1 => (11, 4),
        A2b | A1b | A0b => (8, 8),
        G2b | G1b | G0b => (7, 9),
        D2 => (8, 4),
        D1 | D0 => (10, 4),
        D2b | D1b | D0b | W2b | V2b | V1b => (12, 30),
        V2 => (6, 4),
        V1 => (9, 4),
        Atom => (11, 6),
        A0 | W2 => (10, 8),
        G0 => (11, 5),
        W3 => (11, 6),
        Ws => (12, 6),
        Dy => (9, 4),
        Dya => (11, 6),
        Dyab => (10, 6),
        R4 => (9, 4),
        ArmCW1 | ArmMW1 => (10, 4),
        ArmH0W2 | ArmH1W2 => (12, 12),
        IfceW => (10, 5),
        IfceB => (14, 100),
        ArmCB1 | ArmMB1 | ArmH0B2 | ArmH1B2 => (12, 40),
        ArmCSm | ArmMSm | ArmH0Wm | ArmH1Wm => (14, 12),
        ArmCSl | ArmMSl | ArmH0Wl | ArmH1Wl => (16, 24),
    };
    let mut q: Vec<i32> = (0..spec.rows * spec.cols)
        .map(|_| rng.spread(limit))
        .collect();
    if spec.id == Up {
        // An interpolation filter with some noise: the taps sum to about one.
        let taps = [-2, 4, 14, 62, 20, -10, 4, -1];
        q.iter_mut()
            .zip(taps.iter().cycle())
            .for_each(|(q, t)| *q = t + rng.spread(3));
    }
    if matches!(spec.id, G2b | G1b | G0b) {
        // Gates centred on one.
        q.iter_mut().for_each(|q| *q = 11 + *q / 2);
    }
    Tensor {
        id: spec.id,
        q_idx,
        lb_idx: AUTO_SCALE,
        q,
    }
}

/// A random neural image for `header`.
pub fn neural(header: Header, seed: u64) -> NeuralImage {
    let rng = &mut Rng(seed);
    let geometry = header.geometry();
    let weights = Weights {
        b3: [0.46, 0.5, 0.54],
        arm_bo: [[900, -2000], [-300, 1500]],
        planes: (0..geometry.planes())
            .map(|p| PlaneParams {
                gain: (90 + rng.below(160)) as u8,
                bias: (rng.spread(20) - if p < 3 { 10 } else { 0 }) as i8,
                floor: rng.below(30) as u8,
            })
            .collect(),
        r4b: if header.has(kino_core::flags::HAS_PREVIEW_HEAD) {
            [0.45, 0.5, 0.52]
        } else {
            [0.0; 3]
        },
        tensors: tensor_layout(&header)
            .iter()
            .map(|spec| tensor(rng, spec))
            .collect(),
    };
    let planes = (0..geometry.planes())
        .map(|p| {
            let (w, h) = geometry.plane_dims(p);
            let decay = [70, 80, 90, 170].get(p).copied().unwrap_or(200);
            let mut plane: Vec<i32> = (0..w * h).map(|_| rng.laplace(decay)).collect();
            // Outliers that take several escape symbols.
            if w * h > 200 {
                for magnitude in [37, -53] {
                    plane[rng.below((w * h) as u64) as usize] = magnitude;
                }
            }
            plane
        })
        .collect();
    let latents = Latents::new(&geometry, planes).unwrap();
    NeuralImage {
        header,
        weights,
        latents,
        states: [0; 3],
    }
}

/// Replaces the latent at raster index `at` of plane `p`.
pub fn set_latent(image: &mut NeuralImage, p: usize, at: usize, value: i32) {
    let mut planes = image.latents.planes().to_vec();
    planes[p][at] = value;
    image.latents = Latents::new(&image.header.geometry(), planes).unwrap();
}

/// A user-interface-like palette image: panels, a gradient strip, text-like dots and noise.
pub fn flat(width: u16, height: u16, transparent: bool, seed: u64) -> FlatImage {
    let mut rng = Rng(seed);
    let palette = (0..24u8)
        .map(|i| {
            let alpha = if transparent && i % 5 == 0 {
                i * 10
            } else {
                255
            };
            [i * 10, 255 - i * 9, i.wrapping_mul(37), alpha]
        })
        .collect();
    let (w, h) = (usize::from(width), usize::from(height));
    let indices = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            if y < h / 6 {
                (x * 12 / w) as u8
            } else if (x / 3 + y / 5) % 7 == 0 && x % 3 < 2 && y > h / 3 {
                13
            } else if rng.below(60) == 0 {
                rng.below(24) as u8
            } else {
                14 + (x * 2 / w + y * 3 / h) as u8
            }
        })
        .collect();
    FlatImage {
        width,
        height,
        primaries: 0,
        palette,
        indices,
    }
}

/// A hard-edged clear corner next to a soft circular shadow, quantized to `levels` values.
pub fn alpha(width: u16, height: u16, levels: usize, smooth_iters: u8) -> AlphaPlane {
    let (w, h) = (i64::from(width), i64::from(height));
    let steps = levels as i64 - 1;
    let values = (0..=steps)
        .map(|k| ((k * 255 + steps / 2) / steps) as u8)
        .collect();
    let indices = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            if x < w / 5 && y < h / 3 {
                return 0;
            }
            // Squared distance from the centre, 0 at the centre and `steps` far away.
            let (dx, dy) = (2 * x + 1 - w, 2 * y + 1 - h);
            let distance = (dx * dx * h * h + dy * dy * w * w) * steps * 5 / (4 * w * w * h * h);
            (steps - distance.clamp(0, steps)) as u8
        })
        .collect();
    AlphaPlane {
        levels: values,
        smooth_iters,
        indices,
    }
}

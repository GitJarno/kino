//! A second decoder for neural files, transcribed from the specification section by section.
//!
//! It shares no code with the crate and favours closeness to the text over speed: contexts are
//! gathered straight from whole planes, integer steps use `i64`, tables come from the platform's
//! `exp`, and synthesis evaluates every pixel independently in `f64`.

use std::collections::HashMap;

pub struct Reference {
    w: i64,
    h: i64,
    s: usize,
    q_ch: usize,
    flags: u8,
    arm_h: [usize; 2],
    tile_w: i64,
    b3: Vec<f64>,
    r4b: Vec<f64>,
    bo: [[i64; 2]; 2],
    /// `(gain, bias, floor)` per plane.
    planes: Vec<(i64, i64, usize)>,
    /// Quantized elements and step size index by name.
    tensors: HashMap<&'static str, (Vec<i64>, u32)>,
    /// `w1, b1, sm, sl, w2, b2, wm, wl` of the causal and the detail net, in `Q7` or `Q8`.
    nets: [[Vec<i64>; 8]; 2],
    ifce_w: Vec<i64>,
    ifce_b: Vec<i64>,
    /// Decoded latents of the stages read so far.
    pub q: Vec<Vec<i64>>,
}

struct State {
    st: u32,
    pos: usize,
    end: usize,
}

fn u16_at(b: &[u8], at: usize) -> usize {
    b[at] as usize | (b[at + 1] as usize) << 8
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    (u16_at(b, at) | u16_at(b, at + 2) << 16) as u32
}

fn f32_at(b: &[u8], at: usize) -> f64 {
    f32::from_bits(u32_at(b, at)).into()
}

// §4.1

fn ib(i: usize) -> f64 {
    (-(-26.0 + i as f64) / 8.0).exp()
}

fn laplace(i: usize, j: usize) -> (u32, u32) {
    let d = (j as f64 - 16.0) / 32.0;
    let f = |x: f64| (0.5 * (-x * ib(i)).exp() * 4096.0 + 0.5).floor() as u32;
    let below = f(0.5 + d).clamp(1, 4094);
    (below, f(0.5 - d).max(1).min(4095 - below))
}

fn geometric(i: usize) -> Vec<u32> {
    let qr = ((-ib(i)).exp().min(0.996) * 4096.0 + 0.5)
        .floor()
        .clamp(0.0, 4080.0) as i64;
    let pn = (4096 - qr).max(1);
    let (mut rem, mut gc) = (4081, vec![0]);
    for s in 0..14 {
        let t = ((rem * pn + 2048) >> 12).min(rem);
        rem -= t;
        gc.push(gc[s] + t as u32 + 1);
    }
    gc.push(gc[14] + rem as u32 + 1);
    gc
}

// §4.2

impl State {
    fn advance(&mut self, words: &[u8], freq: u32, cum: u32) {
        self.st = freq * (self.st >> 12) + (self.st & 4095) - cum;
        if self.st < 65536 && self.pos < self.end {
            self.st = self.st << 16 | u16_at(words, 2 * self.pos) as u32;
            self.pos += 1;
        }
    }

    fn signed(&mut self, words: &[u8], (below, above): (u32, u32), gc: &[u32]) -> i64 {
        let f0 = 4096 - below - above;
        let c = self.st & 4095;
        let negative = if c < f0 {
            self.advance(words, f0, 0);
            return 0;
        } else if c < f0 + below {
            self.advance(words, below, f0);
            true
        } else {
            self.advance(words, above, f0 + below);
            false
        };
        let mut mag = 0;
        loop {
            let c = self.st & 4095;
            let k = (0..15).rev().find(|&k| gc[k] <= c).unwrap();
            self.advance(words, gc[k + 1] - gc[k], gc[k]);
            if k < 14 {
                mag += k as i64 + 1;
                break;
            }
            mag += 14;
        }
        if negative { -mag } else { mag }
    }
}

// §4.3

fn rs(x: i64, s: i64) -> i64 {
    (x + (1 << (s - 1))) >> s
}

fn hsw(z: i64) -> i64 {
    (z * (z + 384).clamp(0, 768) + 384).div_euclid(768)
}

fn soft(r: i64) -> i64 {
    (r.min(8191) << 8) / (2048 + r.min(8191))
}

fn clip(v: i64) -> i64 {
    v.clamp(-4096, 4096)
}

impl Reference {
    // §2 and §5

    /// Parses the header and weights and decodes the latents of stages `1..=max_stage`.
    pub fn decode(b: &[u8], max_stage: usize) -> Self {
        assert_eq!(&b[..5], b"KNP3\x01");
        let (flags, s, q_ch, h_ch, f_ch) = (
            b[6],
            b[7] as usize,
            b[12] as usize,
            b[13] as usize,
            b[14] as usize,
        );
        let p = s + 2;
        let mut at = 32;
        let floats = |at: &mut usize| -> Vec<f64> {
            *at += 12;
            (0..3).map(|i| f32_at(b, *at - 12 + 4 * i)).collect()
        };
        let b3 = floats(&mut at);
        let bo = [0, 1].map(|n| [0, 1].map(|k| i64::from(u32_at(b, at + 8 * n + 4 * k) as i32)));
        at += 16;
        let planes = (0..p)
            .map(|i| {
                let t = &b[at + 3 * i..];
                (i64::from(t[0]), i64::from(t[1] as i8), t[2] as usize)
            })
            .collect();
        at += 3 * p;
        let r4b = if flags & 1 != 0 {
            floats(&mut at)
        } else {
            vec![0.0; 3]
        };

        let (n2, a0, a1) = (s - 2, (b[15] & 15) as usize * 4, (b[15] >> 4) as usize * 4);
        let quarter = if q_ch > 0 { 8 } else { 0 };
        let i1 = if flags & 0x20 != 0 { 4 } else { 4 + n2 } + quarter;
        let mut order = vec![("up", n2 * 8)];
        if q_ch > 0 {
            order.extend([
                ("a2", q_ch * n2),
                ("a2b", q_ch),
                ("g2", q_ch * n2),
                ("g2b", q_ch),
            ]);
            order.extend([
                ("d2", q_ch * 25),
                ("d2b", q_ch),
                ("v2", 8 * q_ch),
                ("v2b", 8),
            ]);
        }
        order.extend([
            ("a1", h_ch * i1),
            ("a1b", h_ch),
            ("g1", h_ch * i1),
            ("g1b", h_ch),
        ]);
        order.extend([
            ("d1", h_ch * 25),
            ("d1b", h_ch),
            ("v1", 8 * h_ch),
            ("v1b", 8),
        ]);
        order.extend([("atom", 144), ("a0", f_ch * 12), ("a0b", f_ch)]);
        if flags & 0x10 != 0 {
            order.extend([("g0", f_ch * 8), ("g0b", f_ch)]);
        }
        order.extend([
            ("d0", f_ch * 9),
            ("d0b", f_ch),
            ("w2", 8 * f_ch),
            ("w2b", 8),
            ("w3", 24),
        ]);
        order.extend([("ws", 36), ("dy", 36), ("dya", 32), ("dyab", 4)]);
        if flags & 1 != 0 {
            order.push(("r4", 3 * (n2 + quarter)));
        }
        order.extend([("c.w1", 22 * a0), ("c.b1", a0), ("c.sm", 22), ("c.sl", 22)]);
        order.extend([("c.w2", a0 * a0), ("c.b2", a0), ("c.wm", a0), ("c.wl", a0)]);
        order.extend([("m.w1", 10 * a1), ("m.b1", a1), ("m.sm", 10), ("m.sl", 10)]);
        order.extend([("m.w2", a1 * a1), ("m.b2", a1), ("m.wm", a1), ("m.wl", a1)]);
        order.extend([("ifce_w", 3 * p * (p - 1) / 2), ("ifce_b", 3 * p)]);

        let descriptors = &b[at..at + 2 * order.len()];
        at += 2 * order.len();
        let mut state = State {
            st: u32_at(b, at),
            pos: 0,
            end: u32_at(b, at + 4) as usize,
        };
        let words = &b[at + 8..];
        let mut tensors = HashMap::new();
        for (&(name, n), d) in order.iter().zip(descriptors.chunks(2)) {
            let q = if d[1] == 255 {
                vec![0; n]
            } else {
                let i = d[1] as usize;
                let side = (0.5 * (-0.5 * ib(i)).exp() * 4096.0 + 0.5)
                    .floor()
                    .clamp(1.0, 2047.0);
                let (side, gc) = (side as u32, geometric(i));
                (0..n)
                    .map(|_| state.signed(words, (side, side), &gc))
                    .collect()
            };
            tensors.insert(name, (q, u32::from(d[0])));
        }
        assert_eq!(
            (state.st, state.pos),
            (0, state.end),
            "weight stream termination"
        );

        let mut file = Self {
            w: u16_at(b, 8) as i64,
            h: u16_at(b, 10) as i64,
            s,
            q_ch,
            flags,
            arm_h: [a0, a1],
            tile_w: u16_at(b, 16) as i64,
            b3,
            r4b,
            bo,
            planes,
            tensors,
            nets: Default::default(),
            ifce_w: Vec::new(),
            ifce_b: Vec::new(),
            q: Vec::new(),
        };
        file.nets = [
            [
                "c.w1", "c.b1", "c.sm", "c.sl", "c.w2", "c.b2", "c.wm", "c.wl",
            ],
            [
                "m.w1", "m.b1", "m.sm", "m.sl", "m.w2", "m.b2", "m.wm", "m.wl",
            ],
        ]
        .map(|names| names.map(|name| file.int(name)));
        (file.ifce_w, file.ifce_b) = (file.int("ifce_w"), file.int("ifce_b"));
        file.q = (0..p)
            .map(|p| {
                let (w, h) = file.dims(file.scale(p));
                vec![0; (w * h) as usize]
            })
            .collect();
        let mut start = at + 8 + 2 * state.end;
        for stage in 1..=max_stage {
            let end = u32_at(b, 16 + 4 * stage) as usize;
            file.stage(&b[start..end], stage);
            start = end;
        }
        file
    }

    /// An integer ARM tensor in `Q7` or `Q8`.
    fn int(&self, name: &str) -> Vec<i64> {
        let q7 = name.ends_with("w1") || name.ends_with("w2") || name.starts_with("ifce");
        let (q, q_idx) = &self.tensors[name];
        let shift = if q7 { 7 } else { 8 } - q_idx / 2;
        q.iter().map(|q| q << shift).collect()
    }

    /// A synthesis tensor.
    fn float(&self, name: &str) -> Vec<f64> {
        let (q, q_idx) = &self.tensors[name];
        let step =
            0.5f64.powi((q_idx >> 1) as i32) * if q_idx & 1 == 1 { 0.5f64.sqrt() } else { 1.0 };
        q.iter()
            .map(|&q| f64::from((q as f64 * step) as f32))
            .collect()
    }

    // §3

    fn dims(&self, s: usize) -> (i64, i64) {
        (0..s).fold((self.w, self.h), |(w, h), _| ((w + 1) >> 1, (h + 1) >> 1))
    }

    fn scale(&self, p: usize) -> usize {
        [1, 1, 1, 1].get(p).copied().unwrap_or(p.wrapping_sub(2))
    }

    /// Latent `(x, y)` of plane `p` as a clamped `Q6` value.
    fn q6(&self, p: usize, x: i64, y: i64) -> i64 {
        let (w, _) = self.dims(self.scale(p));
        clip(self.q[p][(y * w + x) as usize] << (6 - self.scale(p).min(4)))
    }

    // §4.3

    /// Rounded mean, fractional offset index and log-scale index.
    fn predict(&self, p: usize, c: &[i64]) -> (i64, usize, usize) {
        let a = self.arm_h[usize::from(p < 3)];
        let [w1, b1, sm, sl, w2, b2, wm, wl] = &self.nets[usize::from(p < 3)];
        let ni = c.len();
        let h1: Vec<i64> = (0..a)
            .map(|j| {
                hsw(rs(
                    (0..ni).map(|i| c[i] * w1[i * a + j]).sum::<i64>() + (b1[j] << 5),
                    6,
                ))
            })
            .collect();
        let h2: Vec<i64> = (0..a)
            .map(|j| {
                let sum = (0..a).map(|i| h1[i] * w2[i * a + j]).sum::<i64>();
                h1[j] + hsw(rs(sum + (b2[j] << 6), 7))
            })
            .collect();
        let dot = |x: &[i64], w: &[i64]| x.iter().zip(w).map(|(x, w)| x * w).sum::<i64>();
        let bo = self.bo[usize::from(p < 3)];
        let m_raw = bo[0] + 2 * dot(c, sm) + dot(&h2, wm);
        let l_raw = bo[1] + 2 * dot(c, sl) + dot(&h2, wl);
        let (gain, bias, _) = self.planes[p];
        let k_sh = 17 - self.scale(p).min(4);
        let mu = (m_raw * gain + (1 << (k_sh - 1))) >> k_sh;
        let mi = (mu + 16) >> 5;
        let lb = (((l_raw + (bias << 10) + 2048) >> 12) + 26).clamp(0, 58);
        (mi, (mu - (mi << 5) + 16) as usize, lb as usize)
    }

    // §4.4.1

    fn ifce(&self, p: usize, x: i64, y: i64) -> [i64; 3] {
        let (w, b, n) = (&self.ifce_w, &self.ifce_b, self.s + 2);
        let off: usize = (0..p).map(|pp| (n - 1 - pp) * 3).sum();
        [0, 1, 2].map(|k| {
            let mut f = b[3 * p + k] << 6;
            for q in p + 1..n {
                let sh = self.scale(q) - self.scale(p);
                let (wq, hq) = self.dims(self.scale(q));
                let z = self.q6(q, (x >> sh).min(wq - 1), (y >> sh).min(hq - 1));
                f += z * w[off + 3 * (q - p - 1) + k];
            }
            rs(f, 7)
        })
    }

    // §4.4.2

    fn tile_width(&self, p: usize) -> i64 {
        match self.scale(p) {
            1 => self.tile_w,
            2 => self.tile_w.min(256),
            3 => self.tile_w.min(128),
            _ => self.tile_w.min(64),
        }
    }

    fn causal_inputs(&self, p: usize, x: i64, y: i64) -> Vec<i64> {
        const TAPS: [(i64, i64); 12] = [
            (-1, 0),
            (0, -1),
            (-1, -1),
            (1, -1),
            (-2, 0),
            (0, -2),
            (-2, -1),
            (2, -1),
            (-1, -2),
            (1, -2),
            (-3, 0),
            (0, -3),
        ];
        let (w, _) = self.dims(self.scale(p));
        let tw = self.tile_width(p);
        let (tb, r) = (y / 128, y % 128);
        let u = x + 3 * r;
        let (tc, t) = (u / tw, u % tw);
        let mut c: Vec<i64> = TAPS
            .iter()
            .map(|(dx, dy)| {
                let r2 = (r + dy).max(0);
                let xs = tc * tw - 3 * r2;
                let f_min = (-xs).max(0);
                let e_max = (tw - 1).min(w - 1 - xs);
                let t3 = (t + dx + 3 * dy).clamp(f_min, e_max.max(f_min));
                let valid = e_max >= f_min && t3 < t;
                if valid {
                    self.q6(p, xs + t3, tb * 128 + r2)
                } else {
                    0
                }
            })
            .collect();
        if p == self.s + 1 {
            c.extend([0; 5]);
        } else {
            let (wq, hq) = self.dims(self.scale(p) + 1);
            let (px, py) = (x >> 1, y >> 1);
            let (mx, my) = (2 * (x & 1) - 1, 2 * (y & 1) - 1);
            let tap = |x: i64, y: i64| self.q6(p + 1, x.clamp(0, wq - 1), y.clamp(0, hq - 1));
            let p0 = tap(px, py);
            c.push(p0);
            for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                c.push(clip(tap(px + mx * dx, py + my * dy) - p0));
            }
        }
        c.extend(self.ifce(p, x, y));
        let d = |i: usize, j: usize| (c[i] - c[j]).abs();
        let act12 = 2 * d(0, 1) + 2 * d(0, 2) + 2 * d(1, 2) + 2 * d(1, 3) + d(0, 4) + d(1, 5);
        let act12 = act12 + c[0].abs() + c[1].abs();
        let parent = 2 * c[13].abs() + 2 * c[14].abs() + 2 * c[15].abs() + 2 * c[16].abs();
        c.extend([soft(act12), soft(parent)]);
        c
    }

    // §4.4.3

    fn detail_inputs(&self, p: usize, x: i64, y: i64) -> Vec<i64> {
        let (w, h) = self.dims(1);
        let at = |plane: Option<usize>, dx: i64, dy: i64| {
            plane.map_or(0, |q| {
                self.q6(q, (x + dx).clamp(0, w - 1), (y + dy).clamp(0, h - 1))
            })
        };
        let l = |dx, dy| at(Some(3), dx, dy);
        let mut c = self.ifce(p, x, y).to_vec();
        c.push(soft(4 * (l(-1, 0) - l(1, 0)).abs()));
        c.push(soft(4 * (l(0, -1) - l(0, 1)).abs()));
        let cross = [(-1, 0), (1, 0), (0, -1), (0, 1)];
        c.push(soft(
            cross
                .iter()
                .map(|&(dx, dy)| 2 * (l(0, 0) - l(dx, dy)).abs())
                .sum(),
        ));
        for plane in [(p < 2).then_some(p + 1), (p == 0).then_some(p + 2)] {
            let d = |(dx, dy): (i64, i64)| at(plane, dx, dy).abs();
            c.push(soft(8 * d((0, 0))));
            let diagonal = [(-1, -1), (1, -1), (-1, 1), (1, 1)];
            c.push(soft(
                4 * cross.map(d).iter().sum::<i64>() + 3 * diagonal.map(d).iter().sum::<i64>(),
            ));
        }
        c
    }

    // §6

    fn stage(&mut self, b: &[u8], stage: usize) {
        let (m, skip, mean) = (u16_at(b, 0), u16_at(b, 2), u16_at(b, 4) as i64);
        let mut at = 6 + 4 * m;
        let mut pos = 0;
        let mut states: Vec<State> = (0..m)
            .map(|i| {
                let d = b[at] as i8;
                at += 1;
                let len = if d == -128 {
                    at += 2;
                    u16_at(b, at - 2)
                } else {
                    (mean + i64::from(d)) as usize
                };
                pos += len;
                State {
                    st: u32_at(b, 6 + 4 * i),
                    pos: pos - len,
                    end: pos,
                }
            })
            .collect();
        let words = &b[at..];
        assert_eq!(words.len(), 2 * pos);

        let gc: Vec<Vec<u32>> = (0..96).map(geometric).collect();
        let planes: Vec<usize> = match stage {
            1 => (4..self.s + 2).rev().collect(),
            2 => vec![3],
            _ => vec![2, 1, 0],
        };
        for (k, p) in planes.into_iter().enumerate() {
            if skip >> k & 1 == 1 {
                continue;
            }
            let (w, h) = self.dims(self.scale(p));
            let floor = self.planes[p].2;
            let mut code = |file: &mut Self, state: usize, x: i64, y: i64| {
                let c = if p >= 3 {
                    file.causal_inputs(p, x, y)
                } else {
                    file.detail_inputs(p, x, y)
                };
                let (mi, d, lb) = file.predict(p, &c);
                let value = mi + states[state].signed(words, laplace(lb, d), &gc[lb.max(floor)]);
                file.q[p][(y * w + x) as usize] = value;
            };
            if p >= 3 {
                let tw = self.tile_width(p);
                let nc = (w + 3 * 127 + tw - 1) / tw;
                let nr = (h + 127) / 128;
                let share = (m as i64 / (nc * nr)).min(128);
                let s_tile = (0..8)
                    .map(|k| 1 << k)
                    .filter(|&n| n <= share)
                    .max()
                    .unwrap();
                for ti in 0..nc * nr {
                    let (tb, tc) = (ti / nc, ti % nc);
                    for t in 0..tw {
                        for r in 0..128.min(h - tb * 128) {
                            let x = tc * tw + t - 3 * r;
                            if (0..w).contains(&x) {
                                code(self, (ti * s_tile + r % s_tile) as usize, x, tb * 128 + r);
                            }
                        }
                    }
                }
            } else {
                for k in 0..w * h {
                    code(self, k as usize % m, k % w, k / w);
                }
            }
        }
        for s in &states {
            assert_eq!((s.st, s.pos), (0, s.end), "stage {stage} termination");
        }
    }

    // §7

    /// Final colour of every pixel, after dithering and clamping, scaled to 0..=255.
    pub fn render(&self, preview: bool) -> Vec<[f64; 3]> {
        let hs = |x: f64| x * (x + 3.0).clamp(0.0, 6.0) / 6.0;
        let p = self.s + 2;
        let norm = |s: usize| 0.5f64.powi(s.min(4) as i32);

        // A map is indexed [channel][y * w + x]; reads clamp to the edge.
        struct Map {
            w: i64,
            h: i64,
            c: Vec<Vec<f64>>,
        }
        impl Map {
            fn at(&self, c: usize, x: i64, y: i64) -> f64 {
                self.c[c][(y.clamp(0, self.h - 1) * self.w + x.clamp(0, self.w - 1)) as usize]
            }
            fn bilinear(&self, c: usize, x: i64, y: i64, (w, h): (i64, i64)) -> f64 {
                let u = (x as f64 + 0.5) / w as f64 * self.w as f64 - 0.5;
                let v = (y as f64 + 0.5) / h as f64 * self.h as f64 - 0.5;
                let (x0, y0) = (u.floor(), v.floor());
                let (fx, fy) = (u - x0, v - y0);
                let (x0, y0) = (x0 as i64, y0 as i64);
                (self.at(c, x0, y0) * (1.0 - fx) + self.at(c, x0 + 1, y0) * fx) * (1.0 - fy)
                    + (self.at(c, x0, y0 + 1) * (1.0 - fx) + self.at(c, x0 + 1, y0 + 1) * fx) * fy
            }
        }
        let new = |(w, h): (i64, i64), c: usize, f: &dyn Fn(usize, i64, i64) -> f64| Map {
            w,
            h,
            c: (0..c)
                .map(|c| (0..w * h).map(|i| f(c, i % w, i / w)).collect())
                .collect(),
        };
        // `m * x + b` for the matrix `m` with as many columns as `x` has channels.
        let mix = |m: &[f64], b: &[f64], o: usize, x: &[f64]| {
            b[o] + x
                .iter()
                .enumerate()
                .map(|(i, x)| m[o * x_len(m, b) + i] * x)
                .sum::<f64>()
        };
        fn x_len(m: &[f64], b: &[f64]) -> usize {
            m.len() / b.len()
        }

        // §7.1
        let latent = |p: usize| {
            let s = self.scale(p);
            new(self.dims(s), 1, &|_, x, y| {
                self.q[p][(y * self.dims(s).0 + x) as usize] as f64 * norm(s)
            })
        };
        let up = self.float("up");
        let upsample = |cur: &Map, s: usize| {
            let k = &up[(s - 2) * 8..][..8];
            let (w_out, h_out) = self.dims(s - 1);
            let weights = |v: i64, j: usize| if v & 1 == 1 { k[7 - j] } else { k[j] };
            let base = |v: i64| (v >> 1) + if v & 1 == 1 { -3 } else { -4 };
            let wide = new((w_out, cur.h), cur.c.len(), &|c, x, y| {
                (0..8)
                    .map(|j| weights(x, j) * cur.at(c, base(x) + j as i64, y))
                    .sum()
            });
            new((w_out, h_out), cur.c.len(), &|c, x, y| {
                (0..8)
                    .map(|j| weights(y, j) * wide.at(c, x, base(y) + j as i64))
                    .sum()
            })
        };
        let mut lin2 = latent(p - 1);
        for s in (3..self.s).rev() {
            let up = upsample(&lin2, s);
            lin2 = latent(s + 1);
            lin2.c.extend(up.c);
        }

        // One gated stage with a 5x5 depthwise residual (§7.2 and §7.3).
        let stage = |x: &Map, n: &str| {
            let t = |name: &str| self.float(&format!("{name}{n}"));
            let b = |name: &str| self.float(&format!("{name}{n}b"));
            let (a, ab, g, gb) = (t("a"), b("a"), t("g"), b("g"));
            let (d, db, v, vb) = (t("d"), b("d"), t("v"), b("v"));
            let size = (x.w, x.h);
            let input =
                |px: i64, py: i64| (0..x.c.len()).map(|c| x.at(c, px, py)).collect::<Vec<_>>();
            let t = new(size, ab.len(), &|c, px, py| {
                let x = input(px, py);
                hs(mix(&a, &ab, c, &x)) * mix(&g, &gb, c, &x)
            });
            let h = new(size, ab.len(), &|c, x, y| {
                let sum: f64 = (-2..=2)
                    .flat_map(|dy| (-2..=2).map(move |dx| (dx, dy)))
                    .map(|(dx, dy)| {
                        d[c * 25 + ((dy + 2) * 5 + dx + 2) as usize] * t.at(c, x + dx, y + dy)
                    })
                    .sum();
                t.at(c, x, y) + hs(sum + db[c])
            });
            new(size, 8, &|c, x, y| {
                mix(
                    &v,
                    &vb,
                    c,
                    &(0..h.c.len()).map(|i| h.at(i, x, y)).collect::<Vec<_>>(),
                )
            })
        };
        let f_q = (self.q_ch > 0).then(|| stage(&lin2, "2"));

        let size = (self.w, self.h);
        if preview {
            let mut pv_in = Map {
                w: lin2.w,
                h: lin2.h,
                c: lin2.c.clone(),
            };
            pv_in.c.extend(f_q.iter().flat_map(|f| f.c.clone()));
            let r4 = self.float("r4");
            let rgb_q = new((lin2.w, lin2.h), 3, &|c, x, y| {
                mix(
                    &r4,
                    &self.r4b,
                    c,
                    &pv_in
                        .c
                        .iter()
                        .map(|p| p[(y * lin2.w + x) as usize])
                        .collect::<Vec<_>>(),
                )
            });
            return (0..self.w * self.h)
                .map(|i| {
                    let (x, y) = (i % self.w, i / self.w);
                    [0, 1, 2].map(|c| self.finish(rgb_q.bilinear(c, x, y, size), x, y, c))
                })
                .collect();
        }

        // §7.3
        let mut own1 = latent(0);
        (1..4).for_each(|p| own1.c.extend(latent(p).c));
        let mut x1 = Map {
            w: own1.w,
            h: own1.h,
            c: own1.c.clone(),
        };
        if self.flags & 0x20 == 0 {
            x1.c.extend(upsample(&lin2, 2).c);
        }
        if let Some(f_q) = &f_q {
            let half = (own1.w, own1.h);
            x1.c.extend(new(half, 8, &|c, x, y| f_q.bilinear(c, x, y, half)).c);
        }
        let f_h = stage(&x1, "1");
        let (dya, dyab) = (self.float("dya"), self.float("dyab"));
        let a_h = new((f_h.w, f_h.h), 4, &|c, x, y| {
            mix(
                &dya,
                &dyab,
                c,
                &(0..8).map(|i| f_h.at(i, x, y)).collect::<Vec<_>>(),
            )
        });

        // §7.4, on a canvas extended by 2 whose sample (X, Y) is stored at (X + 2, Y + 2).
        let canvas = (self.w + 4, self.h + 4);
        let atom = self.float("atom");
        let x0 = new(canvas, 12, &|m, cx, cy| {
            let (x, y) = (cx - 2, cy - 2);
            if m >= 4 {
                return f_h.bilinear(m - 4, x, y, size);
            }
            let mut z = 0.0;
            for ty in (-3..=2).filter(|ty| (y + ty) % 2 == 0) {
                for tx in (-3..=2).filter(|tx| (x + tx) % 2 == 0) {
                    z += atom[m * 36 + ((ty + 3) * 6 + tx + 3) as usize]
                        * own1.at(m, (x + tx) >> 1, (y + ty) >> 1);
                }
            }
            z
        });
        let inputs = |x: i64, y: i64| (0..12).map(|c| x0.at(c, x, y)).collect::<Vec<_>>();
        let gated = self.flags & 0x10 != 0;
        let (a0, a0b) = (self.float("a0"), self.float("a0b"));
        let (g0, g0b) = if gated {
            (self.float("g0"), self.float("g0b"))
        } else {
            Default::default()
        };
        let t = new(canvas, a0b.len(), &|c, x, y| {
            let x0 = inputs(x, y);
            let gate = if gated {
                mix(&g0, &g0b, c, &x0[4..])
            } else {
                1.0
            };
            hs(mix(&a0, &a0b, c, &x0)) * gate
        });
        let (d0, d0b) = (self.float("d0"), self.float("d0b"));
        let h = new(canvas, a0b.len(), &|c, x, y| {
            let mut sum = d0b[c];
            for (dx, dy) in (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (dx, dy))) {
                sum += d0[c * 9 + ((dy + 1) * 3 + dx + 1) as usize] * t.at(c, x + dx, y + dy);
            }
            t.at(c, x, y) + hs(sum)
        });
        let (w2, w2b, w3, ws) = (
            self.float("w2"),
            self.float("w2b"),
            self.float("w3"),
            self.float("ws"),
        );
        let e = new(canvas, 8, &|c, x, y| {
            hs(mix(
                &w2,
                &w2b,
                c,
                &(0..h.c.len()).map(|i| h.at(i, x, y)).collect::<Vec<_>>(),
            ))
        });
        let base = new(canvas, 3, &|c, x, y| {
            let e: Vec<f64> = (0..8).map(|i| e.at(i, x, y)).collect();
            mix(&w3, &self.b3, c, &e) + mix(&ws, &[0.0; 3], c, &inputs(x, y))
        });
        let luma = |x: i64, y: i64| {
            0.299 * base.at(0, x, y) + 0.587 * base.at(1, x, y) + 0.114 * base.at(2, x, y)
        };
        let dy_k = self.float("dy");
        (0..self.w * self.h)
            .map(|i| {
                let (x, y) = (i % self.w, i / self.w);
                let mut delta = 0.0;
                for k in 0..4 {
                    let mut filt = 0.0;
                    for (dx, dy) in (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (dx, dy))) {
                        filt += dy_k[k * 9 + ((dy + 1) * 3 + dx + 1) as usize]
                            * luma(x + 2 + dx, y + 2 + dy);
                    }
                    delta += filt * a_h.bilinear(k, x, y, size);
                }
                [0, 1, 2].map(|c| self.finish(base.at(c, x + 2, y + 2) + delta, x, y, c))
            })
            .collect()
    }

    // §7.5, without the final rounding

    fn finish(&self, v: f64, x: i64, y: i64, c: usize) -> f64 {
        let mut v = v;
        if self.flags & 2 != 0 {
            let u = (x as u32)
                .wrapping_mul(3242174889)
                .wrapping_add((y as u32).wrapping_mul(2447445414))
                .wrapping_add((c as u32).wrapping_mul(1431655765));
            let f = f64::from(u as f32) * 2.3283064365386963e-10;
            let tri = if f < 0.5 {
                (2.0 * f).sqrt() - 1.0
            } else {
                1.0 - (2.0 - 2.0 * f).max(0.0).sqrt()
            };
            v += tri / 255.0;
        }
        v.clamp(0.0, 1.0) * 255.0
    }
}

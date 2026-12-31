//! §5: the WeightBlock, holding every tensor of the synthesis network and of the ARM.

use crate::bytes::{Reader, filled};
use crate::header::{Header, flags};
use crate::math::ln;
use crate::rans::{Lane, MAX_RECORDED, Signed, encode};
use crate::tables::{M_PROB, Tables, WLB_COUNT};
use crate::{Error, Mode};
use alloc::collections::BTreeMap;
use alloc::vec::Vec;

/// `lb_idx` of a tensor that is entirely zero and takes no space in the stream.
pub const ALL_ZERO: u8 = 255;
/// `lb_idx` that asks the encoder to pick the cheapest scale. Never written to a file.
pub const AUTO_SCALE: u8 = 254;

/// The tensors of a WeightBlock, in canonical order (§5 item 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(missing_docs, reason = "the names are those of the specification")]
pub enum TensorId {
    Up,
    A2,
    A2b,
    G2,
    G2b,
    D2,
    D2b,
    V2,
    V2b,
    A1,
    A1b,
    G1,
    G1b,
    D1,
    D1b,
    V1,
    V1b,
    Atom,
    A0,
    A0b,
    G0,
    G0b,
    D0,
    D0b,
    W2,
    W2b,
    W3,
    Ws,
    Dy,
    Dya,
    Dyab,
    R4,
    ArmCW1,
    ArmCB1,
    ArmCSm,
    ArmCSl,
    ArmH0W2,
    ArmH0B2,
    ArmH0Wm,
    ArmH0Wl,
    ArmMW1,
    ArmMB1,
    ArmMSm,
    ArmMSl,
    ArmH1W2,
    ArmH1B2,
    ArmH1Wm,
    ArmH1Wl,
    IfceW,
    IfceB,
}

impl TensorId {
    /// Fractional bits of an integer ARM tensor, or `None` for a synthesis tensor.
    pub fn fraction_bits(self) -> Option<u8> {
        use TensorId::*;
        match self {
            ArmCW1 | ArmH0W2 | ArmMW1 | ArmH1W2 | IfceW | IfceB => Some(7),
            ArmCB1 | ArmCSm | ArmCSl | ArmH0B2 | ArmH0Wm | ArmH0Wl | ArmMB1 | ArmMSm | ArmMSl
            | ArmH1B2 | ArmH1Wm | ArmH1Wl => Some(8),
            _ => None,
        }
    }
}

/// Name and row-major shape of a tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    /// Which tensor this is.
    pub id: TensorId,
    /// Rows; the length of a vector.
    pub rows: usize,
    /// Columns; `1` for a vector.
    pub cols: usize,
}

/// Tensor dimensions that depend on the header.
#[derive(Clone, Copy)]
enum Size {
    /// A constant.
    N(u8),
    /// `n2 = S - 2`: the coarse planes.
    Coarse,
    /// `q_ch`, `h_ch` and `f_ch`.
    Quarter,
    Half,
    Full,
    /// `i1`: inputs of the half-resolution stage.
    HalfInputs,
    /// Inputs of the preview head.
    PreviewInputs,
    /// Hidden widths of the causal and the detail ARM.
    Causal,
    Detail,
    /// Cross-plane weights and biases.
    IfceWeights,
    IfceBiases,
}

/// Tensors that are stored under the same condition, with their rows and columns.
type Group = (Presence, &'static [(TensorId, Size, Size)]);

/// The canonical tensor order (§5 item 3).
const LAYOUT: [Group; 7] = {
    use {Size::*, TensorId::*};
    [
        (Presence::Always, &[(Up, Coarse, N(8))]),
        (
            Presence::QuarterStage,
            &[
                (A2, Quarter, Coarse),
                (A2b, Quarter, N(1)),
                (G2, Quarter, Coarse),
                (G2b, Quarter, N(1)),
                (D2, Quarter, N(25)),
                (D2b, Quarter, N(1)),
                (V2, N(8), Quarter),
                (V2b, N(8), N(1)),
            ],
        ),
        (
            Presence::Always,
            &[
                (A1, Half, HalfInputs),
                (A1b, Half, N(1)),
                (G1, Half, HalfInputs),
                (G1b, Half, N(1)),
                (D1, Half, N(25)),
                (D1b, Half, N(1)),
                (V1, N(8), Half),
                (V1b, N(8), N(1)),
                (Atom, N(4), N(36)),
                (A0, Full, N(12)),
                (A0b, Full, N(1)),
            ],
        ),
        (Presence::CrossGate, &[(G0, Full, N(8)), (G0b, Full, N(1))]),
        (
            Presence::Always,
            &[
                (D0, Full, N(9)),
                (D0b, Full, N(1)),
                (W2, N(8), Full),
                (W2b, N(8), N(1)),
                (W3, N(3), N(8)),
                (Ws, N(3), N(12)),
                (Dy, N(4), N(9)),
                (Dya, N(4), N(8)),
                (Dyab, N(4), N(1)),
            ],
        ),
        (Presence::Preview, &[(R4, N(3), PreviewInputs)]),
        (
            Presence::Always,
            &[
                (ArmCW1, N(22), Causal),
                (ArmCB1, Causal, N(1)),
                (ArmCSm, N(22), N(1)),
                (ArmCSl, N(22), N(1)),
                (ArmH0W2, Causal, Causal),
                (ArmH0B2, Causal, N(1)),
                (ArmH0Wm, Causal, N(1)),
                (ArmH0Wl, Causal, N(1)),
                (ArmMW1, N(10), Detail),
                (ArmMB1, Detail, N(1)),
                (ArmMSm, N(10), N(1)),
                (ArmMSl, N(10), N(1)),
                (ArmH1W2, Detail, Detail),
                (ArmH1B2, Detail, N(1)),
                (ArmH1Wm, Detail, N(1)),
                (ArmH1Wl, Detail, N(1)),
                (IfceW, IfceWeights, N(1)),
                (IfceB, IfceBiases, N(1)),
            ],
        ),
    ]
};

/// When a group of tensors is stored.
#[derive(Clone, Copy)]
enum Presence {
    Always,
    QuarterStage,
    CrossGate,
    Preview,
}

/// The tensors a file with this header stores, in canonical order.
pub fn tensor_layout(header: &Header) -> Vec<TensorSpec> {
    let mut specs = Vec::new();
    if header.mode == Mode::Flat {
        return specs;
    }
    let planes = header.geometry().planes();
    let coarse = planes.saturating_sub(4);
    let features = if header.q_ch > 0 { 8 } else { 0 };
    let linear = if header.has(flags::HALF_OWN_ONLY) {
        4
    } else {
        4 + coarse
    };
    let size = |size| match size {
        Size::N(n) => n.into(),
        Size::Coarse => coarse,
        Size::Quarter => header.q_ch.into(),
        Size::Half => header.h_ch.into(),
        Size::Full => header.f_ch.into(),
        Size::HalfInputs => linear + features,
        Size::PreviewInputs => coarse + features,
        Size::Causal => header.arm_hidden()[0],
        Size::Detail => header.arm_hidden()[1],
        Size::IfceWeights => 3 * planes * (planes - 1) / 2,
        Size::IfceBiases => 3 * planes,
    };
    for (presence, tensors) in LAYOUT {
        let present = match presence {
            Presence::Always => true,
            Presence::QuarterStage => header.q_ch > 0,
            Presence::CrossGate => header.has(flags::FULL_CROSS_GATE),
            Presence::Preview => header.has(flags::HAS_PREVIEW_HEAD),
        };
        if present {
            for &(id, rows, cols) in tensors {
                specs.push(TensorSpec {
                    id,
                    rows: size(rows),
                    cols: size(cols),
                });
            }
        }
    }
    specs
}

/// A quantized tensor: the value of element `i` is `q[i] * step(q_idx)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    /// Which tensor this is.
    pub id: TensorId,
    /// Step size index: `step = 2^(-q_idx / 2)`.
    pub q_idx: u8,
    /// Laplace scale the elements are coded with, [`ALL_ZERO`] or [`AUTO_SCALE`].
    pub lb_idx: u8,
    /// Quantized elements in row-major order.
    pub q: Vec<i32>,
}

impl Tensor {
    /// Checks the descriptor and the range of the integer ARM weights.
    fn check(&self) -> Result<(), Error> {
        if self.lb_idx == ALL_ZERO {
            return if self.q.iter().all(|&q| q == 0) {
                Ok(())
            } else {
                Err(Error::InvalidTensor)
            };
        }
        let valid = match self.id.fraction_bits() {
            None => self.q_idx <= 30,
            Some(bits) => {
                self.q_idx % 2 == 0 && self.q_idx <= 2 * bits && {
                    let limit = 2047 >> (bits - self.q_idx / 2);
                    self.q.iter().all(|q| (-limit..=limit).contains(q))
                }
            }
        };
        if valid {
            Ok(())
        } else {
            Err(Error::InvalidTensor)
        }
    }

    /// The cheapest scale to code the elements with.
    fn best_scale(&self, tables: &Tables) -> u8 {
        let mut histogram = BTreeMap::new();
        for &q in &self.q {
            *histogram.entry(q).or_insert(0u32) += 1;
        }
        if histogram.keys().all(|&q| q == 0) {
            return ALL_ZERO;
        }
        let bits =
            |freq: u16| (ln(f64::from(M_PROB)) - ln(f64::from(freq))) / core::f64::consts::LN_2;
        let cost = |lb: usize| -> f64 {
            let dist = weight_dist(tables, lb);
            histogram
                .iter()
                .map(|(&q, &n)| f64::from(n) * dist.cost(q, bits))
                .sum()
        };
        let costs = (0..WLB_COUNT).map(|lb| (cost(lb), lb as u8));
        costs
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or(ALL_ZERO, |(_, lb)| lb)
    }
}

/// Weights are coded around zero with equal sides.
fn weight_dist(tables: &Tables, lb: usize) -> Signed<'_> {
    Signed {
        below: tables.weight[lb],
        above: tables.weight[lb],
        tail: &tables.tail[lb],
    }
}

/// Per-plane parameters that map raw ARM outputs to a distribution (§4.3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlaneParams {
    /// Multiplier of the raw mean.
    pub gain: u8,
    /// Offset of the raw log-scale in quarter steps; `-127..=127`.
    pub bias: i8,
    /// Smallest log-scale index the magnitude tail uses; `0..=95`.
    pub floor: u8,
}

/// The contents of a WeightBlock.
#[derive(Clone, Debug, PartialEq)]
pub struct Weights {
    /// Output colour bias.
    pub b3: [f32; 3],
    /// Output biases (mean, log-scale; `Q15`) of the causal and the detail ARM.
    pub arm_bo: [[i32; 2]; 2],
    /// Parameters of planes `0..P`.
    pub planes: Vec<PlaneParams>,
    /// Preview head bias; only stored when the file has a preview head.
    pub r4b: [f32; 3],
    /// The tensors [`tensor_layout`] lists, in the same order.
    pub tensors: Vec<Tensor>,
}

impl Weights {
    /// Checks everything the format constrains, including the match with `header`.
    fn check(&self, header: &Header) -> Result<(), Error> {
        let bad = |p: &PlaneParams| p.bias == i8::MIN || usize::from(p.floor) >= WLB_COUNT;
        if self.planes.len() != header.geometry().planes() || self.planes.iter().any(bad) {
            return Err(Error::InvalidPlaneParams);
        }
        let layout = tensor_layout(header);
        let fits = |(s, t): (&TensorSpec, &Tensor)| s.id == t.id && s.rows * s.cols == t.q.len();
        if layout.len() != self.tensors.len() || !layout.iter().zip(&self.tensors).all(fits) {
            return Err(Error::InvalidTensor);
        }
        self.tensors.iter().try_for_each(Tensor::check)
    }

    /// Reads the block at the reader's position and leaves the reader behind it.
    pub(crate) fn read(
        header: &Header,
        tables: &Tables,
        r: &mut Reader<'_>,
    ) -> Result<Self, Error> {
        let b3 = r.f32x3()?;
        let arm_bo = [[r.i32()?, r.i32()?], [r.i32()?, r.i32()?]];
        let mut planes = Vec::new();
        for _ in 0..header.geometry().planes() {
            planes.push(PlaneParams {
                gain: r.u8()?,
                bias: r.u8()? as i8,
                floor: r.u8()?,
            });
        }
        let r4b = if header.has(flags::HAS_PREVIEW_HEAD) {
            r.f32x3()?
        } else {
            [0.0; 3]
        };
        let mut tensors = Vec::new();
        for s in tensor_layout(header) {
            let (q_idx, lb_idx) = (r.u8()?, r.u8()?);
            tensors.push(Tensor {
                id: s.id,
                q_idx,
                lb_idx,
                q: filled(0, s.rows * s.cols)?,
            });
        }

        let st = r.u32()?;
        let end = r.u32()? as usize;
        let words = r.take(end.checked_mul(2).ok_or(Error::Truncated)?)?;
        let mut lane = Lane { st, pos: 0, end };
        for t in tensors.iter_mut().filter(|t| t.lb_idx != ALL_ZERO) {
            if usize::from(t.lb_idx) >= WLB_COUNT {
                return Err(Error::InvalidTensor);
            }
            let dist = weight_dist(tables, t.lb_idx.into());
            for q in &mut t.q {
                *q = lane
                    .signed(words, dist)
                    .try_into()
                    .map_err(|_| Error::SymbolRange)?;
            }
        }
        lane.finish()?;
        let weights = Self {
            b3,
            arm_bo,
            planes,
            r4b,
            tensors,
        };
        weights.check(header)?;
        Ok(weights)
    }

    /// Serializes the block for a file with `header`, choosing the scales marked [`AUTO_SCALE`].
    pub fn to_bytes(&self, header: &Header) -> Result<Vec<u8>, Error> {
        self.check(header)?;
        let mut elements = self.tensors.iter().flat_map(|t| &t.q);
        if elements.any(|q| u64::from(q.unsigned_abs()) > MAX_RECORDED) {
            return Err(Error::SymbolRange);
        }
        let tables = &Tables::new();
        let mut out = Vec::new();
        out.extend(self.b3.iter().flat_map(|v| v.to_le_bytes()));
        out.extend(self.arm_bo.iter().flatten().flat_map(|v| v.to_le_bytes()));
        out.extend(
            self.planes
                .iter()
                .flat_map(|p| [p.gain, p.bias as u8, p.floor]),
        );
        if header.has(flags::HAS_PREVIEW_HEAD) {
            out.extend(self.r4b.iter().flat_map(|v| v.to_le_bytes()));
        }
        let mut events = Vec::new();
        for t in &self.tensors {
            let lb = if t.lb_idx == AUTO_SCALE {
                t.best_scale(tables)
            } else {
                t.lb_idx
            };
            out.extend([t.q_idx, lb]);
            if lb != ALL_ZERO {
                if usize::from(lb) >= WLB_COUNT {
                    return Err(Error::InvalidTensor);
                }
                let dist = weight_dist(tables, lb.into());
                t.q.iter().for_each(|&q| dist.record(q.into(), &mut events));
            }
        }
        let (st, words) = encode(&events);
        out.extend(st.to_le_bytes());
        out.extend((words.len() as u32).to_le_bytes());
        out.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        Ok(out)
    }

    fn tensor(&self, id: TensorId) -> Option<&Tensor> {
        self.tensors.iter().find(|t| t.id == id)
    }

    /// Synthesis tensor as `f32`: each product is formed in `f64` and rounded once.
    /// Empty when the file does not have the tensor.
    pub(crate) fn floats(&self, id: TensorId) -> Vec<f32> {
        let Some(t) = self.tensor(id) else {
            return Vec::new();
        };
        let odd = if t.q_idx % 2 == 1 {
            core::f64::consts::FRAC_1_SQRT_2
        } else {
            1.0
        };
        let step = odd / (1u64 << (t.q_idx / 2).min(63)) as f64;
        t.q.iter().map(|&q| (f64::from(q) * step) as f32).collect()
    }

    /// ARM tensor as `Q7` or `Q8` integers.
    pub(crate) fn ints(&self, id: TensorId) -> Vec<i32> {
        let Some(t) = self.tensor(id) else {
            return Vec::new();
        };
        let shift = id.fraction_bits().unwrap_or(0).saturating_sub(t.q_idx / 2);
        t.q.iter().map(|&q| q << shift).collect()
    }
}

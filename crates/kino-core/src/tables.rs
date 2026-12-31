//! §4.1: the normative Laplace and geometric-tail frequency tables.

use crate::math::exp;

/// Probabilities are 12-bit.
pub(crate) const M_PROB: u32 = 4096;
/// Smallest ARM log-scale index offset.
pub(crate) const LB_MIN: i32 = -26;
/// Number of ARM log-scales.
pub(crate) const LB_COUNT: usize = 59;
/// Number of log-scales of the symmetric weight table and of the tail table.
pub(crate) const WLB_COUNT: usize = 96;

/// Cumulative frequencies of the 15-symbol geometric tail, `[0, .., 4096]`.
pub(crate) type TailCdf = [u16; 16];

/// Every frequency table a decoder needs.
pub(crate) struct Tables {
    /// `FN[lb][d_idx]`: frequency of "below the rounded mean".
    pub(crate) below: [[u16; 32]; LB_COUNT],
    /// `FP[lb][d_idx]`: frequency of "above the rounded mean".
    pub(crate) above: [[u16; 32]; LB_COUNT],
    /// `WFN[lb]`: either side's frequency for weights.
    pub(crate) weight: [u16; WLB_COUNT],
    /// `GC[QR[lb]]`: magnitude distribution at each log-scale.
    pub(crate) tail: [TailCdf; WLB_COUNT],
}

impl Tables {
    pub(crate) fn new() -> Self {
        let mut t = Self {
            below: [[0; 32]; LB_COUNT],
            above: [[0; 32]; LB_COUNT],
            weight: [0; WLB_COUNT],
            tail: [[0; 16]; WLB_COUNT],
        };
        for (i, (weight, tail)) in t.weight.iter_mut().zip(&mut t.tail).enumerate() {
            let ib = inverse_scale(i);
            // Frequency of the tail that starts `distance` away from the mean.
            let side = |distance: f64| half_up(0.5 * exp(-distance * ib) * 4096.0) as u16;
            if i < LB_COUNT {
                for j in 0..32 {
                    let d = (j as f64 - 16.0) / 32.0;
                    let below = side(0.5 + d).clamp(1, 4094);
                    t.below[i][j] = below;
                    t.above[i][j] = side(0.5 - d).max(1).min(4095 - below);
                }
            }
            *weight = side(0.5).clamp(1, 2047);
            *tail = tail_cdf(tail_decay(i));
        }
        t
    }
}

/// `ib = exp(-(LBMIN + i) / 8)`.
fn inverse_scale(i: usize) -> f64 {
    exp(-f64::from(LB_MIN + i as i32) / 8.0)
}

/// `floor(x + 0.5)` for non-negative `x`.
fn half_up(x: f64) -> u32 {
    (x + 0.5) as u32
}

/// `QR[i]`: the geometric decay at log-scale `i`, in 1/4096.
fn tail_decay(i: usize) -> u32 {
    half_up(exp(-inverse_scale(i)).min(0.996) * 4096.0).min(4080)
}

/// `GC[qr]`: cumulative frequencies of magnitudes `1..=14` and of the escape symbol.
fn tail_cdf(qr: u32) -> TailCdf {
    let pn = (M_PROB - qr).max(1);
    let mut rem = M_PROB - 15;
    let mut cdf = [0; 16];
    for s in 0..14 {
        let t = ((rem * pn + 2048) >> 12).min(rem);
        rem -= t;
        cdf[s + 1] = cdf[s] + t as u16 + 1;
    }
    cdf[15] = cdf[14] + rem as u16 + 1;
    cdf
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definitions of §4.1 written out with the platform's `exp`.
    fn spec(i: usize, j: usize) -> (i64, i64) {
        let ib = (-(-26.0 + i as f64) / 8.0).exp();
        let d = (j as f64 - 16.0) / 32.0;
        let f = |x: f64| (0.5 * (-x * ib).exp() * 4096.0 + 0.5).floor() as i64;
        let below = f(0.5 + d).clamp(1, 4094);
        (below, f(0.5 - d).max(1).min(4095 - below))
    }

    #[test]
    fn laplace_tables_match_their_definition() {
        let t = Tables::new();
        for i in 0..LB_COUNT {
            for j in 0..32 {
                let (below, above) = (i64::from(t.below[i][j]), i64::from(t.above[i][j]));
                assert_eq!((below, above), spec(i, j), "lb {i}, d {j}");
                assert!(4096 - below - above >= 1);
            }
            for dd in 1..=15 {
                assert_eq!(
                    t.below[i][16 - dd],
                    t.above[i][16 + dd],
                    "symmetry at {i}, {dd}"
                );
            }
        }
        for (i, &weight) in t.weight.iter().enumerate() {
            let ib = (-(-26.0 + i as f64) / 8.0).exp();
            let want = (0.5 * (-0.5 * ib).exp() * 4096.0 + 0.5)
                .floor()
                .clamp(1.0, 2047.0);
            assert_eq!(f64::from(weight), want);
            let decay = ((-ib).exp().min(0.996) * 4096.0 + 0.5)
                .floor()
                .clamp(0.0, 4080.0);
            assert_eq!(f64::from(tail_decay(i)), decay);
        }
    }

    /// Any `exp` accurate to one unit in the last place yields the same tables.
    #[test]
    fn no_table_entry_is_near_a_rounding_boundary() {
        let mut margin = f64::MAX;
        let mut check = |x: f64| {
            let distance = ((x + 0.5) - (x + 0.5).round()).abs();
            margin = margin.min(distance);
        };
        for i in 0..WLB_COUNT {
            let ib = (-(-26.0 + i as f64) / 8.0).exp();
            for j in 0..32 {
                let d = (j as f64 - 16.0) / 32.0;
                check(0.5 * (-(0.5 + d) * ib).exp() * 4096.0);
                check(0.5 * (-(0.5 - d) * ib).exp() * 4096.0);
            }
            check((-ib).exp().min(0.996) * 4096.0);
        }
        assert!(margin > 1e-6, "closest entry is {margin:e} from a boundary");
    }

    #[test]
    fn every_tail_distribution_is_complete() {
        for qr in 0..=4080 {
            let cdf = tail_cdf(qr);
            assert_eq!((cdf[0], cdf[15]), (0, 4096));
            assert!(cdf.windows(2).all(|w| w[0] < w[1]), "qr {qr}");
            // GF as the specification computes it.
            let pn = (4096 - i64::from(qr)).max(1);
            let mut rem = 4081i64;
            for s in 0..14 {
                let t = ((rem * pn + 2048) >> 12).min(rem);
                rem -= t;
                assert_eq!(i64::from(cdf[s + 1] - cdf[s]), t + 1);
            }
            assert_eq!(i64::from(cdf[15] - cdf[14]), rem + 1);
        }
    }
}

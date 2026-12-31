//! The few elementary functions the format needs, for `no_std` targets.
//!
//! They use only IEEE-754 `+ - * /`, so every target computes the same bits.

use core::f64::consts::{LN_2, LOG2_E, SQRT_2};

/// `2^k` for `k` in the normal `f64` range.
fn pow2(k: i32) -> f64 {
    f64::from_bits(((1023 + k) as u64) << 52)
}

/// `e^x` for `|x| < 700`, to a few units in the last place.
#[inline(never)]
pub(crate) fn exp(x: f64) -> f64 {
    // `LN_2` split so that `k * LN2_HI` is exact.
    const LN2_HI: f64 = 0.693_147_180_369_123_8;
    const LN2_LO: f64 = LN_2 - LN2_HI;
    let k = (x * LOG2_E + if x < 0.0 { -0.5 } else { 0.5 }) as i32;
    let r = x - f64::from(k) * LN2_HI - f64::from(k) * LN2_LO;
    let series = (1..=14).rev().fold(1.0, |y, n| 1.0 + y * r / f64::from(n));
    series * pow2(k)
}

/// `ln(x)` for positive, normal `x`, to a few units in the last place.
pub(crate) fn ln(x: f64) -> f64 {
    let bits = x.to_bits();
    let mut e = (bits >> 52) as i32 - 1023;
    let mut m = f64::from_bits(bits & ((1 << 52) - 1) | 1023 << 52);
    if m > SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let series = (0..=12)
        .rev()
        .fold(0.0, |y, n| y * s * s + 1.0 / f64::from(2 * n + 1));
    2.0 * s * series + f64::from(e) * LN_2
}

/// The correctly rounded square root of a non-negative `f32`.
#[cfg(feature = "std")]
pub(crate) fn sqrt(x: f32) -> f32 {
    x.sqrt()
}

/// The correctly rounded square root of a non-negative `f32`.
#[cfg(not(feature = "std"))]
pub(crate) fn sqrt(x: f32) -> f32 {
    newton_sqrt(x)
}

/// Newton's iteration for `1/sqrt(x)` in `f64`. A test compares every mantissa with the
/// hardware result, for both parities of the exponent.
#[cfg(any(test, not(feature = "std")))]
fn newton_sqrt(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let x = f64::from(x);
    let mut y = f64::from_bits(0x5fe6_eb50_c7b5_37a9 - (x.to_bits() >> 1));
    for _ in 0..4 {
        y *= 1.5 - 0.5 * x * y * y;
    }
    (x * y) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_and_ln_match_std() {
        for i in -3000..=3000 {
            let x = f64::from(i) / 100.0;
            let want = x.exp();
            assert!((exp(x) - want).abs() <= want * 1e-14, "exp({x})");
        }
        for i in 1..=8191 {
            let x = f64::from(i) / f64::from(8192 - i);
            assert!((ln(x) - x.ln()).abs() <= 1e-14, "ln({x})");
        }
    }

    #[test]
    fn sqrt_is_correctly_rounded() {
        // Scaling by 4 only moves the exponent, so [1, 4) stands for every normal input.
        for bits in 1.0f32.to_bits()..4.0f32.to_bits() {
            let x = f32::from_bits(bits);
            assert_eq!(newton_sqrt(x).to_bits(), x.sqrt().to_bits(), "sqrt({x})");
        }
        assert_eq!(newton_sqrt(0.0), 0.0);
        assert_eq!(
            newton_sqrt(1.0 / 2_147_483_648.0),
            (1.0f32 / 2_147_483_648.0).sqrt()
        );
    }
}

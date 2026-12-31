//! Palettes for flat images and level sets for alpha planes.

use crate::pixels::Pixels;
use kino_core::{Error, FlatImage};
use std::collections::HashMap;

/// A palette, the index of every pixel's colour, and whether it reproduces the image exactly.
pub(crate) struct Quantized {
    colors: Vec<[u8; 4]>,
    indices: Vec<u8>,
    pub(crate) exact: bool,
}

/// The image's own colours if there are at most `max`, else a palette of `max` fitted colours.
pub(crate) fn build(pixels: &[[u8; 4]], max: usize) -> Quantized {
    let mut counts: HashMap<[u8; 4], u32> = HashMap::new();
    for &c in pixels {
        *counts.entry(c).or_default() += 1;
    }
    let exact = counts.len() <= max;
    if !exact {
        // Clear pixels look the same whatever their colour.
        counts.clear();
        for &c in pixels {
            *counts
                .entry(if c[3] == 0 { [0; 4] } else { c })
                .or_default() += 1;
        }
    }
    let mut histogram: Vec<_> = counts.into_iter().collect();
    histogram.sort_unstable();
    let colors = if histogram.len() <= max {
        histogram.iter().map(|&(c, _)| c).collect()
    } else {
        fit(&histogram, max)
    };
    let index: HashMap<_, _> = histogram
        .iter()
        .map(|&(c, _)| (c, nearest(&colors, c)))
        .collect();
    let lookup = |c: &[u8; 4]| {
        index
            .get(c)
            .or_else(|| index.get(&[0; 4]))
            .copied()
            .unwrap_or(0)
    };
    Quantized {
        indices: pixels.iter().map(lookup).collect(),
        colors,
        exact,
    }
}

fn distance(a: [u8; 4], b: [u8; 4]) -> u32 {
    a.iter()
        .zip(b)
        .map(|(&a, b)| u32::from(a.abs_diff(b)).pow(2))
        .sum()
}

fn nearest(colors: &[[u8; 4]], c: [u8; 4]) -> u8 {
    let ranked = (0..=255).zip(colors).min_by_key(|&(_, &p)| distance(p, c));
    ranked.map_or(0, |(i, _)| i)
}

/// Mean and total squared deviation per channel of a weighted set of colours.
fn spread(points: &[([u8; 4], u32)]) -> ([f64; 4], [f64; 4]) {
    let total: f64 = points.iter().map(|&(_, n)| f64::from(n)).sum();
    let sum = |f: &dyn Fn(f64) -> f64, k: usize| -> f64 {
        points
            .iter()
            .map(|&(c, n)| f(c[k].into()) * f64::from(n))
            .sum()
    };
    let mean = [0, 1, 2, 3].map(|k| sum(&|v| v, k) / total);
    (
        mean,
        [0, 1, 2, 3].map(|k| sum(&|v| (v - mean[k]).powi(2), k)),
    )
}

fn rounded(mean: [f64; 4]) -> [u8; 4] {
    mean.map(|v| v.round() as u8)
}

/// Variance-based median cut followed by a few rounds of k-means.
fn fit(histogram: &[([u8; 4], u32)], max: usize) -> Vec<[u8; 4]> {
    let mut points = histogram.to_vec();
    // Each box is a range of `points` with its channel of largest deviation and that deviation.
    let measure = |points: &[([u8; 4], u32)]| {
        let (mean, deviation) = spread(points);
        let k = (0..4)
            .max_by(|&a, &b| deviation[a].total_cmp(&deviation[b]))
            .unwrap_or(0);
        (deviation[k], k, mean[k])
    };
    let mut boxes = vec![(0..points.len(), measure(&points))];
    while boxes.len() < max {
        let widest = (0..boxes.len()).max_by(|&a, &b| boxes[a].1.0.total_cmp(&boxes[b].1.0));
        let Some((range, (deviation, k, mean))) = widest.map(|i| boxes.swap_remove(i)) else {
            break;
        };
        if deviation == 0.0 {
            boxes.push((range, (deviation, k, mean)));
            break;
        }
        points[range.clone()].sort_unstable_by_key(|&(c, _)| c[k]);
        let below = points[range.clone()].partition_point(|&(c, _)| f64::from(c[k]) <= mean);
        for part in [
            range.start..range.start + below,
            range.start + below..range.end,
        ] {
            let measured = measure(&points[part.clone()]);
            boxes.push((part, measured));
        }
    }
    let mut colors: Vec<_> = boxes
        .iter()
        .map(|(r, _)| rounded(spread(&points[r.clone()]).0))
        .collect();
    for _ in 0..6 {
        let mut clusters = vec![Vec::new(); colors.len()];
        for &(c, n) in histogram {
            clusters[usize::from(nearest(&colors, c))].push((c, n));
        }
        clusters.retain(|cluster| !cluster.is_empty());
        colors = clusters
            .iter()
            .map(|cluster| rounded(spread(cluster).0))
            .collect();
    }
    colors.sort_unstable();
    colors.dedup();
    colors
}

/// Encodes the image with its palette sorted by alpha and luma.
///
/// The order decides which colours share the first bits when a pixel's colour is spelled out.
/// Neighbours in brightness are the best guess on user-interface images, ahead of frequency and
/// first appearance.
pub(crate) fn encode(source: &Pixels, quantized: &Quantized) -> Result<Vec<u8>, Error> {
    let colors = &quantized.colors;
    let brightness = |&i: &usize| {
        let [r, g, b, a] = colors[i].map(u32::from);
        (a, 299 * r + 587 * g + 114 * b)
    };
    let mut order: Vec<usize> = (0..colors.len()).collect();
    order.sort_by_key(brightness);
    let mut rank = vec![0; colors.len()];
    for (new, &old) in (0..=255).zip(&order) {
        rank[old] = new;
    }
    let indices = quantized.indices.iter();
    FlatImage {
        width: source.width,
        height: source.height,
        primaries: source.primaries,
        palette: order.iter().map(|&i| colors[i]).collect(),
        indices: indices.map(|&i| rank[usize::from(i)]).collect(),
    }
    .encode()
}

/// Ascending alpha levels including 0 and 255, the index of every value, and whether the levels
/// represent `alpha` exactly. Uses the values that occur if they fit, else `count` even steps.
pub(crate) fn alpha_levels(alpha: &[u8], count: usize) -> (Vec<u8>, Vec<u8>, bool) {
    let mut used = [false; 256];
    (used[0], used[255]) = (true, true);
    alpha.iter().for_each(|&a| used[usize::from(a)] = true);
    let mut levels: Vec<u8> = (0..=255).filter(|&a| used[usize::from(a)]).collect();
    let exact = levels.len() <= count;
    if !exact {
        let steps = count - 1;
        levels = (0..=steps)
            .map(|k| ((k * 255 + steps / 2) / steps) as u8)
            .collect();
    }
    let index = |&a: &u8| {
        let ranked = (0..=255).zip(&levels).min_by_key(|&(_, l)| l.abs_diff(a));
        ranked.map_or(0, |(i, _)| i)
    };
    (levels.clone(), alpha.iter().map(index).collect(), exact)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn few_colours_are_kept_and_many_are_fitted() {
        let few: Vec<[u8; 4]> = (0..500).map(|i| [i as u8 % 7, 0, 9, 255]).collect();
        let quantized = build(&few, 7);
        assert!(quantized.exact);
        for (c, &i) in few.iter().zip(&quantized.indices) {
            assert_eq!(quantized.colors[usize::from(i)], *c);
        }

        // A smooth two-dimensional gradient with 4096 colours.
        let many: Vec<[u8; 4]> = (0..64 * 64u32)
            .map(|i| [(i % 64 * 4) as u8, (i / 64 * 4) as u8, 40, 255])
            .collect();
        for max in [1, 2, 64, 256] {
            let quantized = build(&many, max);
            assert!(!quantized.exact && quantized.colors.len() <= max);
            let error: u32 = many
                .iter()
                .zip(&quantized.indices)
                .map(|(&c, &i)| distance(c, quantized.colors[usize::from(i)]))
                .sum();
            // A uniform grid of `max` cells leaves 2 * (256 / sqrt(max))^2 / 12 per pixel.
            let ideal = 2.0 * 65536.0 / max as f64 / 12.0;
            assert!(f64::from(error) / 4096.0 < 1.35 * ideal, "{max} colours");
        }
    }

    #[test]
    fn alpha_levels_are_exact_when_they_fit() {
        let (levels, indices, exact) = alpha_levels(&[0, 255, 128, 128], 40);
        assert_eq!(
            (levels, indices, exact),
            (vec![0, 128, 255], vec![0, 2, 1, 1], true)
        );
        let ramp: Vec<u8> = (0..=255).collect();
        let (levels, indices, exact) = alpha_levels(&ramp, 40);
        assert_eq!(
            (levels.len(), levels[0], levels[39], exact),
            (40, 0, 255, false)
        );
        assert!(levels.windows(2).all(|w| w[0] < w[1]));
        assert!(
            ramp.iter()
                .zip(indices)
                .all(|(a, i)| a.abs_diff(levels[usize::from(i)]) <= 4)
        );
    }
}

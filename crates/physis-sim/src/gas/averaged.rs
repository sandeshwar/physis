//! Cell-averaged initial energy for the spherical pressure pulse.

use super::{Boundary, Cell, Gas};

impl Gas {
    /// As [Gas::blast], with a volume-averaged pressure in cut cells. This
    /// maintains the analytic initial energy of the sphere across grids.
    /// Cell temperatures still average hot and cold gas, so resolve the
    /// sphere with several cells across its radius to study reactions.
    pub fn averaged_blast(n: usize, ratio: f64) -> Result<Self, String> {
        if !(8..=128).contains(&n) || !ratio.is_finite() || ratio <= 1. {
            return Err(
                "averaged blast needs 8..=128 cells per axis and finite pressure ratio above one"
                    .into(),
            );
        }
        let radius = n as f64 / 8.;
        let volume = std::f64::consts::TAU * (2. / 3.) * radius.powi(3);
        let mut weights = Vec::with_capacity(n.pow(3));
        let mut inside = 0.;
        let mut cut = 0.;
        let mut filled = 0.;
        for i in 0..n.pow(3) {
            let center = [i % n, i / n % n, i / n / n].map(|j| (2 * j + 1).abs_diff(n) as f64 / 2.);
            let fraction = overlap(center, radius);
            if fraction == 1. {
                inside += 1.;
            } else if fraction > 0. {
                cut += 1.;
                filled += fraction;
            }
            weights.push(fraction);
        }
        // Redistribute the quadrature residual over partial cells only,
        // in proportion to available room. Pure cells stay exactly pure.
        let residual = volume - inside - filled;
        if cut == 0. || residual < -filled || residual > cut - filled {
            return Err("could not resolve spherical pressure pulse".into());
        }
        let mut weights = weights.into_iter();
        Self::from_fn([n; 3], [1.; 3], 1.4, [Boundary::Wall; 3], |_| {
            let f = weights.next().expect("one weight per cell");
            let f = if f == 0. || f == 1. {
                f
            } else if residual > 0. {
                f + (1. - f) * (residual / (cut - filled))
            } else {
                f + f * (residual / filled)
            };
            Cell::still(1.2, 1e5 * (1. + (ratio - 1.) * f))
        })
    }
}

fn overlap(mut center: [f64; 3], radius: f64) -> f64 {
    let r2 = radius * radius;
    if center
        .iter()
        .map(|v| (v - 0.5).max(0.).powi(2))
        .sum::<f64>()
        >= r2
    {
        return 0.;
    }
    if center.iter().map(|v| (v + 0.5).powi(2)).sum::<f64>() <= r2 {
        return 1.;
    }
    // Integrate the longest normal component analytically. Sorting also
    // gives identical weights across all axis permutations and reflections.
    center.sort_by(f64::total_cmp);
    let [x, y, z] = center;
    const N: usize = 16;
    let offset = |i: usize| (i as f64 + 0.5) / N as f64 - 0.5;
    let mut sum = 0.;
    for j in 0..N {
        for i in 0..N {
            let extent = (r2 - (x + offset(i)).powi(2) - (y + offset(j)).powi(2))
                .max(0.)
                .sqrt();
            sum += ((z + 0.5).min(extent) - (z - 0.5).max(-extent)).max(0.);
        }
    }
    sum / (N * N) as f64
}

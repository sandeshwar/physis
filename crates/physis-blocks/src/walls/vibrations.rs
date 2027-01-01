//! Eigenvalues and eigenvectors of a symmetric matrix with a few hundred rows.
//!
//! Reflections bring the matrix to three diagonals, and rotations then remove the
//! outer ones (Householder; implicit QL after Wilkinson). For the size of a wall
//! this is many times faster than turning away one entry after the other, as
//! `physis_equations::eigen` does; a test compares the two.

/// Eigenvalues, and for each one its eigenvector of length 1, in no particular
/// order. `None` if a value does not settle.
pub(super) fn symmetric(mut a: Vec<Vec<f64>>) -> Option<(Vec<f64>, Vec<Vec<f64>>)> {
    let n = a.len();
    // Rows of the product of all reflections and rotations.
    let mut turns: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
        .collect();
    let mut beside = vec![0.0; n];
    for k in 0..n.saturating_sub(2) {
        // Mirror the part of row k past its neighbour onto the neighbour.
        let mut mirror = a[k][k + 1..].to_vec();
        let length = norm(&mirror);
        if length == 0.0 {
            continue;
        }
        let corner = -length.copysign(mirror[0]);
        mirror[0] -= corner;
        let size = norm(&mirror);
        for value in &mut mirror {
            *value /= size;
        }
        beside[k] = corner;
        // Both sides of the rest of the matrix: A - 2 (v wᵀ + w vᵀ).
        let mut image: Vec<f64> = a[k + 1..]
            .iter()
            .map(|row| dot(&row[k + 1..], &mirror))
            .collect();
        let along = dot(&image, &mirror);
        for (image, mirror) in image.iter_mut().zip(&mirror) {
            *image -= along * mirror;
        }
        for (i, row) in a[k + 1..].iter_mut().enumerate() {
            let (x, y) = (2.0 * mirror[i], 2.0 * image[i]);
            for ((value, image), mirror) in row[k + 1..].iter_mut().zip(&image).zip(&mirror) {
                *value -= x * image + y * mirror;
            }
        }
        // The rows of `turns` from k + 1 on.
        let mut sums = vec![0.0; n];
        for (part, row) in mirror.iter().zip(&turns[k + 1..]) {
            add(&mut sums, row, 2.0 * part);
        }
        for (part, row) in mirror.iter().zip(&mut turns[k + 1..]) {
            add(row, &sums, -part);
        }
    }
    let mut values: Vec<f64> = (0..n).map(|k| a[k][k]).collect();
    if n > 1 {
        beside[n - 2] = a[n - 2][n - 1];
    }
    for low in 0..n {
        for round in 0.. {
            // The block from here to the next entry that is as good as zero.
            let high = (low..n - 1)
                .find(|&k| {
                    let size = values[k].abs() + values[k + 1].abs();
                    beside[k].abs() <= f64::EPSILON * size
                })
                .unwrap_or(n - 1);
            if high == low {
                break;
            }
            if round == 60 {
                return None;
            }
            let half = (values[low + 1] - values[low]) / (2.0 * beside[low]);
            let root = half.hypot(1.0);
            let shift = values[low] - beside[low] / (half + root.copysign(half));
            let mut g = values[high] - shift;
            let (mut sin, mut cos, mut moved) = (1.0, 1.0, 0.0);
            let mut early = false;
            for k in (low..high).rev() {
                let (f, b) = (sin * beside[k], cos * beside[k]);
                let length = f.hypot(g);
                beside[k + 1] = length;
                if length == 0.0 {
                    values[k + 1] -= moved;
                    beside[high] = 0.0;
                    early = true;
                    break;
                }
                (sin, cos) = (f / length, g / length);
                let g_2 = values[k + 1] - moved;
                let r = (values[k] - g_2) * sin + 2.0 * cos * b;
                moved = sin * r;
                values[k + 1] = g_2 + moved;
                g = cos * r - b;
                let (first, second) = turns.split_at_mut(k + 1);
                for (x, y) in first[k].iter_mut().zip(&mut second[0]) {
                    (*x, *y) = (cos * *x - sin * *y, sin * *x + cos * *y);
                }
            }
            if early {
                continue;
            }
            values[low] -= moved;
            beside[low] = g;
            beside[high] = 0.0;
        }
    }
    Some((values, turns))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn add(sum: &mut [f64], other: &[f64], factor: f64) {
    for (sum, other) in sum.iter_mut().zip(other) {
        *sum += factor * other;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use physis_equations::eigen::symmetric_eigen;

    /// Matrices with entries of very different size, with equal eigenvalues, and
    /// that have three diagonals from the start.
    #[test]
    fn it_agrees_with_the_other_solver() {
        let mut state = 7_u64;
        let mut random = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) as f64 / f64::from(u32::MAX >> 1) - 1.0
        };
        let mut matrices: Vec<Vec<Vec<f64>>> = Vec::new();
        for n in [1, 2, 3, 10, 40] {
            let rows: Vec<Vec<f64>> = (0..n).map(|_| (0..n).map(|_| random()).collect()).collect();
            let scale = |k: usize| 10.0_f64.powi((k % 4) as i32);
            matrices.push(
                (0..n)
                    .map(|i| {
                        (0..n)
                            .map(|j| scale(i) * scale(j) * dot(&rows[i], &rows[j]))
                            .collect()
                    })
                    .collect(),
            );
        }
        let entry = |i: usize, j: usize| match i.abs_diff(j) {
            0 => 2.0,
            1 if i.min(j) != 4 => -1.0,
            _ => 0.0,
        };
        matrices.push(
            (0..10)
                .map(|i| (0..10).map(|j| entry(i, j)).collect())
                .collect(),
        );
        matrices.push(vec![vec![0.0; 5]; 5]);
        for matrix in matrices {
            let (expected, _) = symmetric_eigen(&matrix).unwrap();
            let largest = expected.iter().fold(1e-300_f64, |m, v| m.max(v.abs()));
            let (values, vectors) = symmetric(matrix.clone()).unwrap();
            for (value, vector) in values.iter().zip(&vectors) {
                for (row, part) in matrix.iter().zip(vector) {
                    assert!((dot(row, vector) - value * part).abs() < 1e-12 * largest);
                }
            }
            for (i, a) in vectors.iter().enumerate() {
                for (j, b) in vectors.iter().enumerate() {
                    let one = f64::from(u8::from(i == j));
                    assert!((dot(a, b) - one).abs() < 1e-12);
                }
            }
            let mut values = values;
            values.sort_by(f64::total_cmp);
            for (got, expected) in values.iter().zip(expected) {
                assert!((got - expected).abs() < 1e-12 * largest, "{got} {expected}");
            }
        }
    }
}

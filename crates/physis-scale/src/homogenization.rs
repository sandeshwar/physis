//! Effective properties of layered composites and a discrete 2-D cell problem.
//!
//! A laminate is the one microstructure whose effective conductivity is known
//! in closed form in both directions:
//!
//! - flux parallel to the layers: every layer carries the same gradient, the
//!   fluxes add, and the effective conductivity is the thickness-weighted
//!   arithmetic mean;
//! - flux across the layers: every layer carries the same flux, the gradient
//!   drops add, and the effective conductivity is the thickness-weighted
//!   harmonic mean.
//!
//! [`effective_conductivity_2d`] solves the same physics numerically on a
//! cell-centred grid with harmonic face conductivities, Dirichlet faces on
//! the left and right, and insulated (mirror) top and bottom edges. The
//! harmonic face means are what make the discrete problem reproduce the
//! laminate identities above to solver tolerance.

use std::fmt;

/// Why an upscaling request was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScaleError {
    /// An input violated a precondition; the payload names it.
    InvalidInput(String),
}

impl fmt::Display for ScaleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ScaleError::InvalidInput(message) => write!(f, "invalid input: {message}"),
        }
    }
}

impl std::error::Error for ScaleError {}

/// Convergence tolerance for the cell-problem sweeps: the largest change of
/// any cell temperature over one sweep, relative to the temperature scale.
const SOLVER_TOLERANCE: f64 = 1e-10;

/// Sweep budget for [`effective_conductivity_2d`] before it reports failure.
const MAX_SWEEPS: usize = 200_000;

/// Successive over-relaxation factor. The discrete operator is symmetric
/// positive definite, so any factor in (0, 2) converges; 1.5 is a
/// conservative accelerator over plain Gauss-Seidel.
const SOR_OMEGA: f64 = 1.5;

/// Effective conductivities of a laminate: `(parallel_k, series_k)`.
///
/// `layers` holds `(thickness, conductivity)` pairs. The parallel value is
/// the thickness-weighted arithmetic mean and is exact for flux along the
/// layers; the series value is the thickness-weighted harmonic mean and is
/// exact for flux across them.
///
/// # Errors
///
/// Returns [`ScaleError::InvalidInput`] when `layers` is empty, or when any
/// thickness or conductivity is non-finite or not positive.
pub fn laminate_conductivity(layers: &[(f64, f64)]) -> Result<(f64, f64), ScaleError> {
    if layers.is_empty() {
        return Err(ScaleError::InvalidInput(
            "a laminate needs at least one layer".to_string(),
        ));
    }
    let mut total_thickness = 0.0;
    let mut parallel_sum = 0.0;
    let mut resistance_sum = 0.0;
    for &(thickness, conductivity) in layers {
        if !thickness.is_finite() || thickness <= 0.0 {
            return Err(ScaleError::InvalidInput(format!(
                "layer thickness must be positive and finite, got {thickness}",
            )));
        }
        if !conductivity.is_finite() || conductivity <= 0.0 {
            return Err(ScaleError::InvalidInput(format!(
                "layer conductivity must be positive and finite, got {conductivity}",
            )));
        }
        total_thickness += thickness;
        parallel_sum += thickness * conductivity;
        resistance_sum += thickness / conductivity;
    }
    Ok((
        parallel_sum / total_thickness,
        total_thickness / resistance_sum,
    ))
}

/// Harmonic mean of two positive conductivities: the face conductivity of
/// the two-point flux scheme between two cells.
fn harmonic_mean(a: f64, b: f64) -> f64 {
    2.0 * a * b / (a + b)
}

/// Effective conductivity of a 2-D cell grid, from a discrete cell problem.
///
/// `grid` holds one row per `y` cell and one column per `x` cell, so
/// `grid[y][x]` is the conductivity of that cell (unit cell size). The left
/// and right faces are held at `left_temp` and `right_temp`; the top and
/// bottom faces are insulated (a mirror ghost cell, i.e. no flux). The
/// discrete Laplace equation with harmonic face conductivities is solved by
/// successive over-relaxation sweeps until the largest per-sweep change is
/// at most 1e-10 of the temperature scale, and the effective conductivity
/// is recovered from the mean boundary flux:
///
/// ```text
/// k_eff = (mean face flux) * (domain width) / (left_temp - right_temp)
/// ```
///
/// For layers perpendicular to the flux this reproduces the series
/// harmonic mean, for layers parallel to it the arithmetic mean, and for a
/// uniform grid the uniform conductivity, each to solver tolerance.
///
/// # Errors
///
/// Returns [`ScaleError::InvalidInput`] when the grid is empty or ragged,
/// when any conductivity is non-finite or not positive, when a temperature
/// is non-finite or the two temperatures are equal (zero macroscopic
/// gradient), or when the sweeps do not converge within the sweep budget.
pub fn effective_conductivity_2d(
    grid: &[Vec<f64>],
    left_temp: f64,
    right_temp: f64,
) -> Result<f64, ScaleError> {
    if grid.is_empty() {
        return Err(ScaleError::InvalidInput(
            "the conductivity grid needs at least one row".to_string(),
        ));
    }
    let ny = grid.len();
    let nx = grid[0].len();
    if nx == 0 {
        return Err(ScaleError::InvalidInput(
            "the conductivity grid needs at least one column".to_string(),
        ));
    }
    if !left_temp.is_finite() || !right_temp.is_finite() {
        return Err(ScaleError::InvalidInput(format!(
            "boundary temperatures must be finite, got {left_temp} and {right_temp}",
        )));
    }
    if left_temp == right_temp {
        return Err(ScaleError::InvalidInput(
            "the two boundary temperatures are equal, so the macroscopic gradient is zero"
                .to_string(),
        ));
    }
    for row in grid {
        if row.len() != nx {
            return Err(ScaleError::InvalidInput(
                "the conductivity grid is ragged: every row must have the same length".to_string(),
            ));
        }
        for &k in row {
            if !k.is_finite() || k <= 0.0 {
                return Err(ScaleError::InvalidInput(format!(
                    "cell conductivity must be positive and finite, got {k}",
                )));
            }
        }
    }

    // Face conductances per unit cell size. Interior faces use the harmonic
    // mean of the neighbouring cells; the Dirichlet faces sit half a cell
    // from the first and last cell centres, hence the factor two there.
    // Insulated top and bottom edges carry no conductance.
    let mut gw = vec![vec![0.0; nx]; ny];
    let mut ge = vec![vec![0.0; nx]; ny];
    let mut gn = vec![vec![0.0; nx]; ny];
    let mut gs = vec![vec![0.0; nx]; ny];
    for y in 0..ny {
        for x in 0..nx {
            let k = grid[y][x];
            gw[y][x] = if x == 0 {
                2.0 * k
            } else {
                harmonic_mean(k, grid[y][x - 1])
            };
            ge[y][x] = if x + 1 == nx {
                2.0 * k
            } else {
                harmonic_mean(k, grid[y][x + 1])
            };
            gn[y][x] = if y == 0 {
                0.0
            } else {
                harmonic_mean(k, grid[y - 1][x])
            };
            gs[y][x] = if y + 1 == ny {
                0.0
            } else {
                harmonic_mean(k, grid[y + 1][x])
            };
        }
    }

    // Start from the linear profile a uniform grid would carry.
    let mut temp: Vec<Vec<f64>> = (0..ny)
        .map(|_| {
            (0..nx)
                .map(|x| left_temp + (right_temp - left_temp) * ((x as f64 + 0.5) / nx as f64))
                .collect()
        })
        .collect();

    let scale = 1.0f64.max(left_temp.abs()).max(right_temp.abs());
    let tolerance = SOLVER_TOLERANCE * scale;
    let mut converged = false;
    for _sweep in 0..MAX_SWEEPS {
        let mut max_change: f64 = 0.0;
        for y in 0..ny {
            for x in 0..nx {
                let west_temp = if x == 0 { left_temp } else { temp[y][x - 1] };
                let east_temp = if x + 1 == nx {
                    right_temp
                } else {
                    temp[y][x + 1]
                };
                let numerator = gw[y][x] * west_temp
                    + ge[y][x] * east_temp
                    + if y == 0 {
                        0.0
                    } else {
                        gn[y][x] * temp[y - 1][x]
                    }
                    + if y + 1 == ny {
                        0.0
                    } else {
                        gs[y][x] * temp[y + 1][x]
                    };
                let denominator = gw[y][x] + ge[y][x] + gn[y][x] + gs[y][x];
                let gauss_seidel = numerator / denominator;
                let updated = temp[y][x] + SOR_OMEGA * (gauss_seidel - temp[y][x]);
                max_change = max_change.max((updated - temp[y][x]).abs());
                temp[y][x] = updated;
            }
        }
        if max_change <= tolerance {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(ScaleError::InvalidInput(
            "the cell problem did not converge within the sweep budget".to_string(),
        ));
    }

    // Mean flux density through the left face and through the right face
    // (both in the +x direction); average the two estimates.
    let left_flux: f64 = (0..ny)
        .map(|y| gw[y][0] * (left_temp - temp[y][0]))
        .sum::<f64>()
        / ny as f64;
    let right_flux: f64 = (0..ny)
        .map(|y| ge[y][nx - 1] * (temp[y][nx - 1] - right_temp))
        .sum::<f64>()
        / ny as f64;
    let mean_flux = 0.5 * (left_flux + right_flux);
    let effective = mean_flux * nx as f64 / (left_temp - right_temp);
    if !effective.is_finite() || effective <= 0.0 {
        return Err(ScaleError::InvalidInput(format!(
            "the cell problem produced a non-positive effective conductivity {effective}",
        )));
    }
    Ok(effective)
}

#[cfg(test)]
mod tests {
    use super::{ScaleError, effective_conductivity_2d, laminate_conductivity};

    fn close(actual: f64, expected: f64, rel: f64) -> bool {
        (actual - expected).abs() <= rel * expected.abs().max(1.0)
    }

    #[test]
    fn laminate_hand_values() {
        // Two equal layers, k = 1 and k = 3: arithmetic 2, harmonic 1.5.
        let (parallel, series) = laminate_conductivity(&[(1.0, 1.0), (1.0, 3.0)]).unwrap();
        assert!(close(parallel, 2.0, 1e-12), "parallel {parallel}");
        assert!(close(series, 1.5, 1e-12), "series {series}");
        // Unequal thicknesses: parallel is thickness-weighted, series is
        // total thickness over summed resistances (1 + 0.25 + 1 = 2.25).
        let (parallel, series) =
            laminate_conductivity(&[(2.0, 2.0), (1.0, 4.0), (1.0, 1.0)]).unwrap();
        assert!(close(parallel, 9.0 / 4.0, 1e-12), "parallel {parallel}");
        assert!(close(series, 4.0 / 2.25, 1e-12), "series {series}");
        // A single layer returns its own conductivity both ways.
        let (parallel, series) = laminate_conductivity(&[(3.0, 2.5)]).unwrap();
        assert!(close(parallel, 2.5, 1e-12));
        assert!(close(series, 2.5, 1e-12));
    }

    #[test]
    fn laminate_rejects_invalid_layers() {
        assert_eq!(
            laminate_conductivity(&[]),
            Err(ScaleError::InvalidInput(
                "a laminate needs at least one layer".to_string()
            ))
        );
        assert!(laminate_conductivity(&[(0.0, 1.0)]).is_err());
        assert!(laminate_conductivity(&[(-1.0, 1.0)]).is_err());
        assert!(laminate_conductivity(&[(1.0, 0.0)]).is_err());
        assert!(laminate_conductivity(&[(1.0, -3.0)]).is_err());
        assert!(laminate_conductivity(&[(1.0, f64::NAN)]).is_err());
        assert!(laminate_conductivity(&[(f64::INFINITY, 1.0)]).is_err());
    }

    #[test]
    fn uniform_grid_returns_uniform_conductivity() {
        let grid = vec![vec![2.5; 5]; 4];
        let effective = effective_conductivity_2d(&grid, 1.0, 0.0).unwrap();
        assert!(close(effective, 2.5, 1e-9), "effective {effective}");
    }

    #[test]
    fn layers_across_flux_match_series_mean() {
        // Columns alternate k = 1, 3: layers perpendicular to the x flux.
        let columns = [1.0, 3.0, 1.0, 3.0];
        let grid: Vec<Vec<f64>> = (0..4).map(|_| columns.to_vec()).collect();
        let effective = effective_conductivity_2d(&grid, 1.0, 0.0).unwrap();
        let (_, series) =
            laminate_conductivity(&[(1.0, 1.0), (1.0, 3.0), (1.0, 1.0), (1.0, 3.0)]).unwrap();
        assert!(close(series, 1.5, 1e-12));
        assert!(
            (effective - series).abs() <= 0.01 * series,
            "effective {effective} vs series {series}"
        );
        assert!(
            close(effective, series, 1e-6),
            "effective {effective} vs series {series}"
        );
    }

    #[test]
    fn layers_along_flux_match_parallel_mean() {
        // Rows alternate k = 1, 3: layers parallel to the x flux.
        let rows = [1.0, 3.0, 1.0, 3.0];
        let grid: Vec<Vec<f64>> = rows.iter().map(|&k| vec![k; 5]).collect();
        let effective = effective_conductivity_2d(&grid, 2.0, 0.5).unwrap();
        let (parallel, _) =
            laminate_conductivity(&[(1.0, 1.0), (1.0, 3.0), (1.0, 1.0), (1.0, 3.0)]).unwrap();
        assert!(close(parallel, 2.0, 1e-12));
        assert!(
            (effective - parallel).abs() <= 0.01 * parallel,
            "effective {effective} vs parallel {parallel}"
        );
        assert!(
            close(effective, parallel, 1e-6),
            "effective {effective} vs parallel {parallel}"
        );
    }

    #[test]
    fn checkerboard_stays_within_laminate_bounds() {
        let mut grid = vec![vec![0.0; 6]; 6];
        for (y, row) in grid.iter_mut().enumerate() {
            for (x, cell) in row.iter_mut().enumerate() {
                *cell = if (x + y) % 2 == 0 { 1.0 } else { 3.0 };
            }
        }
        let effective = effective_conductivity_2d(&grid, 1.0, 0.0).unwrap();
        // Equal area fractions: harmonic 1.5 below, arithmetic 2 above.
        assert!(effective > 1.5 && effective < 2.0, "effective {effective}");
    }

    #[test]
    fn cell_problem_rejects_invalid_grids() {
        assert!(effective_conductivity_2d(&[], 1.0, 0.0).is_err());
        assert!(effective_conductivity_2d(&[vec![]], 1.0, 0.0).is_err());
        assert!(effective_conductivity_2d(&[vec![1.0, 2.0], vec![1.0]], 1.0, 0.0).is_err());
        assert!(effective_conductivity_2d(&[vec![0.0]], 1.0, 0.0).is_err());
        assert!(effective_conductivity_2d(&[vec![f64::NAN]], 1.0, 0.0).is_err());
        assert!(effective_conductivity_2d(&[vec![1.0]], 1.0, 1.0).is_err());
        assert!(effective_conductivity_2d(&[vec![1.0]], f64::NAN, 0.0).is_err());
    }
}

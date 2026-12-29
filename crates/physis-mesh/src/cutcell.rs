//! Immersed / cut-cell volume fractions on a structured grid.
//!
//! [`cell_volume_fractions`] estimates, for every cell of a regular
//! axis-aligned grid, the fraction of the cell volume lying inside a
//! solid described by an [`Sdf`] (negative field value = inside, matching
//! [`Sdf::eval`]). The estimate is a midpoint quadrature: each cell is
//! divided into `subdiv^3` equal subcells, the field is sampled once at
//! every subcell centre, and the fraction is the share of subcell centres
//! with a negative field value.
//!
//! Convergence: subcells cut by the surface are misclassified by at most
//! the subcell volume `(cell_size / subdiv)^3`. There are
//! `O(area / (cell_size / subdiv)^2)` boundary subcells for a surface of
//! area `area`, so the absolute volume error is
//! `O(area * cell_size / subdiv)`: with the grid held fixed the error
//! decays as `O(1 / subdiv)` (and each cell fraction is exact, 0 or 1,
//! whenever every subcell centre of the cell lies strictly on one side).

use std::error::Error;
use std::fmt;

use crate::mesh::Point;
use crate::sdf::Sdf;

/// Errors produced by cut-cell volume-fraction estimation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CutcellError {
    /// A grid, cell-size or subdivision argument was invalid.
    InvalidInput(String),
    /// The signed distance field failed [`Sdf::validate`].
    InvalidSdf(String),
}

impl fmt::Display for CutcellError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CutcellError::InvalidInput(message) => {
                write!(f, "invalid cutcell input: {message}")
            }
            CutcellError::InvalidSdf(message) => write!(f, "invalid SDF: {message}"),
        }
    }
}

impl Error for CutcellError {}

fn invalid(message: String) -> CutcellError {
    CutcellError::InvalidInput(message)
}

/// Estimate the inside volume fraction of every grid cell.
///
/// The grid starts at `min` (the corner of cell `(0, 0, 0)`) and extends
/// `nx` cells along x, `ny` along y and `nz` along z, each of side
/// `cell_size`. Fractions are returned in row-major order with x varying
/// fastest: cell `(i, j, k)` is at index `(k * ny + j) * nx + i`, and
/// every entry lies in `[0, 1]`. A subcell centre counts as inside when
/// `sdf.eval(p) < 0`, the same sign convention as [`Sdf`].
///
/// # Errors
///
/// Returns [`CutcellError::InvalidSdf`] when `sdf.validate()` fails, and
/// [`CutcellError::InvalidInput`] when `min` has a non-finite component,
/// `cell_size` is not finite and positive, any grid dimension is zero,
/// `subdiv` is zero, or the grid size overflows `usize`.
pub fn cell_volume_fractions(
    sdf: &Sdf,
    min: Point,
    cell_size: f64,
    nx: usize,
    ny: usize,
    nz: usize,
    subdiv: usize,
) -> Result<Vec<f64>, CutcellError> {
    sdf.validate()
        .map_err(|err| CutcellError::InvalidSdf(err.to_string()))?;
    if !min.iter().all(|component| component.is_finite()) {
        return Err(invalid(format!(
            "grid min must have only finite components, got {min:?}"
        )));
    }
    if !cell_size.is_finite() || cell_size <= 0.0 {
        return Err(invalid(format!(
            "cell_size must be finite and greater than zero, got {cell_size}"
        )));
    }
    if nx == 0 || ny == 0 || nz == 0 {
        return Err(invalid(format!(
            "grid dimensions must be greater than zero, got nx={nx}, ny={ny}, nz={nz}"
        )));
    }
    if subdiv == 0 {
        return Err(invalid(
            "subdiv must be greater than or equal to 1".to_string(),
        ));
    }
    let cell_count = nx
        .checked_mul(ny)
        .and_then(|partial| partial.checked_mul(nz))
        .ok_or_else(|| invalid("grid dimensions overflow usize".to_string()))?;
    let subcells_per_cell = subdiv
        .checked_mul(subdiv)
        .and_then(|partial| partial.checked_mul(subdiv))
        .ok_or_else(|| invalid("subdiv^3 overflows usize".to_string()))?;
    let sub_size = cell_size / subdiv as f64;
    let mut fractions = Vec::with_capacity(cell_count);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let origin = [
                    min[0] + i as f64 * cell_size,
                    min[1] + j as f64 * cell_size,
                    min[2] + k as f64 * cell_size,
                ];
                let mut inside = 0usize;
                for sz in 0..subdiv {
                    for sy in 0..subdiv {
                        for sx in 0..subdiv {
                            let point = [
                                origin[0] + (sx as f64 + 0.5) * sub_size,
                                origin[1] + (sy as f64 + 0.5) * sub_size,
                                origin[2] + (sz as f64 + 0.5) * sub_size,
                            ];
                            if sdf.eval(point) < 0.0 {
                                inside += 1;
                            }
                        }
                    }
                }
                fractions.push(inside as f64 / subcells_per_cell as f64);
            }
        }
    }
    Ok(fractions)
}

/// Total inside volume represented by a vector of cell fractions:
/// `sum(fractions) * cell_size^3`.
///
/// The fractions are assumed to come from [`cell_volume_fractions`] (or
/// otherwise to lie in `[0, 1]`); no validation or clamping is applied.
pub fn total_inside_volume(fractions: &[f64], cell_size: f64) -> f64 {
    fractions.iter().sum::<f64>() * cell_size.powi(3)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sphere(center: Point, radius: f64) -> Sdf {
        Sdf::Sphere { center, radius }
    }

    #[test]
    fn sphere_volume_converges_with_subdiv() {
        let sdf = sphere([0.0, 0.0, 0.0], 0.5);
        let min = [-0.75, -0.75, -0.75];
        let expected = 4.0 / 3.0 * std::f64::consts::PI * 0.5_f64.powi(3);
        let coarse = cell_volume_fractions(&sdf, min, 0.25, 6, 6, 6, 4).unwrap();
        let fine = cell_volume_fractions(&sdf, min, 0.25, 6, 6, 6, 8).unwrap();
        assert_eq!(coarse.len(), 216);
        assert_eq!(fine.len(), 216);
        assert!(coarse.iter().all(|fraction| (0.0..=1.0).contains(fraction)));
        assert!(fine.iter().all(|fraction| (0.0..=1.0).contains(fraction)));
        let coarse_volume = total_inside_volume(&coarse, 0.25);
        let fine_volume = total_inside_volume(&fine, 0.25);
        let coarse_error = (coarse_volume - expected).abs();
        let fine_error = (fine_volume - expected).abs();
        println!(
            "sphere r=0.5 subdiv 4 volume {coarse_volume} subdiv 8 volume {fine_volume} expected {expected}"
        );
        assert!((fine_volume - expected).abs() <= 0.03 * expected);
        assert!(fine_error < coarse_error);
        assert_eq!(fine[(3 * 6 + 3) * 6 + 3], 1.0);
        assert_eq!(fine[0], 0.0);
    }

    #[test]
    fn half_space_box_is_exact_away_from_boundary() {
        // Box x <= 0.25 (huge in y/z): a half-space cut at x = 0.25,
        // which is a grid-cell face for min=-0.75, cell_size=0.25.
        let sdf = Sdf::Box {
            center: [-9.75, 0.0, 0.0],
            half_extents: [10.0, 10.0, 10.0],
        };
        let fractions =
            cell_volume_fractions(&sdf, [-0.75, -0.75, -0.75], 0.25, 6, 6, 6, 4).unwrap();
        for k in 0..6 {
            for j in 0..6 {
                for i in 0..6 {
                    let fraction = fractions[(k * 6 + j) * 6 + i];
                    if i <= 2 {
                        assert!(
                            (fraction - 1.0).abs() <= 1e-12,
                            "cell {i},{j},{k} = {fraction}"
                        );
                    } else if i >= 4 {
                        assert!(fraction.abs() <= 1e-12, "cell {i},{j},{k} = {fraction}");
                    }
                }
            }
        }
        // The cut aligns with a cell face, so even i=3 is fully inside.
        assert_eq!(fractions[3], 1.0);
        assert_eq!(fractions[4], 0.0);
    }

    #[test]
    fn empty_region_is_all_zero() {
        let sdf = sphere([10.0, 0.0, 0.0], 0.5);
        let fractions =
            cell_volume_fractions(&sdf, [-0.75, -0.75, -0.75], 0.25, 6, 6, 6, 4).unwrap();
        assert!(fractions.iter().all(|fraction| *fraction == 0.0));
        assert_eq!(total_inside_volume(&fractions, 0.25), 0.0);
    }

    #[test]
    fn full_inside_is_all_one() {
        let sdf = sphere([0.0, 0.0, 0.0], 10.0);
        let fractions =
            cell_volume_fractions(&sdf, [-0.75, -0.75, -0.75], 0.25, 6, 6, 6, 4).unwrap();
        assert!(fractions.iter().all(|fraction| *fraction == 1.0));
        let expected = 216.0 * 0.25_f64.powi(3);
        assert!((total_inside_volume(&fractions, 0.25) - expected).abs() < 1e-12);
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        let sdf = sphere([0.0, 0.0, 0.0], 0.5);
        let min = [-0.75, -0.75, -0.75];
        assert_eq!(
            cell_volume_fractions(&sdf, min, 0.0, 6, 6, 6, 4),
            Err(invalid(
                "cell_size must be finite and greater than zero, got 0".to_string()
            ))
        );
        assert!(cell_volume_fractions(&sdf, min, f64::NAN, 6, 6, 6, 4).is_err());
        assert!(cell_volume_fractions(&sdf, min, 0.25, 0, 6, 6, 4).is_err());
        assert!(cell_volume_fractions(&sdf, min, 0.25, 6, 6, 6, 0).is_err());
        assert!(cell_volume_fractions(&sdf, [f64::INFINITY, 0.0, 0.0], 0.25, 6, 6, 6, 4).is_err());
        let bad = sphere([0.0, 0.0, 0.0], 0.0);
        match cell_volume_fractions(&bad, min, 0.25, 6, 6, 6, 4) {
            Err(CutcellError::InvalidSdf(_)) => {}
            other => panic!("expected InvalidSdf, got {other:?}"),
        }
    }

    #[test]
    fn error_display_messages() {
        assert!(
            CutcellError::InvalidInput("bad grid".to_string())
                .to_string()
                .contains("bad grid")
        );
        assert!(
            CutcellError::InvalidSdf("radius".to_string())
                .to_string()
                .contains("radius")
        );
    }
}

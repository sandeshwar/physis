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
//! laminate identities above to rounding.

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
/// problem is a resistor network, with harmonic face conductances. It is
/// reduced exactly to the one conductance between the two held faces, which
/// is the total flux per unit temperature difference, so the temperatures
/// themselves do not matter:
///
/// ```text
/// k_eff = (mean face flux) * (domain width) / (left_temp - right_temp)
/// ```
///
/// For layers perpendicular to the flux this reproduces the series
/// harmonic mean, for layers parallel to it the arithmetic mean, and for a
/// uniform grid the uniform conductivity, each to rounding whatever the
/// contrast between the cells. The time grows as the number of cells times
/// the square of the smaller side.
///
/// # Errors
///
/// Returns [`ScaleError::InvalidInput`] when the grid is empty or ragged,
/// when any conductivity is non-finite or not positive, when a temperature
/// is non-finite or the two temperatures are equal (zero macroscopic
/// gradient).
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
    //
    // Eliminate the cells one by one (the star-mesh transform): a cell with
    // conductances g_i to its neighbours and total d is replaced by direct
    // conductances g_i g_j / d between them. Every operation adds or
    // multiplies positive numbers, so nothing cancels at any contrast.
    // Numbered along the shorter side, a cell only reaches `band` cells on.
    let along_y = ny <= nx;
    let band = nx.min(ny);
    let cells = nx * ny;
    let conductivity = |cell: usize| {
        if along_y {
            grid[cell % band][cell / band]
        } else {
            grid[cell / band][cell % band]
        }
    };
    // Conductance from a cell to the next one along the band and across it.
    let next_in_band = |cell: usize| {
        if (cell + 1).is_multiple_of(band) {
            0.0
        } else {
            harmonic_mean(conductivity(cell), conductivity(cell + 1))
        }
    };
    let next_across = |cell: usize| {
        if cell + band >= cells {
            0.0
        } else {
            harmonic_mean(conductivity(cell), conductivity(cell + band))
        }
    };
    let to_faces = |cell: usize| {
        let x = if along_y { cell / band } else { cell % band };
        let held = |at: bool| if at { 2.0 * conductivity(cell) } else { 0.0 };
        [held(x == 0), held(x + 1 == nx)]
    };
    // Row `cell % (band + 1)` holds the conductances of `cell` to the cells
    // 1, 2, ... `band` after it.
    let rows = band + 1;
    let mut links = vec![vec![0.0; rows]; rows];
    let mut faces = vec![[0.0; 2]; rows];
    let enter = |links: &mut [Vec<f64>], faces: &mut [[f64; 2]], cell: usize| {
        let row = &mut links[cell % rows];
        row.fill(0.0);
        faces[cell % rows] = [0.0; 2];
        if cell < cells {
            row[1] = next_in_band(cell);
            row[band] += next_across(cell);
            faces[cell % rows] = to_faces(cell);
        }
    };
    for cell in 0..rows {
        enter(&mut links, &mut faces, cell);
    }
    let mut through = 0.0;
    for cell in 0..cells {
        let row = std::mem::take(&mut links[cell % rows]);
        let [left, right] = faces[cell % rows];
        let total = left + right + row.iter().sum::<f64>();
        through += left / total * right;
        for (offset, &link) in row.iter().enumerate().skip(1) {
            if link == 0.0 {
                continue;
            }
            let share = link / total;
            let other = (cell + offset) % rows;
            faces[other][0] += share * left;
            faces[other][1] += share * right;
            for (further, &next) in row.iter().enumerate().skip(offset + 1) {
                links[other][further - offset] += share * next;
            }
        }
        links[cell % rows] = row;
        enter(&mut links, &mut faces, cell + rows);
    }
    let effective = through * nx as f64 / ny as f64;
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
    fn barriers_of_any_contrast_match_the_series_mean() {
        // Thin barriers across the flux, with well-conducting blocks between
        // them whose temperature only the barriers set.
        for (ny, nx) in [(2, 64), (40, 24)] {
            for low in [1e-2, 1e-8, 1e-14] {
                let column = |x: usize| match x {
                    x if x == nx / 8 => low,
                    x if x == nx / 2 => 10.0 * low,
                    _ => 1.0,
                };
                let grid = vec![(0..nx).map(column).collect::<Vec<_>>(); ny];
                let layers: Vec<_> = (0..nx).map(|x| (1.0, column(x))).collect();
                let (_, series) = laminate_conductivity(&layers).unwrap();
                let effective = effective_conductivity_2d(&grid, 1.0, 0.0).unwrap();
                assert!(
                    (effective / series - 1.0).abs() < 1e-12,
                    "{ny}x{nx}, low {low:e}: {effective:e} vs {series:e}"
                );
            }
        }
    }

    #[test]
    fn a_two_by_two_cell_matches_the_network_by_hand() {
        // Swapping rows, or turning the flux around, changes nothing.
        let solve = |g: [[f64; 2]; 2]| {
            effective_conductivity_2d(&g.map(|row| row.to_vec()), 1.0, 0.0).unwrap()
        };
        let k = solve([[1.0, 2.0], [3.0, 4.0]]);
        assert!(close(k, solve([[3.0, 4.0], [1.0, 2.0]]), 1e-14));
        assert!(close(k, solve([[2.0, 1.0], [4.0, 3.0]]), 1e-14));
        // Two node equations for a grid that is one cell wide in x:
        // rows k = 1 and 3, each with 2k to either face, so both nodes sit
        // at one half and the rows conduct in parallel.
        let column = effective_conductivity_2d(&[vec![1.0], vec![3.0]], 1.0, 0.0).unwrap();
        assert!(close(column, 2.0, 1e-14), "{column}");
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

//! Smoothed-aggregation algebraic multigrid (SA-AMG) for SPD systems.
//!
//! This module builds a multigrid hierarchy for a symmetric positive
//! definite sparse system by greedy aggregation of strongly connected
//! unknowns, smooths the tentative (piecewise constant) prolongator with
//! one damped-Jacobi step, forms coarse operators by the Galerkin product
//! A_c = P^T A P, and solves systems with recursive V-cycles whose
//! smoother is Gauss-Seidel iteration.
//!
//! # Hierarchy convention
//!
//! AmgHierarchy::levels is ordered finest first: levels[0] is the fine
//! system supplied by the caller and the last level is the coarsest. Each
//! AmgLevel stores its operator in the field a and, except on the
//! coarsest level, the prolongator from the next coarser level in the
//! field p_to_coarse. That matrix has shape n_fine by n_coarse and maps a
//! coarse-grid correction to the level that owns it:
//! x_fine += P x_coarse. The coarsest level has p_to_coarse == None.
//! Restriction is the transpose of prolongation, R = P^T, applied on the
//! fly through a locally transposed copy of P.
//!
//! # Aggregation
//!
//! Within a row i, an off-diagonal connection to j is strong when the
//! symmetrised strength s_ij = max(|a_ij|, |a_ji|) satisfies
//! s_ij >= theta * max over k != i of s_ik, with theta = 0.25. Rows
//! are visited in increasing index order; the first still-unaggregated
//! row seeds an aggregate and absorbs its still unaggregated strong
//! neighbours, smallest index first, up to a maximum aggregate size of
//! 9. Every unknown therefore ends in exactly one aggregate and the
//! assignment is fully deterministic. For a symmetric matrix
//! s_ij = |a_ij|, so this is exactly the classical test. For a
//! nonsymmetric matrix the transpose term is essential at high
//! Peclet number: upwind convection-diffusion rows couple strongly
//! only to upwind (lower-indexed) neighbours, which the lexicographic
//! pass has already aggregated, so a one-sided test based on row i
//! alone produces near-singleton aggregates (measured: first coarse
//! level of 574 from 576 unknowns at eps_diffusion = 0.001, n = 24)
//! and a diverging hierarchy. Counting a_ji restores aggregates
//! along the flow (measured sizes [576, 288, 78, 22, 10, 6] on that
//! operator) without changing any symmetric hierarchy.
//!
//! # Smoothed prolongator
//!
//! The tentative prolongator P_tent is piecewise constant: row i has a
//! single entry 1 in the column of its aggregate. The smoothed
//! prolongator is P = (I - omega D^-1 A) P_tent with omega = 4 / (3 rho),
//! where rho approximates the spectral radius of D^-1 A. The estimate
//! comes from 10 power iterations on D^-1 A started from the
//! checkerboard vector (+1, -1, +1, ...), taking the infinity norm of
//! each iterate as the radius estimate (the initial vector already has
//! infinity norm 1), with a safeguard of half the infinity-norm
//! (row-sum) bound of D^-1 A when the power estimate is suspiciously
//! small. This is the standard SA smoothing choice; the safeguard only
//! guards against a gross underestimate on coarse levels whose dominant
//! eigenvector is not checkerboard-shaped.
//!
//! # Smoother and coarse solve
//!
//! Pre-smoothing uses forward Gauss-Seidel sweeps and post-smoothing
//! uses backward Gauss-Seidel sweeps: one sweep updates each unknown
//! from the newest values of its neighbours. Gauss-Seidel is the
//! standard SA-AMG smoother, and its strong high-frequency damping
//! removes the sawtooth error a coarse correction injects before that
//! error can dominate the Euclidean residual; weighted Jacobi at
//! weight 0.8 did not achieve this on a pure smooth-mode right-hand
//! side in testing, where the first V-cycle amplified the residual.
//! The public jacobi_sweep function still provides the damped Jacobi
//! iteration x <- x + omega D^-1 (b - A x) as a standalone smoother.
//! The coarsest level is solved exactly by dense Gaussian
//! elimination with partial pivoting on CsrMatrix::to_dense, which is
//! appropriate because hierarchy construction stops once the coarsest
//! size is at most the caller supplied minimum, by level count, or when
//! aggregation stops coarsening.
//!
//! # Stopping rules for hierarchy construction
//!
//! build_hierarchy adds a coarser level only while all of the following
//! hold: the level count has not reached max_levels, the current size
//! exceeds min_coarse_size, and aggregation produced strictly fewer
//! aggregates than unknowns. When aggregation fails to coarsen,
//! construction stops before adding a degenerate level.
//!
//! # Anisotropic, nonsymmetric, and Krylov-accelerated solves
//!
//! Three matrix builders support robustness work beyond the symmetric
//! Poisson case: poisson2d_aniso for anisotropic diffusion (strong
//! coupling in x when epsilon is small; on the fine level the
//! relative per-row strength test therefore keeps y neighbours out
//! of an aggregate once epsilon falls below theta, giving
//! semicoarsening along x) and convection_diffusion_2d for
//! convection-diffusion with an upwind discretization, which is
//! nonsymmetric and diagonally dominant, and
//! poisson2d_aniso_rotated for rotated anisotropy (tensor
//! K = R diag(1, epsilon) R^T with a nine-point flux-form stencil;
//! when Kxy > 0 it has positive off-diagonal entries, so the
//! M-matrix property is lost). For nonsymmetric systems a
//! plain V-cycle has no clean convergence theory, so gmres_solve
//! provides restarted GMRES (modified Gram-Schmidt Arnoldi with
//! Givens rotations and no preconditioner) and
//! solve_amg_preconditioned_gmres wraps the same iteration with one
//! fixed V-cycle (3 pre- and 3 post-smoothing sweeps, starting from
//! zero) as a right preconditioner. Fixed smoothing counts make
//! one V-cycle a fixed linear operator, so right preconditioning
//! is legitimate without a flexible outer iteration; the docs on
//! solve_amg_preconditioned_gmres state this contract explicitly.
//!
//! Measured limits on the robustness cases (the tests assert these
//! counts with margin): on the rotated operator (epsilon = 0.01,
//! theta = pi/4, n = 16) plain AMG converges in 8 cycles with mean
//! V-cycle factor 0.068 and AMG-GMRES beats plain GMRES 105 to 6
//! iterations. On the high-Peclet convection operator
//! (eps_diffusion = 0.001, n = 24) the stationary V-cycle diverges
//! (relative residual multiplied by a measured factor of about 74
//! in one cycle), yet the same V-cycle as a GMRES preconditioner
//! converges in 6 iterations against 99 plain: for strongly
//! nonsymmetric operators the preconditioned-GMRES path is the
//! robust one and stationary `solve_amg` must not be assumed to
//! converge. [`ilu0_preconditioner`] with
//! `solve_ilu0_preconditioned_gmres` provides an ILU(0) alternative
//! fixed linear preconditioner (measured 7 iterations against 99
//! plain on the same high-Peclet operator; ILU(0) is the exact
//! inverse on tridiagonal matrices). Both preconditioners are
//! fixed linear operators, so the right-preconditioned GMRES
//! argument above applies to ILU(0) unchanged.

use std::collections::HashMap;
use std::error::Error;
use std::fmt;

use crate::sparse::CsrMatrix;

/// Strong-connection threshold theta: an off-diagonal connection is
/// strong when its symmetrised strength `max(|a_ij|, |a_ji|)` is at
/// least this fraction of the largest such strength in its row.
const THETA: f64 = 0.25;

/// Maximum number of unknowns in one aggregate, seed included.
const MAX_AGGREGATE_SIZE: usize = 9;

/// Power iterations used to estimate the spectral radius of D^-1 A for
/// prolongator smoothing.
const POWER_ITERATIONS: usize = 10;

/// Default level cap used by solve_amg.
const DEFAULT_MAX_LEVELS: usize = 20;

/// Default coarsest-level target size used by solve_amg.
const DEFAULT_MIN_COARSE_SIZE: usize = 8;

/// Pre-smoothing sweeps per V-cycle level in solve_amg.
const PRE_SMOOTH: usize = 3;

/// Post-smoothing sweeps per V-cycle level in solve_amg.
const POST_SMOOTH: usize = 3;

/// Errors returned by the algebraic multigrid operations.
#[derive(Clone, Debug, PartialEq)]
pub enum AmgError {
    /// Matrix and vector dimensions do not agree.
    DimensionMismatch(String),
    /// An input is unusable for AMG, for example an empty matrix, a
    /// zero level budget, a non-positive tolerance, or a zero diagonal
    /// entry where Jacobi information is required.
    InvalidInput(String),
    /// The requested tolerance was not reached within the cycle budget.
    NonConverged {
        /// Relative residual norm(r) / norm(b) when the solver gave up.
        rel_residual: f64,
    },
}

impl fmt::Display for AmgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch(message) => {
                write!(f, "dimension mismatch: {message}")
            }
            Self::InvalidInput(message) => {
                write!(f, "invalid input: {message}")
            }
            Self::NonConverged { rel_residual } => {
                write!(f, "AMG did not converge (relative residual {rel_residual})")
            }
        }
    }
}

impl Error for AmgError {}

/// One level of an AmgHierarchy.
///
/// Field a is the operator on this level (the Galerkin coarse operator
/// for every level except the finest, which stores the matrix supplied
/// by the caller). Field p_to_coarse is the smoothed prolongator mapping
/// corrections from the next coarser level to this one, of shape
/// n_this by n_next; it is None exactly on the coarsest level.
#[derive(Clone, Debug, PartialEq)]
pub struct AmgLevel {
    /// Operator on this level.
    pub a: CsrMatrix,
    /// Prolongator to the next coarser level, or None on the coarsest.
    pub p_to_coarse: Option<CsrMatrix>,
}

/// A smoothed-aggregation AMG hierarchy, finest level first.
#[derive(Clone, Debug, PartialEq)]
pub struct AmgHierarchy {
    /// Levels ordered from finest to coarsest.
    pub levels: Vec<AmgLevel>,
}

impl AmgHierarchy {
    /// Number of unknowns on each level, finest first.
    pub fn sizes(&self) -> Vec<usize> {
        self.levels.iter().map(|level| level.a.nrows).collect()
    }
}

/// Result of a successful solve_amg run.
#[derive(Clone, Debug, PartialEq)]
pub struct AmgResult {
    /// Solution vector.
    pub x: Vec<f64>,
    /// V-cycles performed.
    pub cycles: usize,
    /// Final relative residual norm(b - A x) / norm(b).
    pub rel_residual: f64,
    /// Number of unknowns on each hierarchy level, finest first.
    pub hierarchy_sizes: Vec<usize>,
}

/// Result of a successful GMRES run, shared by gmres_solve and
/// solve_amg_preconditioned_gmres.
#[derive(Clone, Debug, PartialEq)]
pub struct GmresResult {
    /// Solution vector.
    pub x: Vec<f64>,
    /// Total Arnoldi (inner) iterations performed across all restarts.
    pub iterations: usize,
    /// Final true relative residual norm(b - A x) / norm(b).
    pub rel_residual: f64,
}

fn mismatch(message: String) -> AmgError {
    AmgError::DimensionMismatch(message)
}

fn invalid(message: String) -> AmgError {
    AmgError::InvalidInput(message)
}

/// Validates squareness and basic CSR structural consistency.
fn validate_square(matrix: &CsrMatrix, operation: &str) -> Result<(), AmgError> {
    if matrix.nrows != matrix.ncols {
        return Err(mismatch(format!(
            "{operation} needs a square matrix, got {} by {}",
            matrix.nrows, matrix.ncols
        )));
    }
    if matrix.row_ptr.len() != matrix.nrows + 1
        || matrix.cols.len() != matrix.data.len()
        || matrix.row_ptr.last() != Some(&matrix.data.len())
    {
        return Err(mismatch(format!(
            "{operation} received structurally inconsistent CSR storage"
        )));
    }
    Ok(())
}

/// Returns the stored entries of one row as parallel column/value slices.
fn row_entries(matrix: &CsrMatrix, row: usize) -> (&[usize], &[f64]) {
    let start = matrix.row_ptr[row];
    let end = matrix.row_ptr[row + 1];
    let cols = matrix.cols.get(start..end).unwrap_or(&[]);
    let data = matrix.data.get(start..end).unwrap_or(&[]);
    (cols, data)
}

/// Transposes a CSR matrix, with column indices sorted within each row.
fn transpose_csr(matrix: &CsrMatrix) -> CsrMatrix {
    let mut counts = vec![0usize; matrix.ncols];
    for &col in &matrix.cols {
        if col < matrix.ncols {
            counts[col] += 1;
        }
    }
    let mut row_ptr = Vec::with_capacity(matrix.ncols + 1);
    row_ptr.push(0);
    for &count in &counts {
        row_ptr.push(row_ptr.last().unwrap() + count);
    }
    let mut next = row_ptr.clone();
    let mut cols = vec![0usize; matrix.cols.len()];
    let mut data = vec![0.0f64; matrix.cols.len()];
    for (row, pair) in matrix.row_ptr.windows(2).enumerate() {
        let start = pair[0];
        let end = pair[1].min(matrix.cols.len());
        for position in start..end {
            let col = matrix.cols[position];
            if col >= matrix.ncols {
                continue;
            }
            let destination = next[col];
            cols[destination] = row;
            data[destination] = matrix.data[position];
            next[col] += 1;
        }
    }
    CsrMatrix {
        nrows: matrix.ncols,
        ncols: matrix.nrows,
        row_ptr,
        cols,
        data,
    }
}

/// Builds a CSR matrix from rows of (column, value) pairs sorted by
/// column, dropping exact zeros.
fn csr_from_rows(nrows: usize, ncols: usize, rows: Vec<Vec<(usize, f64)>>) -> CsrMatrix {
    let mut row_ptr = Vec::with_capacity(nrows + 1);
    row_ptr.push(0);
    let mut cols = Vec::new();
    let mut data = Vec::new();
    for row in rows {
        for (col, value) in row {
            if value != 0.0 && col < ncols {
                cols.push(col);
                data.push(value);
            }
        }
        row_ptr.push(cols.len());
    }
    CsrMatrix {
        nrows,
        ncols,
        row_ptr,
        cols,
        data,
    }
}

/// Computes A B for CSR operands by accumulating each output row in a
/// hash map keyed by column, then emitting columns in sorted order.
fn csr_matmat(a: &CsrMatrix, b: &CsrMatrix) -> Result<CsrMatrix, AmgError> {
    if a.ncols != b.nrows {
        return Err(mismatch(format!(
            "matrix product needs matching inner dimensions, got {} by {} times {} by {}",
            a.nrows, a.ncols, b.nrows, b.ncols
        )));
    }
    let mut rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(a.nrows);
    for i in 0..a.nrows {
        let mut accumulated: HashMap<usize, f64> = HashMap::new();
        let (a_cols, a_data) = row_entries(a, i);
        for (&mid, &a_value) in a_cols.iter().zip(a_data) {
            if a_value == 0.0 || mid >= b.nrows {
                continue;
            }
            let (b_cols, b_data) = row_entries(b, mid);
            for (&col, &b_value) in b_cols.iter().zip(b_data) {
                *accumulated.entry(col).or_insert(0.0) += a_value * b_value;
            }
        }
        let mut row_vec: Vec<(usize, f64)> = accumulated
            .into_iter()
            .filter(|(_, value)| *value != 0.0)
            .collect();
        row_vec.sort_by_key(|&(col, _)| col);
        rows.push(row_vec);
    }
    Ok(csr_from_rows(a.nrows, b.ncols, rows))
}

/// Greedy maximal aggregation based on strong connections.
///
/// Rows are scanned in order. An unaggregated row seeds a new aggregate
/// and absorbs its unaggregated strong neighbours (smallest index first)
/// until the aggregate reaches MAX_AGGREGATE_SIZE members.
///
/// Strength is measured on the symmetrised connection
/// `s_ij = max(|a_ij|, |a_ji|)`: a neighbour is a candidate when it
/// appears in row `i` of `A` or in row `i` of `A^T` (equivalently, in
/// column `i` of `A`), and it is strong when `s_ij` is at least
/// `THETA` times the largest `s_ik` over `k != i`. For a symmetric
/// matrix `s_ij = |a_ij|` and this is exactly the classical relative
/// strength test. For a nonsymmetric matrix the transpose term
/// matters: in upwind convection-diffusion the strong entries of a
/// row point at the upwind (lower-indexed) neighbours, which the
/// lexicographic greedy pass has usually already aggregated, so a
/// one-sided test based on row `i` alone leaves almost every seed a
/// singleton at high Peclet number and the hierarchy stops
/// coarsening. The transpose entry `a_ji` is large precisely for the
/// downwind (higher-indexed) neighbour whose own row couples strongly
/// back to the seed, so counting it restores genuine aggregates
/// along the flow while leaving every symmetric case unchanged.
fn aggregate(matrix: &CsrMatrix) -> Vec<Vec<usize>> {
    let n = matrix.nrows;
    let transpose = transpose_csr(matrix);
    let mut aggregate_of: Vec<Option<usize>> = vec![None; n];
    let mut aggregates: Vec<Vec<usize>> = Vec::new();
    for seed in 0..n {
        if aggregate_of[seed].is_some() {
            continue;
        }
        let aggregate_index = aggregates.len();
        let mut members = vec![seed];
        // Symmetrised connection strengths s_seed,j for every neighbour
        // appearing in row seed of A or of A^T.
        let mut strength: HashMap<usize, f64> = HashMap::new();
        for source in [matrix, &transpose] {
            let (cols, data) = row_entries(source, seed);
            for (&col, &value) in cols.iter().zip(data) {
                if col != seed {
                    let slot = strength.entry(col).or_insert(0.0);
                    *slot = slot.max(value.abs());
                }
            }
        }
        let max_strength = strength.values().cloned().fold(0.0f64, f64::max);
        if max_strength > 0.0 {
            let threshold = THETA * max_strength;
            let mut strong: Vec<usize> = strength
                .into_iter()
                .filter(|&(_, value)| value >= threshold)
                .map(|(col, _)| col)
                .collect();
            strong.sort_unstable();
            strong.dedup();
            for candidate in strong {
                if members.len() >= MAX_AGGREGATE_SIZE {
                    break;
                }
                if candidate < n
                    && aggregate_of[candidate].is_none()
                    && !members.contains(&candidate)
                {
                    members.push(candidate);
                }
            }
        }
        for &member in &members {
            aggregate_of[member] = Some(aggregate_index);
        }
        aggregates.push(members);
    }
    aggregates
}

/// Estimates the spectral radius of D^-1 A attached to matrix.
///
/// Ten power iterations are run from the checkerboard starting vector,
/// normalising by the infinity norm each step so each ratio
/// norm_inf(D^-1 A v) / norm_inf(v) estimates the radius. The result is
/// raised to at least half of the infinity-norm bound
/// max_i sum_j |(D^-1 A)_ij| as a safeguard against a gross underestimate
/// when the dominant eigenvector is far from checkerboard shaped; see
/// the module documentation.
fn estimate_spectral_radius(matrix: &CsrMatrix, diag: &[f64]) -> f64 {
    let n = matrix.nrows;
    if n == 0 {
        return 0.0;
    }
    let mut vector: Vec<f64> = (0..n)
        .map(|index| if index % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let mut estimate = 0.0f64;
    for _ in 0..POWER_ITERATIONS {
        let product = matrix.matvec(&vector);
        let mut norm_inf = 0.0f64;
        let mut next = Vec::with_capacity(n);
        for (&value, &diagonal_entry) in product.iter().zip(diag) {
            let scaled = value / diagonal_entry;
            norm_inf = norm_inf.max(scaled.abs());
            next.push(scaled);
        }
        if norm_inf == 0.0 || !norm_inf.is_finite() {
            return 0.0;
        }
        estimate = norm_inf;
        for value in &mut next {
            *value /= norm_inf;
        }
        vector = next;
    }
    let mut bound = 0.0f64;
    for (row, &diagonal_entry) in diag.iter().enumerate() {
        let (_, data) = row_entries(matrix, row);
        let row_sum: f64 = data.iter().map(|value| value.abs()).sum();
        bound = bound.max(row_sum / diagonal_entry.abs());
    }
    estimate.max(0.5 * bound)
}

/// Builds the smoothed prolongator for one coarsening step:
/// P = (I - omega D^-1 A) P_tent with omega = 4 / (3 rho) and rho from
/// estimate_spectral_radius.
fn smoothed_prolongator(
    matrix: &CsrMatrix,
    aggregate_of: &[Option<usize>],
    diag: &[f64],
) -> Result<CsrMatrix, AmgError> {
    let n = matrix.nrows;
    let n_coarse = aggregate_of
        .iter()
        .filter_map(|entry| *entry)
        .max()
        .map_or(0, |max_index| max_index + 1);
    // Tentative piecewise-constant prolongator: one entry of 1 per row.
    let tentative = CsrMatrix {
        nrows: n,
        ncols: n_coarse,
        row_ptr: (0..=n).collect(),
        cols: aggregate_of
            .iter()
            .map(|&entry| entry.unwrap_or(0))
            .collect(),
        data: vec![1.0f64; n],
    };
    let a_tentative = csr_matmat(matrix, &tentative)?;
    let rho = estimate_spectral_radius(matrix, diag);
    let omega = if rho > 0.0 && rho.is_finite() {
        4.0 / (3.0 * rho)
    } else {
        0.0
    };
    let mut rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n);
    for row in 0..n {
        let mut accumulated: HashMap<usize, f64> = HashMap::new();
        if let Some(coarse) = aggregate_of[row] {
            accumulated.insert(coarse, 1.0);
        }
        let (cols, data) = row_entries(&a_tentative, row);
        for (&col, &value) in cols.iter().zip(data) {
            *accumulated.entry(col).or_insert(0.0) -= omega * value / diag[row];
        }
        let mut row_vec: Vec<(usize, f64)> = accumulated
            .into_iter()
            .filter(|(_, value)| *value != 0.0)
            .collect();
        row_vec.sort_by_key(|&(col, _)| col);
        rows.push(row_vec);
    }
    Ok(csr_from_rows(n, n_coarse, rows))
}

/// Returns the diagonal of matrix, rejecting zero or non-finite entries
/// because both the Jacobi smoother and prolongator smoothing divide by
/// it.
fn checked_diagonal(matrix: &CsrMatrix) -> Result<Vec<f64>, AmgError> {
    let diag = matrix.diagonal();
    for (index, &entry) in diag.iter().enumerate() {
        if entry == 0.0 || !entry.is_finite() {
            return Err(invalid(format!(
                "zero or non-finite diagonal entry at index {index}"
            )));
        }
    }
    Ok(diag)
}

/// Builds a smoothed-aggregation hierarchy for the SPD system with
/// operator a.
///
/// Aggregation uses the strong-connection threshold theta = 0.25
/// documented at module level. Construction stops at the coarsest level
/// once max_levels levels exist, once the current size is at most
/// min_coarse_size (values of 0 are clamped to 1), or when aggregation
/// fails to reduce the unknown count, in which case no degenerate level
/// is added.
///
/// Returns AmgError::DimensionMismatch for a non-square or structurally
/// inconsistent matrix, and AmgError::InvalidInput for an empty matrix,
/// max_levels == 0, or a zero/non-finite diagonal entry.
pub fn build_hierarchy(
    a: &CsrMatrix,
    max_levels: usize,
    min_coarse_size: usize,
) -> Result<AmgHierarchy, AmgError> {
    validate_square(a, "build_hierarchy")?;
    if a.nrows == 0 {
        return Err(invalid("AMG requires a non-empty matrix".to_string()));
    }
    if max_levels == 0 {
        return Err(invalid("max_levels must be at least 1".to_string()));
    }
    let effective_min_coarse = min_coarse_size.max(1);
    let mut levels: Vec<AmgLevel> = Vec::new();
    let mut current = a.clone();
    loop {
        let diag = checked_diagonal(&current)?;
        if levels.len() + 1 >= max_levels || current.nrows <= effective_min_coarse {
            levels.push(AmgLevel {
                a: current,
                p_to_coarse: None,
            });
            break;
        }
        let aggregates = aggregate(&current);
        let n_coarse = aggregates.len();
        if n_coarse == 0 || n_coarse >= current.nrows {
            levels.push(AmgLevel {
                a: current,
                p_to_coarse: None,
            });
            break;
        }
        let mut aggregate_of: Vec<Option<usize>> = vec![None; current.nrows];
        for (index, members) in aggregates.iter().enumerate() {
            for &member in members {
                aggregate_of[member] = Some(index);
            }
        }
        let prolongation = smoothed_prolongator(&current, &aggregate_of, &diag)?;
        let a_prolongation = csr_matmat(&current, &prolongation)?;
        let restriction = transpose_csr(&prolongation);
        let coarse = csr_matmat(&restriction, &a_prolongation)?;
        levels.push(AmgLevel {
            a: current,
            p_to_coarse: Some(prolongation),
        });
        current = coarse;
    }
    Ok(AmgHierarchy { levels })
}

/// Applies iters damped Jacobi sweeps
/// x <- x + omega D^-1 (b - A x) in place.
///
/// Every sweep computes the full residual from the previous iterate
/// before updating, which is what makes the iteration Jacobi (rather
/// than Gauss-Seidel) and keeps the update independent of row ordering
/// within a sweep. V-cycles instead smooth with Gauss-Seidel sweeps
/// (see the module documentation); this weighted Jacobi sweep is the
/// simple standalone smoother and is exercised directly in the tests.
///
/// Returns AmgError::DimensionMismatch if a is not square or x/b have
/// the wrong length, and AmgError::InvalidInput for a non-finite omega
/// or a zero/non-finite diagonal entry.
pub fn jacobi_sweep(
    a: &CsrMatrix,
    x: &mut [f64],
    b: &[f64],
    omega: f64,
    iters: usize,
) -> Result<(), AmgError> {
    validate_square(a, "jacobi_sweep")?;
    if x.len() != a.nrows || b.len() != a.nrows {
        return Err(mismatch(format!(
            "jacobi_sweep expects vectors of length {}, got x of length {} and b of length {}",
            a.nrows,
            x.len(),
            b.len()
        )));
    }
    if !omega.is_finite() {
        return Err(invalid("Jacobi omega must be finite".to_string()));
    }
    if iters == 0 {
        return Ok(());
    }
    let diag = checked_diagonal(a)?;
    for _ in 0..iters {
        let product = a
            .try_matvec(x)
            .map_err(|error| mismatch(error.to_string()))?;
        for index in 0..a.nrows {
            x[index] += omega * (b[index] - product[index]) / diag[index];
        }
    }
    Ok(())
}

/// Applies iters Gauss-Seidel sweeps in place, forward if reverse is
/// false and backward otherwise.
///
/// One sweep updates each unknown in order from the newest values of
/// its neighbours: x_i gets (b_i - sum over j != i of a_ij x_j) / a_ii,
/// reading x entries already updated during this sweep. V-cycles use
/// forward sweeps before the coarse correction and backward sweeps
/// after it, which makes the combined cycle symmetric.
///
/// Returns AmgError::DimensionMismatch if a is not square or x/b have
/// the wrong length, and AmgError::InvalidInput for a zero or
/// non-finite diagonal entry.
fn gauss_seidel_sweep(
    a: &CsrMatrix,
    x: &mut [f64],
    b: &[f64],
    reverse: bool,
    iters: usize,
) -> Result<(), AmgError> {
    validate_square(a, "gauss_seidel_sweep")?;
    if x.len() != a.nrows || b.len() != a.nrows {
        return Err(mismatch(format!(
            "gauss_seidel_sweep expects vectors of length {}, got x of length {} and b of length {}",
            a.nrows,
            x.len(),
            b.len()
        )));
    }
    if iters == 0 {
        return Ok(());
    }
    let diag = checked_diagonal(a)?;
    let mut order: Vec<usize> = (0..a.nrows).collect();
    if reverse {
        order.reverse();
    }
    for _ in 0..iters {
        for &row in &order {
            let (cols, data) = row_entries(a, row);
            let mut off_diagonal_sum = 0.0f64;
            for (&col, &value) in cols.iter().zip(data) {
                if col != row {
                    off_diagonal_sum += value * x[col];
                }
            }
            x[row] = (b[row] - off_diagonal_sum) / diag[row];
        }
    }
    Ok(())
}

/// Solves a small square system by dense Gaussian elimination with
/// partial pivoting on the expanded matrix.
fn dense_solve(a: &CsrMatrix, b: &[f64]) -> Result<Vec<f64>, AmgError> {
    validate_square(a, "dense_solve")?;
    if b.len() != a.nrows {
        return Err(mismatch(format!(
            "dense_solve expects a right-hand side of length {}, got {}",
            a.nrows,
            b.len()
        )));
    }
    let n = a.nrows;
    if n == 0 {
        return Err(invalid("cannot solve an empty system".to_string()));
    }
    let dense = a.to_dense();
    let scale = dense
        .iter()
        .flatten()
        .fold(0.0f64, |best, &value| best.max(value.abs()));
    if scale == 0.0 || !scale.is_finite() {
        return Err(invalid(
            "cannot solve a system with a zero or non-finite matrix".to_string(),
        ));
    }
    let pivot_tolerance = 1e-12 * scale;
    let mut augmented: Vec<Vec<f64>> = dense
        .into_iter()
        .zip(b)
        .map(|(mut row, &rhs)| {
            row.push(rhs);
            row
        })
        .collect();
    for column in 0..n {
        let pivot_row = (column..n)
            .max_by(|&left, &right| {
                augmented[left][column]
                    .abs()
                    .partial_cmp(&augmented[right][column].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        if augmented[pivot_row][column].abs() <= pivot_tolerance {
            return Err(invalid(format!(
                "singular matrix: pivot {column} is zero to working precision"
            )));
        }
        if pivot_row != column {
            augmented.swap(column, pivot_row);
        }
        let (head, tail) = augmented.split_at_mut(column + 1);
        let pivot_row = &head[column];
        let pivot = pivot_row[column];
        for row_slice in tail {
            let factor = row_slice[column] / pivot;
            if factor != 0.0 {
                for (target, &pivot_entry) in
                    row_slice[column..].iter_mut().zip(&pivot_row[column..])
                {
                    *target -= factor * pivot_entry;
                }
            }
        }
    }
    let mut x = vec![0.0f64; n];
    for row in (0..n).rev() {
        let mut sum = augmented[row][n];
        for column in row + 1..n {
            sum -= augmented[row][column] * x[column];
        }
        x[row] = sum / augmented[row][row];
    }
    if x.iter().any(|value| !value.is_finite()) {
        return Err(invalid(
            "dense solve produced a non-finite solution".to_string(),
        ));
    }
    Ok(x)
}

/// Applies one multigrid V-cycle starting at level of hierarchy h.
///
/// The level system is A_level x = b: pre forward Gauss-Seidel sweeps,
/// residual restriction r_c = P^T (b - A x), a recursive coarse
/// correction, prolongation of the correction, and backward
/// Gauss-Seidel post sweeps. On the
/// coarsest level the operator is solved directly by dense Gaussian
/// elimination and x is overwritten with that solution, regardless of
/// the smoothing counts.
///
/// Returns AmgError::InvalidInput for an empty hierarchy, an
/// out-of-range level, or a singular coarsest operator, and
/// AmgError::DimensionMismatch when b or x do not match the level size
/// or a stored prolongator has inconsistent shape.
pub fn vcycle(
    h: &AmgHierarchy,
    level: usize,
    b: &[f64],
    x: &mut [f64],
    pre: usize,
    post: usize,
) -> Result<(), AmgError> {
    if h.levels.is_empty() {
        return Err(invalid(
            "cannot run a V-cycle on an empty hierarchy".to_string(),
        ));
    }
    if level >= h.levels.len() {
        return Err(invalid(format!(
            "multigrid level {level} is out of range for {} levels",
            h.levels.len()
        )));
    }
    let current = &h.levels[level];
    validate_square(&current.a, "vcycle")?;
    if b.len() != current.a.nrows || x.len() != current.a.nrows {
        return Err(mismatch(format!(
            "vcycle at level {level} expects vectors of length {}, got b of length {} and x of length {}",
            current.a.nrows,
            b.len(),
            x.len()
        )));
    }
    let is_coarsest = level + 1 >= h.levels.len() || current.p_to_coarse.is_none();
    if is_coarsest {
        let solution = dense_solve(&current.a, b)?;
        x.copy_from_slice(&solution);
        return Ok(());
    }
    let prolongation = current
        .p_to_coarse
        .as_ref()
        .ok_or_else(|| invalid("non-coarsest level is missing its prolongator".to_string()))?;
    gauss_seidel_sweep(&current.a, x, b, false, pre)?;
    let product = current
        .a
        .try_matvec(x)
        .map_err(|error| mismatch(error.to_string()))?;
    let residual: Vec<f64> = b
        .iter()
        .zip(&product)
        .map(|(&rhs, &value)| rhs - value)
        .collect();
    let restriction = transpose_csr(prolongation);
    let coarse_residual = restriction
        .try_matvec(&residual)
        .map_err(|error| mismatch(error.to_string()))?;
    let coarse_size = h.levels[level + 1].a.nrows;
    if coarse_residual.len() != coarse_size {
        return Err(mismatch(format!(
            "restricted residual has length {} but level {} has {} unknowns",
            coarse_residual.len(),
            level + 1,
            coarse_size
        )));
    }
    let mut coarse_correction = vec![0.0f64; coarse_size];
    vcycle(
        h,
        level + 1,
        &coarse_residual,
        &mut coarse_correction,
        pre,
        post,
    )?;
    let correction = prolongation
        .try_matvec(&coarse_correction)
        .map_err(|error| mismatch(error.to_string()))?;
    if correction.len() != x.len() {
        return Err(mismatch(format!(
            "prolongated correction has length {} but level {level} has {} unknowns",
            correction.len(),
            x.len()
        )));
    }
    for (value, &delta) in x.iter_mut().zip(&correction) {
        *value += delta;
    }
    gauss_seidel_sweep(&current.a, x, b, true, post)?;
    Ok(())
}

fn euclidean_norm(vector: &[f64]) -> f64 {
    vector
        .iter()
        .map(|&value| value * value)
        .sum::<f64>()
        .sqrt()
}

/// True relative residual norm(b - A x) / norm(b) for a non-zero b.
fn relative_residual(a: &CsrMatrix, x: &[f64], b: &[f64]) -> Result<f64, AmgError> {
    let product = a
        .try_matvec(x)
        .map_err(|error| mismatch(error.to_string()))?;
    let residual_norm = b
        .iter()
        .zip(&product)
        .map(|(&rhs, &value)| rhs - value)
        .map(|difference| difference * difference)
        .sum::<f64>()
        .sqrt();
    let rhs_norm = euclidean_norm(b);
    if rhs_norm == 0.0 {
        Ok(residual_norm)
    } else {
        Ok(residual_norm / rhs_norm)
    }
}

/// Solves A x = b by repeated SA-AMG V-cycles from x = 0.
///
/// The hierarchy is built with at most DEFAULT_MAX_LEVELS levels down to
/// a coarsest size of DEFAULT_MIN_COARSE_SIZE; each cycle applies 3
/// forward pre-smoothing and 3 backward post-smoothing Gauss-Seidel
/// sweeps per level.
/// Iteration stops as soon as the true relative residual
/// norm(b - A x) / norm(b) <= tol and reports the cycle count. A zero
/// right-hand side returns the zero solution with zero cycles.
///
/// Returns AmgError::DimensionMismatch for a non-square operator or a
/// right-hand side of the wrong length, AmgError::InvalidInput for an
/// empty operator, a non-positive/non-finite tol, or max_cycles == 0,
/// and AmgError::NonConverged when max_cycles cycles are exhausted
/// first.
pub fn solve_amg(
    a: &CsrMatrix,
    b: &[f64],
    tol: f64,
    max_cycles: usize,
) -> Result<AmgResult, AmgError> {
    validate_square(a, "solve_amg")?;
    if a.nrows == 0 {
        return Err(invalid("AMG requires a non-empty matrix".to_string()));
    }
    if b.len() != a.nrows {
        return Err(mismatch(format!(
            "solve_amg expects a right-hand side of length {}, got {}",
            a.nrows,
            b.len()
        )));
    }
    if tol <= 0.0 || !tol.is_finite() {
        return Err(invalid("tolerance must be positive and finite".to_string()));
    }
    if max_cycles == 0 {
        return Err(invalid("max_cycles must be at least 1".to_string()));
    }
    let hierarchy = build_hierarchy(a, DEFAULT_MAX_LEVELS, DEFAULT_MIN_COARSE_SIZE)?;
    let hierarchy_sizes = hierarchy.sizes();
    let mut x = vec![0.0f64; a.nrows];
    if euclidean_norm(b) == 0.0 {
        return Ok(AmgResult {
            x,
            cycles: 0,
            rel_residual: 0.0,
            hierarchy_sizes,
        });
    }
    let mut rel_residual = 1.0f64;
    for cycle in 1..=max_cycles {
        vcycle(&hierarchy, 0, b, &mut x, PRE_SMOOTH, POST_SMOOTH)?;
        rel_residual = relative_residual(a, &x, b)?;
        if rel_residual <= tol {
            return Ok(AmgResult {
                x,
                cycles: cycle,
                rel_residual,
                hierarchy_sizes,
            });
        }
    }
    Err(AmgError::NonConverged { rel_residual })
}

/// Builds the anisotropic two-dimensional Dirichlet Laplacian on an
/// n by n interior grid with unknown numbering row-major over the
/// grid, as in sparse::poisson2d.
///
/// Every row has diagonal entry 2 (1 + epsilon), entry -1 for each
/// in-grid x neighbour, and entry -epsilon for each in-grid y
/// neighbour. Neighbours on the Dirichlet boundary contribute no
/// entry (the boundary value is zero) but the diagonal stays
/// 2 (1 + epsilon), matching the boundary convention of
/// sparse::poisson2d. With epsilon = 1 the result equals
/// sparse::poisson2d(n); with epsilon small the coupling is strong
/// in x and weak in y, and the relative per-row strength test used
/// for aggregation then forms aggregates along x lines only
/// (semicoarsening). epsilon is expected to be non-negative;
/// negative values still assemble the same arithmetic stencil,
/// which is not a diffusion operator. poisson2d_aniso(0, epsilon)
/// is the empty matrix, and an epsilon of exactly 0 stores no
/// y-neighbour entries.
pub fn poisson2d_aniso(n: usize, epsilon: f64) -> CsrMatrix {
    if n == 0 {
        return csr_from_rows(0, 0, Vec::new());
    }
    let size = n * n;
    let diagonal = 2.0 * (1.0 + epsilon);
    let mut rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(size);
    for iy in 0..n {
        for ix in 0..n {
            let index = iy * n + ix;
            let mut row: Vec<(usize, f64)> = Vec::with_capacity(5);
            if iy > 0 {
                row.push((index - n, -epsilon));
            }
            if ix > 0 {
                row.push((index - 1, -1.0));
            }
            row.push((index, diagonal));
            if ix + 1 < n {
                row.push((index + 1, -1.0));
            }
            if iy + 1 < n {
                row.push((index + n, -epsilon));
            }
            rows.push(row);
        }
    }
    csr_from_rows(size, size, rows)
}

/// Builds the rotated-anisotropic diffusion operator `-div(K grad u)`
/// on an `n` by `n` interior grid with unknown numbering row-major over
/// the grid, where the diffusion tensor is
/// `K = R diag(1, epsilon) R^T` and `R` is rotation through `theta`.
/// The tensor components are
///
/// ```text
/// Kxx = cos^2(theta) + epsilon sin^2(theta)
/// Kyy = sin^2(theta) + epsilon cos^2(theta)
/// Kxy = cos(theta) sin(theta) (1 - epsilon)
/// ```
///
/// # Finite-volume derivation of the nine-point stencil
///
/// The grid spacing is `h = 1 / (n + 1)`. Integrating `-div(K grad u)`
/// over the dual cell around a grid point `P` turns the operator into
/// a sum of outward face fluxes. The east-face flux is
/// `Kxx u_x + Kxy u_y` there, with the normal derivative
/// `u_x ~= (u_E - u_P) / h` and the tangential derivative obtained by
/// averaging along the face: interpolating `(u_N + u_NE) / 2` at
/// `(x + h/2, y + h)` and `(u_S + u_SE) / 2` at `(x + h/2, y - h)` and
/// differencing over `2h` gives
/// `u_y ~= (u_N + u_NE - u_S - u_SE) / (4h)` at the east face.
/// The west, north and south face fluxes use the cyclic analogues
/// (tangential derivative averaged from the two neighbouring faces in
/// the tangential direction). Writing the scaled operator
/// `h^2 * (-div(K grad u))` as minus the sum of the four scaled face
/// fluxes `h * F_face` (the overall `1 / h^2` factor is omitted,
/// matching `poisson2d_aniso` and `sparse::poisson2d`), the cross
/// terms in the two cardinal directions cancel in pairs and the
/// diagonal-neighbour terms accumulate, giving the standard stencil
///
/// ```text
/// u_NW (+Kxy/2)   u_N (-Kyy)    u_NE (-Kxy/2)
/// u_W  (-Kxx)     u_P (2(Kxx+Kyy))  u_E (-Kxx)
/// u_SW (-Kxy/2)   u_S (-Kyy)    u_SE (+Kxy/2)
/// ```
///
/// Neighbours outside the grid are Dirichlet boundary values (zero),
/// so those entries are omitted while the diagonal keeps all four
/// face contributions, exactly as in the other builders here. The
/// omission of a boundary neighbour never breaks symmetry: the
/// stencil coefficient depends only on the neighbour offset and
/// `c_{-delta} = c_{delta}` for every offset, so the entry written
/// for a pair of unknowns is the identical floating-point value in
/// both rows and the assembled matrix is exactly symmetric by
/// construction. For `epsilon > 0` the tensor `K` is symmetric
/// positive definite (its eigenvalues are `1` and `epsilon`), and
/// the tests verify that the assembled Dirichlet matrix is SPD by
/// a dense Cholesky factorisation on representative sizes.
///
/// # Loss of the M-matrix property
///
/// When `Kxy > 0` (for example `0 < theta < pi/2` with
/// `epsilon < 1`), the NW and SE entries `+Kxy / 2` are positive
/// off-diagonal entries: the matrix is then neither an M-matrix nor
/// diagonally dominant (an interior row has off-diagonal absolute
/// sum `2(Kxx + Kyy) + 2|Kxy|`, exceeding the diagonal). Classical
/// AMG assumptions that lean on the M-matrix property (strength of
/// connection from negative off-diagonals, Gauss-Seidel smoothing
/// theory for M-matrices) therefore do not directly apply; the
/// convergence tests below measure what the smoothed-aggregation
/// hierarchy actually does on the rotated operator instead of
/// assuming it.
///
/// Assembly is by explicit dense accumulation of the stencil into an
/// `(n^2)` by `(n^2)` array followed by conversion to CSR, which is
/// `O(n^4)` in memory and intended for the small grids used in the
/// tests. `theta = 0` recovers `poisson2d_aniso(n, epsilon)`
/// exactly, and `epsilon = 1` recovers the isotropic
/// `sparse::poisson2d(n)` for every `theta` (then `K` is the
/// identity). `epsilon` is expected to be positive and finite so
/// that `K` is a diffusion tensor; other values still assemble the
/// same arithmetic stencil. Passing `n = 0` gives the empty matrix.
pub fn poisson2d_aniso_rotated(n: usize, epsilon: f64, theta: f64) -> CsrMatrix {
    if n == 0 {
        return csr_from_rows(0, 0, Vec::new());
    }
    let size = n * n;
    let (sine, cosine) = theta.sin_cos();
    let kxx = cosine * cosine + epsilon * sine * sine;
    let kyy = sine * sine + epsilon * cosine * cosine;
    let kxy = cosine * sine * (1.0 - epsilon);
    let diagonal = 2.0 * (kxx + kyy);
    let half_cross = 0.5 * kxy;
    // (dx, dy, coefficient) for the eight neighbours; the coefficient
    // is unchanged under (dx, dy) -> (-dx, -dy), which is what makes
    // the dense assembly below exactly symmetric.
    let stencil: [(i32, i32, f64); 8] = [
        (1, 0, -kxx),
        (-1, 0, -kxx),
        (0, 1, -kyy),
        (0, -1, -kyy),
        (1, 1, -half_cross),
        (-1, -1, -half_cross),
        (-1, 1, half_cross),
        (1, -1, half_cross),
    ];
    let mut dense = vec![vec![0.0f64; size]; size];
    for iy in 0..n {
        for ix in 0..n {
            let index = iy * n + ix;
            dense[index][index] = diagonal;
            for &(dx, dy, coefficient) in &stencil {
                let jx = ix as i32 + dx;
                let jy = iy as i32 + dy;
                if jx >= 0 && jy >= 0 && (jx as usize) < n && (jy as usize) < n {
                    dense[index][jy as usize * n + jx as usize] += coefficient;
                }
            }
        }
    }
    let mut rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(size);
    for row in dense {
        let entries: Vec<(usize, f64)> = row
            .into_iter()
            .enumerate()
            .filter(|&(_, value)| value != 0.0)
            .collect();
        rows.push(entries);
    }
    csr_from_rows(size, size, rows)
}

/// Builds a two-dimensional convection-diffusion operator
/// -eps_diffusion Laplacian u + velocity dot grad u on an n by n
/// interior grid over the unit square, with Dirichlet boundary
/// conditions and unknown numbering row-major over the grid.
///
/// The grid spacing is h = 1 / (n + 1). Diffusion uses the standard
/// centred 5-point stencil with coefficient eps_diffusion / h^2.
/// Convection uses first-order upwinding: in each direction the
/// derivative is differenced toward the upwind neighbour, so a
/// positive velocity component contributes its coefficient to the
/// upwind neighbour and the opposite diagonal share, and a
/// negative component does the mirror image. Boundary neighbours
/// are omitted (boundary value zero) while the diagonal keeps the
/// full share, exactly as in sparse::poisson2d. The diagonal entry
/// is therefore 4 eps_diffusion / h^2 + (|vx| + |vy|) / h in every
/// row, off-diagonal magnitudes sum to the same value in interior
/// rows and to less on boundary rows, so for eps_diffusion >= 0
/// the matrix is diagonally dominant (weakly in the interior,
/// strictly on boundary rows) and nonsymmetric whenever velocity
/// is nonzero. eps_diffusion and velocity are expected to be
/// finite with eps_diffusion non-negative; other values still
/// assemble the same arithmetic stencil. Passing n = 0 gives the
/// empty matrix.
pub fn convection_diffusion_2d(n: usize, eps_diffusion: f64, velocity: [f64; 2]) -> CsrMatrix {
    if n == 0 {
        return csr_from_rows(0, 0, Vec::new());
    }
    let h = 1.0 / ((n + 1) as f64);
    let diff = eps_diffusion / (h * h);
    let vx = velocity[0];
    let vy = velocity[1];
    let west = -diff - vx.max(0.0) / h;
    let east = -diff + vx.min(0.0) / h;
    let south = -diff - vy.max(0.0) / h;
    let north = -diff + vy.min(0.0) / h;
    let diagonal = 4.0 * diff + vx.abs() / h + vy.abs() / h;
    let size = n * n;
    let mut rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(size);
    for iy in 0..n {
        for ix in 0..n {
            let index = iy * n + ix;
            let mut row: Vec<(usize, f64)> = Vec::with_capacity(5);
            if iy > 0 {
                row.push((index - n, south));
            }
            if ix > 0 {
                row.push((index - 1, west));
            }
            row.push((index, diagonal));
            if ix + 1 < n {
                row.push((index + 1, east));
            }
            if iy + 1 < n {
                row.push((index + n, north));
            }
            rows.push(row);
        }
    }
    csr_from_rows(size, size, rows)
}

/// Dot product of two equal-length vectors (GMRES internal helper).
fn dot_product(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

/// Shared input validation for the GMRES entry points. Returns the
/// Euclidean norm of b.
fn validate_gmres_inputs(
    a: &CsrMatrix,
    b: &[f64],
    restart: usize,
    tol: f64,
    max_iter: usize,
    operation: &str,
) -> Result<f64, AmgError> {
    validate_square(a, operation)?;
    if a.nrows == 0 {
        return Err(invalid("GMRES requires a non-empty matrix".to_string()));
    }
    if b.len() != a.nrows {
        return Err(mismatch(format!(
            "{operation} expects a right-hand side of length {}, got {}",
            a.nrows,
            b.len()
        )));
    }
    if tol <= 0.0 || !tol.is_finite() {
        return Err(invalid("tolerance must be positive and finite".to_string()));
    }
    if restart == 0 {
        return Err(invalid("GMRES restart must be at least 1".to_string()));
    }
    if max_iter == 0 {
        return Err(invalid("max_iter must be at least 1".to_string()));
    }
    Ok(euclidean_norm(b))
}

/// Preconditioner variants understood by the shared GMRES core.
/// `Amg` applies one fixed V-cycle (see
/// `solve_amg_preconditioned_gmres`); `Ilu` applies one ILU(0)
/// triangular-solve sweep (see `ilu0_preconditioner`). Both are
/// fixed linear operators, so standard right-preconditioned GMRES
/// applies to either.
enum GmresPreconditioner<'a> {
    None,
    Amg(&'a AmgHierarchy),
    Ilu(&'a Ilu0),
}

/// Applies the GMRES preconditioner to one vector: the identity for
/// `GmresPreconditioner::None`, otherwise the chosen fixed linear
/// preconditioner (one V-cycle from a zero starting vector with the
/// fixed PRE_SMOOTH / POST_SMOOTH sweep counts, or one ILU(0) apply).
fn apply_gmres_preconditioner(
    preconditioner: &GmresPreconditioner,
    vector: &[f64],
) -> Result<Vec<f64>, AmgError> {
    match preconditioner {
        GmresPreconditioner::None => Ok(vector.to_vec()),
        GmresPreconditioner::Amg(h) => {
            let mut z = vec![0.0f64; vector.len()];
            vcycle(h, 0, vector, &mut z, PRE_SMOOTH, POST_SMOOTH)?;
            Ok(z)
        }
        GmresPreconditioner::Ilu(ilu) => ilu.apply(vector),
    }
}

/// Restarted GMRES shared core. With `GmresPreconditioner::None`
/// this is plain GMRES; with an AMG or ILU variant it is
/// right-preconditioned GMRES for the operator A M^{-1}, where
/// M^{-1} is the chosen fixed linear preconditioner, and the
/// returned solution is M^{-1} applied to the Arnoldi correction.
fn gmres_core(
    a: &CsrMatrix,
    b: &[f64],
    restart: usize,
    tol: f64,
    max_iter: usize,
    preconditioner: &GmresPreconditioner,
    operation: &str,
) -> Result<GmresResult, AmgError> {
    let rhs_norm = validate_gmres_inputs(a, b, restart, tol, max_iter, operation)?;
    let n = a.nrows;
    let mut x = vec![0.0f64; n];
    if rhs_norm == 0.0 {
        return Ok(GmresResult {
            x,
            iterations: 0,
            rel_residual: 0.0,
        });
    }
    let basis_size = restart.min(n);
    let mut iterations = 0usize;
    loop {
        let product = a
            .try_matvec(&x)
            .map_err(|error| mismatch(error.to_string()))?;
        let residual: Vec<f64> = b
            .iter()
            .zip(&product)
            .map(|(&rhs, &value)| rhs - value)
            .collect();
        let beta = euclidean_norm(&residual);
        let rel_residual = beta / rhs_norm;
        if rel_residual <= tol {
            return Ok(GmresResult {
                x,
                iterations,
                rel_residual,
            });
        }
        if iterations >= max_iter {
            return Err(AmgError::NonConverged { rel_residual });
        }
        let steps_budget = (max_iter - iterations).min(basis_size);
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(steps_budget + 1);
        basis.push(residual.iter().map(|&value| value / beta).collect());
        let mut z_columns: Vec<Vec<f64>> = Vec::with_capacity(steps_budget);
        let mut hessenberg = vec![vec![0.0f64; steps_budget]; steps_budget + 1];
        let mut cosines = vec![0.0f64; steps_budget];
        let mut sines = vec![0.0f64; steps_budget];
        let mut givens_rhs = vec![0.0f64; steps_budget + 1];
        givens_rhs[0] = beta;
        let mut steps = 0usize;
        for column in 0..steps_budget {
            let preconditioned = apply_gmres_preconditioner(preconditioner, &basis[column])?;
            let mut w = a
                .try_matvec(&preconditioned)
                .map_err(|error| mismatch(error.to_string()))?;
            z_columns.push(preconditioned);
            // Modified Gram-Schmidt with one reorthogonalisation pass.
            for _pass in 0..2 {
                for row in 0..=column {
                    let hij = dot_product(&basis[row], &w);
                    if hij != 0.0 {
                        hessenberg[row][column] += hij;
                        for (w_entry, &basis_entry) in w.iter_mut().zip(&basis[row]) {
                            *w_entry -= hij * basis_entry;
                        }
                    }
                }
            }
            let h_next = euclidean_norm(&w);
            hessenberg[column + 1][column] = h_next;
            if h_next > 0.0 && column + 1 < steps_budget {
                basis.push(w.iter().map(|&value| value / h_next).collect());
            }
            for index in 0..column {
                let top = hessenberg[index][column];
                let bottom = hessenberg[index + 1][column];
                hessenberg[index][column] = cosines[index] * top + sines[index] * bottom;
                hessenberg[index + 1][column] = -sines[index] * top + cosines[index] * bottom;
            }
            let diagonal_entry = hessenberg[column][column];
            let subdiagonal_entry = hessenberg[column + 1][column];
            let denominator =
                (diagonal_entry * diagonal_entry + subdiagonal_entry * subdiagonal_entry).sqrt();
            let (cosine, sine) = if denominator > 0.0 {
                (
                    diagonal_entry / denominator,
                    subdiagonal_entry / denominator,
                )
            } else {
                (1.0, 0.0)
            };
            cosines[column] = cosine;
            sines[column] = sine;
            hessenberg[column][column] = cosine * diagonal_entry + sine * subdiagonal_entry;
            hessenberg[column + 1][column] = 0.0;
            let g_top = givens_rhs[column];
            let g_bottom = givens_rhs[column + 1];
            givens_rhs[column] = cosine * g_top + sine * g_bottom;
            givens_rhs[column + 1] = -sine * g_top + cosine * g_bottom;
            steps = column + 1;
            if h_next == 0.0 || givens_rhs[column + 1].abs() <= tol * rhs_norm {
                break;
            }
        }
        let mut y = vec![0.0f64; steps];
        for row in (0..steps).rev() {
            let diagonal_entry = hessenberg[row][row];
            if diagonal_entry == 0.0 || !diagonal_entry.is_finite() {
                return Err(invalid(format!(
                    "GMRES breakdown: zero or non-finite diagonal in the Arnoldi least-squares problem at step {row}",
                )));
            }
            let mut sum = givens_rhs[row];
            for k in row + 1..steps {
                sum -= hessenberg[row][k] * y[k];
            }
            y[row] = sum / diagonal_entry;
        }
        for (k, &yk) in y.iter().enumerate() {
            if yk != 0.0 {
                for (x_entry, &z_entry) in x.iter_mut().zip(&z_columns[k]) {
                    *x_entry += yk * z_entry;
                }
            }
        }
        iterations += steps;
    }
}

/// Solves A x = b by restarted GMRES with restart length m = restart,
/// without any preconditioner.
///
/// Each restart cycle builds an Arnoldi basis for A from the current
/// residual by modified Gram-Schmidt (with one reorthogonalisation
/// pass), updates the Hessenberg least-squares problem with Givens
/// rotations, and minimises the residual over the Krylov subspace.
/// The effective restart is capped at the problem size. Iteration
/// starts at x = 0, stops as soon as the true relative residual
/// norm(b - A x) / norm(b) measured after a restart update is at
/// most tol, and reports the total number of Arnoldi steps performed
/// across all restarts in GmresResult::iterations. A zero right-hand
/// side returns the zero solution with zero iterations.
///
/// Returns AmgError::DimensionMismatch for a non-square operator or
/// a right-hand side of the wrong length, AmgError::InvalidInput for
/// an empty operator, a non-positive or non-finite tol, restart == 0,
/// max_iter == 0, or an Arnoldi breakdown with a zero diagonal in
/// the least-squares problem, and AmgError::NonConverged carrying
/// the achieved relative residual when max_iter Arnoldi steps are
/// exhausted first.
pub fn gmres_solve(
    a: &CsrMatrix,
    b: &[f64],
    restart: usize,
    tol: f64,
    max_iter: usize,
) -> Result<GmresResult, AmgError> {
    gmres_core(
        a,
        b,
        restart,
        tol,
        max_iter,
        &GmresPreconditioner::None,
        "gmres_solve",
    )
}

/// Solves A x = b by restarted GMRES right-preconditioned with one
/// fixed AMG V-cycle.
///
/// The hierarchy is built exactly as in solve_amg (at most
/// DEFAULT_MAX_LEVELS levels down to a coarsest size of
/// DEFAULT_MIN_COARSE_SIZE, with the Galerkin product using
/// restriction R = P^T). The preconditioner M^{-1} maps a vector r
/// to the result of one V-cycle started from zero with PRE_SMOOTH
/// forward pre-smoothing and POST_SMOOTH backward post-smoothing
/// sweeps per level. Because the sweep counts are fixed and every
/// ingredient of a V-cycle (Gauss-Seidel sweeps, restriction and
/// prolongation, the dense coarsest solve) is linear in its inputs,
/// M^{-1} is a fixed linear operator for this hierarchy. GMRES is
/// therefore run in standard right-preconditioned form on
/// A M^{-1} y = b with x = M^{-1} y, and no flexible-GMRES outer
/// iteration is needed; a preconditioner whose action depended on
/// the input vector would break that claim and is not used here.
///
/// Convergence behaviour is otherwise identical to gmres_solve:
/// start at x = 0, stop when the true relative residual is at most
/// tol, and count total Arnoldi steps. Note that the hierarchy and
/// the R = P^T Galerkin product are designed for symmetric systems;
/// for a nonsymmetric operator the V-cycle is only an empirical
/// preconditioner (the tests measure it on convection-diffusion
/// and on anisotropic Poisson, where it helps), and plain GMRES
/// remains the fallback when it does not.
///
/// Returns the same errors as gmres_solve, plus any error from
/// building the hierarchy (for example a zero diagonal entry).
pub fn solve_amg_preconditioned_gmres(
    a: &CsrMatrix,
    b: &[f64],
    restart: usize,
    tol: f64,
    max_iter: usize,
) -> Result<GmresResult, AmgError> {
    let rhs_norm = validate_gmres_inputs(
        a,
        b,
        restart,
        tol,
        max_iter,
        "solve_amg_preconditioned_gmres",
    )?;
    if rhs_norm == 0.0 {
        return Ok(GmresResult {
            x: vec![0.0f64; a.nrows],
            iterations: 0,
            rel_residual: 0.0,
        });
    }
    let hierarchy = build_hierarchy(a, DEFAULT_MAX_LEVELS, DEFAULT_MIN_COARSE_SIZE)?;
    gmres_core(
        a,
        b,
        restart,
        tol,
        max_iter,
        &GmresPreconditioner::Amg(&hierarchy),
        "solve_amg_preconditioned_gmres",
    )
}

/// ILU(0) factorisation of a sparse matrix, in the sparsity pattern
/// of the original matrix.
///
/// The stored CSR matrix packs the unit-lower factor `L` (strictly
/// lower entries, with the diagonal understood to be one) and the
/// upper factor `U` (diagonal and strictly upper entries) of the
/// incomplete LU factorisation built by [`ilu0_preconditioner`].
/// Applying the preconditioner is one forward and one backward
/// triangular sweep; see [`Ilu0::apply`].
#[derive(Clone, Debug, PartialEq)]
pub struct Ilu0 {
    lu: CsrMatrix,
}

impl Ilu0 {
    /// Applies the ILU(0) preconditioner to one vector: returns the
    /// vector `x` with `L U x = b` for the stored factors, computed
    /// by forward substitution with the unit-lower `L` followed by
    /// backward substitution with `U`. This is a fixed linear
    /// operator in `b`, which is what makes it usable as a
    /// right preconditioner for GMRES.
    ///
    /// Returns `AmgError::DimensionMismatch` if `b` has the wrong
    /// length, and `AmgError::InvalidInput` if a stored diagonal
    /// pivot is zero/non-finite or the result is non-finite (neither
    /// can happen for a factorisation built by
    /// `ilu0_preconditioner`, which rejects those cases up front).
    pub fn apply(&self, b: &[f64]) -> Result<Vec<f64>, AmgError> {
        if b.len() != self.lu.nrows {
            return Err(mismatch(format!(
                "ilu0 apply expects a vector of length {}, got {}",
                self.lu.nrows,
                b.len()
            )));
        }
        let n = self.lu.nrows;
        let mut y = vec![0.0f64; n];
        for row in 0..n {
            let mut sum = b[row];
            let (cols, data) = row_entries(&self.lu, row);
            for (&col, &value) in cols.iter().zip(data) {
                if col < row {
                    sum -= value * y[col];
                }
            }
            y[row] = sum;
        }
        let mut x = vec![0.0f64; n];
        for row in (0..n).rev() {
            let mut sum = y[row];
            let mut diagonal = 0.0f64;
            let (cols, data) = row_entries(&self.lu, row);
            for (&col, &value) in cols.iter().zip(data) {
                if col > row {
                    sum -= value * x[col];
                } else if col == row {
                    diagonal = value;
                }
            }
            if diagonal == 0.0 || !diagonal.is_finite() {
                return Err(invalid(format!(
                    "ilu0 apply encountered a zero diagonal pivot in row {row}"
                )));
            }
            x[row] = sum / diagonal;
        }
        if x.iter().any(|value| !value.is_finite()) {
            return Err(invalid(
                "ilu0 apply produced a non-finite solution".to_string(),
            ));
        }
        Ok(x)
    }
}

/// Builds the ILU(0) preconditioner of a square matrix `a`: an
/// incomplete LU factorisation that keeps exactly the sparsity
/// pattern of `a` and drops all fill.
///
/// The factorisation runs row by row (the IKJ form). For each stored
/// lower entry column `k < i` of row `i`, the multiplier
/// `l_ik = a_ik / u_kk` is formed from the current (already updated)
/// row entry, stored in place of `a_ik`, and the trailing row update
/// `a_ij -= l_ik * u_kj` is applied only to columns `j > k` that are
/// already stored in row `i` -- that restriction is the `(0)` in
/// ILU(0). Duplicate stored entries are summed. The intended use is
/// as a fixed linear preconditioner for GMRES (see
/// `solve_ilu0_preconditioned_gmres`); on upwind convection-diffusion
/// operators, which are diagonally dominant and nearly lower
/// triangular in row-major ordering, ILU(0) captures the strong
/// upwind couplings exactly in pattern and is a robust alternative
/// to the AMG V-cycle, whose stationary form can diverge on
/// strongly nonsymmetric operators (see the high-Peclet test).
///
/// Returns `AmgError::DimensionMismatch` if `a` is not square or is
/// structurally inconsistent, and `AmgError::InvalidInput` if `a` is
/// empty, contains a non-finite entry, or the factorisation breaks
/// down with a zero/non-finite pivot (including a missing diagonal
/// entry, which is a zero pivot).
pub fn ilu0_preconditioner(a: &CsrMatrix) -> Result<Ilu0, AmgError> {
    validate_square(a, "ilu0_preconditioner")?;
    let n = a.nrows;
    if n == 0 {
        return Err(invalid("ILU(0) requires a non-empty matrix".to_string()));
    }
    let mut rows: Vec<HashMap<usize, f64>> = Vec::with_capacity(n);
    for row in 0..n {
        let mut entries: HashMap<usize, f64> = HashMap::new();
        let (cols, data) = row_entries(a, row);
        for (&col, &value) in cols.iter().zip(data) {
            if !value.is_finite() {
                return Err(invalid(format!(
                    "non-finite entry ({row}, {col}) in ILU(0) input"
                )));
            }
            *entries.entry(col).or_insert(0.0) += value;
        }
        rows.push(entries);
    }
    for i in 0..n {
        let mut lower: Vec<usize> = rows[i].keys().cloned().filter(|&col| col < i).collect();
        lower.sort_unstable();
        for k in lower {
            let pivot = rows[k].get(&k).copied().unwrap_or(0.0);
            if pivot == 0.0 || !pivot.is_finite() {
                return Err(invalid(format!("ILU(0) breakdown: zero pivot in row {k}")));
            }
            let multiplier = rows[i][&k] / pivot;
            let upper_k: Vec<(usize, f64)> = rows[k]
                .iter()
                .filter(|entry| *entry.0 > k)
                .map(|(&col, &value)| (col, value))
                .collect();
            rows[i].insert(k, multiplier);
            for (col, upper_value) in upper_k {
                if let Some(slot) = rows[i].get_mut(&col) {
                    *slot -= multiplier * upper_value;
                }
            }
        }
        let diagonal = rows[i].get(&i).copied().unwrap_or(0.0);
        if diagonal == 0.0 || !diagonal.is_finite() {
            return Err(invalid(format!("ILU(0) breakdown: zero pivot in row {i}")));
        }
    }
    let mut csr_rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n);
    for row in rows {
        let mut entries: Vec<(usize, f64)> =
            row.into_iter().filter(|&(_, value)| value != 0.0).collect();
        entries.sort_by_key(|&(col, _)| col);
        csr_rows.push(entries);
    }
    Ok(Ilu0 {
        lu: csr_from_rows(n, n, csr_rows),
    })
}

/// Solves A x = b by restarted GMRES right-preconditioned with one
/// ILU(0) application ([`ilu0_preconditioner`] followed by
/// [`Ilu0::apply`]).
///
/// ILU(0) application is a fixed linear operator (two triangular
/// sweeps), so GMRES is run in standard right-preconditioned form
/// on A M^{-1} y = b with x = M^{-1} y, exactly as in
/// `solve_amg_preconditioned_gmres`. Convergence behaviour is
/// otherwise identical to `gmres_solve`: start at x = 0, stop when
/// the true relative residual is at most tol, and count total
/// Arnoldi steps.
///
/// Returns the same errors as `gmres_solve`, plus any error from
/// building the ILU(0) factorisation (for example a zero pivot).
pub fn solve_ilu0_preconditioned_gmres(
    a: &CsrMatrix,
    b: &[f64],
    restart: usize,
    tol: f64,
    max_iter: usize,
) -> Result<GmresResult, AmgError> {
    let rhs_norm = validate_gmres_inputs(
        a,
        b,
        restart,
        tol,
        max_iter,
        "solve_ilu0_preconditioned_gmres",
    )?;
    if rhs_norm == 0.0 {
        return Ok(GmresResult {
            x: vec![0.0f64; a.nrows],
            iterations: 0,
            rel_residual: 0.0,
        });
    }
    let ilu = ilu0_preconditioner(a)?;
    gmres_core(
        a,
        b,
        restart,
        tol,
        max_iter,
        &GmresPreconditioner::Ilu(&ilu),
        "solve_ilu0_preconditioned_gmres",
    )
}

#[cfg(test)]
mod tests {
    use super::{
        AmgError, build_hierarchy, convection_diffusion_2d, csr_matmat, gmres_solve,
        ilu0_preconditioner, jacobi_sweep, poisson2d_aniso, poisson2d_aniso_rotated, solve_amg,
        solve_amg_preconditioned_gmres, solve_ilu0_preconditioned_gmres, transpose_csr, vcycle,
    };
    use crate::sparse::{CsrMatrix, pcg, poisson2d};

    /// One-dimensional Dirichlet Poisson matrix (2 on the diagonal, -1 on
    /// the off-diagonals) built through the dense constructor.
    fn poisson1d(n: usize) -> CsrMatrix {
        let mut dense = vec![vec![0.0f64; n]; n];
        for index in 0..n {
            dense[index][index] = 2.0;
            if index > 0 {
                dense[index][index - 1] = -1.0;
            }
            if index + 1 < n {
                dense[index][index + 1] = -1.0;
            }
        }
        CsrMatrix::from_dense(&dense)
    }

    fn sin_mode_1d(n: usize) -> Vec<f64> {
        let denom = (n + 1) as f64;
        (0..n)
            .map(|index| (std::f64::consts::PI * (index + 1) as f64 / denom).sin())
            .collect()
    }

    fn rel_residual(a: &CsrMatrix, x: &[f64], b: &[f64]) -> f64 {
        let product = a.try_matvec(x).unwrap();
        let residual_norm = b
            .iter()
            .zip(&product)
            .map(|(&rhs, &value)| rhs - value)
            .map(|difference| difference * difference)
            .sum::<f64>()
            .sqrt();
        let rhs_norm = b.iter().map(|&value| value * value).sum::<f64>().sqrt();
        if rhs_norm == 0.0 {
            residual_norm
        } else {
            residual_norm / rhs_norm
        }
    }

    fn assert_strictly_decreasing(sizes: &[usize]) {
        assert!(
            sizes.len() >= 2,
            "expected at least two levels, got {sizes:?}"
        );
        for pair in sizes.windows(2) {
            assert!(
                pair[0] > pair[1],
                "hierarchy sizes are not strictly decreasing: {sizes:?}"
            );
        }
    }

    #[test]
    fn hierarchy_sizes_strictly_decrease_1d() {
        let matrix = poisson1d(64);
        let hierarchy = build_hierarchy(&matrix, 10, 8).unwrap();
        let sizes = hierarchy.sizes();
        println!("poisson1d(64) AMG sizes: {sizes:?}");
        assert_eq!(sizes.first(), Some(&64));
        assert_strictly_decreasing(&sizes);
        let last = hierarchy.levels.len() - 1;
        assert!(hierarchy.levels[last].p_to_coarse.is_none());
        for (index, level) in hierarchy.levels.iter().enumerate() {
            if index < last {
                let prolongation = level.p_to_coarse.as_ref().unwrap();
                assert_eq!(prolongation.nrows, sizes[index]);
                assert_eq!(prolongation.ncols, sizes[index + 1]);
            }
        }
    }

    #[test]
    fn amg_solves_1d_sin_mode() {
        let matrix = poisson1d(64);
        let exact = sin_mode_1d(64);
        let rhs = matrix.try_matvec(&exact).unwrap();
        let result = solve_amg(&matrix, &rhs, 1e-11, 100).unwrap();
        let max_error = result
            .x
            .iter()
            .zip(&exact)
            .map(|(&value, &expected)| (value - expected).abs())
            .fold(0.0f64, f64::max);
        println!(
            "poisson1d(64) AMG: cycles {} relres {:.3e} maxerr {:.3e} sizes {:?}",
            result.cycles, result.rel_residual, max_error, result.hierarchy_sizes
        );
        assert!(result.rel_residual <= 1e-11);
        assert!(max_error < 1e-8, "max error {max_error}");
    }

    #[test]
    fn vcycle_geometric_decay_1d() {
        let matrix = poisson1d(64);
        let exact = sin_mode_1d(64);
        let rhs = matrix.try_matvec(&exact).unwrap();
        let hierarchy = build_hierarchy(&matrix, 10, 8).unwrap();
        let mut x = vec![0.0f64; 64];
        let mut previous = rel_residual(&matrix, &x, &rhs);
        let mut residuals = vec![previous];
        for _ in 0..8 {
            vcycle(&hierarchy, 0, &rhs, &mut x, 3, 3).unwrap();
            let current = rel_residual(&matrix, &x, &rhs);
            assert!(
                current < 0.5 * previous,
                "V-cycle decay {current} after {previous} is not below a factor 0.5"
            );
            residuals.push(current);
            previous = current;
        }
        let ratio = (residuals.last().unwrap() / residuals.first().unwrap()).powf(1.0 / 8.0);
        println!("poisson1d(64) V-cycle residuals: {residuals:?} mean factor {ratio:.3}");
        assert!(ratio < 0.35, "mean convergence factor {ratio}");
    }

    #[test]
    fn two_dimensional_poisson_beats_unpreconditioned_cg() {
        let matrix = poisson2d(16);
        let hierarchy = build_hierarchy(&matrix, 10, 8).unwrap();
        let sizes = hierarchy.sizes();
        assert_strictly_decreasing(&sizes);
        // A deterministic right-hand side that excites the whole spectrum,
        // unlike a single eigenmode (which CG would settle in one step).
        let rhs: Vec<f64> = (0..256)
            .map(|index| ((index * 37 + 11) % 13) as f64 - 6.0)
            .collect();
        let tol = 1e-9;
        let amg = solve_amg(&matrix, &rhs, tol, 100).unwrap();
        let cg = pcg(&matrix, &rhs, |r: &[f64]| r.to_vec(), tol, 1000).unwrap();
        println!(
            "poisson2d(16) tol {tol}: AMG cycles {} (sizes {:?}) vs unpreconditioned CG iterations {}",
            amg.cycles, sizes, cg.iterations
        );
        assert!(amg.rel_residual <= tol);
        assert!(cg.rel_residual <= tol);
        assert!(
            amg.cycles <= 25,
            "AMG needed {} cycles to reach {tol}",
            amg.cycles
        );
        // Measured on this matrix: AMG reaches 1e-9 in a small number of
        // V-cycles while unpreconditioned CG needs several times as many
        // iterations. The factor 3 mirrors the task guidance with the
        // observed margin (see the printed counts under --nocapture).
        assert!(
            3 * amg.cycles <= cg.iterations,
            "AMG cycles {} not at most a third of CG iterations {}",
            amg.cycles,
            cg.iterations
        );
    }

    #[test]
    fn smoothed_prolongator_preserves_constants_approximately() {
        // The constant vector is the near-nullspace of the Laplacian. A
        // smoothed prolongator does not reproduce it exactly (row sums of
        // A times the constant vector vanish only in the interior of a
        // Dirichlet Laplacian), but the deviation after one smoothing
        // step must stay modest.
        for matrix in [poisson1d(64), poisson2d(16)] {
            let hierarchy = build_hierarchy(&matrix, 10, 8).unwrap();
            let prolongation = hierarchy.levels[0].p_to_coarse.as_ref().unwrap();
            let ones_coarse = vec![1.0f64; prolongation.ncols];
            let lifted = prolongation.try_matvec(&ones_coarse).unwrap();
            assert_eq!(lifted.len(), prolongation.nrows);
            let max_deviation = lifted
                .iter()
                .map(|&value| (value - 1.0).abs())
                .fold(0.0f64, f64::max);
            println!(
                "n={} smoothed P times ones: max deviation {max_deviation:.3}",
                prolongation.nrows
            );
            assert!(
                max_deviation < 0.5,
                "smoothed prolongator deviates from constants by {max_deviation}"
            );
        }
    }

    #[test]
    fn jacobi_sweep_reduces_residual() {
        let matrix = poisson1d(32);
        let rhs = vec![1.0f64; 32];
        let mut x = vec![0.0f64; 32];
        let before = rel_residual(&matrix, &x, &rhs);
        jacobi_sweep(&matrix, &mut x, &rhs, 0.8, 3).unwrap();
        let after = rel_residual(&matrix, &x, &rhs);
        assert!(after < before, "residual {before} -> {after}");
    }

    #[test]
    fn transpose_and_matmat_match_dense() {
        let left = CsrMatrix::from_dense(&[vec![1.0, -2.0, 0.0], vec![0.0, 3.0, 4.0]]);
        let right = CsrMatrix::from_dense(&[vec![0.0, 5.0], vec![-1.0, 0.0], vec![2.0, 1.0]]);
        let product = csr_matmat(&left, &right).unwrap();
        assert_eq!(product.to_dense(), vec![vec![2.0, 5.0], vec![5.0, 4.0]]);
        let transposed = transpose_csr(&left);
        assert_eq!(
            transposed.to_dense(),
            vec![vec![1.0, 0.0], vec![-2.0, 3.0], vec![0.0, 4.0],]
        );
    }

    #[test]
    fn error_cases_are_reported() {
        // Non-square operator through the dense constructor (2 by 3).
        let rectangular = CsrMatrix::from_dense(&[vec![1.0, 0.0, -1.0], vec![0.0, 2.0, 1.0]]);
        let err = build_hierarchy(&rectangular, 10, 8).unwrap_err();
        assert!(
            matches!(err, AmgError::DimensionMismatch(_)),
            "unexpected error {err:?}"
        );
        assert!(format!("{err}").contains("dimension mismatch"));
        let err = solve_amg(&rectangular, &[1.0, 2.0], 1e-9, 10).unwrap_err();
        assert!(matches!(err, AmgError::DimensionMismatch(_)));

        // Square operator with a right-hand side of the wrong length.
        let matrix = poisson2d(4);
        let err = solve_amg(&matrix, &[1.0, 2.0, 3.0], 1e-9, 10).unwrap_err();
        assert!(matches!(err, AmgError::DimensionMismatch(_)));

        // Empty matrix.
        let empty = CsrMatrix::from_dense(&[]);
        let err = build_hierarchy(&empty, 10, 8).unwrap_err();
        assert!(
            matches!(err, AmgError::InvalidInput(_)),
            "unexpected {err:?}"
        );
        assert!(format!("{err}").contains("invalid input"));
        let err = solve_amg(&empty, &[], 1e-9, 10).unwrap_err();
        assert!(matches!(err, AmgError::InvalidInput(_)));

        // Zero diagonal entry needs Jacobi information.
        let zero_diagonal = CsrMatrix::from_dense(&[vec![0.0, -1.0], vec![-1.0, 2.0]]);
        let err = build_hierarchy(&zero_diagonal, 10, 1).unwrap_err();
        assert!(
            matches!(err, AmgError::InvalidInput(_)),
            "unexpected {err:?}"
        );

        // Length mismatches in the smoother and V-cycle entry points.
        let mut short = vec![0.0f64; 3];
        let err = jacobi_sweep(&matrix, &mut short, &[0.0f64; 16], 0.8, 1).unwrap_err();
        assert!(matches!(err, AmgError::DimensionMismatch(_)));
        let hierarchy = build_hierarchy(&matrix, 10, 8).unwrap();
        let mut solution = vec![0.0f64; 16];
        let err = vcycle(&hierarchy, 99, &[0.0f64; 16], &mut solution, 1, 1).unwrap_err();
        assert!(
            matches!(err, AmgError::InvalidInput(_)),
            "unexpected {err:?}"
        );

        // Exhausting the cycle budget reports the achieved residual.
        let rhs = vec![1.0f64; 256];
        let err = solve_amg(&poisson2d(16), &rhs, 1e-12, 1).unwrap_err();
        match err {
            AmgError::NonConverged { rel_residual } => {
                assert!(rel_residual > 1e-12, "relative residual {rel_residual}");
            }
            other => panic!("unexpected error {other:?}"),
        }
    }

    /// Deterministic right-hand side with entries in [-6, 6] that
    /// excites the whole spectrum (same pattern as the existing
    /// two-dimensional Poisson test).
    fn pattern_rhs(len: usize) -> Vec<f64> {
        (0..len)
            .map(|index| ((index * 37 + 11) % 13) as f64 - 6.0)
            .collect()
    }

    #[test]
    fn poisson2d_aniso_structure_and_isotropic_limit() {
        // epsilon = 1 recovers the isotropic Laplacian exactly.
        assert_eq!(poisson2d_aniso(3, 1.0).to_dense(), poisson2d(3).to_dense());
        // Centre row of the 3 by 3 anisotropic matrix at epsilon = 0.01:
        // y neighbours -0.01, x neighbours -1, diagonal 2.02.
        let dense = poisson2d_aniso(3, 0.01).to_dense();
        let expected_centre = [0.0, -0.01, 0.0, -1.0, 2.02, -1.0, 0.0, -0.01, 0.0];
        for (actual, expected) in dense[4].iter().zip(expected_centre) {
            assert!(
                (actual - expected).abs() < 1e-12,
                "centre row entry {actual} != {expected}"
            );
        }
        // epsilon = 0 stores no y-neighbour entries: on a 2 by 2 grid
        // every row is its diagonal plus one x neighbour.
        assert_eq!(poisson2d_aniso(2, 0.0).nnz(), 8);
        // The empty grid is the empty matrix.
        assert_eq!(poisson2d_aniso(0, 0.01).nrows, 0);
        let hierarchy = build_hierarchy(&poisson2d_aniso(16, 0.01), 10, 8).unwrap();
        assert_strictly_decreasing(&hierarchy.sizes());
    }

    #[test]
    fn aniso_amg_convergence_measured() {
        // Measured on this code (n = 16, pattern right-hand side,
        // tolerance 1e-10, geometric-mean V-cycle factor over 10 cycles
        // from zero): epsilon = 1 needs 10 cycles with factor 0.085,
        // epsilon = 0.01 needs 7 cycles with factor 0.032. The bounds
        // below carry a margin over those measured counts. The
        // anisotropic case is faster, not slower: the relative
        // strength test rejects the weak y couplings (0.01 < theta),
        // so aggregation semicoarsens along x lines first.
        for (epsilon, cycle_bound) in [(1.0f64, 18usize), (0.01f64, 15usize)] {
            let matrix = poisson2d_aniso(16, epsilon);
            let hierarchy = build_hierarchy(&matrix, 10, 8).unwrap();
            assert_strictly_decreasing(&hierarchy.sizes());
            let rhs = pattern_rhs(256);
            let solved = solve_amg(&matrix, &rhs, 1e-10, 100).unwrap();
            let mut x = vec![0.0f64; 256];
            let first = rel_residual(&matrix, &x, &rhs);
            let mut previous = first;
            for _ in 0..10 {
                vcycle(&hierarchy, 0, &rhs, &mut x, 3, 3).unwrap();
                previous = rel_residual(&matrix, &x, &rhs);
            }
            let factor = (previous / first).powf(0.1);
            println!(
                "aniso eps={epsilon}: sizes={:?} solve_amg cycles={} relres={:.3e} vcycle_mean_factor_10={factor:.4}",
                hierarchy.sizes(),
                solved.cycles,
                solved.rel_residual
            );
            assert!(solved.rel_residual <= 1e-10);
            assert!(
                solved.cycles <= cycle_bound,
                "eps={epsilon} needed {} cycles, bound {cycle_bound}",
                solved.cycles
            );
            assert!(
                rel_residual(&matrix, &solved.x, &rhs) <= 1e-10,
                "recomputed residual for eps={epsilon}"
            );
            assert!(
                factor < 0.5,
                "eps={epsilon} mean V-cycle factor {factor} is not below 0.5"
            );
        }
    }

    #[test]
    fn convection_diffusion_gmres_and_amg_preconditioned_gmres() {
        let matrix = convection_diffusion_2d(16, 0.05, [1.0, 0.3]);
        assert!(!matrix.is_symmetric(1e-9), "upwind matrix is nonsymmetric");
        assert!(matrix.is_diagonally_dominant());
        // Centre row (ix = iy = 8): h = 1/17, diffusion coefficient
        // 0.05 / h^2 = 14.45, so west = -14.45 - 17, south =
        // -14.45 - 5.1, east = north = -14.45, diagonal =
        // 4 * 14.45 + 17 + 5.1 = 79.9.
        let dense = matrix.to_dense();
        let centre = 8 * 16 + 8;
        for (column, expected) in [
            (centre - 16, -19.55),
            (centre - 1, -31.45),
            (centre, 79.9),
            (centre + 1, -14.45),
            (centre + 16, -14.45),
        ] {
            let actual = dense[centre][column];
            assert!(
                (actual - expected).abs() < 1e-9,
                "entry ({centre}, {column}) = {actual}, expected {expected}"
            );
        }
        let rhs = pattern_rhs(256);
        let plain = gmres_solve(&matrix, &rhs, 30, 1e-9, 1000).unwrap();
        let prec = solve_amg_preconditioned_gmres(&matrix, &rhs, 30, 1e-9, 1000).unwrap();
        println!(
            "convection-diffusion tol 1e-9: plain GMRES(30) iterations={} relres={:.3e}, AMG-preconditioned GMRES(30) iterations={} relres={:.3e}",
            plain.iterations, plain.rel_residual, prec.iterations, prec.rel_residual
        );
        assert!(plain.rel_residual <= 1e-9);
        assert!(prec.rel_residual <= 1e-9);
        assert!(rel_residual(&matrix, &plain.x, &rhs) <= 1e-9);
        assert!(rel_residual(&matrix, &prec.x, &rhs) <= 1e-9);
        // Measured counts: plain 75 iterations, AMG-preconditioned 6.
        // The bounds carry roughly a factor of two of margin, and the
        // preconditioned run must use at most a third of the plain
        // iterations (measured ratio is 6 against 75).
        assert!(
            plain.iterations <= 150,
            "plain GMRES took {} iterations",
            plain.iterations
        );
        assert!(
            prec.iterations <= 12,
            "AMG-preconditioned GMRES took {} iterations",
            prec.iterations
        );
        assert!(
            3 * prec.iterations <= plain.iterations,
            "preconditioned {} not at most a third of plain {}",
            prec.iterations,
            plain.iterations
        );
    }

    #[test]
    fn aniso_amg_preconditioned_gmres_works() {
        let matrix = poisson2d_aniso(16, 0.01);
        let rhs = pattern_rhs(256);
        let plain = gmres_solve(&matrix, &rhs, 30, 1e-10, 1000).unwrap();
        let prec = solve_amg_preconditioned_gmres(&matrix, &rhs, 30, 1e-10, 1000).unwrap();
        println!(
            "anisotropic eps=0.01 tol 1e-10: plain GMRES(30) iterations={}, AMG-preconditioned GMRES(30) iterations={}",
            plain.iterations, prec.iterations
        );
        assert!(prec.rel_residual <= 1e-10);
        assert!(rel_residual(&matrix, &prec.x, &rhs) <= 1e-10);
        // Measured counts: plain 105 iterations, preconditioned 6.
        assert!(
            prec.iterations <= 12,
            "AMG-preconditioned GMRES took {} iterations",
            prec.iterations
        );
        assert!(
            3 * prec.iterations <= plain.iterations,
            "preconditioned {} not at most a third of plain {}",
            prec.iterations,
            plain.iterations
        );
    }

    /// Dense Cholesky factorisation succeeds (used to verify that a
    /// small assembled matrix is symmetric positive definite).
    fn cholesky_succeeds(dense: &[Vec<f64>]) -> bool {
        let n = dense.len();
        let mut lower = vec![vec![0.0f64; n]; n];
        for i in 0..n {
            for j in 0..=i {
                let mut sum = dense[i][j];
                for (&lower_i, &lower_j) in lower[i].iter().zip(&lower[j]).take(j) {
                    sum -= lower_i * lower_j;
                }
                if i == j {
                    if sum.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                        return false;
                    }
                    lower[i][j] = sum.sqrt();
                } else {
                    lower[i][j] = sum / lower[j][j];
                }
            }
        }
        true
    }

    #[test]
    fn rotated_aniso_structure_limits_and_spd() {
        // theta = 0 recovers the axis-aligned builder exactly.
        assert_eq!(
            poisson2d_aniso_rotated(4, 0.01, 0.0).to_dense(),
            poisson2d_aniso(4, 0.01).to_dense()
        );
        // epsilon = 1 is the isotropic Laplacian for every theta
        // (K is then the identity, up to rounding in cos^2 + sin^2).
        let rotated_iso = poisson2d_aniso_rotated(4, 1.0, 0.7).to_dense();
        let plain_iso = poisson2d(4).to_dense();
        for (row_a, row_b) in rotated_iso.iter().zip(&plain_iso) {
            for (&value_a, &value_b) in row_a.iter().zip(row_b) {
                assert!(
                    (value_a - value_b).abs() < 1e-12,
                    "isotropic entry {value_a} != {value_b}"
                );
            }
        }
        // Centre row at theta = pi/4, epsilon = 0.01: Kxx = Kyy = 0.505
        // and Kxy = 0.495, so cardinal entries are -0.505, NE/SW entries
        // -Kxy/2 = -0.2475 and NW/SE entries +Kxy/2 = +0.2475.
        let matrix3 = poisson2d_aniso_rotated(3, 0.01, std::f64::consts::FRAC_PI_4);
        let dense3 = matrix3.to_dense();
        let expected_centre = [
            -0.2475, -0.505, 0.2475, -0.505, 2.02, -0.505, 0.2475, -0.505, -0.2475,
        ];
        for (column, (&actual, &expected)) in
            dense3[4].iter().zip(expected_centre.iter()).enumerate()
        {
            assert!(
                (actual - expected).abs() < 1e-12,
                "centre entry ({column}) {actual} != {expected}"
            );
        }
        // The positive NW/SE off-diagonals (columns 2 and 6) are the
        // advertised loss of the M-matrix property: the matrix is not
        // diagonally dominant. A 3 by 3 grid has 49 stored entries
        // (4 corners x 4, 4 edges x 6, 1 centre x 9).
        assert!(dense3[4][2] > 0.0 && dense3[4][6] > 0.0);
        assert!(!matrix3.is_diagonally_dominant());
        assert_eq!(matrix3.nnz(), 49);
        // theta = pi/2 swaps the tensor axes: x neighbours -epsilon,
        // y neighbours -1, diagonal 2.02.
        let dense90 = poisson2d_aniso_rotated(3, 0.01, std::f64::consts::FRAC_PI_2).to_dense();
        let expected90 = [0.0, -1.0, 0.0, -0.01, 2.02, -0.01, 0.0, -1.0, 0.0];
        for (&actual, &expected) in dense90[4].iter().zip(expected90.iter()) {
            assert!(
                (actual - expected).abs() < 1e-12,
                "pi/2 centre entry {actual} != {expected}"
            );
        }
        // The empty grid is the empty matrix.
        assert_eq!(poisson2d_aniso_rotated(0, 0.01, 0.7).nrows, 0);
        // Symmetric by construction and SPD (dense Cholesky succeeds)
        // across representative sizes, anisotropies and rotations.
        for (n, epsilon, theta) in [
            (16usize, 0.01f64, std::f64::consts::FRAC_PI_4),
            (8usize, 0.001f64, 0.7f64),
            (8usize, 0.1f64, -0.9f64),
        ] {
            let matrix = poisson2d_aniso_rotated(n, epsilon, theta);
            assert!(
                matrix.is_symmetric(1e-12),
                "n={n} epsilon={epsilon} theta={theta} is not symmetric"
            );
            assert!(
                cholesky_succeeds(&matrix.to_dense()),
                "n={n} epsilon={epsilon} theta={theta} is not SPD"
            );
        }
        let hierarchy = build_hierarchy(
            &poisson2d_aniso_rotated(16, 0.01, std::f64::consts::FRAC_PI_4),
            20,
            8,
        )
        .unwrap();
        assert_strictly_decreasing(&hierarchy.sizes());
    }

    #[test]
    fn rotated_amg_measured_and_amg_gmres_beats_plain_gmres() {
        // Measured on this code (n = 16, epsilon = 0.01, theta = pi/4,
        // pattern right-hand side, tolerance 1e-9): hierarchy sizes
        // [256, 64, 36, 8], plain AMG reaches the tolerance in 8 V-cycles
        // with geometric-mean factor 0.068 over the first 10 cycles,
        // plain GMRES(30) takes 105 iterations and AMG-preconditioned
        // GMRES(30) takes 6. Plain AMG therefore does not stall on the
        // rotated operator despite the positive off-diagonal entries
        // (mean factor well below 0.8), so no remedy beyond the
        // symmetrised-strength aggregation documented on `aggregate`
        // was needed here; the bounds below carry roughly a factor of
        // two of margin over the measured counts, and the
        // AMG-preconditioned run beats plain GMRES by far more than
        // the required factor of three (measured 6 against 105).
        let matrix = poisson2d_aniso_rotated(16, 0.01, std::f64::consts::FRAC_PI_4);
        assert!(matrix.is_symmetric(1e-12));
        let hierarchy = build_hierarchy(&matrix, 20, 8).unwrap();
        assert_strictly_decreasing(&hierarchy.sizes());
        let rhs = pattern_rhs(256);
        let solved = solve_amg(&matrix, &rhs, 1e-9, 100).unwrap();
        let mut x = vec![0.0f64; 256];
        let first = rel_residual(&matrix, &x, &rhs);
        let mut previous = first;
        for _ in 0..10 {
            vcycle(&hierarchy, 0, &rhs, &mut x, 3, 3).unwrap();
            previous = rel_residual(&matrix, &x, &rhs);
        }
        let factor = (previous / first).powf(0.1);
        let plain = gmres_solve(&matrix, &rhs, 30, 1e-9, 10000).unwrap();
        let prec = solve_amg_preconditioned_gmres(&matrix, &rhs, 30, 1e-9, 10000).unwrap();
        println!(
            "rotated eps=0.01 theta=pi/4 n=16 tol 1e-9: sizes={:?} AMG cycles={} mean_factor_10={:.4} plain GMRES(30)={} AMG-GMRES(30)={}",
            hierarchy.sizes(),
            solved.cycles,
            factor,
            plain.iterations,
            prec.iterations
        );
        assert!(solved.rel_residual <= 1e-9);
        assert!(rel_residual(&matrix, &solved.x, &rhs) <= 1e-9);
        assert!(rel_residual(&matrix, &plain.x, &rhs) <= 1e-9);
        assert!(rel_residual(&matrix, &prec.x, &rhs) <= 1e-9);
        assert!(
            solved.cycles <= 16,
            "AMG needed {} cycles (measured 8)",
            solved.cycles
        );
        assert!(
            factor < 0.2,
            "mean V-cycle factor {factor} (measured 0.068)"
        );
        assert!(
            plain.iterations <= 200,
            "plain GMRES took {} iterations (measured 105)",
            plain.iterations
        );
        assert!(
            prec.iterations <= 12,
            "AMG-GMRES took {} iterations (measured 6)",
            prec.iterations
        );
        assert!(
            3 * prec.iterations <= plain.iterations,
            "AMG-GMRES {} not at most a third of plain GMRES {}",
            prec.iterations,
            plain.iterations
        );
    }

    #[test]
    fn high_peclet_convection_amg_gmres_beats_plain_gmres() {
        // Measured on this code (n = 24, epsilon = 0.001, velocity
        // (1, 0.3), pattern right-hand side, tolerance 1e-9,
        // GMRES(30) with max_iter 10000): plain GMRES takes 99
        // iterations and AMG-preconditioned GMRES takes 6, with
        // hierarchy sizes [576, 288, 78, 22, 10, 6] under the
        // symmetrised-strength aggregation. The earlier one-sided
        // strength test left 574 near-singleton aggregates at the
        // first level, the V-cycle diverged astronomically and
        // AMG-GMRES stagnated (relative residual 0.66 after 10000
        // iterations). The stationary V-cycle still diverges on
        // this strongly nonsymmetric operator (one cycle from zero
        // multiplies the relative residual by a measured factor of
        // about 74), so `solve_amg` is deliberately not asserted
        // here: the robust path for this operator is the same
        // V-cycle used as a GMRES preconditioner, which is
        // asserted below to beat plain GMRES by more than a factor
        // of three (measured 6 against 99).
        let matrix = convection_diffusion_2d(24, 0.001, [1.0, 0.3]);
        assert!(!matrix.is_symmetric(1e-9), "upwind matrix is nonsymmetric");
        assert!(matrix.is_diagonally_dominant());
        let hierarchy = build_hierarchy(&matrix, 20, 8).unwrap();
        assert_strictly_decreasing(&hierarchy.sizes());
        let rhs = pattern_rhs(576);
        let mut x = vec![0.0f64; 576];
        vcycle(&hierarchy, 0, &rhs, &mut x, 3, 3).unwrap();
        let after_one = rel_residual(&matrix, &x, &rhs);
        println!(
            "high-peclet: stationary V-cycle relres after 1 cycle = {after_one:.3e} (measured divergence, factor ~74)"
        );
        assert!(
            after_one > 1.0,
            "expected the measured stationary divergence, got {after_one}"
        );
        let plain = gmres_solve(&matrix, &rhs, 30, 1e-9, 10000).unwrap();
        let prec = solve_amg_preconditioned_gmres(&matrix, &rhs, 30, 1e-9, 10000).unwrap();
        println!(
            "high-peclet: n=24 eps=0.001 tol 1e-9: sizes={:?} plain GMRES(30)={} AMG-GMRES(30)={}",
            hierarchy.sizes(),
            plain.iterations,
            prec.iterations
        );
        assert!(plain.rel_residual <= 1e-9);
        assert!(prec.rel_residual <= 1e-9);
        assert!(rel_residual(&matrix, &plain.x, &rhs) <= 1e-9);
        assert!(rel_residual(&matrix, &prec.x, &rhs) <= 1e-9);
        assert!(
            plain.iterations <= 150,
            "plain GMRES took {} iterations (measured 99)",
            plain.iterations
        );
        assert!(
            prec.iterations <= 12,
            "AMG-GMRES took {} iterations (measured 6)",
            prec.iterations
        );
        assert!(
            3 * prec.iterations <= plain.iterations,
            "AMG-GMRES {} not at most a third of plain {}",
            prec.iterations,
            plain.iterations
        );
    }
    #[test]
    fn ilu0_preconditioner_measured_on_convection() {
        // ILU(0) is exact on a tridiagonal matrix: the LU
        // factorisation of a tridiagonal matrix has no fill outside
        // the diagonal band, so dropping fill changes nothing.
        // Measured L2 error of `apply(A x)` against `x` on
        // poisson1d(16) is 1.9e-15; the bound below carries a wide
        // margin. A non-eigenmode vector is used so the check is not
        // accidentally trivial.
        let tri = poisson1d(16);
        let ilu_tri = ilu0_preconditioner(&tri).unwrap();
        let exact: Vec<f64> = sin_mode_1d(16)
            .iter()
            .map(|value| 3.0 * value + 0.25)
            .collect();
        let rhs_tri = tri.try_matvec(&exact).unwrap();
        let back = ilu_tri.apply(&rhs_tri).unwrap();
        let error_norm: f64 = back
            .iter()
            .zip(&exact)
            .map(|(actual, expected)| (actual - expected) * (actual - expected))
            .sum::<f64>()
            .sqrt();
        assert!(error_norm < 1e-12, "tridiagonal ILU(0) error {error_norm}");
        // Error and edge cases.
        let empty = CsrMatrix::from_dense(&[]);
        let err = ilu0_preconditioner(&empty).unwrap_err();
        assert!(matches!(err, AmgError::InvalidInput(_)), "{err:?}");
        let rectangular = CsrMatrix::from_dense(&[vec![1.0, 0.0, -1.0], vec![0.0, 2.0, 1.0]]);
        let err = ilu0_preconditioner(&rectangular).unwrap_err();
        assert!(matches!(err, AmgError::DimensionMismatch(_)), "{err:?}");
        let zero_pivot = CsrMatrix::from_dense(&[vec![0.0, 1.0], vec![1.0, 0.0]]);
        let err = ilu0_preconditioner(&zero_pivot).unwrap_err();
        assert!(matches!(err, AmgError::InvalidInput(_)), "{err:?}");
        let err = ilu_tri.apply(&[1.0, 2.0]).unwrap_err();
        assert!(matches!(err, AmgError::DimensionMismatch(_)), "{err:?}");
        // Measured on the high-Peclet convection case (n = 24,
        // epsilon = 0.001, velocity (1, 0.3), pattern right-hand
        // side, tolerance 1e-9, GMRES(30)): plain GMRES takes 99
        // iterations and ILU(0)-preconditioned GMRES takes 7 --
        // comparable to the AMG-preconditioned count of 6 measured
        // in `high_peclet_convection_amg_gmres_beats_plain_gmres`,
        // and far inside the factor-of-three bar asserted below.
        // ILU(0) therefore provides a second robust GMRES
        // preconditioner for this operator, one whose stationary
        // form is the triangular sweeps themselves rather than a
        // V-cycle that diverges stationarily here.
        let matrix = convection_diffusion_2d(24, 0.001, [1.0, 0.3]);
        let rhs = pattern_rhs(576);
        let zero =
            solve_ilu0_preconditioned_gmres(&matrix, &vec![0.0f64; 576], 30, 1e-9, 100).unwrap();
        assert_eq!(zero.iterations, 0);
        assert_eq!(zero.rel_residual, 0.0);
        let plain = gmres_solve(&matrix, &rhs, 30, 1e-9, 10000).unwrap();
        let prec = solve_ilu0_preconditioned_gmres(&matrix, &rhs, 30, 1e-9, 10000).unwrap();
        println!(
            "high-peclet ILU(0): plain GMRES(30)={} ILU-GMRES(30)={} (AMG-GMRES measured 6 in its test)",
            plain.iterations, prec.iterations
        );
        assert!(plain.rel_residual <= 1e-9);
        assert!(prec.rel_residual <= 1e-9);
        assert!(rel_residual(&matrix, &plain.x, &rhs) <= 1e-9);
        assert!(rel_residual(&matrix, &prec.x, &rhs) <= 1e-9);
        assert!(
            prec.iterations <= 14,
            "ILU-GMRES took {} iterations (measured 7)",
            prec.iterations
        );
        assert!(
            3 * prec.iterations <= plain.iterations,
            "ILU-GMRES {} not at most a third of plain {}",
            prec.iterations,
            plain.iterations
        );
    }
    #[test]
    fn gmres_error_and_edge_cases() {
        let matrix = convection_diffusion_2d(16, 0.05, [1.0, 0.3]);
        let rhs = pattern_rhs(256);
        for (restart, tol, max_iter) in [(0usize, 1e-9f64, 100usize), (30, 0.0, 100), (30, 1e-9, 0)]
        {
            let err = gmres_solve(&matrix, &rhs, restart, tol, max_iter).unwrap_err();
            assert!(
                matches!(err, AmgError::InvalidInput(_)),
                "restart={restart} tol={tol} max_iter={max_iter}: unexpected {err:?}"
            );
            let err =
                solve_amg_preconditioned_gmres(&matrix, &rhs, restart, tol, max_iter).unwrap_err();
            assert!(
                matches!(err, AmgError::InvalidInput(_)),
                "unexpected {err:?}"
            );
        }
        // Wrong-length right-hand side and non-square operator.
        let err = gmres_solve(&matrix, &[1.0, 2.0], 30, 1e-9, 100).unwrap_err();
        assert!(matches!(err, AmgError::DimensionMismatch(_)));
        let err = solve_amg_preconditioned_gmres(&matrix, &[1.0, 2.0], 30, 1e-9, 100).unwrap_err();
        assert!(matches!(err, AmgError::DimensionMismatch(_)));
        let rectangular = CsrMatrix::from_dense(&[vec![1.0, 0.0, -1.0], vec![0.0, 2.0, 1.0]]);
        let err = gmres_solve(&rectangular, &[1.0, 2.0], 30, 1e-9, 100).unwrap_err();
        assert!(matches!(err, AmgError::DimensionMismatch(_)));
        // Empty operator.
        let empty = CsrMatrix::from_dense(&[]);
        let err = gmres_solve(&empty, &[], 30, 1e-9, 100).unwrap_err();
        assert!(matches!(err, AmgError::InvalidInput(_)));
        // Zero right-hand side: zero solution, zero iterations.
        let zero_rhs = vec![0.0f64; 256];
        let plain_zero = gmres_solve(&matrix, &zero_rhs, 30, 1e-9, 100).unwrap();
        assert_eq!(plain_zero.iterations, 0);
        assert_eq!(plain_zero.rel_residual, 0.0);
        assert!(plain_zero.x.iter().all(|&value| value == 0.0));
        let prec_zero = solve_amg_preconditioned_gmres(&matrix, &zero_rhs, 30, 1e-9, 100).unwrap();
        assert_eq!(prec_zero.iterations, 0);
        assert_eq!(prec_zero.rel_residual, 0.0);
        // Exhausting the iteration budget reports the achieved residual.
        let err = gmres_solve(&poisson2d(16), &rhs, 30, 1e-12, 1).unwrap_err();
        match err {
            AmgError::NonConverged { rel_residual } => {
                assert!(rel_residual > 1e-12, "relative residual {rel_residual}");
            }
            other => panic!("unexpected error {other:?}"),
        }
        let err = solve_amg_preconditioned_gmres(&poisson2d(16), &rhs, 30, 1e-12, 1).unwrap_err();
        match err {
            AmgError::NonConverged { rel_residual } => {
                assert!(rel_residual > 1e-12, "relative residual {rel_residual}");
            }
            other => panic!("unexpected error {other:?}"),
        }
    }
}

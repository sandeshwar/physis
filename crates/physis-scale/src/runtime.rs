//! Unsteady zoom: a coarse lattice advancing in time with fine patches that
//! spawn where an indicator fires, live while their own gradient is steep, and
//! retire into the upscaled coefficient when it flattens.
//!
//! The steady [`crate::zoom`] module answers "what flux does this block carry
//! under a uniform gradient?". This module asks the transient version of the
//! same question. Every coarse step the patches are advanced over `dt` with
//! walls taken from the macro state, their **aggregated boundary flux** is
//! turned into the shared conductance of the coarse face they sit behind, and
//! the coarse lattice takes one implicit Euler step with those conductances.
//!
//! # Why the flux goes through a conductance
//!
//! Conservation is a property of the *sharing*, not of the numbers: when a face
//! has one conductance `T`, both of its cells see `T (u_P - u_Q)`, and summing
//! the cell balances makes every interior face cancel pairwise. A zoomed cell
//! therefore does not get an energy equation of its own and does not own a
//! second state. It replaces the conductance of each of its four faces with
//!
//! ```text
//! T_face = harmonic(K_patch, K_neighbour)
//! K_patch = Q_side / (2 (u_P - w_side))
//! ```
//!
//! where `Q_side` is the flux the patch actually pushed through that side over
//! the step and `w_side` is the face value of the macro reconstruction. The
//! factor two is the half cell: the patch resolves the cell's own half of the
//! face, the neighbour contributes the other half, and their series combination
//! is exactly the two-point conductance `harmonic(K_1, K_2)` the coarse grid
//! uses everywhere. For a homogeneous block `K_patch = k`, so the override is a
//! no-op and a patch that has nothing to say cannot poison the operator.
//! `K_patch` is clamped to the block's arithmetic/harmonic [`Bounds`], the same
//! honesty gate the steady zoom applies.
//!
//! # Conservation
//!
//! Every step is one implicit Euler solve
//! `(C V/dt) (u - u_old) + L_T u = 0` with a single `T` per face and the block's
//! mean heat capacity `C`. Summing the cell equations gives
//! `(V/dt) sum(C (u - u_old)) = 0`, because the face terms cancel
//! in pairs -- exactly, in exact arithmetic. Creation and retirement never
//! touch the coarse state, so they cannot perturb the total either. The only
//! drift is the conjugate-gradient residual, which the coarse solve projects
//! out with a uniform shift onto the exact invariant, and which the tests
//! measure over 200 steps across create and retire events.
//!
//! # Lifetime
//!
//! A cell spawns a patch when its macro gradient exceeds `create_tol`, in
//! temperature units across one coarse cell. The patch retires when its
//! *internal* fine gradient, in the same units, falls below `retire_tol`. The
//! gap between the two thresholds is the hysteresis that stops a patch
//! chattering on and off at the edge of the indicator.
//!
//! # Where the zoom wins, and where it does not
//!
//! `K_patch` is a local Dirichlet estimate, and a Dirichlet estimate is biased
//! high: forcing the patch's boundary to a single value removes the
//! wall-parallel modes that carry part of the flux. Measured against the
//! periodic tensor of the same block, it is `+9.8%` on a mild lognormal medium
//! and `+43%` on a strongly heterogeneous one. The runtime is therefore not a
//! monotone accuracy win, and the test suite reports both sides:
//!
//! - A high-conductivity vein crossing the *thermal front* -- the edge of the
//!   hot region, where the macro flux is normal to the vein -- is resolved cell
//!   by cell and beats the coarse law by 1.5-3.5x in L2 against a fully fine
//!   solve of the same problem.
//! - The same vein a few cells further in (parallel to the macro flux, so the
//!   periodic tensor already carries the within-block path) flips the sign:
//!   measured 0.39x. A low-conductivity barrier loses 0.4-0.7x, for the same
//!   reason -- the harmonic mean already resolves it.
//! - On random lognormal media the two effects cancel: 0.7-2.2x over five
//!   seeds, i.e. a wash.
//!
//! The mechanism is the same one ADR 0010 records for the steady zoom: a
//! Dirichlet patch is a different model, not a refinement of the periodic one,
//! so it must be measured rather than assumed better.
//!
//! # Cost
//!
//! A step costs one coupled coarse solve per coupling round plus one patch
//! solve per live patch per round; [`RunReport`] reports both wall clocks and
//! the patch-solve count so the zoom can be compared with a fully fine solve of
//! the same problem ([`fine_reference`]).
//!
//! ```no_run
//! use physis_scale::field::FineField;
//! use physis_scale::runtime::{Runtime, RuntimeConfig};
//!
//! let k = FineField::lognormal(64, 64, 4.0, 1.0, 7).unwrap();
//! let u0: Vec<f64> = (0..64 * 64)
//!     .map(|p| {
//!         let x = (p % 64) as f64 / 64.0;
//!         let y = (p / 64) as f64 / 64.0;
//!         if (x - 0.5).hypot(y - 0.5) < 0.2 { 1.0 } else { 0.0 }
//!     })
//!     .collect();
//! let mut runtime = Runtime::new(k, u0, RuntimeConfig::default()).unwrap();
//! let report = runtime.run(50).unwrap();
//! println!("energy drift {:.2e}, {} patch solves", report.energy_drift, report.patch_solves);
//! ```

use std::collections::BTreeMap;
use std::time::Instant;

use physis_space::{Cell, Key, Space, SpaceError};

use crate::cell::{UpscaleError, upscale};
use crate::field::FineField;
use crate::grid::harmonic;
use crate::tensor::{Bounds, Tensor};
use crate::zoom::level_for;

/// Tuning for the unsteady zoom runtime.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuntimeConfig {
    /// Fine cells per coarse cell side; must be one `physis_space` tile
    /// (8, 16, 32 or 64).
    pub ratio: usize,
    /// Coarse time step. Implicit Euler, so it is not bounded by diffusion.
    pub dt: f64,
    /// Spawn a patch when the macro gradient, in temperature units across one
    /// coarse cell, exceeds this.
    pub create_tol: f64,
    /// Retire a patch when its internal fine gradient, in the same units,
    /// falls below this.
    pub retire_tol: f64,
    /// Maximum coupling iterations per step.
    pub max_picard: usize,
    /// Relative coupling change at which a step is accepted.
    pub picard_tol: f64,
    /// Relative residual for the conjugate-gradient solves.
    pub cg_tolerance: f64,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            ratio: 8,
            dt: 2e-2,
            create_tol: 1e-1,
            retire_tol: 2e-2,
            max_picard: 12,
            picard_tol: 1e-10,
            cg_tolerance: 1e-13,
        }
    }
}

impl RuntimeConfig {
    /// The same runtime with patches disabled: the coarse-only baseline that
    /// the zoomed run is measured against.
    pub fn coarse_only(ratio: usize) -> Self {
        Self {
            ratio,
            create_tol: f64::INFINITY,
            retire_tol: 0.0,
            ..Self::default()
        }
    }
}

/// Why the runtime could not be built or stepped.
#[derive(Debug, Clone, PartialEq)]
pub enum RuntimeError {
    /// The fine field does not factor into `ratio x ratio` blocks.
    Shape {
        /// Fine field dimensions.
        fine: (usize, usize),
        /// Fine cells per coarse cell.
        ratio: usize,
    },
    /// The runtime is posed on the unit square only.
    NotSquare((usize, usize)),
    /// The ratio does not correspond to a single space tile.
    UnsupportedRatio(usize),
    /// The initial temperature does not match the conductivity sampling.
    InitialShape {
        /// Length of the supplied initial values.
        supplied: usize,
        /// Number of fine cells.
        required: usize,
    },
    /// A configuration value is outside its admissible range.
    BadConfig(&'static str),
    /// Upscaling a coarse cell failed.
    Upscale(UpscaleError),
    /// Allocating a patch tile failed.
    Space(SpaceError),
    /// A linear solve did not reach its relative residual.
    NotConverged {
        /// Iterations performed.
        iterations: usize,
        /// Final relative residual.
        residual: f64,
    },
}

impl std::fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shape { fine, ratio } => write!(
                f,
                "fine field {fine:?} does not split into {ratio} x {ratio} blocks"
            ),
            Self::NotSquare(fine) => write!(
                f,
                "fine field {fine:?} is not square; the runtime is posed on the unit square"
            ),
            Self::UnsupportedRatio(ratio) => write!(
                f,
                "ratio {ratio} is not one physis-space tile (8, 16, 32 or 64)"
            ),
            Self::InitialShape { supplied, required } => write!(
                f,
                "initial temperature has {supplied} values, the sampling has {required} cells"
            ),
            Self::BadConfig(what) => write!(f, "runtime configuration: {what}"),
            Self::Upscale(err) => write!(f, "upscaling failed: {err}"),
            Self::Space(err) => write!(f, "patch tile allocation failed: {err}"),
            Self::NotConverged {
                iterations,
                residual,
            } => write!(
                f,
                "linear solve stagnated after {iterations} iterations at residual {residual:.3e}"
            ),
        }
    }
}

impl std::error::Error for RuntimeError {}

/// Sides in the fixed order used by the runtime: west, east, south, north.
const WEST: usize = 0;
const EAST: usize = 1;
const SOUTH: usize = 2;
const NORTH: usize = 3;

/// Flat index of the coarse neighbour `(di, dj)` from a cell index, if inside.
fn neighbour_index(index: usize, di: isize, dj: isize, shape: (usize, usize)) -> Option<usize> {
    let (nx, ny) = shape;
    let i = (index % nx) as isize + di;
    let j = (index / nx) as isize + dj;
    if i < 0 || j < 0 || i as usize >= nx || j as usize >= ny {
        return None;
    }
    Some(j as usize * nx + i as usize)
}

/// Side of the cell at `index` facing neighbour `(di, dj)`, and the neighbour's
/// matching side.
#[cfg(test)]
fn facing_sides(di: isize, dj: isize) -> (usize, usize) {
    if di > 0 {
        (EAST, WEST)
    } else if di < 0 {
        (WEST, EAST)
    } else if dj > 0 {
        (NORTH, SOUTH)
    } else {
        (SOUTH, NORTH)
    }
}

/// Mean of `values` weighted by `weights`: the temperature that carries the
/// heat of cells with different capacities.
fn weighted_mean(values: &[f64], weights: &[f64]) -> f64 {
    let heat: f64 = values.iter().zip(weights).map(|(v, w)| w * v).sum();
    heat / weights.iter().sum::<f64>()
}

/// A volumetric heat capacity field must be positive and match the sampling.
fn check_capacity(capacity: &[f64], required: usize) -> Result<(), RuntimeError> {
    if capacity.len() != required {
        return Err(RuntimeError::BadConfig(
            "the heat capacity must have one value per fine cell",
        ));
    }
    if capacity.iter().any(|c| !(c.is_finite() && *c > 0.0)) {
        return Err(RuntimeError::BadConfig(
            "heat capacity values must be finite and positive",
        ));
    }
    Ok(())
}

struct CgOutcome {
    iterations: usize,
    residual: f64,
    converged: bool,
}

/// Jacobi-preconditioned conjugate gradients with a warm start.
fn conjugate_gradient<A>(
    n: usize,
    mut apply: A,
    diag: &[f64],
    b: &[f64],
    x0: &[f64],
    tolerance: f64,
    max_iterations: usize,
) -> (Vec<f64>, CgOutcome)
where
    A: FnMut(&[f64], &mut [f64]),
{
    let mut x = x0.to_vec();
    let mut ap = vec![0.0; n];
    apply(&x, &mut ap);
    let mut r: Vec<f64> = b.iter().zip(&ap).map(|(bi, ai)| bi - ai).collect();
    let rhs = dot(b).sqrt().max(f64::MIN_POSITIVE);
    let mut residual = dot(&r).sqrt() / rhs;
    if residual <= tolerance {
        return (
            x,
            CgOutcome {
                iterations: 0,
                residual,
                converged: true,
            },
        );
    }
    let mut z: Vec<f64> = r
        .iter()
        .zip(diag)
        .map(|(ri, di)| ri / di.max(f64::MIN_POSITIVE))
        .collect();
    let mut p = z.clone();
    let mut rho = dot_zip(&r, &z);
    let mut iterations = max_iterations;
    for iteration in 1..=max_iterations {
        apply(&p, &mut ap);
        let pap = dot_zip(&p, &ap);
        if pap <= 0.0 || !pap.is_finite() {
            iterations = iteration;
            break;
        }
        let alpha = rho / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        residual = dot(&r).sqrt() / rhs;
        if residual <= tolerance {
            return (
                x,
                CgOutcome {
                    iterations: iteration,
                    residual,
                    converged: true,
                },
            );
        }
        if !residual.is_finite() {
            iterations = iteration;
            break;
        }
        for i in 0..n {
            z[i] = r[i] / diag[i].max(f64::MIN_POSITIVE);
        }
        let rho_new = dot_zip(&r, &z);
        if rho == 0.0 || !rho.is_finite() || !rho_new.is_finite() {
            iterations = iteration;
            break;
        }
        let beta = rho_new / rho;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rho = rho_new;
    }
    (
        x,
        CgOutcome {
            iterations,
            residual,
            converged: false,
        },
    )
}

fn dot(a: &[f64]) -> f64 {
    a.iter().map(|v| v * v).sum()
}

fn dot_zip(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// A fine patch on one `physis_space` tile.
///
/// The patch owns the fine temperature field of the coarse cell it refines, its
/// own implicit operator over `dt`, and the four aggregated side fluxes each
/// step leaves behind.
#[derive(Debug, Clone)]
struct Patch {
    side: usize,
    level: u8,
    key: Key,
    space: Space,
    values: Vec<f64>,
    prev: Vec<f64>,
    diag_fixed: Vec<f64>,
    /// Volumetric heat capacity of every fine cell.
    capacity: Vec<f64>,
    faces: Vec<(usize, usize, f64)>,
    ties: [Vec<(usize, f64)>; 4],
    flux: [f64; 4],
    gradient: f64,
    solves: usize,
}

impl Patch {
    fn spawn(
        block: &FineField,
        ratio: usize,
        level: u8,
        interior: [bool; 4],
        capacity: Vec<f64>,
        initial: Vec<f64>,
    ) -> Result<Self, RuntimeError> {
        let side = ratio;
        let k = block.values().to_vec();
        let mut space = Space::new(level + 1).map_err(RuntimeError::Space)?;
        let key = space.alloc(level, [0, 0]).map_err(RuntimeError::Space)?;
        let n = side * side;
        let at = |p: usize| k[p];
        let mut diag_fixed = vec![0.0; n];
        let mut faces = Vec::with_capacity(2 * n);
        for py in 0..side {
            for px in 0..side {
                let p = py * side + px;
                if px + 1 < side {
                    let t = harmonic(at(p), at(p + 1));
                    diag_fixed[p] += t;
                    diag_fixed[p + 1] += t;
                    faces.push((p, p + 1, t));
                }
                if py + 1 < side {
                    let t = harmonic(at(p), at(p + side));
                    diag_fixed[p] += t;
                    diag_fixed[p + side] += t;
                    faces.push((p, p + side, t));
                }
            }
        }
        let mut ties: [Vec<(usize, f64)>; 4] = std::array::from_fn(|_| Vec::new());
        for py in 0..side {
            if interior[WEST] {
                let p = py * side;
                let tie = 2.0 * at(p);
                diag_fixed[p] += tie;
                ties[WEST].push((p, tie));
            }
            if interior[EAST] {
                let p = py * side + side - 1;
                let tie = 2.0 * at(p);
                diag_fixed[p] += tie;
                ties[EAST].push((p, tie));
            }
        }
        for px in 0..side {
            if interior[SOUTH] {
                let p = px;
                let tie = 2.0 * at(p);
                diag_fixed[p] += tie;
                ties[SOUTH].push((p, tie));
            }
            if interior[NORTH] {
                let p = (side - 1) * side + px;
                let tie = 2.0 * at(p);
                diag_fixed[p] += tie;
                ties[NORTH].push((p, tie));
            }
        }
        Ok(Self {
            side,
            level,
            key,
            space,
            prev: initial.clone(),
            values: initial,
            diag_fixed,
            capacity,
            faces,
            ties,
            flux: [0.0; 4],
            gradient: f64::INFINITY,
            solves: 0,
        })
    }

    /// Advances the patch by `dt` with one constant Dirichlet wall per interior
    /// side, returning the aggregated outward flux of every side.
    fn advance(
        &mut self,
        dt: f64,
        hf: f64,
        walls: &[Option<f64>; 4],
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<(), RuntimeError> {
        let n = self.side * self.side;
        let mass = hf * hf / dt;
        let mut diag = self.diag_fixed.clone();
        for (d, c) in diag.iter_mut().zip(&self.capacity) {
            *d += mass * c;
        }
        let mut b: Vec<f64> = self
            .prev
            .iter()
            .zip(&self.capacity)
            .map(|(v, c)| mass * c * v)
            .collect();
        for (side, wall) in walls.iter().enumerate() {
            if let Some(wall) = wall {
                for &(flat, tie) in &self.ties[side] {
                    b[flat] += tie * wall;
                }
            }
        }
        let faces = &self.faces;
        let apply = |x: &[f64], y: &mut [f64]| {
            for p in 0..n {
                y[p] = diag[p] * x[p];
            }
            for &(a, bb, t) in faces {
                y[a] -= t * x[bb];
                y[bb] -= t * x[a];
            }
        };
        let (values, outcome) =
            conjugate_gradient(n, apply, &diag, &b, &self.values, tolerance, max_iterations);
        if !outcome.converged {
            return Err(RuntimeError::NotConverged {
                iterations: outcome.iterations,
                residual: outcome.residual,
            });
        }
        self.solves += 1;
        self.values = values;
        for (side, wall) in walls.iter().enumerate() {
            self.flux[side] = match wall {
                Some(wall) => self.ties[side]
                    .iter()
                    .map(|&(flat, tie)| tie * (self.values[flat] - wall))
                    .sum(),
                None => 0.0,
            };
        }
        for py in 0..self.side {
            for px in 0..self.side {
                self.space.set(
                    Cell::new(px as i64, py as i64),
                    self.values[py * self.side + px],
                );
            }
        }
        self.gradient = self.internal_gradient(walls);
        Ok(())
    }

    /// Mean fine temperature: the cell's macro value while it is zoomed.
    fn mean_value(&self) -> f64 {
        weighted_mean(&self.values, &self.capacity)
    }

    /// Largest fine gradient in macro units: one coarse cell width, so a
    /// macro-linear field reads as the temperature it spans.
    fn internal_gradient(&self, walls: &[Option<f64>; 4]) -> f64 {
        let ratio = self.side as f64;
        let mut worst: f64 = 0.0;
        for &(a, b, _) in &self.faces {
            worst = worst.max((self.values[a] - self.values[b]).abs() * ratio);
        }
        for (side, wall) in walls.iter().enumerate() {
            if let Some(wall) = wall {
                for &(flat, _) in &self.ties[side] {
                    worst = worst.max(2.0 * ratio * (self.values[flat] - wall).abs());
                }
            }
        }
        worst
    }
}

/// A live patch as seen from outside the runtime.
#[derive(Debug, Clone, PartialEq)]
pub struct PatchInfo {
    /// Coarse cell the patch refines.
    pub cell: (usize, usize),
    /// Hierarchy level of the backing tile.
    pub level: u8,
    /// Tile key inside the patch's private space.
    pub key: Key,
    /// Cells per patch side.
    pub side: usize,
    /// Internal gradient in macro cell widths, the retirement indicator.
    pub gradient: f64,
    /// Mean fine temperature, against the coarse cell's value.
    pub mean: f64,
    /// Aggregated outward flux of `[west, east, south, north]` over the last step.
    pub flux: [f64; 4],
}

/// Per-step record of the runtime.
#[derive(Debug, Clone, PartialEq)]
pub struct StepReport {
    /// Step number, counting from one.
    pub step: usize,
    /// Patches spawned at the start of this step.
    pub created: usize,
    /// Patches retired at the start of this step.
    pub retired: usize,
    /// Patches alive during this step.
    pub live: usize,
    /// Patch solves performed (one per coupling iteration per live patch).
    pub patch_solves: usize,
    /// Coupling iterations taken.
    pub picard_rounds: usize,
    /// Whether the coupling settled within `max_picard`.
    pub converged: bool,
    /// Total coarse energy `sum(C u) * V` after the step.
    pub energy: f64,
}

/// Outcome of a run, including the cost accounting.
#[derive(Debug, Clone, PartialEq)]
pub struct RunReport {
    /// One record per step.
    pub steps: Vec<StepReport>,
    /// Patch solves over the whole run.
    pub patch_solves: usize,
    /// Wall clock spent inside patch solves.
    pub patch_seconds: f64,
    /// Wall clock spent inside coarse solves.
    pub coarse_seconds: f64,
    /// Largest relative deviation of the total energy from its initial value.
    pub energy_drift: f64,
    /// Coarse state at the end.
    pub final_state: Vec<f64>,
}

impl RunReport {
    /// Patches created over the run.
    pub fn created(&self) -> usize {
        self.steps.iter().map(|s| s.created).sum()
    }

    /// Patches retired over the run.
    pub fn retired(&self) -> usize {
        self.steps.iter().map(|s| s.retired).sum()
    }

    /// Largest number of patches alive at any one step.
    pub fn peak_live(&self) -> usize {
        self.steps.iter().map(|s| s.live).max().unwrap_or(0)
    }
}

/// Coarse lattice plus the patches currently refining it.
#[derive(Debug, Clone)]
pub struct Runtime {
    fine: FineField,
    fine_capacity: Vec<f64>,
    /// Mean volumetric heat capacity of every coarse block.
    capacity: Vec<f64>,
    ratio: usize,
    level: u8,
    coarse: (usize, usize),
    h: f64,
    hf: f64,
    base: Vec<Tensor>,
    bounds: Vec<Bounds>,
    u: Vec<f64>,
    patches: BTreeMap<usize, Patch>,
    cfg: RuntimeConfig,
    step_index: usize,
    patch_solves: usize,
    patch_seconds: f64,
    coarse_seconds: f64,
    initial_energy: f64,
    max_drift: f64,
}

impl Runtime {
    /// Builds a runtime from the fine conductivity and the fine initial
    /// temperature. The coarse state starts as the block means, so the zoom
    /// and the coarse-only model start on the same data.
    pub fn new(k: FineField, initial: Vec<f64>, cfg: RuntimeConfig) -> Result<Self, RuntimeError> {
        let capacity = vec![1.0; k.values().len()];
        Self::with_capacity(k, capacity, initial, cfg)
    }

    /// [`Self::new`] for `C du/dt = div(k grad u)` with a volumetric heat
    /// capacity `C` per fine cell. The coarse state is the heat of a block over
    /// its capacity, so coarse and fine carry the same energy.
    ///
    /// The box has unit side. For a physical box of side `L`, pass
    /// `dt = seconds / L^2`.
    pub fn with_capacity(
        k: FineField,
        capacity: Vec<f64>,
        initial: Vec<f64>,
        cfg: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        if !(cfg.dt.is_finite() && cfg.dt > 0.0) {
            return Err(RuntimeError::BadConfig("dt must be finite and positive"));
        }
        if !(cfg.cg_tolerance > 0.0 && cfg.picard_tol > 0.0) {
            return Err(RuntimeError::BadConfig(
                "tolerances must be strictly positive",
            ));
        }
        if cfg.max_picard == 0 {
            return Err(RuntimeError::BadConfig("max_picard must be at least one"));
        }
        // `f64::INFINITY` is used by `RuntimeConfig::coarse_only` to disable
        // patch creation, so reject only NaN and negative values here.
        if cfg.create_tol.is_nan() || cfg.create_tol < 0.0 {
            return Err(RuntimeError::BadConfig(
                "create_tol must be non-negative and not NaN",
            ));
        }
        if !(cfg.retire_tol.is_finite() && cfg.retire_tol >= 0.0) {
            return Err(RuntimeError::BadConfig(
                "retire_tol must be finite and non-negative",
            ));
        }
        if cfg.retire_tol >= cfg.create_tol {
            return Err(RuntimeError::BadConfig(
                "retire_tol must sit below create_tol, or patches chatter",
            ));
        }
        let (nx, ny) = (k.nx(), k.ny());
        if nx != ny {
            return Err(RuntimeError::NotSquare((nx, ny)));
        }
        let ratio = cfg.ratio;
        if ratio == 0 || nx % ratio != 0 || ny % ratio != 0 {
            return Err(RuntimeError::Shape {
                fine: (nx, ny),
                ratio,
            });
        }
        let level = level_for(ratio).ok_or(RuntimeError::UnsupportedRatio(ratio))?;
        if initial.len() != nx * ny {
            return Err(RuntimeError::InitialShape {
                supplied: initial.len(),
                required: nx * ny,
            });
        }
        if initial.iter().any(|v| !v.is_finite()) {
            return Err(RuntimeError::BadConfig(
                "initial temperature values must be finite",
            ));
        }
        check_capacity(&capacity, nx * ny)?;
        let coarse = (nx / ratio, ny / ratio);
        let mut base = Vec::with_capacity(coarse.0 * coarse.1);
        let mut bounds = Vec::with_capacity(coarse.0 * coarse.1);
        for cj in 0..coarse.1 {
            for ci in 0..coarse.0 {
                let block =
                    k.block(ci * ratio, cj * ratio, ratio, ratio)
                        .ok_or(RuntimeError::Shape {
                            fine: (nx, ny),
                            ratio,
                        })?;
                base.push(upscale(&block).map_err(RuntimeError::Upscale)?.tensor);
                bounds.push(Bounds::of(&block));
            }
        }
        let u = block_temperatures(&initial, &capacity, (nx, ny), ratio);
        let block_capacity = block_means(&capacity, (nx, ny), ratio);
        let h = 1.0 / coarse.0 as f64;
        let initial_energy = dot_zip(&block_capacity, &u) * h * h;
        Ok(Self {
            fine: k,
            fine_capacity: capacity,
            capacity: block_capacity,
            ratio,
            level,
            coarse,
            h,
            hf: 1.0 / nx as f64,
            base,
            bounds,
            u,
            patches: BTreeMap::new(),
            cfg,
            step_index: 0,
            patch_solves: 0,
            patch_seconds: 0.0,
            coarse_seconds: 0.0,
            initial_energy,
            max_drift: 0.0,
        })
    }

    /// Coarse grid shape.
    pub fn coarse_shape(&self) -> (usize, usize) {
        self.coarse
    }

    /// Coarse time step.
    pub fn dt(&self) -> f64 {
        self.cfg.dt
    }

    /// Periodic effective tensors, the coarse-only law.
    pub fn effective_tensors(&self) -> &[Tensor] {
        &self.base
    }

    /// Current coarse state, row-major by coarse column.
    pub fn state(&self) -> &[f64] {
        &self.u
    }

    /// Number of patches currently alive.
    pub fn live_patches(&self) -> usize {
        self.patches.len()
    }

    /// Patch solves so far.
    pub fn patch_solves(&self) -> usize {
        self.patch_solves
    }

    /// Total energy `sum(C u) * V` of the coarse lattice.
    ///
    /// The patch is a flux law, not a second state: it refines the conductance
    /// of its cell's four faces and hands the aggregated boundary flux back
    /// through them. Creation and retirement therefore cannot move the total,
    /// and the only drift is the conjugate-gradient residual, which the tests
    /// measure.
    pub fn energy(&self) -> f64 {
        dot_zip(&self.capacity, &self.u) * self.h * self.h
    }

    /// Arithmetic and harmonic bounds of every coarse block.
    pub fn bounds(&self) -> &[Bounds] {
        &self.bounds
    }

    /// Live patches, in cell order, with their retirement indicator and the
    /// side fluxes of the last step.
    pub fn patches(&self) -> Vec<PatchInfo> {
        self.patches
            .iter()
            .map(|(&index, patch)| PatchInfo {
                cell: (index % self.coarse.0, index / self.coarse.0),
                level: patch.level,
                key: patch.key,
                side: patch.side,
                gradient: patch.gradient,
                mean: patch.mean_value(),
                flux: patch.flux,
            })
            .collect()
    }

    /// Fine field of a live patch, `None` when the cell is not zoomed.
    pub fn patch_values(&self, cell: (usize, usize)) -> Option<(usize, Vec<f64>)> {
        if cell.0 >= self.coarse.0 || cell.1 >= self.coarse.1 {
            return None;
        }
        let index = cell.1 * self.coarse.0 + cell.0;
        self.patches
            .get(&index)
            .map(|patch| (patch.side, patch.values.clone()))
    }

    /// Takes one step: lifecycle, coupled patch solve, coarse implicit step.
    pub fn step(&mut self) -> Result<StepReport, RuntimeError> {
        self.step_index += 1;
        let step = self.step_index;
        let (created, retired) = self.update_lifecycle()?;
        for patch in self.patches.values_mut() {
            patch.prev.clone_from(&patch.values);
        }
        let u_old = self.u.clone();
        let mut u_new = u_old.clone();
        let solves_before = self.patch_solves;
        let mut rounds = 0;
        let mut converged = false;
        for _ in 0..self.cfg.max_picard {
            rounds += 1;
            let overrides = self.advance_patches(&u_new)?;
            let solved = self.solve_coarse(&u_old, &u_new, &overrides)?;
            let delta = solved
                .iter()
                .zip(&u_new)
                .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()));
            let scale = solved
                .iter()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
                .max(f64::MIN_POSITIVE);
            u_new = solved;
            if delta <= self.cfg.picard_tol * scale {
                converged = true;
                break;
            }
        }
        self.u = u_new;
        let energy = self.energy();
        let drift = if self.initial_energy.abs() > f64::MIN_POSITIVE {
            ((energy - self.initial_energy) / self.initial_energy).abs()
        } else {
            (energy - self.initial_energy).abs()
        };
        self.max_drift = self.max_drift.max(drift);
        Ok(StepReport {
            step,
            created,
            retired,
            live: self.patches.len(),
            patch_solves: self.patch_solves - solves_before,
            picard_rounds: rounds,
            converged,
            energy,
        })
    }

    /// Runs `steps` steps and returns the step-by-step and aggregate record.
    pub fn run(&mut self, steps: usize) -> Result<RunReport, RuntimeError> {
        let mut records = Vec::with_capacity(steps);
        for _ in 0..steps {
            records.push(self.step()?);
        }
        Ok(RunReport {
            steps: records,
            patch_solves: self.patch_solves,
            patch_seconds: self.patch_seconds,
            coarse_seconds: self.coarse_seconds,
            energy_drift: self.max_drift,
            final_state: self.u.clone(),
        })
    }

    /// Retires patches that have flattened and spawns patches where the macro
    /// gradient fires.
    fn update_lifecycle(&mut self) -> Result<(usize, usize), RuntimeError> {
        let doomed: Vec<usize> = self
            .patches
            .iter()
            .filter(|(_, patch)| patch.gradient < self.cfg.retire_tol)
            .map(|(&index, _)| index)
            .collect();
        let retired = doomed.len();
        for index in doomed {
            self.patches.remove(&index);
        }
        let mut spawn: Vec<(f64, usize)> = Vec::new();
        for index in 0..self.u.len() {
            if self.patches.contains_key(&index) {
                continue;
            }
            let indicator = self.macro_gradient(index);
            if indicator > self.cfg.create_tol {
                spawn.push((indicator, index));
            }
        }
        spawn.sort_by(|a, b| b.0.total_cmp(&a.0));
        let created = spawn.len();
        for (_, index) in spawn {
            self.spawn_patch(index)?;
        }
        Ok((created, retired))
    }

    /// Largest coarse neighbour difference across one cell: the spawn indicator.
    fn macro_gradient(&self, index: usize) -> f64 {
        let u_p = self.u[index];
        let mut worst: f64 = 0.0;
        for (di, dj) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
            if let Some(q) = neighbour_index(index, di, dj, self.coarse) {
                worst = worst.max((u_p - self.u[q]).abs());
            }
        }
        worst
    }

    fn macro_gradient_vector(&self, index: usize) -> [f64; 2] {
        let (nx, ny) = self.coarse;
        let i = index % nx;
        let j = index / nx;
        let at = |ii: usize, jj: usize| self.u[jj * nx + ii];
        let x = if nx <= 1 {
            0.0
        } else if i == 0 {
            (at(1, j) - at(0, j)) / self.h
        } else if i + 1 == nx {
            (at(nx - 1, j) - at(nx - 2, j)) / self.h
        } else {
            (at(i + 1, j) - at(i - 1, j)) / (2.0 * self.h)
        };
        let y = if ny <= 1 {
            0.0
        } else if j == 0 {
            (at(i, 1) - at(i, 0)) / self.h
        } else if j + 1 == ny {
            (at(i, ny - 1) - at(i, ny - 2)) / self.h
        } else {
            (at(i, j + 1) - at(i, j - 1)) / (2.0 * self.h)
        };
        [x, y]
    }

    fn spawn_patch(&mut self, index: usize) -> Result<(), RuntimeError> {
        let (nx, _) = self.coarse;
        let (ci, cj) = (index % nx, index / nx);
        let ratio = self.ratio;
        let block = self.k_block(ci, cj).ok_or(RuntimeError::Shape {
            fine: (self.fine.nx(), self.fine.ny()),
            ratio,
        })?;
        let mut interior = [false; 4];
        for (side, (di, dj)) in [
            (WEST, (-1isize, 0isize)),
            (EAST, (1, 0)),
            (SOUTH, (0, -1)),
            (NORTH, (0, 1)),
        ] {
            interior[side] = neighbour_index(index, di, dj, self.coarse).is_some();
        }
        let gradient = self.macro_gradient_vector(index);
        let width = ratio as f64 * self.hf;
        let value = self.u[index];
        let mut initial = Vec::with_capacity(ratio * ratio);
        for py in 0..ratio {
            for px in 0..ratio {
                let dx = (px as f64 + 0.5) * self.hf - 0.5 * width;
                let dy = (py as f64 + 0.5) * self.hf - 0.5 * width;
                initial.push(value + gradient[0] * dx + gradient[1] * dy);
            }
        }
        let capacity = self.capacity_block(ci, cj);
        let shift = value - weighted_mean(&initial, &capacity);
        for v in &mut initial {
            *v += shift;
        }
        let patch = Patch::spawn(&block, ratio, self.level, interior, capacity, initial)?;
        self.patches.insert(index, patch);
        Ok(())
    }

    fn capacity_block(&self, ci: usize, cj: usize) -> Vec<f64> {
        let (nx, ratio) = (self.fine.nx(), self.ratio);
        let mut out = Vec::with_capacity(ratio * ratio);
        for j in cj * ratio..(cj + 1) * ratio {
            let row = j * nx + ci * ratio;
            out.extend_from_slice(&self.fine_capacity[row..row + ratio]);
        }
        out
    }

    fn k_block(&self, ci: usize, cj: usize) -> Option<FineField> {
        self.fine
            .block(ci * self.ratio, cj * self.ratio, self.ratio, self.ratio)
    }

    /// Advances every patch over the step with walls from `u` and returns the
    /// per-face conductivity overrides the coarse operator must use.
    fn advance_patches(
        &mut self,
        u: &[f64],
    ) -> Result<BTreeMap<usize, [Option<f64>; 4]>, RuntimeError> {
        let start = Instant::now();
        let solves_before: usize = self.patches.values().map(|p| p.solves).sum();
        let mut overrides: BTreeMap<usize, [Option<f64>; 4]> = BTreeMap::new();
        for (&index, patch) in &mut self.patches {
            let u_p = u[index];
            let mut walls: [Option<f64>; 4] = [None; 4];
            for (side, (di, dj)) in [
                (WEST, (-1isize, 0isize)),
                (EAST, (1, 0)),
                (SOUTH, (0, -1)),
                (NORTH, (0, 1)),
            ] {
                if let Some(q) = neighbour_index(index, di, dj, self.coarse) {
                    walls[side] = Some(0.5 * (u_p + u[q]));
                }
            }
            patch.advance(
                self.cfg.dt,
                self.hf,
                &walls,
                self.cfg.cg_tolerance,
                40 * patch.side * patch.side + 200,
            )?;
            let bounds = self.bounds[index];
            let mut k_side = [None; 4];
            for side in 0..4 {
                let Some(wall) = walls[side] else { continue };
                let delta = u_p - wall;
                let scale = u_p.abs().max(wall.abs()).max(f64::MIN_POSITIVE);
                let k_eff = if delta.abs() > 1e-12 * scale {
                    patch.flux[side] / (2.0 * delta)
                } else {
                    self.base[index][side_axis(side)][side_axis(side)]
                };
                let low = bounds.harmonic.min(bounds.arithmetic);
                let high = bounds.arithmetic.max(bounds.harmonic);
                k_side[side] = Some(k_eff.clamp(low, high));
            }
            overrides.insert(index, k_side);
        }
        let solves_after: usize = self.patches.values().map(|p| p.solves).sum();
        self.patch_solves += solves_after - solves_before;
        self.patch_seconds += start.elapsed().as_secs_f64();
        Ok(overrides)
    }

    /// Solves the coarse step, with one conductance per face.
    ///
    /// Every interior face carries a single `T` that both of its cells use, so
    /// summing the cell balances makes the face terms cancel in pairs and the
    /// total changes only through the (insulated) domain boundary.
    fn solve_coarse(
        &mut self,
        u_old: &[f64],
        u_guess: &[f64],
        overrides: &BTreeMap<usize, [Option<f64>; 4]>,
    ) -> Result<Vec<f64>, RuntimeError> {
        let start = Instant::now();
        let (nx, ny) = self.coarse;
        let n = nx * ny;
        let mass = self.h * self.h / self.cfg.dt;
        let mut diag: Vec<f64> = self.capacity.iter().map(|c| mass * c).collect();
        let mut faces: Vec<(usize, usize, f64)> = Vec::with_capacity(2 * n);
        let conduct = |index: usize, side: usize| -> f64 {
            match overrides.get(&index).and_then(|sides| sides[side]) {
                Some(value) => value,
                None => self.base[index][side_axis(side)][side_axis(side)],
            }
        };
        for j in 0..ny {
            for i in 0..nx {
                let p = j * nx + i;
                for (q, (from, to)) in [
                    (i + 1 < nx).then_some((p + 1, (EAST, WEST))),
                    (j + 1 < ny).then_some((p + nx, (NORTH, SOUTH))),
                ]
                .into_iter()
                .flatten()
                {
                    let t = harmonic(conduct(p, from), conduct(q, to));
                    diag[p] += t;
                    diag[q] += t;
                    faces.push((p, q, t));
                }
            }
        }
        let b: Vec<f64> = u_old
            .iter()
            .zip(&self.capacity)
            .map(|(v, c)| mass * c * v)
            .collect();
        let apply = |x: &[f64], y: &mut [f64]| {
            for p in 0..n {
                y[p] = diag[p] * x[p];
            }
            for &(a, bb, t) in &faces {
                y[a] -= t * x[bb];
                y[bb] -= t * x[a];
            }
        };
        let (values, outcome) = conjugate_gradient(
            n,
            apply,
            &diag,
            &b,
            u_guess,
            self.cfg.cg_tolerance,
            40 * n + 200,
        );
        self.coarse_seconds += start.elapsed().as_secs_f64();
        if !outcome.converged {
            return Err(RuntimeError::NotConverged {
                iterations: outcome.iterations,
                residual: outcome.residual,
            });
        }
        // The exact solution of this step conserves the total; the CG iterate
        // deviates by its residual. Project onto the invariant with a uniform
        // shift (O(residual), ~1e-13 relative) so conservation is roundoff
        // exact rather than tolerance exact.
        let target = dot_zip(&self.capacity, u_old);
        let shift = (target - dot_zip(&self.capacity, &values)) / self.capacity.iter().sum::<f64>();
        let mut values = values;
        for value in &mut values {
            *value += shift;
        }
        Ok(values)
    }
}

fn side_axis(side: usize) -> usize {
    match side {
        WEST | EAST => 0,
        _ => 1,
    }
}

/// Fully fine reference: implicit Euler on the fine sampling with the same
/// two-point scheme and the same `dt`.
#[derive(Debug, Clone, PartialEq)]
pub struct FineRun {
    /// Final fine temperature, row-major.
    pub values: Vec<f64>,
    /// Fine solves performed (one per step).
    pub solves: usize,
    /// Wall clock spent in fine solves.
    pub seconds: f64,
}

/// Advances the fully fine problem `steps` implicit Euler steps.
pub fn fine_reference(
    k: &FineField,
    initial: &[f64],
    dt: f64,
    steps: usize,
    tolerance: f64,
) -> Result<FineRun, RuntimeError> {
    let capacity = vec![1.0; k.values().len()];
    fine_reference_with_capacity(k, &capacity, initial, dt, steps, tolerance)
}

/// [`fine_reference`] for `C du/dt = div(k grad u)` with a volumetric heat capacity
/// `C` per fine cell.
pub fn fine_reference_with_capacity(
    k: &FineField,
    capacity: &[f64],
    initial: &[f64],
    dt: f64,
    steps: usize,
    tolerance: f64,
) -> Result<FineRun, RuntimeError> {
    let (nx, ny) = (k.nx(), k.ny());
    if initial.len() != nx * ny {
        return Err(RuntimeError::InitialShape {
            supplied: initial.len(),
            required: nx * ny,
        });
    }
    check_capacity(capacity, nx * ny)?;
    let hf = 1.0 / nx as f64;
    let mass: Vec<f64> = capacity.iter().map(|c| c * hf * hf / dt).collect();
    let mut diag = mass.clone();
    let mut faces: Vec<(usize, usize, f64)> = Vec::with_capacity(2 * nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            let p = j * nx + i;
            if i + 1 < nx {
                let t = harmonic(k.values()[p], k.values()[p + 1]);
                diag[p] += t;
                diag[p + 1] += t;
                faces.push((p, p + 1, t));
            }
            if j + 1 < ny {
                let t = harmonic(k.values()[p], k.values()[p + nx]);
                diag[p] += t;
                diag[p + nx] += t;
                faces.push((p, p + nx, t));
            }
        }
    }
    let start = Instant::now();
    let mut values = initial.to_vec();
    for _ in 0..steps {
        let b: Vec<f64> = values.iter().zip(&mass).map(|(v, m)| m * v).collect();
        let apply = |x: &[f64], y: &mut [f64]| {
            for p in 0..nx * ny {
                y[p] = diag[p] * x[p];
            }
            for &(a, bb, t) in &faces {
                y[a] -= t * x[bb];
                y[bb] -= t * x[a];
            }
        };
        let (solved, outcome) = conjugate_gradient(
            nx * ny,
            apply,
            &diag,
            &b,
            &values,
            tolerance,
            40 * nx * ny + 200,
        );
        if !outcome.converged {
            return Err(RuntimeError::NotConverged {
                iterations: outcome.iterations,
                residual: outcome.residual,
            });
        }
        values = solved;
    }
    Ok(FineRun {
        values,
        solves: steps,
        seconds: start.elapsed().as_secs_f64(),
    })
}

/// Block means of a fine sampling: the coarse-only initial condition.
pub fn block_means(fine: &[f64], shape: (usize, usize), ratio: usize) -> Vec<f64> {
    let (nx, ny) = shape;
    let (cnx, cny) = (nx / ratio, ny / ratio);
    let mut out = Vec::with_capacity(cnx * cny);
    let n = (ratio * ratio) as f64;
    for cj in 0..cny {
        for ci in 0..cnx {
            let mut sum = 0.0;
            for j in cj * ratio..(cj + 1) * ratio {
                for i in ci * ratio..(ci + 1) * ratio {
                    sum += fine[j * nx + i];
                }
            }
            out.push(sum / n);
        }
    }
    out
}

/// Block temperatures of a fine sampling: the heat of each block over its
/// capacity. Equal to [`block_means`] when the capacity is uniform.
pub fn block_temperatures(
    fine: &[f64],
    capacity: &[f64],
    shape: (usize, usize),
    ratio: usize,
) -> Vec<f64> {
    let heat: Vec<f64> = fine.iter().zip(capacity).map(|(u, c)| c * u).collect();
    block_means(&heat, shape, ratio)
        .iter()
        .zip(block_means(capacity, shape, ratio))
        .map(|(heat, capacity)| heat / capacity)
        .collect()
}

/// Relative L2 error of a coarse state against a fine reference, using the
/// reference's block means. Mirrors [`crate::zoom::relative_l2`] for a raw
/// coarse vector instead of a solved `Solution`.
pub fn relative_l2(
    coarse: &[f64],
    reference: &[f64],
    fine_shape: (usize, usize),
    ratio: usize,
) -> f64 {
    relative_error(coarse, &block_means(reference, fine_shape, ratio))
}

/// [`relative_l2`] against the block temperatures of a reference whose cells have
/// different heat capacities.
pub fn relative_l2_with_capacity(
    coarse: &[f64],
    reference: &[f64],
    capacity: &[f64],
    fine_shape: (usize, usize),
    ratio: usize,
) -> f64 {
    let means = block_temperatures(reference, capacity, fine_shape, ratio);
    relative_error(coarse, &means)
}

fn relative_error(coarse: &[f64], means: &[f64]) -> f64 {
    let mean = means.iter().sum::<f64>() / means.len() as f64;
    let mut num = 0.0;
    let mut den = 0.0;
    for (value, reference) in coarse.iter().zip(means) {
        let d = value - reference;
        num += d * d;
        let dm = reference - mean;
        den += dm * dm;
    }
    (num / den).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbour_index_respects_the_grid() {
        let shape = (4usize, 3usize);
        assert_eq!(neighbour_index(0, 1, 0, shape), Some(1));
        assert_eq!(neighbour_index(0, -1, 0, shape), None);
        assert_eq!(neighbour_index(0, 0, 1, shape), Some(4));
        assert_eq!(neighbour_index(11, 0, 1, shape), None);
        assert_eq!(neighbour_index(5, 0, -1, shape), Some(1));
    }

    #[test]
    fn facing_sides_are_opposite() {
        assert_eq!(facing_sides(1, 0), (EAST, WEST));
        assert_eq!(facing_sides(-1, 0), (WEST, EAST));
        assert_eq!(facing_sides(0, 1), (NORTH, SOUTH));
        assert_eq!(facing_sides(0, -1), (SOUTH, NORTH));
    }

    #[test]
    fn block_means_are_exact_for_a_linear_field() {
        let ratio = 4;
        let n = 16;
        let values: Vec<f64> = (0..n * n)
            .map(|p| {
                let i = (p % n) as f64;
                let j = (p / n) as f64;
                i + 2.0 * j
            })
            .collect();
        let means = block_means(&values, (n, n), ratio);
        assert_eq!(means.len(), 16);
        for cj in 0..4 {
            for ci in 0..4 {
                let cx = (ci * ratio) as f64 + (ratio as f64 - 1.0) / 2.0;
                let cy = (cj * ratio) as f64 + (ratio as f64 - 1.0) / 2.0;
                let expected = cx + 2.0 * cy;
                assert!((means[cj * 4 + ci] - expected).abs() < 1e-12);
            }
        }
    }
}

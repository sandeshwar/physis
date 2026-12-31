//! Unsteady 3D zoom: a coarse cubic lattice advancing in time with fine
//! patches that spawn where an indicator fires, live while their own gradient
//! is steep, and retire into the upscaled coefficient when it flattens.
//!
//! The 3D analogue of [`crate::runtime`]. Every coarse step the patches are
//! advanced over `dt` with walls taken from the macro state, their **aggregated
//! boundary flux** is turned into the shared conductance of the coarse face
//! they sit behind, and the coarse lattice takes one implicit Euler step with
//! those conductances. Creation and retirement never touch the coarse state, so
//! the total heat is conserved across them; the only drift is the
//! conjugate-gradient residual, projected out by a uniform shift.
//!
//! # Why the flux goes through a conductance
//!
//! As in 2D, the coarse face conductance is
//!
//! ```text
//! T_face = harmonic(K_patch, K_neighbour) * h
//! K_patch = Q_side / (2 h (u_P - w_side))
//! ```
//!
//! where `Q_side` is the total flux the patch pushed through that side over the
//! step, `w_side` is the face value of the macro reconstruction and `h` is the
//! coarse cell width. The factor `h` is the 3D face aspect ratio: the area of a
//! face is `h^2` and the centre-to-face distance is `h / 2`, so the face
//! conductance is `K h`. The factor two in the denominator is the half cell: the
//! patch resolves the cell's own half of the face, the neighbour contributes the
//! other half, and their series combination is the two-point conductance
//! `harmonic(K_1, K_2) h`. `K_patch` is clamped to the block's
//! arithmetic/harmonic [`Bounds3`], the same honesty gate the steady zoom
//! applies.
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
//! The mechanism is the one ADR 0010 records for the 2D and steady zooms: a
//! Dirichlet patch is a different model, not a refinement of the periodic one,
//! so it must be measured rather than assumed better. The integration tests
//! report both a regime where a high-conductivity vein crossing the thermal
//! front beats the coarse law and the regime where a feature parallel to the
//! macro flux does not.
//!
//! ```no_run
//! use physis_scale::field3d::FineField3D;
//! use physis_scale::runtime3d::{Runtime3, RuntimeConfig3};
//!
//! let k = FineField3D::lognormal(16, 16, 16, 2.0, 1.0, 7).unwrap();
//! let u0 = vec![0.0; 16 * 16 * 16];
//! let mut runtime = Runtime3::new(k, u0, RuntimeConfig3::default()).unwrap();
//! let report = runtime.run(20).unwrap();
//! println!("energy drift {:.2e}, {} patch solves", report.energy_drift, report.patch_solves);
//! ```

use std::collections::BTreeMap;
use std::time::Instant;

use physis_space::{Cell3, Key3, Space3, SpaceError3};

use crate::cell::UpscaleError;
use crate::cell3d::upscale3d;
use crate::field3d::FineField3D;
use crate::grid3d::harmonic;
use crate::tensor3d::{Bounds3, Tensor3};
use crate::zoom3d::level_for3;

/// Tuning for the unsteady 3D zoom runtime.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuntimeConfig3 {
    /// Fine cells per coarse cell side; must be one `physis_space` 3D tile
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

impl Default for RuntimeConfig3 {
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

impl RuntimeConfig3 {
    /// The same runtime with patches disabled: the coarse-only baseline that
    /// the zoomed run is measured against.
    pub fn coarse_only3(ratio: usize) -> Self {
        Self {
            ratio,
            create_tol: f64::INFINITY,
            retire_tol: 0.0,
            ..Self::default()
        }
    }
}

/// Why the 3D runtime could not be built or stepped.
#[derive(Debug, Clone, PartialEq)]
pub enum RuntimeError3 {
    /// The fine field does not factor into `ratio^3` blocks.
    Shape {
        /// Fine field dimensions.
        fine: (usize, usize, usize),
        /// Fine cells per coarse cell.
        ratio: usize,
    },
    /// The runtime is posed on the unit cube only.
    NotCube((usize, usize, usize)),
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
    Space(SpaceError3),
    /// A linear solve did not reach its relative residual.
    NotConverged {
        /// Iterations performed.
        iterations: usize,
        /// Final relative residual.
        residual: f64,
    },
}

impl std::fmt::Display for RuntimeError3 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shape { fine, ratio } => write!(
                f,
                "fine field {fine:?} does not split into {ratio} x {ratio} x {ratio} blocks"
            ),
            Self::NotCube(fine) => write!(
                f,
                "fine field {fine:?} is not cubic; the runtime is posed on the unit cube"
            ),
            Self::UnsupportedRatio(ratio) => write!(
                f,
                "ratio {ratio} is not one physis-space 3D tile (8, 16, 32 or 64)"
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

impl std::error::Error for RuntimeError3 {}

/// Sides in the fixed order used by the runtime:
/// west, east, south, north, bottom, top.
const WEST: usize = 0;
const EAST: usize = 1;
const SOUTH: usize = 2;
const NORTH: usize = 3;
const BOTTOM: usize = 4;
const TOP: usize = 5;

/// Directions of the six sides, in the same order as the side constants.
const DIRECTIONS: [(usize, isize, isize, isize); 6] = [
    (WEST, -1, 0, 0),
    (EAST, 1, 0, 0),
    (SOUTH, 0, -1, 0),
    (NORTH, 0, 1, 0),
    (BOTTOM, 0, 0, -1),
    (TOP, 0, 0, 1),
];

/// Flat index of the coarse neighbour `(di, dj, dk)` from a flat coarse index,
/// if inside the lattice.
fn neighbour_index3(
    index: usize,
    di: isize,
    dj: isize,
    dk: isize,
    shape: (usize, usize, usize),
) -> Option<usize> {
    let (nx, ny, nz) = shape;
    let i = (index % nx) as isize + di;
    let j = ((index / nx) % ny) as isize + dj;
    let k = (index / (nx * ny)) as isize + dk;
    if i < 0 || j < 0 || k < 0 || i as usize >= nx || j as usize >= ny || k as usize >= nz {
        return None;
    }
    Some((k as usize * ny + j as usize) * nx + i as usize)
}

/// Axis of the flux through a side: `0` for x, `1` for y, `2` for z.
fn side_axis3(side: usize) -> usize {
    match side {
        WEST | EAST => 0,
        SOUTH | NORTH => 1,
        _ => 2,
    }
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

/// Mean of `values` weighted by `weights`: the temperature that carries the
/// heat of cells with different capacities.
fn weighted_mean(values: &[f64], weights: &[f64]) -> f64 {
    let heat: f64 = values.iter().zip(weights).map(|(v, w)| w * v).sum();
    heat / weights.iter().sum::<f64>()
}

/// A volumetric heat capacity field must be positive and match the sampling.
fn check_capacity(capacity: &[f64], required: usize) -> Result<(), RuntimeError3> {
    if capacity.len() != required {
        return Err(RuntimeError3::BadConfig(
            "the heat capacity must have one value per fine cell",
        ));
    }
    if capacity.iter().any(|c| !(c.is_finite() && *c > 0.0)) {
        return Err(RuntimeError3::BadConfig(
            "heat capacity values must be finite and positive",
        ));
    }
    Ok(())
}

/// A fine cubic patch on one `physis_space` 3D tile.
///
/// The patch owns the fine temperature field of the coarse cell it refines, its
/// own implicit operator over `dt`, and the six aggregated side fluxes each
/// step leaves behind.
#[derive(Debug, Clone)]
struct Patch3 {
    side: usize,
    level: u8,
    key: Key3,
    space: Space3,
    values: Vec<f64>,
    prev: Vec<f64>,
    diag_fixed: Vec<f64>,
    /// Volumetric heat capacity of every fine cell.
    capacity: Vec<f64>,
    faces: Vec<(usize, usize, f64)>,
    ties: [Vec<(usize, f64)>; 6],
    flux: [f64; 6],
    gradient: f64,
    solves: usize,
}

impl Patch3 {
    fn spawn(
        block: &FineField3D,
        ratio: usize,
        level: u8,
        interior: [bool; 6],
        capacity: Vec<f64>,
        initial: Vec<f64>,
        hf: f64,
    ) -> Result<Self, RuntimeError3> {
        let side = ratio;
        let k = block.values().to_vec();
        let mut space = Space3::new(level + 1).map_err(RuntimeError3::Space)?;
        let key = space
            .alloc(level, [0, 0, 0])
            .map_err(RuntimeError3::Space)?;
        let n = side * side * side;
        let at = |px: usize, py: usize, pz: usize| k[(pz * side + py) * side + px];
        let mut diag_fixed = vec![0.0; n];
        let mut faces = Vec::with_capacity(3 * n);
        for pz in 0..side {
            for py in 0..side {
                for px in 0..side {
                    let p = (pz * side + py) * side + px;
                    if px + 1 < side {
                        let t = harmonic(at(px, py, pz), at(px + 1, py, pz)) * hf;
                        diag_fixed[p] += t;
                        diag_fixed[p + 1] += t;
                        faces.push((p, p + 1, t));
                    }
                    if py + 1 < side {
                        let t = harmonic(at(px, py, pz), at(px, py + 1, pz)) * hf;
                        diag_fixed[p] += t;
                        diag_fixed[p + side] += t;
                        faces.push((p, p + side, t));
                    }
                    if pz + 1 < side {
                        let plane = side * side;
                        let t = harmonic(at(px, py, pz), at(px, py, pz + 1)) * hf;
                        diag_fixed[p] += t;
                        diag_fixed[p + plane] += t;
                        faces.push((p, p + plane, t));
                    }
                }
            }
        }
        let mut ties: [Vec<(usize, f64)>; 6] = std::array::from_fn(|_| Vec::new());
        let plane = side * side;
        for pz in 0..side {
            for py in 0..side {
                if interior[WEST] {
                    let p = (pz * side + py) * side;
                    let tie = 2.0 * at(0, py, pz) * hf;
                    diag_fixed[p] += tie;
                    ties[WEST].push((p, tie));
                }
                if interior[EAST] {
                    let p = (pz * side + py) * side + side - 1;
                    let tie = 2.0 * at(side - 1, py, pz) * hf;
                    diag_fixed[p] += tie;
                    ties[EAST].push((p, tie));
                }
            }
        }
        for pz in 0..side {
            for px in 0..side {
                if interior[SOUTH] {
                    let p = pz * plane + px;
                    let tie = 2.0 * at(px, 0, pz) * hf;
                    diag_fixed[p] += tie;
                    ties[SOUTH].push((p, tie));
                }
                if interior[NORTH] {
                    let p = pz * plane + (side - 1) * side + px;
                    let tie = 2.0 * at(px, side - 1, pz) * hf;
                    diag_fixed[p] += tie;
                    ties[NORTH].push((p, tie));
                }
            }
        }
        for py in 0..side {
            for px in 0..side {
                if interior[BOTTOM] {
                    let p = py * side + px;
                    let tie = 2.0 * at(px, py, 0) * hf;
                    diag_fixed[p] += tie;
                    ties[BOTTOM].push((p, tie));
                }
                if interior[TOP] {
                    let p = (side - 1) * plane + py * side + px;
                    let tie = 2.0 * at(px, py, side - 1) * hf;
                    diag_fixed[p] += tie;
                    ties[TOP].push((p, tie));
                }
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
            flux: [0.0; 6],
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
        walls: &[Option<f64>; 6],
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<(), RuntimeError3> {
        let side = self.side;
        let n = side * side * side;
        let mass = hf * hf * hf / dt;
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
        for (s, wall) in walls.iter().enumerate() {
            if let Some(wall) = wall {
                for &(flat, tie) in &self.ties[s] {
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
            return Err(RuntimeError3::NotConverged {
                iterations: outcome.iterations,
                residual: outcome.residual,
            });
        }
        self.solves += 1;
        self.values = values;
        for (s, wall) in walls.iter().enumerate() {
            self.flux[s] = match wall {
                Some(wall) => self.ties[s]
                    .iter()
                    .map(|&(flat, tie)| tie * (self.values[flat] - wall))
                    .sum(),
                None => 0.0,
            };
        }
        for pz in 0..side {
            for py in 0..side {
                for px in 0..side {
                    self.space.set(
                        Cell3::new(px as i64, py as i64, pz as i64),
                        self.values[(pz * side + py) * side + px],
                    );
                }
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
    fn internal_gradient(&self, walls: &[Option<f64>; 6]) -> f64 {
        let ratio = self.side as f64;
        let mut worst: f64 = 0.0;
        for &(a, b, _) in &self.faces {
            worst = worst.max((self.values[a] - self.values[b]).abs() * ratio);
        }
        for (s, wall) in walls.iter().enumerate() {
            if let Some(wall) = wall {
                for &(flat, _) in &self.ties[s] {
                    worst = worst.max(2.0 * ratio * (self.values[flat] - wall).abs());
                }
            }
        }
        worst
    }
}

/// A live 3D patch as seen from outside the runtime.
#[derive(Debug, Clone, PartialEq)]
pub struct PatchInfo3 {
    /// Coarse cell the patch refines.
    pub cell: (usize, usize, usize),
    /// Hierarchy level of the backing brick.
    pub level: u8,
    /// Brick key inside the patch's private space.
    pub key: Key3,
    /// Cells per patch side.
    pub side: usize,
    /// Internal gradient in macro cell widths, the retirement indicator.
    pub gradient: f64,
    /// Mean fine temperature, against the coarse cell's value.
    pub mean: f64,
    /// Aggregated outward flux of
    /// `[west, east, south, north, bottom, top]` over the last step.
    pub flux: [f64; 6],
}

/// Per-step record of the 3D runtime.
#[derive(Debug, Clone, PartialEq)]
pub struct StepReport3 {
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
    /// Total coarse energy `sum(C u) * h^3` after the step.
    pub energy: f64,
}

/// Outcome of a 3D run, including the cost accounting.
#[derive(Debug, Clone, PartialEq)]
pub struct RunReport3 {
    /// One record per step.
    pub steps: Vec<StepReport3>,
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

impl RunReport3 {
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

/// Coarse cubic lattice plus the patches currently refining it.
#[derive(Debug, Clone)]
pub struct Runtime3 {
    fine: FineField3D,
    fine_capacity: Vec<f64>,
    /// Mean volumetric heat capacity of every coarse block.
    capacity: Vec<f64>,
    ratio: usize,
    level: u8,
    coarse: (usize, usize, usize),
    h: f64,
    hf: f64,
    base: Vec<Tensor3>,
    bounds: Vec<Bounds3>,
    u: Vec<f64>,
    patches: BTreeMap<usize, Patch3>,
    cfg: RuntimeConfig3,
    step_index: usize,
    patch_solves: usize,
    patch_seconds: f64,
    coarse_seconds: f64,
    initial_energy: f64,
    max_drift: f64,
}

impl Runtime3 {
    /// Builds a runtime from the fine conductivity and the fine initial
    /// temperature. The coarse state starts as the block means, so the zoom
    /// and the coarse-only model start on the same data.
    pub fn new(
        k: FineField3D,
        initial: Vec<f64>,
        cfg: RuntimeConfig3,
    ) -> Result<Self, RuntimeError3> {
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
        k: FineField3D,
        capacity: Vec<f64>,
        initial: Vec<f64>,
        cfg: RuntimeConfig3,
    ) -> Result<Self, RuntimeError3> {
        if !(cfg.dt.is_finite() && cfg.dt > 0.0) {
            return Err(RuntimeError3::BadConfig("dt must be finite and positive"));
        }
        if !(cfg.cg_tolerance > 0.0 && cfg.picard_tol > 0.0) {
            return Err(RuntimeError3::BadConfig(
                "tolerances must be strictly positive",
            ));
        }
        if cfg.max_picard == 0 {
            return Err(RuntimeError3::BadConfig("max_picard must be at least one"));
        }
        // `f64::INFINITY` is used by `RuntimeConfig3::coarse_only3` to disable
        // patch creation, so reject only NaN and negative values here.
        if cfg.create_tol.is_nan() || cfg.create_tol < 0.0 {
            return Err(RuntimeError3::BadConfig(
                "create_tol must be non-negative and not NaN",
            ));
        }
        if !(cfg.retire_tol.is_finite() && cfg.retire_tol >= 0.0) {
            return Err(RuntimeError3::BadConfig(
                "retire_tol must be finite and non-negative",
            ));
        }
        if cfg.retire_tol >= cfg.create_tol {
            return Err(RuntimeError3::BadConfig(
                "retire_tol must sit below create_tol, or patches chatter",
            ));
        }
        let shape = (k.nx(), k.ny(), k.nz());
        if shape.0 != shape.1 || shape.1 != shape.2 {
            return Err(RuntimeError3::NotCube(shape));
        }
        let ratio = cfg.ratio;
        if ratio == 0 || !shape.0.is_multiple_of(ratio) {
            return Err(RuntimeError3::Shape { fine: shape, ratio });
        }
        let level = level_for3(ratio).ok_or(RuntimeError3::UnsupportedRatio(ratio))?;
        let required = shape.0 * shape.1 * shape.2;
        if initial.len() != required {
            return Err(RuntimeError3::InitialShape {
                supplied: initial.len(),
                required,
            });
        }
        if initial.iter().any(|v| !v.is_finite()) {
            return Err(RuntimeError3::BadConfig(
                "initial temperature values must be finite",
            ));
        }
        check_capacity(&capacity, required)?;
        let c = shape.0 / ratio;
        let coarse = (c, c, c);
        let mut base = Vec::with_capacity(c * c * c);
        let mut bounds = Vec::with_capacity(c * c * c);
        for ck in 0..c {
            for cj in 0..c {
                for ci in 0..c {
                    let block = k
                        .block(ci * ratio, cj * ratio, ck * ratio, ratio, ratio, ratio)
                        .ok_or(RuntimeError3::Shape { fine: shape, ratio })?;
                    base.push(upscale3d(&block).map_err(RuntimeError3::Upscale)?.tensor);
                    bounds.push(Bounds3::of(&block));
                }
            }
        }
        let u = block_temperatures3d(&initial, &capacity, shape, ratio);
        let block_capacity = block_means3d(&capacity, shape, ratio);
        let h = 1.0 / c as f64;
        let initial_energy = dot_zip(&block_capacity, &u) * h * h * h;
        Ok(Self {
            fine: k,
            fine_capacity: capacity,
            capacity: block_capacity,
            ratio,
            level,
            coarse,
            h,
            hf: 1.0 / shape.0 as f64,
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
    pub fn coarse_shape(&self) -> (usize, usize, usize) {
        self.coarse
    }

    /// Coarse time step.
    pub fn dt(&self) -> f64 {
        self.cfg.dt
    }

    /// Periodic effective tensors, the coarse-only law.
    pub fn effective_tensors(&self) -> &[Tensor3] {
        &self.base
    }

    /// Current coarse state, flat by `(k * ny + j) * nx + i`.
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

    /// Total energy `sum(C u) * h^3` of the coarse lattice.
    ///
    /// The patch is a flux law, not a second state: it refines the conductance
    /// of its cell's six faces and hands the aggregated boundary flux back
    /// through them. Creation and retirement therefore cannot move the total,
    /// and the only drift is the conjugate-gradient residual, which the tests
    /// measure.
    pub fn energy(&self) -> f64 {
        dot_zip(&self.capacity, &self.u) * self.h * self.h * self.h
    }

    /// Arithmetic and harmonic bounds of every coarse block.
    pub fn bounds(&self) -> &[Bounds3] {
        &self.bounds
    }

    /// Live patches, in cell order, with their retirement indicator and the
    /// side fluxes of the last step.
    pub fn patches(&self) -> Vec<PatchInfo3> {
        self.patches
            .iter()
            .map(|(&index, patch)| PatchInfo3 {
                cell: self.cell_of(index),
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
    pub fn patch_values(&self, cell: (usize, usize, usize)) -> Option<(usize, Vec<f64>)> {
        if cell.0 >= self.coarse.0 || cell.1 >= self.coarse.1 || cell.2 >= self.coarse.2 {
            return None;
        }
        let index = self.index_of(cell);
        self.patches
            .get(&index)
            .map(|patch| (patch.side, patch.values.clone()))
    }

    /// Takes one step: lifecycle, coupled patch solve, coarse implicit step.
    pub fn step(&mut self) -> Result<StepReport3, RuntimeError3> {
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
        Ok(StepReport3 {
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
    pub fn run(&mut self, steps: usize) -> Result<RunReport3, RuntimeError3> {
        let mut records = Vec::with_capacity(steps);
        for _ in 0..steps {
            records.push(self.step()?);
        }
        Ok(RunReport3 {
            steps: records,
            patch_solves: self.patch_solves,
            patch_seconds: self.patch_seconds,
            coarse_seconds: self.coarse_seconds,
            energy_drift: self.max_drift,
            final_state: self.u.clone(),
        })
    }

    fn cell_of(&self, index: usize) -> (usize, usize, usize) {
        let (nx, ny, _) = self.coarse;
        (index % nx, (index / nx) % ny, index / (nx * ny))
    }

    fn index_of(&self, cell: (usize, usize, usize)) -> usize {
        (cell.2 * self.coarse.1 + cell.1) * self.coarse.0 + cell.0
    }

    /// Retires patches that have flattened and spawns patches where the macro
    /// gradient fires.
    fn update_lifecycle(&mut self) -> Result<(usize, usize), RuntimeError3> {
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
        for (_, di, dj, dk) in DIRECTIONS {
            if let Some(q) = neighbour_index3(index, di, dj, dk, self.coarse) {
                worst = worst.max((u_p - self.u[q]).abs());
            }
        }
        worst
    }

    fn macro_gradient_vector(&self, index: usize) -> [f64; 3] {
        let (nx, ny, nz) = self.coarse;
        let i = index % nx;
        let j = (index / nx) % ny;
        let k = index / (nx * ny);
        let at = |ii: usize, jj: usize, kk: usize| self.u[(kk * ny + jj) * nx + ii];
        let x = if nx <= 1 {
            0.0
        } else if i == 0 {
            (at(1, j, k) - at(0, j, k)) / self.h
        } else if i + 1 == nx {
            (at(nx - 1, j, k) - at(nx - 2, j, k)) / self.h
        } else {
            (at(i + 1, j, k) - at(i - 1, j, k)) / (2.0 * self.h)
        };
        let y = if ny <= 1 {
            0.0
        } else if j == 0 {
            (at(i, 1, k) - at(i, 0, k)) / self.h
        } else if j + 1 == ny {
            (at(i, ny - 1, k) - at(i, ny - 2, k)) / self.h
        } else {
            (at(i, j + 1, k) - at(i, j - 1, k)) / (2.0 * self.h)
        };
        let z = if nz <= 1 {
            0.0
        } else if k == 0 {
            (at(i, j, 1) - at(i, j, 0)) / self.h
        } else if k + 1 == nz {
            (at(i, j, nz - 1) - at(i, j, nz - 2)) / self.h
        } else {
            (at(i, j, k + 1) - at(i, j, k - 1)) / (2.0 * self.h)
        };
        [x, y, z]
    }

    fn spawn_patch(&mut self, index: usize) -> Result<(), RuntimeError3> {
        let (ci, cj, ck) = self.cell_of(index);
        let ratio = self.ratio;
        let block = self.k_block(ci, cj, ck).ok_or(RuntimeError3::Shape {
            fine: (self.fine.nx(), self.fine.ny(), self.fine.nz()),
            ratio,
        })?;
        let mut interior = [false; 6];
        for (side, di, dj, dk) in DIRECTIONS {
            interior[side] = neighbour_index3(index, di, dj, dk, self.coarse).is_some();
        }
        let g = self.macro_gradient_vector(index);
        let width = ratio as f64 * self.hf;
        let value = self.u[index];
        let mut initial = Vec::with_capacity(ratio * ratio * ratio);
        for pz in 0..ratio {
            for py in 0..ratio {
                for px in 0..ratio {
                    let dx = (px as f64 + 0.5) * self.hf - 0.5 * width;
                    let dy = (py as f64 + 0.5) * self.hf - 0.5 * width;
                    let dz = (pz as f64 + 0.5) * self.hf - 0.5 * width;
                    initial.push(value + g[0] * dx + g[1] * dy + g[2] * dz);
                }
            }
        }
        let capacity = self.capacity_block(ci, cj, ck);
        let shift = value - weighted_mean(&initial, &capacity);
        for v in &mut initial {
            *v += shift;
        }
        let patch = Patch3::spawn(
            &block, ratio, self.level, interior, capacity, initial, self.hf,
        )?;
        self.patches.insert(index, patch);
        Ok(())
    }

    fn capacity_block(&self, ci: usize, cj: usize, ck: usize) -> Vec<f64> {
        let (nx, ny, ratio) = (self.fine.nx(), self.fine.ny(), self.ratio);
        let mut out = Vec::with_capacity(ratio * ratio * ratio);
        for k in ck * ratio..(ck + 1) * ratio {
            for j in cj * ratio..(cj + 1) * ratio {
                let row = (k * ny + j) * nx + ci * ratio;
                out.extend_from_slice(&self.fine_capacity[row..row + ratio]);
            }
        }
        out
    }

    fn k_block(&self, ci: usize, cj: usize, ck: usize) -> Option<FineField3D> {
        self.fine.block(
            ci * self.ratio,
            cj * self.ratio,
            ck * self.ratio,
            self.ratio,
            self.ratio,
            self.ratio,
        )
    }

    /// Advances every patch over the step with walls from `u` and returns the
    /// per-face conductivity overrides the coarse operator must use.
    fn advance_patches(
        &mut self,
        u: &[f64],
    ) -> Result<BTreeMap<usize, [Option<f64>; 6]>, RuntimeError3> {
        let start = Instant::now();
        let solves_before: usize = self.patches.values().map(|p| p.solves).sum();
        let mut overrides: BTreeMap<usize, [Option<f64>; 6]> = BTreeMap::new();
        for (&index, patch) in &mut self.patches {
            let u_p = u[index];
            let mut walls: [Option<f64>; 6] = [None; 6];
            for (side, di, dj, dk) in DIRECTIONS {
                if let Some(q) = neighbour_index3(index, di, dj, dk, self.coarse) {
                    walls[side] = Some(0.5 * (u_p + u[q]));
                }
            }
            patch.advance(
                self.cfg.dt,
                self.hf,
                &walls,
                self.cfg.cg_tolerance,
                40 * patch.side * patch.side * patch.side + 200,
            )?;
            let bounds = self.bounds[index];
            let mut k_side = [None; 6];
            for side in 0..6 {
                let Some(wall) = walls[side] else { continue };
                let delta = u_p - wall;
                let scale = u_p.abs().max(wall.abs()).max(f64::MIN_POSITIVE);
                let k_eff = if delta.abs() > 1e-12 * scale {
                    patch.flux[side] / (2.0 * self.h * delta)
                } else {
                    self.base[index][side_axis3(side)][side_axis3(side)]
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
        overrides: &BTreeMap<usize, [Option<f64>; 6]>,
    ) -> Result<Vec<f64>, RuntimeError3> {
        let start = Instant::now();
        let (nx, ny, nz) = self.coarse;
        let n = nx * ny * nz;
        let mass = self.h * self.h * self.h / self.cfg.dt;
        let mut diag: Vec<f64> = self.capacity.iter().map(|c| mass * c).collect();
        let mut faces: Vec<(usize, usize, f64)> = Vec::with_capacity(3 * n);
        let conduct = |index: usize, side: usize| -> f64 {
            match overrides.get(&index).and_then(|sides| sides[side]) {
                Some(value) => value,
                None => self.base[index][side_axis3(side)][side_axis3(side)],
            }
        };
        let plane = nx * ny;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let p = (k * ny + j) * nx + i;
                    let mut push = |q: usize, from: usize, to: usize| {
                        let t = harmonic(conduct(p, from), conduct(q, to)) * self.h;
                        diag[p] += t;
                        diag[q] += t;
                        faces.push((p, q, t));
                    };
                    if i + 1 < nx {
                        push(p + 1, EAST, WEST);
                    }
                    if j + 1 < ny {
                        push(p + nx, NORTH, SOUTH);
                    }
                    if k + 1 < nz {
                        push(p + plane, TOP, BOTTOM);
                    }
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
            return Err(RuntimeError3::NotConverged {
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

/// Fully fine 3D reference: implicit Euler on the fine sampling with the same
/// two-point scheme and the same `dt`.
#[derive(Debug, Clone, PartialEq)]
pub struct FineRun3 {
    /// Final fine temperature, flat by `(k * ny + j) * nx + i`.
    pub values: Vec<f64>,
    /// Fine solves performed (one per step).
    pub solves: usize,
    /// Wall clock spent in fine solves.
    pub seconds: f64,
}

/// Advances the fully fine 3D problem `steps` implicit Euler steps.
pub fn fine_reference3d(
    k: &FineField3D,
    initial: &[f64],
    dt: f64,
    steps: usize,
    tolerance: f64,
) -> Result<FineRun3, RuntimeError3> {
    let capacity = vec![1.0; k.values().len()];
    fine_reference3d_with_capacity(k, &capacity, initial, dt, steps, tolerance)
}

/// [`fine_reference3d`] for `C du/dt = div(k grad u)` with a volumetric heat capacity
/// `C` per fine cell.
pub fn fine_reference3d_with_capacity(
    k: &FineField3D,
    capacity: &[f64],
    initial: &[f64],
    dt: f64,
    steps: usize,
    tolerance: f64,
) -> Result<FineRun3, RuntimeError3> {
    let (nx, ny, nz) = (k.nx(), k.ny(), k.nz());
    let required = nx * ny * nz;
    if initial.len() != required {
        return Err(RuntimeError3::InitialShape {
            supplied: initial.len(),
            required,
        });
    }
    check_capacity(capacity, required)?;
    let hf = 1.0 / nx as f64;
    let mass: Vec<f64> = capacity.iter().map(|c| c * hf * hf * hf / dt).collect();
    let mut diag = mass.clone();
    let mut faces: Vec<(usize, usize, f64)> = Vec::with_capacity(3 * required);
    let plane = nx * ny;
    for kk in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let p = (kk * ny + j) * nx + i;
                if i + 1 < nx {
                    let t = harmonic(k.values()[p], k.values()[p + 1]) * hf;
                    diag[p] += t;
                    diag[p + 1] += t;
                    faces.push((p, p + 1, t));
                }
                if j + 1 < ny {
                    let t = harmonic(k.values()[p], k.values()[p + nx]) * hf;
                    diag[p] += t;
                    diag[p + nx] += t;
                    faces.push((p, p + nx, t));
                }
                if kk + 1 < nz {
                    let t = harmonic(k.values()[p], k.values()[p + plane]) * hf;
                    diag[p] += t;
                    diag[p + plane] += t;
                    faces.push((p, p + plane, t));
                }
            }
        }
    }
    let start = Instant::now();
    let mut values = initial.to_vec();
    for _ in 0..steps {
        let b: Vec<f64> = values.iter().zip(&mass).map(|(v, m)| m * v).collect();
        let apply = |x: &[f64], y: &mut [f64]| {
            for p in 0..required {
                y[p] = diag[p] * x[p];
            }
            for &(a, bb, t) in &faces {
                y[a] -= t * x[bb];
                y[bb] -= t * x[a];
            }
        };
        let (solved, outcome) = conjugate_gradient(
            required,
            apply,
            &diag,
            &b,
            &values,
            tolerance,
            40 * required + 200,
        );
        if !outcome.converged {
            return Err(RuntimeError3::NotConverged {
                iterations: outcome.iterations,
                residual: outcome.residual,
            });
        }
        values = solved;
    }
    Ok(FineRun3 {
        values,
        solves: steps,
        seconds: start.elapsed().as_secs_f64(),
    })
}

/// Block means of a 3D fine sampling: the coarse-only initial condition.
pub fn block_means3d(fine: &[f64], shape: (usize, usize, usize), ratio: usize) -> Vec<f64> {
    let (nx, ny, nz) = shape;
    let (cnx, cny, cnz) = (nx / ratio, ny / ratio, nz / ratio);
    let mut out = Vec::with_capacity(cnx * cny * cnz);
    let n = (ratio * ratio * ratio) as f64;
    for ck in 0..cnz {
        for cj in 0..cny {
            for ci in 0..cnx {
                let mut sum = 0.0;
                for k in ck * ratio..(ck + 1) * ratio {
                    for j in cj * ratio..(cj + 1) * ratio {
                        for i in ci * ratio..(ci + 1) * ratio {
                            sum += fine[(k * ny + j) * nx + i];
                        }
                    }
                }
                out.push(sum / n);
            }
        }
    }
    out
}

/// Block temperatures of a fine sampling: the heat of each block over its
/// capacity. Equal to [`block_means3d`] when the capacity is uniform.
pub fn block_temperatures3d(
    fine: &[f64],
    capacity: &[f64],
    shape: (usize, usize, usize),
    ratio: usize,
) -> Vec<f64> {
    let heat: Vec<f64> = fine.iter().zip(capacity).map(|(u, c)| c * u).collect();
    block_means3d(&heat, shape, ratio)
        .iter()
        .zip(block_means3d(capacity, shape, ratio))
        .map(|(heat, capacity)| heat / capacity)
        .collect()
}

/// Relative L2 error of a coarse 3D state against a fine reference, using the
/// reference's block means.
pub fn relative_l2_3d(
    coarse: &[f64],
    reference: &[f64],
    fine_shape: (usize, usize, usize),
    ratio: usize,
) -> f64 {
    relative_error(coarse, &block_means3d(reference, fine_shape, ratio))
}

/// [`relative_l2_3d`] against the block temperatures of a reference whose cells have
/// different heat capacities.
pub fn relative_l2_3d_with_capacity(
    coarse: &[f64],
    reference: &[f64],
    capacity: &[f64],
    fine_shape: (usize, usize, usize),
    ratio: usize,
) -> f64 {
    let means = block_temperatures3d(reference, capacity, fine_shape, ratio);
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
    fn neighbour_index3_respects_the_grid() {
        let shape = (4usize, 3usize, 2usize);
        assert_eq!(neighbour_index3(0, 1, 0, 0, shape), Some(1));
        assert_eq!(neighbour_index3(0, -1, 0, 0, shape), None);
        assert_eq!(neighbour_index3(0, 0, 1, 0, shape), Some(4));
        assert_eq!(neighbour_index3(0, 0, 0, 1, shape), Some(12));
        assert_eq!(neighbour_index3(23, 0, 0, 1, shape), None);
        assert_eq!(neighbour_index3(9, 0, -1, 0, shape), Some(5));
    }

    #[test]
    fn block_means3d_are_exact_for_a_linear_field() {
        let ratio = 4;
        let n = 8;
        let values: Vec<f64> = (0..n * n * n)
            .map(|p| {
                let i = (p % n) as f64;
                let j = ((p / n) % n) as f64;
                let k = (p / (n * n)) as f64;
                i + 2.0 * j + 3.0 * k
            })
            .collect();
        let means = block_means3d(&values, (n, n, n), ratio);
        assert_eq!(means.len(), 8);
        for ck in 0..2 {
            for cj in 0..2 {
                for ci in 0..2 {
                    let cx = (ci * ratio) as f64 + (ratio as f64 - 1.0) / 2.0;
                    let cy = (cj * ratio) as f64 + (ratio as f64 - 1.0) / 2.0;
                    let cz = (ck * ratio) as f64 + (ratio as f64 - 1.0) / 2.0;
                    let expected = cx + 2.0 * cy + 3.0 * cz;
                    let index = (ck * 2 + cj) * 2 + ci;
                    assert!((means[index] - expected).abs() < 1e-12);
                }
            }
        }
    }
}

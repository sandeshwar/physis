//! Adaptive refinement inside the solver: split and merge bricks where a
//! per-brick indicator asks for it, keeping the total exact through the
//! coarse–fine flux register of [`physis_space::refine::Patch`].
//!
//! The tiled solver runs one fixed brick decomposition for the whole run.
//! This module closes that gap: [`AmrDomain`] owns a sparse
//! [`Patch`](physis_space::refine::Patch) hierarchy and, at the start of every
//! interval, splits the bricks whose indicator exceeds a threshold and merges
//! groups of four children whose indicator has fallen below a lower threshold.
//! Splitting and merging themselves use `Patch`, so the conservation machinery
//! is the tested one: the fine side of a coarse–fine face applies its flux at
//! once, the coarse side lands its share through the register on the next
//! coarse step, and pending register mass is moved onto the surviving cells
//! when a brick is split or merged.
//!
//! # Indicators
//!
//! Two per-brick measures can trigger adaptation:
//!
//! - [`Indicator::Gradient`] is the largest physical gradient in the brick,
//!   in value per base cell ([`Patch::gradients`]). It is cheap and follows a
//!   moving front directly.
//! - [`Indicator::FluxResidual`] evaluates the actual
//!   [`AdvectionDiffusion`] flux stencil on the brick's own cells at the
//!   brick's own resolution and takes the largest flux divergence. A resolved
//!   solution has a small residual; an unresolved front has a large one.
//!
//! # Where refinement helps, and where it does not
//!
//! In the tests this driver is measured on a front that crosses the domain
//! (`tests/amr_front.rs`): refined bricks track the front, the unrefined run
//! smears it at the base cell size, and the refined error against a uniformly
//! fine solve is plainly lower.
//!
//! That is the regime where adaptive refinement wins — a *solution* feature
//! narrower than a brick whose location moves through the domain. It does not
//! beat a uniformly fine solve for fine detail that lives in the *coefficients*
//! rather than the solution, for the same reason the steady upscaling work
//! found (ADR 0010 and `physis_scale::runtime`): when a high-conductivity vein
//! or a low-conductivity barrier is represented to the coarse solver by a
//! single upscaled coefficient, refining the solution around it cannot recover
//! the within-brick flux. Where the fine structure is parallel to the macro
//! flux, or the periodic tensor already carries the within-block path, the
//! coarse law is already accurate and a local refinement is a wash or slightly
//! worse. Refinement pays off when the fine structure crosses the solution
//! front; it is not a general substitute for resolving the medium.
//!
//! With local thermal fields each cell stores temperature, and the conserved
//! quantity is heat. Unweighted temperature integrals can vary when cells
//! have different capacities.
//!
//! # Example
//!
//! ```
//! use physis_discir::amr::{AmrConfig, AmrDomain, compare_front};
//!
//! let cfg = AmrConfig::default();
//! let front = |x: f64, y: f64| {
//!     let ramp = 0.5 * (1.0 + ((x - 16.0) / 1.2).tanh());
//!     ramp * (-((y - 8.0) / 3.0).powi(2)).exp()
//! };
//! let mut domain = AmrDomain::adaptive(cfg, front).unwrap();
//! let report = domain.run(60);
//! assert_eq!(report.register_residual, 0.0);
//!
//! // Against a uniformly fine reference at the same time, refinement beats
//! // a run that never changed resolution.
//! let comparison = compare_front(&cfg, 60, front).unwrap();
//! assert!(comparison.l1_adaptive < comparison.l1_unrefined);
//! assert!(comparison.adaptive.mass_drift_relative() < 1e-12);
//! ```

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::time::{Duration, Instant};

use physis_space::Key;
use physis_space::refine::thermal::{ThermalGrid, Transport};
use physis_space::refine::{BRICK_SIDE, Flow, Patch, RefineError, cell_size};

use crate::field::{FaceVector2D, Scalar2D};
use crate::flux::{AdvectionDiffusion, AdvectionScheme, face_fluxes};
use crate::grid::{Bounds, Grid2D, Location};

/// Which per-brick measure drives split and merge decisions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Indicator {
    /// Largest value difference per base cell inside the brick.
    #[default]
    Gradient,
    /// Largest flux divergence of the [`AdvectionDiffusion`] model inside the
    /// brick, evaluated at the brick's own resolution.
    FluxResidual,
}

/// Tuning for the adaptive run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmrConfig {
    /// Base (level-0) bricks covering the domain.
    pub bricks: [u32; 2],
    /// Finest level the driver may split to.
    pub max_level: u8,
    /// Advection velocity in base cells per unit time.
    pub velocity: [f64; 2],
    /// Diffusivity in base cells² per unit time, used for transport and the flux-residual indicator.
    pub diffusivity: f64,
    /// Coarse interval; levels subcycle by `2^l` with extra cycles for diffusion stability.
    pub dt: f64,
    /// Split a brick whose indicator exceeds this.
    pub refine_threshold: f64,
    /// Merge four children whose peak indicator stays below this.
    pub merge_threshold: f64,
    /// Which indicator drives adaptation.
    pub indicator: Indicator,
    /// Constant volumetric capacity used for the reported energy total.
    pub capacity: f64,
}

impl Default for AmrConfig {
    fn default() -> Self {
        Self {
            bricks: [8, 2],
            max_level: 1,
            velocity: [0.6, 0.0],
            diffusivity: 0.0,
            dt: 1.0,
            refine_threshold: 0.06,
            merge_threshold: 0.02,
            indicator: Indicator::Gradient,
            capacity: 1.0,
        }
    }
}

/// An adaptive patch and its conservation ledger for one run.
#[derive(Clone, Debug)]
pub struct AmrDomain {
    patch: Patch,
    config: AmrConfig,
    refining: bool,
    thermal: Option<ThermalGrid<2>>,
}

impl AmrDomain {
    /// A domain starting at level 0 that refines and coarsens as it runs.
    pub fn adaptive(
        config: AmrConfig,
        initial: impl Fn(f64, f64) -> f64,
    ) -> Result<Self, RefineError> {
        let patch = Patch::uniform(config.max_level, 0, config.bricks, initial)?;
        Ok(Self {
            patch,
            config,
            refining: true,
            thermal: None,
        })
    }

    /// A fixed-resolution domain at `level`; it never changes resolution.
    pub fn uniform(
        config: AmrConfig,
        level: u8,
        initial: impl Fn(f64, f64) -> f64,
    ) -> Result<Self, RefineError> {
        let patch = Patch::uniform(config.max_level.max(level), level, config.bricks, initial)?;
        Ok(Self {
            patch,
            config,
            refining: false,
            thermal: None,
        })
    }

    /// Attach cell-centred physical coefficients from the base grid. Children
    /// inherit the base material. The uniform capacity and diffusivity in the
    /// configuration no longer control the transport or energy ledger.
    pub fn with_thermal_fields(
        mut self,
        diffusivity: &Scalar2D,
        capacity: &Scalar2D,
    ) -> Result<Self, String> {
        let grid = diffusivity.grid();
        let dimensions = [grid.nx(), grid.ny()];
        if diffusivity.location() != Location::Cell
            || capacity.location() != Location::Cell
            || !capacity.on_grid(grid)
            || dimensions != self.patch.base_extent().map(|v| v as usize)
            || (grid.dy() - grid.dx()).abs() > 1e-12 * grid.dx()
        {
            return Err(
                "AMR thermal fields must share the isotropic base grid at cell centres".into(),
            );
        }
        self.thermal = Some(ThermalGrid::new(dimensions, grid.dx(), |[i, j]| {
            (
                diffusivity.value(i as isize, j as isize),
                capacity.value(i as isize, j as isize),
            )
        })?);
        Ok(self)
    }

    pub fn patch(&self) -> &Patch {
        &self.patch
    }

    pub fn config(&self) -> &AmrConfig {
        &self.config
    }

    pub fn is_refining(&self) -> bool {
        self.refining
    }

    /// Unweighted volume integral of the scalar.
    pub fn mass(&self) -> f64 {
        self.patch.mass()
    }

    /// Capacity-weighted volume integral in physical units for thermal fields.
    pub fn energy(&self) -> f64 {
        let Some(fields) = &self.thermal else {
            return self.config.capacity * self.patch.mass();
        };
        let mut sum = crate::KahanSum::new();
        for (key, brick) in self.patch.bricks() {
            let level = key.level();
            let volume = fields.volume(level);
            let origin = key.tile().map(|v| i64::from(v) * BRICK_SIDE as i64);
            for (mut offset, &temperature) in brick.values().iter().enumerate() {
                let cell = origin.map(|base| {
                    let global = base + (offset % BRICK_SIDE) as i64;
                    offset /= BRICK_SIDE;
                    global
                });
                sum.add(fields.at(level, cell).capacity * temperature * volume);
            }
        }
        sum.value()
    }

    /// Number of cells at each level, indexed by level.
    pub fn cells_per_level(&self) -> Vec<usize> {
        let mut counts = vec![0usize; usize::from(self.config.max_level) + 1];
        for (key, _) in self.patch.bricks() {
            let level = usize::from(key.level());
            if counts.len() <= level {
                counts.resize(level + 1, 0);
            }
            counts[level] += BRICK_SIDE * BRICK_SIDE;
        }
        counts
    }

    /// Per-brick indicator values for the next adaptation decision.
    pub fn indicators(&self) -> BTreeMap<Key, f64> {
        match self.config.indicator {
            Indicator::Gradient => self.patch.gradients(),
            Indicator::FluxResidual => {
                flux_residuals(&self.patch, &self.config, self.thermal.as_ref())
            }
        }
    }

    /// Splits bricks above `refine_threshold` and merges children below
    /// `merge_threshold`, with hysteresis between the two.
    pub fn adapt(&mut self) {
        if !self.refining {
            return;
        }
        let config = self.config;
        let first = self.indicators();
        let mut groups: BTreeMap<Key, (usize, f64)> = BTreeMap::new();
        for (key, indicator) in &first {
            if let Some(parent) = Patch::parent_of(*key) {
                let entry = groups.entry(parent).or_insert((0, 0.0));
                entry.0 += 1;
                entry.1 = entry.1.max(*indicator);
            }
        }
        let mut merged: BTreeSet<Key> = BTreeSet::new();
        for (parent, (count, peak)) in groups {
            if count == 4
                && peak < config.merge_threshold
                && self.patch.has_children(parent)
                && self.patch.merge(parent).is_ok()
            {
                merged.insert(parent);
            }
        }
        let second = if merged.is_empty() {
            first
        } else {
            self.indicators()
        };
        for (key, indicator) in second {
            if indicator > config.refine_threshold
                && key.level() < config.max_level
                && !merged.contains(&key)
                && self.patch.can_split(key)
            {
                let _ = self.patch.split(key);
            }
        }
    }

    /// Advances the patch by one coarse interval.
    pub fn advance(&mut self) {
        self.advance_interval();
        if self.thermal.is_some() {
            // A caller may read the temperature field or regrid immediately.
            self.patch.flush_registers();
        }
    }

    fn advance_interval(&mut self) -> f64 {
        let flow = Flow::new(self.config.velocity);
        let transport = match &self.thermal {
            Some(fields) => Transport::Thermal(fields),
            None => Transport::Uniform(self.config.diffusivity),
        };
        self.patch
            .advance_transport(&flow, self.config.dt, transport)
    }

    /// Runs `intervals` coarse intervals and measures the outcome.
    pub fn run(&mut self, intervals: u32) -> AmrRunReport {
        self.run_intervals(intervals, |domain| Ok(domain.advance_interval()))
            .expect("the CPU brick advance cannot fail")
    }

    /// Runs `intervals` coarse intervals, delegating the brick stepping of
    /// each interval to `advance` while keeping every split and merge on the
    /// host.
    ///
    /// `advance` receives the patch, the coarse interval length and the
    /// advection velocity (in base cells per unit time). It is called once per
    /// interval after `adapt`, and must leave the updated brick values
    /// and the pending coarse–fine register in the patch.
    ///
    /// External steppers must use the configured materials and closed boundaries.
    ///
    /// # Errors
    ///
    /// Returns whatever error `advance` reports.
    pub fn run_with<F>(&mut self, intervals: u32, mut advance: F) -> Result<AmrRunReport, String>
    where
        F: FnMut(&mut Patch, f64, [f64; 2]) -> Result<(), String>,
    {
        self.run_intervals(intervals, |domain| {
            advance(&mut domain.patch, domain.config.dt, domain.config.velocity)?;
            domain.patch.observe_pending();
            Ok(0.)
        })
    }

    fn run_intervals(
        &mut self,
        intervals: u32,
        mut advance: impl FnMut(&mut Self) -> Result<f64, String>,
    ) -> Result<AmrRunReport, String> {
        let clock = Instant::now();
        self.patch.flush_registers();
        let mut boundary_heat = crate::KahanSum::new();
        let mass_start = self.mass();
        let energy_start = self.energy();
        let before = self.patch.stats();
        for interval in 0..intervals {
            if interval != 0 && self.thermal.is_some() {
                self.patch.flush_registers();
            }
            if self.refining {
                self.adapt();
            }
            boundary_heat.add(advance(self)?);
        }
        let in_flight = self.patch.pending_net();
        let closed = self.patch.flush_registers();
        let residual = self.patch.pending_mass();
        let after = self.patch.stats();
        let mass_end = self.mass();
        let energy_end = self.energy();
        Ok(AmrRunReport {
            intervals,
            dt: self.config.dt,
            bricks: self.patch.bricks_len(),
            splits: after.splits - before.splits,
            merges: after.merges - before.merges,
            split_reflux: after.split_reflux - before.split_reflux,
            merge_reflux: after.merge_reflux - before.merge_reflux,
            register_traffic: after.register_traffic - before.register_traffic,
            peak_pending: after.peak_pending,
            register_in_flight: in_flight,
            register_closed: closed,
            register_residual: residual,
            mass_start,
            mass_end,
            energy_start,
            energy_end,
            boundary_heat: boundary_heat.value(),
            cells_per_level: self.cells_per_level(),
            elapsed: clock.elapsed(),
        })
    }

    /// Mean absolute difference against `reference` on the base cell grid.
    pub fn l1_error(&self, reference: &Patch) -> f64 {
        l1_error(reference, &self.patch)
    }

    /// Largest absolute difference against `reference` on the base cell grid.
    pub fn linf_error(&self, reference: &Patch) -> f64 {
        linf_error(reference, &self.patch)
    }
}

/// A run's conservation and adaptation ledger.
#[derive(Clone, Debug)]
pub struct AmrRunReport {
    pub intervals: u32,
    pub dt: f64,
    /// Bricks in the final layout.
    pub bricks: usize,
    /// Bricks split into four children.
    pub splits: u64,
    /// Groups of four children merged back into a parent.
    pub merges: u64,
    /// Mass moved from coarse registers into children at splits.
    pub split_reflux: f64,
    /// Mass moved from child registers into parents at merges.
    pub merge_reflux: f64,
    /// Cumulative absolute mass routed through the coarse–fine register.
    pub register_traffic: f64,
    /// Largest absolute pending register mass seen at an interval boundary.
    pub peak_pending: f64,
    /// Signed register mass in flight when the run ended.
    pub register_in_flight: f64,
    /// Absolute register mass the closing flush applied.
    pub register_closed: f64,
    /// Absolute register mass left after the closing flush.
    pub register_residual: f64,
    pub mass_start: f64,
    pub mass_end: f64,
    pub energy_start: f64,
    pub energy_end: f64,
    /// Net heat entering through the outer boundary, in joules.
    pub boundary_heat: f64,
    /// Cells at each level, indexed by level.
    pub cells_per_level: Vec<usize>,
    pub elapsed: Duration,
}

impl AmrRunReport {
    /// Absolute change in the scalar's volume integral.
    pub fn mass_drift(&self) -> f64 {
        self.mass_end - self.mass_start
    }

    /// [`Self::mass_drift`] relative to the initial total.
    pub fn mass_drift_relative(&self) -> f64 {
        relative(self.mass_drift(), self.mass_start)
    }

    /// Signed heat balance after accounting for boundary transport.
    pub fn energy_drift(&self) -> f64 {
        self.energy_end - self.energy_start - self.boundary_heat
    }

    /// [`Self::energy_drift`] relative to the initial total.
    pub fn energy_drift_relative(&self) -> f64 {
        relative(self.energy_drift(), self.energy_start)
    }

    /// Register mass still unapplied after the closing flush, relative to the
    /// conserved total.
    pub fn register_residual_relative(&self) -> f64 {
        relative(self.register_residual, self.mass_start)
    }
}

impl fmt::Display for AmrRunReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "amr run: {} bricks, {} intervals, dt {:.3e}, splits {}, merges {}",
            self.bricks, self.intervals, self.dt, self.splits, self.merges
        )?;
        writeln!(
            f,
            "  mass   start {:>16.9e}  end {:>16.9e}  drift {:>10.3e} (rel {:>9.2e})",
            self.mass_start,
            self.mass_end,
            self.mass_drift(),
            self.mass_drift_relative()
        )?;
        writeln!(
            f,
            "  energy start {:>16.9e}  end {:>16.9e}  drift {:>10.3e} (rel {:>9.2e})",
            self.energy_start,
            self.energy_end,
            self.energy_drift(),
            self.energy_drift_relative()
        )?;
        writeln!(
            f,
            "  register traffic {:.3e}, peak pending {:.3e}, in flight {:.3e}, residual {:.3e}",
            self.register_traffic,
            self.peak_pending,
            self.register_in_flight,
            self.register_residual
        )?;
        write!(
            f,
            "  cells per level {:?}, wall clock {:.3} ms",
            self.cells_per_level,
            self.elapsed.as_secs_f64() * 1e3
        )
    }
}

/// The refined run compared with an unrefined run against a uniformly fine
/// reference at the same time.
#[derive(Clone, Debug)]
pub struct FrontComparison {
    pub adaptive: AmrRunReport,
    pub unrefined: AmrRunReport,
    /// L1 error of the adaptive run against the uniformly fine reference.
    pub l1_adaptive: f64,
    /// L1 error of the unrefined run against the uniformly fine reference.
    pub l1_unrefined: f64,
    /// L∞ error of the adaptive run.
    pub linf_adaptive: f64,
    /// L∞ error of the unrefined run.
    pub linf_unrefined: f64,
}

impl FrontComparison {
    /// Whether the adaptive run is closer to the fine reference in L1.
    pub fn refinement_helps(&self) -> bool {
        self.l1_adaptive < self.l1_unrefined
    }

    /// Ratio of unrefined to refined L1 error (> 1 means refinement helps).
    pub fn l1_gain(&self) -> f64 {
        if self.l1_adaptive == 0.0 {
            f64::INFINITY
        } else {
            self.l1_unrefined / self.l1_adaptive
        }
    }
}

impl fmt::Display for FrontComparison {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "refined {} | unrefined {}\n  error vs uniform fine: adaptive L1 {:.6e} (Linf {:.3e}), unrefined L1 {:.6e} (Linf {:.3e}), gain {:.2}x",
            self.adaptive,
            self.unrefined,
            self.l1_adaptive,
            self.linf_adaptive,
            self.l1_unrefined,
            self.linf_unrefined,
            self.l1_gain()
        )
    }
}

/// Runs the adaptive, unrefined and uniformly fine patches to the same time
/// and reports both errors against the fine reference.
pub fn compare_front(
    config: &AmrConfig,
    intervals: u32,
    initial: impl Fn(f64, f64) -> f64,
) -> Result<FrontComparison, RefineError> {
    let mut adaptive = AmrDomain::adaptive(*config, &initial)?;
    let mut unrefined = AmrDomain::uniform(*config, 0, &initial)?;
    let mut reference = AmrDomain::uniform(*config, config.max_level, &initial)?;
    let adaptive_report = adaptive.run(intervals);
    let unrefined_report = unrefined.run(intervals);
    let _ = reference.run(intervals);
    Ok(FrontComparison {
        l1_adaptive: adaptive.l1_error(reference.patch()),
        l1_unrefined: unrefined.l1_error(reference.patch()),
        linf_adaptive: adaptive.linf_error(reference.patch()),
        linf_unrefined: unrefined.linf_error(reference.patch()),
        adaptive: adaptive_report,
        unrefined: unrefined_report,
    })
}

/// Mean absolute difference between two patches on the base cell grid.
pub fn l1_error(reference: &Patch, other: &Patch) -> f64 {
    let cells = reference.base_extent();
    let expected = reference.restrict(0, cells);
    let actual = other.restrict(0, cells);
    let n = expected.len();
    if n == 0 {
        return 0.0;
    }
    expected
        .iter()
        .zip(&actual)
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>()
        / n as f64
}

/// Largest absolute difference between two patches on the base cell grid.
pub fn linf_error(reference: &Patch, other: &Patch) -> f64 {
    let cells = reference.base_extent();
    let expected = reference.restrict(0, cells);
    let actual = other.restrict(0, cells);
    expected
        .iter()
        .zip(&actual)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

fn relative(drift: f64, initial: f64) -> f64 {
    let scale = initial.abs().max(f64::MIN_POSITIVE);
    drift.abs() / scale
}

/// Largest flux divergence of the `AdvectionDiffusion` model in each brick.
fn flux_residuals(
    patch: &Patch,
    config: &AmrConfig,
    thermal: Option<&ThermalGrid<2>>,
) -> BTreeMap<Key, f64> {
    let side = BRICK_SIDE;
    let padded = side + 2;
    let extent = patch.base_extent();
    if extent[0] <= 0 || extent[1] <= 0 {
        return BTreeMap::new();
    }
    let view = CellView::of(patch);
    let mut out = BTreeMap::new();
    for (key, _) in patch.bricks() {
        let level = key.level();
        let h = cell_size(level);
        // The brick halo is inside the padded grid. Extend boundary cells
        // there for Neumann walls, sampling neighbours at internal faces.
        let last = extent.map(|n| (n << level) - 1);
        let tile = key.tile();
        let base_x = i64::from(tile[0]) * side as i64;
        let base_y = i64::from(tile[1]) * side as i64;
        let x0 = (base_x - 1) as f64 * h;
        let y0 = (base_y - 1) as f64 * h;
        let Ok(grid) = Grid2D::new(
            x0,
            y0,
            x0 + padded as f64 * h,
            y0 + padded as f64 * h,
            padded,
            padded,
        ) else {
            continue;
        };
        let mut state = Scalar2D::cell(grid.clone());
        let mut diffusivity = Scalar2D::constant(grid.clone(), Location::Cell, config.diffusivity);
        let mut capacity = Scalar2D::constant(grid.clone(), Location::Cell, config.capacity);
        for py in 0..padded {
            for px in 0..padded {
                let cell = [
                    (base_x + px as i64 - 1).clamp(0, last[0]),
                    (base_y + py as i64 - 1).clamp(0, last[1]),
                ];
                let [x, y] = cell.map(|i| (i as f64 + 0.5) * h);
                state.set_value(px, py, view.sample(x, y));
                if let Some(fields) = thermal {
                    let m = fields.at(level, cell);
                    diffusivity.set_value(px, py, m.conductivity / m.capacity);
                    capacity.set_value(px, py, m.capacity);
                }
            }
        }
        state.set_bounds(Bounds::neumann());
        let model = AdvectionDiffusion::from_fields(
            FaceVector2D::uniform(&grid, config.velocity),
            diffusivity,
        )
        .with_capacity(capacity)
        .with_scheme(AdvectionScheme::Upwind)
        .with_bounds(Bounds::neumann());
        let fluxes = face_fluxes(&state, &model);
        let mut peak = 0.0f64;
        for ly in 0..side {
            for lx in 0..side {
                let ix = lx + 1;
                let iy = ly + 1;
                let divergence = (fluxes.x_at(ix + 1, iy) - fluxes.x_at(ix, iy)) / h
                    + (fluxes.y_at(ix, iy + 1) - fluxes.y_at(ix, iy)) / h;
                peak = peak.max(divergence.abs());
            }
        }
        out.insert(*key, peak);
    }
    out
}

/// Every stored cell of a patch, keyed by `(level, gx, gy)`, for fast point
/// sampling without scanning the whole patch per probe.
struct CellView {
    cells: HashMap<(u8, i64, i64), f64>,
    max_level: u8,
}

impl CellView {
    fn of(patch: &Patch) -> Self {
        let side = BRICK_SIDE as i64;
        let mut cells = HashMap::new();
        for (key, brick) in patch.bricks() {
            let level = key.level();
            let tile = key.tile();
            for j in 0..BRICK_SIDE {
                for i in 0..BRICK_SIDE {
                    let gx = i64::from(tile[0]) * side + i as i64;
                    let gy = i64::from(tile[1]) * side + j as i64;
                    cells.insert((level, gx, gy), brick.value(i, j));
                }
            }
        }
        Self {
            cells,
            max_level: patch.max_level(),
        }
    }

    fn sample(&self, x: f64, y: f64) -> f64 {
        for level in 0..=self.max_level {
            let h = cell_size(level);
            let gx = (x / h).floor() as i64;
            let gy = (y / h).floor() as i64;
            if let Some(&value) = self.cells.get(&(level, gx, gy)) {
                return value;
            }
        }
        0.0
    }
}

#[cfg(test)]
mod review_fix_tests {
    use super::*;

    #[test]
    fn flux_residual_is_zero_on_constant_field() {
        let cfg = AmrConfig {
            bricks: [2, 2],
            indicator: Indicator::FluxResidual,
            velocity: [1.0, -0.5],
            diffusivity: 0.1,
            ..AmrConfig::default()
        };
        let domain = AmrDomain::adaptive(cfg, |_, _| 5.0).unwrap();
        let indicators = domain.indicators();
        assert!(!indicators.is_empty());
        for (key, value) in indicators {
            assert!(
                value.abs() < 1.0e-12,
                "brick {key:?} had spurious residual {value:e}"
            );
        }
    }
}

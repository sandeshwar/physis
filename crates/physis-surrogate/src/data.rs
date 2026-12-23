//! Training data from the reference finite-volume solver, and a reproducible RNG.
//!
//! Nothing here invents physics: a [`Solver`] wraps
//! [`physis_discir::AdvectionDiffusion`] on a unit-square cell-centred grid with
//! Neumann walls, and a [`Sample`] is exactly "smooth initial temperature
//! field, advanced one coarse step". The random fields come from a
//! SplitMix64 generator seeded by the caller, so the set is reproducible
//! bit-for-bit.

use std::f64::consts::PI;

use physis_discir::{AdvectionDiffusion, Bounds, Grid2D};

use crate::field::Field;
use crate::regime::{Regime, RegimeError};
use crate::spectral::SpectralBasis;

/// Stable fraction of the explicit diffusion limit that a coarse step uses.
///
/// With `dt = 0.2 dx^2 / alpha` the five-point Laplacian's largest eigenvalue
/// times the step is `-0.8`, well inside the Heun stability interval `[-2, 0]`.
pub const STABILITY_FRACTION: f64 = 0.2;

/// The reference finite-volume solver for one material on a square lattice.
#[derive(Clone, Debug)]
pub struct Solver {
    grid: Grid2D,
    model: AdvectionDiffusion,
    alpha: f64,
    dt: f64,
}

impl Solver {
    /// A pure-diffusion solver on `[0, extent]^2` with `nx * ny` cells.
    ///
    /// # Panics
    ///
    /// Panics when the grid cannot be built or `alpha` is not positive.
    pub fn diffusion(nx: usize, ny: usize, extent: f64, alpha: f64) -> Self {
        assert!(alpha > 0.0, "diffusivity must be positive");
        let grid = Grid2D::new(0.0, 0.0, extent, extent, nx, ny).expect("valid grid");
        let model =
            AdvectionDiffusion::uniform(&grid, [0.0, 0.0], alpha).with_bounds(Bounds::neumann());
        let spacing = grid.dx().min(grid.dy());
        let dt = STABILITY_FRACTION * spacing * spacing / alpha;
        Self {
            grid,
            model,
            alpha,
            dt,
        }
    }

    /// The coarse step length.
    pub fn dt(&self) -> f64 {
        self.dt
    }

    /// The diffusivity.
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// The lattice.
    pub fn grid(&self) -> &Grid2D {
        &self.grid
    }

    /// Cells along `x`.
    pub fn nx(&self) -> usize {
        self.grid.nx()
    }

    /// Cells along `y`.
    pub fn ny(&self) -> usize {
        self.grid.ny()
    }

    /// Advances a field by one coarse step with the flux-form scheme.
    pub fn step(&self, field: &Field) -> Field {
        let state = field.to_scalar2d(&self.grid);
        let stepped = state
            .advance(&self.model, self.dt)
            .expect("a validated solver step cannot fail");
        Field::from_scalar2d(&stepped.state)
    }

    /// Advances a field by `steps` coarse steps.
    pub fn run(&self, field: &Field, steps: usize) -> Field {
        let mut state = field.clone();
        for _ in 0..steps {
            state = self.step(&state);
        }
        state
    }
}

/// SplitMix64: a tiny, fully specified generator so seeds mean the same thing
/// on every platform and toolchain.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// A generator seeded with `seed`.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// The next 64 raw bits.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniform sample in `[0, 1)`.
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A uniform sample in `[low, high)`.
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.unit()
    }
}

/// One training pair: a smooth field and the solver's one-step image.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    /// State before the step.
    pub input: Field,
    /// The reference solver's state after one coarse step.
    pub output: Field,
}

/// Training and held-out pairs, drawn from disjoint seed streams.
#[derive(Clone, Debug)]
pub struct Dataset {
    /// Pairs the operator is trained on.
    pub train: Vec<Sample>,
    /// Pairs it is only evaluated on.
    pub held_out: Vec<Sample>,
    /// The solver that produced both.
    pub solver: Solver,
    /// The regime every sample was generated inside.
    pub regime: Regime,
}

impl Dataset {
    /// Generates `train + held_out` samples, split across two seed streams.
    ///
    /// # Errors
    ///
    /// Returns [`RegimeError`] if a generated field somehow left the regime,
    /// which would mean the generator and the accepted band disagree.
    pub fn generate(
        solver: &Solver,
        regime: &Regime,
        modes: usize,
        train: usize,
        held_out: usize,
        seed: u64,
    ) -> Result<Self, RegimeError> {
        let basis = SpectralBasis::new(solver.nx(), solver.ny(), regime.k_band())
            .expect("regime was built for this lattice");
        let make = |count: usize, stream: u64| -> Result<Vec<Sample>, RegimeError> {
            let mut stream_rng = Rng::new(seed ^ stream);
            (0..count)
                .map(|_| {
                    let input = smooth_field(solver.nx(), solver.ny(), modes, &mut stream_rng);
                    regime.check(&input, &basis)?;
                    let output = solver.step(&input);
                    Ok(Sample { input, output })
                })
                .collect()
        };
        let train = make(train, 0x5EED_0001)?;
        let held_out = make(held_out, 0x5EED_0002)?;
        Ok(Self {
            train,
            held_out,
            solver: solver.clone(),
            regime: *regime,
        })
    }
}

/// A random smooth field: a Neumann-eigenmode sum centred on 1 with half-range 0.45.
///
/// Modes `cos(pi p x) cos(pi q y)` with `p, q <= modes`, random signs and
/// amplitudes decaying like `1 / (1 + p² + q²)`. Cosine modes are the Neumann
/// eigenfunctions, so the field's mirror ghosts are smooth across the wall and
/// its cosine spectrum is exactly the retained band. The field is rescaled
/// afterwards so its extreme deviation from the mean is 0.45, strictly inside
/// the `[0.5, 1.5]` amplitude band.
pub fn smooth_field(nx: usize, ny: usize, modes: usize, rng: &mut Rng) -> Field {
    let mut terms = Vec::new();
    for p in 0..=modes {
        for q in 0..=modes {
            if p == 0 && q == 0 {
                continue;
            }
            let amplitude = 1.0 / (1.0 + (p * p + q * q) as f64);
            let sign = if rng.unit() < 0.5 { -1.0 } else { 1.0 };
            terms.push((p, q, sign * amplitude));
        }
    }
    let mut field = Field::zeros(nx, ny);
    let mut largest = 0.0_f64;
    for j in 0..ny {
        for i in 0..nx {
            let x = (i as f64 + 0.5) / nx as f64;
            let y = (j as f64 + 0.5) / ny as f64;
            let mut value = 0.0;
            for &(p, q, amplitude) in &terms {
                value += amplitude * (PI * p as f64 * x).cos() * (PI * q as f64 * y).cos();
            }
            field.set(i, j, value);
            largest = largest.max(value.abs());
        }
    }
    let scale = 0.45 / largest.max(f64::MIN_POSITIVE);
    for value in field.values_mut() {
        *value = 1.0 + *value * scale;
    }
    field
}

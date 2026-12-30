//! Three-dimensional training data from the finite-volume solver.
//!
//! [`Solver3D`] wraps [`physis_discir::AdvectionDiffusion3D`] on a periodic
//! unit cube with a uniform velocity, and a [`Sample3D`] is exactly "smooth
//! initial field, advanced one coarse step" by the crate's default flux-form
//! Heun step. Fields are drawn from a SplitMix64 stream, so the dataset is
//! reproducible bit-for-bit.

use physis_discir::{AdvectionDiffusion3D, Bounds3D, FaceVector3D, Grid3D, Location3D, Scalar3D};

use crate::data::{ADVECTION_DT_FRACTION, Rng};
use crate::fft::Complex;
use crate::field3d::Field3D;
use crate::fourier3d::FourierBasis3D;
use crate::regime3d::{Regime3D, RegimeError3D};

/// The reference three-dimensional finite-volume solver for one material.
#[derive(Clone, Debug)]
pub struct Solver3D {
    grid: Grid3D,
    model: AdvectionDiffusion3D,
    alpha: f64,
    dt: f64,
    velocity: [f64; 3],
    max_speed: f64,
}

impl Solver3D {
    /// An advection–diffusion solver with a uniform velocity on a periodic
    /// cube.
    ///
    /// The step is `dt = 0.05 dx^2 / alpha`, the same diffusion fraction as the
    /// 2D advection regime: the seven-point Laplacian's checkerboard
    /// eigenvalue makes the Heun step's diffusion number `0.6`, leaving room
    /// for the upwind advection inside the shipped speed limit.
    ///
    /// # Panics
    ///
    /// Panics when the grid cannot be built, `alpha` is not positive, or the
    /// velocity is not finite.
    pub fn advection_diffusion(n: usize, extent: f64, velocity: [f64; 3], alpha: f64) -> Self {
        assert!(alpha > 0.0, "diffusivity must be positive");
        assert!(
            velocity.iter().all(|u| u.is_finite()),
            "velocity must be finite"
        );
        let grid = Grid3D::cube(extent, n).expect("valid grid");
        let model =
            AdvectionDiffusion3D::uniform(&grid, velocity, alpha).with_bounds(Bounds3D::periodic());
        let spacing = grid.dx().min(grid.dy()).min(grid.dz());
        let dt = ADVECTION_DT_FRACTION * spacing * spacing / alpha;
        let max_speed =
            (velocity[0] * velocity[0] + velocity[1] * velocity[1] + velocity[2] * velocity[2])
                .sqrt();
        Self {
            grid,
            model,
            alpha,
            dt,
            velocity,
            max_speed,
        }
    }

    /// An advection–diffusion solver with a spatially varying velocity field.
    ///
    /// The step is the same `dt = 0.05 dx^2 / alpha` as the uniform solver.
    ///
    /// # Panics
    ///
    /// Panics when `alpha` is not positive or the velocity field is not on
    /// `grid`.
    pub fn from_velocity_field(grid: Grid3D, velocity: FaceVector3D, alpha: f64) -> Self {
        assert!(alpha > 0.0, "diffusivity must be positive");
        assert!(
            velocity.x.on_grid(&grid) && velocity.y.on_grid(&grid) && velocity.z.on_grid(&grid),
            "velocity field does not match the grid"
        );
        let spacing = grid.dx().min(grid.dy()).min(grid.dz());
        let dt = ADVECTION_DT_FRACTION * spacing * spacing / alpha;
        let max_speed = velocity.max_speed();
        let diffusivity = Scalar3D::constant(grid.clone(), Location3D::Cell, alpha);
        let model = AdvectionDiffusion3D::from_fields(velocity, diffusivity)
            .with_bounds(Bounds3D::periodic());
        Self {
            grid,
            model,
            alpha,
            dt,
            velocity: [0.0; 3],
            max_speed,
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

    /// The uniform advection velocity, or zero for a spatially varying field.
    pub fn velocity(&self) -> [f64; 3] {
        self.velocity
    }

    /// The largest sampled speed of the velocity field, in m/s.
    pub fn max_speed(&self) -> f64 {
        self.max_speed
    }

    /// The lattice.
    pub fn grid(&self) -> &Grid3D {
        &self.grid
    }

    /// Cells along each axis.
    pub fn n(&self) -> usize {
        self.grid.nx()
    }

    /// Advances a field by one coarse step with the flux-form scheme.
    pub fn step(&self, field: &Field3D) -> Field3D {
        let mut state = field.to_scalar3d(&self.grid);
        state.set_bounds(Bounds3D::periodic());
        let stepped = state
            .advance(&self.model, self.dt)
            .expect("a validated solver step cannot fail");
        Field3D::from_scalar3d(&stepped.state)
    }

    /// Advances a field by `steps` coarse steps.
    pub fn run(&self, field: &Field3D, steps: usize) -> Field3D {
        let mut state = field.clone();
        for _ in 0..steps {
            state = self.step(&state);
        }
        state
    }
}

/// One 3D training pair: a smooth field and the solver's one-step image.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample3D {
    /// State before the step.
    pub input: Field3D,
    /// The reference solver's state after one coarse step.
    pub output: Field3D,
}

/// Training and held-out 3D pairs, drawn from disjoint seed streams.
#[derive(Clone, Debug)]
pub struct Dataset3D {
    /// Pairs the operator is trained on.
    pub train: Vec<Sample3D>,
    /// Pairs it is only evaluated on.
    pub held_out: Vec<Sample3D>,
    /// The solver that produced both.
    pub solver: Solver3D,
    /// The regime every sample was generated inside.
    pub regime: Regime3D,
}

impl Dataset3D {
    /// Generates `train + held_out` samples split across two seed streams.
    ///
    /// # Errors
    ///
    /// Returns [`RegimeError3D`] for an unsupported basis, a solver outside
    /// the trained regime or a generated field that violates its bounds.
    pub fn generate(
        solver: &Solver3D,
        regime: &Regime3D,
        modes: usize,
        train: usize,
        held_out: usize,
        seed: u64,
    ) -> Result<Self, RegimeError3D> {
        regime.check_speed(solver.max_speed())?;
        let grid = solver.grid();
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let basis = FourierBasis3D::new(nx, ny, nz, regime.k_band())
            .map_err(RegimeError3D::InvalidBasis)?;
        if !regime.matches(&basis) {
            return Err(RegimeError3D::BasisMismatch);
        }
        let generator = if modes == regime.k_band() {
            &basis
        } else {
            &FourierBasis3D::new(nx, ny, nz, modes).map_err(RegimeError3D::InvalidBasis)?
        };
        let make = |count: usize, stream: u64| -> Result<Vec<Sample3D>, RegimeError3D> {
            let mut stream_rng = Rng::new(seed ^ stream);
            (0..count)
                .map(|_| {
                    let input = generate_field(generator, &mut stream_rng);
                    regime.check(&input, &basis)?;
                    let output = solver.step(&input);
                    Ok(Sample3D { input, output })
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

/// A random smooth periodic 3D field on an `n³` lattice.
///
/// The perturbation is built in the Fourier basis — one random-phase complex
/// coefficient per conjugate pair for `|p|, |q|, |r| <= modes`, with amplitudes
/// decaying like `1 / (1 + p² + q² + r²)` — synthesized with the same
/// orthonormal transform the operator uses, rescaled so the extreme deviation
/// from the mean is `0.45`, then centred on `1`.
pub fn periodic_field_3d(n: usize, modes: usize, rng: &mut Rng) -> Field3D {
    let basis = FourierBasis3D::new(n, n, n, modes).expect("valid field generator lattice");
    generate_field(&basis, rng)
}

fn generate_field(basis: &FourierBasis3D, rng: &mut Rng) -> Field3D {
    let (nx, ny, nz) = (basis.nx(), basis.ny(), basis.nz());
    let modes = basis.k_band();
    let mut coefs = vec![Complex::ZERO; nx * ny * nz];
    let extent = modes as isize;
    for p in -extent..=extent {
        for q in -extent..=extent {
            for r in -extent..=extent {
                if !FourierBasis3D::is_canonical(p, q, r) {
                    continue;
                }
                if p == 0 && q == 0 && r == 0 {
                    continue;
                }
                let amplitude = 1.0 / (1.0 + (p * p + q * q + r * r) as f64);
                let phase = rng.uniform(0.0, std::f64::consts::TAU);
                let value = Complex::cis(phase).scale(amplitude);
                coefs[basis.slot(p, q, r)] = value;
                coefs[basis.slot(-p, -q, -r)] = value.conj();
            }
        }
    }
    let mut field = basis.synthesis(&coefs);
    let largest = field.max_abs();
    let scale = 0.45 / largest.max(f64::MIN_POSITIVE);
    for value in field.values_mut() {
        *value = 1.0 + *value * scale;
    }
    field
}

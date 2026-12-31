//! Scalar damage and fracture-energy accounting for MPM.
//!
//! Blueprint §6.2 asks the discretisation to carry *fracture* as well as
//! large-deformation elasticity. The elastic core in [`crate::solver`] is
//! deliberately left untouched: it integrates an undamaged neo-Hookean body.
//! This module adds the extra history a tearing material needs — a per-particle
//! scalar damage `d ∈ [0, 1]` — and a solver that couples it back into the
//! momentum balance through a degraded stiffness.
//!
//! ## Constitutive model
//!
//! Stiffness degrades isotropically by `(1 − d)`:
//!
//! ```text
//! ψ(F, d) = (1 − d) ψ₀(F)        τ(F, d) = (1 − d) τ₀(F)
//! ```
//!
//! with `ψ₀`, `τ₀` the undamaged [`NeoHookean`] energy and Kirchhoff stress. The
//! damage is driven by the **energy-equivalent tensile strain**
//!
//! ```text
//! σ_eq = √(2 E ψ₀(F))        when τ₀(F) has a tensile principal stress,
//! ε_eq = σ_eq / E            else 0.
//! ```
//!
//! `E` is Young's modulus and `ψ₀` the full three-dimensional neo-Hookean
//! energy. In uniaxial stress `ψ₀ = ½ E ε²`, so `ε_eq` is the axial strain to
//! first order and the onset stress is the tensile strength `f_t`. Under
//! multiaxial stress the invariant uses the whole deformation rather than one
//! principal stretch alone: equibiaxial tension, shear and hydrostatic tension
//! all have `ε_eq > 0` and a well-defined onset, while compression-dominated
//! states are gated out by the max-principal-stress test (a compressive bar
//! whose Poisson expansion looks like a positive stretch stores no tensile
//! damage). A tension-dominated state is required to have its largest
//! principal Kirchhoff stress at least 10 % of `σ_eq`; this keeps uniaxial
//! compression with a nearly zero lateral stress from driving damage, while
//! uniaxial tension (ratio ≈ 1), equibiaxial tension (≈ 0.85), pure shear
//! (≈ 0.62) and hydrostatic tension (≈ 0.93) all pass. Rigid rotation changes
//! neither `ψ₀` nor the principal stresses, so it drives no damage.
//!
//! ## Damage law and fracture energy
//!
//! A softening material needs a length scale to make the dissipated energy a
//! *material* property. The crack has a band of width `ℓ_c`
//! ([`FractureParams::band_width`]). Where the strain is uniform over the band,
//! the damage is a function of the irreversibly increasing maximum strain
//! `κ = max ε_eq`,
//!
//! ```text
//! d(κ) = 0                                              κ ≤ ε₀
//! d(κ) = (E κ − f_t (ε_f − κ)/(ε_f − ε₀)) / (E κ)        ε₀ < κ < ε_f
//! d(κ) = 1                                              κ ≥ ε_f
//! ```
//!
//! which makes the uniaxial stress
//! `σ(κ) = (1 − d) E κ = f_t (ε_f − κ)/(ε_f − ε₀)` rise linearly to the tensile
//! strength `f_t` at `ε₀ = f_t / E` and then fall linearly to zero at
//!
//! ```text
//! ε_f = 2 G_c / (f_t ℓ_c).
//! ```
//!
//! The **total** work per unit volume to fail the band is
//! `½ f_t ε₀ + ½ f_t (ε_f − ε₀) = ½ f_t ε_f = G_c / ℓ_c`: the elastic energy
//! stored at onset is part of the fracture budget, not an extra cost on top of
//! it. The softening part alone is `½ f_t (ε_f − ε₀) = G_c/ℓ_c − ½ f_t ε₀`.
//! With `ε_f = 2 G_c / (f_t ℓ_c)` a fully failed band of volume `A ℓ_c`
//! dissipates exactly `G_c A`; that is the `∫ G_c dA` the module reports
//! against. (If `2 G_c/(f_t ℓ_c) ≤ ε₀` the parameters admit no softening range
//! and `ε_f` is clamped to `ε₀`; such a band releases its stored onset energy
//! `½ f_t ε₀` at failure, which is already more than the declared `G_c`.)
//!
//! A softening bar does not strain uniformly: the strain concentrates on as few
//! points as the grid allows, and a damage that every point computed alone would
//! follow it there, so a crack would cost `G_c` times the failed layers over the
//! layers in `ℓ_c`. [`FractureBody`] therefore finds the damage of all points
//! together, from an energy that charges for the damage gradient as well. It
//! reduces to the law above where the strain is uniform, and spreads the damage
//! of a crack over `ℓ_c` where it is not, for a cost of `G_c` per area at any
//! spacing that resolves `ℓ_c` (`src/crack.rs` has the equations). Each layer of
//! points that fails beyond the first adds a fraction `Δ/ℓ_c` of `G_c`.
//!
//! ## Energy bookkeeping
//!
//! With `ψ = (1 − d) ψ₀`, the mechanical energy balance is
//!
//! ```text
//! d/dt (K + ψ) = stress power − ψ₀ ḋ,
//! ```
//!
//! so `ψ₀ ḋ` is the rate energy leaves the mechanical system through damage.
//! Because `ε_eq = √(2 ψ₀ / E)`, `ψ₀ = ½ E ε_eq²` exactly for every stress
//! state; integrating `ψ₀ ḋ` over a uniformly failed band therefore gives
//! `G_c A` independent of stress triaxiality. [`FractureBody`] accumulates that
//! as [`DamageReport::damage_dissipation`]; it is the energy actually released
//! by the model, and it should approach `G_c A`.
//!
//! Grip constraints replace a node's natural velocity `v_nat` by `target`. The
//! gross work done by the velocity constraint over the step is the impulse at
//! the prescribed velocity,
//!
//! ```text
//! W_grip = m (target − v_nat) target
//!        = ½ m (target² − v_nat²)  +  ½ m (target − v_nat)²
//!        = grip_kinetic_work        +  grip_override_work.
//! ```
//!
//! `grip_kinetic_work` is the node's kinetic-energy change; the surplus
//! `grip_override_work` is the part of the constraint work that goes into the
//! rest of the body through the forced velocity (it is **work supplied by the
//! constraint beyond ΔK**, not physical entropy). On an elastic bar with no
//! damage the gross work equals the stored elastic plus kinetic energy to the
//! MPM transfer error, whereas ΔK alone is far too small to account for the
//! stored energy. [`FractureBody`] therefore reports `external_work` as the
//! gross work, plus its two components `grip_kinetic_work` and
//! `grip_override_work`, and books only internal damage dissipation in
//! [`DamageReport::dissipated`]. The conservation identity is
//!
//! ```text
//! K + ψ + V_g − initial − external_work + dissipated = 0,
//! ```
//!
//! with `external_work = grip_kinetic_work + grip_override_work` and
//! `dissipated = damage_dissipation`. Tests assert this closure two-sidedly.
//! [`DamageReport::released`] is the drop of stored elastic energy from its
//! peak (the elastic energy made available by damage). A physical model can
//! never release more elastic energy than the fracture energy consumes plus
//! what is still stored, which the tests assert.

use std::fmt;

use physis_discir::Grid3D;

use crate::crack::{BROKEN, CrackField};
use crate::grid::{NodeGrid, Walls};
use crate::mat3::{Mat3, dot, norm};
use crate::material::NeoHookean;
use crate::particle::Particle;
use crate::sum::Kahan;
use crate::transfer::{self, ScatterAudit, TransferScheme};

/// Errors from the fracture solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FractureError {
    /// The fracture parameters are not physically admissible.
    InvalidParameters,
    /// A particle's deformation gradient became non-invertible.
    InvertedParticle(usize),
    /// A particle's state is no longer finite.
    NonFiniteState(usize),
}

impl fmt::Display for FractureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FractureError::InvalidParameters => {
                f.write_str("fracture parameters must be positive and finite")
            }
            FractureError::InvertedParticle(index) => {
                write!(f, "particle {index} has det F <= 0 after the step")
            }
            FractureError::NonFiniteState(index) => {
                write!(f, "particle {index} has a non-finite state")
            }
        }
    }
}

impl std::error::Error for FractureError {}

/// Material point of a damage model: tensile strength, fracture energy and the
/// crack-band length that turns `G_c` into a per-volume softening law.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FractureParams {
    /// Tensile strength `f_t` (Pa).
    tensile_strength: f64,
    /// Fracture energy `G_c` (J/m²): energy to create a unit of crack area.
    fracture_energy: f64,
    /// Crack-band width `ℓ_c` (m) that the energy is spread over. It must be
    /// resolved, with about five particle spacings, and be less than
    /// `2 E G_c / f_t²` for the band to soften.
    band_width: f64,
    /// Young's modulus `E` (Pa) that sets the damage-onset strain `f_t / E`.
    youngs: f64,
}

impl FractureParams {
    /// Builds a fracture model, rejecting non-positive or non-finite inputs.
    pub fn new(
        tensile_strength: f64,
        fracture_energy: f64,
        band_width: f64,
        youngs: f64,
    ) -> Result<Self, FractureError> {
        let positive = |value: f64| value.is_finite() && value > 0.0;
        if !positive(tensile_strength)
            || !positive(fracture_energy)
            || !positive(band_width)
            || !positive(youngs)
        {
            return Err(FractureError::InvalidParameters);
        }
        Ok(Self {
            tensile_strength,
            fracture_energy,
            band_width,
            youngs,
        })
    }

    /// Tensile strength `f_t` (Pa).
    pub fn tensile_strength(&self) -> f64 {
        self.tensile_strength
    }

    /// Fracture energy `G_c` (J/m²).
    pub fn fracture_energy(&self) -> f64 {
        self.fracture_energy
    }

    /// Crack-band width `ℓ_c` (m).
    pub fn band_width(&self) -> f64 {
        self.band_width
    }

    /// Young's modulus `E` (Pa).
    pub fn youngs(&self) -> f64 {
        self.youngs
    }

    /// Strain at which damage starts, `ε₀ = f_t / E`.
    pub fn onset_strain(&self) -> f64 {
        self.tensile_strength / self.youngs
    }

    /// Strain at which damage reaches one, `ε_f = 2 G_c / (f_t ℓ_c)`.
    ///
    /// This calibrates the **total** work to failure, `½ f_t ε_f = G_c / ℓ_c`,
    /// including the elastic energy stored before onset. If the declared
    /// fracture energy is smaller than the onset energy `½ f_t ε₀`, there is no
    /// softening range and the strain is clamped to `ε₀`.
    pub fn failure_strain(&self) -> f64 {
        (2.0 * self.fracture_energy / (self.tensile_strength * self.band_width))
            .max(self.onset_strain())
    }

    /// Whether the parameters leave room for a softening branch
    /// (`2 G_c / (f_t ℓ_c) > ε₀`).
    pub fn has_softening_range(&self) -> bool {
        self.failure_strain() > self.onset_strain()
    }

    /// Total work per unit reference volume to fail a band, `∫₀^{ε_f} σ dκ`.
    ///
    /// For admissible parameters this is `½ f_t ε_f = G_c / ℓ_c`. At an
    /// intermediate `κ` it includes the elastic loading work `½ E κ²` up to
    /// onset plus the softening work thereafter.
    pub fn fracture_work_density(&self, strain: f64) -> f64 {
        let onset = self.onset_strain();
        if !strain.is_finite() || strain <= 0.0 {
            return 0.0;
        }
        if strain <= onset {
            return 0.5 * self.youngs * strain * strain;
        }
        0.5 * self.tensile_strength * onset + self.softening_work_density(strain)
    }

    /// Damage `d(κ)` for an irreversible maximum tensile strain `κ`.
    ///
    /// Monotone non-decreasing in `κ` and clamped to `[0, 1]`, so a history that
    /// only ever raises `κ` can only ever raise `d`: there is no healing.
    pub fn damage(&self, strain: f64) -> f64 {
        let onset = self.onset_strain();
        let failure = self.failure_strain();
        if !strain.is_finite() || strain <= onset {
            return 0.0;
        }
        if strain >= failure {
            return 1.0;
        }
        let stress = self.tensile_strength * (failure - strain) / (failure - onset);
        let undamaged = self.youngs * strain;
        (1.0 - stress / undamaged).clamp(0.0, 1.0)
    }

    /// Uniaxial equivalent stress `σ(κ)` the damage law implies.
    pub fn equivalent_stress(&self, strain: f64) -> f64 {
        let onset = self.onset_strain();
        let failure = self.failure_strain();
        if !strain.is_finite() || strain <= 0.0 {
            return 0.0;
        }
        if strain <= onset {
            self.youngs * strain
        } else if strain >= failure {
            0.0
        } else {
            self.tensile_strength * (failure - strain) / (failure - onset)
        }
    }

    /// Post-peak softening work per unit reference volume at maximum strain `κ`.
    ///
    /// For `κ ≥ ε_f` this is `½ f_t (ε_f − ε₀) = G_c / ℓ_c − ½ f_t ε₀`, the
    /// triangular area under the softening branch only. The total fracture work,
    /// including the elastic energy at onset, is [`Self::fracture_work_density`].
    pub fn softening_work_density(&self, strain: f64) -> f64 {
        let onset = self.onset_strain();
        let failure = self.failure_strain();
        if !strain.is_finite() || strain <= onset || failure <= onset {
            return 0.0;
        }
        let clamped = strain.min(failure);
        // ∫_{ε₀}^{κ} f_t (ε_f − s)/(ε_f − ε₀) ds
        let triangle = 0.5 * (clamped - onset) / (failure - onset)
            * self.tensile_strength
            * (2.0 * failure - onset - clamped);
        triangle.max(0.0)
    }
}

/// Largest principal stretch of a deformation gradient.
pub fn max_principal_stretch(deformation: &Mat3) -> f64 {
    let c = deformation.transpose() * *deformation;
    let lambda_sq = largest_eigenvalue_symmetric(c.rows);
    lambda_sq.max(0.0).sqrt()
}

/// Largest principal Kirchhoff stress (Pa) of the undamaged material.
///
/// Negative in a compression-dominated state. Returns `0` for a non-invertible
/// deformation; callers that step the solver reject those separately.
pub fn max_principal_kirchhoff_stress(material: &NeoHookean, deformation: &Mat3) -> f64 {
    let Some(stress) = material.kirchhoff_stress(deformation) else {
        return 0.0;
    };
    largest_eigenvalue_symmetric(stress.rows)
}

/// Fraction of the energy-equivalent stress that the largest tensile principal
/// stress must reach for a state to count as tension-dominated.
const TENSILE_STRESS_FRACTION: f64 = 0.1;

/// Energy-equivalent tensile stress invariant `σ_eq` (Pa).
///
/// `σ_eq = √(2 E ψ₀(F))` when the undamaged Kirchhoff stress is
/// tension-dominated: its largest principal value is positive and at least
/// `TENSILE_STRESS_FRACTION` of `σ_eq`. Otherwise the state is
/// compression-dominated (uniaxial or hydrostatic compression, including the
/// Poisson lateral expansion of a compressed bar) and `σ_eq = 0`.
///
/// In uniaxial stress `ψ₀ = ½ E ε²`, so `σ_eq = E |ε|` is the axial stress to
/// first order. Under multiaxial stress the invariant is an energy norm, so
/// `ψ₀ = ½ E (σ_eq/E)²` exactly in every state and the crack-band work to
/// failure stays `G_c / ℓ_c`.
pub fn tensile_equivalent_stress(material: &NeoHookean, deformation: &Mat3) -> f64 {
    let Some(stress) = material.kirchhoff_stress(deformation) else {
        return 0.0;
    };
    let max_principal = largest_eigenvalue_symmetric(stress.rows);
    if max_principal <= 0.0 {
        return 0.0;
    }
    let Some(energy) = material.energy_density(deformation) else {
        return 0.0;
    };
    let equivalent = (2.0 * material.youngs_modulus() * energy.max(0.0)).sqrt();
    if max_principal <= TENSILE_STRESS_FRACTION * equivalent {
        return 0.0;
    }
    equivalent
}

/// Energy-equivalent tensile strain `κ = σ_eq / E`, where `σ_eq` is
/// [`tensile_equivalent_stress`].
///
/// Zero for compression-dominated and rigidly rotated states. In uniaxial
/// stress it equals the axial strain to first order; under multiaxial stress it
/// is the invariant the crack-band calibration is written in.
pub fn equivalent_tensile_strain(material: &NeoHookean, deformation: &Mat3) -> f64 {
    tensile_equivalent_stress(material, deformation) / material.youngs_modulus()
}

/// Largest eigenvalue of a symmetric 3×3 matrix, by cyclic Jacobi rotations.
// The rotation writes two rows and two columns by index, which an iterator
// cannot express without aliasing.
#[allow(clippy::needless_range_loop)]
fn largest_eigenvalue_symmetric(mut a: [[f64; 3]; 3]) -> f64 {
    let scale = a
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    if scale == 0.0 {
        return 0.0;
    }
    for _ in 0..32 {
        let mut best = (0, 1);
        let mut largest = a[0][1].abs();
        for (i, j) in [(0, 2), (1, 2)] {
            if a[i][j].abs() > largest {
                largest = a[i][j].abs();
                best = (i, j);
            }
        }
        let (p, q) = best;
        if a[p][q].abs() <= 1e-15 * scale {
            break;
        }
        let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
        let c = 1.0 / (t * t + 1.0).sqrt();
        let s = t * c;
        let apq = a[p][q];
        a[p][p] -= t * apq;
        a[q][q] += t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for k in 0..3 {
            if k != p && k != q {
                let akp = a[k][p];
                let akq = a[k][q];
                let new_kp = c * akp - s * akq;
                let new_kq = s * akp + c * akq;
                a[k][p] = new_kp;
                a[p][k] = new_kp;
                a[k][q] = new_kq;
                a[q][k] = new_kq;
            }
        }
    }
    a[0][0].max(a[1][1]).max(a[2][2])
}

/// Loading grips: prescribe the axial velocity on the two end layers.
///
/// The bounds are read along the loading axis of the solver configuration
/// (`FractureConfig::axis` / `PlasticConfig::axis`): `x` by default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grips {
    /// Nodes at or below this coordinate along the loading axis form the left
    /// grip.
    pub low_x: f64,
    /// Nodes at or above this coordinate along the loading axis form the right
    /// grip.
    pub high_x: f64,
    /// Prescribed axial velocity of the left grip (m/s), normally negative.
    pub left_velocity: f64,
    /// Prescribed axial velocity of the right grip (m/s), normally positive.
    pub right_velocity: f64,
}

/// Applies the velocity grips to the grid nodes and returns
/// `(external_work, grip_kinetic_work, grip_override_work)` for the step.
///
/// Replacing a node's natural velocity `v_nat` by `target` is a velocity
/// constraint doing gross work `m (target − v_nat) target`. Its kinetic-energy
/// change is `ΔK = ½ m (target² − v_nat²)` and the surplus delivered to the rest
/// of the body through the forced velocity is
/// `½ m (target − v_nat)² = gross − ΔK`; all three are non-negative or signed
/// as defined here and `external_work = grip_kinetic_work + grip_override_work`.
pub(crate) fn apply_grips(grid: &mut NodeGrid, grips: Grips, axis: usize) -> (f64, f64, f64) {
    let axis = axis.min(2);
    let mut work = Kahan::new();
    let mut kinetic_work = Kahan::new();
    let mut override_work = Kahan::new();
    for node in 0..grid.node_count() {
        let position = grid.position(node);
        let target = if position[axis] <= grips.low_x {
            Some(grips.left_velocity)
        } else if position[axis] >= grips.high_x {
            Some(grips.right_velocity)
        } else {
            None
        };
        let Some(target) = target else {
            continue;
        };
        let natural = grid.velocity(node)[axis];
        let mass = grid.mass(node);
        let change = target - natural;
        work.add(mass * change * target);
        kinetic_work.add(0.5 * mass * (target * target - natural * natural));
        override_work.add(0.5 * mass * change * change);
        grid.velocity_mut(node)[axis] = target;
    }
    (work.value(), kinetic_work.value(), override_work.value())
}

/// Run configuration for the damaging solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FractureConfig {
    /// Time step (s).
    pub dt: f64,
    /// Gravity vector (m/s²).
    pub gravity: [f64; 3],
    /// Transfer scheme.
    pub scheme: TransferScheme,
    /// Wall treatment on the six faces.
    pub walls: Walls,
    /// Optional displacement-controlled grips.
    pub grips: Option<Grips>,
    /// Loading and axial-reporting axis: `0` = x, `1` = y, `2` = z.
    ///
    /// Grips and the axial stress fields of the report are aligned with this
    /// axis. It defaults to `0` so an x-bar is unchanged.
    pub axis: usize,
}

impl FractureConfig {
    /// A configuration with the given step and no gravity, walls or grips.
    pub fn new(dt: f64) -> Self {
        Self {
            dt,
            gravity: [0.0; 3],
            scheme: TransferScheme::Apic,
            walls: Walls::open(),
            grips: None,
            axis: 0,
        }
    }
}

/// Per-step audit of the damage run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DamageReport {
    /// Step index, counting from one.
    pub step: usize,
    /// Time at the end of the step (s).
    pub time: f64,
    /// Time at which the reported particle velocity, momentum, kinetic energy
    /// and `max_speed` are evaluated (s). The leapfrog solver carries the
    /// shadow velocity at `time − dt/2`, so this is `time − dt/2` after a step
    /// and equals `time` before the first step.
    pub velocity_time: f64,
    /// Mean axial (Kirchhoff) stress over the body along the loading axis,
    /// `Σ (1−d) τ_aa V₀ / Σ V₀` (Pa).
    pub mean_axial_stress: f64,
    /// Largest axial Kirchhoff stress along the loading axis (Pa).
    pub max_axial_stress: f64,
    /// Shadow kinetic energy `Σ ½ m |v|²` at `velocity_time` (J).
    pub kinetic_energy: f64,
    /// Stored elastic energy `Σ (1−d) ψ₀ V₀` (J).
    pub elastic_energy: f64,
    /// Gravitational potential `−Σ m g·x` (J).
    pub gravitational_energy: f64,
    /// Accumulated internal (damage) dissipation `Σ ∫ ψ₀ ḋ V₀` (J). The grip
    /// work surplus is reported separately in `grip_override_work` and is not
    /// physical dissipation.
    pub dissipated: f64,
    /// Accumulated fracture dissipation `Σ ∫ ψ₀ ḋ V₀` (J); this is the part
    /// calibrated to `G_c A` for a fully failed band.
    pub damage_dissipation: f64,
    /// Accumulated grip kinetic-energy change `Σ ½ m (target² − v_nat²)` (J).
    pub grip_kinetic_work: f64,
    /// Accumulated grip override work `Σ ½ m (target − v_nat)²` (J): the part
    /// of the gross constraint work beyond the kinetic-energy change.
    pub grip_override_work: f64,
    /// Instantaneous total mechanical energy `kinetic_energy + elastic_energy +
    /// gravitational_energy` (J). The conservation identity for the dissipative
    /// body is `total_energy − initial − external_work + dissipated = 0` up to
    /// the MPM transfer/time-integration error; unlike the purely elastic
    /// solver, a leapfrog midpoint potential is not used here because a damage
    /// or plastic update changes the stored energy within the step.
    pub total_energy: f64,
    /// Elastic energy released from its peak, `max Ψ_stored − Ψ_stored` (J).
    pub released: f64,
    /// Compensated total mass (kg).
    pub mass: f64,
    /// Largest particle speed (m/s).
    pub max_speed: f64,
    /// Mean damage over the body.
    pub mean_damage: f64,
    /// Fraction of particles with `d ≥ 0.999`.
    pub broken_fraction: f64,
    /// Gross external work done by the grips, `Σ m (target − v_nat) target` (J),
    /// equal to `grip_kinetic_work + grip_override_work`.
    pub external_work: f64,
}

/// A damaging MPM body: neo-Hookean elasticity with per-particle scalar damage.
#[derive(Clone, Debug, PartialEq)]
pub struct FractureBody {
    grid: NodeGrid,
    material: NeoHookean,
    particles: Vec<Particle>,
    params: FractureParams,
    config: FractureConfig,
    crack: CrackField,
    damage: Vec<f64>,
    time: f64,
    velocity_time: f64,
    steps: usize,
    primed: bool,
    damage_dissipation: f64,
    grip_kinetic_work: f64,
    grip_override_work: f64,
    peak_stored: f64,
    external_work: f64,
}

impl FractureBody {
    /// Assembles a damaging body from the elastic material and initial particles.
    pub fn new(
        geometry: Grid3D,
        material: NeoHookean,
        particles: Vec<Particle>,
        params: FractureParams,
        config: FractureConfig,
    ) -> Self {
        let count = particles.len();
        let crack = CrackField::new(&params, &particles, config.grips, config.axis);
        Self {
            grid: NodeGrid::new(geometry),
            material,
            particles,
            params,
            config,
            crack,
            damage: vec![0.0; count],
            time: 0.0,
            velocity_time: 0.0,
            steps: 0,
            primed: false,
            damage_dissipation: 0.0,
            grip_kinetic_work: 0.0,
            grip_override_work: 0.0,
            peak_stored: 0.0,
            external_work: 0.0,
        }
    }

    /// The material.
    pub fn material(&self) -> &NeoHookean {
        &self.material
    }

    /// The fracture parameters.
    pub fn params(&self) -> &FractureParams {
        &self.params
    }

    /// The particles.
    pub fn particles(&self) -> &[Particle] {
        &self.particles
    }

    /// Mutable particle access, for initial conditions.
    pub fn particles_mut(&mut self) -> &mut [Particle] {
        &mut self.particles
    }

    /// The per-particle damage, `d ∈ [0, 1]`.
    pub fn damage(&self) -> &[f64] {
        &self.damage
    }

    /// The run configuration.
    pub fn config(&self) -> &FractureConfig {
        &self.config
    }

    /// The time step (s).
    pub fn dt(&self) -> f64 {
        self.config.dt
    }

    /// Current simulation time (s).
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Steps completed so far.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Total conserved mass (kg).
    pub fn mass(&self) -> f64 {
        Kahan::sum_of(self.particles.iter().map(|p| p.mass))
    }

    /// Energies `[kinetic, stored elastic, gravitational, dissipated]` (J).
    pub fn energies(&self) -> [f64; 4] {
        let mut kinetic = Kahan::new();
        let mut elastic = Kahan::new();
        let mut potential = Kahan::new();
        for (particle, damage) in self.particles.iter().zip(&self.damage) {
            kinetic.add(particle.kinetic_energy());
            elastic.add(
                self.stored_energy_density(&particle.deformation, *damage) * particle.rest_volume,
            );
            potential.add(-particle.mass * dot(self.config.gravity, particle.position));
        }
        [
            kinetic.value(),
            elastic.value(),
            potential.value(),
            self.dissipated(),
        ]
    }

    fn stored_energy_density(&self, deformation: &Mat3, damage: f64) -> f64 {
        (1.0 - damage)
            * self
                .material
                .energy_density(deformation)
                .unwrap_or(f64::INFINITY)
    }

    /// Instantaneous total mechanical energy `K + W + V_g` (J).
    pub fn total_energy(&self) -> f64 {
        let [kinetic, elastic, gravitational, _] = self.energies();
        kinetic + elastic + gravitational
    }

    /// Stored elastic energy `Σ (1−d) ψ₀ V₀` (J).
    pub fn elastic_energy(&self) -> f64 {
        self.energies()[1]
    }

    /// Accumulated internal damage dissipation (J).
    pub fn dissipated(&self) -> f64 {
        self.damage_dissipation
    }

    /// Accumulated fracture dissipation `Σ ∫ ψ₀ ḋ V₀` (J).
    pub fn damage_dissipation(&self) -> f64 {
        self.damage_dissipation
    }

    /// Accumulated grip kinetic-energy work `Σ ½ m (target² − v_nat²)` (J).
    pub fn grip_kinetic_work(&self) -> f64 {
        self.grip_kinetic_work
    }

    /// Accumulated grip override work `Σ ½ m (target − v_nat)²` (J).
    pub fn grip_override_work(&self) -> f64 {
        self.grip_override_work
    }

    /// Time at which the reported particle velocity and kinetic energy are
    /// evaluated (s): `time − dt/2` after a step, `time` before the first step.
    pub fn velocity_time(&self) -> f64 {
        self.velocity_time
    }

    /// Elastic energy released from its peak (J).
    pub fn released(&self) -> f64 {
        (self.peak_stored - self.elastic_energy()).max(0.0)
    }

    /// Gross work done by the grips (J).
    pub fn external_work(&self) -> f64 {
        self.external_work
    }

    /// Advances one step.
    pub fn step(&mut self) -> Result<DamageReport, FractureError> {
        self.prime()?;
        self.scatter()?;
        self.update_grid();
        self.gather()?;
        self.update_damage()?;
        self.time += self.config.dt;
        self.steps += 1;
        self.velocity_time = self.time - 0.5 * self.config.dt;
        let stored = self.elastic_energy();
        self.peak_stored = self.peak_stored.max(stored);
        Ok(self.report())
    }

    /// Runs `steps` steps, returning the last report.
    pub fn run(&mut self, steps: usize) -> Result<DamageReport, FractureError> {
        let mut last = self.report();
        for _ in 0..steps {
            last = self.step()?;
        }
        Ok(last)
    }

    pub(crate) fn prime(&mut self) -> Result<(), FractureError> {
        if self.primed {
            return Ok(());
        }
        self.scatter()?;
        let acceleration = self.node_acceleration();
        let dt = self.config.dt;
        for particle in &mut self.particles {
            let stencil = transfer::stencil(&self.grid, particle.position);
            let mut gathered = [0.0; 3];
            for (slot, weight) in stencil.weights.iter().enumerate() {
                let node_acceleration = acceleration[stencil.nodes[slot]];
                for (component, value) in gathered.iter_mut().zip(node_acceleration) {
                    *component += weight * value;
                }
            }
            for (component, value) in particle.velocity.iter_mut().zip(gathered) {
                *component -= 0.5 * dt * value;
            }
        }
        self.velocity_time = self.time - 0.5 * dt;
        self.primed = true;
        Ok(())
    }

    fn node_acceleration(&self) -> Vec<[f64; 3]> {
        let gravity = self.config.gravity;
        (0..self.grid.node_count())
            .map(|node| {
                let mass = self.grid.mass(node);
                if mass > 0.0 {
                    let force = self.grid.force(node);
                    [
                        force[0] / mass + gravity[0],
                        force[1] / mass + gravity[1],
                        force[2] / mass + gravity[2],
                    ]
                } else {
                    [0.0; 3]
                }
            })
            .collect()
    }

    /// Reuses the exact mass/momentum scatter, then overwrites the force with
    /// the damage-degraded Kirchhoff stress `(1−d) τ₀`.
    fn scatter(&mut self) -> Result<ScatterAudit, FractureError> {
        let audit = transfer::scatter(
            &self.particles,
            &mut self.grid,
            &self.material,
            self.config.scheme,
        )
        .ok_or_else(|| {
            let index = self
                .particles
                .iter()
                .position(|particle| !particle.is_invertible())
                .unwrap_or(0);
            FractureError::InvertedParticle(index)
        })?;
        for node in 0..self.grid.node_count() {
            *self.grid.force_mut(node) = [0.0; 3];
        }
        for (index, (particle, damage)) in self.particles.iter().zip(&self.damage).enumerate() {
            let weight = (1.0 - damage).max(0.0);
            if weight == 0.0 {
                continue;
            }
            let undamaged = self
                .material
                .kirchhoff_stress(&particle.deformation)
                .ok_or(FractureError::InvertedParticle(index))?;
            let stress = undamaged.scale(weight);
            let stencil = transfer::stencil(&self.grid, particle.position);
            for slot in 0..crate::transfer::STENCIL {
                let traction = stress.mul_vec(stencil.gradients[slot]);
                let force = self.grid.force_mut(stencil.nodes[slot]);
                for (component, value) in force.iter_mut().zip(traction) {
                    *component -= particle.rest_volume * value;
                }
            }
        }
        Ok(audit)
    }

    /// Moves the damage field to its minimum under the present strain and books
    /// the elastic energy that the lost stiffness releases.
    fn update_damage(&mut self) -> Result<(), FractureError> {
        let mut drive = Vec::with_capacity(self.particles.len());
        for (index, particle) in self.particles.iter().enumerate() {
            let strain = equivalent_tensile_strain(&self.material, &particle.deformation);
            if !strain.is_finite() {
                return Err(FractureError::NonFiniteState(index));
            }
            drive.push(0.5 * self.params.youngs() * strain * strain);
        }
        self.crack.advance(&drive);
        let mut damage_dissipation = Kahan::new();
        damage_dissipation.add(self.damage_dissipation);
        for (index, particle) in self.particles.iter().enumerate() {
            let next = self.crack.damage(index).max(self.damage[index]);
            if let Some(energy) = self.material.energy_density(&particle.deformation) {
                damage_dissipation.add(energy * (next - self.damage[index]) * particle.rest_volume);
            }
            self.damage[index] = next;
        }
        self.damage_dissipation = damage_dissipation.value();
        Ok(())
    }

    fn update_grid(&mut self) {
        let dt = self.config.dt;
        for node in 0..self.grid.node_count() {
            let mass = self.grid.mass(node);
            let velocity = if mass > 0.0 {
                let momentum = self.grid.momentum(node);
                let force = self.grid.force(node);
                let mut value = [0.0; 3];
                for (axis, component) in value.iter_mut().enumerate() {
                    *component =
                        (momentum[axis] + dt * force[axis]) / mass + dt * self.config.gravity[axis];
                }
                value
            } else {
                [0.0; 3]
            };
            *self.grid.velocity_mut(node) = velocity;
        }
        self.grid.apply_walls(&self.config.walls);
        self.apply_grips();
    }

    fn apply_grips(&mut self) {
        let Some(grips) = self.config.grips else {
            return;
        };
        let (work, kinetic_work, override_work) =
            apply_grips(&mut self.grid, grips, self.config.axis);
        let mut external = Kahan::new();
        external.add(self.external_work);
        external.add(work);
        self.external_work = external.value();
        let mut kinetic_total = Kahan::new();
        kinetic_total.add(self.grip_kinetic_work);
        kinetic_total.add(kinetic_work);
        self.grip_kinetic_work = kinetic_total.value();
        let mut override_total = Kahan::new();
        override_total.add(self.grip_override_work);
        override_total.add(override_work);
        self.grip_override_work = override_total.value();
    }

    fn gather(&mut self) -> Result<(), FractureError> {
        transfer::gather(
            &mut self.particles,
            &self.grid,
            self.config.dt,
            self.config.scheme,
        )
        .ok_or_else(|| {
            let index = self
                .particles
                .iter()
                .position(|particle| !particle.is_invertible())
                .unwrap_or(0);
            FractureError::InvertedParticle(index)
        })?;
        if let Some(index) = self
            .particles
            .iter()
            .position(|p| !p.position.iter().all(|value| value.is_finite()))
        {
            return Err(FractureError::NonFiniteState(index));
        }
        Ok(())
    }

    /// Snapshot of the current damage state without advancing time.
    pub fn report(&self) -> DamageReport {
        let [kinetic, elastic, gravitational, dissipated] = self.energies();
        let axis = self.config.axis.min(2);
        let mut axial_total = Kahan::new();
        let mut volume_total = Kahan::new();
        let mut max_axial: f64 = 0.0;
        let mut max_speed: f64 = 0.0;
        let mut damage_total = Kahan::new();
        let mut broken = 0_usize;
        for (particle, damage) in self.particles.iter().zip(&self.damage) {
            if let Some(stress) = self.material.kirchhoff_stress(&particle.deformation) {
                let axial = (1.0 - damage) * stress.rows[axis][axis];
                axial_total.add(axial * particle.rest_volume);
                max_axial = max_axial.max(axial);
            }
            volume_total.add(particle.rest_volume);
            max_speed = max_speed.max(norm(particle.velocity));
            damage_total.add(*damage);
            if *damage >= BROKEN {
                broken += 1;
            }
        }
        let volume = volume_total.value().max(f64::MIN_POSITIVE);
        DamageReport {
            step: self.steps,
            time: self.time,
            velocity_time: self.velocity_time,
            mean_axial_stress: axial_total.value() / volume,
            max_axial_stress: max_axial,
            kinetic_energy: kinetic,
            elastic_energy: elastic,
            gravitational_energy: gravitational,
            dissipated,
            damage_dissipation: self.damage_dissipation,
            grip_kinetic_work: self.grip_kinetic_work,
            grip_override_work: self.grip_override_work,
            total_energy: self.total_energy(),
            released: self.released(),
            mass: self.mass(),
            max_speed,
            mean_damage: damage_total.value() / self.particles.len().max(1) as f64,
            broken_fraction: broken as f64 / self.particles.len().max(1) as f64,
            external_work: self.external_work,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        FractureError, FractureParams, equivalent_tensile_strain, max_principal_stretch,
        tensile_equivalent_stress,
    };
    use crate::mat3::Mat3;
    use crate::material::NeoHookean;

    fn params() -> FractureParams {
        // E = 10 kPa, f_t = 200 Pa, G_c = 1.6 J/m², l_c = 0.05 m.
        FractureParams::new(200.0, 1.6, 0.05, 1.0e4).unwrap()
    }

    fn material() -> NeoHookean {
        NeoHookean::from_youngs(1.0e4, 0.3, 1000.0).unwrap()
    }

    #[test]
    fn onset_and_failure_strains_follow_the_law() {
        let params = params();
        assert!((params.onset_strain() - 0.02).abs() < 1e-12);
        // ε_f = 2 G_c / (f_t l_c) = 2*1.6/(200*0.05) = 0.32; total work is
        // ½ f_t ε_f = G_c/l_c = 32 J/m³ (not post-peak only).
        assert!((params.failure_strain() - 0.32).abs() < 1e-12);
        assert!(params.has_softening_range());
    }

    #[test]
    fn stress_rises_to_the_tensile_strength_then_softens() {
        let params = params();
        assert!((params.equivalent_stress(params.onset_strain()) - 200.0).abs() < 1e-9);
        assert_eq!(params.equivalent_stress(params.failure_strain()), 0.0);
        let midpoint = 0.5 * (params.onset_strain() + params.failure_strain());
        assert!((params.equivalent_stress(midpoint) - 100.0).abs() < 1e-9);
    }

    #[test]
    fn total_work_at_failure_is_the_crack_band_density() {
        let params = params();
        let density = params.fracture_energy() / params.band_width();
        let total = params.fracture_work_density(params.failure_strain());
        assert!(
            (total - density).abs() < 1e-9,
            "total work {total} vs G_c/l_c {density}"
        );
        let softening = params.softening_work_density(params.failure_strain());
        let onset_work = 0.5 * params.tensile_strength() * params.onset_strain();
        assert!((softening - (density - onset_work)).abs() < 1e-9);
        assert!((total - (onset_work + softening)).abs() < 1e-9);
        assert!((params.fracture_work_density(params.onset_strain()) - onset_work).abs() < 1e-12);
        assert_eq!(params.softening_work_density(params.onset_strain()), 0.0);
    }

    #[test]
    fn damage_is_monotone_and_never_heals() {
        let params = params();
        let mut previous = 0.0;
        for i in 0..=10_000 {
            let strain = i as f64 * 1.0e-4;
            let damage = params.damage(strain);
            assert!(damage >= previous, "damage fell at strain {strain}");
            assert!((0.0..=1.0).contains(&damage));
            previous = damage;
        }
    }

    #[test]
    fn rotation_does_not_drive_damage() {
        let angle: f64 = 0.9;
        let rotation = Mat3::from_rows([
            [angle.cos(), -angle.sin(), 0.0],
            [angle.sin(), angle.cos(), 0.0],
            [0.0, 0.0, 1.0],
        ]);
        assert!((max_principal_stretch(&rotation) - 1.0).abs() < 1e-12);
        assert_eq!(equivalent_tensile_strain(&material(), &rotation), 0.0);
    }

    #[test]
    fn multiaxial_invariant_is_tensile_and_energy_based() {
        let material = material();
        // Hydrostatic and uniaxial-stress compression, including the Poisson
        // lateral expansion of a compressed bar, do not drive damage.
        assert_eq!(
            equivalent_tensile_strain(&material, &Mat3::diag([0.9, 0.95, 0.95])),
            0.0
        );
        assert_eq!(
            equivalent_tensile_strain(&material, &Mat3::diag([0.9, 1.03, 1.03])),
            0.0
        );
        assert_eq!(
            equivalent_tensile_strain(&material, &Mat3::diag([0.95, 0.95, 0.95])),
            0.0
        );
        // Tension-dominated states are nonzero and satisfy
        // σ_eq = E κ = √(2 E ψ₀) exactly.
        for deformation in [
            Mat3::diag([1.3, 0.9, 0.9]),
            Mat3::diag([1.02, 0.994, 0.994]),
            Mat3::diag([1.1, 1.1, 1.0]),
            Mat3::diag([1.1, 1.1, 1.1]),
            Mat3::from_rows([[1.0, 0.05, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        ] {
            let strain = equivalent_tensile_strain(&material, &deformation);
            let stress = tensile_equivalent_stress(&material, &deformation);
            assert!(
                strain > 0.0,
                "tensile state {deformation:?} gave zero strain"
            );
            let energy = material.energy_density(&deformation).unwrap();
            let expected = (2.0 * energy / material.youngs_modulus()).sqrt();
            assert!((strain - expected).abs() < 1e-12);
            assert!((stress - material.youngs_modulus() * strain).abs() < 1e-9);
        }
        // Uniaxial stress: the invariant reproduces the axial strain/stress to
        // first order and the onset stress is the tensile strength.
        let uniaxial = Mat3::diag([1.02, 0.994, 0.994]);
        let strain = equivalent_tensile_strain(&material, &uniaxial);
        let stress = tensile_equivalent_stress(&material, &uniaxial);
        assert!((strain - 0.02).abs() < 1e-3);
        assert!((stress - 200.0).abs() < 2.0);
    }

    #[test]
    fn rejects_invalid_parameters() {
        assert_eq!(
            FractureParams::new(0.0, 1.0, 0.1, 1.0),
            Err(FractureError::InvalidParameters)
        );
        assert_eq!(
            FractureParams::new(1.0, -1.0, 0.1, 1.0),
            Err(FractureError::InvalidParameters)
        );
        assert_eq!(
            FractureParams::new(1.0, 1.0, f64::NAN, 1.0),
            Err(FractureError::InvalidParameters)
        );
    }

    #[test]
    fn scatter_reports_actual_inverted_particle_index() {
        let grid = physis_discir::Grid3D::cube(1.0, 4).unwrap();
        let material = crate::NeoHookean::from_youngs(1.0e4, 0.3, 1000.0).unwrap();
        let params = FractureParams::new(1.0e3, 1.0, 0.1, 1.0).unwrap();
        let p0 = crate::Particle::at_rest([0.4, 0.4, 0.4], 10.0, 0.01);
        let mut p1 = crate::Particle::at_rest([0.6, 0.6, 0.6], 10.0, 0.01);
        p1.deformation = Mat3::diag([-1.0, 1.0, 1.0]);
        let mut body = super::FractureBody::new(
            grid,
            material,
            vec![p0, p1],
            params,
            super::FractureConfig::new(1.0e-3),
        );
        assert_eq!(
            body.scatter().err(),
            Some(FractureError::InvertedParticle(1))
        );
    }
}

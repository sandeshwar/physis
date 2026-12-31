//! RANS turbulence closures as transportable scalar fields on the discir grid.
//!
//! This module implements two Reynolds-averaged Navier-Stokes turbulence
//! closures whose transported variables live on the same cell-centred
//! [`Scalar2D`] / [`Grid2D`](crate::grid::Grid2D) layout as the rest of the
//! crate. Advection uses [`Scalar2D::advect_upwind`] when a face velocity is
//! supplied, diffusion is an explicit face-averaged finite-volume flux, and
//! the closure source terms are evaluated pointwise from the old fields.
//!
//! ## Scope boundary (honest statement)
//!
//! The closures are implemented here as library source-term and stepping
//! components. A fully coupled RANS solve is not claimed or validated in
//! this module: the momentum solver in [`crate::flow`] takes a single
//! scalar kinematic viscosity and does not consume a spatially varying eddy
//! viscosity. Callers couple the models by feeding an eddy-viscosity field
//! from [`SpalartAllmaras::eddy_viscosity_field`] or
//! [`KOomegaSst::eddy_viscosity_field`] into their own viscosity /
//! diffusivity field (for example the per-cell diffusivity of
//! [`crate::flux::AdvectionDiffusion`]) and by supplying the strain or
//! vorticity magnitude, velocity and wall distance each step. Near-wall
//! asymptotics beyond the stated wall conditions (zero `nu_tilde` on a wall
//! mask for Spalart-Allmaras; floors for `k` and `omega` on masked cells
//! for k-omega SST) are the caller's responsibility.
//!
//! ## Conventions shared by both models
//!
//! - Fields are cell-centred [`Scalar2D`] values on one [`Grid2D`]; index
//!   `(i, j)` is the usual interior cell, resolved through the field ghost
//!   ring by [`Scalar2D::value`] exactly as elsewhere in the crate.
//! - The wall-distance field is supplied by the caller as a cell-centred
//!   [`Scalar2D`] of nearest-wall distances in metres. Computing that
//!   distance field from a mesh or a solid mask is out of scope here.
//! - `strain_magnitude` is a non-negative rate in 1/s. Callers should
//!   supply the magnitude their formulation uses (vorticity magnitude, or
//!   `sqrt(2 Sij Sij)` for the strain-rate tensor). With the latter, simple
//!   shear gives `|dU/dy|` and the k-omega production `nu_t * S^2` equals
//!   `tau_ij S_ij` for an eddy-viscosity stress `tau = 2 nu_t S`.
//! - A wall/`Region` mask, when supplied, selects excluded (solid or wall)
//!   cells. Masked cells are pinned to the model's wall value and take no
//!   part in the update, but their pinned value still enters neighbouring
//!   diffusion fluxes through the ghost-resolved stencil.
//! - Stepping is explicit Euler. The caller must choose a `dt` stable for
//!   the supplied advection velocity and diffusion coefficients; the step
//!   functions reject non-positive, grid-mismatched or non-finite input
//!   but do not substep.
//!
//! ## Spalart-Allmaras
//!
//! Standard constants: `cb1 = 0.1355`, `cb2 = 0.622`, `sigma = 2/3`,
//! `cv1 = 7.1`, `cw2 = 0.3`, `cw3 = 2`, `kappa = 0.41`. With
//! `chi = nu_tilde / nu`,
//!
//! ```text
//! fv1(chi) = chi^3 / (chi^3 + cv1^3),   fv2(chi) = 1 - chi / (1 + chi fv1)
//! nu_t    = nu_tilde * fv1(chi)
//! S_tilde = max(S + (nu_tilde / (kappa^2 d^2)) * fv2(chi), 0.3 S)
//! P       = cb1 * S_tilde * nu_tilde
//! D       = cw1 * fw * (nu_tilde / d)^2,  cw1 = cb1/kappa^2 + (1+cb2)/sigma
//! r       = nu_tilde / (S_tilde kappa^2 d^2),  g = r + cw2 (r^6 - r)
//! fw      = g * ((1 + cw3^6) / (g^6 + cw3^6))^(1/6)
//! ```
//!
//! [`SpalartAllmaras::source_terms`] returns `(production, destruction,
//! diffusion_coeff)` with destruction as a positive magnitude (net source
//! is `production - destruction`) and
//! `diffusion_coeff = (nu + nu_tilde) / sigma`, neglecting the
//! `cb2 |grad nu_tilde|^2` term of the exact diffusion operator.
//!
//! ## k-omega SST (Wilcox set, Menter blending)
//!
//! Published Wilcox 2006 constants are stored in [`KOomegaSst`]. The inner
//! (near-wall) set is `alpha1 = 5/9`, `beta1 = 0.075`, `sigma_k1 = 0.85`,
//! `sigma_w1 = 0.5`; the outer set is `alpha2 = 0.44`, `beta2 = 0.0828`,
//! `sigma_k2 = 1.0`, `sigma_w2 = 0.856`, with `a1 = 0.31`,
//! `kappa = 0.41` and `beta_star = 0.09`.
//!
//! Blending uses the standard Menter functions with the cross-diffusion
//! term `2 (1 - F1) sigma_w2 (1/omega) grad(k).grad(omega)` omitted (it
//! needs field gradients and is documented as dropped, including dropping
//! its `4 sqrt(k) / (CD d^2)` cap inside `arg1`):
//!
//! ```text
//! arg1 = max(sqrt(k) / (beta_star omega d), 500 nu / (d^2 omega))
//! F1   = tanh(arg1^4)
//! arg2 = max(2 sqrt(k) / (beta_star omega d), 500 nu / (d^2 omega))
//! F2   = tanh(arg2^2)
//! nu_t = a1 k / max(a1 omega, S F2)   (Bradshaw limiter, hence nu_t <= k/omega)
//! ```
//!
//! Coefficients blend as `phi = F1 phi1 + (1 - F1) phi2`. The production
//! terms are `Pk_prod = min(nu_t S^2, production_limiter * beta_star k omega)`
//! (default limiter 10, the usual stagnation-point cap) and the Menter SST
//! omega production `Pw_prod = alpha (omega / k) Pk_prod`, with `k` and `omega`
//! floored at the model's positivity floors and the ratio guarded at zero so
//! `Pw_prod` stays finite; destructions are `beta_star k omega` and
//! `beta omega^2`. Using the limited `Pk_prod` in `Pw_prod` is what makes the
//! omega production consistent with the `k` production once either the
//! production limiter or the Bradshaw limiter is active; in the unlimited
//! `nu_t = k/omega` shear equilibrium it reduces to `alpha S^2`.
//! [`KOomegaSst::production_terms`] returns those productions, while
//! [`KOomegaSst::source_terms`] returns the net sources
//! `(Pk_prod - beta_star k omega, Pw_prod - beta omega^2, nu_t)` that the
//! stepper applies, so a homogeneous equilibrium is a sign change of the
//! returned net omega source. The stepper's diffusion coefficients are
//! `nu + sigma_k nu_t` and `nu + sigma_w nu_t` (blended sigmas;
//! see [`KOomegaSst::diffusion_coeffs`]).
//!
//! [`KOomegaSst::eddy_viscosity`] has no wall distance or molecular
//! viscosity in its signature, so it applies the same Bradshaw limiter with
//! `F2 = 1`; use [`KOomegaSst::eddy_viscosity_at`] for the full `F2` form.

use crate::field::{FaceVector2D, Scalar2D};
use crate::grid::{Grid2D, Region};

/// Why a turbulence step could not be carried out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TurbulenceError {
    /// `dt` was zero or negative.
    NonPositiveDt,
    /// `dt` was NaN or infinite.
    NonFiniteDt,
    /// A field was sampled on a different grid than the transported state.
    GridMismatch,
    /// A coefficient or field value violated its physical domain.
    InvalidProperty(&'static str),
}

impl std::fmt::Display for TurbulenceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TurbulenceError::NonPositiveDt => write!(f, "time step must be positive"),
            TurbulenceError::NonFiniteDt => write!(f, "time step must be finite"),
            TurbulenceError::GridMismatch => {
                write!(f, "turbulence fields do not share the state's grid")
            }
            TurbulenceError::InvalidProperty(message) => {
                write!(f, "invalid turbulence input: {message}")
            }
        }
    }
}

impl std::error::Error for TurbulenceError {}

/// Optional transport inputs shared by the stepping functions.
#[derive(Clone, Copy, Debug, Default)]
pub struct TurbulenceStepOptions<'a> {
    /// Face velocity used for upwind advection; `None` means no advection.
    pub velocity: Option<&'a FaceVector2D>,
    /// Excluded wall/solid cells pinned to the model's wall value.
    pub wall_mask: Option<&'a Region>,
}

impl<'a> TurbulenceStepOptions<'a> {
    /// No advection and no wall mask.
    pub fn new() -> Self {
        Self {
            velocity: None,
            wall_mask: None,
        }
    }

    /// Uses `velocity` for upwind advection of the transported scalar.
    pub fn with_velocity(mut self, velocity: &'a FaceVector2D) -> Self {
        self.velocity = Some(velocity);
        self
    }

    /// Pins `wall_mask` cells to the model's wall value during the step.
    pub fn with_wall_mask(mut self, wall_mask: &'a Region) -> Self {
        self.wall_mask = Some(wall_mask);
        self
    }
}

fn nonneg(value: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

fn positive_or(value: f64, fallback: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        fallback
    }
}

fn check_dt(dt: f64) -> Result<(), TurbulenceError> {
    if !dt.is_finite() {
        return Err(TurbulenceError::NonFiniteDt);
    }
    if dt <= 0.0 {
        return Err(TurbulenceError::NonPositiveDt);
    }
    Ok(())
}

fn check_cell_field(
    field: &Scalar2D,
    grid: &Grid2D,
    role: &'static str,
) -> Result<(), TurbulenceError> {
    if field.location() != crate::grid::Location::Cell || !field.on_grid(grid) {
        return Err(TurbulenceError::GridMismatch);
    }
    if !field.max_abs().is_finite() {
        return Err(TurbulenceError::InvalidProperty(role));
    }
    Ok(())
}

fn check_options(options: TurbulenceStepOptions<'_>, grid: &Grid2D) -> Result<(), TurbulenceError> {
    if let Some(velocity) = options.velocity
        && (!velocity.x.on_grid(grid) || !velocity.y.on_grid(grid))
    {
        return Err(TurbulenceError::GridMismatch);
    }
    if let Some(mask) = options.wall_mask
        && !mask.matches(grid)
    {
        return Err(TurbulenceError::GridMismatch);
    }
    Ok(())
}

/// Diffusion-plus-advection tendency `div(D grad phi) - div(u phi)`.
///
/// Diffusion uses the arithmetic mean of the two cell diffusivities on
/// each face, so a face coefficient is shared by its two cells. Advection,
/// when supplied, is [`Scalar2D::advect_upwind`].
fn scalar_tendency(
    field: &Scalar2D,
    diffusion: &Scalar2D,
    velocity: Option<&FaceVector2D>,
) -> Scalar2D {
    let grid = field.grid().clone();
    let mut phi = field.clone();
    phi.apply_boundary();
    let mut coeff = diffusion.clone();
    coeff.apply_boundary();
    let (dx, dy) = (grid.dx(), grid.dy());
    let mut out = Scalar2D::cell(grid.clone());
    for j in 0..grid.ny() {
        for i in 0..grid.nx() {
            let (ii, jj) = (i as isize, j as isize);
            let p = phi.value(ii, jj);
            let d = coeff.value(ii, jj);
            let de = 0.5 * (d + coeff.value(ii + 1, jj));
            let dw = 0.5 * (d + coeff.value(ii - 1, jj));
            let dn = 0.5 * (d + coeff.value(ii, jj + 1));
            let ds = 0.5 * (d + coeff.value(ii, jj - 1));
            let diff = (de * (phi.value(ii + 1, jj) - p) - dw * (p - phi.value(ii - 1, jj)))
                / (dx * dx)
                + (dn * (phi.value(ii, jj + 1) - p) - ds * (p - phi.value(ii, jj - 1))) / (dy * dy);
            out.set_value(i, j, diff);
        }
    }
    if let Some(velocity) = velocity {
        let adv = field.advect_upwind(velocity);
        for j in 0..grid.ny() {
            for i in 0..grid.nx() {
                let v = out.value(i as isize, j as isize) + adv.value(i as isize, j as isize);
                out.set_value(i, j, v);
            }
        }
    }
    out.set_bounds(field.bounds());
    out
}

/// One explicit step of a transported scalar with per-cell diffusion, a
/// per-cell net source, optional upwind advection and a positivity floor.
///
/// This is the shared stepping helper behind both closures: each model
/// builds its `diffusion` and `source` fields from the old state and then
/// calls this function, so diffusion, advection, clamping and masking are
/// identical across models. Masked (`wall_mask`) cells are pinned to
/// `wall_value` before fluxes are formed and again after the update; all
/// other cells are clamped to at least `floor` after the update.
///
/// # Errors
///
/// Rejects a non-positive or non-finite `dt`, mismatched grids, a negative
/// or non-finite floor, wall value or diffusion coefficient, and a step
/// that would produce a non-finite value.
#[allow(clippy::too_many_arguments)]
pub fn advance_scalar(
    field: &mut Scalar2D,
    diffusion: &Scalar2D,
    source: &Scalar2D,
    dt: f64,
    velocity: Option<&FaceVector2D>,
    floor: f64,
    wall_mask: Option<&Region>,
    wall_value: f64,
) -> Result<(), TurbulenceError> {
    check_dt(dt)?;
    let grid = field.grid().clone();
    check_cell_field(field, &grid, "transported field must be finite")?;
    check_cell_field(diffusion, &grid, "diffusion field must be finite")?;
    check_cell_field(source, &grid, "source field must be finite")?;
    check_options(
        TurbulenceStepOptions {
            velocity,
            wall_mask,
        },
        &grid,
    )?;
    if !floor.is_finite() || floor < 0.0 {
        return Err(TurbulenceError::InvalidProperty(
            "floor must be non-negative and finite",
        ));
    }
    if !wall_value.is_finite() {
        return Err(TurbulenceError::InvalidProperty(
            "wall value must be finite",
        ));
    }
    for (i, j) in grid.iter_cells() {
        let d = diffusion.value(i as isize, j as isize);
        if !d.is_finite() || d < 0.0 {
            return Err(TurbulenceError::InvalidProperty(
                "diffusion must be non-negative and finite",
            ));
        }
    }
    if let Some(mask) = wall_mask {
        for (i, j) in grid.iter_cells() {
            if mask.contains(i, j) {
                field.set_value(i, j, wall_value);
            }
        }
        field.apply_boundary();
    }
    let tendency = scalar_tendency(field, diffusion, velocity);
    let mut updated = Vec::with_capacity(grid.cell_count());
    for (i, j) in grid.iter_cells() {
        let net = tendency.value(i as isize, j as isize) + source.value(i as isize, j as isize);
        let value = field.value(i as isize, j as isize) + dt * net;
        if !value.is_finite() {
            return Err(TurbulenceError::InvalidProperty(
                "explicit step produced a non-finite value; reduce dt",
            ));
        }
        updated.push(value.max(floor));
    }
    for (i, j) in grid.iter_cells() {
        field.set_value(i, j, updated[grid.flat_index(i, j)]);
    }
    if let Some(mask) = wall_mask {
        for (i, j) in grid.iter_cells() {
            if mask.contains(i, j) {
                field.set_value(i, j, wall_value);
            }
        }
    }
    field.apply_boundary();
    Ok(())
}

/// Spalart-Allmaras closure constants and pointwise source terms.
///
/// `nu` is the molecular kinematic viscosity in m²/s. All other fields
/// carry the published constants by default; see [`SpalartAllmaras::new`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpalartAllmaras {
    /// Molecular kinematic viscosity `nu` in m²/s.
    pub nu: f64,
    /// Production constant `cb1` (published 0.1355).
    pub cb1: f64,
    /// Cross-diffusion constant `cb2` (published 0.622); retained for
    /// completeness, the diffusion coefficient used here neglects its term.
    pub cb2: f64,
    /// Diffusion constant `sigma` (published 2/3).
    pub sigma: f64,
    /// Damping constant `cv1` (published 7.1).
    pub cv1: f64,
    /// Destruction-function constant `cw2` (published 0.3).
    pub cw2: f64,
    /// Destruction-function constant `cw3` (published 2).
    pub cw3: f64,
    /// Von Karman constant `kappa` (published 0.41).
    pub kappa: f64,
}

impl Default for SpalartAllmaras {
    /// Air-like molecular viscosity `nu = 1e-5` m²/s with published constants.
    fn default() -> Self {
        Self::new(1.0e-5)
    }
}

impl SpalartAllmaras {
    /// Published constants with molecular kinematic viscosity `nu` in m²/s.
    pub fn new(nu: f64) -> Self {
        Self {
            nu,
            cb1: 0.1355,
            cb2: 0.622,
            sigma: 2.0 / 3.0,
            cv1: 7.1,
            cw2: 0.3,
            cw3: 2.0,
            kappa: 0.41,
        }
    }

    /// Alias for [`SpalartAllmaras::new`] (published constants).
    pub fn published(nu: f64) -> Self {
        Self::new(nu)
    }

    fn validate(&self) -> Result<(), TurbulenceError> {
        let ok = self.nu.is_finite()
            && self.nu >= 0.0
            && self.cb1.is_finite()
            && self.cb2.is_finite()
            && self.sigma.is_finite()
            && self.sigma > 0.0
            && self.cv1.is_finite()
            && self.cv1 >= 0.0
            && self.cw2.is_finite()
            && self.cw3.is_finite()
            && self.kappa.is_finite()
            && self.kappa > 0.0;
        if ok {
            Ok(())
        } else {
            Err(TurbulenceError::InvalidProperty(
                "Spalart-Allmaras constants must be finite with nu, cv1 >= 0 and sigma, kappa > 0",
            ))
        }
    }

    /// Variable ratio `chi = nu_tilde / nu`.
    pub fn chi(&self, nu_tilde: f64) -> f64 {
        let nt = nonneg(nu_tilde);
        if nt == 0.0 {
            0.0
        } else if self.nu.is_finite() && self.nu > 0.0 {
            nt / self.nu
        } else {
            f64::INFINITY
        }
    }

    /// Damping function `fv1(chi) = chi^3 / (chi^3 + cv1^3)`.
    ///
    /// Evaluated in the algebraically identical stable form
    /// `1 / (1 + (cv1/chi)^3)` so large `chi` does not overflow.
    pub fn fv1(&self, chi: f64) -> f64 {
        if chi.is_nan() || chi <= 0.0 {
            return 0.0;
        }
        if chi.is_infinite() {
            return 1.0;
        }
        let cv1 = if self.cv1.is_finite() && self.cv1 >= 0.0 {
            self.cv1
        } else {
            7.1
        };
        let r = cv1 / chi;
        1.0 / (1.0 + r * r * r)
    }

    /// Damping function `fv2(chi) = 1 - chi / (1 + chi fv1(chi))`.
    ///
    /// Evaluated as `1 - 1 / (fv1 + 1/chi)`, which is the same expression.
    /// Negative for `chi` between about 1 and 18, in the buffer layer.
    pub fn fv2(&self, chi: f64) -> f64 {
        if chi.is_nan() || chi <= 0.0 {
            return 1.0;
        }
        if chi.is_infinite() {
            return 0.0;
        }
        let denom = self.fv1(chi) + 1.0 / chi;
        if denom <= 0.0 || !denom.is_finite() {
            1.0
        } else {
            1.0 - 1.0 / denom
        }
    }

    /// Eddy (modified) viscosity `nu_t = nu_tilde * fv1(chi)`.
    pub fn nut(&self, nu_tilde: f64) -> f64 {
        let nt = nonneg(nu_tilde);
        nt * self.fv1(self.chi(nt))
    }

    /// Alias for [`SpalartAllmaras::nut`].
    pub fn eddy_viscosity(&self, nu_tilde: f64) -> f64 {
        self.nut(nu_tilde)
    }

    /// Destruction constant `cw1 = cb1/kappa^2 + (1 + cb2)/sigma`.
    pub fn cw1(&self) -> f64 {
        let kappa = positive_or(self.kappa, 0.41);
        let sigma = positive_or(self.sigma, 2.0 / 3.0);
        self.cb1 / (kappa * kappa) + (1.0 + self.cb2) / sigma
    }

    /// Modified strain magnitude
    /// `S_tilde = S + (nu_tilde / (kappa^2 d^2)) fv2`, at least `0.3 S`.
    ///
    /// The lower bound is the one the authors of the model recommend, since a
    /// negative `fv2` could otherwise turn production negative.
    /// A non-positive or non-finite wall distance disables the wall term
    /// (the strain magnitude alone is returned); masked wall cells are
    /// handled by the stepper, not here.
    pub fn modified_strain_magnitude(
        &self,
        nu_tilde: f64,
        strain_magnitude: f64,
        wall_distance: f64,
    ) -> f64 {
        let nt = nonneg(nu_tilde);
        let strain = nonneg(strain_magnitude);
        if !wall_distance.is_finite() || wall_distance <= 0.0 {
            return strain;
        }
        let kappa = positive_or(self.kappa, 0.41);
        let fv2 = self.fv2(self.chi(nt));
        let wall = nt / (kappa * kappa * wall_distance * wall_distance);
        (strain + wall * fv2).max(0.3 * strain)
    }

    /// Destruction function `fw` at the given state (see module formulas).
    ///
    /// The ratio `r` is capped at `1e6`; `fw` has already saturated to
    /// within round-off of `(1 + cw3^6)^(1/6)` there, and the cap only
    /// prevents overflow in `r^6` for extreme inputs.
    pub fn fw(&self, nu_tilde: f64, strain_magnitude: f64, wall_distance: f64) -> f64 {
        let nt = nonneg(nu_tilde);
        if nt == 0.0 || !wall_distance.is_finite() || wall_distance <= 0.0 {
            return 0.0;
        }
        let kappa = positive_or(self.kappa, 0.41);
        let cw3 = if self.cw3.is_finite() && self.cw3 >= 0.0 {
            self.cw3
        } else {
            2.0
        };
        let cw2 = if self.cw2.is_finite() { self.cw2 } else { 0.3 };
        let s_tilde = self.modified_strain_magnitude(nu_tilde, strain_magnitude, wall_distance);
        let kd2 = kappa * kappa * wall_distance * wall_distance;
        let r = if s_tilde > 0.0 {
            (nt / (s_tilde * kd2)).min(1.0e6)
        } else {
            1.0e6
        };
        let g = r + cw2 * (r.powi(6) - r);
        if g <= 0.0 || !g.is_finite() {
            return (1.0 + cw3.powi(6)).powf(1.0 / 6.0);
        }
        let fw = g * ((1.0 + cw3.powi(6)) / (g.powi(6) + cw3.powi(6))).powf(1.0 / 6.0);
        if fw.is_finite() {
            fw
        } else {
            (1.0 + cw3.powi(6)).powf(1.0 / 6.0)
        }
    }

    /// Instantaneous `(production, destruction, diffusion_coeff)`.
    ///
    /// Destruction is a positive magnitude, so the net source is
    /// `production - destruction`, and
    /// `diffusion_coeff = (nu + nu_tilde) / sigma` (the `cb2` gradient term
    /// is neglected; see the module documentation). Negative or
    /// non-finite transported/strain inputs are treated as zero, and a
    /// non-positive wall distance disables the wall terms.
    pub fn source_terms(
        &self,
        nu_tilde: f64,
        strain_magnitude: f64,
        wall_distance: f64,
    ) -> (f64, f64, f64) {
        let nt = nonneg(nu_tilde);
        let strain = nonneg(strain_magnitude);
        let cb1 = if self.cb1.is_finite() {
            self.cb1
        } else {
            0.1355
        };
        let s_tilde = self.modified_strain_magnitude(nt, strain, wall_distance);
        let production = cb1 * s_tilde * nt;
        let destruction = if wall_distance.is_finite() && wall_distance > 0.0 {
            self.cw1() * self.fw(nt, strain, wall_distance) * (nt / wall_distance).powi(2)
        } else {
            0.0
        };
        let sigma = positive_or(self.sigma, 2.0 / 3.0);
        let nu = nonneg(self.nu);
        (production, destruction, (nu + nt) / sigma)
    }

    /// Cell-centred eddy-viscosity field `nu_t = nu_tilde fv1` on the same
    /// grid as `nu_tilde`, for callers to feed into their own flow or
    /// transport viscosity (see the module scope boundary).
    pub fn eddy_viscosity_field(&self, nu_tilde: &Scalar2D) -> Scalar2D {
        let grid = nu_tilde.grid().clone();
        let mut out = Scalar2D::cell(grid);
        for (i, j) in nu_tilde.grid().iter_cells() {
            out.set_value(i, j, self.nut(nu_tilde.value(i as isize, j as isize)));
        }
        out.set_bounds(nu_tilde.bounds());
        out
    }

    /// One explicit step of `nu_tilde` on its grid.
    ///
    /// `strain` and `wall_distance` are caller-supplied cell fields (see the
    /// module conventions); `wall_distance` is not computed here. Masked
    /// cells are pinned to `nu_tilde = 0` and all other cells are clamped
    /// to `nu_tilde >= 0`. The model holds only constants, hence `&self`.
    ///
    /// # Errors
    ///
    /// Rejects an invalid `dt`, mismatched or non-finite fields, negative
    /// strain or wall distance, and invalid closure constants.
    pub fn step(
        &self,
        nu_tilde: &mut Scalar2D,
        strain: &Scalar2D,
        wall_distance: &Scalar2D,
        dt: f64,
        options: TurbulenceStepOptions<'_>,
    ) -> Result<(), TurbulenceError> {
        check_dt(dt)?;
        self.validate()?;
        let grid = nu_tilde.grid().clone();
        check_cell_field(nu_tilde, &grid, "nu_tilde field must be finite")?;
        check_cell_field(strain, &grid, "strain field must be finite")?;
        check_cell_field(wall_distance, &grid, "wall distance field must be finite")?;
        check_options(options, &grid)?;
        let mut source = Scalar2D::cell(grid.clone());
        let mut diffusion = Scalar2D::cell(grid.clone());
        for (i, j) in grid.iter_cells() {
            let (ii, jj) = (i as isize, j as isize);
            let s = strain.value(ii, jj);
            let d = wall_distance.value(ii, jj);
            if s < 0.0 || d < 0.0 {
                return Err(TurbulenceError::InvalidProperty(
                    "strain magnitude and wall distance must be non-negative",
                ));
            }
            let (production, destruction, coeff) = self.source_terms(nu_tilde.value(ii, jj), s, d);
            source.set_value(i, j, production - destruction);
            diffusion.set_value(i, j, coeff);
        }
        advance_scalar(
            nu_tilde,
            &diffusion,
            &source,
            dt,
            options.velocity,
            0.0,
            options.wall_mask,
            0.0,
        )
    }
}

/// k-omega SST closure constants (Wilcox 2006 set, Menter blending).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KOomegaSst {
    /// Inner blending constant `alpha1` (5/9).
    pub alpha1: f64,
    /// Inner destruction constant `beta1` (0.075).
    pub beta1: f64,
    /// Inner `k` diffusion constant `sigma_k1` (0.85).
    pub sigma_k1: f64,
    /// Inner `omega` diffusion constant `sigma_w1` (0.5).
    pub sigma_w1: f64,
    /// Outer blending constant `alpha2` (0.44).
    pub alpha2: f64,
    /// Outer destruction constant `beta2` (0.0828).
    pub beta2: f64,
    /// Outer `k` diffusion constant `sigma_k2` (1.0).
    pub sigma_k2: f64,
    /// Outer `omega` diffusion constant `sigma_w2` (0.856).
    pub sigma_w2: f64,
    /// Bradshaw limiter constant `a1` (0.31).
    pub a1: f64,
    /// Von Karman constant `kappa` (0.41); part of the published set,
    /// retained alongside the constants the simplified pointwise
    /// blending above actually consumes.
    pub kappa: f64,
    /// `k` destruction constant `beta_star` (0.09).
    pub beta_star: f64,
    /// Cap on `k` production as a multiple of `beta_star k omega`
    /// (default 10); a non-finite value disables the cap pointwise.
    pub production_limiter: f64,
    /// Positivity floor applied to `k` after each step (default 1e-12).
    pub k_floor: f64,
    /// Positivity floor applied to `omega` after each step, and the guard
    /// against division by zero omega pointwise (default 1e-12).
    pub omega_floor: f64,
}

/// Alias with the conventional capitalisation.
pub type KOmegaSst = KOomegaSst;

#[derive(Clone, Copy, Debug)]
struct Blended {
    f2: f64,
    alpha: f64,
    beta: f64,
    sigma_k: f64,
    sigma_w: f64,
}

impl KOomegaSst {
    /// Published Wilcox 2006 / Menter SST constants.
    pub fn new() -> Self {
        Self {
            alpha1: 5.0 / 9.0,
            beta1: 0.075,
            sigma_k1: 0.85,
            sigma_w1: 0.5,
            alpha2: 0.44,
            beta2: 0.0828,
            sigma_k2: 1.0,
            sigma_w2: 0.856,
            a1: 0.31,
            kappa: 0.41,
            beta_star: 0.09,
            production_limiter: 10.0,
            k_floor: 1.0e-12,
            omega_floor: 1.0e-12,
        }
    }

    fn validate(&self) -> Result<(), TurbulenceError> {
        let fields = [
            self.alpha1,
            self.beta1,
            self.sigma_k1,
            self.sigma_w1,
            self.alpha2,
            self.beta2,
            self.sigma_k2,
            self.sigma_w2,
            self.a1,
            self.kappa,
            self.beta_star,
            self.k_floor,
            self.omega_floor,
        ];
        let production_ok = self.production_limiter > 0.0 && !self.production_limiter.is_nan();
        let ok = fields.iter().all(|v| v.is_finite())
            && self.sigma_k1 > 0.0
            && self.sigma_w1 > 0.0
            && self.sigma_k2 > 0.0
            && self.sigma_w2 > 0.0
            && self.a1 > 0.0
            && self.beta_star > 0.0
            && self.kappa > 0.0
            && self.k_floor >= 0.0
            && self.omega_floor >= 0.0
            && production_ok;
        if ok {
            Ok(())
        } else {
            Err(TurbulenceError::InvalidProperty(
                "k-omega SST constants must be finite with positive sigmas, a1, beta_star, kappa and limiter",
            ))
        }
    }

    fn beta_star_clean(&self) -> f64 {
        positive_or(self.beta_star, 0.09)
    }

    fn omega_effective(&self, omega: f64) -> f64 {
        if omega.is_finite() && omega > 0.0 {
            omega
        } else {
            positive_or(self.omega_floor, 1.0e-12)
        }
    }

    /// Blending function `F1 = tanh(arg1^4)` (see module documentation).
    ///
    /// At a non-positive wall distance the inner (near-wall) value 1 is
    /// returned; a zero omega with positive `k` also gives the inner limit.
    pub fn blending_f1(&self, k: f64, omega: f64, wall_distance: f64, nu: f64) -> f64 {
        let kk = nonneg(k);
        let om = if omega.is_finite() && omega > 0.0 {
            omega
        } else {
            0.0
        };
        if !wall_distance.is_finite() || wall_distance <= 0.0 {
            return 1.0;
        }
        if om == 0.0 {
            return if kk > 0.0 { 1.0 } else { 0.0 };
        }
        let arg_a = if kk > 0.0 {
            kk.sqrt() / (self.beta_star_clean() * om * wall_distance)
        } else {
            0.0
        };
        let arg_b = 500.0 * nonneg(nu) / (wall_distance * wall_distance * om);
        let arg = arg_a.max(arg_b);
        let arg2 = arg * arg;
        let f = (arg2 * arg2).tanh();
        if f.is_finite() {
            f.clamp(0.0, 1.0)
        } else {
            1.0
        }
    }

    /// Blending function `F2 = tanh(arg2^2)` (see module documentation).
    pub fn blending_f2(&self, k: f64, omega: f64, wall_distance: f64, nu: f64) -> f64 {
        let kk = nonneg(k);
        let om = if omega.is_finite() && omega > 0.0 {
            omega
        } else {
            0.0
        };
        if !wall_distance.is_finite() || wall_distance <= 0.0 {
            return 1.0;
        }
        if om == 0.0 {
            return if kk > 0.0 { 1.0 } else { 0.0 };
        }
        let arg_a = if kk > 0.0 {
            2.0 * kk.sqrt() / (self.beta_star_clean() * om * wall_distance)
        } else {
            0.0
        };
        let arg_b = 500.0 * nonneg(nu) / (wall_distance * wall_distance * om);
        let arg = arg_a.max(arg_b);
        let f = (arg * arg).tanh();
        if f.is_finite() {
            f.clamp(0.0, 1.0)
        } else {
            1.0
        }
    }

    fn blended(&self, k: f64, omega: f64, wall_distance: f64, nu: f64) -> Blended {
        let f1 = self.blending_f1(k, omega, wall_distance, nu);
        let f2 = self.blending_f2(k, omega, wall_distance, nu);
        let mix = |inner: f64, outer: f64| f1 * inner + (1.0 - f1) * outer;
        Blended {
            f2,
            alpha: mix(self.alpha1, self.alpha2),
            beta: mix(self.beta1, self.beta2),
            sigma_k: mix(self.sigma_k1, self.sigma_k2),
            sigma_w: mix(self.sigma_w1, self.sigma_w2),
        }
    }

    fn eddy_from_f2(&self, k: f64, omega: f64, strain_magnitude: f64, f2: f64) -> f64 {
        let kk = nonneg(k);
        if kk == 0.0 {
            return 0.0;
        }
        let om = self.omega_effective(omega);
        let a1 = positive_or(self.a1, 0.31);
        let strain = nonneg(strain_magnitude);
        let denom = (a1 * om).max(strain * f2.clamp(0.0, 1.0));
        if denom <= 0.0 {
            return kk / om;
        }
        (a1 * kk / denom).min(kk / om)
    }

    /// Eddy viscosity with the Bradshaw limiter at `F2 = 1`:
    /// `a1 k / max(a1 omega, S)`, hence `k / omega` for small strain and
    /// at most `k / omega` always. No wall distance or `nu` is available in
    /// this signature; use [`KOomegaSst::eddy_viscosity_at`] for full `F2`.
    pub fn eddy_viscosity(&self, k: f64, omega: f64, strain_magnitude: f64) -> f64 {
        self.eddy_from_f2(k, omega, strain_magnitude, 1.0)
    }

    /// Eddy viscosity with the full `F2` limiter at the given wall
    /// distance and molecular viscosity.
    pub fn eddy_viscosity_at(
        &self,
        k: f64,
        omega: f64,
        strain_magnitude: f64,
        wall_distance: f64,
        nu: f64,
    ) -> f64 {
        let f2 = self.blending_f2(k, omega, wall_distance, nu);
        self.eddy_from_f2(k, omega, strain_magnitude, f2)
    }

    /// Production terms `(Pk_prod, Pw_prod, nu_t)` before destruction.
    ///
    /// `Pk_prod = min(nu_t S^2, production_limiter * beta_star k omega)` and
    /// `Pw_prod = alpha (omega / k) Pk_prod` with blended `alpha` and the
    /// `F2`-limited `nu_t`. The `omega / k` ratio uses the model's `k` floor
    /// (or `1e-12` if a zero floor is configured); for non-positive `k` the
    /// production is zero rather than a non-finite ratio.
    pub fn production_terms(
        &self,
        k: f64,
        omega: f64,
        strain_magnitude: f64,
        wall_distance: f64,
        nu: f64,
    ) -> (f64, f64, f64) {
        let kk = nonneg(k);
        let om = self.omega_effective(omega);
        let strain = nonneg(strain_magnitude);
        let blended = self.blended(k, omega, wall_distance, nu);
        let nu_t = self.eddy_from_f2(kk, om, strain, blended.f2);
        let pk_raw = nu_t * strain * strain;
        let pk_prod = if self.production_limiter.is_finite() && self.production_limiter > 0.0 {
            pk_raw.min(self.production_limiter * self.beta_star_clean() * kk * om)
        } else {
            pk_raw
        };
        let k_floor = positive_or(self.k_floor, 1.0e-12);
        let pw_prod = if kk > 0.0 {
            blended.alpha * (om / kk.max(k_floor)) * pk_prod
        } else {
            0.0
        };
        (pk_prod, pw_prod, nu_t)
    }

    /// Net source terms `(Pk, Pw, nu_t)` applied by the stepper:
    /// production minus destruction for each equation, i.e.
    /// `Pk = Pk_prod - beta_star k omega` and
    /// `Pw = Pw_prod - beta omega^2` with blended `beta`.
    pub fn source_terms(
        &self,
        k: f64,
        omega: f64,
        strain_magnitude: f64,
        wall_distance: f64,
        nu: f64,
    ) -> (f64, f64, f64) {
        let (pk_prod, pw_prod, nu_t) =
            self.production_terms(k, omega, strain_magnitude, wall_distance, nu);
        let blended = self.blended(k, omega, wall_distance, nu);
        let kk = nonneg(k);
        let om = self.omega_effective(omega);
        let pk = pk_prod - self.beta_star_clean() * kk * om;
        let pw = pw_prod - blended.beta * om * om;
        (pk, pw, nu_t)
    }

    /// Stepper diffusion coefficients `(D_k, D_omega, nu_t)` with
    /// `D_k = nu + sigma_k nu_t` and `D_omega = nu + sigma_w nu_t`
    /// using blended sigmas.
    pub fn diffusion_coeffs(
        &self,
        k: f64,
        omega: f64,
        strain_magnitude: f64,
        wall_distance: f64,
        nu: f64,
    ) -> (f64, f64, f64) {
        let blended = self.blended(k, omega, wall_distance, nu);
        let nu_t = self.eddy_viscosity_at(k, omega, strain_magnitude, wall_distance, nu);
        let nu_clean = nonneg(nu);
        let dk = nu_clean + positive_or(blended.sigma_k, 1.0) * nu_t;
        let dw = nu_clean + positive_or(blended.sigma_w, 1.0) * nu_t;
        (dk, dw, nu_t)
    }

    /// Cell-centred eddy-viscosity field from `k`, `omega`, `strain` and
    /// `wall_distance` cell fields at molecular viscosity `nu`, for
    /// callers to feed into their own viscosity (see the module scope
    /// boundary). Uses the full `F2` limiter.
    pub fn eddy_viscosity_field(
        &self,
        k: &Scalar2D,
        omega: &Scalar2D,
        strain: &Scalar2D,
        wall_distance: &Scalar2D,
        nu: f64,
    ) -> Scalar2D {
        let grid = k.grid().clone();
        let mut out = Scalar2D::cell(grid.clone());
        for (i, j) in grid.iter_cells() {
            let (ii, jj) = (i as isize, j as isize);
            let value = self.eddy_viscosity_at(
                k.value(ii, jj),
                omega.value(ii, jj),
                strain.value(ii, jj),
                wall_distance.value(ii, jj),
                nu,
            );
            out.set_value(i, j, value);
        }
        out.set_bounds(k.bounds());
        out
    }

    /// One explicit coupled step of `k` and `omega`.
    ///
    /// Both net sources and diffusion coefficients are formed from the old
    /// fields before either field is advanced (via [`advance_scalar`]), so
    /// the step is explicit in both equations. Results are clamped to
    /// `k >= k_floor` and `omega >= omega_floor`; masked cells are pinned
    /// to those floors. `nu` is the molecular kinematic viscosity.
    ///
    /// # Errors
    ///
    /// Rejects an invalid `dt`, mismatched or non-finite fields, negative
    /// strain, wall distance or `nu`, and invalid closure constants.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &self,
        k: &mut Scalar2D,
        omega: &mut Scalar2D,
        strain: &Scalar2D,
        wall_distance: &Scalar2D,
        nu: f64,
        dt: f64,
        options: TurbulenceStepOptions<'_>,
    ) -> Result<(), TurbulenceError> {
        check_dt(dt)?;
        if !nu.is_finite() || nu < 0.0 {
            return Err(TurbulenceError::InvalidProperty(
                "molecular viscosity must be non-negative and finite",
            ));
        }
        self.validate()?;
        let grid = k.grid().clone();
        check_cell_field(k, &grid, "k field must be finite")?;
        check_cell_field(omega, &grid, "omega field must be finite")?;
        check_cell_field(strain, &grid, "strain field must be finite")?;
        check_cell_field(wall_distance, &grid, "wall distance field must be finite")?;
        check_options(options, &grid)?;
        let mut source_k = Scalar2D::cell(grid.clone());
        let mut source_w = Scalar2D::cell(grid.clone());
        let mut diff_k = Scalar2D::cell(grid.clone());
        let mut diff_w = Scalar2D::cell(grid.clone());
        for (i, j) in grid.iter_cells() {
            let (ii, jj) = (i as isize, j as isize);
            let s = strain.value(ii, jj);
            let d = wall_distance.value(ii, jj);
            if s < 0.0 || d < 0.0 {
                return Err(TurbulenceError::InvalidProperty(
                    "strain magnitude and wall distance must be non-negative",
                ));
            }
            let kk = k.value(ii, jj);
            let om = omega.value(ii, jj);
            let (pk, pw, _) = self.source_terms(kk, om, s, d, nu);
            let (dk, dw, _) = self.diffusion_coeffs(kk, om, s, d, nu);
            source_k.set_value(i, j, pk);
            source_w.set_value(i, j, pw);
            diff_k.set_value(i, j, dk);
            diff_w.set_value(i, j, dw);
        }
        advance_scalar(
            k,
            &diff_k,
            &source_k,
            dt,
            options.velocity,
            self.k_floor,
            options.wall_mask,
            self.k_floor,
        )?;
        advance_scalar(
            omega,
            &diff_w,
            &source_w,
            dt,
            options.velocity,
            self.omega_floor,
            options.wall_mask,
            self.omega_floor,
        )
    }
}

impl Default for KOomegaSst {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::{KOomegaSst, SpalartAllmaras, TurbulenceStepOptions, advance_scalar};
    use crate::field::Scalar2D;
    use crate::grid::{Grid2D, Location, Region};

    fn uniform(grid: &Grid2D, value: f64) -> Scalar2D {
        Scalar2D::constant(grid.clone(), Location::Cell, value)
    }

    #[test]
    fn sa_fv1_at_chi_one_matches_analytic_value() {
        let model = SpalartAllmaras::new(1.0e-5);
        assert_eq!(model.cb1, 0.1355);
        assert_eq!(model.cb2, 0.622);
        assert!((model.sigma - 2.0 / 3.0).abs() < 1e-15);
        assert_eq!(model.cv1, 7.1);
        assert_eq!(model.cw2, 0.3);
        assert_eq!(model.cw3, 2.0);
        assert_eq!(model.kappa, 0.41);
        let expected = 1.0 / (1.0 + 7.1_f64.powi(3));
        assert!((model.fv1(1.0) - expected).abs() < 1e-15);
        assert!((expected - 0.00278).abs() < 1e-4);
        assert_eq!(model.fv1(0.0), 0.0);
        assert!((model.nut(1.0e-5) - 1.0e-5 * expected).abs() < 1e-18);
        for chi in [0.1, 1.0, 5.0, 12.0, 100.0, 1.0e6] {
            let published = 1.0 - chi / (1.0 + chi * model.fv1(chi));
            assert!((model.fv2(chi) - published).abs() < 1e-12, "fv2({chi})");
        }
        assert_eq!(model.fv2(0.0), 1.0);
        assert!(model.fv2(5.0) < -1.0);
    }

    /// With `nu_tilde = kappa u_tau y` and the strain of a constant total
    /// stress, the model is built so that `S_tilde = u_tau / (kappa y)` through
    /// the buffer and log layers.
    #[test]
    fn sa_modified_strain_follows_the_wall_layer() {
        let (nu, friction, kappa) = (1.0e-5, 0.05, 0.41);
        let model = SpalartAllmaras::new(nu);
        for wall_units in [5.0, 12.0, 30.0, 100.0] {
            let y = wall_units * nu / friction;
            let nu_tilde = kappa * friction * y;
            let strain = friction * friction / (nu + model.nut(nu_tilde));
            let modified = model.modified_strain_magnitude(nu_tilde, strain, y);
            let expected = friction / (kappa * y);
            assert!((modified / expected - 1.0).abs() < 1e-9, "y+ {wall_units}");
        }
        // Where the wall term outweighs the strain, production stays positive.
        assert_eq!(model.modified_strain_magnitude(5.0e-5, 1.0, 1.0e-4), 0.3);
    }

    /// The log layer must use the inner constants and be steady, up to the
    /// error of the grid.
    #[test]
    fn sst_keeps_the_log_layer_steady() {
        let model = KOomegaSst::new();
        let (nu, friction, kappa) = (1.0e-6, 0.05, 0.41);
        let k = friction * friction / 0.3;
        let omega = |y: f64| friction / (0.3 * kappa * y);
        for y in [0.005, 0.02, 0.05] {
            assert!(model.blending_f1(k, omega(y), y, nu) > 0.99);
            assert!(model.blending_f2(k, omega(y), y, nu) > 0.99);
            let strain = friction / (kappa * y);
            let (dk, dw, nu_t) = model.diffusion_coeffs(k, omega(y), strain, y, nu);
            assert!((dk / (nu + 0.85 * nu_t) - 1.0).abs() < 0.01);
            assert!((dw / (nu + 0.5 * nu_t) - 1.0).abs() < 0.01);
        }
        let n = 128;
        let grid = Grid2D::new(0.0, 0.01, 0.01, 0.05, 2, n).unwrap();
        let height = |j: usize| 0.01 + (j as f64 + 0.5) * grid.dy();
        let field = |f: &dyn Fn(f64) -> f64| {
            let mut out = Scalar2D::cell(grid.clone());
            for (i, j) in grid.iter_cells() {
                out.set_value(i, j, f(height(j)));
            }
            out
        };
        let (mut k_field, mut omega_field) = (field(&|_| k), field(&omega));
        let (strain, distance) = (field(&|y| friction / (kappa * y)), field(&|y| y));
        let dt = 1.0e-7;
        let options = TurbulenceStepOptions::new();
        model
            .step(
                &mut k_field,
                &mut omega_field,
                &strain,
                &distance,
                nu,
                dt,
                options,
            )
            .unwrap();
        let middle = omega(height(n / 2));
        let rate = (omega_field.value(0, n as isize / 2) - middle) / dt;
        let imbalance = rate / (0.075 * middle * middle);
        assert!(imbalance.abs() < 0.05, "{imbalance}");
    }

    #[test]
    fn sa_nut_tends_to_nu_tilde_at_large_chi() {
        let model = SpalartAllmaras::new(1.0e-5);
        let nu_tilde = 1.0;
        assert!((model.nut(nu_tilde) - nu_tilde).abs() < 1e-9 * nu_tilde);
        assert_eq!(model.nut(1.0e6), 1.0e6);
        assert_eq!(model.eddy_viscosity(nu_tilde), model.nut(nu_tilde));
        assert_eq!(model.nut(0.0), 0.0);
    }

    #[test]
    fn sa_production_is_positive_for_positive_strain() {
        let model = SpalartAllmaras::new(1.0e-3);
        let (production, destruction, coeff) = model.source_terms(1.0e-3, 10.0, 0.1);
        assert!(production > 0.0);
        assert!(destruction >= 0.0);
        let expected_coeff = (1.0e-3 + 1.0e-3) / (2.0 / 3.0);
        assert!((coeff - expected_coeff).abs() < 1e-15);
        let (p0, d0, _) = model.source_terms(0.0, 10.0, 0.1);
        assert_eq!(p0, 0.0);
        assert_eq!(d0, 0.0);
        let (pz, _, _) = model.source_terms(1.0e-3, 0.0, 0.1);
        assert!(pz >= 0.0);
    }

    #[test]
    fn ko_eddy_viscosity_is_k_over_omega_when_unlimited() {
        let model = KOomegaSst::new();
        assert_eq!(model.alpha1, 5.0 / 9.0);
        assert_eq!(model.beta_star, 0.09);
        assert_eq!(model.a1, 0.31);
        let (k, omega) = (2.0, 5.0);
        let small_strain = 1.0e-3;
        assert!((model.eddy_viscosity(k, omega, small_strain) - k / omega).abs() < 1e-12);
        assert!(
            (model.eddy_viscosity_at(k, omega, small_strain, 1.0, 1.0e-5) - k / omega).abs()
                < 1e-12
        );
        let huge_strain = 1.0e6;
        let limited = model.eddy_viscosity(k, omega, huge_strain);
        assert!(limited < k / omega);
        assert!((limited - model.a1 * k / huge_strain).abs() < 1e-12);
        for strain in [0.0, 0.1, 1.0, 10.0, 1.0e3, 1.0e6] {
            let nut = model.eddy_viscosity(k, omega, strain);
            assert!(
                nut <= k / omega,
                "strain {strain}: nut {nut} exceeds k/omega"
            );
            let nut_at = model.eddy_viscosity_at(k, omega, strain, 0.05, 1.0e-5);
            assert!(nut_at <= k / omega);
        }
    }

    #[test]
    fn ko_blending_limits_are_inner_at_wall_and_outer_far_away() {
        let model = KOomegaSst::new();
        let f1_wall = model.blending_f1(1.0, 10.0, 1.0e-4, 1.0e-5);
        let f2_wall = model.blending_f2(1.0, 10.0, 1.0e-4, 1.0e-5);
        assert!(f1_wall > 0.999);
        assert!(f2_wall > 0.999);
        let f1_far = model.blending_f1(1.0, 10.0, 100.0, 1.0e-5);
        let f2_far = model.blending_f2(1.0, 10.0, 100.0, 1.0e-5);
        assert!(f1_far < 1e-6);
        assert!(f2_far < 0.01);
    }

    #[test]
    fn ko_omega_source_flips_sign_at_predicted_equilibrium() {
        let model = KOomegaSst::new();
        let (k, strain, dist, nu) = (1.0, 10.0, 10.0, 1.0e-5);
        let omega_eq = strain * (model.alpha2 / model.beta2).sqrt();
        let (_, pw_low, _) = model.source_terms(k, 0.5 * omega_eq, strain, dist, nu);
        let (_, pw_high, _) = model.source_terms(k, 2.0 * omega_eq, strain, dist, nu);
        assert!(
            pw_low > 0.0,
            "Pw below equilibrium must be positive: {pw_low}"
        );
        assert!(
            pw_high < 0.0,
            "Pw above equilibrium must be negative: {pw_high}"
        );
        let (mut lo, mut hi) = (0.5 * omega_eq, 2.0 * omega_eq);
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            let (_, pw_mid, _) = model.source_terms(k, mid, strain, dist, nu);
            if pw_mid > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let root = 0.5 * (lo + hi);
        assert!(
            (root - omega_eq).abs() / omega_eq < 0.05,
            "root {root} vs predicted {omega_eq}"
        );
        let (pk_prod, pw_prod, nut) = model.production_terms(k, omega_eq, strain, dist, nu);
        assert!(pk_prod >= 0.0 && pw_prod > 0.0 && nut > 0.0);
        assert!(nut <= k / omega_eq);
    }

    #[test]
    fn ko_omega_production_uses_the_limited_k_production() {
        let model = KOomegaSst::new();
        // Strong strain activates the k-production limiter, so the SST omega
        // production alpha (omega/k) Pk must follow the limited Pk rather than
        // the raw alpha S^2.
        let (k, omega, strain, dist, nu) = (1.0, 5.0, 10.0, 10.0, 1.0e-5);
        let (pk_prod, pw_prod, nut) = model.production_terms(k, omega, strain, dist, nu);
        let pk_raw = nut * strain * strain;
        let cap = model.production_limiter * model.beta_star * k * omega;
        assert!(
            pk_raw > cap,
            "the fixture must activate the production limiter: raw {pk_raw}, cap {cap}"
        );
        assert!((pk_prod - cap).abs() < 1e-12, "pk_prod {pk_prod} vs {cap}");
        let alpha = model.blended(k, omega, dist, nu).alpha;
        let expected = alpha * (omega / k) * pk_prod;
        assert!(
            (pw_prod - expected).abs() < 1e-12,
            "Pw {pw_prod} vs alpha*(omega/k)*Pk {expected}"
        );
        let raw_alpha_s2 = alpha * strain * strain;
        assert!(
            pw_prod < 0.5 * raw_alpha_s2,
            "the limiter must lower Pw: {pw_prod} vs alpha S^2 {raw_alpha_s2}"
        );

        // Zero and floor-level states stay finite (safe floors).
        let (pk_zero, pw_zero, _) = model.production_terms(0.0, omega, strain, dist, nu);
        assert_eq!(pk_zero, 0.0);
        assert_eq!(pw_zero, 0.0);
        let (_, pw_small_k, _) = model.production_terms(1.0e-20, omega, strain, dist, nu);
        assert!(pw_small_k.is_finite(), "pw at tiny k = {pw_small_k}");
        let (_, pw_zero_omega, _) = model.production_terms(k, 0.0, strain, dist, nu);
        assert!(
            pw_zero_omega.is_finite(),
            "pw at zero omega = {pw_zero_omega}"
        );
    }

    #[test]
    fn sa_step_grows_uniform_field_under_constant_strain() {
        let grid = Grid2D::square(1.0, 4).unwrap();
        let model = SpalartAllmaras::new(1.0e-3);
        let mut nu_tilde = uniform(&grid, 1.0e-4);
        let strain = uniform(&grid, 10.0);
        let dist = uniform(&grid, 0.1);
        let mut previous = 1.0e-4;
        for _ in 0..10 {
            model
                .step(
                    &mut nu_tilde,
                    &strain,
                    &dist,
                    0.01,
                    TurbulenceStepOptions::new(),
                )
                .unwrap();
            let now = nu_tilde.value(1, 1);
            assert!(now > previous, "nu_tilde must grow: {previous} -> {now}");
            assert!(now.is_finite());
            previous = now;
        }
        assert_eq!(nu_tilde.value(0, 0), nu_tilde.value(3, 3));
    }

    #[test]
    fn sa_step_pins_wall_mask_cells_to_zero() {
        let grid = Grid2D::square(1.0, 4).unwrap();
        let model = SpalartAllmaras::new(1.0e-3);
        let mut nu_tilde = uniform(&grid, 1.0e-4);
        let strain = uniform(&grid, 10.0);
        let dist = uniform(&grid, 0.1);
        let mut mask = Region::empty(&grid);
        mask.insert(0, 0);
        let options = TurbulenceStepOptions::new().with_wall_mask(&mask);
        model
            .step(&mut nu_tilde, &strain, &dist, 0.01, options)
            .unwrap();
        assert_eq!(nu_tilde.value(0, 0), 0.0);
        assert!(nu_tilde.value(1, 1) > 1.0e-4);
    }

    #[test]
    fn ko_step_keeps_fields_finite_and_above_floors() {
        let grid = Grid2D::square(1.0, 4).unwrap();
        let model = KOomegaSst::new();
        let mut k = uniform(&grid, 1.0);
        let mut omega = uniform(&grid, 10.0);
        let strain = uniform(&grid, 1.0);
        let dist = uniform(&grid, 0.5);
        for _ in 0..5 {
            model
                .step(
                    &mut k,
                    &mut omega,
                    &strain,
                    &dist,
                    1.0e-5,
                    0.001,
                    TurbulenceStepOptions::new(),
                )
                .unwrap();
        }
        assert!(k.value(1, 1).is_finite() && omega.value(1, 1).is_finite());
        assert!(k.max_abs() >= model.k_floor);
        assert!(omega.value(1, 1) >= model.omega_floor);
        let nut_field = model.eddy_viscosity_field(&k, &omega, &strain, &dist, 1.0e-5);
        assert!(nut_field.value(1, 1) >= 0.0);
        assert!(nut_field.value(1, 1) <= k.value(1, 1) / omega.value(1, 1));
    }

    #[test]
    fn steps_reject_bad_dt_and_grid_mismatch() {
        let grid = Grid2D::square(1.0, 4).unwrap();
        let other = Grid2D::square(1.0, 8).unwrap();
        let model = SpalartAllmaras::new(1.0e-3);
        let mut nu_tilde = uniform(&grid, 1.0e-4);
        let strain = uniform(&grid, 10.0);
        let dist = uniform(&grid, 0.1);
        assert!(
            model
                .step(
                    &mut nu_tilde,
                    &strain,
                    &dist,
                    0.0,
                    TurbulenceStepOptions::new()
                )
                .is_err()
        );
        let wrong = uniform(&other, 10.0);
        assert!(
            model
                .step(
                    &mut nu_tilde,
                    &wrong,
                    &dist,
                    0.01,
                    TurbulenceStepOptions::new()
                )
                .is_err()
        );
        let mut field = uniform(&grid, 1.0);
        let diffusion = uniform(&grid, 0.0);
        let source = uniform(&grid, -1.0e9);
        advance_scalar(
            &mut field, &diffusion, &source, 1.0, None, 1.0e-12, None, 0.0,
        )
        .unwrap();
        assert_eq!(field.value(1, 1), 1.0e-12);
    }

    #[test]
    fn sa_eddy_viscosity_field_matches_pointwise_values() {
        let grid = Grid2D::square(1.0, 4).unwrap();
        let model = SpalartAllmaras::new(1.0e-5);
        let nu_tilde = uniform(&grid, 1.0);
        let field = model.eddy_viscosity_field(&nu_tilde);
        assert!((field.value(2, 2) - model.nut(1.0)).abs() < 1e-15);
        assert!((field.value(2, 2) - 1.0).abs() < 1e-9);
    }
}

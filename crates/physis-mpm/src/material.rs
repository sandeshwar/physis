//! Neo-Hookean elasticity: the constitutive law MPM needs for soft tissue.
//!
//! Strain energy per unit reference volume, in Lamé parameters `λ`, `μ`:
//!
//! ```text
//! ψ(F) = μ/2 (‖F‖² - 3) - μ ln J + λ/2 (ln J)²      J = det F
//! ```
//!
//! Its first Piola–Kirchhoff stress is
//! `P = μ (F - F⁻ᵀ) + λ ln(J) F⁻ᵀ`, so the Kirchhoff stress the grid sees is
//!
//! ```text
//! τ = P Fᵀ = μ (F Fᵀ - I) + λ ln J · I
//! ```
//!
//! At `F = I` the stress vanishes and `ψ = 0`, so a body released from rest is
//! in equilibrium. Small strains around `F = I` recover isotropic linear
//! elasticity, `τ ≈ 2μ ε + λ tr(ε) I`, which is what makes the measured wave
//! speed comparable with `sqrt(E/ρ)`.

use std::fmt;

use crate::mat3::Mat3;

/// Errors from building a material.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialError {
    /// Shear modulus `μ` must be positive.
    NonPositiveShear,
    /// Density `ρ` must be positive.
    NonPositiveDensity,
    /// Lamé parameters outside the stable range (`λ > -2μ/3`).
    UnstableLame,
    /// Poisson ratio must lie in `(-1, 0.5)`.
    InvalidPoissonRatio,
}

impl fmt::Display for MaterialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            MaterialError::NonPositiveShear => "shear modulus must be positive",
            MaterialError::NonPositiveDensity => "density must be positive",
            MaterialError::UnstableLame => {
                "Lamé parameters must satisfy mu > 0 and lambda > -2mu/3"
            }
            MaterialError::InvalidPoissonRatio => "Poisson ratio must lie in (-1, 0.5)",
        };
        f.write_str(text)
    }
}

impl std::error::Error for MaterialError {}

/// An isotropic neo-Hookean solid with Lamé parameters `λ`, `μ` and density `ρ`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NeoHookean {
    lambda: f64,
    mu: f64,
    density: f64,
}

impl NeoHookean {
    /// Builds a material from Lamé parameters and density, in SI units.
    pub fn new(lambda: f64, mu: f64, density: f64) -> Result<Self, MaterialError> {
        if !mu.is_finite() || mu <= 0.0 {
            return Err(MaterialError::NonPositiveShear);
        }
        if !density.is_finite() || density <= 0.0 {
            return Err(MaterialError::NonPositiveDensity);
        }
        if !lambda.is_finite() || lambda <= -2.0 * mu / 3.0 {
            return Err(MaterialError::UnstableLame);
        }
        Ok(Self {
            lambda,
            mu,
            density,
        })
    }

    /// Builds a material from Young's modulus and Poisson ratio.
    pub fn from_youngs(youngs: f64, poisson: f64, density: f64) -> Result<Self, MaterialError> {
        if !poisson.is_finite() || poisson <= -1.0 || poisson >= 0.5 {
            return Err(MaterialError::InvalidPoissonRatio);
        }
        let mu = youngs / (2.0 * (1.0 + poisson));
        let lambda = youngs * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson));
        Self::new(lambda, mu, density)
    }

    /// First Lamé parameter `λ` (Pa).
    pub fn lambda(&self) -> f64 {
        self.lambda
    }

    /// Shear modulus `μ` (Pa).
    pub fn mu(&self) -> f64 {
        self.mu
    }

    /// Density `ρ` (kg/m³).
    pub fn density(&self) -> f64 {
        self.density
    }

    /// Bulk modulus `K = λ + 2μ/3` (Pa).
    pub fn bulk_modulus(&self) -> f64 {
        self.lambda + 2.0 * self.mu / 3.0
    }

    /// Young's modulus `E = μ(3λ + 2μ)/(λ + μ)` (Pa).
    pub fn youngs_modulus(&self) -> f64 {
        self.mu * (3.0 * self.lambda + 2.0 * self.mu) / (self.lambda + self.mu)
    }

    /// Poisson ratio `ν = λ / (2(λ + μ))`.
    pub fn poisson_ratio(&self) -> f64 {
        self.lambda / (2.0 * (self.lambda + self.mu))
    }

    /// Shear (S) wave speed `sqrt(μ/ρ)` in m/s.
    pub fn shear_wave_speed(&self) -> f64 {
        (self.mu / self.density).sqrt()
    }

    /// Dilatational (P) wave speed `sqrt((λ + 2μ)/ρ)` in m/s.
    pub fn dilatational_wave_speed(&self) -> f64 {
        ((self.lambda + 2.0 * self.mu) / self.density).sqrt()
    }

    /// Slender-bar extensional wave speed `sqrt(E/ρ)` in m/s.
    ///
    /// This is the speed of a longitudinal wave in a rod whose cross-section is
    /// much smaller than the wavelength, where the free lateral surfaces let
    /// the material contract instead of building up a triaxial stress.
    pub fn bar_wave_speed(&self) -> f64 {
        (self.youngs_modulus() / self.density).sqrt()
    }

    /// Kirchhoff stress `τ = P Fᵀ` for deformation gradient `f`.
    ///
    /// Returns `None` when `det F` is not positive (an inverted or collapsed
    /// particle), which the solver treats as a physical failure rather than a
    /// silent `NaN`.
    pub fn kirchhoff_stress(&self, deformation: &Mat3) -> Option<Mat3> {
        let jacobian = deformation.determinant();
        if !jacobian.is_finite() || jacobian <= 0.0 {
            return None;
        }
        let logarithmic = jacobian.ln();
        let b = *deformation * deformation.transpose();
        Some(b.scale(self.mu) + Mat3::IDENTITY.scale(self.lambda * logarithmic - self.mu))
    }

    /// Strain energy density `ψ(F)` in J/m³ of reference volume.
    pub fn energy_density(&self, deformation: &Mat3) -> Option<f64> {
        let jacobian = deformation.determinant();
        if !jacobian.is_finite() || jacobian <= 0.0 {
            return None;
        }
        let logarithmic = jacobian.ln();
        Some(
            0.5 * self.mu * (deformation.frobenius_squared() - 3.0) - self.mu * logarithmic
                + 0.5 * self.lambda * logarithmic * logarithmic,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::NeoHookean;
    use crate::mat3::Mat3;

    #[test]
    fn unstressed_at_the_identity() {
        let material = NeoHookean::new(1.0e5, 5.0e4, 1000.0).unwrap();
        let stress = material.kirchhoff_stress(&Mat3::IDENTITY).unwrap();
        assert_eq!(stress, Mat3::ZERO);
        assert_eq!(material.energy_density(&Mat3::IDENTITY), Some(0.0));
    }

    #[test]
    fn small_strain_reduces_to_isotropic_linear_elasticity() {
        let material = NeoHookean::new(1.0e5, 5.0e4, 1000.0).unwrap();
        let strain = 1.0e-5;
        let f = Mat3::from_rows([[1.0 + strain, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let stress = material.kirchhoff_stress(&f).unwrap();
        let expected = 2.0 * material.mu() * strain + material.lambda() * strain;
        assert!((stress.rows[0][0] - expected).abs() < 1e-8 * expected.abs());
        // The lateral stress is λ tr(ε), not zero: the state is uniaxial
        // *strain*, so only the axial fibre is allowed to stretch.
        let lateral = material.lambda() * (1.0 + strain).ln();
        assert!((stress.rows[1][1] - lateral).abs() < 1e-8 * lateral.abs());
        assert!(stress.rows[0][0] > stress.rows[1][1]);
    }

    #[test]
    fn wave_speeds_follow_the_lame_relations() {
        let material = NeoHookean::from_youngs(2.0e5, 0.3, 1000.0).unwrap();
        let e = material.youngs_modulus();
        assert!((e - 2.0e5).abs() < 1e-8);
        assert!((material.bar_wave_speed() - (e / 1000.0).sqrt()).abs() < 1e-12);
        assert!(material.dilatational_wave_speed() > material.bar_wave_speed());
        assert!(material.bar_wave_speed() > material.shear_wave_speed());
    }

    #[test]
    fn inverted_deformation_is_reported() {
        let material = NeoHookean::new(1.0e5, 5.0e4, 1000.0).unwrap();
        assert!(
            material
                .kirchhoff_stress(&Mat3::diag([-1.0, 1.0, 1.0]))
                .is_none()
        );
    }
}

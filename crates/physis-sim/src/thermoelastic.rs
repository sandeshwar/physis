//! Thermoelastic response of a prismatic bar: free thermal expansion
//! and the compressive stress/force when expansion is fully prevented.
//! SI units: metres, square metres, pascals, per-kelvin, newtons.
//! Sign convention: tensile stress and force are positive; heating a
//! fully constrained bar (alpha > 0) therefore gives negative
//! (compressive) stress and force.

use crate::radiation::{DomainError, require_finite, require_positive};

/// Thermal (free) strain alpha * delta_T, dimensionless.
pub fn thermal_strain(alpha_per_k: f64, delta_t_k: f64) -> f64 {
    alpha_per_k * delta_t_k
}

/// Uniform prismatic bar of length L, cross-section A, Young's modulus
/// E and linear expansion coefficient alpha. Alpha may be zero or
/// negative (some engineered materials contract on heating); length,
/// area and modulus must be positive and finite.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarThermal {
    pub length_m: f64,
    pub area_m2: f64,
    pub youngs_modulus_pa: f64,
    pub alpha_per_k: f64,
}

impl BarThermal {
    pub fn new(
        length_m: f64,
        area_m2: f64,
        youngs_modulus_pa: f64,
        alpha_per_k: f64,
    ) -> Result<Self, DomainError> {
        require_positive(length_m, "length_m")?;
        require_positive(area_m2, "area_m2")?;
        require_positive(youngs_modulus_pa, "youngs_modulus_pa")?;
        require_finite(alpha_per_k, "alpha_per_k")?;
        Ok(Self {
            length_m,
            area_m2,
            youngs_modulus_pa,
            alpha_per_k,
        })
    }

    /// Unconstrained expansion: returns (displacement in metres, stress
    /// in pascals). The stress is identically zero because the bar is
    /// free to expand by L * alpha * delta_T.
    pub fn free_expansion(&self, delta_t_k: f64) -> (f64, f64) {
        let displacement = self.length_m * thermal_strain(self.alpha_per_k, delta_t_k);
        (displacement, 0.0)
    }

    /// Stress when both ends are fully constrained against axial
    /// movement: sigma = -E * alpha * delta_T (compressive when heated).
    pub fn constrained_stress(&self, delta_t_k: f64) -> f64 {
        -self.youngs_modulus_pa * thermal_strain(self.alpha_per_k, delta_t_k)
    }

    /// Axial force exerted under full constraint, sigma * A in newtons:
    /// negative (compressive) on heating, positive (tensile) on cooling.
    pub fn constrained_force(&self, delta_t_k: f64) -> f64 {
        self.constrained_stress(delta_t_k) * self.area_m2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn steel_bar() -> BarThermal {
        // 2 m steel bar, 10 cm^2 section, E = 200 GPa, alpha = 12e-6 /K.
        BarThermal::new(2.0, 1.0e-3, 200.0e9, 12.0e-6).unwrap()
    }

    #[test]
    fn thermal_strain_value_and_zero() {
        assert!(((thermal_strain(12.0e-6, 50.0) - 6.0e-4) / 6.0e-4).abs() < 1e-12);
        assert!(thermal_strain(12.0e-6, 0.0).abs() == 0.0);
    }

    #[test]
    fn free_expansion_hand_value() {
        let bar = steel_bar();
        let (disp, stress) = bar.free_expansion(50.0);
        // 2.0 m * 12e-6/K * 50 K = 1.2e-3 m, stress exactly zero.
        assert!(((disp - 1.2e-3) / 1.2e-3).abs() < 1e-12);
        assert!(stress.abs() == 0.0);
        // Cooling contracts symmetrically.
        let (shrunk, _) = bar.free_expansion(-50.0);
        assert!((shrunk + disp).abs() == 0.0);
    }

    #[test]
    fn constrained_stress_and_force_hand_values() {
        let bar = steel_bar();
        // sigma = -200e9 * 12e-6 * 50 = -1.2e8 Pa (120 MPa compressive).
        let stress = bar.constrained_stress(50.0);
        assert!(((stress + 120.0e6) / 120.0e6).abs() < 1e-12);
        assert!(stress < 0.0);
        // Force = sigma * A = -1.2e8 * 1e-3 = -120000 N.
        let force = bar.constrained_force(50.0);
        assert!(((force + 120_000.0) / 120_000.0).abs() < 1e-12);
        assert!((force - stress * bar.area_m2).abs() == 0.0);
    }

    #[test]
    fn signs_flip_on_cooling() {
        let bar = steel_bar();
        assert!(bar.constrained_stress(-50.0) > 0.0);
        assert!(bar.constrained_force(-50.0) > 0.0);
        assert!(bar.free_expansion(-50.0).0 < 0.0);
    }

    #[test]
    fn zero_temperature_change_gives_zero() {
        let bar = steel_bar();
        let (disp, stress) = bar.free_expansion(0.0);
        assert!(disp.abs() == 0.0);
        assert!(stress.abs() == 0.0);
        assert!(bar.constrained_stress(0.0).abs() == 0.0);
        assert!(bar.constrained_force(0.0).abs() == 0.0);
    }

    #[test]
    fn negative_alpha_flips_signs() {
        // Near-zero-expansion engineered material with alpha < 0.
        let bar = BarThermal::new(1.0, 1.0e-3, 100.0e9, -2.0e-6).unwrap();
        assert!(bar.free_expansion(100.0).0 < 0.0);
        assert!(bar.constrained_stress(100.0) > 0.0);
        // Zero alpha: no thermal response at any delta_T.
        let inert = BarThermal::new(1.0, 1.0e-3, 100.0e9, 0.0).unwrap();
        assert!(inert.free_expansion(500.0).0.abs() == 0.0);
        assert!(inert.constrained_stress(500.0).abs() == 0.0);
    }

    #[test]
    fn validation() {
        assert!(matches!(
            BarThermal::new(0.0, 1e-3, 200e9, 12e-6),
            Err(DomainError::NonPositive { .. })
        ));
        assert!(BarThermal::new(2.0, 0.0, 200e9, 12e-6).is_err());
        assert!(BarThermal::new(2.0, 1e-3, 0.0, 12e-6).is_err());
        assert!(BarThermal::new(2.0, 1e-3, -200e9, 12e-6).is_err());
        assert!(matches!(
            BarThermal::new(2.0, 1e-3, 200e9, f64::NAN),
            Err(DomainError::NonFinite { .. })
        ));
    }
}

//! Electromagnetic induction beyond the FDTD field solver in em.rs:
//! Faraday/Lenz EMF laws, solenoid self-inductance, magnetic-circuit
//! reluctance and flux, and inductor stored energy. SI units: webers,
//! henries, amperes, ampere-turns, metres.

use crate::radiation::{DomainError, require_finite, require_positive};

/// Vacuum permeability, H/m. CODATA approximate value 1.25663706127e-6
/// as specified for this module; note em::MU_0 is the exact derived
/// value 1/(epsilon_0 c^2) = 1.25663706144e-6, differing in the last
/// two digits shown. Use MU0 here for hand-checkable solenoid values.
pub const MU0: f64 = 1.25663706127e-6;

/// Faraday EMF for flux linkage rate: emf = -dPhi/dt (Lenz sign: a
/// rising flux drives a current opposing the rise).
pub fn faraday_emf(flux_rate_wb_per_s: f64) -> f64 {
    -flux_rate_wb_per_s
}

/// EMF of an N-turn coil linking the same flux: emf = -N dPhi/dt.
pub fn faraday_emf_turns(flux_rate_wb_per_s: f64, n_turns: f64) -> f64 {
    -n_turns * flux_rate_wb_per_s
}

/// Mutual-inductance EMF in the secondary: emf2 = -M dI1/dt.
pub fn mutual_inductance_emf(mutual_inductance_h: f64, current_rate_a_per_s: f64) -> f64 {
    -mutual_inductance_h * current_rate_a_per_s
}

/// Self-inductance EMF: emf = -L dI/dt.
pub fn self_inductance_emf(inductance_h: f64, current_rate_a_per_s: f64) -> f64 {
    -inductance_h * current_rate_a_per_s
}

/// Energy stored in an inductor: U = (1/2) L I^2, joules.
pub fn inductor_energy_half_li2(inductance_h: f64, current_a: f64) -> f64 {
    0.5 * inductance_h * current_a * current_a
}

/// Long-solenoid inductance L = mu0 * mu_rel * N^2 * A / l in henries,
/// with N turns (at least 1), bore area A in m^2, length l in m and
/// relative permeability mu_rel > 0 (air core: mu_rel = 1).
pub fn solenoid_inductance(
    n_turns: u32,
    area_m2: f64,
    length_m: f64,
    mu_rel: f64,
) -> Result<f64, DomainError> {
    if n_turns == 0 {
        return Err(DomainError::NonPositive { field: "n_turns" });
    }
    require_positive(area_m2, "area_m2")?;
    require_positive(length_m, "length_m")?;
    require_positive(mu_rel, "mu_rel")?;
    let n = f64::from(n_turns);
    Ok(MU0 * mu_rel * n * n * area_m2 / length_m)
}

/// Flux from magnetomotive force through a reluctance: Phi = F / R.
/// Reluctance in ampere-turns per weber (H^-1), strictly positive.
pub fn flux_from_mmf(mmf_at: f64, reluctance: f64) -> Result<f64, DomainError> {
    require_finite(mmf_at, "mmf_at")?;
    require_positive(reluctance, "reluctance")?;
    Ok(mmf_at / reluctance)
}

/// Reluctance of a uniform magnetic path: R = l / (mu0 mu_rel A),
/// with path length l in metres and cross-section A in m^2.
pub fn reluctance_from_geometry(
    length_m: f64,
    mu_rel: f64,
    area_m2: f64,
) -> Result<f64, DomainError> {
    require_positive(length_m, "length_m")?;
    require_positive(mu_rel, "mu_rel")?;
    require_positive(area_m2, "area_m2")?;
    Ok(length_m / (MU0 * mu_rel * area_m2))
}

/// A lumped magnetic circuit with a single reluctance. Flux is
/// mmf / reluctance by the magnetic analogue of Ohm's law.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MagneticCircuit {
    pub reluctance: f64,
}

impl MagneticCircuit {
    pub fn new(reluctance: f64) -> Result<Self, DomainError> {
        require_positive(reluctance, "reluctance")?;
        Ok(Self { reluctance })
    }

    /// Flux in webers produced by mmf_at ampere-turns.
    pub fn flux(&self, mmf_at: f64) -> Result<f64, DomainError> {
        flux_from_mmf(mmf_at, self.reluctance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const TOL: f64 = 1e-12;

    #[test]
    fn faraday_sign() {
        // Rising flux gives negative EMF (Lenz), falling flux positive.
        assert!((faraday_emf(3.0) + 3.0).abs() == 0.0);
        assert!((faraday_emf(-2.0) - 2.0).abs() == 0.0);
        assert!(faraday_emf(0.0).abs() == 0.0);
        assert!((faraday_emf_turns(0.5, 100.0) + 50.0).abs() < 1e-12);
    }

    #[test]
    fn mutual_and_self_emf() {
        let emf = mutual_inductance_emf(0.05, 10.0);
        assert!(((emf + 0.5) / 0.5).abs() < TOL);
        let self_emf = self_inductance_emf(0.0125663706127, 100.0);
        assert!(((self_emf + 1.25663706127) / 1.25663706127).abs() < 1e-9);
        assert!((mutual_inductance_emf(0.05, 0.0)).abs() == 0.0);
    }

    #[test]
    fn solenoid_hand_value() {
        // N = 1000, A = 1e-3 m^2, l = 0.1 m, air core:
        // L = mu0 * 1e6 * 1e-3 / 0.1 = mu0 * 1e4 = 0.0125663706127 H.
        let l = solenoid_inductance(1000, 1.0e-3, 0.1, 1.0).unwrap();
        let expected = MU0 * 1.0e4;
        assert!(((l - expected) / expected).abs() < TOL);
        assert!(((l - 0.0125663706127) / l).abs() < 1e-9);
        // mu_rel scales linearly; doubling length halves L; N^2 scaling.
        let ferrite = solenoid_inductance(1000, 1.0e-3, 0.1, 1000.0).unwrap();
        assert!(((ferrite / l - 1000.0) / 1000.0).abs() < TOL);
        let long = solenoid_inductance(1000, 1.0e-3, 0.2, 1.0).unwrap();
        assert!(((long - 0.5 * l) / long).abs() < TOL);
        let many = solenoid_inductance(2000, 1.0e-3, 0.1, 1.0).unwrap();
        assert!(((many - 4.0 * l) / many).abs() < TOL);
    }

    #[test]
    fn solenoid_validation() {
        assert!(matches!(
            solenoid_inductance(0, 1e-3, 0.1, 1.0),
            Err(DomainError::NonPositive { .. })
        ));
        assert!(solenoid_inductance(100, 0.0, 0.1, 1.0).is_err());
        assert!(solenoid_inductance(100, 1e-3, 0.0, 1.0).is_err());
        assert!(solenoid_inductance(100, 1e-3, 0.1, 0.0).is_err());
        assert!(solenoid_inductance(100, 1e-3, 0.1, f64::NAN).is_err());
    }

    #[test]
    fn inductor_energy() {
        let l = solenoid_inductance(1000, 1.0e-3, 0.1, 1.0).unwrap();
        let u = inductor_energy_half_li2(l, 2.0);
        // U = 0.5 * L * 4 = 2L = 0.0251327412254 J.
        assert!(((u - 2.0 * l) / u).abs() < TOL);
        assert!(((u - 0.0251327412254) / u).abs() < 1e-9);
        assert!(inductor_energy_half_li2(l, 0.0).abs() == 0.0);
        // Energy depends on I^2, so sign of current is irrelevant.
        assert!(((inductor_energy_half_li2(l, -2.0) - u) / u).abs() < TOL);
    }

    #[test]
    fn magnetic_circuit_flux() {
        // 100 ampere-turns across 2000 H^-1 gives 0.05 Wb.
        let phi = flux_from_mmf(100.0, 2000.0).unwrap();
        assert!(((phi - 0.05) / 0.05).abs() < TOL);
        let circuit = MagneticCircuit::new(2000.0).unwrap();
        assert!(((circuit.flux(100.0).unwrap() - phi) / phi).abs() < TOL);
        assert!(circuit.flux(0.0).unwrap().abs() == 0.0);
        assert!(flux_from_mmf(100.0, 0.0).is_err());
        assert!(matches!(
            MagneticCircuit::new(-5.0),
            Err(DomainError::NonPositive { .. })
        ));
    }

    #[test]
    fn reluctance_from_geometry_round_trip() {
        // l = 0.1 m, mu_rel = 1000, A = 1e-3 m^2:
        // R = 0.1 / (mu0 * 1000 * 1e-3) = 79577.47 H^-1 (measured).
        let r = reluctance_from_geometry(0.1, 1000.0, 1.0e-3).unwrap();
        assert!(((r - 79_577.4715564545) / r).abs() < 1e-9);
        // Flux via geometry equals mmf * mu0 mu_rel A / l.
        let mmf = 795.774715564545;
        let phi = flux_from_mmf(mmf, r).unwrap();
        let expected = mmf * MU0 * 1000.0 * 1.0e-3 / 0.1;
        assert!(((phi - expected) / expected).abs() < TOL);
        assert!(reluctance_from_geometry(0.1, 1000.0, 0.0).is_err());
        assert!(reluctance_from_geometry(0.0, 1000.0, 1e-3).is_err());
    }
}

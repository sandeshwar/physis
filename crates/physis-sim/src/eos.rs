//! Equations of state and simple thermochemistry: the van der Waals
//! equation, a constant-heat-capacity adiabatic reaction temperature,
//! and the ideal-gas entropy change. SI units throughout: moles,
//! cubic metres, kelvin, joules, pascals.

use crate::radiation::{DomainError, require_finite, require_non_negative, require_positive};

/// Molar gas constant R, J/(mol K), CODATA 2018 value
/// 8.31446261815324 (exact in the revised SI via the Avogadro constant).
pub const GAS_CONSTANT: f64 = 8.31446261815324;

/// Van der Waals pressure in pascals:
/// P = n R T / (V - n b) - a n^2 / V^2,
/// where a is in Pa (m^3/mol)^2, b in m^3/mol. Requiring V > n b keeps
/// the excluded-volume denominator positive.
pub fn van_der_waals_pressure(
    n_mol: f64,
    volume_m3: f64,
    temp_k: f64,
    a: f64,
    b: f64,
) -> Result<f64, DomainError> {
    require_non_negative(n_mol, "n_mol")?;
    require_positive(volume_m3, "volume_m3")?;
    require_non_negative(temp_k, "temp_k")?;
    require_non_negative(a, "a")?;
    require_non_negative(b, "b")?;
    if volume_m3 <= n_mol * b {
        return Err(DomainError::OutOfRange {
            field: "volume_m3",
            value: volume_m3,
        });
    }
    Ok(n_mol * GAS_CONSTANT * temp_k / (volume_m3 - n_mol * b)
        - a * n_mol * n_mol / (volume_m3 * volume_m3))
}

/// Equilibrium (final) temperature of an adiabatic single-step reaction
/// under the constant-Cp approximation:
///
/// T_final = T_start + (-dH_rxn) / sum_i(n_i Cp_i)
///
/// heat_capacities holds (moles, molar Cp in J/(mol K)) pairs for the
/// product mixture; reaction_enthalpy_j is the reaction enthalpy in
/// joules (negative for an exothermic reaction, which heats). Constant
/// Cp and complete conversion are assumed, so this is a screening
/// estimate only: Cp temperature dependence, dissociation and phase
/// change are ignored. A result below 0 K is reported as an error.
pub fn equilibrium_temperature_mixture(
    heat_capacities: &[(f64, f64)],
    reaction_enthalpy_j: f64,
    t_start_k: f64,
) -> Result<f64, DomainError> {
    if heat_capacities.is_empty() {
        return Err(DomainError::Empty {
            field: "heat_capacities",
        });
    }
    require_finite(reaction_enthalpy_j, "reaction_enthalpy_j")?;
    require_non_negative(t_start_k, "t_start_k")?;
    let mut total_cp = 0.0_f64;
    for &(moles, cp) in heat_capacities {
        require_positive(moles, "moles")?;
        require_positive(cp, "cp")?;
        total_cp += moles * cp;
    }
    require_positive(total_cp, "total_heat_capacity")?;
    let t_final = t_start_k - reaction_enthalpy_j / total_cp;
    require_non_negative(t_final, "t_final_k")?;
    Ok(t_final)
}

/// Ideal-gas entropy change in J/K:
/// dS = n [ Cv ln(T2/T1) + R ln(V2/V1) ]
///     = n R ln( (T2/T1)^(Cv/R) * (V2/V1) ),
/// with Cv the molar heat capacity at constant volume in J/(mol K)
/// (supplied explicitly because it is gas- and temperature-dependent).
pub fn entropy_change_ideal_gas(
    n_mol: f64,
    t1_k: f64,
    t2_k: f64,
    v1_m3: f64,
    v2_m3: f64,
    cv_j_per_mol_k: f64,
) -> Result<f64, DomainError> {
    require_non_negative(n_mol, "n_mol")?;
    require_positive(t1_k, "t1_k")?;
    require_positive(t2_k, "t2_k")?;
    require_positive(v1_m3, "v1_m3")?;
    require_positive(v2_m3, "v2_m3")?;
    require_non_negative(cv_j_per_mol_k, "cv_j_per_mol_k")?;
    Ok(n_mol * (cv_j_per_mol_k * (t2_k / t1_k).ln() + GAS_CONSTANT * (v2_m3 / v1_m3).ln()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vd_w_reduces_to_ideal_exactly() {
        let (n, v, t) = (2.5_f64, 0.08_f64, 350.0_f64);
        let p = van_der_waals_pressure(n, v, t, 0.0, 0.0).unwrap();
        let ideal = n * GAS_CONSTANT * t / v;
        assert_eq!(p.to_bits(), ideal.to_bits());
        // Zero amount of gas gives zero pressure.
        assert_eq!(
            van_der_waals_pressure(0.0, v, t, 0.364, 4.27e-5).unwrap(),
            0.0
        );
    }

    #[test]
    fn vd_w_critical_point_co2() {
        // CO2 van der Waals constants, SI approx: a = 0.364 Pa (m^3/mol)^2,
        // b = 4.27e-5 m^3/mol.
        let (a, b) = (0.364_f64, 4.27e-5_f64);
        let tc = 8.0 * a / (27.0 * GAS_CONSTANT * b);
        let pc = a / (27.0 * b * b);
        let vc = 3.0 * b; // per mole
        let p = van_der_waals_pressure(1.0, vc, tc, a, b).unwrap();
        // Analytic critical relations hold to rounding.
        assert!(((p - pc) / pc).abs() < 1e-9);
        // Measured: Tc = 303.78 K (experiment 304.1 K), Pc = 7.394e6 Pa
        // (experiment about 7.38e6 Pa); both within 2 percent here.
        assert!(((tc - 304.1) / 304.1).abs() < 0.02);
        assert!(((pc - 7.38e6) / 7.38e6).abs() < 0.02);
        assert!(((p - 7_394_041.0) / p).abs() < 1e-6);
    }

    #[test]
    fn vd_w_validation() {
        // Volume at or below n*b is rejected.
        assert!(matches!(
            van_der_waals_pressure(1.0, 4.27e-5, 300.0, 0.364, 4.27e-5),
            Err(DomainError::OutOfRange { .. })
        ));
        assert!(van_der_waals_pressure(1.0, 1.0, 300.0, -0.1, 0.0).is_err());
        assert!(van_der_waals_pressure(-1.0, 1.0, 300.0, 0.0, 0.0).is_err());
        assert!(van_der_waals_pressure(1.0, 0.0, 300.0, 0.0, 0.0).is_err());
        assert!(van_der_waals_pressure(1.0, 1.0, -5.0, 0.0, 0.0).is_err());
        assert!(van_der_waals_pressure(f64::NAN, 1.0, 300.0, 0.0, 0.0).is_err());
    }

    #[test]
    fn flame_temperature_hand_value() {
        // Products: 2 mol at Cp 35 plus 1 mol at Cp 40 gives 110 J/K.
        // dH = -220000 J heats by 2000 K: 298 + 2000 = 2298 K.
        let mixture = [(2.0, 35.0), (1.0, 40.0)];
        let t = equilibrium_temperature_mixture(&mixture, -220_000.0, 298.0).unwrap();
        assert!((t - 2298.0).abs() < 1e-9);
        // Endothermic step of +1100 J cools by exactly 10 K.
        let t2 = equilibrium_temperature_mixture(&mixture, 1100.0, 298.0).unwrap();
        assert!((t2 - 288.0).abs() < 1e-9);
        // Zero reaction enthalpy leaves T unchanged.
        let t3 = equilibrium_temperature_mixture(&mixture, 0.0, 298.0).unwrap();
        assert!((t3 - 298.0).abs() == 0.0);
    }

    #[test]
    fn flame_validation() {
        assert!(matches!(
            equilibrium_temperature_mixture(&[], -100.0, 298.0),
            Err(DomainError::Empty { .. })
        ));
        assert!(equilibrium_temperature_mixture(&[(1.0, 0.0)], -100.0, 298.0).is_err());
        assert!(equilibrium_temperature_mixture(&[(0.0, 30.0)], -100.0, 298.0).is_err());
        assert!(equilibrium_temperature_mixture(&[(-1.0, 30.0)], -100.0, 298.0).is_err());
        // Enormous endothermic step driving T below zero is rejected.
        assert!(matches!(
            equilibrium_temperature_mixture(&[(1.0, 30.0)], 1.0e9, 298.0),
            Err(DomainError::Negative { field: "t_final_k" })
        ));
    }

    #[test]
    fn entropy_isothermal_expansion() {
        // T1 = T2 so only the volume term survives: dS = n R ln(V2/V1).
        let ds = entropy_change_ideal_gas(2.0, 300.0, 300.0, 1.0, 2.0, 20.8).unwrap();
        let expected = 2.0 * GAS_CONSTANT * 2.0_f64.ln();
        assert!(((ds - expected) / expected).abs() < 1e-12);
        assert!(ds > 0.0);
    }

    #[test]
    fn entropy_heating_and_compression() {
        // Constant volume heating: dS = n Cv ln(T2/T1).
        let ds = entropy_change_ideal_gas(1.0, 300.0, 600.0, 1.0, 1.0, 20.8).unwrap();
        let expected = 20.8 * 2.0_f64.ln();
        assert!(((ds - expected) / expected).abs() < 1e-12);
        // Isothermal compression reverses the expansion sign.
        let fwd = entropy_change_ideal_gas(1.0, 300.0, 300.0, 1.0, 4.0, 20.8).unwrap();
        let rev = entropy_change_ideal_gas(1.0, 300.0, 300.0, 4.0, 1.0, 20.8).unwrap();
        assert!(((fwd + rev) / fwd).abs() < 1e-12);
        // No change of state, no entropy change.
        let zero = entropy_change_ideal_gas(3.0, 400.0, 400.0, 2.0, 2.0, 20.8).unwrap();
        assert!(zero.abs() == 0.0);
    }

    #[test]
    fn entropy_validation() {
        assert!(entropy_change_ideal_gas(1.0, 0.0, 300.0, 1.0, 2.0, 20.8).is_err());
        assert!(entropy_change_ideal_gas(1.0, 300.0, 300.0, 0.0, 2.0, 20.8).is_err());
        assert!(entropy_change_ideal_gas(-1.0, 300.0, 300.0, 1.0, 2.0, 20.8).is_err());
        assert!(entropy_change_ideal_gas(1.0, 300.0, 300.0, 1.0, 2.0, -1.0).is_err());
        assert!(entropy_change_ideal_gas(1.0, f64::INFINITY, 300.0, 1.0, 2.0, 20.8).is_err());
    }
}

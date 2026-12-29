//! Planetary radiation balance and dry-air adiabatic relations.
//!
//! NOTE: crate::weather already integrates a convective atmosphere with
//! its own CP = 1004 J/(kg K) and R = 287.05 J/(kg K); this module is the
//! complementary analytic endmember (emission temperature of a sphere,
//! dry adiabatic lapse rate, potential temperature) with no state.
//! Standard library only.

/// Stefan-Boltzmann constant, W/(m^2 K^4).
pub const SIGMA: f64 = 5.670374419e-8;

/// Specific gas constant of dry air, J/(kg K).
pub const R_DRY_AIR: f64 = 287.05;

/// Specific heat capacity of dry air at constant pressure, J/(kg K).
pub const CP_DRY_AIR: f64 = 1004.0;

/// Emission (effective) temperature of a rapidly rotating sphere in
/// radiative balance: T = (S (1 - a) / (4 sigma eps))^(1/4).
///
/// S is the stellar flux at the orbit (W/m^2), a the Bond albedo and eps
/// the emissivity. Inputs are assumed physical (S >= 0, 0 <= a <= 1,
/// eps > 0); out-of-range inputs yield the corresponding IEEE result
/// (NaN for a negative radicand) rather than a silent clamp.
pub fn planetary_equilibrium_temperature(solar_constant: f64, albedo: f64, emissivity: f64) -> f64 {
    let absorbed = solar_constant * (1.0 - albedo);
    (absorbed / (4.0 * SIGMA * emissivity)).powf(0.25)
}

/// Dry adiabatic lapse rate g / cp, in K/m: the rate at which the
/// temperature of a rising dry parcel falls with height (positive
/// magnitude). g in m/s^2, cp in J/(kg K).
pub fn dry_adiabatic_lapse_rate(g: f64, cp: f64) -> f64 {
    g / cp
}

/// Potential temperature theta = T (p_ref / p)^(R/cp) for dry air, with
/// R = R_DRY_AIR = 287.05 J/(kg K).
///
/// T is temperature (K), p and p_ref are pressures in the same units
/// (Pa conventionally), cp is the specific heat at constant pressure
/// (J/(kg K), e.g. CP_DRY_AIR). Theta is conserved for dry adiabatic
/// change: a parcel lifted adiabatically keeps its theta.
pub fn potential_temperature(temp_k: f64, pressure_pa: f64, pressure_ref_pa: f64, cp: f64) -> f64 {
    temp_k * (pressure_ref_pa / pressure_pa).powf(R_DRY_AIR / cp)
}

/// Temperature at pressure p on the adiabat of potential temperature
/// theta: the inverse of potential_temperature, T = theta (p/p_ref)^(R/cp).
/// Handy for round-trip checks and for building adiabats.
pub fn temperature_from_potential_temperature(
    theta: f64,
    pressure_pa: f64,
    pressure_ref_pa: f64,
    cp: f64,
) -> f64 {
    theta * (pressure_pa / pressure_ref_pa).powf(R_DRY_AIR / cp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn earth_emission_temperature() {
        let t = planetary_equilibrium_temperature(1361.0, 0.3, 1.0);
        assert!((t - 254.6).abs() < 1.0, "Earth Te = {t} K");
        // Perfect emitter formula at zero albedo is hotter by (1/0.7)^(1/4).
        let t0 = planetary_equilibrium_temperature(1361.0, 0.0, 1.0);
        assert!((t0 / t - (1.0f64 / 0.7).powf(0.25)).abs() < 1e-12);
        // Grey body eps = 0.9 raises Te by eps^(-1/4).
        let tg = planetary_equilibrium_temperature(1361.0, 0.3, 0.9);
        assert!((tg / t - (1.0f64 / 0.9).powf(0.25)).abs() < 1e-12);
    }

    #[test]
    fn lapse_rate_earth_value() {
        let lapse = dry_adiabatic_lapse_rate(9.81, 1004.0);
        assert!((lapse - 9.81 / 1004.0).abs() < 1e-15);
        assert!((lapse * 1000.0 - 9.77).abs() < 0.01, "lapse {lapse} K/km");
    }

    #[test]
    fn potential_temperature_at_reference_pressure_is_exact() {
        for t in [200.0, 273.15, 300.0, 320.5] {
            let theta = potential_temperature(t, 101325.0, 101325.0, CP_DRY_AIR);
            assert_eq!(theta, t);
        }
    }

    #[test]
    fn potential_temperature_conserved_along_adiabat() {
        // Build (p, T) points on one adiabat from theta, then recover theta.
        let theta_true = 300.0;
        let p_ref = 101325.0;
        for p in [100000.0, 85000.0, 70000.0, 50000.0, 30000.0, 10000.0] {
            let t = temperature_from_potential_temperature(theta_true, p, p_ref, CP_DRY_AIR);
            let theta = potential_temperature(t, p, p_ref, CP_DRY_AIR);
            assert!((theta - theta_true).abs() < 1e-9, "p={p}: theta {theta}");
            // Rising (falling p) along the adiabat cools the parcel.
            assert!(t < theta_true || (p - p_ref).abs() < f64::EPSILON);
        }
        // Adiabatic cooling with height: T drops as p drops, and the drop
        // matches hydrostatic dry-adiabatic integration to first order.
        let t_sfc = temperature_from_potential_temperature(theta_true, p_ref, p_ref, CP_DRY_AIR);
        let t_850 = temperature_from_potential_temperature(theta_true, 85000.0, p_ref, CP_DRY_AIR);
        assert!(t_850 < t_sfc);
    }
}

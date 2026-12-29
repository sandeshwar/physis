//! Secular orbital perturbations from Earth oblateness (J2): nodal
//! regression and apsidal precession (first-order secular rates).
//!
//! These complement crate::orbit (point-mass Newtonian) and crate::astro
//! (relativistic Schwarzschild precession) with the classical J2 terms.
//! Rates are rad/s; multiply by 180/pi * 86400 for deg/day.
//! Standard library only.

use std::f64::consts::PI;

/// Mean motion n = sqrt(mu / a^3), rad/s.
pub fn mean_motion(mu: f64, semi_major_axis: f64) -> f64 {
    (mu / semi_major_axis.powi(3)).sqrt()
}

fn semi_latus_rectum(semi_major_axis: f64, ecc: f64) -> f64 {
    semi_major_axis * (1.0 - ecc * ecc)
}

/// J2 nodal (longitude of ascending node) precession rate,
/// Omega_dot = -(3/2) J2 (Re/p)^2 n cos i,  rad/s.
///
/// mu is the gravitational parameter (m^3/s^2), a the semi-major axis (m),
/// e the eccentricity, i the inclination (rad), j2 the zonal harmonic
/// (about 1.08263e-3 for Earth) and earth_radius Re (m). For a prograde
/// orbit (cos i > 0) the node regresses; retrograde orbits precess forward.
pub fn j2_nodal_precession_rate(
    mu: f64,
    semi_major_axis: f64,
    ecc: f64,
    inclination_rad: f64,
    j2: f64,
    earth_radius: f64,
) -> f64 {
    let p = semi_latus_rectum(semi_major_axis, ecc);
    let n = mean_motion(mu, semi_major_axis);
    let ratio = earth_radius / p;
    -1.5 * j2 * ratio * ratio * n * inclination_rad.cos()
}

/// J2 apsidal (argument of perigee) precession rate,
/// omega_dot = (3/4) J2 (Re/p)^2 n (5 cos^2 i - 1),  rad/s.
/// Arguments as in j2_nodal_precession_rate. The rate vanishes at the
/// critical inclination cos^2 i = 1/5 (i = 63.43 deg or 116.57 deg).
pub fn j2_apsidal_rate(
    mu: f64,
    semi_major_axis: f64,
    ecc: f64,
    inclination_rad: f64,
    j2: f64,
    earth_radius: f64,
) -> f64 {
    let p = semi_latus_rectum(semi_major_axis, ecc);
    let n = mean_motion(mu, semi_major_axis);
    let ratio = earth_radius / p;
    let cos_i = inclination_rad.cos();
    0.75 * j2 * ratio * ratio * n * (5.0 * cos_i * cos_i - 1.0)
}

/// Convert a rate in rad/s to degrees per day.
pub fn rate_deg_per_day(rate_rad_per_s: f64) -> f64 {
    rate_rad_per_s * 180.0 / PI * 86400.0
}

#[cfg(test)]
mod tests {
    use super::*;

    const MU_EARTH: f64 = 3.986004418e14;
    const J2_EARTH: f64 = 1.08263e-3;
    const RE_EARTH: f64 = 6378137.0;

    #[test]
    fn iss_like_orbit_regresses_about_five_degrees_per_day() {
        // ISS-like: a = 6771 km (about 400 km altitude), e ~ 0, i = 51.6 deg.
        let a = 6771e3;
        let inc = 51.6f64.to_radians();
        let rate = j2_nodal_precession_rate(MU_EARTH, a, 0.0005, inc, J2_EARTH, RE_EARTH);
        let deg_day = rate_deg_per_day(rate);
        eprintln!("measured ISS-like J2 nodal rate = {deg_day:.4} deg/day ({rate:.6e} rad/s)");
        assert!(rate < 0.0, "prograde node must regress, got {rate}");
        assert!(
            (deg_day + 5.0).abs() / 5.0 < 0.20,
            "ISS nodal rate {deg_day} deg/day not within 20% of -5"
        );
    }

    #[test]
    fn nodal_rate_proportional_to_cos_inclination() {
        let a = 7000e3;
        let at0 = j2_nodal_precession_rate(MU_EARTH, a, 0.01, 0.0, J2_EARTH, RE_EARTH);
        let at60 =
            j2_nodal_precession_rate(MU_EARTH, a, 0.01, 60.0f64.to_radians(), J2_EARTH, RE_EARTH);
        assert!(
            (at60 - 0.5 * at0).abs() < 1e-12 * at0.abs(),
            "rate(60deg) = {at60}, 0.5*rate(0) = {}",
            0.5 * at0
        );
        // Polar orbit: no nodal precession. Retrograde: forward precession.
        let polar = j2_nodal_precession_rate(MU_EARTH, a, 0.01, PI / 2.0, J2_EARTH, RE_EARTH);
        assert!(polar.abs() < 1e-18, "polar nodal rate {polar}");
        let retro =
            j2_nodal_precession_rate(MU_EARTH, a, 0.01, 120.0f64.to_radians(), J2_EARTH, RE_EARTH);
        assert!(retro > 0.0);
    }

    #[test]
    fn nodal_rate_scales_with_j2_and_inverse_powers() {
        // Doubling J2 doubles the rate; eccentricity shrinks p and speeds it up.
        let inc = 30.0f64.to_radians();
        let base = j2_nodal_precession_rate(MU_EARTH, 8000e3, 0.0, inc, J2_EARTH, RE_EARTH);
        let doubled =
            j2_nodal_precession_rate(MU_EARTH, 8000e3, 0.0, inc, 2.0 * J2_EARTH, RE_EARTH);
        assert!((doubled - 2.0 * base).abs() < 1e-18);
        let ecc = j2_nodal_precession_rate(MU_EARTH, 8000e3, 0.5, inc, J2_EARTH, RE_EARTH);
        // p = a (1 - e^2) = 0.75 a, so rate scales by (1/0.75)^2.
        assert!((ecc / base - (1.0f64 / 0.75).powi(2)).abs() < 1e-12);
    }

    #[test]
    fn apsidal_rate_signs_and_critical_inclination() {
        let a = 6771e3;
        let equatorial = j2_apsidal_rate(MU_EARTH, a, 0.0, 0.0, J2_EARTH, RE_EARTH);
        // At i = 0: (3/4) J2 (Re/p)^2 n (5 - 1) = 4x the prefactor. ISS-like i:
        let iss = j2_apsidal_rate(
            MU_EARTH,
            a,
            0.0005,
            51.6f64.to_radians(),
            J2_EARTH,
            RE_EARTH,
        );
        assert!(
            equatorial > 0.0 && iss > 0.0,
            "equatorial {equatorial}, iss {iss}"
        );
        // Critical inclination cos^2 i = 1/5 gives (numerically) zero rate.
        let crit = (0.2f64).sqrt().acos();
        let at_crit = j2_apsidal_rate(MU_EARTH, a, 0.0, crit, J2_EARTH, RE_EARTH);
        assert!(
            at_crit.abs() < 1e-18,
            "critical-inclination apsidal rate {at_crit}"
        );
        // Ratio check: apsidal(0) / nodal magnitude prefactors at i=0.
        let nodal0 = j2_nodal_precession_rate(MU_EARTH, a, 0.0, 0.0, J2_EARTH, RE_EARTH);
        assert!((equatorial / nodal0 + 2.0).abs() < 1e-12);
    }
}

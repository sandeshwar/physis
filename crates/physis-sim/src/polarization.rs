//! Polarization optics and a simple two-stream radiative-transfer
//! model, complementing the geometric rays in optics.rs (which carry
//! no polarization state). Jones calculus here treats fully polarized
//! plane waves; partially polarized light would need Stokes vectors.
//!
//! Intensities are |E|^2 with the electric-field amplitudes in V/m
//! (or any consistent unit). Angles are in radians.

use crate::radiation::{DomainError, require_in_range, require_non_negative, require_positive};
use std::f64::consts::FRAC_PI_2;

/// Complex number as (real, imaginary) pair, used for Jones amplitudes.
pub type Complex = (f64, f64);

/// 2x2 Jones matrix, row-major: entry [row][col] acts on [Ex, Ey].
pub type JonesMatrix = [[Complex; 2]; 2];

fn c_add(a: Complex, b: Complex) -> Complex {
    (a.0 + b.0, a.1 + b.1)
}

fn c_mul(a: Complex, b: Complex) -> Complex {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn c_div(a: Complex, b: Complex) -> Complex {
    let d = b.0 * b.0 + b.1 * b.1;
    ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}

/// Squared magnitude |c|^2 = re^2 + im^2.
pub fn complex_magnitude_sq(c: Complex) -> f64 {
    c.0 * c.0 + c.1 * c.1
}

/// A fully polarized Jones vector (Ex, Ey), each a complex amplitude.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Jones {
    pub ex: Complex,
    pub ey: Complex,
}

impl Jones {
    pub const fn new(ex: Complex, ey: Complex) -> Self {
        Self { ex, ey }
    }

    /// Intensity |Ex|^2 + |Ey|^2.
    pub fn intensity(&self) -> f64 {
        complex_magnitude_sq(self.ex) + complex_magnitude_sq(self.ey)
    }

    /// Rotate the polarization by angle in radians (active rotation of
    /// the field vector). Rotation is unitary, so intensity is preserved.
    pub fn rotated(&self, angle_rad: f64) -> Jones {
        jones_apply(&jones_rotation(angle_rad), self)
    }
}

/// Intensity |Ex|^2 + |Ey|^2 of a Jones vector.
pub fn intensity(jones: &Jones) -> f64 {
    jones.intensity()
}

/// Real rotation matrix [[cos, -sin], [sin, cos]] embedded in complex
/// entries. Rotating a vector by angle theta gives the field whose
/// polarization direction has turned by theta.
pub fn jones_rotation(angle_rad: f64) -> JonesMatrix {
    let (s, c) = angle_rad.sin_cos();
    [[(c, 0.0), (-s, 0.0)], [(s, 0.0), (c, 0.0)]]
}

/// Apply a Jones matrix: out_i = sum_j M_ij * in_j (complex product).
pub fn jones_apply(matrix: &JonesMatrix, vector: &Jones) -> Jones {
    Jones {
        ex: c_add(
            c_mul(matrix[0][0], vector.ex),
            c_mul(matrix[0][1], vector.ey),
        ),
        ey: c_add(
            c_mul(matrix[1][0], vector.ex),
            c_mul(matrix[1][1], vector.ey),
        ),
    }
}

/// Ideal polarizer transmitting only the x component: [[1, 0], [0, 0]].
pub fn horizontal_polarizer() -> JonesMatrix {
    [[(1.0, 0.0), (0.0, 0.0)], [(0.0, 0.0), (0.0, 0.0)]]
}

/// Ideal polarizer transmitting only the y component: [[0, 0], [0, 1]].
pub fn vertical_polarizer() -> JonesMatrix {
    [[(0.0, 0.0), (0.0, 0.0)], [(0.0, 0.0), (1.0, 0.0)]]
}

/// Ideal polarizer whose transmission axis is at angle theta from x:
/// M = [[cos^2, cos sin], [cos sin, sin^2]]. Malus law follows:
/// intensity transmission through it is cos^2(phi - theta) for input
/// polarized at phi.
pub fn polarizer_at(angle_rad: f64) -> JonesMatrix {
    let (s, c) = angle_rad.sin_cos();
    let cc = c * c;
    let ss = s * s;
    let cs = c * s;
    [[(cc, 0.0), (cs, 0.0)], [(cs, 0.0), (ss, 0.0)]]
}

/// Fresnel amplitude coefficients at a lossless dielectric interface.
/// rs, rp: reflected electric-field amplitude divided by incident, for
/// s (perpendicular) and p (parallel) polarization. ts, tp likewise
/// for the transmitted field. Complex values capture the phase shift
/// on total internal reflection, where |rs| = |rp| = 1 and ts = tp = 0.
/// reflectances and transmittances (power) are available via the
/// reflectance_s, transmittance_s, reflectance_p, transmittance_p
/// methods; for a non-absorbing interface each pair sums to 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FresnelCoefficients {
    pub rs: Complex,
    pub rp: Complex,
    pub ts: Complex,
    pub tp: Complex,
    /// Power factor (n2 cos_t) / (n1 cos_i) for transmitted intensity;
    /// zero under total internal reflection.
    transmittance_factor: f64,
}

impl FresnelCoefficients {
    /// Reflected power fraction for s polarization, |rs|^2.
    pub fn reflectance_s(&self) -> f64 {
        complex_magnitude_sq(self.rs)
    }

    /// Transmitted power fraction for s polarization.
    pub fn transmittance_s(&self) -> f64 {
        self.transmittance_factor * complex_magnitude_sq(self.ts)
    }

    /// Reflected power fraction for p polarization, |rp|^2.
    pub fn reflectance_p(&self) -> f64 {
        complex_magnitude_sq(self.rp)
    }

    /// Transmitted power fraction for p polarization.
    pub fn transmittance_p(&self) -> f64 {
        self.transmittance_factor * complex_magnitude_sq(self.tp)
    }
}

/// Fresnel amplitude coefficients (rs, rp, ts, tp) for light incident
/// from index n1 onto n2 at incidence angle theta_i in [0, pi/2):
///   rs = (n1 cos_i - n2 cos_t) / (n1 cos_i + n2 cos_t)
///   rp = (n2 cos_i - n1 cos_t) / (n2 cos_i + n1 cos_t)
///   ts = 2 n1 cos_i / (n1 cos_i + n2 cos_t)
///   tp = 2 n1 cos_i / (n2 cos_i + n1 cos_t)
/// with Snell sin_t = (n1/n2) sin_i and cos_t = sqrt(1 - sin_t^2).
/// Beyond the critical angle sin_t > 1: cos_t is imaginary, the
/// transmitted amplitudes are exactly zero and |rs| = |rp| = 1.
pub fn fresnel_rt_polarized(
    n_incident: f64,
    n_transmitted: f64,
    theta_i_rad: f64,
) -> Result<FresnelCoefficients, DomainError> {
    require_positive(n_incident, "n_incident")?;
    require_positive(n_transmitted, "n_transmitted")?;
    require_non_negative(theta_i_rad, "theta_i_rad")?;
    if theta_i_rad >= FRAC_PI_2 {
        return Err(DomainError::OutOfRange {
            field: "theta_i_rad",
            value: theta_i_rad,
        });
    }
    let (sin_i, cos_i) = theta_i_rad.sin_cos();
    let sin_t = n_incident / n_transmitted * sin_i;
    if sin_t > 1.0 {
        // Total internal reflection: cos_t = i * kappa.
        let kappa = (sin_t * sin_t - 1.0).sqrt();
        let n1ci = (n_incident * cos_i, 0.0);
        let n2ct = (0.0, n_transmitted * kappa);
        let n2ci = (n_transmitted * cos_i, 0.0);
        let n1ct = (0.0, n_incident * kappa);
        return Ok(FresnelCoefficients {
            rs: c_div(
                (n1ci.0 - n2ct.0, n1ci.1 - n2ct.1),
                (n1ci.0 + n2ct.0, n1ci.1 + n2ct.1),
            ),
            rp: c_div(
                (n2ci.0 - n1ct.0, n2ci.1 - n1ct.1),
                (n2ci.0 + n1ct.0, n2ci.1 + n1ct.1),
            ),
            ts: (0.0, 0.0),
            tp: (0.0, 0.0),
            transmittance_factor: 0.0,
        });
    }
    let cos_t = (1.0 - sin_t * sin_t).sqrt().max(0.0);
    let rs = (
        (n_incident * cos_i - n_transmitted * cos_t) / (n_incident * cos_i + n_transmitted * cos_t),
        0.0,
    );
    let rp = (
        (n_transmitted * cos_i - n_incident * cos_t) / (n_transmitted * cos_i + n_incident * cos_t),
        0.0,
    );
    let ts = (
        (2.0 * n_incident * cos_i) / (n_incident * cos_i + n_transmitted * cos_t),
        0.0,
    );
    let tp = (
        (2.0 * n_incident * cos_i) / (n_transmitted * cos_i + n_incident * cos_t),
        0.0,
    );
    Ok(FresnelCoefficients {
        rs,
        rp,
        ts,
        tp,
        transmittance_factor: n_transmitted * cos_t / (n_incident * cos_i),
    })
}

/// Two-stream reflectance and transmittance of a purely scattering slab for
/// diffuse light: [`two_stream_atmosphere`] at a single-scattering albedo of 1.
///
///   s = (1 - g) * tau,  R = s / (1 + s),  T = 1 / (1 + s)
///
/// g is the scattering asymmetry parameter in [-1, 1] (0 isotropic,
/// positive forward-peaked) and tau >= 0 the optical depth. R + T = 1, and
/// forward scattering g = 1 gives the (0, 1) no-interaction limit.
pub fn two_stream(g: f64, tau: f64) -> Result<(f64, f64), DomainError> {
    two_stream_atmosphere(1.0, g, tau)
}

/// Two-stream reflectance and transmittance of a slab that scatters and
/// absorbs, for diffuse light. omega is the single-scattering albedo in
/// [0, 1], g the asymmetry in [-1, 1], tau >= 0 the optical depth. The upward
/// and downward fluxes exchange light by back-scattering at the rate b per unit
/// optical depth and lose a = 1 - omega g of it in all:
///
///   dF_down/dtau = -a F_down + b F_up,  dF_up/dtau = a F_up - b F_down
///   b = omega (1 - g),  k = sqrt(a^2 - b^2)
///   R = b sinh(k tau) / D,  T = k / D,  D = k cosh(k tau) + a sinh(k tau)
///
/// R + T <= 1 with the remainder absorbed. The limits follow from the same
/// formula: `(0, 1)` at `tau = 0`, Beer-Lambert `(0, e^{-tau})` at `omega = 0`,
/// and `(0, e^{-(1 - omega) tau})` at `g = 1`, where all scattering is
/// forward. The fluxes are taken along the slab normal, so there is no
/// diffusivity factor, and this is not a delta-Eddington solution. Returns
/// `(reflectance, transmittance)`.
pub fn two_stream_atmosphere(
    single_scatter_albedo: f64,
    g: f64,
    tau: f64,
) -> Result<(f64, f64), DomainError> {
    require_in_range(single_scatter_albedo, "single_scatter_albedo", 0.0, 1.0)?;
    require_in_range(g, "g", -1.0, 1.0)?;
    require_non_negative(tau, "tau")?;
    let loss = 1.0 - single_scatter_albedo * g;
    let back = single_scatter_albedo * (1.0 - g);
    let k = ((1.0 - single_scatter_albedo) * (loss + back)).sqrt();
    // sinh and cosh with e^{k tau} / 2 divided out, and sinh also by k, which
    // stays finite without absorption.
    let sinh = if k > 0.0 {
        -(-2.0 * k * tau).exp_m1() / k
    } else {
        2.0 * tau
    };
    let cosh = 1.0 + (-2.0 * k * tau).exp();
    let denominator = cosh + loss * sinh;
    Ok((
        back * sinh / denominator,
        2.0 * (-k * tau).exp() / denominator,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{FRAC_PI_2, PI};

    fn assert_close(got: f64, expected: f64, tol: f64) {
        assert!(
            (got - expected).abs() <= tol,
            "got {got}, expected {expected}"
        );
    }

    #[test]
    fn rotation_preserves_intensity() {
        let v = Jones::new((0.6, 0.2), (-0.1, 0.4));
        let before = v.intensity();
        for angle in [0.3, 1.1, -2.0, PI / 2.0] {
            let out = v.rotated(angle);
            assert!(((out.intensity() - before) / before).abs() < 1e-12);
        }
        // Free-function intensity agrees with the method.
        assert!(((intensity(&v) - before) / before).abs() == 0.0);
    }

    #[test]
    fn rotation_matrix_turns_basis() {
        let x = Jones::new((1.0, 0.0), (0.0, 0.0));
        let turned = jones_apply(&jones_rotation(FRAC_PI_2), &x);
        assert_close(turned.ex.0, 0.0, 1e-15);
        assert_close(turned.ey.0, 1.0, 1e-15);
        assert_close(turned.ey.1, 0.0, 1e-15);
    }

    #[test]
    fn crossed_polarizers_give_zero() {
        let input = Jones::new((1.0, 0.0), (0.0, 0.0));
        // Horizontal then vertical: extinguished (Malus crossed pair).
        let after_h = jones_apply(&horizontal_polarizer(), &input);
        assert_close(after_h.intensity(), 1.0, 1e-15);
        let after_v = jones_apply(&vertical_polarizer(), &after_h);
        assert_close(after_v.intensity(), 0.0, 1e-15);
        // Same via angle-parameterized polarizers at 0 and 90 degrees.
        let stage1 = jones_apply(&polarizer_at(0.0), &input);
        let stage2 = jones_apply(&polarizer_at(FRAC_PI_2), &stage1);
        assert_close(stage2.intensity(), 0.0, 1e-15);
        // Vertical polarizer alone also extinguishes x-polarized input.
        assert_close(
            jones_apply(&vertical_polarizer(), &input).intensity(),
            0.0,
            1e-15,
        );
    }

    #[test]
    fn malus_law() {
        let input = Jones::new((1.0, 0.0), (0.0, 0.0));
        // Polarizer at 60 degrees: transmission cos^2(60) = 0.25.
        let out = jones_apply(&polarizer_at(PI / 3.0), &input);
        assert_close(out.intensity(), 0.25, 1e-12);
        // At 45 degrees: 0.5.
        let out45 = jones_apply(&polarizer_at(PI / 4.0), &input);
        assert_close(out45.intensity(), 0.5, 1e-12);
    }

    #[test]
    fn fresnel_normal_incidence() {
        let c = fresnel_rt_polarized(1.0, 1.5, 0.0).unwrap();
        // rs = (n1 - n2)/(n1 + n2) = -0.2, rp = +0.2, ts = tp = 0.8.
        assert_close(c.rs.0, -0.2, 1e-12);
        assert_close(c.rs.1, 0.0, 1e-15);
        assert_close(c.rp.0, 0.2, 1e-12);
        assert_close(c.ts.0, 0.8, 1e-12);
        assert_close(c.tp.0, 0.8, 1e-12);
        assert_close(c.reflectance_s(), 0.04, 1e-12);
        assert_close(c.transmittance_s(), 0.96, 1e-12);
        assert_close(c.reflectance_s() + c.transmittance_s(), 1.0, 1e-12);
        assert_close(c.reflectance_p() + c.transmittance_p(), 1.0, 1e-12);
    }

    #[test]
    fn fresnel_45_power_conservation() {
        let c = fresnel_rt_polarized(1.0, 1.5, PI / 4.0).unwrap();
        // Measured: Rs = 0.0920133630, Ts = 0.9079866370,
        // Rp = 0.0084664590, Tp = 0.9915335410 (each pair sums to 1).
        assert_close(c.reflectance_s(), 0.092_013_363_045_524_4, 1e-12);
        assert_close(c.transmittance_s(), 0.907_986_636_954_475_8, 1e-12);
        assert_close(c.reflectance_p(), 0.008_466_458_978_947_477, 1e-12);
        assert_close(c.transmittance_p(), 0.991_533_541_021_052_3, 1e-12);
        assert_close(c.reflectance_s() + c.transmittance_s(), 1.0, 1e-12);
        assert_close(c.reflectance_p() + c.transmittance_p(), 1.0, 1e-12);
    }

    #[test]
    fn fresnel_brewster_angle() {
        let theta_b = (1.5_f64).atan2(1.0);
        let c = fresnel_rt_polarized(1.0, 1.5, theta_b).unwrap();
        assert!(complex_magnitude_sq(c.rp) < 1e-24);
        assert!(c.reflectance_s() > 0.1);
    }

    #[test]
    fn fresnel_total_internal_reflection() {
        // Critical angle asin(1/1.5) = 41.8 degrees; 60 degrees is beyond.
        let c = fresnel_rt_polarized(1.5, 1.0, PI / 3.0).unwrap();
        assert_close(c.ts.0, 0.0, 0.0);
        assert_close(c.ts.1, 0.0, 0.0);
        assert_close(c.tp.0, 0.0, 0.0);
        assert_close(c.tp.1, 0.0, 0.0);
        assert_close(c.reflectance_s(), 1.0, 1e-12);
        assert_close(c.reflectance_p(), 1.0, 1e-12);
        assert_close(c.transmittance_s(), 0.0, 0.0);
        assert_close(c.transmittance_p(), 0.0, 0.0);
    }

    #[test]
    fn fresnel_validation() {
        assert!(fresnel_rt_polarized(0.0, 1.5, 0.3).is_err());
        assert!(fresnel_rt_polarized(1.0, -1.5, 0.3).is_err());
        assert!(fresnel_rt_polarized(1.0, 1.5, -0.1).is_err());
        assert!(matches!(
            fresnel_rt_polarized(1.0, 1.5, FRAC_PI_2),
            Err(DomainError::OutOfRange { .. })
        ));
        assert!(fresnel_rt_polarized(1.0, 1.5, f64::NAN).is_err());
    }

    #[test]
    fn two_stream_limits_and_conservation() {
        // Zero depth: nothing scattered.
        let (r0, t0) = two_stream(0.3, 0.0).unwrap();
        assert_close(r0, 0.0, 0.0);
        assert_close(t0, 1.0, 0.0);
        // Light diffuses through a thick cloud: T falls as 1/(1 + s).
        for (g, tau) in [(0.0, 50.0), (0.85, 10.0), (0.85, 30.0)] {
            let s = (1.0 - g) * tau;
            let (r, t) = two_stream(g, tau).unwrap();
            assert_close(r, s / (1.0 + s), 1e-12);
            assert_close(t, 1.0 / (1.0 + s), 1e-12);
        }
        // Pure forward scattering is the no-interaction limit.
        let (rf, tf) = two_stream(1.0, 10.0).unwrap();
        assert_close(rf, 0.0, 0.0);
        assert_close(tf, 1.0, 0.0);
        // R + T = 1 across depths and asymmetries (conservative slab).
        for g in [-0.5, 0.0, 0.5, 0.85] {
            for tau in [0.1, 1.0, 5.0] {
                let (r, t) = two_stream(g, tau).unwrap();
                assert_close(r + t, 1.0, 1e-12);
                assert!(r >= 0.0 && t >= 0.0);
            }
        }
        // More forward-peaked (larger g) means less reflection at fixed tau.
        let (r_iso, _) = two_stream(0.0, 2.0).unwrap();
        let (r_fwd, _) = two_stream(0.8, 2.0).unwrap();
        assert!(r_fwd < r_iso);
    }

    #[test]
    fn two_stream_with_absorption() {
        // omega = 1 reduces to the conservative two_stream.
        let (r1, t1) = two_stream_atmosphere(1.0, 0.4, 1.5).unwrap();
        let (r2, t2) = two_stream(0.4, 1.5).unwrap();
        assert_close(r1, r2, 1e-12);
        assert_close(t1, t2, 1e-12);
        // omega = 0: exact Beer-Lambert attenuation, no reflection.
        let (ra, ta) = two_stream_atmosphere(0.0, 0.0, 1.0).unwrap();
        assert_close(ra, 0.0, 0.0);
        assert_close(ta, (-1.0_f64).exp(), 1e-12);
        let (ra, ta) = two_stream_atmosphere(0.0, 0.7, 2.5).unwrap();
        assert_close(ra, 0.0, 0.0);
        assert_close(ta, (-2.5_f64).exp(), 1e-12);
        // Zero depth.
        assert_eq!(two_stream_atmosphere(0.5, 0.2, 0.0).unwrap(), (0.0, 1.0));
        // With forward scattering (g = 1) only absorption removes light.
        let (rf, tf) = two_stream_atmosphere(0.5, 1.0, 5.0).unwrap();
        assert_close(rf, 0.0, 0.0);
        assert_close(tf, (-2.5_f64).exp(), 1e-12);
        let (rc, tc) = two_stream_atmosphere(1.0, 1.0, 5.0).unwrap();
        assert_close(rc, 0.0, 0.0);
        assert_close(tc, 1.0, 0.0);
        // Deep absorbing slab: R -> b / (a + k), which is 2 - sqrt(3) here,
        // T -> 0, and R + T <= 1 everywhere on a small grid.
        let (rd, td) = two_stream_atmosphere(0.5, 0.0, 50.0).unwrap();
        assert_close(rd, 2.0 - 3.0_f64.sqrt(), 1e-12);
        assert!(td < 1e-18);
        // Weak scattering and weak absorption join the two limits smoothly.
        for (weak, limit) in [(1e-9, 0.0), (1.0 - 1e-9, 1.0)] {
            let (r, t) = two_stream_atmosphere(weak, 0.3, 2.0).unwrap();
            let (r_limit, t_limit) = two_stream_atmosphere(limit, 0.3, 2.0).unwrap();
            assert_close(r, r_limit, 1e-8);
            assert_close(t, t_limit, 1e-8);
        }
        // Stacking two slabs with every reflection between them must equal
        // one slab of the total depth.
        let slab = |tau| two_stream_atmosphere(0.9, 0.5, tau).unwrap();
        let ((r1, t1), (r2, t2), (r, t)) = (slab(0.7), slab(1.8), slab(2.5));
        assert_close(t1 * t2 / (1.0 - r1 * r2), t, 1e-12);
        assert_close(r1 + t1 * t1 * r2 / (1.0 - r1 * r2), r, 1e-12);
        for omega in [0.0, 0.2, 0.6, 1.0] {
            for g in [-0.5, 0.0, 0.3, 0.85, 1.0] {
                for tau in [0.5, 3.0] {
                    let (r, t) = two_stream_atmosphere(omega, g, tau).unwrap();
                    assert!(r >= 0.0 && t >= 0.0 && r + t <= 1.0 + 1e-12);
                }
            }
        }
    }

    #[test]
    fn two_stream_validation() {
        assert!(two_stream(1.1, 1.0).is_err());
        assert!(two_stream(-1.1, 1.0).is_err());
        assert!(two_stream(0.0, -1.0).is_err());
        assert!(two_stream(0.0, f64::INFINITY).is_err());
        assert!(two_stream_atmosphere(1.2, 0.0, 1.0).is_err());
        assert!(two_stream_atmosphere(-0.1, 0.0, 1.0).is_err());
        assert!(matches!(
            two_stream(2.0, 1.0),
            Err(DomainError::OutOfRange { .. })
        ));
    }
}

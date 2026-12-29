//! Published experimental correlation datasets encoded as measurement fixtures.
//!
//! This module collects four widely published experimental results in the
//! form used by [`crate::experiment::compare`]: a labelled [`Measurement`]
//! with an explicit 1-sigma-like uncertainty. Each dataset below names
//! its source, the quantity, the flow conditions, and the uncertainty
//! actually encoded, so a validation exercise can state exactly what it
//! is comparing against.
//!
//! Honest framing. Three of the four datasets (Whitaker sphere heat
//! transfer, flat-plate skin friction, and NACA 0012 lift in the linear
//! range) are values generated from the stated equations (published
//! correlations for Whitaker and flat plate, and a nominal linear lift
//! slope for NACA 0012). They are correlation/form values, not digitized
//! raw measurements, and they carry no precision beyond the band stated
//! with each one. The sphere-drag
//! table is a digitization, at decade resolution and with approximate
//! values, of the standard experimental drag curve. Running
//! [`crate::experiment::compare`] against these fixtures is therefore
//! correlation-level validation for the named quantity and regime: it
//! can show that a model reproduces the established correlation, within
//! the stated band. It is not, by itself, validation against raw
//! primary experimental data, and no evidence level is claimed here;
//! registry E-level decisions belong to the integrator and should be
//! conservative.
//!
//! ## Provenance summary
//!
//! - Whitaker sphere Nusselt number. Source: Whitaker (1972), forced
//!   convection heat transfer correlations for a single sphere,
//!   Journal of Heat Transfer 94(4), 379-383. Quantity: Nu based on
//!   sphere diameter. Conditions: 3.5 <= Re <= 7.6e4 and
//!   0.71 <= Pr <= 380, with mu_inf/mu_s the free-stream to surface
//!   viscosity ratio; the dataset fixes that ratio to 1. Uncertainty:
//!   0.20 * Nu. Scatter of data about this correlation is commonly
//!   quoted at order tens of percent (about 30 percent); the encoded
//!   0.20 fraction is a generous band, not a standard deviation fitted
//!   to raw data by this crate.
//! - Flat-plate skin friction. Sources: the laminar Blasius solution
//!   and the Schlichting textbook mixed-layer formula for a smooth
//!   flat plate in zero-pressure-gradient flow. Quantity: average
//!   skin-friction coefficient Cf over plate length (one side).
//!   Conditions: laminar below Re = 5e5, mixed laminar-turbulent
//!   layer from 5e5 to 1e9 (see [`flat_plate_skin_friction`] for the
//!   piecewise formulas), fully turbulent beyond. Uncertainty:
//!   0.10 * Cf, a generous band allowing for transition-location
//!   sensitivity; it is not a precision estimate derived from raw
//!   data by this crate.
//! - Sphere drag standard curve. Source: the standard experimental
//!   smooth-sphere drag curve as compiled by Clift, Grace and Weber
//!   (1978), Bubbles, Drops, and Particles, and reproduced in many
//!   textbooks. Quantity: Cd based on frontal area. Conditions:
//!   smooth sphere, tabulated from Re = 1e2 to 1e6 including the
//!   approximate drag crisis between Re = 2e5 and 3e5. Values are
//!   approximate digitized curve values at the tabulated Reynolds
//!   numbers. Uncertainty: 0.10 * Cd. The crisis location in any
//!   real flow depends on surface roughness and free-stream
//!   turbulence, so the tabulated drop is approximate.
//! - NACA 0012 section lift, linear range only. NACA 0012 is a symmetric
//!   section, so its zero-lift angle is 0 degrees and Cl(0) = 0. The
//!   -2.08 degree zero-lift angle sometimes quoted nearby belongs to a
//!   cambered section (such as NACA 2412), not to NACA 0012. This fixture
//!   represents the linear range only through the nominal lift slope
//!   0.104 per degree (a viscous slope, reduced from the thin-airfoil
//!   2*pi rad^-1 ~ 0.1097 per degree), giving Cl = 0.104 * alpha_deg.
//!   Dataset angles run from -4 to 8 degrees; stall beyond about
//!   12 degrees is excluded and no Cd polar is included.
//!   Uncertainty: 0.02 absolute in Cl, as a stated band rather than
//!   a scatter estimate fitted by this crate.

use crate::experiment::Measurement;

/// Whitaker (1972) Nusselt-number correlation for a heated sphere in
/// forced convection:
///
/// `Nu = 2 + (0.4 * Re^(1/2) + 0.06 * Re^(2/3)) * Pr^0.4 * (mu_inf/mu_s)^0.25`
///
/// The first Reynolds-number exponent is `1/2` (not `0.6`).
///
/// Documented conditions: `3.5 <= Re <= 7.6e4` and
/// `0.71 <= Pr <= 380`, where `Re` and `Pr` are based on sphere
/// diameter and free-stream properties and `mu_ratio` is
/// `mu_inf / mu_s`, the free-stream to surface viscosity ratio.
///
/// The formula is evaluated as written, with no clamping and no
/// input validation: keeping inputs inside the documented range is
/// the caller responsibility. Nonpositive bases therefore follow
/// ordinary `powf` semantics.
pub fn whitaker_sphere_nusselt(re: f64, pr: f64, mu_ratio: f64) -> f64 {
    2.0 + (0.4 * re.sqrt() + 0.06 * re.powf(2.0 / 3.0)) * pr.powf(0.4) * mu_ratio.powf(0.25)
}

/// Whitaker sphere correlation values as a measurement dataset.
///
/// Source and conditions: see [`whitaker_sphere_nusselt`]. One point
/// is generated per Reynolds number in
/// `[10, 100, 1000, 10000, 76000]`, spanning the documented decades
/// up to the upper documented limit of 7.6e4, all at the supplied
/// `prandtl` and with `mu_inf/mu_s = 1`. Each value is the correlation
/// value itself (these are correlation values, not raw measurements),
/// its label records the Reynolds number, Prandtl number, and
/// viscosity ratio, and its uncertainty is `0.20 * Nu` as documented
/// in the module provenance summary.
pub fn whitaker_sphere_nusselt_dataset(prandtl: f64) -> Vec<Measurement> {
    [10.0, 100.0, 1_000.0, 10_000.0, 76_000.0]
        .iter()
        .map(|&re| {
            let value = whitaker_sphere_nusselt(re, prandtl, 1.0);
            Measurement {
                label: format!("Whitaker sphere Nu Re={re:.0} Pr={prandtl} mu_inf/mu_s=1"),
                value,
                uncertainty: 0.20 * value,
            }
        })
        .collect()
}

/// Average skin-friction coefficient Cf for a smooth flat plate in
/// zero-pressure-gradient flow, based on plate length `re`.
///
/// Piecewise definition (standard textbook forms):
///
/// - laminar, `Re < 5e5`: Blasius `Cf = 1.328 / sqrt(Re)`;
/// - mixed laminar-turbulent layer, `5e5 <= Re <= 1e9`:
///   `Cf = 0.074 / Re^0.2 - 1700 / Re`, the Schlichting mixed-layer
///   formula in which the `1700 / Re` term accounts for the laminar
///   run up to transition at `Re = 5e5`;
/// - fully turbulent, `Re > 1e9`: `Cf = 0.074 / Re^0.2`, the
///   Schlichting turbulent form (the transition correction is then
///   negligible; the mixed and turbulent forms agree to a small
///   fraction of a percent at `Re = 1e9`).
///
/// The formula is evaluated as written, with no clamping and no
/// input validation: supplying a positive `re` inside the intended
/// regime is the caller responsibility.
pub fn flat_plate_skin_friction(re: f64) -> f64 {
    if re < 5.0e5 {
        1.328 / re.sqrt()
    } else if re <= 1.0e9 {
        0.074 / re.powf(0.2) - 1700.0 / re
    } else {
        0.074 / re.powf(0.2)
    }
}

/// Flat-plate skin-friction correlation values as a measurement dataset.
///
/// Source, quantity, and conditions: see [`flat_plate_skin_friction`].
/// One point is generated per Reynolds number in
/// `[1e4, 1e5, 1e6, 1e7, 1e8]`. Each value is the correlation value
/// itself (these are correlation values, not raw measurements), its
/// label records the Reynolds number, and its uncertainty is
/// `0.10 * Cf` as documented in the module provenance summary.
pub fn flat_plate_skin_friction_dataset() -> Vec<Measurement> {
    [1.0e4, 1.0e5, 1.0e6, 1.0e7, 1.0e8]
        .iter()
        .map(|&re| {
            let value = flat_plate_skin_friction(re);
            Measurement {
                label: format!("Flat plate Cf Re={re:.0}"),
                value,
                uncertainty: 0.10 * value,
            }
        })
        .collect()
}

/// Tabulated points `(Re, Cd)` of the standard experimental drag
/// curve for a smooth sphere.
///
/// Source: the standard curve compiled by Clift, Grace and Weber
/// (1978) and reproduced in many textbooks; see the module
/// provenance summary. The values below are the commonly published
/// approximate curve values (digitized at decade resolution,
/// uncertainty about 10 percent): (1e2, 1.09), (1e3, 0.43),
/// (1e4, 0.43), (1e5, 0.47), (2e5, 0.47), (3e5, 0.20), (1e6, 0.20).
/// The drop between Re = 2e5 and 3e5 is the approximate drag crisis;
/// its exact location depends on surface roughness and free-stream
/// turbulence.
pub fn sphere_drag_standard_curve() -> Vec<(f64, f64)> {
    vec![
        (1.0e2, 1.09),
        (1.0e3, 0.43),
        (1.0e4, 0.43),
        (1.0e5, 0.47),
        (2.0e5, 0.47),
        (3.0e5, 0.20),
        (1.0e6, 0.20),
    ]
}

/// Sphere drag coefficient from the standard curve tabulated by
/// [`sphere_drag_standard_curve`], interpolated log-log (linear in
/// log Re and log Cd) between tabulated points.
///
/// The tabulated values are reproduced exactly at the tabulated
/// Reynolds numbers. Outside the tabulated range the end values are
/// returned unchanged (clamping, not extrapolation); this includes
/// nonpositive `re`. A NaN input returns NaN.
pub fn sphere_drag_cd(re: f64) -> f64 {
    let curve = sphere_drag_standard_curve();
    if re.is_nan() {
        return f64::NAN;
    }
    if re <= curve[0].0 {
        return curve[0].1;
    }
    let last = curve[curve.len() - 1];
    if re >= last.0 {
        return last.1;
    }
    for pair in curve.windows(2) {
        let (lo_re, lo_cd) = pair[0];
        let (hi_re, hi_cd) = pair[1];
        if re <= hi_re {
            let t = (re.ln() - lo_re.ln()) / (hi_re.ln() - lo_re.ln());
            return (lo_cd.ln() + t * (hi_cd.ln() - lo_cd.ln())).exp();
        }
    }
    last.1
}

/// Sphere standard-curve values as a measurement dataset.
///
/// Source, quantity, and conditions: see
/// [`sphere_drag_standard_curve`]. One point per tabulated Reynolds
/// number, with the tabulated Cd as the value, a label recording
/// the Reynolds number, and uncertainty `0.10 * Cd` reflecting the
/// approximate digitization of the published curve.
pub fn sphere_drag_dataset() -> Vec<Measurement> {
    sphere_drag_standard_curve()
        .iter()
        .map(|&(re, cd)| Measurement {
            label: format!("Sphere Cd Re={re:.0}"),
            value: cd,
            uncertainty: 0.10 * cd,
        })
        .collect()
}

/// NACA 0012 section lift coefficient in the linear range:
///
/// `Cl = 0.104 * alpha_deg`
///
/// NACA 0012 is a symmetric airfoil, so lift is zero at zero incidence
/// (`alpha_deg = 0`, `Cl(0) = 0`). The slope 0.104 per degree is a nominal
/// viscous linear-range value, reduced from the thin-airfoil
/// `2*pi rad^-1` (~0.1097 per degree). The -2.08 degree zero-lift angle
/// sometimes quoted nearby belongs to a cambered section such as
/// NACA 2412 and is not used here. This linear form is the whole content
/// of the encoding: it is valid only in the linear range (the dataset
/// spans -4 to 8 degrees; stall beyond about 12 degrees is excluded)
/// and calling this evaluator far outside that range extrapolates
/// the straight line without any physical claim. No Cd polar is
/// encoded.
pub fn naca0012_cl(alpha_deg: f64) -> f64 {
    0.104 * alpha_deg
}

/// NACA 0012 linear-range lift values as a measurement dataset.
///
/// Source, quantity, and conditions: see [`naca0012_cl`]. One point
/// per angle in `[-4, -2, 0, 2, 4, 6, 8]` degrees, generated from
/// the symmetric zero-lift linear form `Cl = 0.104 * alpha_deg`
/// (a nominal linear-range value, not digitized polar points). Each
/// label records the angle of incidence and the uncertainty is 0.02
/// absolute in Cl for every point, as documented in the module
/// provenance summary.
pub fn naca0012_lift_dataset() -> Vec<Measurement> {
    [-4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0]
        .iter()
        .map(|&alpha| Measurement {
            label: format!("NACA 0012 Cl alpha={alpha:.0} deg"),
            value: naca0012_cl(alpha),
            uncertainty: 0.02,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experiment::compare;

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "actual={actual} expected={expected} tol={tol}"
        );
    }

    fn assert_close_rel(actual: f64, expected: f64, rel: f64) {
        assert_close(actual, expected, rel * expected.abs().max(1.0));
    }

    fn values(measurements: &[Measurement]) -> Vec<f64> {
        measurements.iter().map(|m| m.value).collect()
    }

    fn mean(xs: &[f64]) -> f64 {
        xs.iter().sum::<f64>() / xs.len() as f64
    }

    fn root_mean_square(xs: &[f64]) -> f64 {
        let mean_sq = xs.iter().map(|x| x * x).sum::<f64>() / xs.len() as f64;
        mean_sq.sqrt()
    }

    #[test]
    fn whitaker_evaluator_hand_value_at_re_1e4_pr_0p7() {
        // Whitaker (1972), independently evaluated from the published
        // correlation:
        //   Nu = 2 + (0.4*Re^(1/2) + 0.06*Re^(2/3)) * Pr^0.4 * (mu_inf/mu_s)^0.25
        // At Re = 1e4, Pr = 0.7, mu_inf/mu_s = 1:
        //   Re^(1/2) = 100, Re^(2/3) = 1e4^(2/3) ~ 464.1588834
        //   0.4*100 + 0.06*464.1588834 ~ 67.8495329
        //   Nu ~ 2 + 67.8495329 * 0.7^0.4 ~ 60.82827024695619
        // These numeric constants were computed independently from the
        // published formula (e.g. with Python's math.pow), not copied from
        // the implementation under test. A wrong Re^0.6 exponent would
        // give ~113.263 at this point and fail the check.
        assert_close_rel(
            whitaker_sphere_nusselt(1.0e4, 0.7, 1.0),
            60.828_270_246_956_19,
            1e-12,
        );
        // The viscosity-ratio factor enters as (mu_inf/mu_s)^0.25; at
        // mu_inf/mu_s = 16 that factor is 2, so Nu = 2 + 2*(Nu_1 - 2)
        // ~ 119.65654049391239 (also independently computed).
        assert_close_rel(
            whitaker_sphere_nusselt(1.0e4, 0.7, 16.0),
            119.656_540_493_912_39,
            1e-12,
        );
        let viscosity_factor = (whitaker_sphere_nusselt(1.0e4, 0.7, 16.0) - 2.0)
            / (whitaker_sphere_nusselt(1.0e4, 0.7, 1.0) - 2.0);
        assert_close_rel(viscosity_factor, 2.0, 1e-12);
    }

    #[test]
    fn whitaker_evaluator_monotonic_in_re() {
        let res = [3.5, 10.0, 100.0, 1_000.0, 10_000.0, 76_000.0];
        let nus: Vec<f64> = res
            .iter()
            .map(|&re| whitaker_sphere_nusselt(re, 0.7, 1.0))
            .collect();
        for pair in nus.windows(2) {
            assert!(pair[1] > pair[0], "nus={nus:?}");
        }
    }

    #[test]
    fn whitaker_dataset_shape_values_and_uncertainty() {
        let dataset = whitaker_sphere_nusselt_dataset(0.7);
        let res: [f64; 5] = [10.0, 100.0, 1_000.0, 10_000.0, 76_000.0];
        // Independently evaluated from the published Whitaker correlation at
        // Pr = 0.7 and mu_inf/mu_s = 1, in the same order as `res`.
        let expected: [f64; 5] = [
            3.338_195_333_633_571,
            6.588_949_502_200_677,
            18.169_527_955_451_322,
            60.828_270_246_956_194,
            190.950_246_866_207_7,
        ];
        assert_eq!(dataset.len(), res.len());
        for ((measurement, &re), &expected) in dataset.iter().zip(res.iter()).zip(expected.iter()) {
            assert_close_rel(measurement.value, expected, 1e-12);
            assert_close_rel(measurement.uncertainty, 0.20 * expected, 1e-12);
            assert_eq!(
                measurement.label,
                format!("Whitaker sphere Nu Re={re:.0} Pr=0.7 mu_inf/mu_s=1")
            );
            assert!(measurement.value.is_finite() && measurement.value > 0.0);
        }
    }

    #[test]
    fn flat_plate_blasius_hand_value_at_re_1e6() {
        // Arithmetic of the laminar Blasius formula itself at
        // Re = 1e6: 1.328 / sqrt(1e6) = 1.328e-3. This is the laminar
        // formula value only; the piecewise evaluator does not return
        // it at 1e6, because 1e6 lies in the mixed-layer range (tested
        // separately below).
        let blasius_at_1e6 = 1.328 / 1.0e6f64.sqrt();
        assert_close(blasius_at_1e6, 1.328e-3, 1e-15);
    }

    #[test]
    fn flat_plate_laminar_below_transition() {
        // Below Re = 5e5 the evaluator is the Blasius formula,
        // recomputed here from its constant 1.328.
        for &re in &[1.0e4f64, 1.0e5f64, 4.9e5f64] {
            let expected = 1.328 / re.sqrt();
            assert_close_rel(flat_plate_skin_friction(re), expected, 1e-12);
        }
    }

    #[test]
    fn flat_plate_mixed_and_turbulent_hand_values() {
        // Mixed-layer range 5e5 <= Re <= 1e9, including the boundary
        // Re = 5e5 and the points Re = 1e6 and Re = 1e7: expected
        // values recomputed here from 0.074 / Re^0.2 - 1700 / Re.
        for &re in &[5.0e5f64, 1.0e6f64, 1.0e7f64, 1.0e9f64] {
            let expected = 0.074 / re.powf(0.2) - 1700.0 / re;
            assert_close_rel(flat_plate_skin_friction(re), expected, 1e-12);
        }
        // Fully turbulent range Re > 1e9: the pure Schlichting form
        // 0.074 / Re^0.2, recomputed here.
        let re: f64 = 1.0e10;
        let expected = 0.074 / re.powf(0.2);
        assert_close_rel(flat_plate_skin_friction(re), expected, 1e-12);
        // Continuity sanity at the transition boundary: the Blasius
        // and mixed values at Re = 5e5 agree within a few percent
        // (both recomputed here from their constants).
        let blasius = 1.328 / 5.0e5f64.sqrt();
        let mixed = 0.074 / 5.0e5f64.powf(0.2) - 1700.0 / 5.0e5;
        assert_close(mixed, blasius, 0.10 * blasius);
    }

    #[test]
    fn flat_plate_dataset_shape_values_and_uncertainty() {
        let dataset = flat_plate_skin_friction_dataset();
        let res = [1.0e4, 1.0e5, 1.0e6, 1.0e7, 1.0e8];
        // Expected values recomputed here branch by branch: Blasius
        // for the first two points, mixed-layer form for the rest.
        let expected = [
            1.328 / 1.0e4f64.sqrt(),
            1.328 / 1.0e5f64.sqrt(),
            0.074 / 1.0e6f64.powf(0.2) - 1700.0 / 1.0e6,
            0.074 / 1.0e7f64.powf(0.2) - 1700.0 / 1.0e7,
            0.074 / 1.0e8f64.powf(0.2) - 1700.0 / 1.0e8,
        ];
        assert_eq!(dataset.len(), res.len());
        for ((measurement, &re), &want_value) in dataset.iter().zip(res.iter()).zip(expected.iter())
        {
            assert_close_rel(measurement.value, want_value, 1e-12);
            assert_close_rel(measurement.uncertainty, 0.10 * want_value, 1e-12);
            assert_eq!(measurement.label, format!("Flat plate Cf Re={re:.0}"));
            assert!(measurement.value.is_finite() && measurement.value > 0.0);
        }
    }

    #[test]
    fn sphere_drag_curve_points_and_dataset() {
        let expected = [
            (1.0e2, 1.09),
            (1.0e3, 0.43),
            (1.0e4, 0.43),
            (1.0e5, 0.47),
            (2.0e5, 0.47),
            (3.0e5, 0.20),
            (1.0e6, 0.20),
        ];
        let curve = sphere_drag_standard_curve();
        assert_eq!(curve.len(), expected.len());
        for (&(re, cd), &(want_re, want_cd)) in curve.iter().zip(expected.iter()) {
            assert_close_rel(re, want_re, 1e-15);
            assert_close(cd, want_cd, 1e-15);
        }
        // Measurement view: same values, uncertainty 0.10 * Cd.
        let dataset = sphere_drag_dataset();
        assert_eq!(dataset.len(), expected.len());
        for (measurement, &(re, cd)) in dataset.iter().zip(expected.iter()) {
            assert_close(measurement.value, cd, 1e-15);
            assert_close_rel(measurement.uncertainty, 0.10 * cd, 1e-12);
            assert_eq!(measurement.label, format!("Sphere Cd Re={re:.0}"));
        }
    }

    #[test]
    fn sphere_drag_cd_tabulated_interpolation_and_clamping() {
        // Exact reproduction at the tabulated Reynolds numbers.
        for &(re, cd) in sphere_drag_standard_curve().iter() {
            assert_close_rel(sphere_drag_cd(re), cd, 1e-12);
        }
        // Log-log midpoint between Re = 1e2 and 1e3: the geometric
        // mean of the endpoint Cd values, sqrt(1.09 * 0.43).
        let mid = (1.0e2f64 * 1.0e3f64).sqrt();
        assert_close_rel(sphere_drag_cd(mid), (1.09f64 * 0.43f64).sqrt(), 1e-12);
        // Log-log midpoint across the tabulated drag-crisis drop
        // between Re = 2e5 and 3e5: sqrt(0.47 * 0.20).
        let mid_crisis = (2.0e5f64 * 3.0e5f64).sqrt();
        assert_close_rel(
            sphere_drag_cd(mid_crisis),
            (0.47f64 * 0.20f64).sqrt(),
            1e-12,
        );
        assert!(sphere_drag_cd(3.0e5) < sphere_drag_cd(2.0e5));
        // Clamping outside the tabulated range (no extrapolation),
        // including nonpositive input; NaN propagates.
        assert_close(sphere_drag_cd(1.0), 1.09, 1e-15);
        assert_close(sphere_drag_cd(0.0), 1.09, 1e-15);
        assert_close(sphere_drag_cd(1.0e12), 0.20, 1e-15);
        assert!(sphere_drag_cd(f64::NAN).is_nan());
    }

    #[test]
    fn naca0012_slope_zero_lift_and_hand_values() {
        // NACA 0012 is symmetric: zero lift at alpha = 0 degrees, with a
        // nominal linear-range slope of 0.104 per degree. The independent
        // hand values below are -0.416, -0.208, 0, 0.208, 0.416, 0.624, 0.832
        // at alpha = -4, -2, 0, 2, 4, 6, 8 degrees.
        assert_close(naca0012_cl(0.0), 0.0, 1e-15);
        assert_close_rel(naca0012_cl(4.0), 0.416, 1e-12);
        assert_close_rel(naca0012_cl(-4.0), -0.416, 1e-12);
        let slope = (naca0012_cl(8.0) - naca0012_cl(-4.0)) / 12.0;
        assert_close(slope, 0.104, 1e-15);
        // A cambered-section offset would make Cl(0) non-zero; explicitly
        // pin the symmetric values at both ends of the dataset.
        assert_close_rel(naca0012_cl(8.0), 0.832, 1e-12);
    }

    #[test]
    fn naca0012_dataset_shape_values_and_uncertainty() {
        let dataset = naca0012_lift_dataset();
        let alphas = [-4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0];
        // Independent hand values for Cl = 0.104 * alpha_deg.
        let expected = [-0.416, -0.208, 0.0, 0.208, 0.416, 0.624, 0.832];
        assert_eq!(dataset.len(), alphas.len());
        for ((measurement, &alpha), &expected) in
            dataset.iter().zip(alphas.iter()).zip(expected.iter())
        {
            assert_close(measurement.value, expected, 1e-15);
            assert_close(measurement.uncertainty, 0.02, 1e-15);
            assert_eq!(
                measurement.label,
                format!("NACA 0012 Cl alpha={alpha:.0} deg")
            );
        }
        // The symmetric section has zero lift at zero incidence.
        assert_close(dataset[2].value, 0.0, 1e-15);
    }

    #[test]
    fn whitaker_validation_perfect_and_perturbed() {
        let dataset = whitaker_sphere_nusselt_dataset(0.7);
        let truth = values(&dataset);
        // Perfect predictions (the correlation against itself): all
        // statistics are exactly trivial.
        let perfect = compare(&truth, &dataset).unwrap();
        assert_eq!(perfect.n, dataset.len());
        assert_eq!(perfect.n_with_uncertainty, dataset.len());
        assert_eq!(perfect.rmse, 0.0);
        assert_eq!(perfect.bias, 0.0);
        assert_eq!(perfect.tolerance_coverage, 1.0);
        assert_eq!(perfect.chi2, 0.0);
        assert_eq!(perfect.chi2_per_observation, 0.0);
        // Perturbed predictions at 1.3x. With uncertainty 0.20 * Nu
        // the tolerance band is 0.40 * Nu wide, so a 30 percent offset
        // is still inside the band (tolerance coverage stays 1) but the
        // bias, RMSE, and chi-squared all discriminate: hand values are
        // bias = 0.3 * mean(Nu), rmse = 0.3 * rms(Nu), and
        // chi2 per observation = (0.3 / 0.2)^2 = 2.25.
        let scaled_1p3: Vec<f64> = truth.iter().map(|v| 1.3 * v).collect();
        let report = compare(&scaled_1p3, &dataset).unwrap();
        assert_close_rel(report.bias, 0.3 * mean(&truth), 1e-12);
        assert_close_rel(report.rmse, 0.3 * root_mean_square(&truth), 1e-12);
        assert_close(report.chi2_per_observation, 2.25, 1e-12);
        assert_close(report.chi2, 2.25 * dataset.len() as f64, 1e-12);
        assert_eq!(report.tolerance_coverage, 1.0);
        // Perturbed predictions at 1.5x exceed the tolerance band at
        // every point: tolerance coverage drops to 0,
        // bias = 0.5 * mean(Nu), chi2 per observation = (0.5 / 0.2)^2 =
        // 6.25. The machinery clearly discriminates once the offset
        // exceeds the stated band.
        let scaled_1p5: Vec<f64> = truth.iter().map(|v| 1.5 * v).collect();
        let report = compare(&scaled_1p5, &dataset).unwrap();
        assert_close_rel(report.bias, 0.5 * mean(&truth), 1e-12);
        assert_close_rel(report.rmse, 0.5 * root_mean_square(&truth), 1e-12);
        assert_close(report.chi2_per_observation, 6.25, 1e-12);
        assert_eq!(report.tolerance_coverage, 0.0);
    }

    #[test]
    fn flat_plate_validation_perfect_and_perturbed() {
        let dataset = flat_plate_skin_friction_dataset();
        let truth = values(&dataset);
        // Perfect predictions (the correlation against itself): all
        // statistics are exactly trivial.
        let perfect = compare(&truth, &dataset).unwrap();
        assert_eq!(perfect.n, dataset.len());
        assert_eq!(perfect.n_with_uncertainty, dataset.len());
        assert_eq!(perfect.rmse, 0.0);
        assert_eq!(perfect.bias, 0.0);
        assert_eq!(perfect.tolerance_coverage, 1.0);
        assert_eq!(perfect.chi2, 0.0);
        assert_eq!(perfect.chi2_per_observation, 0.0);
        // Perturbed predictions at 1.3x. With uncertainty 0.10 * Cf
        // the tolerance band is 0.20 * Cf wide, so a 30 percent offset
        // falls outside the band at every point: tolerance coverage
        // drops to 0, and hand-verified values are bias = 0.3 * mean(Cf),
        // rmse = 0.3 * rms(Cf), chi2 per observation = (0.3 / 0.1)^2 = 9.
        let scaled_1p3: Vec<f64> = truth.iter().map(|v| 1.3 * v).collect();
        let report = compare(&scaled_1p3, &dataset).unwrap();
        assert_close_rel(report.bias, 0.3 * mean(&truth), 1e-12);
        assert_close_rel(report.rmse, 0.3 * root_mean_square(&truth), 1e-12);
        assert_close(report.chi2_per_observation, 9.0, 1e-12);
        assert_close(report.chi2, 9.0 * dataset.len() as f64, 1e-12);
        assert_eq!(report.tolerance_coverage, 0.0);
    }
}

//! Harmonic tidal constituents: height as a sum of cosines.
//!
//! A constituent contributes A cos(speed * t - phase), with amplitude A in
//! metres, angular speed in rad/hour, phase in degrees (a lag), and t in
//! hours. This is the equilibrium-tide harmonic form used by tide tables;
//! local amplitudes and phases for a real port come from observation.
//! Standard library only.

use std::f64::consts::PI;

/// One harmonic tidal constituent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TideConstituent {
    pub name: &'static str,
    /// Amplitude in metres.
    pub amplitude: f64,
    /// Angular speed, rad per hour.
    pub speed_rad_per_hour: f64,
    /// Phase lag, degrees.
    pub phase_deg: f64,
}

impl TideConstituent {
    /// Build a constituent from a speed in degrees per hour (the units in
    /// standard harmonic tables), converting to rad/hour.
    pub const fn new(
        name: &'static str,
        amplitude: f64,
        speed_deg_per_hour: f64,
        phase_deg: f64,
    ) -> Self {
        Self {
            name,
            amplitude,
            speed_rad_per_hour: speed_deg_per_hour * PI / 180.0,
            phase_deg,
        }
    }
    /// Phase lag in radians.
    pub fn phase_rad(&self) -> f64 {
        self.phase_deg * PI / 180.0
    }
    /// This constituent alone at time t_hours.
    pub fn height_at(&self, t_hours: f64) -> f64 {
        self.amplitude * (self.speed_rad_per_hour * t_hours - self.phase_rad()).cos()
    }
}

/// Total tidal height (m) at t_hours: the sum over constituents.
pub fn tide_height(constituents: &[TideConstituent], t_hours: f64) -> f64 {
    constituents.iter().map(|c| c.height_at(t_hours)).sum()
}

/// The five principal equilibrium constituents with standard equilibrium
/// amplitudes (m) and speeds (deg/hour, converted to rad/hour here):
/// M2 (principal lunar semidiurnal), S2 (principal solar semidiurnal),
/// N2 (larger lunar elliptic semidiurnal), K1 (luni-solar diurnal) and
/// O1 (principal lunar diurnal). Phases are zero: the caller supplies the
/// phase lags observed at the location of interest.
pub fn m2_s2_n2_o1_standard() -> Vec<TideConstituent> {
    vec![
        TideConstituent::new("M2", 0.242334, 28.9841042, 0.0),
        TideConstituent::new("S2", 0.112841, 30.0, 0.0),
        TideConstituent::new("N2", 0.046398, 28.4397295, 0.0),
        TideConstituent::new("K1", 0.141565, 15.0410686, 0.0),
        TideConstituent::new("O1", 0.100514, 13.9430356, 0.0),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_constituent_peaks_at_amplitude() {
        let c = TideConstituent {
            name: "M2",
            amplitude: 0.7,
            speed_rad_per_hour: 0.5,
            phase_deg: 30.0,
        };
        // Cos argument zero when t = phase / speed.
        let t_peak = c.phase_rad() / c.speed_rad_per_hour;
        assert!((tide_height(&[c], t_peak) - 0.7).abs() < 1e-12);
        // Half a period later the contribution is -A.
        let t_trough = t_peak + PI / c.speed_rad_per_hour;
        assert!((tide_height(&[c], t_trough) + 0.7).abs() < 1e-12);
    }

    #[test]
    fn two_equal_constituents_beat() {
        // Same amplitude, slightly different speeds: constructive at t=0
        // (2A) and fully destructive when the phase difference is pi.
        let a = 0.4;
        let w1 = 1.0;
        let w2 = 1.1;
        let cs = [
            TideConstituent {
                name: "A",
                amplitude: a,
                speed_rad_per_hour: w1,
                phase_deg: 0.0,
            },
            TideConstituent {
                name: "B",
                amplitude: a,
                speed_rad_per_hour: w2,
                phase_deg: 0.0,
            },
        ];
        assert!((tide_height(&cs, 0.0) - 2.0 * a).abs() < 1e-12);
        let t_cancel = PI / (w2 - w1);
        assert!(
            tide_height(&cs, t_cancel).abs() < 1e-12,
            "height at cancel = {}",
            tide_height(&cs, t_cancel)
        );
        // Sampled extremes over a beat cycle approach 2A and 0.
        let mut hi = f64::NEG_INFINITY;
        let mut lo_abs = f64::INFINITY;
        let mut t = 0.0;
        while t <= 2.0 * t_cancel {
            let h = tide_height(&cs, t);
            hi = hi.max(h);
            lo_abs = lo_abs.min(h.abs());
            t += 0.01;
        }
        assert!((hi - 2.0 * a).abs() < 1e-3, "sampled max {hi}");
        assert!(lo_abs < 1e-3, "sampled min |height| {lo_abs}");
    }

    #[test]
    fn height_bounded_by_sum_of_amplitudes() {
        let cs = m2_s2_n2_o1_standard();
        let bound: f64 = cs.iter().map(|c| c.amplitude.abs()).sum();
        let mut t = 0.0;
        while t < 24.0 * 30.0 {
            let h = tide_height(&cs, t);
            assert!(h.abs() <= bound + 1e-12, "t={t} h={h} bound={bound}");
            t += 0.37;
        }
    }

    #[test]
    fn standard_constituents_match_table() {
        let cs = m2_s2_n2_o1_standard();
        assert_eq!(cs.len(), 5);
        let expected: [(&str, f64, f64); 5] = [
            ("M2", 0.242334, 28.9841042),
            ("S2", 0.112841, 30.0),
            ("N2", 0.046398, 28.4397295),
            ("K1", 0.141565, 15.0410686),
            ("O1", 0.100514, 13.9430356),
        ];
        for (c, (name, amp, deg_per_hour)) in cs.iter().zip(expected.iter()) {
            assert_eq!(c.name, *name);
            assert!((c.amplitude - amp).abs() < 1e-12);
            let deg = c.speed_rad_per_hour * 180.0 / PI;
            assert!((deg - deg_per_hour).abs() < 1e-9, "{} speed {deg}", c.name);
            assert_eq!(c.phase_deg, 0.0);
        }
    }
}

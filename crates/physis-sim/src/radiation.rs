//! Thermal radiation: blackbody emission, Wien displacement and net
//! radiative exchange between the two diffuse-gray surfaces of a
//! complete enclosure. All quantities are SI: temperatures in kelvin,
//! areas in square metres, powers in watts, emissive powers in W/m^2.
//!
//! The two surfaces are diffuse, gray and isothermal and form a complete
//! enclosure with no third surface. Their areas and the view factor F12 may
//! differ from those of facing plates: the exchange is that of the three
//! resistances in series, two of the surfaces and one of the space between.
//! What surface 1 does not send to surface 2 falls back on itself.

use std::fmt;

/// Stefan-Boltzmann constant, W/(m^2 K^4). Since the 2019 SI
/// redefinition this is exact: sigma = 2 pi^5 k^4 / (15 h^3 c^2) with
/// exact k, h and c, giving 5.670374419e-8.
pub const STEFAN_BOLTZMANN: f64 = 5.670374419e-8;

/// Wien displacement constant, m K (CODATA value 2.897771955e-3).
pub const WIEN_DISPLACEMENT: f64 = 2.897771955e-3;

/// Shared validation error for the Phase 5 domain modules.
#[derive(Debug, Clone, PartialEq)]
pub enum DomainError {
    /// A value was NaN or infinite.
    NonFinite { field: &'static str },
    /// A value that must be positive was zero or negative.
    NonPositive { field: &'static str },
    /// A value that must be non-negative was negative.
    Negative { field: &'static str },
    /// A value fell outside its allowed interval (bounds documented per call).
    OutOfRange { field: &'static str, value: f64 },
    /// A collection that must be non-empty was empty.
    Empty { field: &'static str },
}

impl fmt::Display for DomainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DomainError::NonFinite { field } => write!(f, "{field} must be finite"),
            DomainError::NonPositive { field } => write!(f, "{field} must be positive"),
            DomainError::Negative { field } => write!(f, "{field} must be non-negative"),
            DomainError::OutOfRange { field, value } => {
                write!(f, "{field} = {value} is outside its allowed range")
            }
            DomainError::Empty { field } => write!(f, "{field} must not be empty"),
        }
    }
}

impl std::error::Error for DomainError {}

pub(crate) fn require_finite(value: f64, field: &'static str) -> Result<f64, DomainError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(DomainError::NonFinite { field })
    }
}

pub(crate) fn require_positive(value: f64, field: &'static str) -> Result<f64, DomainError> {
    require_finite(value, field)?;
    if value <= 0.0 {
        return Err(DomainError::NonPositive { field });
    }
    Ok(value)
}

pub(crate) fn require_non_negative(value: f64, field: &'static str) -> Result<f64, DomainError> {
    require_finite(value, field)?;
    if value < 0.0 {
        return Err(DomainError::Negative { field });
    }
    Ok(value)
}

/// Requires min <= value <= max (both bounds inclusive).
pub(crate) fn require_in_range(
    value: f64,
    field: &'static str,
    min: f64,
    max: f64,
) -> Result<f64, DomainError> {
    require_finite(value, field)?;
    if value < min || value > max {
        return Err(DomainError::OutOfRange { field, value });
    }
    Ok(value)
}

/// Blackbody emissive power sigma * T^4 in W/m^2.
/// Precondition: temperature in kelvin, physically T >= 0. The even
/// power makes the result identical for negative inputs, so checked
/// entry points (such as TwoSurfaceEnclosure::new) enforce T >= 0
/// where a temperature is validated at all.
pub fn blackbody_emissive_power(temp_k: f64) -> f64 {
    let t2 = temp_k * temp_k;
    STEFAN_BOLTZMANN * t2 * t2
}

/// Wavelength of peak spectral emissive power, lambda_max = b / T in
/// metres (Wien displacement law). Precondition: T > 0 kelvin.
pub fn wien_peak(temp_k: f64) -> f64 {
    WIEN_DISPLACEMENT / temp_k
}

fn require_emissivity(value: f64, field: &'static str) -> Result<f64, DomainError> {
    require_positive(value, field)?;
    if value > 1.0 {
        return Err(DomainError::OutOfRange { field, value });
    }
    Ok(value)
}

/// Two diffuse-gray surfaces forming a complete enclosure (see module
/// docs). Areas in m^2,
/// emissivities dimensionless in (0, 1], view factor in (0, 1].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoSurfaceEnclosure {
    pub area1_m2: f64,
    pub area2_m2: f64,
    pub view_factor12: f64,
    pub emissivity1: f64,
    pub emissivity2: f64,
}

impl TwoSurfaceEnclosure {
    pub fn new(
        area1_m2: f64,
        area2_m2: f64,
        view_factor12: f64,
        emissivity1: f64,
        emissivity2: f64,
    ) -> Result<Self, DomainError> {
        require_positive(area1_m2, "area1_m2")?;
        require_positive(area2_m2, "area2_m2")?;
        require_positive(view_factor12, "view_factor12")?;
        if view_factor12 > 1.0 {
            return Err(DomainError::OutOfRange {
                field: "view_factor12",
                value: view_factor12,
            });
        }
        // Reciprocity: A1 F12 = A2 F21, and F21 cannot exceed one.
        if area1_m2 * view_factor12 > area2_m2 * (1.0 + 1e-12) {
            return Err(DomainError::OutOfRange {
                field: "view_factor12",
                value: view_factor12,
            });
        }
        require_emissivity(emissivity1, "emissivity1")?;
        require_emissivity(emissivity2, "emissivity2")?;
        Ok(Self {
            area1_m2,
            area2_m2,
            view_factor12,
            emissivity1,
            emissivity2,
        })
    }

    /// True when surface 1 sees only surface 2, F12 = 1.
    pub fn is_complete_enclosure(&self) -> bool {
        self.view_factor12 == 1.0
    }

    /// Net radiative rate from surface 1 to surface 2 in watts:
    /// q12 = sigma (T1^4 - T2^4) / R with
    /// R = (1 - e1)/(e1 A1) + 1/(A1 F12) + (1 - e2)/(e2 A2).
    /// Positive when T1 > T2. For equal areas and F12 = 1 this is the
    /// facing-plate formula, A sigma (T1^4 - T2^4) / (1/e1 + 1/e2 - 1).
    /// Precondition: temperatures in kelvin, physically >= 0.
    pub fn net_rate(&self, t1_k: f64, t2_k: f64) -> f64 {
        let surface = |emissivity: f64, area: f64| (1.0 - emissivity) / (emissivity * area);
        let resistance = surface(self.emissivity1, self.area1_m2)
            + 1.0 / (self.area1_m2 * self.view_factor12)
            + surface(self.emissivity2, self.area2_m2);
        (blackbody_emissive_power(t1_k) - blackbody_emissive_power(t2_k)) / resistance
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enclosure() -> TwoSurfaceEnclosure {
        TwoSurfaceEnclosure::new(2.0, 2.0, 1.0, 0.9, 0.8).unwrap()
    }

    #[test]
    fn blackbody_zero_and_value() {
        assert!((blackbody_emissive_power(0.0)).abs() == 0.0);
        let expected = STEFAN_BOLTZMANN * 5800.0_f64.powi(4);
        let got = blackbody_emissive_power(5800.0);
        assert!(((got - expected) / expected).abs() < 1e-12);
        // Solar-surface scale: about 6.4e7 W/m^2 at 5800 K.
        assert!((got - 64_168_769.0).abs() / got < 1e-6);
    }

    #[test]
    fn unequal_areas_and_view_factors() {
        // A small body in a large room: the room's emissivity hardly matters.
        let body = TwoSurfaceEnclosure::new(1.0, 1000.0, 1.0, 0.9, 0.5).unwrap();
        let black = blackbody_emissive_power(400.0) - blackbody_emissive_power(300.0);
        let expected = black / (1.0 / 0.9 + (1.0 / 0.5 - 1.0) / 1000.0);
        let rate = body.net_rate(400.0, 300.0);
        assert!((rate / expected - 1.0).abs() < 1e-12, "{rate} {expected}");
        // The same enclosure from the room's side, F21 = A1 F12 / A2.
        let room = TwoSurfaceEnclosure::new(1000.0, 1.0, 0.001, 0.5, 0.9).unwrap();
        assert!((room.net_rate(300.0, 400.0) / rate + 1.0).abs() < 1e-12);
        // Black surfaces exchange A1 F12 (E1 - E2).
        let partial = TwoSurfaceEnclosure::new(2.0, 3.0, 0.4, 1.0, 1.0).unwrap();
        assert!((partial.net_rate(400.0, 300.0) / (0.8 * black) - 1.0).abs() < 1e-12);
        // F21 = 1000 is impossible.
        assert!(matches!(
            TwoSurfaceEnclosure::new(1000.0, 1.0, 1.0, 0.5, 0.9),
            Err(DomainError::OutOfRange { .. })
        ));
    }

    #[test]
    fn net_rate_equilibrium_is_zero() {
        let e = enclosure();
        assert!((e.net_rate(300.0, 300.0)).abs() == 0.0);
        assert!((e.net_rate(1234.5, 1234.5)).abs() == 0.0);
    }

    #[test]
    fn net_rate_sign_and_antisymmetry() {
        let e = enclosure();
        let forward = e.net_rate(1000.0, 300.0);
        let reverse = e.net_rate(300.0, 1000.0);
        assert!(forward > 0.0);
        assert!(reverse < 0.0);
        assert!(((forward + reverse) / forward).abs() < 1e-12);
    }

    #[test]
    fn net_rate_matches_hand_formula() {
        let e = enclosure();
        // Hand value: 2 * sigma * (1000^4 - 300^4) / (1/0.9 + 1/0.8 - 1).
        let sigma = 5.670374419e-8_f64;
        let expected =
            2.0 * sigma * (1000.0_f64.powi(4) - 300.0_f64.powi(4)) / (1.0 / 0.9 + 1.0 / 0.8 - 1.0);
        let got = e.net_rate(1000.0, 300.0);
        assert!(((got - expected) / expected).abs() < 1e-12);
        assert!(((got - 82_644.89710343657) / got).abs() < 1e-9);
    }

    #[test]
    fn wien_peak_value() {
        let lambda = wien_peak(5800.0);
        assert!(((lambda - 2.897771955e-3 / 5800.0) / lambda).abs() < 1e-12);
        // About 500 nm for a 5800 K blackbody.
        assert!((lambda - 4.996158543103448e-07).abs() / lambda < 1e-9);
        assert!(wien_peak(1000.0) > wien_peak(2000.0));
    }

    #[test]
    fn enclosure_validation() {
        assert!(matches!(
            TwoSurfaceEnclosure::new(0.0, 2.0, 1.0, 0.9, 0.8),
            Err(DomainError::NonPositive { .. })
        ));
        assert!(matches!(
            TwoSurfaceEnclosure::new(2.0, -1.0, 1.0, 0.9, 0.8),
            Err(DomainError::NonPositive { .. })
        ));
        assert!(matches!(
            TwoSurfaceEnclosure::new(2.0, 2.0, 0.0, 0.9, 0.8),
            Err(DomainError::NonPositive { .. })
        ));
        assert!(matches!(
            TwoSurfaceEnclosure::new(2.0, 2.0, 1.1, 0.9, 0.8),
            Err(DomainError::OutOfRange { .. })
        ));
        assert!(matches!(
            TwoSurfaceEnclosure::new(2.0, 2.0, 1.0, 0.0, 0.8),
            Err(DomainError::NonPositive { .. })
        ));
        assert!(matches!(
            TwoSurfaceEnclosure::new(2.0, 2.0, 1.0, 0.9, 1.5),
            Err(DomainError::OutOfRange { .. })
        ));
        assert!(matches!(
            TwoSurfaceEnclosure::new(f64::NAN, 2.0, 1.0, 0.9, 0.8),
            Err(DomainError::NonFinite { .. })
        ));
        // Blackbody limit e = 1 is allowed, as is F12 = 1 itself.
        let bb = TwoSurfaceEnclosure::new(1.0, 1.0, 1.0, 1.0, 1.0).unwrap();
        assert!(bb.is_complete_enclosure());
        assert!((bb.view_factor12 - 1.0).abs() == 0.0);
        // Blackbody-blackbody rate reduces to A sigma (T1^4 - T2^4).
        let expected = blackbody_emissive_power(500.0) - blackbody_emissive_power(300.0);
        let got = bb.net_rate(500.0, 300.0);
        assert!(((got - expected) / expected).abs() < 1e-12);
    }
}

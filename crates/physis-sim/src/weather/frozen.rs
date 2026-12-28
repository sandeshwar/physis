//! Bulk phase equilibrium with no supercooling. At the melting point,
//! conserve latent energy by allowing liquid and ice to coexist. This
//! excludes explicit ice nucleation, hail and crystal growth kinetics.
use super::{Air, AtmosphereConfig, CP, LATENT, saturation};

pub(super) const FUSION: f64 = 334_000.;
const MELT: f64 = 273.15;

/// Water content in kg per kg of dry air.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Frozen {
    /// Cloud ice carried by the wind.
    pub ice: f64,
    /// Precipitating ice moving downward relative to the air.
    pub snow: f64,
}

pub(super) fn equilibrium(t: f64, p: f64) -> f64 {
    if t >= MELT {
        return saturation(t, p);
    }
    // Magnus formula over ice, continuous at the melting point.
    let tc = t - MELT;
    let e = 611.2 * (22.46 * tc / (272.62 + tc)).exp();
    0.622 * e / (p - e)
}

impl Frozen {
    pub(super) fn total(&self) -> f64 {
        self.ice + self.snow
    }
    pub(super) fn validate(&self) -> Result<(), String> {
        if !(0.0..=0.1).contains(&self.ice) || !(0.0..=0.1).contains(&self.snow) {
            Err("ice and snow each require 0 to 0.1 kg/kg".into())
        } else {
            Ok(())
        }
    }

    pub(super) fn adjust(
        &mut self,
        a: &mut Air,
        p: f64,
        cfg: &AtmosphereConfig,
        dt: f64,
    ) -> Result<(), String> {
        let precip = a.rain + self.snow;
        let cloud = a.cloud + self.ice;
        let total = a.vapor + cloud + precip;
        if cloud + precip == 0. && a.vapor <= equilibrium(a.temperature, p) {
            return Ok(());
        }
        // Rain evaporation and snow sublimation share the same time scale.
        // The retained precipitation changes phase but cannot evaporate.
        let evap = if cfg.rain_evaporation > 0. {
            -(-dt / cfg.rain_evaporation).exp_m1()
        } else {
            0.
        };
        let available = (a.vapor + cloud + precip * evap).min(total);
        let vapor_at = |t: f64| equilibrium(t, p).min(available);

        // Enthalpy is monotone in temperature except for an upward jump
        // at melting. At that point, recover the fractional ice content
        // from the enthalpy within the jump instead of crossing it.
        let target = CP * (a.temperature - MELT) + LATENT * a.vapor - FUSION * self.total();
        let vapor = vapor_at(MELT);
        let warm = LATENT * vapor;
        let cold = warm - FUSION * (total - vapor);
        let (temperature, fraction) = if (cold..=warm).contains(&target) {
            let fraction = if warm > cold {
                (warm - target) / (warm - cold)
            } else {
                0.
            };
            (MELT, fraction)
        } else {
            let (mut low, mut high, ice) = if target < cold {
                (240., MELT, 1.)
            } else {
                (MELT, 330., 0.)
            };
            let residual = |t: f64| {
                let v = vapor_at(t);
                CP * (t - MELT) + LATENT * v - FUSION * ice * (total - v) - target
            };
            if residual(low) > 1e-8 || residual(high) < -1e-8 {
                return Err("water phase change exceeds atmospheric temperature range".into());
            }
            for _ in 0..48 {
                let mid = 0.5 * (low + high);
                if residual(mid) > 0. {
                    high = mid;
                } else {
                    low = mid;
                }
            }
            (0.5 * (low + high), ice)
        };
        a.temperature = temperature;
        a.vapor = vapor_at(temperature);
        let condensate = total - a.vapor;
        let falling = precip.min(condensate);
        let suspended = condensate - falling;
        self.snow = falling * fraction;
        a.rain = falling - self.snow;
        self.ice = suspended * fraction;
        a.cloud = suspended - self.ice;
        // Reuse the bulk precipitation time scale for aggregation.
        let converted = (suspended - cfg.cloud_threshold).max(0.) * -(-dt / cfg.rain_time).exp_m1();
        let snow = converted * fraction;
        self.snow += snow;
        self.ice = (self.ice - snow).max(0.);
        let rain = converted - snow;
        a.rain += rain;
        a.cloud = (a.cloud - rain).max(0.);
        a.accrete(cfg, dt);
        self.validate()?;
        a.validate()
    }
}

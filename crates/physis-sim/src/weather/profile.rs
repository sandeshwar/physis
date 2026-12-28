//! User-supplied, horizontally uniform temperature and humidity profiles.

use super::{Air, AtmosphereConfig, Convection, G, Wind, frozen, saturation};

const HEADER: &str = "height_m,temperature_K,humidity_fraction";

fn row(text: &str, line: usize) -> Result<[f64; 3], String> {
    let mut parts = text.split(',');
    let mut values = [0.; 3];
    for x in &mut values {
        *x = parts
            .next()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("profile line {line}: expected three finite numbers"))?;
    }
    let [z, t, h] = values;
    if parts.next().is_some() || z < 0. || !(240.0..=330.).contains(&t) || !(0.0..=1.).contains(&h)
    {
        return Err(format!(
            "profile line {line}: expected height in m, temperature in 240–330 K and humidity fraction in 0–1"
        ));
    }
    Ok(values)
}

// Exact integral of dz / T along a linear temperature segment.
// The analytic limit at constant temperature avoids division by zero.
fn integral(dz: f64, start: f64, end: f64) -> f64 {
    let x = (end - start) / start;
    dz / start * if x == 0. { 1. } else { x.ln_1p() / x }
}

impl<F: Wind> Convection<F> {
    /// Initialize a horizontally uniform atmosphere without a smoke plume.
    /// CSV header must be `height_m,temperature_K,humidity_fraction`.
    /// Humidity is the vapour mixing ratio divided by its saturation value.
    /// Heights increase strictly from zero through at least the domain top.
    /// Temperature and humidity are interpolated linearly to layer centres.
    /// The hydrostatic pressure uses the entire piecewise linear profile
    /// with 101325 Pa at the ground and the dry air gas constant.
    /// This replaces the initial temperature, lapse rate and humidity in
    /// the config. Those config entries remain subject to normal validation.
    pub fn from_profile_csv(cfg: AtmosphereConfig, csv: &str) -> Result<Self, String> {
        cfg.validate(F::DIM)?;
        let mut lines = csv.lines();
        if lines.next().map(str::trim) != Some(HEADER) {
            return Err(format!("profile must have header {HEADER}"));
        }
        let mut low = row(lines.next().ok_or("missing profile data")?, 2)?;
        if low[0] != 0. {
            return Err("profile must start at height 0 m".into());
        }
        let mut sum = 0.;
        let mut pressures = Vec::with_capacity(cfg.n);
        let layer = cfg.n.pow(F::DIM - 1);
        let mut cells = Vec::with_capacity(cfg.n * layer);
        for (i, line) in lines.enumerate() {
            let high = row(line, i + 3)?;
            let dz = high[0] - low[0];
            if dz <= 0. {
                return Err(format!(
                    "profile line {}: heights must strictly increase",
                    i + 3
                ));
            }
            while pressures.len() < cfg.n {
                let z = cfg.height(pressures.len());
                if z > high[0] {
                    break;
                }
                let distance = z - low[0];
                let lerp = |j: usize| low[j] + (distance / dz) * (high[j] - low[j]);
                let temperature = lerp(1);
                let integral = sum + integral(distance, low[1], temperature);
                let pressure = 101325. * (-G / 287.05 * integral).exp();
                let saturated = if cfg.ice {
                    frozen::equilibrium(temperature, pressure)
                } else {
                    saturation(temperature, pressure)
                };
                let air = Air {
                    vapor: lerp(2) * saturated,
                    ..Air::dry(temperature)
                };
                air.validate()
                    .map_err(|e| format!("profile at {z} m: {e}"))?;
                pressures.push(pressure);
                cells.resize(cells.len() + layer, air);
            }
            sum += integral(dz, low[1], high[1]);
            low = high;
        }
        if low[0] < cfg.side || pressures.len() != cfg.n {
            return Err(format!(
                "profile must reach the domain top at {} m",
                cfg.side
            ));
        }
        let mut state = Self::new(cfg, cells)?;
        state.pressures = pressures;
        Ok(state)
    }

    /// Reference pressures for saturation adjustment in Pa, bottom first.
    pub fn hydrostatic_pressures(&self) -> &[f64] {
        &self.pressures
    }
}

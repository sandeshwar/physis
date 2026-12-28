//! Conductive transport uses the same interior faces as the gas. The
//! radiation model describes local exchange with a prescribed environment,
//! without scattering, occlusion or absorption of neighbouring cells' light.
use super::{Cell, Gas, State};
use physis_discir::KahanSum;

/// Grey, optically thin gas with Fourier conduction. Set either transport
/// coefficient to zero to disable that process. A radiating gas exchanges
/// energy with an external black-body environment at a fixed temperature.
#[derive(Debug, Clone, Copy)]
pub struct HeatTransfer {
    /// Gas constant in J/(kg K). Must agree with any reaction model.
    pub gas_constant: f64,
    /// Uniform thermal conductivity in W/(m K).
    pub conductivity: f64,
    /// Planck-mean absorption coefficient in 1/m.
    pub absorption: f64,
    /// Radiation temperature of the surroundings, in K.
    pub background: f64,
}

impl Default for HeatTransfer {
    fn default() -> Self {
        Self {
            gas_constant: 287.,
            conductivity: 0.,
            absorption: 0.,
            background: 290.,
        }
    }
}

impl Gas {
    /// Enable heat transport on a fresh gas. Conductive heat flux vanishes
    /// at walls and open edges. Periodic boundaries connect opposite cells.
    /// Open edges can still exchange energy through gas motion.
    pub fn with_heat_transfer(mut self, heat: HeatTransfer) -> Result<Self, String> {
        if self.time != 0. || self.heat.is_some() {
            return Err("heat transfer requires fresh gas".into());
        }
        if !heat.gas_constant.is_normal()
            || heat.gas_constant <= 0.
            || [heat.conductivity, heat.absorption, heat.background]
                .iter()
                .any(|v| !v.is_finite() || *v < 0.)
        {
            return Err("heat transfer needs a positive gas constant and nonnegative finite conductivity, absorption and background temperature".into());
        }
        if self
            .reaction
            .as_ref()
            .is_some_and(|r| r.gas_constant() != heat.gas_constant)
        {
            return Err("heat transfer and chemistry require the same gas constant".into());
        }
        if heat.conductivity > 0. || heat.absorption > 0. {
            self.heat = Some(heat);
        }
        Ok(self)
    }

    /// Net energy radiated to the background in J since initialization.
    /// Negative values denote absorption from hotter surroundings. Add this
    /// quantity to [Gas::total_energy] for the closed-domain balance.
    pub fn radiated_energy(&self) -> f64 {
        self.radiated.value()
    }
}

impl HeatTransfer {
    pub(super) fn conduction_rate(self, gas: &Gas, minimum_density: f64) -> f64 {
        if self.conductivity == 0. {
            return 0.;
        }
        let diffusivity =
            self.conductivity * (gas.gamma - 1.) / self.gas_constant / minimum_density;
        (0..3)
            .filter(|&i| gas.shape[i] > 1)
            .map(|i| 2. * diffusivity / gas.spacing[i] / gas.spacing[i])
            .sum()
    }

    /// Net loss per m³ is 4 κ σ (T⁴ − T_bg⁴). Integrate as a relaxation
    /// towards T_bg. The exponential midpoint keeps T between the two
    /// endpoint temperatures and resolves the T³ dependence by subcycling.
    pub(super) fn radiate(
        self,
        state: &mut [State],
        gamma: f64,
        volume: f64,
        dt: f64,
        ledger: &mut KahanSum,
    ) -> Result<(), String> {
        const SIGMA: f64 = 5.670374419e-8;
        let b = self.background;
        let cv = self.gas_constant / (gamma - 1.);
        for u in state {
            let q = Cell::recover(*u, gamma).ok_or("invalid gas before radiation")?;
            let t0 = q.pressure / q.density / self.gas_constant;
            let capacity = q.density * cv;
            if !t0.is_normal() || !capacity.is_normal() {
                return Err("radiation temperature or heat capacity out of range".into());
            }
            let coefficient = 4. * SIGMA * self.absorption / capacity;
            // Factor T⁴ − b⁴ to avoid cancellation near equilibrium.
            let rate = |t: f64| coefficient * (t + b) * (t * t + b * b);
            let mut remaining = dt;
            let mut t = t0;
            let mut iterations = 0;
            while remaining > 0. && t != b {
                let speed = rate(t.max(b));
                if !speed.is_finite() || iterations >= 1024 {
                    return Err("radiative relaxation needs a shorter interval".into());
                }
                let h = remaining.min(0.025 / speed);
                let mid = t - (t - b) * -(-0.5 * h * rate(t)).exp_m1();
                t -= (t - b) * -(-h * rate(mid)).exp_m1();
                remaining -= h;
                iterations += 1;
            }
            let loss = capacity * (t0 - t);
            u[4] -= loss;
            ledger.add(loss * volume);
            if !ledger.value().is_finite()
                || !Cell::recover(*u, gamma).is_some_and(|c| c.sound(gamma).is_normal())
            {
                return Err("radiative heat transfer outside numerical range".into());
            }
        }
        Ok(())
    }
}

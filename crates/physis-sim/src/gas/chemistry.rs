//! A global reaction with optional intermediate conversion. This model deliberately has no species-specific
//! heat capacities or detailed chemistry. Gas transport may separately
//! include species diffusion and radiation.

use super::{Cell, Combustion, Gas, State};
use physis_discir::KahanSum;

/// Composition by mass. Inputs to [Gas::with_finite_rate] are fractions,
/// [Gas::species_density] returns kg/m³ and [Gas::species_masses] returns kg.
/// Any mass not assigned to these species is inert carrier gas.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Species {
    pub fuel: f64,
    pub oxidizer: f64,
    pub products: f64,
}

/// A one-step, irreversible reaction in a calorically perfect gas.
/// For each kg of fuel consumed, `oxidizer_ratio` kg of oxidizer is consumed
/// and their combined mass becomes products. All species use the same gas
/// constant and heat capacity ratio. The rate in kg/(m³ s) is
/// `rate_constant * exp(-activation_temperature / T) * rho_f * rho_o`
/// with T in kelvin and the local fuel and oxidizer densities in kg/m³.
///
/// The default is an illustrative model for a fictitious mixture. It is
/// unsuitable for predicting real ignition, flame speeds or hazard loads.
#[derive(Clone, Copy, Debug)]
pub struct FiniteRate {
    /// Specific gas constant in J/(kg K).
    pub gas_constant: f64,
    /// Pre-exponential factor in m³/(kg s).
    pub rate_constant: f64,
    /// Activation energy divided by the universal gas constant, in K.
    /// Zero gives an exactly integrable temperature-independent rate.
    pub activation_temperature: f64,
    /// Oxidizer mass consumed per unit fuel mass.
    pub oxidizer_ratio: f64,
    /// Heat released in J per kg of fuel consumed.
    pub heat: f64,
}

impl Default for FiniteRate {
    fn default() -> Self {
        Self {
            gas_constant: 287.,
            rate_constant: 80_000.,
            activation_temperature: 4500.,
            oxidizer_ratio: 1.,
            heat: 500_000.,
        }
    }
}

impl FiniteRate {
    // Exact isothermal reaction progress. The quantities O and sF decay by
    // the same amount, so their difference is constant. Integrating the
    // separated ODE for the smaller one gives an exponential for unequal
    // reactants and a rational function when O = sF. exp_m1 avoids cancellation.
    fn isothermal(self, fuel: f64, oxygen: f64, temperature: f64, dt: f64) -> f64 {
        let scaled = self.oxidizer_ratio * fuel;
        let large = scaled.max(oxygen);
        let small = scaled.min(oxygen);
        if small == 0. {
            return 0.;
        }
        let k = self.rate_constant * (-self.activation_temperature / temperature).exp();
        let tau = k * dt * large;
        let gap = (large - small) / large;
        let fraction = if tau.is_infinite() {
            1.
        } else if gap == 0. {
            tau / (1. + tau)
        } else {
            let loss = -(-gap * tau).exp_m1();
            loss / (gap + (small / large) * loss)
        };
        fuel.min(oxygen / self.oxidizer_ratio) * fraction.min(1.)
    }

    // Midpoint quadrature for the Arrhenius factor. At fixed volume T is
    // affine in consumed fuel, so integrate only one scalar. Bound growth of
    // the rate within each source substep, independently of the Euler CFL.
    fn consumed(
        self,
        fuel: f64,
        oxygen: f64,
        cell: Cell,
        gamma: f64,
        dt: f64,
    ) -> Result<f64, String> {
        if fuel == 0. || oxygen == 0. {
            return Ok(0.);
        }
        let t0 = temperature(cell, self.gas_constant)?;
        let limit = fuel.min(oxygen / self.oxidizer_ratio);
        let rise = (gamma - 1.) * self.heat / self.gas_constant;
        let temp = |burnt: f64| t0 + rise * (burnt / cell.density);
        if !(self.oxidizer_ratio * fuel).is_finite() || !temp(limit).is_finite() {
            return Err("finite-rate reaction outside numerical range".into());
        }
        let mut burnt = 0_f64;
        let mut remaining = dt;
        let mut h = dt;
        for _ in 0..4096 {
            if remaining == 0. || burnt == limit {
                return Ok(burnt);
            }
            let f = fuel - burnt;
            let o = (oxygen - self.oxidizer_ratio * burnt).max(0.);
            let t = temp(burnt);
            let half = self.isothermal(f, o, t, h * 0.5);
            let advance = self.isothermal(f, o, temp(burnt + half), h);
            let end = (burnt + advance).min(limit);
            let t1 = temp(end);
            // log(k1/k0) = Ta (1/T0 - 1/T1).
            if (self.activation_temperature / t) * ((t1 - t) / t1) > 0.01 {
                h *= 0.5;
                continue;
            }
            if h <= 0. || remaining - h == remaining {
                return Err("unresolved finite-rate reaction, request a shorter interval".into());
            }
            burnt = end;
            remaining -= h;
            h = (h * 2.).min(remaining);
        }
        Err("too many reaction substeps, request a shorter interval".into())
    }
}

fn temperature(cell: Cell, gas_constant: f64) -> Result<f64, String> {
    let t = (cell.pressure / cell.density) / gas_constant;
    if !t.is_normal() {
        return Err("gas temperature out of range".into());
    }
    Ok(t)
}

#[derive(Debug, Clone)]
enum Chemistry {
    Premixed(Combustion),
    Finite {
        law: FiniteRate,
        // Oxidizer and products. The original premixed path needs neither.
        other: Vec<[f64; 2]>,
    },
}

#[derive(Debug, Clone)]
struct Conversion {
    density: Vec<f64>,
    time: f64,
    // Heat per kg of intermediate converted to stable products.
    heat: f64,
    fraction: f64,
    converted: KahanSum,
}

#[derive(Debug, Clone)]
pub(super) struct Reaction {
    chemistry: Chemistry,
    unburned: Vec<f64>,
    burned_density: KahanSum,
    conversion: Option<Conversion>,
}

impl Reaction {
    pub(super) fn gas_constant(&self) -> f64 {
        match self.chemistry {
            Chemistry::Premixed(law) => law.gas_constant,
            Chemistry::Finite { law, .. } => law.gas_constant,
        }
    }

    fn heat(&self) -> f64 {
        match &self.chemistry {
            Chemistry::Premixed(law) => law.heat,
            Chemistry::Finite { law, .. } => law.heat,
        }
    }

    pub(super) fn maximum_release(&self, i: usize) -> f64 {
        match &self.chemistry {
            Chemistry::Premixed(law) => self.unburned[i] * law.heat,
            Chemistry::Finite { law, other } => {
                self.unburned[i].min(other[i][0] / law.oxidizer_ratio) * law.heat
                    + self
                        .conversion
                        .as_ref()
                        .map_or(0., |c| c.density[i] * c.heat)
            }
        }
    }

    pub(super) fn step_limit(&self) -> f64 {
        match &self.chemistry {
            Chemistry::Premixed(law) => 0.05 * law.burn_time,
            // Continuous kinetics subcycle locally for thermal feedback.
            Chemistry::Finite { .. } => self
                .conversion
                .as_ref()
                .map_or(f64::INFINITY, |c| 0.25 * c.time),
        }
    }

    fn values(&self, i: usize) -> [f64; 4] {
        let [oxygen, products] = match &self.chemistry {
            Chemistry::Premixed(_) => [0.; 2],
            Chemistry::Finite { other, .. } => other[i],
        };
        [
            self.unburned[i],
            oxygen,
            products,
            self.conversion.as_ref().map_or(0., |c| c.density[i]),
        ]
    }

    // Every species follows the same upwind mass flux, including products.
    pub(super) fn flux(&self, i: usize, density: f64, mass_flux: f64) -> [f64; 4] {
        self.values(i).map(|mass| mass_flux * (mass / density))
    }

    pub(super) fn advect<const N: usize>(
        &mut self,
        i: usize,
        density: f64,
        flux: [f64; N],
        dt: f64,
    ) -> bool {
        let old = self.values(i);
        let mut next: [f64; N] = std::array::from_fn(|a| old[a] + flux[a] * dt);
        let tol = 128. * f64::EPSILON * density;
        if next.iter().any(|m| !m.is_finite() || *m < -tol) {
            return false;
        }
        next = next.map(|m| m.max(0.));
        let sum = next.iter().sum::<f64>();
        if !sum.is_finite() || sum > density + tol {
            return false;
        }
        if sum > density {
            // Fraction sums may exceed unity only by roundoff.
            next = next.map(|m| m * (density / sum));
        }
        if let Some(c) = &mut self.conversion {
            c.density[i] = next[3];
        }
        self.unburned[i] = next[0];
        if let Chemistry::Finite { other, .. } = &mut self.chemistry {
            other[i] = [next[1], next[2]];
        }
        true
    }

    pub(super) fn burn(&mut self, state: &mut [State], gamma: f64, dt: f64) -> Result<(), String> {
        // Symmetric splitting brackets reactant consumption with exact
        // first-order intermediate conversion, including fuel-depleted cells.
        self.convert(state, dt * 0.5)?;
        for (i, (fuel, u)) in self.unburned.iter_mut().zip(state.iter_mut()).enumerate() {
            if *fuel == 0. {
                continue;
            }
            let cell = Cell::recover(*u, gamma).ok_or("invalid gas state")?;
            let (burnt, heat) = match &mut self.chemistry {
                Chemistry::Premixed(law) => {
                    if temperature(cell, law.gas_constant)? < law.ignition {
                        continue;
                    }
                    (*fuel * -(-dt / law.burn_time).exp_m1(), law.heat)
                }
                Chemistry::Finite { law, other } => {
                    let [oxidizer, products] = &mut other[i];
                    let mut primary = *law;
                    if let Some(c) = &self.conversion {
                        primary.heat *= 1. - c.fraction;
                    }
                    let burnt = primary.consumed(*fuel, *oxidizer, cell, gamma, dt)?;
                    let oxygen = (burnt * law.oxidizer_ratio).min(*oxidizer);
                    *oxidizer -= oxygen;
                    if let Some(c) = &mut self.conversion {
                        c.density[i] += burnt + oxygen;
                    } else {
                        *products += burnt + oxygen;
                    }
                    (burnt, primary.heat)
                }
            };
            *fuel -= burnt;
            self.burned_density.add(burnt);
            u[4] += burnt * heat;
            if !Cell::recover(*u, gamma).is_some_and(|q| q.sound(gamma).is_normal()) {
                return Err("heat release exceeds numerical range".into());
            }
        }
        self.convert(state, dt * 0.5)
    }

    fn convert(&mut self, state: &mut [State], dt: f64) -> Result<(), String> {
        if let (Some(c), Chemistry::Finite { other, .. }) =
            (&mut self.conversion, &mut self.chemistry)
        {
            let fraction = -(-dt / c.time).exp_m1();
            for ((mass, cell), species) in c.density.iter_mut().zip(state).zip(other) {
                let converted = *mass * fraction;
                *mass -= converted;
                species[1] += converted;
                cell[4] += converted * c.heat;
                c.converted.add(converted);
                if !cell[4].is_finite() {
                    return Err("secondary heat release exceeds numerical range".into());
                }
            }
        }
        Ok(())
    }
}

impl Gas {
    /// Split finite-rate heating between fuel consumption and a subsequent
    /// irreversible first-order conversion of intermediate into final products.
    /// Set a positive lifetime in seconds and a delayed energy fraction in
    /// (0,1]. Any initially supplied products are stable.
    pub fn with_intermediate(mut self, time: f64, fraction: f64) -> Result<Self, String> {
        let r = self
            .reaction
            .as_mut()
            .ok_or("intermediate requires finite-rate chemistry")?;
        let Chemistry::Finite { law, .. } = &r.chemistry else {
            return Err("intermediate requires finite-rate chemistry".into());
        };
        let heat = law.heat * fraction / (1. + law.oxidizer_ratio);
        if self.time != 0.
            || r.conversion.is_some()
            || !time.is_normal()
            || time <= 0.
            || !(0. < fraction && fraction <= 1.)
            || !heat.is_normal()
        {
            return Err("expected an initial finite-rate gas, positive lifetime and delayed heat fraction in (0,1]".into());
        }
        r.conversion = Some(Conversion {
            density: vec![0.; self.state.len()],
            time,
            heat,
            fraction,
            converted: KahanSum::new(),
        });
        Ok(self)
    }

    /// Intermediate mass densities, kg/m³ in x-fastest order.
    pub fn intermediate_density(&self) -> Option<&[f64]> {
        Some(&self.reaction.as_ref()?.conversion.as_ref()?.density)
    }

    /// Integrated mass awaiting conversion to stable products, kg.
    pub fn intermediate_mass(&self) -> Option<f64> {
        Some(
            KahanSum::sum_of(self.intermediate_density()?.iter().copied())
                * self.spacing.iter().product::<f64>(),
        )
    }

    /// Equal Fick diffusivity in m²/s for every species, including inert gas.
    /// Set after attaching the reaction. Diffusion moves mass fractions
    /// down their gradients. The total diffusive mass flux vanishes and
    /// equal specific heats imply zero net sensible enthalpy flux.
    /// Outer non-periodic boundaries are insulating for this process.
    pub fn with_species_diffusion(mut self, diffusivity: f64) -> Result<Self, String> {
        if self.reaction.is_none()
            || self.time != 0.
            || !diffusivity.is_finite()
            || diffusivity < 0.
        {
            return Err(
                "set a finite nonnegative species diffusivity on an initial reacting gas".into(),
            );
        }
        self.species_diffusivity = diffusivity;
        Ok(self)
    }

    /// Attach a reaction to an initial state. The callback gives an
    /// unburned mass fraction between zero and one at each cell index.
    pub fn with_combustion(
        self,
        law: Combustion,
        mut fraction: impl FnMut([usize; 3]) -> f64,
    ) -> Result<Self, String> {
        if ![law.gas_constant, law.ignition, law.burn_time, law.heat]
            .iter()
            .all(|x| x.is_normal() && *x > 0.)
        {
            return Err("combustion requires positive finite parameters".into());
        }
        self.initialize_reaction(Chemistry::Premixed(law), |i| Species {
            fuel: fraction(i),
            ..Default::default()
        })
    }

    /// Initialize finite-rate chemistry with mass fractions sampled at cell
    /// indices. No extra mass is inserted. The gas pressure represents its
    /// initial thermal state, independently of the chemical energy in fuel.
    /// The unused mass fraction is inert. Only one reaction may be active.
    pub fn with_finite_rate(
        self,
        law: FiniteRate,
        fractions: impl FnMut([usize; 3]) -> Species,
    ) -> Result<Self, String> {
        if ![
            law.gas_constant,
            law.rate_constant,
            law.oxidizer_ratio,
            law.heat,
        ]
        .iter()
        .all(|x| x.is_normal() && *x > 0.)
            || !law.activation_temperature.is_finite()
            || law.activation_temperature < 0.
        {
            return Err("finite-rate parameters must be positive and finite with non-negative activation temperature".into());
        }
        self.initialize_reaction(
            Chemistry::Finite {
                law,
                other: Vec::new(),
            },
            fractions,
        )
    }

    fn initialize_reaction(
        mut self,
        mut chemistry: Chemistry,
        mut fractions: impl FnMut([usize; 3]) -> Species,
    ) -> Result<Self, String> {
        if self.time != 0. || self.reaction.is_some() {
            return Err("combustion requires fresh gas".into());
        }
        let [nx, ny, _] = self.shape;
        let mut unburned = Vec::with_capacity(self.state.len());
        if let Chemistry::Finite { other, .. } = &mut chemistry {
            other.reserve(self.state.len());
        }
        for (i, u) in self.state.iter().enumerate() {
            let Species {
                fuel,
                oxidizer,
                products,
            } = fractions([i % nx, i / nx % ny, i / (nx * ny)]);
            let total = fuel + oxidizer + products;
            if [fuel, oxidizer, products]
                .iter()
                .any(|f| !(0.0..=1.0).contains(f))
                || total > 1. + 2. * f64::EPSILON
            {
                return Err(
                    "expected non-negative species mass fractions summing to at most one".into(),
                );
            }
            // Three independently rounded fractions can sum just above one.
            // Normalize only that overshoot, preserving any inert remainder.
            let density = u[0] / total.max(1.);
            unburned.push(fuel * density);
            if let Chemistry::Finite { other, .. } = &mut chemistry {
                other.push([oxidizer * density, products * density]);
            }
        }
        let reaction = Reaction {
            chemistry,
            unburned,
            burned_density: KahanSum::new(),
            conversion: None,
        };
        let heat = reaction.heat();
        if self
            .state
            .iter()
            .zip(&reaction.unburned)
            .any(|(u, f)| !(u[4] + f * heat).is_finite())
        {
            return Err("chemical energy out of range".into());
        }
        if self
            .heat
            .is_some_and(|heat| heat.gas_constant != reaction.gas_constant())
        {
            return Err("heat transfer and chemistry require the same gas constant".into());
        }
        self.reaction = Some(reaction);
        if !self.total_energy().is_finite() {
            return Err("chemical energy out of range".into());
        }
        Ok(self)
    }

    /// Unburned mixture for premixed combustion or fuel for finite-rate
    /// chemistry in kg/m³, x fastest, if combustion is active.
    pub fn unburned_density(&self) -> Option<&[f64]> {
        self.reaction.as_ref().map(|r| r.unburned.as_slice())
    }

    /// Species densities (kg/m³) at a flat, x-fastest cell index. Returns
    /// None outside the grid or if finite-rate chemistry is disabled.
    pub fn species_density(&self, i: usize) -> Option<Species> {
        let r = self.reaction.as_ref()?;
        let Chemistry::Finite { other, .. } = &r.chemistry else {
            return None;
        };
        let &[oxidizer, products] = other.get(i)?;
        Some(Species {
            fuel: r.unburned[i],
            oxidizer,
            products,
        })
    }

    /// Domain-integrated species masses (kg) for finite-rate chemistry.
    pub fn species_masses(&self) -> Option<Species> {
        let r = self.reaction.as_ref()?;
        if !matches!(r.chemistry, Chemistry::Finite { .. }) {
            return None;
        }
        let mut sums = [KahanSum::new(); 3];
        for i in 0..self.state.len() {
            for (sum, mass) in sums.iter_mut().zip(r.values(i)) {
                sum.add(mass);
            }
        }
        let volume = self.spacing.iter().product::<f64>();
        let [fuel, oxidizer, products] = sums.map(|s| s.value() * volume);
        Some(Species {
            fuel,
            oxidizer,
            products,
        })
    }

    /// Energy actually converted to heat in joules. Transport across open
    /// boundaries can also change the reserve but does not count as burning.
    pub fn heat_released(&self) -> f64 {
        self.reaction.as_ref().map_or(0., |r| {
            let primary =
                r.burned_density.value() * self.spacing.iter().product::<f64>() * r.heat();
            r.conversion.as_ref().map_or(primary, |c| {
                primary * (1. - c.fraction)
                    + c.converted.value() * self.spacing.iter().product::<f64>() * c.heat
            })
        })
    }

    /// Chemical energy stored in fuel and intermediate, in joules. This
    /// includes excess fuel that cannot burn until more oxidizer arrives.
    pub fn chemical_energy(&self) -> f64 {
        self.reaction.as_ref().map_or(0., |r| {
            let mut sum = KahanSum::new();
            for &mass in &r.unburned {
                sum.add(mass);
            }
            sum.value() * self.spacing.iter().product::<f64>() * r.heat()
                + r.conversion.as_ref().map_or(0., |c| {
                    KahanSum::sum_of(c.density.iter().copied())
                        * self.spacing.iter().product::<f64>()
                        * c.heat
                })
        })
    }
}

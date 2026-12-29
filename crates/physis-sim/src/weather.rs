//! Moist convection, rain and a passive smoke tracer in a 2D slice or 3D box.
//!
//! The Physis incompressible solver advances the air velocity under buoyancy
//! from temperature, vapour and suspended water. It projects the flow in
//! a box with periodic sides and a no-slip ground and lid. A uniform initial
//! wind can develop shear as the air mixes against these walls.
//! A conservative transport step carries smoke, water and dry static energy
//! (cp T + g z). Rising parcels therefore cool at the dry adiabatic lapse
//! rate until condensation returns latent heat. Cloud water above a threshold
//! converts to rain, which settles relative to the air and leaves at ground.
//! Optional rain evaporation cools the air until it reaches saturation.
//! The warm-rain option adds cloud collection and a concentration-dependent
//! fall speed. Ground fluxes can supply heat and water vapour. A mixing
//! length enables extra vertical scalar mixing in shear and unstable layers.
//!
//! A shallow Boussinesq approximation fixes dry air density at 1.2 kg/m³,
//! with a hydrostatic pressure profile used only for saturation. This is a
//! local cloud experiment. Optional ice tracks freezing, melting, cloud ice
//! and snow with instantaneous phase equilibrium and latent heat of fusion.
//! It omits ice nucleation kinetics,
//! rotation, terrain and large-scale forcing. Smoke has no chemistry.
//!
//! ```
//! use physis_sim::weather::{Atmosphere3D, AtmosphereConfig};
//! let mut cfg = AtmosphereConfig::new(8);
//! cfg.wind = 2.0;
//! cfg.rain_evaporation = 60.0;
//! let mut air = Atmosphere3D::plume_with(cfg, false).unwrap();
//! let initial = air.water();
//! air.step(1.0).unwrap();
//! assert!((air.water() + air.fallout() - initial).abs() < initial * 1e-12);
//! ```

mod dynamics;
mod frozen;
pub use frozen::Frozen;
mod mixing;
mod profile;
mod radiation;
mod transport;

use physis_discir::KahanSum;
use physis_discir::flow::IncompressibleFlow;
use physis_discir::flow3d::IncompressibleFlow3D;

// Defined standard gravity: 9.80665 m/s^2 exact by definition.
const G: f64 = 9.80665;
const CP: f64 = 1004.0;
const LATENT: f64 = 2.5e6;
const DENSITY: f64 = 1.2;
const T_REF: f64 = 295.0;
const STEP_LIMIT: usize = 10_000;

/// State of one equal-volume cell. Water loadings are kg per kg of dry air.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Air {
    /// Temperature in K.
    pub temperature: f64,
    /// Water vapour mixing ratio.
    pub vapor: f64,
    /// Suspended liquid mixing ratio.
    pub cloud: f64,
    /// Falling liquid mixing ratio.
    pub rain: f64,
    /// Nonnegative passive tracer concentration in arbitrary units.
    pub smoke: f64,
}

impl Air {
    pub fn dry(temperature: f64) -> Self {
        Self {
            temperature,
            vapor: 0.0,
            cloud: 0.0,
            rain: 0.0,
            smoke: 0.0,
        }
    }
    fn validate(&self) -> Result<(), String> {
        if !(240.0..=330.0).contains(&self.temperature)
            || [self.vapor, self.cloud, self.rain]
                .iter()
                .any(|q| !(0.0..=0.1).contains(q))
            || self.smoke < 0.0
            || !self.smoke.is_finite()
        {
            return Err("air needs 240–330 K, nonnegative moisture up to 0.1 kg/kg per phase and a finite nonnegative smoke tracer".into());
        }
        Ok(())
    }

    fn virtual_temperature(&self) -> f64 {
        self.temperature + T_REF * (0.61 * self.vapor - self.cloud - self.rain)
    }

    // Saturation adjustment at fixed pressure conserves liquid + vapour and
    // cp*T + L*q_v. A negative transfer evaporates suspended liquid.
    fn adjust(&mut self, pressure: f64, cfg: &AtmosphereConfig, dt: f64) -> Result<(), String> {
        // Cloud water evaporates first. Only the fraction of rain that can
        // evaporate over this step participates in saturation adjustment.
        let available_rain = if cfg.rain_evaporation > 0.0 {
            self.rain * -(-dt / cfg.rain_evaporation).exp_m1()
        } else {
            0.0
        };
        let liquid = self.cloud + available_rain;
        let water = self.vapor + self.cloud;
        let residual =
            |dq: f64| self.vapor - dq - saturation(self.temperature + LATENT / CP * dq, pressure);
        // Bound the monotone root search to the valid temperature interval
        // of the model. Never extrapolate the fit across its singularity.
        let mut low = (-liquid).max((240.0 - self.temperature) * CP / LATENT);
        let mut high = self.vapor.min((330.0 - self.temperature) * CP / LATENT);
        let transfer = if residual(low) >= 0.0 {
            if residual(high) > 0.0 {
                return Err("condensation would heat air beyond 330 K".into());
            }
            for _ in 0..48 {
                let mid = 0.5 * (low + high);
                if residual(mid) > 0.0 {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            0.5 * (low + high)
        } else if low == -liquid {
            low
        } else {
            return Err("evaporation would cool air below 240 K".into());
        };
        self.temperature += LATENT / CP * transfer;
        self.vapor = (self.vapor - transfer).clamp(0.0, water + available_rain);
        self.rain -= (self.vapor - water).clamp(0.0, available_rain);
        self.cloud = (water - self.vapor).max(0.0);
        let conversion =
            (self.cloud - cfg.cloud_threshold).max(0.0) * -(-dt / cfg.rain_time).exp_m1();
        self.cloud -= conversion;
        self.rain += conversion;
        self.accrete(cfg, dt);
        self.validate()
    }

    fn accrete(&mut self, cfg: &AtmosphereConfig, dt: f64) {
        if cfg.warm_rain && self.cloud > 0.0 && self.rain > 0.0 {
            // Kessler accretion (kg/kg, seconds). Freeze the collector
            // concentration for this substep, then integrate the linear
            // cloud sink exactly so even very large rates preserve positivity.
            let rate = 2.2 * self.rain.powf(0.875);
            let collected = self.cloud * -(-dt * rate).exp_m1();
            self.cloud -= collected;
            self.rain += collected;
        }
    }
}

// Bolton's liquid-water saturation pressure fit, with partial pressures in Pa.
// In the boiling limit every available water molecule can be vapour.
fn saturation(t: f64, p: f64) -> f64 {
    let tc = t - 273.15;
    let e = 611.2 * (17.67 * tc / (tc + 243.5)).exp();
    if e >= p {
        f64::INFINITY
    } else {
        0.622 * e / (p - e)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtmosphereConfig {
    /// Number of cells along each axis, 4–512 for a slice or 4–64 for a volume.
    pub n: usize,
    /// Side length of the domain in m, from 1 through 3000.
    pub side: f64,
    /// Eddy viscosity and scalar diffusivity (m²/s).
    pub mixing: f64,
    /// Extra vertical scalar mixing length in m. Zero disables it.
    pub mixing_length: f64,
    /// Ambient vapour mixing ratio as a fraction of saturation, 0–1.
    /// The initial plume enhances it by up to 10%, capped at saturation.
    pub humidity: f64,
    /// Background temperature decrease with height in K/m. Negative values
    /// produce an inversion. Also sets the hydrostatic pressure profile.
    pub lapse_rate: f64,
    /// Uniform upward sensible heat flux at the ground (W/m²).
    pub surface_heat: f64,
    /// Downward solar flux at the top in W/m². Zero disables sunlight.
    pub sunlight: f64,
    /// Downwelling thermal radiation as a black-body sky temperature, K.
    /// None disables longwave exchange. The bottom air layer represents
    /// the radiating surface, with no separate soil heat reservoir.
    pub sky_temperature: Option<f64>,
    /// Fraction of incident sunlight reflected by the ground, 0 to 1.
    pub albedo: f64,
    /// Upward latent heat flux at the ground (W/m²). Supplies water vapour
    /// from an external reservoir at the rate surface_latent / L.
    pub surface_latent: f64,
    /// Enable bulk warm-rain accretion and variable drop settling speeds.
    pub warm_rain: bool,
    /// Include freezing, melting, cloud ice and sedimenting snow.
    pub ice: bool,
    /// Background temperature at ground level in K, 255 through 310.
    pub temperature: f64,
    /// Downward speed of snow relative to the air (m/s).
    pub snow_speed: f64,
    /// Downward settling speed of rain relative to the air (m/s). In warm
    /// rain this scales the empirical speed by fall_speed / (5 m/s).
    pub fall_speed: f64,
    /// Cloud mixing ratio above which conversion to rain starts (kg/kg).
    pub cloud_threshold: f64,
    /// Conversion time for excess cloud water (s).
    pub rain_time: f64,
    /// Initial wind along the x axis (m/s). Negative values blow toward −x.
    pub wind: f64,
    /// E-folding time (s) for rain evaporating into unsaturated air.
    /// Zero disables rain evaporation, the default.
    pub rain_evaporation: f64,
    /// Upper bound on a momentum step (s).
    pub max_dt: f64,
}

impl AtmosphereConfig {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            side: 1000.0,
            mixing: 2.0,
            mixing_length: 0.0,
            humidity: 0.90,
            lapse_rate: 0.007,
            surface_heat: 0.0,
            sunlight: 0.,
            sky_temperature: None,
            albedo: 0.2,
            surface_latent: 0.0,
            warm_rain: false,
            ice: false,
            temperature: T_REF,
            snow_speed: 1.,
            fall_speed: 5.0,
            cloud_threshold: 0.0003,
            rain_time: 30.0,
            wind: 0.0,
            rain_evaporation: 0.0,
            max_dt: 1.0,
        }
    }
    fn validate(&self, dim: u32) -> Result<(), String> {
        let max = if dim == 3 { 64 } else { 512 };
        if !(4..=max).contains(&self.n) {
            return Err(format!("a {dim}D atmosphere needs 4–{max} cells per axis"));
        }
        if !(255.0..=310.0).contains(&self.temperature) {
            return Err("ground temperature must be in 255–310 K".into());
        }
        if !(0.0..=1.0).contains(&self.humidity) || !(-0.01..=0.015).contains(&self.lapse_rate) {
            return Err("humidity must be in 0–1 and lapse rate in −0.01 to 0.015 K/m".into());
        }
        if self
            .sky_temperature
            .is_some_and(|t| !(0.0..=330.).contains(&t))
        {
            return Err("sky temperature must be within 0 to 330 K".into());
        }
        if !(0.0..=1.).contains(&self.albedo) || !self.sunlight.is_finite() || self.sunlight < 0. {
            return Err("expected nonnegative finite sunlight and albedo in 0..=1".into());
        }
        if !self.surface_heat.is_finite()
            || !self.surface_latent.is_finite()
            || self.surface_latent < 0.0
        {
            return Err(
                "surface heat fluxes must be finite and latent heat flux nonnegative".into(),
            );
        }
        if !(1.0..=3000.0).contains(&self.side)
            || !self.wind.is_finite()
            || [
                self.mixing,
                self.mixing_length,
                self.fall_speed,
                self.snow_speed,
                self.cloud_threshold,
                self.rain_evaporation,
            ]
            .iter()
            .any(|&x| x < 0.0 || !x.is_finite())
            || [self.rain_time, self.max_dt]
                .iter()
                .any(|&x| x <= 0.0 || !x.is_finite())
        {
            return Err("invalid atmosphere size, wind, mixing or time controls".into());
        }
        Ok(())
    }
    fn dx(&self) -> f64 {
        self.side / self.n as f64
    }
    fn height(&self, j: usize) -> f64 {
        (j as f64 + 0.5) * self.dx()
    }
    fn mass(&self, dim: u32) -> f64 {
        DENSITY * self.dx().powi(dim as i32)
    }

    // Integrate dp/dz = -p g/(R T) with T = temperature − lapse_rate z.
    // ln(1+x)/x approaches 1 for isothermal profiles.
    fn pressure(&self, z: f64) -> f64 {
        let x = -self.lapse_rate * z / self.temperature;
        let factor = if x == 0.0 { 1.0 } else { x.ln_1p() / x };
        101325.0 * (-G * z / (287.05 * self.temperature) * factor).exp()
    }

    // Bulk Kessler terminal velocity, with constant Boussinesq air
    // density and the Atlas large-drop speed limit (9.65 m/s).
    fn settling(&self, rain: f64) -> f64 {
        if self.warm_rain {
            let velocity = 36.34 * (1.0e-3 * DENSITY * rain).powf(0.1364);
            self.fall_speed / 5.0 * velocity.min(9.65)
        } else {
            self.fall_speed
        }
    }
}

/// Air motion for a slice or volume, provided by the Physis flow solvers.
pub trait Wind: dynamics::Solver {}
impl Wind for IncompressibleFlow {}
impl Wind for IncompressibleFlow3D {}

/// A square slice with x horizontal, y vertical and unit depth.
pub type Atmosphere = Convection<IncompressibleFlow>;
/// A cubic volume with x and y horizontal and z vertical.
pub type Atmosphere3D = Convection<IncompressibleFlow3D>;

/// Moist air and smoke coupled to a projected velocity field.
/// Construct with [Atmosphere] or [Atmosphere3D] to choose the geometry.
#[derive(Clone, Debug)]
pub struct Convection<F: Wind> {
    cfg: AtmosphereConfig,
    cells: Vec<Air>,
    pressures: Vec<f64>,
    flow: F,
    fallout: KahanSum,
    snowfall: KahanSum,
    frozen: Option<Vec<Frozen>>,
    solar: KahanSum,
    thermal: KahanSum,
    reflected: KahanSum,
}

impl<F: Wind> Convection<F> {
    /// Start from x-fastest row-major data, bottom layer first.
    /// In 3D the index for (x, y, z) is x + n (y + n z).
    pub fn new(cfg: AtmosphereConfig, cells: Vec<Air>) -> Result<Self, String> {
        cfg.validate(F::DIM)?;
        let count = cfg.n.pow(F::DIM);
        if cells.len() != count {
            return Err(format!("expected {count} atmosphere cells"));
        }
        for cell in &cells {
            cell.validate()?;
        }
        Ok(Self {
            cfg,
            cells,
            pressures: (0..cfg.n).map(|j| cfg.pressure(cfg.height(j))).collect(),
            flow: F::build(&cfg)?,
            fallout: KahanSum::new(),
            snowfall: KahanSum::new(),
            frozen: cfg.ice.then(|| vec![Frozen::default(); count]),
            solar: KahanSum::new(),
            thermal: KahanSum::new(),
            reflected: KahanSum::new(),
        })
    }

    /// A warm, nearly saturated air parcel carrying a patch of smoke.
    pub fn plume(n: usize) -> Result<Self, String> {
        Self::plume_with(AtmosphereConfig::new(n), false)
    }

    /// Seed a compact plume near the ground. Setting `dry` omits water.
    pub fn plume_with(cfg: AtmosphereConfig, dry: bool) -> Result<Self, String> {
        cfg.validate(F::DIM)?;
        if dry && cfg.surface_latent > 0.0 {
            return Err("dry air cannot receive a surface vapour flux".into());
        }
        let n = cfg.n;
        let layer = n.pow(F::DIM - 1);
        let mut cells = Vec::with_capacity(n * layer);
        for index in 0..n * layer {
            let z = cfg.height(index / layer);
            let x = cfg.height(index % n) - 0.5 * cfg.side;
            // A wider base helps resolve the finite volume of the 3D parcel
            // on coarse grids. Its initial profile is axisymmetric about z.
            let (radius, width) = if F::DIM == 3 {
                let y = cfg.height(index / n % n) - 0.5 * cfg.side;
                (x.hypot(y), 0.25 * cfg.side)
            } else {
                (x, 0.19 * cfg.side)
            };
            let r = (radius / width).hypot((z - 0.19 * cfg.side) / (0.17 * cfg.side));
            let smoke = if r < 1.0 {
                (std::f64::consts::FRAC_PI_2 * r).cos().powi(2)
            } else {
                0.0
            };
            let temperature = cfg.temperature - cfg.lapse_rate * z + 4.0 * smoke;
            let vapor = if dry {
                0.0
            } else {
                (cfg.humidity * (1.0 + 0.1 * smoke)).min(1.0)
                    * if cfg.ice {
                        frozen::equilibrium(temperature, cfg.pressure(z))
                    } else {
                        saturation(temperature, cfg.pressure(z))
                    }
            };
            cells.push(Air {
                smoke,
                vapor,
                ..Air::dry(temperature)
            });
        }
        Self::new(cfg, cells)
    }

    /// Air samples in the same order passed to [Self::new].
    pub fn cells(&self) -> &[Air] {
        &self.cells
    }
    /// Frozen water samples, in the same order as [Self::cells], if enabled.
    pub fn frozen(&self) -> Option<&[Frozen]> {
        self.frozen.as_deref()
    }

    /// Set initial cloud ice and snow at time zero.
    pub fn with_frozen(mut self, fields: Vec<Frozen>) -> Result<Self, String> {
        if !self.cfg.ice || self.time() != 0. || fields.len() != self.cells.len() {
            return Err("expected one initial frozen-water value per cell with ice enabled".into());
        }
        for f in &fields {
            f.validate()?;
        }
        self.frozen = Some(fields);
        Ok(self)
    }

    fn frozen_water(&self) -> f64 {
        self.frozen.as_ref().map_or(0., |fields| {
            self.cfg.mass(F::DIM) * KahanSum::sum_of(fields.iter().map(Frozen::total))
        })
    }

    fn buoyancy_temperature(&self, i: usize) -> f64 {
        let frozen = self.frozen.as_ref().map_or(0., |f| f[i].total());
        self.cells[i].virtual_temperature() - T_REF * frozen
    }

    pub fn config(&self) -> &AtmosphereConfig {
        &self.cfg
    }
    pub fn flow(&self) -> &F {
        &self.flow
    }
    pub fn time(&self) -> f64 {
        self.flow.seconds()
    }
    /// Total suspended water, including rain in transit (kg in 3D, kg/m in 2D).
    pub fn water(&self) -> f64 {
        // Early rain can be many orders of magnitude smaller than the
        // vapour inventory. Compensate the sum before forming a budget.
        self.cfg.mass(F::DIM)
            * KahanSum::sum_of(self.cells.iter().map(|a| a.vapor + a.cloud + a.rain))
            + self.frozen_water()
    }
    /// Cumulative rain and snow deposited through the lower boundary (kg in 3D, kg/m in 2D).
    pub fn fallout(&self) -> f64 {
        self.fallout.value() + self.snow_fallout()
    }
    /// Cumulative snow deposited at ground level (kg in 3D, kg/m in 2D).
    pub fn snow_fallout(&self) -> f64 {
        self.snowfall.value()
    }

    /// Water supplied by ground evaporation since the start (kg or kg/m).
    pub fn surface_water(&self) -> f64 {
        self.cfg.surface_latent * self.time() / LATENT * self.cfg.side.powi(F::DIM as i32 - 1)
    }

    /// Sensible plus latent heat supplied at the ground (J or J/m).
    pub fn surface_energy(&self) -> f64 {
        // For a short pulse the integrated energy can be finite even when
        // the instantaneous power over the whole domain would overflow.
        (self.cfg.surface_heat * self.time() + self.cfg.surface_latent * self.time())
            * self.cfg.side.powi(F::DIM as i32 - 1)
    }

    /// Integrated moist static energy (J in 3D or J/m in 2D).
    /// Uses cp T + g z + L qv per kg of dry air, less latent heat of fusion
    /// for suspended ice and snow, including deposited snow, which is
    /// retained as ice for the energy budget. The heat capacity of
    /// liquid water and the gravitational energy of condensate are neglected.
    pub fn moist_static_energy(&self) -> f64 {
        let layer = self.cells.len() / self.cfg.n;
        self.cfg.mass(F::DIM)
            * KahanSum::sum_of(self.cells.iter().enumerate().map(|(i, a)| {
                CP * a.temperature + G * self.cfg.height(i / layer) + LATENT * a.vapor
            }))
            - frozen::FUSION * (self.frozen_water() + self.snow_fallout())
    }

    /// Advance by a finite positive number of seconds and return the number
    /// of momentum updates. Any error leaves the state unchanged.
    pub fn step(&mut self, duration: f64) -> Result<usize, String> {
        let end = self.time() + duration;
        if !end.is_finite() || end <= self.time() || duration / self.cfg.max_dt > STEP_LIMIT as f64
        {
            return Err("invalid atmospheric duration or step budget exceeded".into());
        }
        let mut trial = self.clone();
        let mut steps = 0;
        let mut budget = STEP_LIMIT;
        while trial.time() < end {
            if budget == 0 {
                return Err("atmospheric step budget exhausted".into());
            }
            let dt = trial.advance_wind((end - trial.time()).min(self.cfg.max_dt))?;
            trial.sunlight(dt)?;
            if let Some(sky) = trial.cfg.sky_temperature {
                trial.longwave(dt, sky)?;
            }
            trial.transport(dt, &mut budget)?;
            steps += 1;
        }
        *self = trial;
        Ok(steps)
    }

    fn advance_wind(&mut self, dt: f64) -> Result<f64, String> {
        let layer = self.cells.len() / self.cfg.n;
        let mut anomaly = Vec::with_capacity(self.cells.len());
        for start in (0..self.cells.len()).step_by(layer) {
            // The pressure gradient supports each horizontally homogeneous
            // layer. Remove its mean analytically before projection.
            let base = self.buoyancy_temperature(start);
            anomaly.extend((start..start + layer).map(|i| self.buoyancy_temperature(i) - base));
            let mean = anomaly[start..].iter().sum::<f64>() / layer as f64;
            for value in &mut anomaly[start..] {
                *value -= mean;
            }
        }
        let before = self.time();
        let dt = self.flow.advance(&anomaly, dt)?;
        if self.time() <= before {
            return Err("atmospheric time step did not advance".into());
        }
        Ok(dt)
    }
}

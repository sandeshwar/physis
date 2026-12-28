//! Moist convection, rain and a passive smoke tracer in a vertical slice.
//!
//! The Physis incompressible solver advances the air velocity under buoyancy
//! from temperature, vapour and suspended water. It projects the flow in
//! a square channel with periodic sides and a no-slip ground and lid.
//! A conservative transport step carries smoke, water and dry static energy
//! (cp T + g z). Rising parcels therefore cool at the dry adiabatic lapse
//! rate until condensation returns latent heat. Cloud water above a threshold
//! converts to rain, which settles relative to the air and leaves at ground.
//!
//! A shallow Boussinesq approximation fixes dry air density at 1.2 kg/m³,
//! with a hydrostatic pressure profile used only for saturation. This is a
//! local warm-cloud experiment. It omits ice, rain evaporation, radiation,
//! rotation, terrain and large-scale forcing. Smoke has no chemistry.
//!
//! ```
//! use physis_sim::weather::Atmosphere;
//! let mut air = Atmosphere::plume(16).unwrap();
//! let initial = air.water();
//! air.step(1.0).unwrap();
//! assert!((air.water() + air.fallout() - initial).abs() < 1e-8);
//! ```

mod transport;
use physis_discir::flow::{Buoyancy, FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::{CflControl, Grid2D, Scalar2D};

const G: f64 = 9.81;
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
        let water = self.vapor + self.cloud;
        let residual =
            |dq: f64| self.vapor - dq - saturation(self.temperature + LATENT / CP * dq, pressure);
        // Bound the monotone root search to the valid temperature interval
        // of the model. Never extrapolate the fit across its singularity.
        let mut low = (-self.cloud).max((240.0 - self.temperature) * CP / LATENT);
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
        } else if low == -self.cloud {
            low
        } else {
            return Err("evaporation would cool air below 240 K".into());
        };
        self.temperature += LATENT / CP * transfer;
        self.vapor = (self.vapor - transfer).clamp(0.0, water);
        self.cloud = water - self.vapor;
        let conversion =
            (self.cloud - cfg.cloud_threshold).max(0.0) * -(-dt / cfg.rain_time).exp_m1();
        self.cloud -= conversion;
        self.rain += conversion;
        self.validate()
    }
}

fn pressure(z: f64) -> f64 {
    101325.0 * (-G * z / (287.05 * T_REF)).exp()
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
    /// Number of cells along each axis, from 4 through 512.
    pub n: usize,
    /// Width and height of the slice in m, from 1 through 3000.
    pub side: f64,
    /// Eddy viscosity and scalar diffusivity (m²/s).
    pub mixing: f64,
    /// Downward settling speed of rain relative to the air (m/s).
    pub fall_speed: f64,
    /// Cloud mixing ratio above which conversion to rain starts (kg/kg).
    pub cloud_threshold: f64,
    /// Conversion time for excess cloud water (s).
    pub rain_time: f64,
    /// Upper bound on a momentum step (s).
    pub max_dt: f64,
}

impl AtmosphereConfig {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            side: 1000.0,
            mixing: 2.0,
            fall_speed: 5.0,
            cloud_threshold: 0.0003,
            rain_time: 30.0,
            max_dt: 1.0,
        }
    }
    fn validate(&self) -> Result<(), String> {
        if !(4..=512).contains(&self.n)
            || !(1.0..=3000.0).contains(&self.side)
            || [self.mixing, self.fall_speed, self.cloud_threshold]
                .iter()
                .any(|&x| x < 0.0 || !x.is_finite())
            || [self.rain_time, self.max_dt]
                .iter()
                .any(|&x| x <= 0.0 || !x.is_finite())
        {
            return Err("invalid atmosphere grid, mixing or time controls".into());
        }
        Ok(())
    }
    fn dx(&self) -> f64 {
        self.side / self.n as f64
    }
    fn height(&self, j: usize) -> f64 {
        (j as f64 + 0.5) * self.dx()
    }
    fn mass(&self) -> f64 {
        DENSITY * self.dx().powi(2)
    }
}

/// A square 2D slice with x horizontal, y vertical and unit depth.
#[derive(Clone, Debug)]
pub struct Atmosphere {
    cfg: AtmosphereConfig,
    cells: Vec<Air>,
    flow: IncompressibleFlow,
    fallout: f64,
}

impl Atmosphere {
    /// Start at rest with x-fastest row-major data, bottom row first.
    pub fn new(cfg: AtmosphereConfig, cells: Vec<Air>) -> Result<Self, String> {
        cfg.validate()?;
        if cells.len() != cfg.n * cfg.n {
            return Err("expected n × n atmosphere cells".into());
        }
        for cell in &cells {
            cell.validate()?;
        }
        let grid = Grid2D::square(cfg.side, cfg.n).map_err(|e| e.to_string())?;
        let model = FlowConfig::new(cfg.mixing)
            .with_bounds(FlowBounds::channel())
            .with_buoyancy(Buoyancy::new([0.0, -G], 1.0 / T_REF, 0.0))
            .with_pressure_tolerance(1e-9);
        let flow = IncompressibleFlow::new(grid, model).map_err(|e| e.to_string())?;
        Ok(Self {
            cfg,
            cells,
            flow,
            fallout: 0.0,
        })
    }

    /// A warm, nearly saturated air parcel carrying a patch of smoke.
    pub fn plume(n: usize) -> Result<Self, String> {
        let cfg = AtmosphereConfig::new(n);
        cfg.validate()?;
        let mut cells = Vec::with_capacity(n * n);
        for j in 0..n {
            let z = cfg.height(j);
            for i in 0..n {
                let x = (i as f64 + 0.5) * cfg.dx();
                let r = ((x - 500.0) / 190.0).hypot((z - 190.0) / 170.0);
                let smoke = if r < 1.0 {
                    (std::f64::consts::FRAC_PI_2 * r).cos().powi(2)
                } else {
                    0.0
                };
                let temperature = T_REF - 0.007 * z + 4.0 * smoke;
                let vapor = (0.90 + 0.09 * smoke) * saturation(temperature, pressure(z));
                cells.push(Air {
                    smoke,
                    vapor,
                    ..Air::dry(temperature)
                });
            }
        }
        Self::new(cfg, cells)
    }

    /// Air samples in the same order passed to [Self::new].
    pub fn cells(&self) -> &[Air] {
        &self.cells
    }
    pub fn config(&self) -> &AtmosphereConfig {
        &self.cfg
    }
    pub fn flow(&self) -> &IncompressibleFlow {
        &self.flow
    }
    pub fn time(&self) -> f64 {
        self.flow.time()
    }
    /// Total suspended water, including rain in transit (kg per m of depth).
    pub fn water(&self) -> f64 {
        self.cfg.mass()
            * self
                .cells
                .iter()
                .map(|a| a.vapor + a.cloud + a.rain)
                .sum::<f64>()
    }
    /// Cumulative rain deposited through the lower boundary (kg per m of depth).
    pub fn fallout(&self) -> f64 {
        self.fallout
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
            trial.transport(dt, &mut budget)?;
            steps += 1;
        }
        *self = trial;
        Ok(steps)
    }

    fn advance_wind(&mut self, dt: f64) -> Result<f64, String> {
        let mut buoyancy = Scalar2D::cell(self.flow.grid().clone());
        for (j, row) in self.cells.chunks_exact(self.cfg.n).enumerate() {
            // The pressure gradient supports each horizontally homogeneous
            // layer. Remove its mean analytically before projection.
            let base = row[0].virtual_temperature();
            let mean = row
                .iter()
                .map(|a| a.virtual_temperature() - base)
                .sum::<f64>()
                / self.cfg.n as f64;
            for (i, a) in row.iter().enumerate() {
                buoyancy.set_value(i, j, a.virtual_temperature() - base - mean);
            }
        }
        let before = self.time();
        let step = self
            .flow
            .step(&CflControl::new(0.6), dt, Some(&buoyancy), None)
            .map_err(|e| e.to_string())?;
        if self.time() <= before {
            return Err("atmospheric time step did not advance".into());
        }
        Ok(step.dt)
    }
}

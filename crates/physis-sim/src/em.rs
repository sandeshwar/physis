//! Time-domain Maxwell equations on a periodic Yee lattice in SI units.
//!
//! Each cell carries three electric components (V/m) on edges and three
//! magnetic flux density components (tesla) on faces. For example `Ex` is
//! at `(i+½,j,k) * dx` and `Bx` at `(i,j+½,k+½) * dx`. Cyclic permutations
//! give the other four locations. All arrays use x-fastest ordering.
//! The electric field is at time t and the magnetic field at t − dt/2.
//! A dimension with just one cell represents a translational symmetry.
//!
//! Dielectrics are stationary, isotropic, lossless and nonmagnetic. The
//! solver preserves the initial discrete divergence of B and, without a
//! current, of D = εE. Callers choose initial fields consistent with their
//! charges. Waves leaving the box re-enter on the opposite side.
//!
//! ```
//! use physis_sim::em::{C, Yee};
//! use std::f64::consts::TAU;
//! let dx = 1.0 / 128.0;
//! let dt = 0.8 * dx / C;
//! let mut wave = Yee::new([128,1,1], dx, dt).unwrap();
//! wave.set_fields(
//!     |[x,_,_]| [0., (TAU*x).sin(), 0.],
//!     |[x,_,_]| [0., 0., (TAU*(x+C*dt/2.)).sin()/C],
//! ).unwrap();
//! let before = wave.energy();
//! for _ in 0..160 { wave.step().unwrap(); }
//! assert!((wave.energy() / before - 1.).abs() < 1e-12);
//! ```

/// Vacuum speed of light, m/s.
pub const C: f64 = 299_792_458.;
/// Vacuum permittivity, F/m (CODATA 2022).
pub const EPSILON_0: f64 = 8.854_187_818_8e-12;
/// Vacuum permeability, H/m.
pub const MU_0: f64 = 1. / (EPSILON_0 * C * C);

type V = [f64; 3];

#[derive(Clone, Copy, Debug)]
struct Layout {
    size: [usize; 3],
    stride: [usize; 3],
    dx: f64,
}

impl Layout {
    fn neighbors(self, i: usize, forward: bool) -> [usize; 3] {
        std::array::from_fn(|a| {
            let s = self.stride[a];
            let n = self.size[a];
            let c = i / s % n;
            match forward {
                true if c + 1 < n => i + s,
                true => i - s * (n - 1),
                false if c > 0 => i - s,
                false => i + s * (n - 1),
            }
        })
    }

    fn location(self, i: usize, component: usize, electric: bool) -> V {
        std::array::from_fn(|a| {
            let c = i / self.stride[a] % self.size[a];
            let staggered = (a == component) == electric;
            (c as f64 + if staggered { 0.5 } else { 0. }) * self.dx
        })
    }

    // The backward curl is the transpose of the forward curl under
    // periodic summation. The caller includes the 1/dx factor.
    fn curl(self, field: &[V], i: usize, forward: bool) -> V {
        let [x, y, z] = self.neighbors(i, forward);
        let [u, v, w] = field[i];
        let sign = if forward { 1. } else { -1. };
        [
            sign * ((field[y][2] - w) - (field[z][1] - v)),
            sign * ((field[z][0] - u) - (field[x][2] - w)),
            sign * ((field[x][1] - v) - (field[y][0] - u)),
        ]
    }
}

/// Explicit second-order Maxwell solver in one, two or three dimensions.
#[derive(Debug, Clone)]
pub struct Yee {
    grid: Layout,
    dt: f64,
    time: f64,
    er: Vec<V>,
    e: Vec<V>,
    b: Vec<V>,
    next_e: Vec<V>,
    next_b: Vec<V>,
}

impl Yee {
    /// Construct a vacuum grid of cubic cells, with spacing in metres and
    /// step in seconds. Require C dt / dx strictly below 1 / √dimensions
    /// to avoid the marginally unstable grid-scale mode. The allocation
    /// limit is 4,194,304 cells (480 MiB for all five arrays).
    pub fn new(size: [usize; 3], dx: f64, dt: f64) -> Result<Self, String> {
        let dims = size.iter().filter(|&&n| n > 1).count();
        if size.contains(&0) || dims == 0 {
            return Err(
                "expected positive grid dimensions with at least one axis longer than one cell"
                    .into(),
            );
        }
        let count = size
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .filter(|&n| n <= 4_194_304)
            .ok_or("Yee grid exceeds 4,194,304 cells")?;
        let volume = dx.powi(3);
        if !volume.is_finite() || volume <= 0. || !dt.is_finite() || dt <= 0. || dt / dx == 0. {
            return Err("Yee spacing and time step must be positive and representable".into());
        }
        if C * (dt / dx) >= 1. / (dims as f64).sqrt() {
            return Err("Yee CFL limit exceeded: require c dt/dx < 1/sqrt(active axes)".into());
        }
        let grid = Layout {
            size,
            stride: [1, size[0], size[0] * size[1]],
            dx,
        };
        Ok(Self {
            grid,
            dt,
            time: 0.,
            er: vec![[1.; 3]; count],
            e: vec![[0.; 3]; count],
            b: vec![[0.; 3]; count],
            next_e: vec![[0.; 3]; count],
            next_b: vec![[0.; 3]; count],
        })
    }

    pub fn size(&self) -> [usize; 3] {
        self.grid.size
    }
    pub fn dx(&self) -> f64 {
        self.grid.dx
    }
    pub fn dt(&self) -> f64 {
        self.dt
    }
    pub fn time(&self) -> f64 {
        self.time
    }
    /// Electric field components on edges at `time()`, V/m.
    pub fn electric(&self) -> &[V] {
        &self.e
    }
    /// Magnetic flux density components on faces at `time() - dt()/2`, T.
    pub fn magnetic(&self) -> &[V] {
        &self.b
    }
    /// Relative permittivity at each of the three electric edge samples.
    pub fn dielectric(&self) -> &[V] {
        &self.er
    }

    /// Sample relative permittivity at electric edges before the first step.
    /// Relative permittivity must be finite and at least one.
    pub fn set_dielectric(&mut self, relative: impl Fn(V) -> f64) -> Result<(), String> {
        if self.time != 0. {
            return Err("dielectric must be set before stepping".into());
        }
        for (i, eps) in self.next_e.iter_mut().enumerate() {
            for (a, value) in eps.iter_mut().enumerate() {
                *value = relative(self.grid.location(i, a, true));
                if !value.is_finite() || *value < 1. {
                    return Err("expected finite relative permittivity >= 1".into());
                }
            }
        }
        std::mem::swap(&mut self.er, &mut self.next_e);
        Ok(())
    }

    /// Sample E(t=0) on edges and B(t=−dt/2) on faces. For fields known at
    /// the same physical time, use [Self::set_simultaneous] instead.
    pub fn set_fields(
        &mut self,
        electric: impl Fn(V) -> V,
        magnetic: impl Fn(V) -> V,
    ) -> Result<(), String> {
        self.initialize(electric, magnetic, false)
    }

    /// Sample E and B at t=0 and recenter B by a backward half Faraday step.
    pub fn set_simultaneous(
        &mut self,
        electric: impl Fn(V) -> V,
        magnetic: impl Fn(V) -> V,
    ) -> Result<(), String> {
        self.initialize(electric, magnetic, true)
    }

    fn initialize(
        &mut self,
        electric: impl Fn(V) -> V,
        magnetic: impl Fn(V) -> V,
        recenter: bool,
    ) -> Result<(), String> {
        if self.time != 0. {
            return Err("initial fields must be set before stepping".into());
        }
        for i in 0..self.e.len() {
            self.next_e[i] = std::array::from_fn(|a| electric(self.grid.location(i, a, true))[a]);
            self.next_b[i] = std::array::from_fn(|a| magnetic(self.grid.location(i, a, false))[a]);
        }
        if recenter {
            for (i, b) in self.next_b.iter_mut().enumerate() {
                let curl = self.grid.curl(&self.next_e, i, true);
                for a in 0..3 {
                    b[a] += 0.5 * (self.dt / self.grid.dx) * curl[a];
                }
            }
        }
        self.publish(0.)
    }

    fn publish(&mut self, time: f64) -> Result<(), String> {
        if !self
            .next_e
            .iter()
            .chain(&self.next_b)
            .flatten()
            .all(|v| v.is_finite())
        {
            return Err("non-finite electromagnetic field".into());
        }
        std::mem::swap(&mut self.e, &mut self.next_e);
        std::mem::swap(&mut self.b, &mut self.next_b);
        self.time = time;
        Ok(())
    }

    /// Advance one step with zero current.
    pub fn step(&mut self) -> Result<(), String> {
        self.step_with_current(|_, _| [0.; 3])
    }

    /// Advance with an imposed current density J(x,t), A/m², sampled on
    /// edges at t + dt/2. A nonzero divergence in J changes the implied
    /// free charge density via the discrete continuity equation.
    /// A failed update leaves the fields and clock unchanged.
    pub fn step_with_current(&mut self, current: impl Fn(V, f64) -> V) -> Result<(), String> {
        let time = self.time + self.dt;
        if !time.is_finite() || time <= self.time {
            return Err("Yee time step no longer representable".into());
        }
        let k = self.dt / self.grid.dx;
        for (i, next) in self.next_b.iter_mut().enumerate() {
            let curl = self.grid.curl(&self.e, i, true);
            *next = std::array::from_fn(|a| self.b[i][a] - k * curl[a]);
        }
        for (i, next) in self.next_e.iter_mut().enumerate() {
            let curl = self.grid.curl(&self.next_b, i, false);
            *next = std::array::from_fn(|a| {
                let j = current(self.grid.location(i, a, true), self.time + self.dt * 0.5)[a];
                self.e[i][a] + ((C * C * k) * curl[a] - (self.dt / EPSILON_0) * j) / self.er[i][a]
            });
        }
        self.publish(time)
    }

    /// Discrete leapfrog energy in joules. The magnetic term pairs the two
    /// neighboring half steps. This invariant agrees to second order with
    /// simultaneous physical field energy and is conserved without sources.
    pub fn energy(&self) -> f64 {
        let k = self.dt / self.grid.dx;
        let mut sum = 0.;
        let mut correction = 0.;
        for i in 0..self.e.len() {
            let curl = self.grid.curl(&self.e, i, true);
            for (a, derivative) in curl.into_iter().enumerate() {
                let b = self.b[i][a];
                let e = self.e[i][a];
                let density = (EPSILON_0 * self.er[i][a] * e) * e + b * (b - k * derivative) / MU_0;
                let y = density - correction;
                let t = sum + y;
                correction = (t - sum) - y;
                sum = t;
            }
        }
        0.5 * sum * self.grid.dx.powi(3)
    }

    /// Maximum absolute discrete divergences of D (C/m³) at vertices and
    /// of B (T/m) at cell centres. These diagnose charge and magnetic flux.
    pub fn divergence_norms(&self) -> (f64, f64) {
        let mut max_d = 0_f64;
        let mut max_b = 0_f64;
        for i in 0..self.e.len() {
            let next = self.grid.neighbors(i, true);
            let prev = self.grid.neighbors(i, false);
            let mut d = 0.;
            let mut b = 0.;
            for a in 0..3 {
                d += self.er[i][a] * self.e[i][a] - self.er[prev[a]][a] * self.e[prev[a]][a];
                b += self.b[next[a]][a] - self.b[i][a];
            }
            max_d = max_d.max(d.abs());
            max_b = max_b.max(b.abs());
        }
        (EPSILON_0 * max_d / self.grid.dx, max_b / self.grid.dx)
    }
}

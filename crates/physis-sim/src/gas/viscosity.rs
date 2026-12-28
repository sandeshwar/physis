//! Face centred Newtonian stresses with an optional Smagorinsky closure.
use super::{Boundary, Cell, Gas};
use std::array::from_fn;

#[derive(Debug, Clone, Copy)]
pub(super) struct Viscosity {
    nu: f64,
    filter_squared: f64,
}

impl Gas {
    /// Constant kinematic viscosity (m²/s) and dimensionless Smagorinsky
    /// coefficient. Zero disables each contribution separately. The closure
    /// uses the geometric mean spacing of non-degenerate axes. It augments
    /// momentum transport only; no subgrid heat or species flux is assumed.
    /// Exterior faces have zero viscous traction. In particular rigid walls
    /// are slip walls. Configure the model before advancing the gas.
    pub fn with_viscosity(mut self, nu: f64, smagorinsky: f64) -> Result<Self, String> {
        if self.time != 0. || self.viscosity.is_some() {
            return Err("viscosity requires fresh gas".into());
        }
        if !nu.is_finite() || nu < 0. || !(0.0..=1.0).contains(&smagorinsky) {
            return Err(
                "need nonnegative finite viscosity and Smagorinsky coefficient in 0..=1".into(),
            );
        }
        if nu != 0. || smagorinsky != 0. {
            let mut dims = 0;
            let mut volume = 1.;
            for a in 0..3 {
                if self.shape[a] > 1 {
                    dims += 1;
                    volume *= self.spacing[a];
                }
            }
            let filter_squared = if smagorinsky == 0. {
                0.
            } else {
                (smagorinsky * volume.powf(1. / dims as f64)).powi(2)
            };
            if smagorinsky > 0. && !filter_squared.is_normal() {
                return Err("unresolved turbulence filter width".into());
            }
            self.viscosity = Some(Viscosity { nu, filter_squared });
        }
        Ok(self)
    }
}

type Gradient = [[f64; 3]; 3];

pub(super) struct Stress {
    gradient: Vec<Gradient>,
    pub rhs: Vec<[f64; 4]>,
}

impl Stress {
    pub fn new(count: usize) -> Self {
        Self {
            gradient: vec![[[0.; 3]; 3]; count],
            rhs: vec![[0.; 4]; count],
        }
    }

    /// Compute each face once and scatter equal and opposite increments.
    /// Half-reactions change neither density nor velocity, so these values
    /// survive the positivity retries and the chemistry split.
    pub fn prepare(
        &mut self,
        gas: &Gas,
        q: &[Cell],
        strides: [usize; 3],
        model: Viscosity,
    ) -> Result<f64, String> {
        self.rhs.fill([0.; 4]);
        let mut inv_sq = 0.;
        for (d, stride) in strides.into_iter().enumerate() {
            let n = gas.shape[d];
            if n == 1 {
                continue;
            }
            let wrap = (n - 1) * stride;
            let periodic = gas.boundary[d] == Boundary::Periodic;
            let scale = 0.5 / gas.spacing[d];
            inv_sq += 1. / gas.spacing[d].powi(2);
            for (i, g) in self.gradient.iter_mut().enumerate() {
                let pos = i / stride % n;
                let ghost = || {
                    let mut v = q[i].velocity;
                    if gas.boundary[d] == Boundary::Wall {
                        v[d] *= -1.;
                    }
                    v
                };
                let lo = if pos > 0 {
                    q[i - stride].velocity
                } else if periodic {
                    q[i + wrap].velocity
                } else {
                    ghost()
                };
                let hi = if pos + 1 < n {
                    q[i + stride].velocity
                } else if periodic {
                    q[i - wrap].velocity
                } else {
                    ghost()
                };
                g[d] = from_fn(|k| (hi[k] - lo[k]) * scale);
            }
        }
        let mut largest = 0.0_f64;
        for (a, stride) in strides.into_iter().enumerate() {
            let n = gas.shape[a];
            if n == 1 {
                continue;
            }
            let dx = gas.spacing[a];
            for i in 0..q.len() {
                let j = if i / stride % n + 1 < n {
                    i + stride
                } else if gas.boundary[a] == Boundary::Periodic {
                    i - (n - 1) * stride
                } else {
                    continue;
                };
                let (l, r) = (q[i], q[j]);
                let mut g: Gradient = from_fn(|d| {
                    from_fn(|k| 0.5 * (self.gradient[i][d][k] + self.gradient[j][d][k]))
                });
                // Normal derivative uses adjacent centres directly. Averages
                // of cell gradients would miss alternating grid-scale modes.
                g[a] = from_fn(|k| (r.velocity[k] - l.velocity[k]) / dx);
                let div = g[0][0] + g[1][1] + g[2][2];
                let mut nu = model.nu;
                if model.filter_squared > 0. {
                    let mut norm = 0.;
                    for (d, row) in g.iter().enumerate() {
                        norm += 2. * row[d].powi(2);
                        for (k, other) in g.iter().enumerate().take(d) {
                            norm += (row[k] + other[d]).powi(2);
                        }
                    }
                    nu += model.filter_squared * norm.sqrt();
                }
                if !nu.is_finite() {
                    return Err("unresolved face viscosity".into());
                }
                largest = largest.max(nu);
                let low = l.density.min(r.density);
                let harmonic = low / (0.5 + 0.5 * low / l.density.max(r.density));
                let mut flow = [0.; 4];
                for k in 0..3 {
                    let shear = g[a][k] + g[k][a] - if k == a { 2. / 3. * div } else { 0. };
                    flow[k] = harmonic * nu * shear / dx;
                    flow[3] += flow[k] * 0.5 * (l.velocity[k] + r.velocity[k]);
                }
                for (k, value) in flow.into_iter().enumerate() {
                    self.rhs[i][k] += value;
                    self.rhs[j][k] -= value;
                }
            }
        }
        // The face density is at most twice either centre value. Allow
        // extra margin for dilatation and mixed derivatives.
        let rate = 8. * largest * inv_sq;
        if !rate.is_finite() {
            return Err("unresolved viscous time scale".into());
        }
        Ok(rate)
    }
}

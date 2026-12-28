//! Conservative transport of five or seven scalars on the projected velocity field.
use super::{CP, Convection, DENSITY, G, KahanSum, LATENT, T_REF, Wind};

const RAIN: usize = 3;
const ICE: usize = 5;
const SNOW: usize = 6;

fn slope(a: f64, b: f64) -> f64 {
    if a * b <= 0.0 {
        0.0
    } else {
        a.signum() * a.abs().min(b.abs())
    }
}

impl<F: Wind> Convection<F> {
    pub(super) fn transport(&mut self, dt: f64, budget: &mut usize) -> Result<(), String> {
        // Specialize storage and face loops to keep the original warm
        // solver free of additional dynamic state and snow transport.
        if self.cfg.ice {
            self.transport_scalars::<7>(dt, budget)
        } else {
            self.transport_scalars::<5>(dt, budget)
        }
    }

    fn transport_scalars<const N: usize>(
        &mut self,
        dt: f64,
        budget: &mut usize,
    ) -> Result<(), String> {
        let dx = self.cfg.dx();
        let layer = self.cells.len() / self.cfg.n;
        // A minmod face value is at most 1.5 times its nonnegative donor.
        // Bound outflows on every face, including rain drift and diffusion.
        let faces = f64::from(2 * F::DIM);
        let eddy = self.vertical_diffusivity();
        let max_eddy = eddy.iter().copied().fold(0.0, f64::max);
        // For nonlinear settling, bound d(q V)/dq by (1 + 0.1364) Vmax.
        let settling = if self.cfg.warm_rain {
            1.1364 * self.cfg.settling(f64::INFINITY)
        } else {
            self.cfg.fall_speed
        };
        let settling = if N > SNOW {
            settling.max(self.cfg.snow_speed)
        } else {
            settling
        };
        let rate = 1.5 * (faces * self.flow.max_speed() + settling) / dx
            + (faces * self.cfg.mixing + 2.0 * max_eddy) / (dx * dx);
        let count = (dt * rate / 0.9).ceil().max(1.0) as usize;
        *budget = budget
            .checked_sub(count)
            .ok_or("atmospheric transport step budget exhausted")?;
        let delta = dt / count as f64;
        let pressures: Vec<_> = (0..self.cfg.n)
            .map(|k| self.cfg.pressure(self.cfg.height(k)))
            .collect();
        let mut start = vec![[0.0; N]; self.cells.len()];
        let mut stage = start.clone();
        let mut end = start.clone();
        for _ in 0..count {
            for (index, a) in self.cells.iter().enumerate() {
                let z = self.cfg.height(index / layer);
                start[index][..5].copy_from_slice(&[
                    a.temperature - T_REF + G * z / CP,
                    a.vapor,
                    a.cloud,
                    a.rain,
                    a.smoke,
                ]);
                if let Some(f) = &self.frozen {
                    start[index][ICE] = f[index].ice;
                    start[index][SNOW] = f[index].snow;
                }
            }
            // SSPRK2 on the flow frozen at this momentum step. Apply the
            // same quadrature to the rain flux leaving through the ground.
            let out1 = self.euler(&start, &mut stage, &eddy, delta);
            let out2 = self.euler(&stage, &mut end, &eddy, delta);
            let mass = self.cfg.mass(F::DIM);
            self.fallout.add(mass * 0.5 * (out1.0 + out2.0));
            self.snowfall.add(mass * 0.5 * (out1.1 + out2.1));
            for (index, air) in self.cells.iter_mut().enumerate() {
                let q = |k: usize| 0.5 * (start[index][k] + end[index][k]);
                // Height is fixed at each cell. Apply just the change in
                // dry static energy to preserve stationary temperatures exactly.
                air.temperature += q(0) - start[index][0];
                air.vapor = q(1);
                air.cloud = q(2);
                air.rain = q(RAIN);
                air.smoke = q(4);
                air.validate()?;
                if let Some(f) = &mut self.frozen {
                    let phase = &mut f[index];
                    phase.ice = q(ICE);
                    phase.snow = q(SNOW);
                    phase.validate()?;
                    phase.adjust(air, pressures[index / layer], &self.cfg, delta)?;
                } else {
                    air.adjust(pressures[index / layer], &self.cfg, delta)?;
                }
            }
        }
        Ok(())
    }

    fn euler<const N: usize>(
        &self,
        u: &[[f64; N]],
        out: &mut [[f64; N]],
        eddy: &[f64],
        dt: f64,
    ) -> (f64, f64) {
        let n = self.cfg.n;
        let layer = self.cells.len() / n;
        let scale = dt / self.cfg.dx();
        let dx = self.cfg.dx();
        out.copy_from_slice(u);
        let mut deposited = KahanSum::new();
        let mut snowfall = KahanSum::new();
        for left in 0..u.len() {
            let i = left % n;
            let j = left / n % n;
            let k = left / layer;
            let [east, north, up] = self.flow.faces(i as isize, j as isize, k as isize);
            let mut transfer =
                |before: usize, right: usize, after: usize, v: f64, vertical: bool| {
                    let diffusion = if vertical && !eddy.is_empty() {
                        (self.cfg.mixing + eddy[left]) / dx
                    } else {
                        self.cfg.mixing / dx
                    };
                    for k in 0..N {
                        let rain = vertical && k == RAIN;
                        let speed = if vertical && k == SNOW {
                            v - self.cfg.snow_speed
                        } else if rain && !self.cfg.warm_rain {
                            v - self.cfg.fall_speed
                        } else {
                            v
                        };
                        let jump = u[right][k] - u[left][k];
                        let upper = || u[right][k] - 0.5 * slope(jump, u[after][k] - u[right][k]);
                        let donor = if speed > 0.0 {
                            u[left][k] + 0.5 * slope(u[left][k] - u[before][k], jump)
                        } else {
                            upper()
                        };
                        // The nonlinear sedimentation flux always travels
                        // downward. Upwind it independently of the wind.
                        let drift = if rain && self.cfg.warm_rain {
                            let q = upper();
                            q * self.cfg.settling(q)
                        } else {
                            0.0
                        };
                        let flux = scale * (speed * donor - drift - diffusion * jump);
                        out[left][k] -= flux;
                        out[right][k] += flux;
                    }
                };
            // Visit each interior or periodic face exactly once. Use the same
            // flux, with opposite signs, for both cells sharing the face.
            let base = left - i;
            transfer(
                base + (i + n - 1) % n,
                base + (i + 1) % n,
                base + (i + 2) % n,
                east,
                false,
            );
            if F::DIM == 3 {
                let base = left - n * j;
                transfer(
                    base + n * ((j + n - 1) % n),
                    base + n * ((j + 1) % n),
                    base + n * ((j + 2) % n),
                    north,
                    false,
                );
            }
            if k + 1 < n {
                transfer(
                    if k == 0 { left } else { left - layer },
                    left + layer,
                    if k + 2 < n {
                        left + 2 * layer
                    } else {
                        left + layer
                    },
                    up,
                    true,
                );
            }
            if k == 0 {
                // Apply both ground fluxes at each Runge–Kutta stage.
                // The ground area divided by the cell mass is 1/(ρ dx).
                out[left][0] += scale * (self.cfg.surface_heat / (DENSITY * CP));
                out[left][1] += scale * (self.cfg.surface_latent / (DENSITY * LATENT));
                let amount = scale * self.cfg.settling(u[left][RAIN]) * u[left][RAIN];
                out[left][RAIN] -= amount;
                deposited.add(amount);
                if N > SNOW {
                    let snow = scale * self.cfg.snow_speed * u[left][SNOW];
                    out[left][SNOW] -= snow;
                    snowfall.add(snow);
                }
            }
        }
        (deposited.value(), snowfall.value())
    }
}

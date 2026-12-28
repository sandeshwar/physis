//! Conservative transport of five scalars on the projected velocity field.
use super::{Atmosphere, CP, G, T_REF, pressure};

const RAIN: usize = 3;
type State = [f64; 5];

fn slope(a: f64, b: f64) -> f64 {
    if a * b <= 0.0 {
        0.0
    } else {
        a.signum() * a.abs().min(b.abs())
    }
}

impl Atmosphere {
    pub(super) fn transport(&mut self, dt: f64, budget: &mut usize) -> Result<(), String> {
        let dx = self.cfg.dx();
        let n = self.cfg.n;
        // A minmod face value is at most 1.5 times its nonnegative donor.
        // Sum the largest possible four outflows, rain drift and diffusion.
        let rate = 1.5 * (4.0 * self.flow.velocity().max_speed() + self.cfg.fall_speed) / dx
            + 4.0 * self.cfg.mixing / (dx * dx);
        let count = (dt * rate / 0.9).ceil().max(1.0) as usize;
        *budget = budget
            .checked_sub(count)
            .ok_or("atmospheric transport step budget exhausted")?;
        let delta = dt / count as f64;
        let mut start = vec![[0.0; 5]; n * n];
        let mut stage = start.clone();
        let mut end = start.clone();
        for _ in 0..count {
            for (index, a) in self.cells.iter().enumerate() {
                let z = self.cfg.height(index / n);
                start[index] = [
                    a.temperature - T_REF + G * z / CP,
                    a.vapor,
                    a.cloud,
                    a.rain,
                    a.smoke,
                ];
            }
            // SSPRK2 on the flow frozen at this momentum step. Apply the
            // same quadrature to the rain flux leaving through the ground.
            let out1 = self.euler(&start, &mut stage, delta);
            let out2 = self.euler(&stage, &mut end, delta);
            self.fallout += self.cfg.mass() * 0.5 * (out1 + out2);
            for (index, air) in self.cells.iter_mut().enumerate() {
                let z = self.cfg.height(index / n);
                let q = |k: usize| 0.5 * (start[index][k] + end[index][k]);
                air.temperature = q(0) + T_REF - G * z / CP;
                air.vapor = q(1);
                air.cloud = q(2);
                air.rain = q(RAIN);
                air.smoke = q(4);
                air.validate()?;
                air.adjust(pressure(z), &self.cfg, delta)?;
            }
        }
        Ok(())
    }

    fn euler(&self, u: &[State], out: &mut [State], dt: f64) -> f64 {
        let n = self.cfg.n;
        let flow = self.flow.velocity();
        let scale = dt / self.cfg.dx();
        let diffusion = self.cfg.mixing / self.cfg.dx();
        out.copy_from_slice(u);
        let mut deposited = 0.0;
        for j in 0..n {
            for i in 0..n {
                let left = j * n + i;
                let mut transfer =
                    |before: usize, right: usize, after: usize, v: f64, vertical: bool| {
                        for k in 0..5 {
                            let speed = if vertical && k == RAIN {
                                v - self.cfg.fall_speed
                            } else {
                                v
                            };
                            let jump = u[right][k] - u[left][k];
                            let donor = if speed > 0.0 {
                                u[left][k] + 0.5 * slope(u[left][k] - u[before][k], jump)
                            } else {
                                u[right][k] - 0.5 * slope(jump, u[after][k] - u[right][k])
                            };
                            let flux = scale * (speed * donor - diffusion * jump);
                            out[left][k] -= flux;
                            out[right][k] += flux;
                        }
                    };
                let base = j * n;
                let east = flow.x_at(i as isize + 1, j as isize);
                transfer(
                    base + (i + n - 1) % n,
                    base + (i + 1) % n,
                    base + (i + 2) % n,
                    east,
                    false,
                );
                if j + 1 < n {
                    let north = flow.y_at(i as isize, j as isize + 1);
                    transfer(
                        left.saturating_sub(n).max(i),
                        left + n,
                        i + (j + 2).min(n - 1) * n,
                        north,
                        true,
                    );
                }
                if j == 0 {
                    let amount = scale * self.cfg.fall_speed * u[left][RAIN];
                    out[left][RAIN] -= amount;
                    deposited += amount;
                }
            }
        }
        deposited
    }
}

//! Conservative transport of five scalars on the projected velocity field.
use super::{CP, Convection, G, KahanSum, T_REF, Wind, pressure};

const RAIN: usize = 3;
type State = [f64; 5];

fn slope(a: f64, b: f64) -> f64 {
    if a * b <= 0.0 {
        0.0
    } else {
        a.signum() * a.abs().min(b.abs())
    }
}

impl<F: Wind> Convection<F> {
    pub(super) fn transport(&mut self, dt: f64, budget: &mut usize) -> Result<(), String> {
        let dx = self.cfg.dx();
        let layer = self.cells.len() / self.cfg.n;
        // A minmod face value is at most 1.5 times its nonnegative donor.
        // Bound outflows on every face, including rain drift and diffusion.
        let faces = f64::from(2 * F::DIM);
        let rate = 1.5 * (faces * self.flow.max_speed() + self.cfg.fall_speed) / dx
            + faces * self.cfg.mixing / (dx * dx);
        let count = (dt * rate / 0.9).ceil().max(1.0) as usize;
        *budget = budget
            .checked_sub(count)
            .ok_or("atmospheric transport step budget exhausted")?;
        let delta = dt / count as f64;
        let mut start = vec![[0.0; 5]; self.cells.len()];
        let mut stage = start.clone();
        let mut end = start.clone();
        for _ in 0..count {
            for (index, a) in self.cells.iter().enumerate() {
                let z = self.cfg.height(index / layer);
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
            self.fallout
                .add(self.cfg.mass(F::DIM) * 0.5 * (out1 + out2));
            for (index, air) in self.cells.iter_mut().enumerate() {
                let z = self.cfg.height(index / layer);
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
        let layer = self.cells.len() / n;
        let scale = dt / self.cfg.dx();
        let diffusion = self.cfg.mixing / self.cfg.dx();
        out.copy_from_slice(u);
        let mut deposited = KahanSum::new();
        for left in 0..u.len() {
            let i = left % n;
            let j = left / n % n;
            let k = left / layer;
            let [east, north, up] = self.flow.faces(i as isize, j as isize, k as isize);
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
                let amount = scale * self.cfg.fall_speed * u[left][RAIN];
                out[left][RAIN] -= amount;
                deposited.add(amount);
            }
        }
        deposited.value()
    }
}

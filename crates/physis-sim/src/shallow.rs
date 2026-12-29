//! Two-dimensional Saint-Venant flow over fixed terrain in a closed basin.
//! Cell-centred finite volumes, hydrostatic reconstruction (Audusse et al.,
//! 2004), an HLL flux with dry-front wave speeds and SSP-RK2 time stepping.
//! Vertical accelerations, air entrainment and overturning are unresolved.
//! Use [crate::liquid] for three-dimensional particle splashes.
use physis_discir::KahanSum;
use std::array::from_fn;

// Defined standard gravity: 9.80665 m/s^2 exact by definition.
const G: f64 = 9.80665;
type State = [f64; 3]; // water depth, discharge per unit width in x and y

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Column {
    /// Bed elevation in metres relative to a common datum.
    pub bed: f64,
    /// Nonnegative water depth in metres.
    pub depth: f64,
    /// Depth-averaged horizontal velocity in m/s. Zero for dry cells.
    pub velocity: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct Basin {
    shape: [usize; 2],
    dx: [f64; 2],
    bed: Vec<f64>,
    water: Vec<State>,
    time: f64,
}

fn velocity(q: State) -> [f64; 2] {
    if q[0] == 0. {
        [0.; 2]
    } else {
        [q[1] / q[0], q[2] / q[0]]
    }
}

fn pressure(h: f64) -> f64 {
    0.5 * G * h * h
}

fn physical(h: f64, v: [f64; 2], d: usize) -> State {
    let m = h * v[d];
    let mut f = [m, m * v[0], m * v[1]];
    f[d + 1] += pressure(h);
    f
}

// The wave bounding a rarefaction into vacuum propagates at u ± 2c.
fn hll(l: f64, r: f64, u: [f64; 2], v: [f64; 2], d: usize) -> State {
    if l == 0. && r == 0. {
        return [0.; 3];
    }
    let cl = (G * l).sqrt();
    let cr = (G * r).sqrt();
    let a = if l == 0. {
        v[d] - 2. * cr
    } else if r == 0. {
        u[d] - cl
    } else {
        (u[d] - cl).min(v[d] - cr)
    };
    let b = if r == 0. {
        u[d] + 2. * cl
    } else if l == 0. {
        v[d] + cr
    } else {
        (u[d] + cl).max(v[d] + cr)
    };
    if a >= 0. {
        return physical(l, u, d);
    }
    if b <= 0. {
        return physical(r, v, d);
    }
    let fl = physical(l, u, d);
    let fr = physical(r, v, d);
    let jump = [r - l, r * v[0] - l * u[0], r * v[1] - l * u[1]];
    from_fn(|k| (b * fl[k] - a * fr[k] + a * b * jump[k]) / (b - a))
}

impl Basin {
    /// Reflecting side walls. An axis with one cell is homogeneous.
    pub fn from_fn(
        shape: [usize; 2],
        lengths: [f64; 2],
        mut init: impl FnMut([f64; 2]) -> Column,
    ) -> Result<Self, String> {
        let count = shape[0]
            .checked_mul(shape[1])
            .filter(|n| (2..=4_194_304).contains(n))
            .ok_or("basin needs 2 to 4194304 cells")?;
        let dx = from_fn(|d| lengths[d] / shape[d] as f64);
        if !dx.iter().all(|&x| x > 0. && x.is_normal()) || !(dx[0] * dx[1]).is_normal() {
            return Err("invalid basin size".into());
        }
        let mut bed = Vec::with_capacity(count);
        let mut water = Vec::with_capacity(count);
        for i in 0..count {
            let c = init([
                ((i % shape[0]) as f64 + 0.5) * dx[0],
                ((i / shape[0]) as f64 + 0.5) * dx[1],
            ]);
            let [u, v] = c.velocity;
            if !c.bed.is_finite()
                || !pressure(c.depth).is_finite()
                || c.depth < 0.
                || !(c.depth + c.bed).is_finite()
                || !(u * c.depth).is_finite()
                || !(v * c.depth).is_finite()
                || (c.depth == 0. && (u != 0. || v != 0.))
            {
                return Err(format!("invalid basin column {i}"));
            }
            bed.push(c.bed);
            water.push([c.depth, c.depth * u, c.depth * v]);
        }
        let basin = Self {
            shape,
            dx,
            bed,
            water,
            time: 0.,
        };
        if !basin.volume().is_finite() {
            return Err("unresolved basin volume".into());
        }
        Ok(basin)
    }
    /// Row-major order with x varying fastest.
    pub fn columns(&self) -> impl ExactSizeIterator<Item = Column> + '_ {
        self.water.iter().zip(&self.bed).map(|(&q, &bed)| Column {
            bed,
            depth: q[0],
            velocity: velocity(q),
        })
    }
    pub fn time(&self) -> f64 {
        self.time
    }
    /// Integrated water volume (m³).
    pub fn volume(&self) -> f64 {
        let mut sum = KahanSum::new();
        for q in &self.water {
            sum.add(q[0]);
        }
        sum.value() * self.dx[0] * self.dx[1]
    }

    fn rate(&self, state: &[State]) -> Result<f64, String> {
        let mut speeds = [0.0_f64; 2];
        for &q in state {
            if q[0] < 0.
                || q.iter().any(|x| !x.is_finite())
                || (q[0] == 0. && (q[1] != 0. || q[2] != 0.))
            {
                return Err("invalid shallow water state".into());
            }
            let v = velocity(q);
            let c = 2. * (G * q[0]).sqrt();
            for d in 0..2 {
                speeds[d] = speeds[d].max(v[d].abs() + c);
            }
        }
        let r = (0..2)
            .filter(|&d| self.shape[d] > 1)
            .map(|d| speeds[d] / self.dx[d])
            .sum::<f64>();
        if r.is_finite() {
            Ok(r)
        } else {
            Err("unresolved shallow water wave speed".into())
        }
    }

    fn euler(&self, q: &[State], out: &mut [State], dt: f64) {
        out.copy_from_slice(q);
        for (d, stride) in [1, self.shape[0]].into_iter().enumerate() {
            let n = self.shape[d];
            if n == 1 {
                continue;
            }
            let scale = dt / self.dx[d];
            for i in 0..q.len() {
                let pos = i / stride % n;
                let a = q[i];
                let u = velocity(a);
                if pos == 0 || pos + 1 == n {
                    let mut mirror = u;
                    mirror[d] *= -1.;
                    if pos == 0 {
                        out[i][d + 1] += scale * hll(a[0], a[0], mirror, u, d)[d + 1];
                    } else {
                        out[i][d + 1] -= scale * hll(a[0], a[0], u, mirror, d)[d + 1];
                        continue;
                    }
                }
                let j = i + stride;
                let b = q[j];
                if a[0] == 0. && b[0] == 0. {
                    continue;
                }
                let delta = self.bed[j] - self.bed[i];
                let l = (a[0] - delta.max(0.)).max(0.);
                let r = (b[0] + delta.min(0.)).max(0.);
                let flux = hll(l, r, u, velocity(b), d);
                for k in 0..3 {
                    let mut left = flux[k];
                    let mut right = flux[k];
                    if k == d + 1 {
                        left += pressure(a[0]) - pressure(l);
                        right += pressure(b[0]) - pressure(r);
                    }
                    out[i][k] -= scale * left;
                    out[j][k] += scale * right;
                }
            }
        }
    }
    /// Advance by a duration in seconds. Rejected stages leave the input
    /// untouched. No minimum water film or mass clipping is applied.
    pub fn step(&mut self, dt: f64) -> Result<usize, String> {
        let end = self.time + dt;
        if !end.is_finite() || end <= self.time {
            return Err("invalid basin duration".into());
        }
        let mut q = self.water.clone();
        let mut stage = vec![[0.; 3]; q.len()];
        let mut next = stage.clone();
        let mut rate = self.rate(&q)?;
        let mut time = self.time;
        let mut steps = 0;
        while time < end {
            let mut h = (end - time).min(0.45 / rate);
            if steps >= 100_000 {
                return Err("too many basin steps".into());
            }
            let mut retries = 0;
            loop {
                if time + h <= time || retries > 16 {
                    return Err("cannot resolve shallow water step".into());
                }
                self.euler(&q, &mut stage, h);
                if self.rate(&stage).is_ok_and(|r| r * h <= 0.49) {
                    self.euler(&stage, &mut next, h);
                    for (v, old) in next.iter_mut().zip(&q) {
                        *v = from_fn(|k| 0.5 * old[k] + 0.5 * v[k]);
                    }
                    if let Ok(r) = self.rate(&next) {
                        rate = r;
                        break;
                    }
                }
                h *= 0.5;
                retries += 1;
            }
            std::mem::swap(&mut q, &mut next);
            time += h;
            steps += 1;
        }
        self.water = q;
        self.time = end;
        Ok(steps)
    }
}

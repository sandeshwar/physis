//! Linear sound and scalar diffraction on Cartesian cells, with a mask for
//! rigid acoustic walls or nodes held at zero (e.g. a conducting screen in
//! a 2D transverse electric-field calculation). All outer walls reflect.
//! The explicit centred scheme uses two fields and no per-step allocation.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Wall {
    /// Zero normal derivative. For pressure this models rigid walls.
    Rigid,
    /// Zero field on blocked nodes and the first node outside the domain.
    Zero,
}

/// Solution of u_tt = c² Laplacian(u) with uniform propagation speed.
/// The initial velocity vanishes. Samples vary fastest along x.
#[derive(Clone, Debug)]
pub struct Wave {
    size: [usize; 3],
    wall: Wall,
    mask: Vec<bool>,
    current: Vec<f64>,
    previous: Vec<f64>,
    dt: f64,
    courant: f64,
    steps: u64,
}
impl Wave {
    pub fn new(
        size: [usize; 3],
        dx: f64,
        speed: f64,
        dt: f64,
        wall: Wall,
        mut initial: impl FnMut([usize; 3]) -> Option<f64>,
    ) -> Result<Self, String> {
        let [nx, ny, _] = size;
        let count = size
            .iter()
            .try_fold(1usize, |n, &s| n.checked_mul(s))
            .filter(|&n| (2..=4194304).contains(&n))
            .ok_or("wave needs 2 to 4194304 cells")?;
        let dims = size.iter().filter(|&&n| n > 1).count();
        let courant = speed * dt / dx;
        if ![dx, speed, dt, courant * courant]
            .iter()
            .all(|&x| x.is_normal() && x > 0.)
            || courant * courant * dims as f64 >= 1.
        {
            return Err("invalid wave parameters or unstable Courant number".into());
        }
        let mut mask = vec![false; count];
        let mut current = vec![0.; count];
        for i in 0..count {
            if let Some(x) = initial([i % nx, i / nx % ny, i / (nx * ny)]) {
                if !x.is_finite() || x.abs() > f64::MAX / 64. {
                    return Err("wave amplitude outside numerical range".into());
                }
                mask[i] = true;
                current[i] = x;
            }
        }
        if !mask.iter().any(|&x| x) {
            return Err("empty wave domain".into());
        }
        let mut wave = Self {
            size,
            wall,
            mask,
            previous: current.clone(),
            current,
            dt,
            courant,
            steps: 0,
        };
        // Taylor expansion backwards from rest supplies u(-dt).
        for i in 0..count {
            if wave.mask[i] {
                wave.previous[i] += 0.5 * courant * courant * wave.laplacian(i);
            }
        }
        Ok(wave)
    }

    #[inline]
    fn laplacian(&self, i: usize) -> f64 {
        let center = self.current[i];
        let wall = if self.wall == Wall::Rigid { center } else { 0. };
        let mut stride = 1;
        let mut sum = 0.;
        for n in self.size {
            if n > 1 {
                let j = i / stride % n;
                let lo = if j > 0 && self.mask[i - stride] {
                    self.current[i - stride]
                } else {
                    wall
                };
                let hi = if j + 1 < n && self.mask[i + stride] {
                    self.current[i + stride]
                } else {
                    wall
                };
                sum += (lo - center) + (hi - center);
                stride *= n;
            }
        }
        sum
    }
    pub fn advance(&mut self, steps: u32) -> Result<(), String> {
        let end = self
            .steps
            .checked_add(steps as u64)
            .ok_or("wave step counter overflow")?;
        if end > 1 << 53 || !(end as f64 * self.dt).is_finite() {
            return Err("wave time overflow".into());
        }
        let k = self.courant * self.courant;
        for _ in 0..steps {
            for i in 0..self.current.len() {
                if self.mask[i] {
                    let u = self.current[i];
                    self.previous[i] = u + ((u - self.previous[i]) + k * self.laplacian(i));
                }
            }
            std::mem::swap(&mut self.current, &mut self.previous);
        }
        self.steps = end;
        if !self
            .current
            .iter()
            .chain(&self.previous)
            .all(|x| x.is_finite())
        {
            return Err("wave amplitude overflow".into());
        }
        Ok(())
    }
    pub fn time(&self) -> f64 {
        self.steps as f64 * self.dt
    }
    pub fn values(&self) -> &[f64] {
        &self.current
    }
    pub fn previous(&self) -> &[f64] {
        &self.previous
    }
    pub fn active(&self) -> &[bool] {
        &self.mask
    }
    pub fn courant(&self) -> f64 {
        self.courant
    }
    /// Discrete conserved energy per cell up to a common scale. Uses
    /// gradients at consecutive steps, not an instantaneous intensity.
    pub fn energy(&self) -> f64 {
        let mut total = physis_discir::KahanSum::new();
        for (i, (&u, &p)) in self.current.iter().zip(&self.previous).enumerate() {
            if self.mask[i] {
                total.add((u - p).powi(2) - self.courant.powi(2) * p * self.laplacian(i));
            }
        }
        0.5 * total.value()
    }
}

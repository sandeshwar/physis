//! Direct vertical sunlight with a grey cloud layer. No multiple scattering
//! or surface heat storage. Cloud extinction follows geometric optics for
//! droplets of radius 10 µm, density 1000 kg/m³ and extinction efficiency 2.
use super::{CP, Convection, DENSITY, Wind};

impl<F: Wind> Convection<F> {
    /// Net absorbed solar energy including the ground (J or J/m).
    pub fn solar_energy(&self) -> f64 {
        self.solar.value()
    }
    /// Integrated radiation returned to space by the surface and cloud.
    pub fn reflected_energy(&self) -> f64 {
        self.reflected.value()
    }
    pub(super) fn sunlight(&mut self, dt: f64) -> Result<(), String> {
        if self.cfg.sunlight == 0. {
            return Ok(());
        }
        let layer = self.cells.len() / self.cfg.n;
        let dx = self.cfg.dx();
        let area = dx.powi(F::DIM as i32 - 1);
        let capacity = CP * DENSITY * dx;
        let incoming = self.cfg.sunlight * dt;
        for i in 0..layer {
            let mut beam = incoming;
            let mut absorbed = 0.;
            for j in (i..self.cells.len()).step_by(layer).rev() {
                let a = &mut self.cells[j];
                // Effective ice radius ~30 µm with density ~917 kg/m³.
                let extinction =
                    150. * a.cloud + self.frozen.as_ref().map_or(0., |f| 55. * f[j].ice);
                if extinction > 0. {
                    let removed = beam * -(-DENSITY * dx * extinction).exp_m1();
                    // Fixed partition of extinguished sunlight, illustrative
                    // broadband values. The scattered fraction escapes.
                    let heat = 0.1 * removed;
                    beam -= removed;
                    absorbed += heat;
                    a.temperature += heat / capacity;
                    a.validate()?;
                }
            }
            let ground = beam * (1. - self.cfg.albedo);
            self.cells[i].temperature += ground / capacity;
            self.cells[i].validate()?;
            absorbed += ground;
            self.solar.add(area * absorbed);
            self.reflected.add(area * (incoming - absorbed));
        }
        if !self.solar.value().is_finite() || !self.reflected.value().is_finite() {
            return Err("solar energy exceeds numerical range".into());
        }
        Ok(())
    }
}

impl<F: Wind> Convection<F> {
    /// Net infrared input at the top boundary (J, or J/m in a slice).
    /// A negative value means the column cooled by radiation.
    pub fn longwave_energy(&self) -> f64 {
        self.thermal.value()
    }

    // Two vertical streams. Emissivity equals absorptivity in every layer.
    // Keep an unmodified temperature for both sweeps. At the ground all
    // incident flux is absorbed and the adjacent air supplies the emission.
    pub(super) fn longwave(&mut self, dt: f64, sky: f64) -> Result<(), String> {
        let n = self.cfg.n;
        let layer = self.cells.len() / n;
        let dx = self.cfg.dx();
        let area = dx.powi(F::DIM as i32 - 1);
        let gain = dt / (CP * DENSITY * dx);
        let emission = |t: f64| 5.670374419e-8 * t.powi(4);
        let incoming = emission(sky);
        // One short, reusable column of [absorptivity, emission, net flux].
        let mut column = vec![[0.; 3]; n];
        for i in 0..layer {
            let mut down = incoming;
            for (j, level) in column.iter_mut().enumerate().rev() {
                let k = i + j * layer;
                let cell = &self.cells[k];
                let ice = self.frozen.as_ref().map_or(0., |f| f[k].ice);
                // Illustrative grey mass absorption coefficients in m²/kg.
                let depth = DENSITY * dx * (0.05 * cell.vapor + 80. * cell.cloud + 40. * ice);
                let a = -(-depth).exp_m1();
                let b = emission(cell.temperature);
                let net = a * (down - b);
                down -= net;
                *level = [a, b, net];
            }
            let mut up = column[0][1];
            column[0][2] += down - up;
            for (j, [a, b, net]) in column.iter().copied().enumerate() {
                let absorbed = a * (up - b);
                up -= absorbed;
                let cell = &mut self.cells[i + j * layer];
                cell.temperature += gain * (net + absorbed);
                cell.validate()?;
            }
            self.thermal.add(area * dt * (incoming - up));
        }
        if !self.thermal.value().is_finite() {
            return Err("infrared energy exceeds numerical range".into());
        }
        Ok(())
    }
}

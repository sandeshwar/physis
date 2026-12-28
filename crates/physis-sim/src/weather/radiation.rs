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

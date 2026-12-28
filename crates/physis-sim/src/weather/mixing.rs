//! Local vertical scalar mixing from horizontal shear and static stability.
//! The momentum solver keeps its constant background viscosity.
use super::{CP, Convection, G, T_REF, Wind};

impl<F: Wind> Convection<F> {
    /// Additional diffusivity on each interior upward face in m²/s.
    /// Use the parcel's dry lapse rate with a virtual-temperature correction
    /// for buoyancy. This is a local closure without a turbulence-energy budget.
    pub(super) fn vertical_diffusivity(&self) -> Vec<f64> {
        if self.cfg.mixing_length == 0.0 {
            return Vec::new();
        }
        let n = self.cfg.n;
        let layer = self.cells.len() / n;
        let dx = self.cfg.dx();
        let mut eddy = Vec::with_capacity(self.cells.len() - layer);
        for k in 0..n - 1 {
            // Limit the mixing length to one cell and κ times the distance
            // to the nearest rigid wall (von Kármán constant κ ≈ 0.4).
            let distance = (k + 1).min(n - 1 - k) as f64 * dx;
            let length = self.cfg.mixing_length.min(dx).min(0.4 * distance);
            for h in 0..layer {
                let (i, j) = ((h % n) as isize, (h / n) as isize);
                let below = self.flow.horizontal(i, j, k as isize);
                let above = self.flow.horizontal(i, j, k as isize + 1);
                let shear_sq =
                    ((above[0] - below[0]).powi(2) + (above[1] - below[1]).powi(2)) / dx.powi(2);
                let index = h + layer * k;
                let delta = self.cells[index + layer].virtual_temperature()
                    - self.cells[index].virtual_temperature();
                let n_sq = G / T_REF * (delta / dx + G / CP);
                // A critical gradient Richardson number N²/S² of 1/4
                // quenches mixing in stable layers. Negative N² promotes
                // overturning even at zero resolved shear.
                let frequency = (shear_sq - n_sq / 0.25).max(0.0).sqrt();
                eddy.push(length.powi(2) * frequency);
            }
        }
        eddy
    }
}

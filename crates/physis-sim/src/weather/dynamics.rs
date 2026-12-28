//! Momentum coupling for the slice and volume, both with periodic horizontal
//! axes, rigid lids and gravity on the last axis.
use super::{AtmosphereConfig, G, T_REF};
use physis_discir::flow::{Buoyancy, FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::flow3d::{
    Buoyancy3D, FlowBc3D, FlowBounds3D, FlowConfig3D, IncompressibleFlow3D,
};
use physis_discir::{CflControl, CflControl3D, Grid2D, Grid3D, Scalar2D, Scalar3D};

pub trait Solver: Clone {
    const DIM: u32;
    fn build(cfg: &AtmosphereConfig) -> Result<Self, String>;
    fn seconds(&self) -> f64;
    fn max_speed(&self) -> f64;
    /// Positive x, y and vertical face velocities. In a slice y is unused.
    fn faces(&self, i: isize, j: isize, k: isize) -> [f64; 3];
    /// Cell-centred horizontal components for the vertical shear estimate.
    fn horizontal(&self, i: isize, j: isize, k: isize) -> [f64; 2];
    fn advance(&mut self, anomaly: &[f64], dt: f64) -> Result<f64, String>;
}

impl Solver for IncompressibleFlow {
    const DIM: u32 = 2;

    fn build(cfg: &AtmosphereConfig) -> Result<Self, String> {
        let grid = Grid2D::square(cfg.side, cfg.n).map_err(|e| e.to_string())?;
        let model = FlowConfig::new(cfg.mixing)
            .with_bounds(FlowBounds::channel())
            .with_buoyancy(Buoyancy::new([0.0, -G], 1.0 / T_REF, 0.0))
            .with_pressure_tolerance(1e-9);
        let mut flow = Self::new(grid, model).map_err(|e| e.to_string())?;
        flow.set_velocity_fn(|_, _| [cfg.wind, 0.0]);
        Ok(flow)
    }

    fn seconds(&self) -> f64 {
        self.time()
    }

    fn max_speed(&self) -> f64 {
        self.velocity().max_speed()
    }

    fn faces(&self, i: isize, _: isize, k: isize) -> [f64; 3] {
        let v = self.velocity();
        [v.x_at(i + 1, k), 0.0, v.y_at(i, k + 1)]
    }

    fn horizontal(&self, i: isize, _: isize, k: isize) -> [f64; 2] {
        let v = self.velocity();
        [0.5 * (v.x_at(i, k) + v.x_at(i + 1, k)), 0.0]
    }

    fn advance(&mut self, anomaly: &[f64], dt: f64) -> Result<f64, String> {
        let mut buoyancy = Scalar2D::cell(self.grid().clone());
        let n = self.grid().nx();
        for (index, &value) in anomaly.iter().enumerate() {
            buoyancy.set_value(index % n, index / n, value);
        }
        self.step(&CflControl::new(0.6), dt, Some(&buoyancy), None)
            .map(|s| s.dt)
            .map_err(|e| e.to_string())
    }
}

impl Solver for IncompressibleFlow3D {
    const DIM: u32 = 3;

    fn build(cfg: &AtmosphereConfig) -> Result<Self, String> {
        let grid = Grid3D::cube(cfg.side, cfg.n).map_err(|e| e.to_string())?;
        let model = FlowConfig3D::new(cfg.mixing)
            .with_bounds(FlowBounds3D {
                back: FlowBc3D::NoSlip,
                front: FlowBc3D::NoSlip,
                ..FlowBounds3D::periodic()
            })
            .with_buoyancy(Buoyancy3D::new([0.0, 0.0, -G], 1.0 / T_REF, 0.0))
            .with_pressure_tolerance(1e-9);
        let mut flow = Self::new(grid, model).map_err(|e| e.to_string())?;
        flow.set_velocity_fn(|_, _, _| [cfg.wind, 0.0, 0.0]);
        Ok(flow)
    }

    fn seconds(&self) -> f64 {
        self.time()
    }

    fn max_speed(&self) -> f64 {
        self.velocity().max_speed()
    }

    fn faces(&self, i: isize, j: isize, k: isize) -> [f64; 3] {
        let v = self.velocity();
        [
            v.x_at(i + 1, j, k),
            v.y_at(i, j + 1, k),
            v.z_at(i, j, k + 1),
        ]
    }

    fn horizontal(&self, i: isize, j: isize, k: isize) -> [f64; 2] {
        let v = self.velocity();
        [
            0.5 * (v.x_at(i, j, k) + v.x_at(i + 1, j, k)),
            0.5 * (v.y_at(i, j, k) + v.y_at(i, j + 1, k)),
        ]
    }

    fn advance(&mut self, anomaly: &[f64], dt: f64) -> Result<f64, String> {
        let mut buoyancy = Scalar3D::cell(self.grid().clone());
        let n = self.grid().nx();
        for (index, &value) in anomaly.iter().enumerate() {
            buoyancy.set_value(index % n, index / n % n, index / (n * n), value);
        }
        self.step(&CflControl3D::new(0.6), dt, Some(&buoyancy), None)
            .map(|s| s.dt)
            .map_err(|e| e.to_string())
    }
}

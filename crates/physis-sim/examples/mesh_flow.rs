//! From the repository root, run
//!
//! ```sh
//! cargo run --release -p physis-sim --example mesh_flow -- examples/simulation/prism.obj
//! ```
//!
//! The initial uniform stream meets a fixed solid in a periodic box. The
//! flow slows as momentum transfers to the obstacle. This short transient
//! demonstrates coupling. Resolve thin features by increasing CELLS and
//! check convergence before using integrated forces for engineering work.

use physis_discir::flow3d::{
    Brinkman3D, FlowBounds3D, FlowConfig3D, IncompressibleFlow3D, MomentumBalance3D,
};
use physis_discir::{CflControl3D, Grid3D};
use physis_sim::geometry::Mesh;

const CELLS: usize = 24;
const SPEED: f64 = 1.0; // m/s

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("expected a path to a closed OBJ or STL in metres")?;
    let mesh = Mesh::load(path)?;
    let (lo, hi) = mesh.bounds();
    let [x, y, z] = std::array::from_fn(|i| 0.5 * (lo[i] + hi[i]));
    let length = (0..3).map(|i| hi[i] - lo[i]).fold(0., f64::max);
    let r = 1.5 * length;
    let grid = Grid3D::new(
        x - r,
        y - r,
        z - r,
        x + r,
        y + r,
        z + r,
        CELLS,
        CELLS,
        CELLS,
    )?;
    let obstacle = mesh.rasterize(&grid)?;
    if obstacle.is_empty() {
        return Err("no occupied cells at this resolution, increase CELLS".into());
    }
    println!(
        "{} occupied cells, estimated volume {:.6e} m³",
        obstacle.count(),
        obstacle.volume(&grid)
    );

    // Hold the Reynolds number at 100 based on the longest bounding-box side.
    let crossing = length / SPEED;
    let config = FlowConfig3D::new(SPEED * length / 100.)
        .with_density(1.)
        .with_bounds(FlowBounds3D::periodic())
        .with_brinkman(Brinkman3D::new(crossing * 1e-3))
        .with_pressure_tolerance(1e-9);
    let mut flow = IncompressibleFlow3D::new(grid, config)?;
    flow.set_body_pivot([x, y, z]);
    flow.set_velocity_fn(|_, _, _| [SPEED, 0., 0.]);
    let cfl = CflControl3D::new(0.6);
    let mut budget = MomentumBalance3D::begin(flow.momentum());
    let mut max_div = 0_f64;
    for _ in 0..24 {
        let step = flow.step(&cfl, crossing * 0.05, None, Some(&obstacle))?;
        budget.account(&step.impulse, step.inflow, step.outflow);
        max_div = max_div.max(step.max_divergence);
    }
    let report = budget.finish(flow.momentum());
    println!(
        "24 steps, {:.6e} s, peak divergence {:.3e} /s",
        flow.time(),
        max_div
    );
    println!(
        "x momentum {:.6e} → {:.6e} kg·m/s, relative budget residual {:.3e}",
        report.initial[0],
        report.final_momentum[0],
        report.residual_relative()
    );
    Ok(())
}

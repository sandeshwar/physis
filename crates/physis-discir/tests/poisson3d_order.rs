//! Spatial order of the 3D multigrid pressure projection on a manufactured
//! Poisson solution.
//!
//! The 3D pressure Poisson solver lives in the private `pressure3d` module of
//! `flow3d`; the public entry that exercises it is the projection inside
//! [`IncompressibleFlow3D::step`]. Its cell-centred operator is the masked
//! seven-point Laplacian with homogeneous Neumann (zero-gradient) cells at
//! no-slip walls (or periodic wrap), and it projects the right-hand side to
//! zero mean to fix the additive gauge. It has no Dirichlet pressure boundary:
//! the requested `p = sin(πx) sin(πy) sin(πz)` with `p = 0` on the walls is not
//! representable, and feeding its `3π² p` source (which has nonzero mean) to
//! this solver projects out the constant mode and leaves an O(1) boundary
//! error. We therefore use the solver-compatible Neumann counterpart
//!
//! ```text
//! p = cos(πx) cos(πy) cos(πz),
//! -∇²p = 3π² p,
//! ```
//!
//! whose normal derivative vanishes on every side and whose cell-centre mean
//! is zero. A synthetic face velocity with exact discrete divergence
//! `div u* = -3π² dt p` feeds the projection, so `-L φ = -div u* / dt = 3π² p`
//! and the returned pressure is `φ` (density one). The velocity is scaled by
//! [`SCALE`] so the momentum advection before the projection perturbs the
//! Poisson right-hand side only by O(SCALE); after dividing out `SCALE` the
//! measured error is the projection's own discretisation error and the
//! observed rate approaches two.

use std::f64::consts::PI;

use physis_discir::flow3d::{FlowBounds3D, FlowConfig3D, IncompressibleFlow3D};
use physis_discir::{CflControl3D, FaceVector3D, Grid3D, Scalar3D};

const SCALE: f64 = 1.0e-9;
const DT: f64 = 1.0;
const TOLERANCE: f64 = 1.0e-12;

fn exact_pressure(x: f64, y: f64, z: f64) -> f64 {
    (PI * x).cos() * (PI * y).cos() * (PI * z).cos()
}

/// A synthetic face velocity whose discrete divergence at cell `(i, j, k)` is
/// exactly `-3π² DT SCALE p(i, j, k)`. Only the `x` faces carry flow; the
/// cumulative sum vanishes at both walls because the cosine family has zero
/// mean.
fn source_velocity(grid: &Grid3D) -> FaceVector3D {
    let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
    let (dx, dy, dz) = (grid.dx(), grid.dy(), grid.dz());
    let mut x = Scalar3D::x_face(grid.clone());
    let y = Scalar3D::y_face(grid.clone());
    let z = Scalar3D::z_face(grid.clone());
    let coefficient = 3.0 * PI * PI * DT * SCALE;
    for k in 0..nz {
        let pz = (PI * (k as f64 + 0.5) * dz).cos();
        for j in 0..ny {
            let py = (PI * (j as f64 + 0.5) * dy).cos();
            let mut flux = 0.0;
            x.set(0, j, k, [flux]);
            for i in 0..nx {
                let px = (PI * (i as f64 + 0.5) * dx).cos();
                flux -= dx * coefficient * px * py * pz;
                x.set(i + 1, j, k, [flux]);
            }
        }
    }
    FaceVector3D { x, y, z }
}

struct Measurement {
    relative_l2: f64,
    absolute_l2: f64,
    iterations: usize,
    residual: f64,
}

fn run(n: usize) -> Measurement {
    let grid = Grid3D::cube(1.0, n).unwrap();
    let config = FlowConfig3D::new(0.0)
        .with_bounds(FlowBounds3D::no_slip())
        .with_pressure_tolerance(TOLERANCE);
    let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();
    flow.set_velocity(source_velocity(&grid));

    let cfl = CflControl3D::default();
    let outcome = flow.step(&cfl, DT, None, None).unwrap();
    assert!(
        (outcome.dt - DT).abs() <= f64::EPSILON * DT,
        "synthetic velocity is too small to clamp the step: got dt = {}",
        outcome.dt
    );

    let mut error_sq = 0.0;
    let mut exact_sq = 0.0;
    let mut count = 0usize;
    for (i, j, k) in grid.iter_cells() {
        let [x, y, z] = grid.cell_center(i, j, k);
        let exact = exact_pressure(x, y, z);
        let solved = flow.pressure().value(i as isize, j as isize, k as isize) / SCALE;
        let difference = solved - exact;
        error_sq += difference * difference;
        exact_sq += exact * exact;
        count += 1;
    }
    Measurement {
        relative_l2: (error_sq / exact_sq).sqrt(),
        absolute_l2: (error_sq / count as f64).sqrt(),
        iterations: outcome.pressure_iterations,
        residual: outcome.pressure_residual,
    }
}

#[test]
fn manufactured_poisson_pressure_is_second_order() {
    let mut previous: Option<f64> = None;
    let mut orders = Vec::new();
    for n in [16, 32, 64] {
        let measurement = run(n);
        let order = previous.map(|prev| (prev / measurement.relative_l2).log2());
        println!(
            "poisson3d n={n:3}: relative L2 = {:e}, absolute L2 = {:e}, CG = {}, residual = {:e}, order = {:?}",
            measurement.relative_l2,
            measurement.absolute_l2,
            measurement.iterations,
            measurement.residual,
            order
        );
        assert!(
            measurement.residual <= TOLERANCE,
            "pressure solve did not converge at n={n}: residual {}",
            measurement.residual
        );
        if let Some(order) = order {
            orders.push(order);
        }
        previous = Some(measurement.relative_l2);
    }
    let mean = orders.iter().sum::<f64>() / orders.len() as f64;
    println!("3D multigrid Poisson mean observed order {mean:.3}");
    for order in &orders {
        assert!(
            *order >= 1.9 && *order <= 2.2,
            "3D Poisson should show second-order convergence (~2), got {orders:?}"
        );
    }
}

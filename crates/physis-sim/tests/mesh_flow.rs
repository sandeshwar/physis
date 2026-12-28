//! A mesh-defined solid should slow and divert a periodic stream even when
//! the same unimpeded flow would remain uniform.
use physis_discir::flow3d::{
    Brinkman3D, FlowBounds3D, FlowConfig3D, IncompressibleFlow3D, MomentumBalance3D,
};
use physis_discir::{CflControl3D, Grid3D};
use physis_sim::geometry::Mesh;

#[test]
fn immersed_mesh_deflects_the_flow_and_preserves_the_momentum_budget() {
    let tetrahedron = Mesh::from_obj(
        "
v 0.25 0.25 0.25
v 0.75 0.25 0.25
v 0.25 0.75 0.25
v 0.25 0.25 0.75
f 1 3 2
f 1 2 4
f 1 4 3
f 2 3 4",
    )
    .unwrap();
    let grid = Grid3D::new(0., 0., 0., 1., 1., 1., 8, 8, 8).unwrap();
    let mask = tetrahedron.rasterize(&grid).unwrap();
    // Centres (i+1/2,j+1/2,k+1/2) in cell units from the first vertex
    // satisfy i+j+k <= 2. This gives 1+3+6 samples.
    assert_eq!(mask.count(), 10);
    let config = FlowConfig3D::new(0.01)
        .with_bounds(FlowBounds3D::periodic())
        .with_brinkman(Brinkman3D::new(1e-4))
        .with_pressure_tolerance(1e-10);
    let mut flow = IncompressibleFlow3D::new(grid, config).unwrap();
    flow.set_velocity_fn(|_, _, _| [1., 0., 0.]);
    let mut budget = MomentumBalance3D::begin(flow.momentum());
    let cfl = CflControl3D::new(0.6);
    for _ in 0..4 {
        let step = flow.step(&cfl, 0.02, None, Some(&mask)).unwrap();
        budget.account(&step.impulse, step.inflow, step.outflow);
        assert!(step.max_divergence < 1e-8, "{}", step.max_divergence);
    }
    let report = budget.finish(flow.momentum());
    assert!(report.drag[0] < 0.);
    assert!(report.final_momentum[0] < report.initial[0]);
    assert!(flow.velocity().y.max_abs() > 0.01);
    assert!(report.residual_relative() < 1e-10, "{report}");
}

//! Material uploads must change the stability limit and all three material
//! planes, and must not retroactively affect a pending batch.
use physis_gpu::{Device, DsTransportSolver3D, Grid3D, TimeScheme3D, TransportModel3D};

#[test]
fn refresh_preserves_pending_steps_and_updates_the_diffusion_stencil() {
    let Ok(device) = Device::new() else {
        return;
    };
    let grid = Grid3D::cube(8).unwrap();
    let model = TransportModel3D::new(
        1.,
        1.,
        1.,
        [0.; 3],
        vec![1.; grid.len()],
        vec![0.1; grid.len()],
        0.5,
    )
    .with_time(TimeScheme3D::Euler);
    let mut next = model.clone();
    let mut solver = DsTransportSolver3D::new(&device, grid, model).unwrap();
    let old_limit = solver.stable_dt();
    let mut state = vec![0.; grid.len()];
    let centre = grid.index(4, 4, 4);
    let neighbour = grid.index(4, 4, 3);
    state[centre] = 1.;
    solver.upload_state(&state).unwrap();
    solver.step(0.1).unwrap();
    next.capacity[centre] = 2.;
    next.diffusivity[centre] = 0.2;
    solver.update_materials(&next).unwrap();
    assert!((solver.stable_dt() - old_limit / 2.).abs() < 1e-12);
    solver.step(0.1).unwrap();
    let field = solver.read_f64().unwrap();
    // First step gives 0.94 and 0.01. The second has harmonic face
    // conductivity 2 * 0.4 * 0.1 / (0.4 + 0.1) between those two cells.
    let transferred = 0.1 * 0.16 * (0.94 - 0.01);
    assert!((field[centre] - (0.94 - 6. * transferred / 2.)).abs() < 1e-10);
    assert!((field[neighbour] - (0.01 + transferred - 5. * 0.0001)).abs() < 1e-10);
    assert_eq!(solver.boundary_totals(), (0., 0.));
}

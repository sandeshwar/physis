//! A stationary hot slab ends one base cell before a coarse-fine interface.
//! Pure advection would conserve energy but leave the cold brick untouched.
use physis_discir::amr::{AmrConfig, AmrDomain};
use physis_discir::amr3d::{AmrConfig3D, AmrDomain3D};

#[test]
fn stationary_slab_diffuses_across_a_refinement_boundary() {
    let config = AmrConfig {
        bricks: [2, 1],
        velocity: [0.0; 2],
        diffusivity: 0.1,
        dt: 1.0,
        ..Default::default()
    };
    let mut domain = AmrDomain::adaptive(config, |x, _| f64::from(x < 7.0)).unwrap();
    let report = domain.run(1);
    assert_eq!(report.splits, 1);
    assert!(report.register_traffic > 0.0);
    assert!(domain.patch().average_cell(0, 6, 3).unwrap() < 1.0);
    assert!(domain.patch().cell_value(0, 8, 3).unwrap() > 0.0);
    assert!(report.energy_drift_relative() < 1e-12);
    assert_eq!(report.register_residual, 0.0);
}

#[test]
fn stationary_slab_diffuses_across_a_refinement_boundary_in_3d() {
    let config = AmrConfig3D {
        bricks: [2, 1, 1],
        velocity: [0.0; 3],
        diffusivity: 0.1,
        dt: 1.0,
        ..Default::default()
    };
    let mut domain = AmrDomain3D::adaptive(config, |x, _, _| f64::from(x < 7.0)).unwrap();
    let report = domain.run(1);
    assert_eq!(report.splits, 1);
    assert!(report.register_traffic > 0.0);
    assert!(domain.patch().average_cell(0, 6, 3, 3).unwrap() < 1.0);
    assert!(domain.patch().cell_value(0, 8, 3, 3).unwrap() > 0.0);
    assert!(report.energy_drift_relative() < 1e-12);
    assert_eq!(report.register_residual, 0.0);
}

//! Adaptation loop: coarse FEM mesh, mesh-crate indicator marking
//! and Rivara bisection, then a manufactured-solution solve on the
//! adapted mesh. The adapted mesh must beat the coarse mesh in L2
//! error while using fewer elements than one uniform refinement.
//!
//! The loop runs several mark-and-bisect rounds, marking the top
//! quartile by edge length each round. A single round on the
//! structured Kuhn mesh does not improve the L2 error (measured
//! 0.045 against the coarse 0.034): every tet has the same longest
//! edge, so one round only bisects a corner slab, and the subtets
//! it creates are thinner without a much smaller diameter. Repeated
//! rounds spread bisection over the whole domain; after the rounds
//! below the adapted error drops strictly below the coarse error
//! (measured 0.028 at 912 elements, against 1296 for one uniform
//! refinement of the coarse mesh).

use std::f64::consts::PI;

use physis_equations::fem::{self, TetMesh as FemTetMesh};
use physis_mesh::TetMesh as MeshTetMesh;
use physis_mesh::refine::refine_tets;
use physis_mesh::remesh::{adapt_tets, edge_length_error_indicator};

fn exact_solution(p: [f64; 3]) -> f64 {
    (PI * p[0]).sin() * (PI * p[1]).sin() * (PI * p[2]).sin()
}

fn manufactured_source(p: [f64; 3]) -> f64 {
    3.0 * PI * PI * exact_solution(p)
}

fn on_unit_cube_boundary(p: [f64; 3]) -> bool {
    const EPS: f64 = 1e-9;
    p.iter().any(|&c| c <= EPS || c >= 1.0 - EPS)
}

/// Convert an FEM tetrahedral mesh to the mesh crate vocabulary.
fn to_mesh_mesh(mesh: &FemTetMesh) -> MeshTetMesh {
    MeshTetMesh {
        nodes: mesh.nodes.clone(),
        tets: mesh.elems.clone(),
    }
}

/// Convert a mesh-crate tetrahedral mesh back to the FEM vocabulary.
fn to_fem_mesh(mesh: &MeshTetMesh) -> FemTetMesh {
    FemTetMesh {
        nodes: mesh.nodes.clone(),
        elems: mesh.tets.clone(),
    }
}

/// Mark the top quartile of tetrahedra by the edge-length error
/// indicator. Ordering is by decreasing indicator with ties broken
/// by element index, so exactly the first quartile (rounding up)
/// is marked even when many indicators coincide, as they do on a
/// structured Kuhn mesh where every tet has the same longest edge.
fn mark_top_quartile(mesh: &MeshTetMesh) -> Vec<bool> {
    let indicator = edge_length_error_indicator(mesh);
    let mut order: Vec<usize> = (0..mesh.tets.len()).collect();
    order.sort_by(|&a, &b| {
        indicator[b]
            .total_cmp(&indicator[a])
            .then_with(|| a.cmp(&b))
    });
    let marked_count = order.len().div_ceil(4);
    let mut marked = vec![false; mesh.tets.len()];
    for &index in order.iter().take(marked_count) {
        marked[index] = true;
    }
    marked
}

/// Solve the manufactured Poisson problem on an FEM mesh and return
/// its volume-weighted L2 error against the exact solution.
fn solve_and_l2_error(mesh: &FemTetMesh) -> f64 {
    let nodal = fem::solve_poisson(
        mesh,
        |_| 1.0,
        manufactured_source,
        |p| on_unit_cube_boundary(p).then(|| exact_solution(p)),
    )
    .expect("manufactured solve must converge");
    fem::l2_error(mesh, &nodal, exact_solution)
}

#[test]
fn adapted_mesh_beats_coarse_with_fewer_elements_than_uniform_refinement() {
    let coarse_fem = fem::unit_cube_tet_mesh(3);
    let coarse_mesh = to_mesh_mesh(&coarse_fem);
    let coarse_error = solve_and_l2_error(&coarse_fem);

    // Adaptation loop: repeatedly mark the top quartile by the
    // edge-length indicator and bisect by longest edge (Rivara
    // propagation inside adapt_tets keeps the mesh conforming).
    const ROUNDS: usize = 7;
    let mut adapted_mesh = coarse_mesh.clone();
    for _round in 0..ROUNDS {
        let marked = mark_top_quartile(&adapted_mesh);
        adapted_mesh = adapt_tets(&adapted_mesh, &marked).expect("adaptation must succeed");
        adapted_mesh.validate().expect("adapted mesh must be valid");
    }
    let adapted_fem = to_fem_mesh(&adapted_mesh);
    let adapted_error = solve_and_l2_error(&adapted_fem);

    let uniform_count = refine_tets(&coarse_mesh).tets.len();
    eprintln!(
        "fem_adaptation: coarse elems={} error={:.6e}; adapted elems={} \
         error={:.6e} after {ROUNDS} rounds; uniform-refined elems={}",
        coarse_fem.elems.len(),
        coarse_error,
        adapted_fem.elems.len(),
        adapted_error,
        uniform_count
    );
    assert!(
        adapted_error < coarse_error,
        "adapted L2 error {adapted_error} must be strictly below \
         coarse L2 error {coarse_error}"
    );
    assert!(
        adapted_fem.elems.len() < uniform_count,
        "adapted element count {} must be below the uniform \
         refinement count {uniform_count}",
        adapted_fem.elems.len()
    );
    assert!(adapted_fem.elems.len() > coarse_fem.elems.len());
}

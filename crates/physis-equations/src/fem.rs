//! Weak-form P1 tetrahedral finite elements for the scalar Poisson equation.
//!
//! Solves `-div(k grad u) = f` on a tetrahedral mesh with piecewise-linear
//! (P1) elements and nodal (lumped) quadrature for the source load. This is
//! a general elliptic solver, distinct from the heat-specific finite-volume
//! flux path in the runtime tetrahedral module.
//!
//! Assembly notes:
//! - Element gradients come from the inverse Jacobian of the affine map from
//!   the reference tetrahedron: physical gradients are `J^{-T}` times the
//!   reference gradients, with `J` built from the three edge vectors from
//!   the first element node.
//! - Element stiffness is `k_e * V_e * (grad N_i . grad N_j)`, with `k_e`
//!   sampled at the element centroid and `V_e` the element volume.
//! - The load uses four-point nodal quadrature: each element contributes
//!   `V_e / 4 * f(x_i)` to node `i`. This lumping is exact for constant `f`
//!   on an element and keeps load assembly purely nodal.
//! - Dirichlet conditions are applied by elimination: known values move to
//!   the right-hand side and only free nodes enter the linear system.
//! - The symmetric positive definite free system is solved with Jacobi
//!   preconditioned conjugate gradients to a relative residual tolerance of
//!   `1e-12` in at most `10 * n_free` iterations.

use std::fmt;

const CG_TOLERANCE: f64 = 1e-12;

/// A tetrahedral mesh in metres: nodal coordinates and four-node elements.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TetMesh {
    /// Nodal coordinates, in metres.
    pub nodes: Vec<[f64; 3]>,
    /// Tetrahedral elements as four node indices each.
    pub elems: Vec<[usize; 4]>,
}

/// Structured tetrahedral mesh of the unit cube with `n` cubes per edge.
///
/// Every cube is split into the six Kuhn-Freudenthal tetrahedra around the
/// main diagonal from `(0, 0, 0)` to `(1, 1, 1)` using the same rule in
/// every cube, so face diagonals agree between neighbouring cubes and the
/// mesh is conforming. Each element is oriented to have positive volume.
/// `n = 0` returns an empty mesh.
#[must_use]
pub fn unit_cube_tet_mesh(n: usize) -> TetMesh {
    if n == 0 {
        return TetMesh::default();
    }
    let m = n + 1;
    let mut nodes = Vec::with_capacity(m * m * m);
    for k in 0..m {
        for j in 0..m {
            for i in 0..m {
                nodes.push([
                    i as f64 / n as f64,
                    j as f64 / n as f64,
                    k as f64 / n as f64,
                ]);
            }
        }
    }
    let index = |i: usize, j: usize, k: usize| i + m * (j + m * k);
    const CORNERS: [[usize; 3]; 8] = [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [1, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ];
    const TETS: [[usize; 4]; 6] = [
        [0, 1, 3, 7],
        [0, 1, 5, 7],
        [0, 2, 3, 7],
        [0, 2, 6, 7],
        [0, 4, 5, 7],
        [0, 4, 6, 7],
    ];
    let mut elems = Vec::with_capacity(6 * n * n * n);
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                for tet in TETS {
                    let mut elem = tet.map(|corner| {
                        let offset = CORNERS[corner];
                        index(i + offset[0], j + offset[1], k + offset[2])
                    });
                    let points = elem.map(|node| nodes[node]);
                    if signed_determinant(points) < 0.0 {
                        elem.swap(2, 3);
                    }
                    elems.push(elem);
                }
            }
        }
    }
    TetMesh { nodes, elems }
}

/// Failure to assemble or solve the discrete Poisson problem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FemError {
    /// An element has zero or negative signed volume.
    DegenerateElement,
    /// An element references a node outside the mesh.
    DimensionMismatch,
    /// Conjugate gradients did not reach the requested tolerance, the
    /// assembled system is not positive definite, or the conductivity is
    /// negative or non-finite at an element centroid.
    NonConverged,
    /// The mesh has no nodes or no elements.
    EmptyMesh,
}

impl fmt::Display for FemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            FemError::DegenerateElement => "degenerate tetrahedral element (non-positive volume)",
            FemError::DimensionMismatch => {
                "element node index out of range for the mesh node count"
            }
            FemError::NonConverged => "conjugate-gradient solve did not converge to tolerance",
            FemError::EmptyMesh => "mesh has no nodes or no elements",
        })
    }
}

impl std::error::Error for FemError {}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn signed_determinant(points: [[f64; 3]; 4]) -> f64 {
    let u = sub(points[1], points[0]);
    let v = sub(points[2], points[0]);
    let w = sub(points[3], points[0]);
    dot(u, cross(v, w))
}

/// Physical shape-function gradients and element volume for one tetrahedron.
///
/// Returns `None` when the signed determinant is not positive, so zero and
/// negative volume elements are both rejected. Gradients use the inverse
/// Jacobian: with reference gradients `(-1,-1,-1)`, `(1,0,0)`, `(0,1,0)` and
/// `(0,0,1)`, the physical gradients are `J^{-T}` times those vectors, and
/// `J^{-T}` is the cofactor matrix of `J` divided by its determinant.
fn shape_gradients(points: [[f64; 3]; 4]) -> Option<([[f64; 3]; 4], f64)> {
    let u = sub(points[1], points[0]);
    let v = sub(points[2], points[0]);
    let w = sub(points[3], points[0]);
    let det = dot(u, cross(v, w));
    if !det.is_finite() || det <= 0.0 {
        return None;
    }
    let j = [[u[0], v[0], w[0]], [u[1], v[1], w[1]], [u[2], v[2], w[2]]];
    let c = [
        [
            j[1][1] * j[2][2] - j[1][2] * j[2][1],
            -(j[1][0] * j[2][2] - j[1][2] * j[2][0]),
            j[1][0] * j[2][1] - j[1][1] * j[2][0],
        ],
        [
            -(j[0][1] * j[2][2] - j[0][2] * j[2][1]),
            j[0][0] * j[2][2] - j[0][2] * j[2][0],
            -(j[0][0] * j[2][1] - j[0][1] * j[2][0]),
        ],
        [
            j[0][1] * j[1][2] - j[0][2] * j[1][1],
            -(j[0][0] * j[1][2] - j[0][2] * j[1][0]),
            j[0][0] * j[1][1] - j[0][1] * j[1][0],
        ],
    ];
    let inv_det = 1.0 / det;
    let g1 = [c[0][0] * inv_det, c[1][0] * inv_det, c[2][0] * inv_det];
    let g2 = [c[0][1] * inv_det, c[1][1] * inv_det, c[2][1] * inv_det];
    let g3 = [c[0][2] * inv_det, c[1][2] * inv_det, c[2][2] * inv_det];
    let g0 = [
        -(g1[0] + g2[0] + g3[0]),
        -(g1[1] + g2[1] + g3[1]),
        -(g1[2] + g2[2] + g3[2]),
    ];
    Some(([g0, g1, g2, g3], det / 6.0))
}

fn build_csr(
    n: usize,
    mut entries: Vec<(usize, usize, f64)>,
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    entries.sort_unstable_by_key(|&(row, col, _)| (row, col));
    let mut merged: Vec<(usize, usize, f64)> = Vec::with_capacity(entries.len());
    for &(row, col, value) in &entries {
        if let Some(last) = merged.last_mut()
            && last.0 == row
            && last.1 == col
        {
            last.2 += value;
            continue;
        }
        merged.push((row, col, value));
    }
    let mut row_ptr = vec![0_usize; n + 1];
    for &(row, _, _) in &merged {
        row_ptr[row + 1] += 1;
    }
    for row in 0..n {
        row_ptr[row + 1] += row_ptr[row];
    }
    let cols = merged.iter().map(|&(_, col, _)| col).collect();
    let vals = merged.iter().map(|&(_, _, value)| value).collect();
    (row_ptr, cols, vals)
}

fn matvec(row_ptr: &[usize], cols: &[usize], vals: &[f64], x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; x.len()];
    for (row, y_row) in y.iter_mut().enumerate() {
        let mut sum = 0.0;
        for k in row_ptr[row]..row_ptr[row + 1] {
            sum += vals[k] * x[cols[k]];
        }
        *y_row = sum;
    }
    y
}

fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn conjugate_gradient(
    row_ptr: &[usize],
    cols: &[usize],
    vals: &[f64],
    inv_diag: &[f64],
    rhs: &[f64],
) -> Result<Vec<f64>, FemError> {
    let n = rhs.len();
    let rhs_norm = dot_slice(rhs, rhs).sqrt();
    if rhs_norm == 0.0 {
        return Ok(vec![0.0; n]);
    }
    if !rhs_norm.is_finite() {
        return Err(FemError::NonConverged);
    }
    let mut x = vec![0.0; n];
    let mut r = rhs.to_vec();
    let mut z: Vec<f64> = r.iter().zip(inv_diag).map(|(&ri, &mi)| ri * mi).collect();
    let mut p = z.clone();
    let mut rz = dot_slice(&r, &z);
    if !rz.is_finite() || rz <= 0.0 {
        return Err(FemError::NonConverged);
    }
    let max_iter = 10 * n;
    for _ in 0..max_iter {
        let ap = matvec(row_ptr, cols, vals, &p);
        let pap = dot_slice(&p, &ap);
        if !pap.is_finite() || pap <= 0.0 {
            return Err(FemError::NonConverged);
        }
        let alpha = rz / pap;
        for (xi, &pi) in x.iter_mut().zip(&p) {
            *xi += alpha * pi;
        }
        for (ri, &api) in r.iter_mut().zip(&ap) {
            *ri -= alpha * api;
        }
        if dot_slice(&r, &r).sqrt() <= CG_TOLERANCE * rhs_norm {
            return Ok(x);
        }
        z = r.iter().zip(inv_diag).map(|(&ri, &mi)| ri * mi).collect();
        let rz_new = dot_slice(&r, &z);
        if !rz_new.is_finite() || rz_new <= 0.0 {
            return Err(FemError::NonConverged);
        }
        let beta = rz_new / rz;
        for (pi, &zi) in p.iter_mut().zip(&z) {
            *pi = zi + beta * *pi;
        }
        rz = rz_new;
    }
    Err(FemError::NonConverged)
}

/// Solve `-div(k grad u) = f` with P1 elements and Dirichlet elimination.
///
/// `conductivity` is sampled at element centroids, `source` at nodes (see
/// the module documentation for the nodal load quadrature), and
/// `dirichlet` returns `Some(value)` at a node to prescribe its value or
/// `None` for a free node. The returned vector holds nodal values in mesh
/// node order; free nodes belonging to no element are left at zero.
///
/// # Errors
///
/// - [`FemError::EmptyMesh`] if the mesh has no nodes or no elements.
/// - [`FemError::DimensionMismatch`] if an element references a node index
///   outside the mesh.
/// - [`FemError::DegenerateElement`] if an element has zero or negative
///   signed volume.
/// - [`FemError::NonConverged`] if the conductivity is negative or
///   non-finite at a centroid, a free diagonal is not positive, or Jacobi
///   preconditioned conjugate gradients (tolerance `1e-12` relative, at
///   most `10 * n_free` iterations) does not converge.
pub fn solve_poisson(
    mesh: &TetMesh,
    conductivity: impl Fn([f64; 3]) -> f64,
    source: impl Fn([f64; 3]) -> f64,
    dirichlet: impl Fn([f64; 3]) -> Option<f64>,
) -> Result<Vec<f64>, FemError> {
    if mesh.nodes.is_empty() || mesh.elems.is_empty() {
        return Err(FemError::EmptyMesh);
    }
    if mesh
        .elems
        .iter()
        .any(|elem| elem.iter().any(|&node| node >= mesh.nodes.len()))
    {
        return Err(FemError::DimensionMismatch);
    }
    let n_nodes = mesh.nodes.len();
    let source_at_nodes: Vec<f64> = mesh.nodes.iter().map(|&p| source(p)).collect();
    let dirichlet_values: Vec<Option<f64>> = mesh.nodes.iter().map(|&p| dirichlet(p)).collect();
    let mut connected = vec![false; n_nodes];
    let mut rhs = vec![0.0; n_nodes];
    let mut entries: Vec<(usize, usize, f64)> = Vec::with_capacity(mesh.elems.len() * 16);
    for &elem in &mesh.elems {
        let points = elem.map(|node| mesh.nodes[node]);
        let (grads, volume) = shape_gradients(points).ok_or(FemError::DegenerateElement)?;
        let centroid = std::array::from_fn(|k| {
            (points[0][k] + points[1][k] + points[2][k] + points[3][k]) * 0.25
        });
        let k_elem = conductivity(centroid);
        if !k_elem.is_finite() || k_elem < 0.0 {
            return Err(FemError::NonConverged);
        }
        for (i, &node_i) in elem.iter().enumerate() {
            connected[node_i] = true;
            rhs[node_i] += volume * 0.25 * source_at_nodes[node_i];
            for (j, &node_j) in elem.iter().enumerate() {
                let entry = k_elem * volume * dot(grads[i], grads[j]);
                entries.push((node_i, node_j, entry));
            }
        }
    }
    let (row_ptr, cols, vals) = build_csr(n_nodes, entries);
    let mut solution: Vec<f64> = dirichlet_values
        .iter()
        .map(|&value| value.unwrap_or(0.0))
        .collect();
    let mut free_index: Vec<Option<usize>> = vec![None; n_nodes];
    let mut n_free = 0_usize;
    for node in 0..n_nodes {
        if dirichlet_values[node].is_none() && connected[node] {
            free_index[node] = Some(n_free);
            n_free += 1;
        }
    }
    if n_free == 0 {
        return Ok(solution);
    }
    let mut free_entries: Vec<(usize, usize, f64)> = Vec::new();
    let mut free_rhs = vec![0.0; n_free];
    for (node, &maybe_free) in free_index.iter().enumerate() {
        if let Some(free_row) = maybe_free {
            free_rhs[free_row] = rhs[node];
            for k in row_ptr[node]..row_ptr[node + 1] {
                let col_node = cols[k];
                match free_index[col_node] {
                    Some(free_col) => free_entries.push((free_row, free_col, vals[k])),
                    None => {
                        free_rhs[free_row] -= vals[k] * solution[col_node];
                    }
                }
            }
        }
    }
    let (free_row_ptr, free_cols, free_vals) = build_csr(n_free, free_entries);
    let mut inv_diag = vec![0.0; n_free];
    for (free_row, inv) in inv_diag.iter_mut().enumerate() {
        let mut diagonal = 0.0;
        for k in free_row_ptr[free_row]..free_row_ptr[free_row + 1] {
            if free_cols[k] == free_row {
                diagonal = free_vals[k];
            }
        }
        if !diagonal.is_finite() || diagonal <= 0.0 {
            return Err(FemError::NonConverged);
        }
        *inv = 1.0 / diagonal;
    }
    let free_solution =
        conjugate_gradient(&free_row_ptr, &free_cols, &free_vals, &inv_diag, &free_rhs)?;
    for (node, &maybe_free) in free_index.iter().enumerate() {
        if let Some(free_row) = maybe_free {
            solution[node] = free_solution[free_row];
        }
    }
    Ok(solution)
}

/// Volume-weighted L2 error of a nodal solution against an exact function.
///
/// Each node carries a lumped weight of `V_e / 4` for every element that
/// contains it, and the returned value is
/// `sqrt(sum_i w_i (u_i - exact(x_i))^2 / sum_i w_i)`. On a unit-volume
/// mesh this normalization coincides with the L2 norm. Degenerate
/// elements contribute no weight, and a mesh whose total weight is zero
/// returns `0.0`.
///
/// # Panics
///
/// Panics if `nodal` has a different length than the mesh node count, or
/// if an element references a node outside the mesh.
#[must_use]
pub fn l2_error(mesh: &TetMesh, nodal: &[f64], exact: impl Fn([f64; 3]) -> f64) -> f64 {
    assert_eq!(
        nodal.len(),
        mesh.nodes.len(),
        "nodal solution length must match mesh node count"
    );
    let mut weights = vec![0.0; mesh.nodes.len()];
    for &elem in &mesh.elems {
        assert!(
            elem.iter().all(|&node| node < mesh.nodes.len()),
            "element node index out of range for the mesh node count"
        );
        let points = elem.map(|node| mesh.nodes[node]);
        let determinant = signed_determinant(points);
        if determinant > 0.0 {
            for &node in &elem {
                weights[node] += determinant / 24.0;
            }
        }
    }
    let total_weight: f64 = weights.iter().sum();
    if total_weight == 0.0 || !total_weight.is_finite() {
        return 0.0;
    }
    let weighted_sq: f64 = mesh
        .nodes
        .iter()
        .zip(nodal.iter().zip(weights.iter()))
        .map(|(&p, (&value, &weight))| weight * (value - exact(p)).powi(2))
        .sum();
    (weighted_sq / total_weight).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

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

    #[test]
    fn unit_cube_mesh_has_expected_counts() {
        let mesh = unit_cube_tet_mesh(3);
        assert_eq!(mesh.nodes.len(), 64);
        assert_eq!(mesh.elems.len(), 162);
        assert!(mesh.elems.iter().all(|elem| {
            let points = elem.map(|node| mesh.nodes[node]);
            signed_determinant(points) > 0.0
        }));
    }

    #[test]
    fn manufactured_solution_converges_in_l2() {
        let error_for = |n: usize| {
            let mesh = unit_cube_tet_mesh(n);
            let nodal = solve_poisson(
                &mesh,
                |_| 1.0,
                manufactured_source,
                |p| on_unit_cube_boundary(p).then(|| exact_solution(p)),
            )
            .expect("manufactured solve must converge");
            l2_error(&mesh, &nodal, exact_solution)
        };
        let err4 = error_for(4);
        let err6 = error_for(6);
        let err8 = error_for(8);
        eprintln!("manufactured L2 errors: n=4 {err4:.6e}, n=6 {err6:.6e}, n=8 {err8:.6e}");
        assert!(
            err4 > err6 && err6 > err8,
            "L2 errors must strictly decrease: {err4} {err6} {err8}"
        );
        assert!(
            err4 / err8 > 3.0,
            "expected ratio err4/err8 > 3.0, got {} from {err4} and {err8}",
            err4 / err8
        );
        assert!(err8 < 0.02, "expected err8 < 0.02, got {err8}");
    }

    #[test]
    fn zero_source_and_boundary_give_zero_solution() {
        let mesh = unit_cube_tet_mesh(3);
        let nodal = solve_poisson(
            &mesh,
            |_| 1.0,
            |_| 0.0,
            |p| on_unit_cube_boundary(p).then_some(0.0),
        )
        .expect("zero problem must converge");
        assert!(
            nodal.iter().all(|&value| value.abs() <= 1e-12),
            "zero problem must give the zero solution"
        );
    }

    #[test]
    fn constant_boundary_value_is_preserved() {
        let mesh = unit_cube_tet_mesh(4);
        let nodal = solve_poisson(
            &mesh,
            |_| 1.0,
            |_| 0.0,
            |p| on_unit_cube_boundary(p).then_some(1.0),
        )
        .expect("constant problem must converge");
        let mut max_deviation = 0.0_f64;
        for (node, &p) in mesh.nodes.iter().enumerate() {
            if !on_unit_cube_boundary(p) {
                max_deviation = max_deviation.max((nodal[node] - 1.0).abs());
            }
        }
        assert!(
            max_deviation < 1e-9,
            "interior must stay at 1 within 1e-9, deviation {max_deviation}"
        );
    }

    #[test]
    fn variable_conductivity_manufactured_solution_converges() {
        fn variable_source(p: [f64; 3]) -> f64 {
            let k = 1.0 + p[0];
            3.0 * PI * PI * k * exact_solution(p)
                - PI * (PI * p[0]).cos() * (PI * p[1]).sin() * (PI * p[2]).sin()
        }
        let error_for = |n: usize| {
            let mesh = unit_cube_tet_mesh(n);
            let nodal = solve_poisson(
                &mesh,
                |p| 1.0 + p[0],
                variable_source,
                |p| on_unit_cube_boundary(p).then(|| exact_solution(p)),
            )
            .expect("variable conductivity solve must converge");
            l2_error(&mesh, &nodal, exact_solution)
        };
        let err4 = error_for(4);
        let err8 = error_for(8);
        eprintln!("variable-k L2 errors: n=4 {err4:.6e}, n=8 {err8:.6e}");
        assert!(
            err8 < err4,
            "variable-k errors must decrease: {err4} {err8}"
        );
        assert!(err8 < 0.02, "expected variable-k err8 < 0.02, got {err8}");
    }

    #[test]
    fn unit_cube_mesh_is_conforming() {
        let n = 3_usize;
        let mesh = unit_cube_tet_mesh(n);
        let mut face_counts: std::collections::HashMap<[usize; 3], usize> =
            std::collections::HashMap::new();
        for &elem in &mesh.elems {
            for face in [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]] {
                let mut triangle = face.map(|local| elem[local]);
                triangle.sort_unstable();
                *face_counts.entry(triangle).or_insert(0) += 1;
            }
        }
        assert!(face_counts.values().all(|&count| count <= 2));
        let boundary_faces = face_counts.values().filter(|&&count| count == 1).count();
        assert_eq!(boundary_faces, 12 * n * n);
    }

    #[test]
    fn degenerate_element_is_rejected() {
        let flat = TetMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
            ],
            elems: vec![[0, 1, 2, 3]],
        };
        assert_eq!(
            solve_poisson(&flat, |_| 1.0, |_| 0.0, |_| None),
            Err(FemError::DegenerateElement)
        );
        let inverted = TetMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            elems: vec![[0, 2, 1, 3]],
        };
        assert_eq!(
            solve_poisson(&inverted, |_| 1.0, |_| 0.0, |_| None),
            Err(FemError::DegenerateElement)
        );
    }

    #[test]
    fn empty_and_out_of_range_meshes_are_rejected() {
        let empty = TetMesh::default();
        assert_eq!(
            solve_poisson(&empty, |_| 1.0, |_| 0.0, |_| None),
            Err(FemError::EmptyMesh)
        );
        let out_of_range = TetMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            elems: vec![[0, 1, 2, 4]],
        };
        assert_eq!(
            solve_poisson(&out_of_range, |_| 1.0, |_| 0.0, |_| None),
            Err(FemError::DimensionMismatch)
        );
    }
}

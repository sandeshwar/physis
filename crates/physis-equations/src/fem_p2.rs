//! Weak-form P2 (10-node quadratic tetrahedral) finite elements for the
//! scalar Poisson equation `-div(k grad u) = f`.
//!
//! This module is the quadratic counterpart of [`crate::fem`]: it solves
//! the same PDE on a P1 [`TetMesh`] but lifts every tetrahedron to a
//! 10-node quadratic element before assembly, so the discrete solution is
//! piecewise quadratic and the L2 error converges at third order on
//! smooth problems.
//!
//! Assembly notes:
//! - Local node numbering is fixed everywhere (shape functions, mesh lift
//!   and error evaluation): nodes `0..4` are the tetrahedron vertices and
//!   nodes `4..10` are the edge midpoints for the edges
//!   `(0, 1)`, `(1, 2)`, `(2, 0)`, `(0, 3)`, `(1, 3)`, `(2, 3)`, in that order.
//! - With barycentric coordinates `L0..L4` on the tetrahedron, vertex
//!   shape functions are `Ni = Li (2 Li - 1)` and edge shape functions are
//!   `Nij = 4 Li Lj`. Their physical gradients follow by the chain rule
//!   from the constant barycentric gradients `grad Li` (the P1 gradients),
//!   which come from the inverse Jacobian of the affine tet map exactly
//!   as in fem.rs: `dNi = (4 Li - 1) grad Li` and
//!   `dNij = 4 (Lj grad Li + Li grad Lj)`.
//! - Element integrals use the four-point degree-2 tetrahedral rule with
//!   barycentric points given by the permutations of
//!   `(alpha, beta, beta, beta)` with `alpha = 0.5854101966249685` and
//!   `beta = 0.1381966011250105`, each carrying weight `1/4` of the
//!   element volume. Because P2 gradients are linear, their products are
//!   quadratic, so this rule integrates the constant-coefficient
//!   stiffness integrand exactly; the source load uses the same rule
//!   with `f` sampled at the quadrature points.
//! - Dirichlet conditions are applied by elimination on *all* P2 nodes,
//!   including edge midpoints: the `dirichlet` callback decides per-node
//!   from the physical coordinates. Known values move to the right-hand
//!   side and only free nodes enter the linear system.
//! - This crate has no dependence on a sparse-linear-algebra crate, so
//!   the CSR assembly and the Jacobi-preconditioned conjugate-gradient
//!   solver (relative residual tolerance `1e-12`, at most `10 * n_free`
//!   iterations) are implemented locally, following fem.rs.

use crate::fem::TetMesh;
use std::collections::HashMap;
use std::fmt;

const CG_TOLERANCE: f64 = 1e-12;
const QUAD_WEIGHT: f64 = 0.25;
const QUAD_ALPHA: f64 = 0.5854101966249685;
const QUAD_BETA: f64 = 0.1381966011250105;

/// Four-point quadrature points in barycentric coordinates: the
/// permutations of `(alpha, beta, beta, beta)`, each with weight `1/4`.
const QUAD_BARY: [[f64; 4]; 4] = [
    [QUAD_ALPHA, QUAD_BETA, QUAD_BETA, QUAD_BETA],
    [QUAD_BETA, QUAD_ALPHA, QUAD_BETA, QUAD_BETA],
    [QUAD_BETA, QUAD_BETA, QUAD_ALPHA, QUAD_BETA],
    [QUAD_BETA, QUAD_BETA, QUAD_BETA, QUAD_ALPHA],
];

/// Local edge ordering for nodes `4..10` of a P2 element: the edge
/// between vertices `(0, 1)`, `(1, 2)`, `(2, 0)`, `(0, 3)`, `(1, 3)` and
/// `(2, 3)`, in that order. `EDGES[0]` is therefore node 4 of the element,
/// `EDGES[1]` node 5, and so on.
const EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]];

/// A quadratic (P2) tetrahedral mesh: nodal coordinates and 10-node
/// elements using the local ordering documented at the module level
/// (four vertices, then the six edge midpoints in [`EDGES`] order).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct P2Mesh {
    /// Nodal coordinates, in metres. Vertex nodes keep the order of the
    /// originating P1 mesh; edge-midpoint nodes are appended after them.
    pub nodes: Vec<[f64; 3]>,
    /// Quadratic tetrahedral elements as ten node indices each.
    pub elems: Vec<[usize; 10]>,
}

/// Failure to lift, assemble, or solve the discrete P2 Poisson problem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FemP2Error {
    /// The mesh is empty, the conductivity is negative or non-finite at a
    /// quadrature point, the source is non-finite at a quadrature point,
    /// or a prescribed Dirichlet value is non-finite. The payload
    /// describes the cause.
    InvalidInput(String),
    /// An element has zero or negative signed volume.
    DegenerateElement,
    /// Preconditioned conjugate gradients did not reach the requested
    /// tolerance, the assembled system is not positive definite, or a
    /// free diagonal is not positive.
    NonConverged,
    /// An element references a node outside the mesh.
    DimensionMismatch,
}

impl fmt::Display for FemP2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FemP2Error::InvalidInput(message) => write!(f, "invalid input: {message}"),
            FemP2Error::DegenerateElement => {
                f.write_str("degenerate tetrahedral element (non-positive volume)")
            }
            FemP2Error::NonConverged => {
                f.write_str("conjugate-gradient solve did not converge to tolerance")
            }
            FemP2Error::DimensionMismatch => {
                f.write_str("element node index out of range for the mesh node count")
            }
        }
    }
}

impl std::error::Error for FemP2Error {}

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

/// Physical gradients of the barycentric coordinates `L0..L4` and the
/// element volume for one tetrahedron.
///
/// This is the P1 `shape_gradients` computation of fem.rs (private to
/// that module): with reference gradients `(-1,-1,-1)`, `(1,0,0)`,
/// `(0,1,0)` and `(0,0,1)`, the physical gradients are `J^{-T}` times
/// those vectors, and `J^{-T}` is the cofactor matrix of `J` divided by
/// its determinant. Returns `None` when the signed determinant is not
/// positive, so zero and negative volume elements are both rejected.
fn barycentric_gradients(points: [[f64; 3]; 4]) -> Option<([[f64; 3]; 4], f64)> {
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

/// P2 shape-function values at barycentric coordinates `bary`: vertex
/// values `Li (2 Li - 1)` followed by edge values `4 Li Lj` in [`EDGES`]
/// order.
fn shape_values(bary: [f64; 4]) -> [f64; 10] {
    let [l0, l1, l2, l3] = bary;
    [
        l0 * (2.0 * l0 - 1.0),
        l1 * (2.0 * l1 - 1.0),
        l2 * (2.0 * l2 - 1.0),
        l3 * (2.0 * l3 - 1.0),
        4.0 * l0 * l1,
        4.0 * l1 * l2,
        4.0 * l2 * l0,
        4.0 * l0 * l3,
        4.0 * l1 * l3,
        4.0 * l2 * l3,
    ]
}

/// Physical P2 shape-function gradients at barycentric coordinates
/// `bary`, by the chain rule from the barycentric gradients
/// `grad_bary`: vertex gradients `(4 Li - 1) grad Li` and edge gradients
/// `4 (Lj grad Li + Li grad Lj)`, in the fixed local ordering.
fn shape_gradients_at(bary: [f64; 4], grad_bary: &[[f64; 3]; 4]) -> [[f64; 3]; 10] {
    let mut grads = [[0.0; 3]; 10];
    for (i, (&l, &g)) in bary.iter().zip(grad_bary.iter()).enumerate() {
        let coeff = 4.0 * l - 1.0;
        grads[i] = [g[0] * coeff, g[1] * coeff, g[2] * coeff];
    }
    for (slot, &[i, j]) in EDGES.iter().enumerate() {
        let gi = grad_bary[i];
        let gj = grad_bary[j];
        let (li, lj) = (bary[i], bary[j]);
        grads[4 + slot] = [
            4.0 * (lj * gi[0] + li * gj[0]),
            4.0 * (lj * gi[1] + li * gj[1]),
            4.0 * (lj * gi[2] + li * gj[2]),
        ];
    }
    grads
}

/// Physical point with barycentric coordinates `bary` on the tetrahedron
/// with vertices `points`: `sum_i Li * points[i]`.
fn barycentric_point(bary: [f64; 4], points: &[[f64; 3]; 4]) -> [f64; 3] {
    let mut point = [0.0; 3];
    for (&l, &vertex) in bary.iter().zip(points.iter()) {
        point[0] += l * vertex[0];
        point[1] += l * vertex[1];
        point[2] += l * vertex[2];
    }
    point
}

/// Lift a P1 mesh to a P2 mesh by inserting one midpoint node on every
/// distinct element edge.
///
/// Node order is deterministic: the original vertices come first, in
/// their original order, and edge midpoints are appended in
/// first-encounter order, scanning elements in mesh order and, within
/// each element, the edges in the fixed [`EDGES`] order. Edge midpoints
/// shared by several elements are created once, deduplicated through a
/// map keyed by the sorted endpoint pair. Each lifted element stores
/// its four vertices followed by its six edge-midpoint nodes in the
/// same [`EDGES`] order.
///
/// # Panics
///
/// Panics if an element references a node outside the mesh.
#[must_use]
pub fn lift_to_p2(mesh: &TetMesh) -> P2Mesh {
    let mut nodes: Vec<[f64; 3]> = mesh.nodes.clone();
    let mut edge_nodes: HashMap<(usize, usize), usize> = HashMap::new();
    let mut elems: Vec<[usize; 10]> = Vec::with_capacity(mesh.elems.len());
    for &elem in &mesh.elems {
        assert!(
            elem.iter().all(|&node| node < mesh.nodes.len()),
            "element node index out of range for the mesh node count"
        );
        let mut p2_elem = [0_usize; 10];
        p2_elem[..4].copy_from_slice(&elem);
        for (slot, &[a, b]) in EDGES.iter().enumerate() {
            let (u, v) = if elem[a] <= elem[b] {
                (elem[a], elem[b])
            } else {
                (elem[b], elem[a])
            };
            let node = match edge_nodes.get(&(u, v)) {
                Some(&node) => node,
                None => {
                    let pu = mesh.nodes[u];
                    let pv = mesh.nodes[v];
                    nodes.push([
                        0.5 * (pu[0] + pv[0]),
                        0.5 * (pu[1] + pv[1]),
                        0.5 * (pu[2] + pv[2]),
                    ]);
                    let node = nodes.len() - 1;
                    edge_nodes.insert((u, v), node);
                    node
                }
            };
            p2_elem[4 + slot] = node;
        }
        elems.push(p2_elem);
    }
    P2Mesh { nodes, elems }
}

/// CSR sparse matrix assembled from `(row, column, value)` entries:
/// entries are sorted by `(row, column)` and duplicate coordinates are
/// summed, exactly as in the fem.rs assembly.
struct CsrMatrix {
    row_ptr: Vec<usize>,
    cols: Vec<usize>,
    vals: Vec<f64>,
}

impl CsrMatrix {
    fn build(n: usize, mut entries: Vec<(usize, usize, f64)>) -> Self {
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
        Self {
            row_ptr,
            cols,
            vals,
        }
    }

    fn matvec(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; x.len()];
        for (row, y_row) in y.iter_mut().enumerate() {
            let mut sum = 0.0;
            for k in self.row_ptr[row]..self.row_ptr[row + 1] {
                sum += self.vals[k] * x[self.cols[k]];
            }
            *y_row = sum;
        }
        y
    }
}

fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn conjugate_gradient(
    matrix: &CsrMatrix,
    inv_diag: &[f64],
    rhs: &[f64],
) -> Result<Vec<f64>, FemP2Error> {
    let n = rhs.len();
    let rhs_norm = dot_slice(rhs, rhs).sqrt();
    if rhs_norm == 0.0 {
        return Ok(vec![0.0; n]);
    }
    if !rhs_norm.is_finite() {
        return Err(FemP2Error::NonConverged);
    }
    let mut x = vec![0.0; n];
    let mut r = rhs.to_vec();
    let mut z: Vec<f64> = r.iter().zip(inv_diag).map(|(&ri, &mi)| ri * mi).collect();
    let mut p = z.clone();
    let mut rz = dot_slice(&r, &z);
    if !rz.is_finite() || rz <= 0.0 {
        return Err(FemP2Error::NonConverged);
    }
    let max_iter = 10 * n;
    for _ in 0..max_iter {
        let ap = matrix.matvec(&p);
        let pap = dot_slice(&p, &ap);
        if !pap.is_finite() || pap <= 0.0 {
            return Err(FemP2Error::NonConverged);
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
            return Err(FemP2Error::NonConverged);
        }
        let beta = rz_new / rz;
        for (pi, &zi) in p.iter_mut().zip(&z) {
            *pi = zi + beta * *pi;
        }
        rz = rz_new;
    }
    Err(FemP2Error::NonConverged)
}

/// Solve `-div(k grad u) = f` with P2 elements and Dirichlet elimination.
///
/// The P1 `mesh` is lifted internally with [`lift_to_p2`]; both
/// `conductivity` and `source` are sampled at the four quadrature
/// points of every element (see the module documentation), and
/// `dirichlet` is evaluated at every P2 node - vertices and edge
/// midpoints alike - returning `Some(value)` for a prescribed node or
/// `None` for a free node. The returned vector holds nodal values in
/// lifted-mesh node order (vertices first, then first-encounter edge
/// midpoints), together with the lifted mesh. Free nodes belonging to
/// no element are left at zero.
///
/// # Errors
///
/// - [`FemP2Error::InvalidInput`] if the mesh has no nodes or no
///   elements, if the conductivity is negative or non-finite at a
///   quadrature point, if the source is non-finite at a quadrature
///   point, or if a Dirichlet value is non-finite.
/// - [`FemP2Error::DimensionMismatch`] if an element references a node
///   index outside the mesh.
/// - [`FemP2Error::DegenerateElement`] if an element has zero or
///   negative signed volume.
/// - [`FemP2Error::NonConverged`] if a free diagonal is not positive
///   or Jacobi-preconditioned conjugate gradients (tolerance `1e-12`
///   relative, at most `10 * n_free` iterations) does not converge.
pub fn solve_poisson_p2(
    mesh: &TetMesh,
    conductivity: impl Fn([f64; 3]) -> f64,
    source: impl Fn([f64; 3]) -> f64,
    dirichlet: impl Fn([f64; 3]) -> Option<f64>,
) -> Result<(Vec<f64>, P2Mesh), FemP2Error> {
    if mesh.nodes.is_empty() || mesh.elems.is_empty() {
        return Err(FemP2Error::InvalidInput(
            "mesh has no nodes or no elements".into(),
        ));
    }
    if mesh
        .elems
        .iter()
        .any(|elem| elem.iter().any(|&node| node >= mesh.nodes.len()))
    {
        return Err(FemP2Error::DimensionMismatch);
    }
    let p2_mesh = lift_to_p2(mesh);
    let n_nodes = p2_mesh.nodes.len();
    let mut dirichlet_values: Vec<Option<f64>> = Vec::with_capacity(n_nodes);
    for (node, &p) in p2_mesh.nodes.iter().enumerate() {
        let value = dirichlet(p);
        if let Some(value) = value
            && !value.is_finite()
        {
            return Err(FemP2Error::InvalidInput(format!(
                "dirichlet value at node {node} must be finite, got {value}"
            )));
        }
        dirichlet_values.push(value);
    }
    let mut connected = vec![false; n_nodes];
    let mut rhs = vec![0.0; n_nodes];
    let mut entries: Vec<(usize, usize, f64)> = Vec::with_capacity(p2_mesh.elems.len() * 100);
    for (elem, p2_elem) in mesh.elems.iter().zip(p2_mesh.elems.iter()) {
        let points = elem.map(|node| mesh.nodes[node]);
        let (grad_bary, volume) =
            barycentric_gradients(points).ok_or(FemP2Error::DegenerateElement)?;
        for &node in p2_elem {
            connected[node] = true;
        }
        for &bary in &QUAD_BARY {
            let x_q = barycentric_point(bary, &points);
            let k_q = conductivity(x_q);
            if !k_q.is_finite() || k_q < 0.0 {
                return Err(FemP2Error::InvalidInput(format!(
                    "conductivity must be finite and nonnegative, got {k_q} at quadrature point {x_q:?}"
                )));
            }
            let f_q = source(x_q);
            if !f_q.is_finite() {
                return Err(FemP2Error::InvalidInput(format!(
                    "source must be finite, got {f_q} at quadrature point {x_q:?}"
                )));
            }
            let weight_volume = volume * QUAD_WEIGHT;
            let shape = shape_values(bary);
            let grads = shape_gradients_at(bary, &grad_bary);
            for (a, &node_a) in p2_elem.iter().enumerate() {
                rhs[node_a] += weight_volume * f_q * shape[a];
                for (b, &node_b) in p2_elem.iter().enumerate() {
                    let entry = weight_volume * k_q * dot(grads[a], grads[b]);
                    entries.push((node_a, node_b, entry));
                }
            }
        }
    }
    let matrix = CsrMatrix::build(n_nodes, entries);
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
        return Ok((solution, p2_mesh));
    }
    let mut free_entries: Vec<(usize, usize, f64)> = Vec::new();
    let mut free_rhs = vec![0.0; n_free];
    for (node, &maybe_free) in free_index.iter().enumerate() {
        if let Some(free_row) = maybe_free {
            free_rhs[free_row] = rhs[node];
            for k in matrix.row_ptr[node]..matrix.row_ptr[node + 1] {
                let col_node = matrix.cols[k];
                match free_index[col_node] {
                    Some(free_col) => free_entries.push((free_row, free_col, matrix.vals[k])),
                    None => {
                        free_rhs[free_row] -= matrix.vals[k] * solution[col_node];
                    }
                }
            }
        }
    }
    let free_matrix = CsrMatrix::build(n_free, free_entries);
    let mut inv_diag = vec![0.0; n_free];
    for (free_row, inv) in inv_diag.iter_mut().enumerate() {
        let mut diagonal = 0.0;
        for k in free_matrix.row_ptr[free_row]..free_matrix.row_ptr[free_row + 1] {
            if free_matrix.cols[k] == free_row {
                diagonal = free_matrix.vals[k];
            }
        }
        if !diagonal.is_finite() || diagonal <= 0.0 {
            return Err(FemP2Error::NonConverged);
        }
        *inv = 1.0 / diagonal;
    }
    let free_solution = conjugate_gradient(&free_matrix, &inv_diag, &free_rhs)?;
    for (node, &maybe_free) in free_index.iter().enumerate() {
        if let Some(free_row) = maybe_free {
            solution[node] = free_solution[free_row];
        }
    }
    Ok((solution, p2_mesh))
}

/// Volume-normalized L2 error of a P2 nodal solution against an exact
/// function.
///
/// Each element integrates `(u_h - exact)^2` with the same four-point
/// rule used for assembly, evaluating `u_h` from the P2 shape functions
/// at the quadrature points; the result is
/// `sqrt(integral / total_volume)`. Elements of non-positive volume
/// contribute nothing, and a mesh whose total volume is zero returns
/// `0.0`. The mesh is expected to use the local ordering documented at
/// the module level (as produced by [`lift_to_p2`]).
///
/// # Panics
///
/// Panics if `nodal` has a different length than the mesh node count, or
/// if an element references a node outside the mesh.
#[must_use]
pub fn l2_error_p2(mesh: &P2Mesh, nodal: &[f64], exact: impl Fn([f64; 3]) -> f64) -> f64 {
    assert_eq!(
        nodal.len(),
        mesh.nodes.len(),
        "nodal solution length must match mesh node count"
    );
    let mut integral = 0.0;
    let mut total_volume = 0.0;
    for &elem in &mesh.elems {
        assert!(
            elem.iter().all(|&node| node < mesh.nodes.len()),
            "element node index out of range for the mesh node count"
        );
        let points = [
            mesh.nodes[elem[0]],
            mesh.nodes[elem[1]],
            mesh.nodes[elem[2]],
            mesh.nodes[elem[3]],
        ];
        let determinant = signed_determinant(points);
        if !determinant.is_finite() || determinant <= 0.0 {
            continue;
        }
        let volume = determinant / 6.0;
        total_volume += volume;
        for &bary in &QUAD_BARY {
            let shape = shape_values(bary);
            let x_q = barycentric_point(bary, &points);
            let mut u_h = 0.0;
            for (a, &node) in elem.iter().enumerate() {
                u_h += shape[a] * nodal[node];
            }
            let difference = u_h - exact(x_q);
            integral += volume * QUAD_WEIGHT * difference * difference;
        }
    }
    if total_volume == 0.0 || !total_volume.is_finite() {
        return 0.0;
    }
    (integral / total_volume).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fem::{solve_poisson, unit_cube_tet_mesh};
    use std::collections::HashSet;
    use std::f64::consts::PI;

    fn exact_solution(p: [f64; 3]) -> f64 {
        (PI * p[0]).sin() * (PI * p[1]).sin() * (PI * p[2]).sin()
    }

    fn manufactured_source(p: [f64; 3]) -> f64 {
        3.0 * PI * PI * exact_solution(p)
    }

    /// P1 nodal values in the P2 representation of the same mesh: vertex
    /// values copied, edge-midpoint values averaged from their endpoints.
    /// A piecewise-linear function is reproduced exactly by its P2
    /// interpolant at vertices and midpoints, so `l2_error_p2` then
    /// measures the P1 solution with the same quadrature integral used
    /// for the P2 solution.
    fn p1_nodal_in_p2_representation(
        mesh: &TetMesh,
        p2_mesh: &P2Mesh,
        nodal_p1: &[f64],
    ) -> Vec<f64> {
        assert_eq!(nodal_p1.len(), mesh.nodes.len());
        let mut lifted = vec![0.0; p2_mesh.nodes.len()];
        lifted[..mesh.nodes.len()].copy_from_slice(nodal_p1);
        for elem in &p2_mesh.elems {
            for (slot, &[a, b]) in EDGES.iter().enumerate() {
                lifted[elem[4 + slot]] = 0.5 * (nodal_p1[elem[a]] + nodal_p1[elem[b]]);
            }
        }
        lifted
    }

    fn on_unit_cube_boundary(p: [f64; 3]) -> bool {
        const EPS: f64 = 1e-9;
        p.iter().any(|&c| c <= EPS || c >= 1.0 - EPS)
    }

    fn reference_tet() -> TetMesh {
        TetMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            elems: vec![[0, 1, 2, 3]],
        }
    }

    #[test]
    fn quadrature_is_exact_for_degrees_up_to_two() {
        let mesh = reference_tet();
        let points = [mesh.nodes[0], mesh.nodes[1], mesh.nodes[2], mesh.nodes[3]];
        let volume = signed_determinant(points) / 6.0;
        assert!((volume - 1.0 / 6.0).abs() < 1e-15);
        let factorial = |n: u32| -> f64 { (1..=n).fold(1.0_f64, |acc, k| acc * k as f64) };
        for a in 0..=2_u32 {
            for b in 0..=(2 - a) {
                for c in 0..=(2 - a - b) {
                    let monomial = |p: [f64; 3]| -> f64 {
                        p[0].powi(a as i32) * p[1].powi(b as i32) * p[2].powi(c as i32)
                    };
                    let quadrature: f64 = QUAD_BARY
                        .iter()
                        .map(|&bary| {
                            volume * QUAD_WEIGHT * monomial(barycentric_point(bary, &points))
                        })
                        .sum();
                    let analytic =
                        factorial(a) * factorial(b) * factorial(c) / factorial(a + b + c + 3);
                    assert!(
                        (quadrature - analytic).abs() < 1e-12,
                        "monomial x^{a} y^{b} z^{c}: quadrature {quadrature} vs analytic {analytic}"
                    );
                }
            }
        }
        // The x^2 case singled out: analytic integral over this tet is 1/60.
        let x_squared: f64 = QUAD_BARY
            .iter()
            .map(|&bary| {
                let p = barycentric_point(bary, &points);
                volume * QUAD_WEIGHT * p[0] * p[0]
            })
            .sum();
        assert!((x_squared - 1.0 / 60.0).abs() < 1e-12);
    }

    #[test]
    fn shape_functions_form_partition_of_unity() {
        for &bary in &QUAD_BARY {
            let values = shape_values(bary);
            let sum: f64 = values.iter().sum();
            assert!((sum - 1.0).abs() < 1e-12, "shape sum {sum} at {bary:?}");
        }
        // Vertex interpolation: Ni at vertex j is delta_ij.
        for vertex in 0..4 {
            let mut bary = [0.0; 4];
            bary[vertex] = 1.0;
            let values = shape_values(bary);
            for (node, &value) in values.iter().enumerate() {
                let expected = if node == vertex { 1.0 } else { 0.0 };
                assert!((value - expected).abs() < 1e-12);
            }
        }
        // Gradient rows sum to zero: constants are represented exactly.
        let mesh = reference_tet();
        let points = [mesh.nodes[0], mesh.nodes[1], mesh.nodes[2], mesh.nodes[3]];
        let (grad_bary, _) = barycentric_gradients(points).expect("reference tet is valid");
        for &bary in &QUAD_BARY {
            let grads = shape_gradients_at(bary, &grad_bary);
            for axis in 0..3 {
                let sum: f64 = grads.iter().map(|g| g[axis]).sum();
                assert!(sum.abs() < 1e-12, "gradient sum {sum} on axis {axis}");
            }
        }
    }

    #[test]
    fn lift_single_tet_gives_ten_nodes_in_documented_order() {
        let mesh = reference_tet();
        let p2 = lift_to_p2(&mesh);
        assert_eq!(p2.nodes.len(), 10);
        assert_eq!(p2.elems.len(), 1);
        assert_eq!(&p2.nodes[..4], &mesh.nodes[..]);
        assert_eq!(&p2.elems[0][..4], &[0, 1, 2, 3]);
        assert_eq!(&p2.elems[0][4..], &[4, 5, 6, 7, 8, 9]);
        for (slot, &[a, b]) in EDGES.iter().enumerate() {
            let node = p2.elems[0][4 + slot];
            let pa = mesh.nodes[mesh.elems[0][a]];
            let pb = mesh.nodes[mesh.elems[0][b]];
            let mid = [
                0.5 * (pa[0] + pb[0]),
                0.5 * (pa[1] + pb[1]),
                0.5 * (pa[2] + pb[2]),
            ];
            assert_eq!(p2.nodes[node], mid, "edge {slot} midpoint");
        }
    }

    #[test]
    fn lift_two_tets_sharing_a_face_deduplicates_midpoints() {
        // Two tets on the shared face (0, 1, 2) with apexes 3 and 4:
        // 5 distinct vertices and 9 distinct edges (6 per tet minus the
        // 3 shared face edges), hence 5 + 9 = 14 lifted nodes.
        let mesh = TetMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
            ],
            elems: vec![[0, 1, 2, 3], [0, 1, 2, 4]],
        };
        let mut expected_edges: HashSet<(usize, usize)> = HashSet::new();
        for elem in &mesh.elems {
            for &[a, b] in &EDGES {
                let (u, v) = (elem[a], elem[b]);
                expected_edges.insert((u.min(v), u.max(v)));
            }
        }
        assert_eq!(expected_edges.len(), 9);
        let p2 = lift_to_p2(&mesh);
        assert_eq!(p2.nodes.len(), mesh.nodes.len() + expected_edges.len());
        assert_eq!(p2.nodes.len(), 14);
        assert_eq!(&p2.nodes[..mesh.nodes.len()], &mesh.nodes[..]);
        // Shared face edges must reference the same midpoint node in both
        // elements: local edges (0,1), (1,2), (2,0) are slots 0, 1, 2.
        for slot in 0..3 {
            assert_eq!(p2.elems[0][4 + slot], p2.elems[1][4 + slot]);
        }
        // No duplicate coordinates anywhere in the lifted node list.
        let mut seen: HashSet<[u64; 3]> = HashSet::new();
        for &p in &p2.nodes {
            let key = p.map(f64::to_bits);
            assert!(seen.insert(key), "duplicate lifted coordinate {p:?}");
        }
        // Every midpoint is the average of its edge endpoints.
        let mut checked: HashSet<usize> = HashSet::new();
        for elem in &p2.elems {
            for (slot, &[a, b]) in EDGES.iter().enumerate() {
                let mid_node = elem[4 + slot];
                if !checked.insert(mid_node) {
                    continue;
                }
                let pa = p2.nodes[elem[a]];
                let pb = p2.nodes[elem[b]];
                let mid = [
                    0.5 * (pa[0] + pb[0]),
                    0.5 * (pa[1] + pb[1]),
                    0.5 * (pa[2] + pb[2]),
                ];
                assert_eq!(p2.nodes[mid_node], mid);
            }
        }
    }

    #[test]
    fn manufactured_solution_converges_at_p2_rate_and_beats_p1() {
        let error_p2 = |n: usize| -> f64 {
            let mesh = unit_cube_tet_mesh(n);
            let (nodal, p2_mesh) = solve_poisson_p2(
                &mesh,
                |_| 1.0,
                manufactured_source,
                |p| on_unit_cube_boundary(p).then(|| exact_solution(p)),
            )
            .expect("manufactured P2 solve must converge");
            l2_error_p2(&p2_mesh, &nodal, exact_solution)
        };
        let err2 = error_p2(2);
        let err3 = error_p2(3);
        let err4 = error_p2(4);
        eprintln!("P2 manufactured L2 errors: n=2 {err2:.6e}, n=3 {err3:.6e}, n=4 {err4:.6e}");
        assert!(
            err2 > err3 && err3 > err4,
            "P2 L2 errors must strictly decrease: {err2} {err3} {err4}"
        );
        assert!(
            err2 / err4 > 5.0,
            "expected ratio err2/err4 > 5.0 (third-order L2), got {} from {err2} and {err4}",
            err2 / err4
        );
        // Same n=4 mesh solved with the P1 solver from fem.rs. Its error
        // is measured with the same quadrature integral as the P2 error
        // (see `p1_nodal_in_p2_representation`), not with fem::l2_error:
        // that lumped nodal measure samples only the nodes, where the P1
        // solution is far more accurate than inside the elements, so
        // mixing the two measures would not compare like with like.
        let mesh4 = unit_cube_tet_mesh(4);
        let nodal_p1 = solve_poisson(
            &mesh4,
            |_| 1.0,
            manufactured_source,
            |p| on_unit_cube_boundary(p).then(|| exact_solution(p)),
        )
        .expect("manufactured P1 solve must converge");
        let p2_mesh4 = lift_to_p2(&mesh4);
        let lifted_p1 = p1_nodal_in_p2_representation(&mesh4, &p2_mesh4, &nodal_p1);
        let err4_p1 = l2_error_p2(&p2_mesh4, &lifted_p1, exact_solution);
        eprintln!("n=4 errors: P2 {err4:.6e}, P1 {err4_p1:.6e}");
        assert!(
            err4_p1 / err4 > 3.0,
            "expected P1/P2 error ratio > 3.0 at n=4, got {} from P1 {err4_p1} and P2 {err4}",
            err4_p1 / err4
        );
    }

    #[test]
    fn constant_boundary_value_is_preserved() {
        let mesh = unit_cube_tet_mesh(3);
        let (nodal, p2_mesh) = solve_poisson_p2(
            &mesh,
            |_| 1.0,
            |_| 0.0,
            |p| on_unit_cube_boundary(p).then_some(1.0),
        )
        .expect("constant problem must converge");
        assert_eq!(nodal.len(), p2_mesh.nodes.len());
        let mut max_deviation = 0.0_f64;
        for (node, &p) in p2_mesh.nodes.iter().enumerate() {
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
            solve_poisson_p2(&flat, |_| 1.0, |_| 0.0, |_| None),
            Err(FemP2Error::DegenerateElement)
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
            solve_poisson_p2(&inverted, |_| 1.0, |_| 0.0, |_| None),
            Err(FemP2Error::DegenerateElement)
        );
    }

    #[test]
    fn empty_and_out_of_range_meshes_are_rejected() {
        let empty = TetMesh::default();
        assert_eq!(
            solve_poisson_p2(&empty, |_| 1.0, |_| 0.0, |_| None),
            Err(FemP2Error::InvalidInput(
                "mesh has no nodes or no elements".into()
            ))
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
            solve_poisson_p2(&out_of_range, |_| 1.0, |_| 0.0, |_| None),
            Err(FemP2Error::DimensionMismatch)
        );
    }

    #[test]
    fn a_quadratic_field_is_exact_on_a_crooked_mesh() {
        // Each node is pushed off its place, so no element is a copy of
        // another and no error can cancel between them.
        let mut mesh = unit_cube_tet_mesh(3);
        for (index, node) in mesh.nodes.iter_mut().enumerate() {
            for (axis, x) in node.iter_mut().enumerate() {
                *x += 0.04 * ((7 * index + 3 * axis) as f64).sin();
            }
        }
        let exact = |p: [f64; 3]| {
            1.0 + p[0] - 2.0 * p[1] + 3.0 * p[0] * p[0] - p[1] * p[2] + 0.5 * p[2] * p[2]
        };
        // -div(2 grad u) = -2 (6 + 1)
        let count = mesh.nodes.len();
        let outer = |index: usize| {
            let (i, j, k) = (index % 4, index / 4 % 4, index / 16);
            [i, j, k].iter().any(|&n| n == 0 || n == 3)
        };
        let inner: Vec<[f64; 3]> = (0..count)
            .filter(|&index| !outer(index))
            .map(|index| mesh.nodes[index])
            .collect();
        let (solution, p2_mesh) = solve_poisson_p2(
            &mesh,
            |_| 2.0,
            |_| -14.0,
            |p| (!inner.contains(&p)).then(|| exact(p)),
        )
        .unwrap();
        for (&p, &u) in p2_mesh.nodes.iter().zip(&solution) {
            assert!((u - exact(p)).abs() < 1e-10, "{p:?}: {u} {}", exact(p));
        }
    }
}

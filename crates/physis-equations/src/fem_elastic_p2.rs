//! Weak-form P2 (10-node quadratic tetrahedral) finite elements for
//! vector linear elasticity: the quadratic counterpart of
//! crate::fem_elastic (P1 elasticity), built on the scalar P2 machinery
//! of crate::fem_p2.
//!
//! Solves '-div(sigma(u)) = f' with sigma = lambda * div(u) * I +
//! mu * (grad u + grad u^T) on a P1 TetMesh lifted to 10-node quadratic
//! elements, so the discrete displacement is piecewise quadratic and the
//! L2 error converges at third order on smooth problems.
//!
//! Assembly notes:
//! - The mesh is lifted with crate::fem_p2::lift_to_p2 and the returned
//!   mesh is the P2Mesh it produces (four vertices, then six edge
//!   midpoints in the fem_p2 EDGES order (0,1), (1,2), (2,0), (0,3),
//!   (1,3), (2,3)).
//! - Visibility note: fem_p2::lift_to_p2 and fem_p2::P2Mesh are pub and
//!   are reused directly, but fem_p2's shape-value / shape-gradient /
//!   barycentric-gradient helpers and its EDGES table are private, as is
//!   fem_elastic's constitutive matrix builder. Minimal copies of those
//!   pieces are therefore duplicated locally below (marked as such);
//!   fem_p2.rs and fem_elastic.rs are not edited.
//! - With barycentric coordinates L0..L4, vertex shape functions are
//!   Ni = Li (2 Li - 1) and edge shape functions are Nij = 4 Li Lj.
//!   Physical gradients follow by the chain rule from the constant
//!   barycentric gradients: dNi = (4 Li - 1) grad Li and
//!   dNij = 4 (Lj grad Li + Li grad Lj), exactly as in fem_p2.
//! - Element integrals use the four-point degree-2 tetrahedral rule of
//!   fem_p2 with barycentric points given by the permutations of
//!   (alpha, beta, beta, beta), alpha = 0.5854101966249685 and
//!   beta = 0.1381966011250105, each carrying weight 1/4 of the element
//!   volume. P2 gradients are linear, so their products are quadratic and
//!   this rule integrates the constant-coefficient stiffness integrand
//!   exactly; the load samples the body force at the quadrature points.
//! - Stiffness: Ke = sum_q V w_q B_q^T C B_q is 30x30 per element, with
//!   B the 6x30 strain-displacement matrix built from the P2 shape
//!   gradients at each quadrature point and C the isotropic Voigt matrix
//!   for the strain ordering [exx, eyy, ezz, gamma_xy, gamma_yz,
//!   gamma_zx] (engineering shear strains), matching fem_elastic.rs
//!   exactly. Columns are ordered by local node, then component.
//! - Dirichlet conditions are applied by elimination per component on
//!   all P2 nodes, vertices and edge midpoints alike: the dirichlet
//!   callback prescribes all three components at a node (Some) or leaves
//!   the node free (None). At least one Dirichlet node is required; with
//!   none, the pure-Neumann stiffness matrix is singular (rigid-body
//!   modes), so an InvalidInput error is returned, as in fem_elastic.
//! - The SPD free system is assembled into CSR storage (sorted, merged
//!   entries) and solved with Jacobi-preconditioned conjugate gradients
//!   (relative tolerance 1e-12, at most 10 * n_free iterations), the
//!   pattern used by fem_p2 and fem_elastic. No sparse-algebra crate is
//!   depended on, so the CSR assembly and PCG are local.

use crate::fem::TetMesh;
use crate::fem_elastic::{ElasticityParams, FemElasticError};
use crate::fem_p2::{P2Mesh, lift_to_p2};
use std::fmt;

const CG_TOLERANCE: f64 = 1e-12;
const QUAD_WEIGHT: f64 = 0.25;
const QUAD_ALPHA: f64 = 0.5854101966249685;
const QUAD_BETA: f64 = 0.1381966011250105;

/// Four-point quadrature points in barycentric coordinates: the
/// permutations of (alpha, beta, beta, beta), each with weight 1/4
/// (same constants as fem_p2).
const QUAD_BARY: [[f64; 4]; 4] = [
    [QUAD_ALPHA, QUAD_BETA, QUAD_BETA, QUAD_BETA],
    [QUAD_BETA, QUAD_ALPHA, QUAD_BETA, QUAD_BETA],
    [QUAD_BETA, QUAD_BETA, QUAD_ALPHA, QUAD_BETA],
    [QUAD_BETA, QUAD_BETA, QUAD_BETA, QUAD_ALPHA],
];

/// Local edge ordering for nodes 4..10 of a P2 element (duplicate of the
/// private table in fem_p2, kept in the same order).
const EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]];

/// Failure to assemble or solve the discrete P2 elasticity problem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FemElasticP2Error {
    /// Invalid Lame parameters (see ElasticityParams::validate), an
    /// empty mesh, a non-finite body-force or Dirichlet value, or a
    /// problem with no Dirichlet node at all (pure Neumann, hence
    /// singular stiffness matrix). The payload describes the cause.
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

impl fmt::Display for FemElasticP2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FemElasticP2Error::InvalidInput(message) => write!(f, "invalid input: {message}"),
            FemElasticP2Error::DegenerateElement => {
                f.write_str("degenerate tetrahedral element (non-positive volume)")
            }
            FemElasticP2Error::NonConverged => {
                f.write_str("conjugate-gradient solve did not converge to tolerance")
            }
            FemElasticP2Error::DimensionMismatch => {
                f.write_str("element node index out of range for the mesh node count")
            }
        }
    }
}

impl std::error::Error for FemElasticP2Error {}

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

/// Duplicate of fem_p2's private barycentric-gradient computation (the
/// P1 shape gradients via the cofactor matrix of the affine tet map).
/// Returns None when the signed determinant is not positive.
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

/// Duplicate of fem_p2's private P2 shape-function values.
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

/// Duplicate of fem_p2's private P2 shape-gradient computation.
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

fn barycentric_point(bary: [f64; 4], points: &[[f64; 3]; 4]) -> [f64; 3] {
    let mut point = [0.0; 3];
    for (&l, &vertex) in bary.iter().zip(points.iter()) {
        point[0] += l * vertex[0];
        point[1] += l * vertex[1];
        point[2] += l * vertex[2];
    }
    point
}

/// Isotropic constitutive matrix C in Voigt notation for the strain
/// vector [exx, eyy, ezz, gamma_xy, gamma_yz, gamma_zx]. Duplicate of
/// the private builder in fem_elastic, with its conventions exactly.
fn constitutive(params: &ElasticityParams) -> [[f64; 6]; 6] {
    let (l, m) = (params.lambda, params.mu);
    [
        [l + 2.0 * m, l, l, 0.0, 0.0, 0.0],
        [l, l + 2.0 * m, l, 0.0, 0.0, 0.0],
        [l, l, l + 2.0 * m, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, m, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, m, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, m],
    ]
}

/// Strain-displacement matrix B (6x30) from the ten P2 shape gradients.
/// Rows are [d_x u_x, d_y u_y, d_z u_z, d_y u_x + d_x u_y,
/// d_z u_y + d_y u_z, d_x u_z + d_z u_x]; columns are ordered by local
/// node, then component, matching the global ordering 3 * node +
/// component and the row conventions of fem_elastic's B.
fn strain_displacement(grads: &[[f64; 3]; 10]) -> [[f64; 30]; 6] {
    let mut b = [[0.0; 30]; 6];
    for (local, &[gx, gy, gz]) in grads.iter().enumerate() {
        let col = 3 * local;
        b[0][col] = gx;
        b[1][col + 1] = gy;
        b[2][col + 2] = gz;
        b[3][col] = gy;
        b[3][col + 1] = gx;
        b[4][col + 1] = gz;
        b[4][col + 2] = gy;
        b[5][col] = gz;
        b[5][col + 2] = gx;
    }
    b
}

/// CSR sparse matrix from (row, column, value) entries: sorted by
/// (row, column) with duplicates summed, as in fem_p2 / fem_elastic.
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
        Self {
            row_ptr,
            cols: merged.iter().map(|&(_, col, _)| col).collect(),
            vals: merged.iter().map(|&(_, _, value)| value).collect(),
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
) -> Result<Vec<f64>, FemElasticP2Error> {
    let n = rhs.len();
    let rhs_norm = dot_slice(rhs, rhs).sqrt();
    if rhs_norm == 0.0 {
        return Ok(vec![0.0; n]);
    }
    if !rhs_norm.is_finite() {
        return Err(FemElasticP2Error::NonConverged);
    }
    let mut x = vec![0.0; n];
    let mut r = rhs.to_vec();
    let mut z: Vec<f64> = r.iter().zip(inv_diag).map(|(&ri, &mi)| ri * mi).collect();
    let mut p = z.clone();
    let mut rz = dot_slice(&r, &z);
    if !rz.is_finite() || rz <= 0.0 {
        return Err(FemElasticP2Error::NonConverged);
    }
    let max_iter = 10 * n;
    for _ in 0..max_iter {
        let ap = matrix.matvec(&p);
        let pap = dot_slice(&p, &ap);
        if !pap.is_finite() || pap <= 0.0 {
            return Err(FemElasticP2Error::NonConverged);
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
            return Err(FemElasticP2Error::NonConverged);
        }
        let beta = rz_new / rz;
        for (pi, &zi) in p.iter_mut().zip(&z) {
            *pi = zi + beta * *pi;
        }
        rz = rz_new;
    }
    Err(FemElasticP2Error::NonConverged)
}

/// Solve static isotropic linear elasticity with P2 tetrahedral elements.
///
/// The P1 mesh is lifted internally with lift_to_p2; body_force is
/// sampled at the four quadrature points of every element (see the module
/// documentation) and dirichlet is evaluated at every P2 node - vertices
/// and edge midpoints alike - returning Some(value) to prescribe all
/// three displacement components there or None for a free node. The
/// returned vector holds nodal displacements in lifted-mesh node order,
/// together with the lifted mesh. Free nodes belonging to no element are
/// left at zero.
///
/// # Errors
///
/// - FemElasticP2Error::InvalidInput if params fails
///   ElasticityParams::validate, the mesh has no nodes or no elements, a
///   body-force or Dirichlet value is non-finite, or there is no
///   Dirichlet node at all (pure Neumann: singular stiffness matrix with
///   rigid-body null modes).
/// - FemElasticP2Error::DimensionMismatch if an element references a
///   node index outside the mesh.
/// - FemElasticP2Error::DegenerateElement if an element has zero or
///   negative signed volume.
/// - FemElasticP2Error::NonConverged if a free diagonal is not positive
///   or Jacobi-preconditioned conjugate gradients (tolerance 1e-12
///   relative, at most 10 * n_free iterations) does not converge.
pub fn solve_elasticity_p2(
    mesh: &TetMesh,
    params: &ElasticityParams,
    body_force: impl Fn([f64; 3]) -> [f64; 3],
    dirichlet: impl Fn([f64; 3]) -> Option<[f64; 3]>,
) -> Result<(Vec<[f64; 3]>, P2Mesh), FemElasticP2Error> {
    if let Err(FemElasticError::InvalidInput(message)) = params.validate() {
        return Err(FemElasticP2Error::InvalidInput(message));
    }
    if mesh.nodes.is_empty() || mesh.elems.is_empty() {
        return Err(FemElasticP2Error::InvalidInput(
            "mesh has no nodes or no elements".to_string(),
        ));
    }
    if mesh
        .elems
        .iter()
        .any(|elem| elem.iter().any(|&node| node >= mesh.nodes.len()))
    {
        return Err(FemElasticP2Error::DimensionMismatch);
    }
    let p2_mesh = lift_to_p2(mesh);
    let n_nodes = p2_mesh.nodes.len();
    let n_dof = 3 * n_nodes;
    let mut dirichlet_values: Vec<Option<[f64; 3]>> = Vec::with_capacity(n_nodes);
    for (node, &p) in p2_mesh.nodes.iter().enumerate() {
        let value = dirichlet(p);
        if let Some(components) = value
            && components.iter().any(|component| !component.is_finite())
        {
            return Err(FemElasticP2Error::InvalidInput(format!(
                "dirichlet value at node {node} must be finite, got {components:?}"
            )));
        }
        dirichlet_values.push(value);
    }
    let constitutive = constitutive(params);
    let mut connected = vec![false; n_nodes];
    let mut rhs = vec![0.0; n_dof];
    let mut entries: Vec<(usize, usize, f64)> = Vec::with_capacity(p2_mesh.elems.len() * 900);
    for (elem, p2_elem) in mesh.elems.iter().zip(p2_mesh.elems.iter()) {
        let points = elem.map(|node| mesh.nodes[node]);
        let (grad_bary, volume) =
            barycentric_gradients(points).ok_or(FemElasticP2Error::DegenerateElement)?;
        for &node in p2_elem {
            connected[node] = true;
        }
        let mut ke = [[0.0; 30]; 30];
        for &bary in &QUAD_BARY {
            let x_q = barycentric_point(bary, &points);
            let f_q = body_force(x_q);
            if f_q.iter().any(|value| !value.is_finite()) {
                return Err(FemElasticP2Error::InvalidInput(format!(
                    "body force must be finite, got {f_q:?} at quadrature point {x_q:?}"
                )));
            }
            let weight_volume = volume * QUAD_WEIGHT;
            let shape = shape_values(bary);
            let grads = shape_gradients_at(bary, &grad_bary);
            let b = strain_displacement(&grads);
            // CB = C * B (6x30); Ke += V w B^T CB (30x30).
            let mut cb = [[0.0; 30]; 6];
            for row in 0..6 {
                for col in 0..30 {
                    cb[row][col] = (0..6).map(|k| constitutive[row][k] * b[k][col]).sum();
                }
            }
            for i in 0..30 {
                for j in 0..30 {
                    ke[i][j] += weight_volume * (0..6).map(|k| b[k][i] * cb[k][j]).sum::<f64>();
                }
            }
            for (a, &node_a) in p2_elem.iter().enumerate() {
                for component in 0..3 {
                    rhs[3 * node_a + component] += weight_volume * shape[a] * f_q[component];
                }
            }
        }
        let dofs: [usize; 30] = std::array::from_fn(|k| 3 * p2_elem[k / 3] + k % 3);
        for (i, &dof_i) in dofs.iter().enumerate() {
            for (j, &dof_j) in dofs.iter().enumerate() {
                entries.push((dof_i, dof_j, ke[i][j]));
            }
        }
    }
    if dirichlet_values.iter().all(Option::is_none) {
        return Err(FemElasticP2Error::InvalidInput(
            "at least one Dirichlet node is required: with none the problem is pure Neumann and the stiffness matrix is singular (rigid-body modes)"
                .to_string(),
        ));
    }
    let matrix = CsrMatrix::build(n_dof, entries);
    let mut solution = vec![0.0; n_dof];
    for (node, value) in dirichlet_values.iter().enumerate() {
        if let Some([vx, vy, vz]) = value {
            solution[3 * node] = *vx;
            solution[3 * node + 1] = *vy;
            solution[3 * node + 2] = *vz;
        }
    }
    let mut free_index: Vec<Option<usize>> = vec![None; n_dof];
    let mut n_free = 0_usize;
    for node in 0..n_nodes {
        if dirichlet_values[node].is_none() && connected[node] {
            for component in 0..3 {
                free_index[3 * node + component] = Some(n_free);
                n_free += 1;
            }
        }
    }
    if n_free == 0 {
        return Ok((
            solution
                .chunks_exact(3)
                .map(|chunk| [chunk[0], chunk[1], chunk[2]])
                .collect(),
            p2_mesh,
        ));
    }
    let mut free_entries: Vec<(usize, usize, f64)> = Vec::new();
    let mut free_rhs = vec![0.0; n_free];
    for (dof, &maybe_free) in free_index.iter().enumerate() {
        if let Some(free_row) = maybe_free {
            free_rhs[free_row] = rhs[dof];
            for k in matrix.row_ptr[dof]..matrix.row_ptr[dof + 1] {
                let col_dof = matrix.cols[k];
                match free_index[col_dof] {
                    Some(free_col) => free_entries.push((free_row, free_col, matrix.vals[k])),
                    None => {
                        free_rhs[free_row] -= matrix.vals[k] * solution[col_dof];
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
            return Err(FemElasticP2Error::NonConverged);
        }
        *inv = 1.0 / diagonal;
    }
    let free_solution = conjugate_gradient(&free_matrix, &inv_diag, &free_rhs)?;
    for (dof, &maybe_free) in free_index.iter().enumerate() {
        if let Some(free_row) = maybe_free {
            solution[dof] = free_solution[free_row];
        }
    }
    Ok((
        solution
            .chunks_exact(3)
            .map(|chunk| [chunk[0], chunk[1], chunk[2]])
            .collect(),
        p2_mesh,
    ))
}

/// Elastic strain energy 0.5 * int eps(u) : C : eps(u) of a P2 nodal
/// displacement, integrated elementwise with the same four-point rule
/// used for assembly (the P2 strain is linear per element, so its
/// energy density is quadratic and the rule is exact). Degenerate
/// elements (non-positive volume from their four vertices) contribute
/// nothing. The parameters are assumed valid (see
/// ElasticityParams::validate); with invalid parameters the returned
/// value is not a physical energy. The mesh is expected to use the
/// local ordering produced by lift_to_p2.
///
/// # Panics
///
/// Panics if u has a different length than the mesh node count, or if an
/// element references a node outside the mesh.
#[must_use]
pub fn strain_energy_p2(mesh: &P2Mesh, params: &ElasticityParams, u: &[[f64; 3]]) -> f64 {
    assert_eq!(
        u.len(),
        mesh.nodes.len(),
        "displacement length must match mesh node count"
    );
    let constitutive = constitutive(params);
    let mut energy = 0.0;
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
        let Some((grad_bary, volume)) = barycentric_gradients(points) else {
            continue;
        };
        let mut u_elem = [0.0; 30];
        for (local, &node) in elem.iter().enumerate() {
            u_elem[3 * local] = u[node][0];
            u_elem[3 * local + 1] = u[node][1];
            u_elem[3 * local + 2] = u[node][2];
        }
        for &bary in &QUAD_BARY {
            let grads = shape_gradients_at(bary, &grad_bary);
            let b = strain_displacement(&grads);
            let mut eps = [0.0; 6];
            for (row, eps_value) in eps.iter_mut().enumerate() {
                *eps_value = b[row].iter().zip(&u_elem).map(|(&bij, &uj)| bij * uj).sum();
            }
            let mut density = 0.0;
            for (row, &eps_row) in eps.iter().enumerate() {
                let sigma_row: f64 = constitutive[row]
                    .iter()
                    .zip(&eps)
                    .map(|(&c, &e)| c * e)
                    .sum();
                density += eps_row * sigma_row;
            }
            energy += volume * QUAD_WEIGHT * 0.5 * density;
        }
    }
    energy
}

/// Volume-normalized L2 error of a P2 nodal displacement against an
/// exact displacement function, integrating |u_h - exact|^2 (squared
/// Euclidean norm per point) with the same four-point rule used for
/// assembly; the result is sqrt(integral / total_volume). Elements of
/// non-positive volume contribute nothing, and a mesh whose total
/// volume is zero returns 0.0. The mesh is expected to use the local
/// ordering produced by lift_to_p2.
///
/// # Panics
///
/// Panics if u has a different length than the mesh node count, or if an
/// element references a node outside the mesh.
#[must_use]
pub fn l2_error_p2(mesh: &P2Mesh, u: &[[f64; 3]], exact: impl Fn([f64; 3]) -> [f64; 3]) -> f64 {
    assert_eq!(
        u.len(),
        mesh.nodes.len(),
        "displacement length must match mesh node count"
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
            let exact_value = exact(x_q);
            let mut u_h = [0.0; 3];
            for (a, &node) in elem.iter().enumerate() {
                for component in 0..3 {
                    u_h[component] += shape[a] * u[node][component];
                }
            }
            let sq: f64 = (0..3).map(|c| (u_h[c] - exact_value[c]).powi(2)).sum();
            integral += volume * QUAD_WEIGHT * sq;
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
    use crate::fem::unit_cube_tet_mesh;
    use std::f64::consts::PI;

    // Manufactured displacement and body force copied from the tests in
    // fem_elastic.rs: u vanishes on every face of the unit cube, and
    // manufactured_body_force is f = -div sigma(u) for it.
    fn manufactured_displacement(p: [f64; 3]) -> [f64; 3] {
        let [x, y, z] = p;
        [
            (PI * x).sin() * (PI * y).sin() * (PI * z).sin(),
            0.5 * (PI * x).sin() * (PI * y).sin() * (2.0 * PI * z).sin(),
            0.25 * (2.0 * PI * x).sin() * (PI * y).sin() * (PI * z).sin(),
        ]
    }

    fn manufactured_body_force(p: [f64; 3], lambda: f64, mu: f64) -> [f64; 3] {
        let [x, y, z] = p;
        let (sx, sy, sz) = ((PI * x).sin(), (PI * y).sin(), (PI * z).sin());
        let (cx, cy, cz) = ((PI * x).cos(), (PI * y).cos(), (PI * z).cos());
        let (s2x, s2z) = ((2.0 * PI * x).sin(), (2.0 * PI * z).sin());
        let (c2x, c2z) = ((2.0 * PI * x).cos(), (2.0 * PI * z).cos());
        let u = manufactured_displacement(p);
        let pi2 = PI * PI;
        let grad_div = [
            -pi2 * u[0] + 0.5 * pi2 * cx * cy * s2z + 0.5 * pi2 * c2x * sy * cz,
            pi2 * cx * cy * sz - pi2 * u[1] + 0.25 * pi2 * s2x * cy * cz,
            pi2 * cx * sy * cz + pi2 * sx * cy * c2z - pi2 * u[2],
        ];
        let lap = [-3.0 * pi2 * u[0], -6.0 * pi2 * u[1], -6.0 * pi2 * u[2]];
        std::array::from_fn(|i| -((lambda + mu) * grad_div[i] + mu * lap[i]))
    }

    fn on_unit_cube_boundary(p: [f64; 3]) -> bool {
        const EPS: f64 = 1e-9;
        p.iter().any(|&c| c <= EPS || c >= 1.0 - EPS)
    }

    fn test_params() -> ElasticityParams {
        ElasticityParams {
            lambda: 2.0,
            mu: 1.0,
        }
    }

    fn solve_manufactured(n: usize) -> (Vec<[f64; 3]>, P2Mesh) {
        let params = test_params();
        let mesh = unit_cube_tet_mesh(n);
        solve_elasticity_p2(
            &mesh,
            &params,
            |p| manufactured_body_force(p, params.lambda, params.mu),
            |p| on_unit_cube_boundary(p).then(|| manufactured_displacement(p)),
        )
        .expect("manufactured P2 elasticity solve must converge")
    }

    /// P1 nodal values in the P2 representation of the same mesh: vertex
    /// values copied, edge-midpoint values averaged from their edge
    /// endpoints (exact for a piecewise-linear function). Measuring this
    /// with l2_error_p2 compares P1 and P2 with the same quadrature
    /// integral, unlike fem_elastic::l2_error whose lumped nodal measure
    /// samples only the nodes.
    fn p1_nodal_in_p2_representation(
        mesh: &TetMesh,
        p2_mesh: &P2Mesh,
        nodal_p1: &[[f64; 3]],
    ) -> Vec<[f64; 3]> {
        assert_eq!(nodal_p1.len(), mesh.nodes.len());
        let mut lifted = vec![[0.0; 3]; p2_mesh.nodes.len()];
        lifted[..mesh.nodes.len()].copy_from_slice(nodal_p1);
        for elem in &p2_mesh.elems {
            for (slot, &[a, b]) in EDGES.iter().enumerate() {
                let pa = nodal_p1[elem[a]];
                let pb = nodal_p1[elem[b]];
                lifted[elem[4 + slot]] = [
                    0.5 * (pa[0] + pb[0]),
                    0.5 * (pa[1] + pb[1]),
                    0.5 * (pa[2] + pb[2]),
                ];
            }
        }
        lifted
    }

    #[test]
    fn manufactured_solution_converges_at_p2_rate_and_beats_p1() {
        let params = test_params();
        let err2 = {
            let (nodal, p2_mesh) = solve_manufactured(2);
            l2_error_p2(&p2_mesh, &nodal, manufactured_displacement)
        };
        let err3 = {
            let (nodal, p2_mesh) = solve_manufactured(3);
            l2_error_p2(&p2_mesh, &nodal, manufactured_displacement)
        };
        let (nodal4, p2_mesh4) = solve_manufactured(4);
        let err4 = l2_error_p2(&p2_mesh4, &nodal4, manufactured_displacement);
        eprintln!("P2 elasticity L2 errors: n=2 {err2:.6e}, n=3 {err3:.6e}, n=4 {err4:.6e}");
        assert!(
            err2 > err3 && err3 > err4,
            "P2 L2 errors must strictly decrease: {err2} {err3} {err4}"
        );
        assert!(
            err2 / err4 > 6.0,
            "expected ratio err2/err4 > 6.0 (third-order L2, ~8), got {} from {err2} and {err4}",
            err2 / err4
        );
        // Same n=4 mesh solved with the P1 solver, measured with the
        // same P2 quadrature l2_error_p2 (see helper above).
        let mesh4 = unit_cube_tet_mesh(4);
        let nodal_p1 = crate::fem_elastic::solve_elasticity(
            &mesh4,
            &params,
            |p| manufactured_body_force(p, params.lambda, params.mu),
            |p| on_unit_cube_boundary(p).then(|| manufactured_displacement(p)),
        )
        .expect("manufactured P1 elasticity solve must converge");
        let lifted_p1 = p1_nodal_in_p2_representation(&mesh4, &p2_mesh4, &nodal_p1);
        let err4_p1 = l2_error_p2(&p2_mesh4, &lifted_p1, manufactured_displacement);
        eprintln!("n=4 errors: P2 {err4:.6e}, P1 {err4_p1:.6e}");
        assert!(
            err4_p1 / err4 > 3.0,
            "expected P1/P2 error ratio > 3.0 at n=4, got {} from P1 {err4_p1} and P2 {err4}",
            err4_p1 / err4
        );
    }

    #[test]
    fn rigid_translation_is_preserved() {
        let mesh = unit_cube_tet_mesh(4);
        let params = test_params();
        let constant = [0.3, -0.2, 0.7];
        let (nodal, _p2_mesh) = solve_elasticity_p2(
            &mesh,
            &params,
            |_| [0.0; 3],
            |p| on_unit_cube_boundary(p).then_some(constant),
        )
        .expect("rigid translation problem must converge");
        let mut max_deviation = 0.0_f64;
        for &value in &nodal {
            for component in 0..3 {
                max_deviation = max_deviation.max((value[component] - constant[component]).abs());
            }
        }
        assert!(
            max_deviation < 1e-9,
            "every node must stay at the constant within 1e-9, deviation {max_deviation}"
        );
    }

    #[test]
    fn rigid_rotation_is_preserved_exactly() {
        // u = omega x r has symmetric gradient zero (its gradient is the
        // skew matrix of omega), hence zero strain and zero stress: with
        // f = 0 and boundary data equal to the rotation field, the exact
        // discrete solution is the nodal rotation field itself (it is
        // linear in x, hence exactly representable by P2 elements).
        let mesh = unit_cube_tet_mesh(3);
        let params = test_params();
        let omega = [0.3, -0.5, 0.8];
        let rotation = |p: [f64; 3]| -> [f64; 3] {
            [
                omega[1] * p[2] - omega[2] * p[1],
                omega[2] * p[0] - omega[0] * p[2],
                omega[0] * p[1] - omega[1] * p[0],
            ]
        };
        let (nodal, p2_mesh) = solve_elasticity_p2(
            &mesh,
            &params,
            |_| [0.0; 3],
            |p| on_unit_cube_boundary(p).then(|| rotation(p)),
        )
        .expect("rigid rotation problem must converge");
        let mut max_deviation = 0.0_f64;
        for (node, &p) in p2_mesh.nodes.iter().enumerate() {
            let exact = rotation(p);
            for component in 0..3 {
                max_deviation =
                    max_deviation.max((nodal[node][component] - exact[component]).abs());
            }
        }
        assert!(
            max_deviation < 1e-9,
            "interior must match the rotation field within 1e-9, deviation {max_deviation}"
        );
    }

    #[test]
    fn strain_energy_positive_and_zero_for_rigid_translation() {
        let mesh = unit_cube_tet_mesh(3);
        let params = test_params();
        let p2_mesh = lift_to_p2(&mesh);
        let constant = [0.3, -0.2, 0.7];
        let rigid = vec![constant; p2_mesh.nodes.len()];
        let rigid_energy = strain_energy_p2(&p2_mesh, &params, &rigid);
        assert!(
            rigid_energy.abs() < 1e-12,
            "rigid translation must have zero strain energy, got {rigid_energy}"
        );
        let exact_nodal: Vec<[f64; 3]> = p2_mesh
            .nodes
            .iter()
            .map(|&p| manufactured_displacement(p))
            .collect();
        let energy = strain_energy_p2(&p2_mesh, &params, &exact_nodal);
        assert!(
            energy > 0.0,
            "nonzero deformation must have positive strain energy, got {energy}"
        );
    }

    #[test]
    fn no_dirichlet_node_is_rejected() {
        let mesh = unit_cube_tet_mesh(3);
        let params = test_params();
        let result = solve_elasticity_p2(&mesh, &params, |_| [0.0; 3], |_| None);
        assert!(
            matches!(result, Err(FemElasticP2Error::InvalidInput(_))),
            "pure Neumann problem must be rejected, got {result:?}"
        );
    }

    #[test]
    fn invalid_params_are_rejected() {
        let mesh = unit_cube_tet_mesh(2);
        for params in [
            ElasticityParams {
                lambda: 2.0,
                mu: 0.0,
            },
            ElasticityParams {
                lambda: 2.0,
                mu: -1.0,
            },
        ] {
            assert!(matches!(
                params.validate(),
                Err(FemElasticError::InvalidInput(_))
            ));
            let result = solve_elasticity_p2(&mesh, &params, |_| [0.0; 3], |_| Some([0.0; 3]));
            assert!(matches!(result, Err(FemElasticP2Error::InvalidInput(_))));
        }
    }

    #[test]
    fn degenerate_and_out_of_range_meshes_are_rejected() {
        let params = test_params();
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
            solve_elasticity_p2(&flat, &params, |_| [0.0; 3], |_| Some([0.0; 3])),
            Err(FemElasticP2Error::DegenerateElement)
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
            solve_elasticity_p2(&out_of_range, &params, |_| [0.0; 3], |_| Some([0.0; 3])),
            Err(FemElasticP2Error::DimensionMismatch)
        );
        let empty = TetMesh::default();
        assert!(matches!(
            solve_elasticity_p2(&empty, &params, |_| [0.0; 3], |_| Some([0.0; 3])),
            Err(FemElasticP2Error::InvalidInput(_))
        ));
    }

    #[test]
    fn a_quadratic_displacement_is_exact_on_a_crooked_mesh() {
        let mut mesh = unit_cube_tet_mesh(3);
        for (index, node) in mesh.nodes.iter_mut().enumerate() {
            for (axis, x) in node.iter_mut().enumerate() {
                *x += 0.04 * ((7 * index + 3 * axis) as f64).sin();
            }
        }
        let inner: Vec<[f64; 3]> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                [index % 4, index / 4 % 4, index / 16]
                    .iter()
                    .all(|&n| n == 1 || n == 2)
            })
            .map(|(_, &node)| node)
            .collect();
        let (lambda, mu) = (1.3, 0.7);
        let exact = |[x, y, z]: [f64; 3]| [x * x + y * z, x * y - z * z, 2.0 * y * y + x * z];
        // div u = 2x + x + x = 4x; laplace u = (2, -2, 4);
        // f = -(lambda + mu) grad div u - mu laplace u.
        let force = [-(lambda + mu) * 4.0 - 2.0 * mu, 2.0 * mu, -4.0 * mu];
        let (solution, p2_mesh) = solve_elasticity_p2(
            &mesh,
            &ElasticityParams { lambda, mu },
            |_| force,
            |p| (!inner.contains(&p)).then(|| exact(p)),
        )
        .unwrap();
        for (&p, u) in p2_mesh.nodes.iter().zip(&solution) {
            for (a, b) in u.iter().zip(exact(p)) {
                assert!((a - b).abs() < 1e-10, "{p:?}: {a} {b}");
            }
        }
    }
}

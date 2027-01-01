//! Weak-form P1 tetrahedral finite elements for vector linear elasticity.
//!
//! Solves the static isotropic linear elasticity problem
//! '-div(sigma(u)) = f' with sigma = lambda * div(u) * I + mu * (grad u +
//! grad u^T) on a tetrahedral mesh with piecewise-linear (P1) elements
//! and nodal (lumped) quadrature for the body-force load. This is the
//! vector counterpart of the scalar Poisson solver in 'crate::fem'.
//!
//! Assembly notes:
//! - Element gradients come from the inverse Jacobian of the affine map
//!   from the reference tetrahedron, exactly as in fem.rs: physical
//!   gradients are J^{-T} times the reference gradients, with J built
//!   from the three edge vectors from the first element node.
//! - With the Voigt strain vector
//!   eps = [exx, eyy, ezz, gamma_xy, gamma_yz, gamma_zx] (engineering
//!   shear strains gamma_ij = u_i,j + u_j,i) and the isotropic
//!   constitutive matrix built from the Lamé parameters lambda and mu,
//!   the element stiffness is K_e = V_e * B^T * C * B where B is the
//!   6x12 strain-displacement matrix. The weak form is
//!   int eps(v) : C : eps(u) = int v . f.
//! - The load uses four-point nodal quadrature, consistent with
//!   fem.rs: each element contributes V_e / 4 * f(x_i) to node i (per
//!   component). This lumping is exact for constant f on an element
//!   and keeps load assembly purely nodal.
//! - Dirichlet conditions are applied by elimination at the
//!   degree-of-freedom level: known components move to the right-hand
//!   side and only free components enter the linear system. The
//!   'dirichlet' callback prescribes all three components at a node
//!   (Some) or leaves the node free (None).
//! - At least one Dirichlet node is required. With no Dirichlet
//!   condition anywhere the problem is pure Neumann and the stiffness
//!   matrix is singular (rigid-body translation and rotation modes lie
//!   in its null space), so solve_elasticity returns
//!   FemElasticError::InvalidInput rather than attempting a solve.
//!   (A single Dirichlet node removes translations but not rotations;
//!   callers prescribing too little data may still see
//!   FemElasticError::NonConverged from the iterative solver.)
//! - The symmetric positive definite free system is assembled into CSR
//!   storage (sorted, merged entries) and solved with Jacobi
//!   preconditioned conjugate gradients to a relative residual
//!   tolerance of 1e-12 in at most 10 * n_free iterations, following
//!   the solver pattern in fem.rs. This crate does not depend on
//!   physis-discir, so the CSR assembly and PCG are implemented
//!   locally in this module.

use crate::fem::TetMesh;
use std::fmt;

const CG_TOLERANCE: f64 = 1e-12;

/// Isotropic Lamé parameters for linear elasticity, in pascals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElasticityParams {
    /// First Lamé parameter lambda.
    pub lambda: f64,
    /// Shear modulus mu (second Lamé parameter).
    pub mu: f64,
}

impl ElasticityParams {
    /// Validate the parameters for a stable, positive-definite material.
    ///
    /// Requires mu > 0 (positive shear modulus) and lambda > -2/3 mu,
    /// that is a positive bulk modulus lambda + 2/3 mu: with a smaller
    /// lambda the material would give off energy when squeezed. Both values
    /// must be finite.
    ///
    /// # Errors
    ///
    /// Returns FemElasticError::InvalidInput when the parameters are
    /// non-finite, mu <= 0, or lambda <= -2/3 mu.
    pub fn validate(&self) -> Result<(), FemElasticError> {
        if !self.mu.is_finite() || self.mu <= 0.0 {
            return Err(FemElasticError::InvalidInput(format!(
                "shear modulus mu must be positive and finite, got {}",
                self.mu
            )));
        }
        let least = -2.0 / 3.0 * self.mu;
        if !self.lambda.is_finite() || self.lambda <= least {
            return Err(FemElasticError::InvalidInput(format!(
                "lambda must be finite and above -2/3 mu ({least}), got {}",
                self.lambda
            )));
        }
        Ok(())
    }

    /// Isotropic constitutive matrix C in Voigt notation for the strain
    /// vector [exx, eyy, ezz, gamma_xy, gamma_yz, gamma_zx].
    fn constitutive(&self) -> [[f64; 6]; 6] {
        let (l, m) = (self.lambda, self.mu);
        [
            [l + 2.0 * m, l, l, 0.0, 0.0, 0.0],
            [l, l + 2.0 * m, l, 0.0, 0.0, 0.0],
            [l, l, l + 2.0 * m, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, m, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, m, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, m],
        ]
    }
}

/// Failure to assemble or solve the discrete elasticity problem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FemElasticError {
    /// Invalid Lamé parameters, an empty mesh, a non-finite prescribed
    /// value, or a problem with no Dirichlet node at all (pure Neumann,
    /// hence singular stiffness matrix). The payload describes the cause.
    InvalidInput(String),
    /// An element has zero or negative signed volume.
    DegenerateElement,
    /// Preconditioned conjugate gradients did not reach the requested
    /// tolerance, the assembled system is not positive definite, or a
    /// prescribed right-hand side is non-finite.
    NonConverged,
    /// An element references a node outside the mesh.
    DimensionMismatch,
}

impl fmt::Display for FemElasticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FemElasticError::InvalidInput(message) => write!(f, "invalid input: {message}"),
            FemElasticError::DegenerateElement => {
                f.write_str("degenerate tetrahedral element (non-positive volume)")
            }
            FemElasticError::NonConverged => {
                f.write_str("conjugate-gradient solve did not converge to tolerance")
            }
            FemElasticError::DimensionMismatch => {
                f.write_str("element node index out of range for the mesh node count")
            }
        }
    }
}

impl std::error::Error for FemElasticError {}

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

/// Physical shape-function gradients and element volume for one
/// tetrahedron. This mirrors shape_gradients in fem.rs (that helper is
/// private to its module): returns None when the signed determinant is
/// not positive, so zero and negative volume elements are rejected.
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

/// Strain-displacement matrix B (6x12) for one element. Columns are
/// ordered by element node, then displacement component, matching the
/// global degree-of-freedom ordering 3 * node + component. Rows are
/// [d_x u_x, d_y u_y, d_z u_z, d_y u_x + d_x u_y, d_z u_y + d_y u_z,
/// d_x u_z + d_z u_x].
fn strain_displacement(grads: &[[f64; 3]; 4]) -> [[f64; 12]; 6] {
    let mut b = [[0.0; 12]; 6];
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

/// Jacobi-preconditioned conjugate gradients on a CSR matrix, following
/// the solver pattern in fem.rs.
fn conjugate_gradient(
    row_ptr: &[usize],
    cols: &[usize],
    vals: &[f64],
    inv_diag: &[f64],
    rhs: &[f64],
) -> Result<Vec<f64>, FemElasticError> {
    let n = rhs.len();
    let rhs_norm = dot_slice(rhs, rhs).sqrt();
    if rhs_norm == 0.0 {
        return Ok(vec![0.0; n]);
    }
    if !rhs_norm.is_finite() {
        return Err(FemElasticError::NonConverged);
    }
    let mut x = vec![0.0; n];
    let mut r = rhs.to_vec();
    let mut z: Vec<f64> = r.iter().zip(inv_diag).map(|(&ri, &mi)| ri * mi).collect();
    let mut p = z.clone();
    let mut rz = dot_slice(&r, &z);
    if !rz.is_finite() || rz <= 0.0 {
        return Err(FemElasticError::NonConverged);
    }
    let max_iter = 10 * n;
    for _ in 0..max_iter {
        let ap = matvec(row_ptr, cols, vals, &p);
        let pap = dot_slice(&p, &ap);
        if !pap.is_finite() || pap <= 0.0 {
            return Err(FemElasticError::NonConverged);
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
            return Err(FemElasticError::NonConverged);
        }
        let beta = rz_new / rz;
        for (pi, &zi) in p.iter_mut().zip(&z) {
            *pi = zi + beta * *pi;
        }
        rz = rz_new;
    }
    Err(FemElasticError::NonConverged)
}

/// Solve static isotropic linear elasticity with P1 tetrahedral elements.
///
/// body_force is sampled at nodes for the lumped load (see the module
/// documentation), and dirichlet returns Some(value) at a node to
/// prescribe all three displacement components there or None for a
/// free node. The returned vector holds nodal displacements in mesh
/// node order; free nodes belonging to no element are left at zero.
///
/// # Errors
///
/// - FemElasticError::InvalidInput if params fails
///   ElasticityParams::validate, the mesh has no nodes or no elements,
///   a body-force or Dirichlet value is non-finite, or there is no
///   Dirichlet node at all (the pure-Neumann stiffness matrix is
///   singular with rigid-body null modes).
/// - FemElasticError::DimensionMismatch if an element references a
///   node index outside the mesh.
/// - FemElasticError::DegenerateElement if an element has zero or
///   negative signed volume.
/// - FemElasticError::NonConverged if a free diagonal is not positive
///   or Jacobi preconditioned conjugate gradients (tolerance 1e-12
///   relative, at most 10 * n_free iterations) does not converge.
pub fn solve_elasticity(
    mesh: &TetMesh,
    params: &ElasticityParams,
    body_force: impl Fn([f64; 3]) -> [f64; 3],
    dirichlet: impl Fn([f64; 3]) -> Option<[f64; 3]>,
) -> Result<Vec<[f64; 3]>, FemElasticError> {
    params.validate()?;
    if mesh.nodes.is_empty() || mesh.elems.is_empty() {
        return Err(FemElasticError::InvalidInput(
            "mesh has no nodes or no elements".to_string(),
        ));
    }
    if mesh
        .elems
        .iter()
        .any(|elem| elem.iter().any(|&node| node >= mesh.nodes.len()))
    {
        return Err(FemElasticError::DimensionMismatch);
    }
    let n_nodes = mesh.nodes.len();
    let n_dof = 3 * n_nodes;
    let body_at_nodes: Vec<[f64; 3]> = mesh.nodes.iter().map(|&p| body_force(p)).collect();
    if body_at_nodes
        .iter()
        .any(|f| f.iter().any(|value| !value.is_finite()))
    {
        return Err(FemElasticError::InvalidInput(
            "body force returned a non-finite value at a mesh node".to_string(),
        ));
    }
    let dirichlet_values: Vec<Option<[f64; 3]>> =
        mesh.nodes.iter().map(|&p| dirichlet(p)).collect();
    if dirichlet_values
        .iter()
        .flatten()
        .any(|value| value.iter().any(|component| !component.is_finite()))
    {
        return Err(FemElasticError::InvalidInput(
            "dirichlet callback returned a non-finite value at a mesh node".to_string(),
        ));
    }
    let constitutive = params.constitutive();
    let mut connected = vec![false; n_nodes];
    let mut rhs = vec![0.0; n_dof];
    let mut entries: Vec<(usize, usize, f64)> = Vec::with_capacity(mesh.elems.len() * 144);
    for &elem in &mesh.elems {
        let points = elem.map(|node| mesh.nodes[node]);
        let (grads, volume) = shape_gradients(points).ok_or(FemElasticError::DegenerateElement)?;
        let b = strain_displacement(&grads);
        // CB = C * B (6x12), then K_e = V * B^T * CB (12x12).
        let mut cb = [[0.0; 12]; 6];
        for (row, cb_row) in cb.iter_mut().enumerate() {
            for (col, cb_value) in cb_row.iter_mut().enumerate() {
                *cb_value = constitutive[row]
                    .iter()
                    .zip(&b)
                    .map(|(&c, brow)| c * brow[col])
                    .sum();
            }
        }
        let mut ke = [[0.0; 12]; 12];
        for (i, ke_row) in ke.iter_mut().enumerate() {
            for (j, ke_value) in ke_row.iter_mut().enumerate() {
                *ke_value = volume * (0..6).map(|k| b[k][i] * cb[k][j]).sum::<f64>();
            }
        }
        let dofs: [usize; 12] = std::array::from_fn(|k| 3 * elem[k / 3] + k % 3);
        for &node_i in &elem {
            connected[node_i] = true;
            for component in 0..3 {
                rhs[3 * node_i + component] += volume * 0.25 * body_at_nodes[node_i][component];
            }
        }
        for (i, &dof_i) in dofs.iter().enumerate() {
            for (j, &dof_j) in dofs.iter().enumerate() {
                entries.push((dof_i, dof_j, ke[i][j]));
            }
        }
    }
    if dirichlet_values.iter().all(Option::is_none) {
        return Err(FemElasticError::InvalidInput(
            "at least one Dirichlet node is required: with none the problem is pure Neumann and the stiffness matrix is singular (rigid-body modes)"
                .to_string(),
        ));
    }
    let (row_ptr, cols, vals) = build_csr(n_dof, entries);
    let mut solution: Vec<f64> = vec![0.0; n_dof];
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
        return Ok(solution
            .chunks_exact(3)
            .map(|chunk| [chunk[0], chunk[1], chunk[2]])
            .collect());
    }
    let mut free_entries: Vec<(usize, usize, f64)> = Vec::new();
    let mut free_rhs = vec![0.0; n_free];
    for (dof, &maybe_free) in free_index.iter().enumerate() {
        if let Some(free_row) = maybe_free {
            free_rhs[free_row] = rhs[dof];
            for k in row_ptr[dof]..row_ptr[dof + 1] {
                let col_dof = cols[k];
                match free_index[col_dof] {
                    Some(free_col) => free_entries.push((free_row, free_col, vals[k])),
                    None => {
                        free_rhs[free_row] -= vals[k] * solution[col_dof];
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
            return Err(FemElasticError::NonConverged);
        }
        *inv = 1.0 / diagonal;
    }
    let free_solution =
        conjugate_gradient(&free_row_ptr, &free_cols, &free_vals, &inv_diag, &free_rhs)?;
    for (dof, &maybe_free) in free_index.iter().enumerate() {
        if let Some(free_row) = maybe_free {
            solution[dof] = free_solution[free_row];
        }
    }
    Ok(solution
        .chunks_exact(3)
        .map(|chunk| [chunk[0], chunk[1], chunk[2]])
        .collect())
}

/// Elastic strain energy of a nodal displacement,
/// 0.5 * int eps(u) : C : eps(u), summed elementwise with the constant
/// P1 element strain.
///
/// Degenerate elements contribute nothing. The parameters are assumed
/// valid (see ElasticityParams::validate); with invalid parameters the
/// returned value is not a physical energy.
///
/// # Panics
///
/// Panics if u has a different length than the mesh node count, or if an
/// element references a node outside the mesh.
#[must_use]
pub fn strain_energy(mesh: &TetMesh, params: &ElasticityParams, u: &[[f64; 3]]) -> f64 {
    assert_eq!(
        u.len(),
        mesh.nodes.len(),
        "displacement length must match mesh node count"
    );
    let constitutive = params.constitutive();
    let mut energy = 0.0;
    for &elem in &mesh.elems {
        assert!(
            elem.iter().all(|&node| node < mesh.nodes.len()),
            "element node index out of range for the mesh node count"
        );
        let points = elem.map(|node| mesh.nodes[node]);
        let Some((grads, volume)) = shape_gradients(points) else {
            continue;
        };
        let b = strain_displacement(&grads);
        let mut u_elem = [0.0; 12];
        for (local, &node) in elem.iter().enumerate() {
            u_elem[3 * local] = u[node][0];
            u_elem[3 * local + 1] = u[node][1];
            u_elem[3 * local + 2] = u[node][2];
        }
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
        energy += volume * 0.5 * density;
    }
    energy
}

/// Volume-weighted L2 error of a nodal displacement against an exact
/// displacement function.
///
/// Each node carries a lumped weight of V_e / 4 for every element that
/// contains it (the same nodal quadrature as the load in
/// solve_elasticity and in fem.rs), and the returned value is
/// sqrt(sum_i w_i |u_i - exact(x_i)|^2 / sum_i w_i) with the squared
/// Euclidean norm per node. On a unit-volume mesh this normalization
/// coincides with the L2 norm. Degenerate elements contribute no
/// weight, and a mesh whose total weight is zero returns 0.0.
///
/// # Panics
///
/// Panics if u has a different length than the mesh node count, or if an
/// element references a node outside the mesh.
#[must_use]
pub fn l2_error(mesh: &TetMesh, u: &[[f64; 3]], exact: impl Fn([f64; 3]) -> [f64; 3]) -> f64 {
    assert_eq!(
        u.len(),
        mesh.nodes.len(),
        "displacement length must match mesh node count"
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
        .zip(u.iter().zip(weights.iter()))
        .map(|(&p, (&value, &weight))| {
            let exact_value = exact(p);
            weight * (value[0] - exact_value[0]).powi(2)
                + weight * (value[1] - exact_value[1]).powi(2)
                + weight * (value[2] - exact_value[2]).powi(2)
        })
        .sum();
    (weighted_sq / total_weight).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fem::unit_cube_tet_mesh;
    use std::f64::consts::PI;

    // Manufactured displacement, vanishing on every face of the unit cube:
    //   u_x = sin(pi x) sin(pi y) sin(pi z)
    //   u_y = 0.5 sin(pi x) sin(pi y) sin(2 pi z)
    //   u_z = 0.25 sin(2 pi x) sin(pi y) sin(pi z)
    // Each component has a sine factor vanishing at both ends of every
    // coordinate direction, so u = 0 on the whole boundary.
    fn manufactured_displacement(p: [f64; 3]) -> [f64; 3] {
        let [x, y, z] = p;
        [
            (PI * x).sin() * (PI * y).sin() * (PI * z).sin(),
            0.5 * (PI * x).sin() * (PI * y).sin() * (2.0 * PI * z).sin(),
            0.25 * (2.0 * PI * x).sin() * (PI * y).sin() * (PI * z).sin(),
        ]
    }

    // Body force f = -div sigma(u) for the manufactured displacement.
    //
    // With sigma_ij = lambda (div u) delta_ij + mu (u_i,j + u_j,i) and
    // constant lambda, mu:
    //   (div sigma)_i = lambda * d_i(div u) + mu * (lap u_i + d_i(div u))
    //                 = (lambda + mu) * d_i(div u) + mu * lap u_i,
    // so f_i = -[(lambda + mu) * d_i(div u) + mu * lap u_i].
    //
    // Laplacians (each component is a product of sines):
    //   lap u_x = -3 pi^2 u_x,  lap u_y = -6 pi^2 u_y,
    //   lap u_z = -6 pi^2 u_z.
    //
    // Gradient of the divergence, writing div u = d_x u_x + d_y u_y +
    // d_z u_z and differentiating term by term:
    //   d_x(div u) = d_xx u_x + d_xy u_y + d_xz u_z
    //     = -pi^2 u_x
    //       + 0.5 pi^2 cos(pi x) cos(pi y) sin(2 pi z)
    //       + 0.5 pi^2 cos(2 pi x) sin(pi y) cos(pi z)
    //   d_y(div u) = d_yx u_x + d_yy u_y + d_yz u_z
    //     = pi^2 cos(pi x) cos(pi y) sin(pi z)
    //       - pi^2 u_y
    //       + 0.25 pi^2 sin(2 pi x) cos(pi y) cos(pi z)
    //   d_z(div u) = d_zx u_x + d_zy u_y + d_zz u_z
    //     = pi^2 cos(pi x) sin(pi y) cos(pi z)
    //       + pi^2 sin(pi x) cos(pi y) cos(2 pi z)
    //       - pi^2 u_z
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

    #[test]
    fn manufactured_solution_converges_in_l2() {
        let params = test_params();
        let error_for = |n: usize| {
            let mesh = unit_cube_tet_mesh(n);
            let nodal = solve_elasticity(
                &mesh,
                &params,
                |p| manufactured_body_force(p, params.lambda, params.mu),
                |p| on_unit_cube_boundary(p).then(|| manufactured_displacement(p)),
            )
            .expect("manufactured elasticity solve must converge");
            l2_error(&mesh, &nodal, manufactured_displacement)
        };
        let err3 = error_for(3);
        let err4 = error_for(4);
        let err6 = error_for(6);
        eprintln!("elasticity L2 errors: n=3 {err3:.6e}, n=4 {err4:.6e}, n=6 {err6:.6e}");
        assert!(
            err3 > err4 && err4 > err6,
            "L2 errors must strictly decrease: {err3} {err4} {err6}"
        );
        assert!(
            err3 / err6 > 2.0,
            "expected ratio err3/err6 > 2.0, got {} from {err3} and {err6}",
            err3 / err6
        );
        assert!(err6 < 0.05, "expected err6 < 0.05, got {err6}");
    }

    #[test]
    fn rigid_translation_is_preserved() {
        let mesh = unit_cube_tet_mesh(4);
        let params = test_params();
        let constant = [0.3, -0.2, 0.7];
        let nodal = solve_elasticity(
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
    fn strain_energy_positive_and_zero_for_rigid_translation() {
        let mesh = unit_cube_tet_mesh(4);
        let params = test_params();
        let constant = [0.3, -0.2, 0.7];
        let rigid = vec![constant; mesh.nodes.len()];
        let rigid_energy = strain_energy(&mesh, &params, &rigid);
        assert!(
            rigid_energy.abs() < 1e-12,
            "rigid translation must have zero strain energy, got {rigid_energy}"
        );
        let exact_nodal: Vec<[f64; 3]> = mesh
            .nodes
            .iter()
            .map(|&p| manufactured_displacement(p))
            .collect();
        let energy = strain_energy(&mesh, &params, &exact_nodal);
        assert!(
            energy > 0.0,
            "nonzero deformation must have positive strain energy, got {energy}"
        );
    }

    #[test]
    fn no_dirichlet_node_is_rejected() {
        let mesh = unit_cube_tet_mesh(3);
        let params = test_params();
        let result = solve_elasticity(&mesh, &params, |_| [0.0; 3], |_| None);
        assert!(
            matches!(result, Err(FemElasticError::InvalidInput(_))),
            "pure Neumann problem must be rejected, got {result:?}"
        );
    }

    #[test]
    fn invalid_params_are_rejected() {
        let mesh = unit_cube_tet_mesh(2);
        for params in [
            ElasticityParams {
                lambda: 0.0,
                mu: 0.0,
            },
            ElasticityParams {
                lambda: 0.0,
                mu: -1.0,
            },
            ElasticityParams {
                lambda: -2.0,
                mu: 1.0,
            },
            ElasticityParams {
                lambda: f64::NAN,
                mu: 1.0,
            },
            ElasticityParams {
                lambda: 1.0,
                mu: f64::INFINITY,
            },
        ] {
            assert!(matches!(
                params.validate(),
                Err(FemElasticError::InvalidInput(_))
            ));
            let result = solve_elasticity(&mesh, &params, |_| [0.0; 3], |_| Some([0.0; 3]));
            assert!(matches!(result, Err(FemElasticError::InvalidInput(_))));
        }
        // The bulk modulus lambda + 2/3 mu decides: a material that gets
        // thicker when stretched is allowed, one that gives off energy when
        // squeezed is not.
        let valid = |lambda: f64| ElasticityParams { lambda, mu: 1.0 }.validate().is_ok();
        assert!(valid(-0.66));
        assert!(!valid(-0.67));
        assert!(!valid(-1.0));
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
            solve_elasticity(&flat, &params, |_| [0.0; 3], |_| Some([0.0; 3])),
            Err(FemElasticError::DegenerateElement)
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
            solve_elasticity(&out_of_range, &params, |_| [0.0; 3], |_| Some([0.0; 3])),
            Err(FemElasticError::DimensionMismatch)
        );
        let empty = TetMesh::default();
        assert!(matches!(
            solve_elasticity(&empty, &params, |_| [0.0; 3], |_| Some([0.0; 3])),
            Err(FemElasticError::InvalidInput(_))
        ));
    }
}

//! Electrostatics in a homogeneous dielectric. Nodes marked as electrodes
//! have a prescribed voltage. All other exterior faces are insulated.
//! Distances are in metres. Missing axes (one node) have zero derivative.
//!
//! The nearest-neighbor graph Laplacian discretizes -∇²V = ρ/ε. Removing
//! fixed nodes gives a symmetric positive definite system if at least one
//! voltage is specified. A node on an insulated face stands for half a cell
//! across that face, so the links along the face and the charge count half
//! there: the potential is second-order accurate up to the walls. The
//! electric field is -∇V, sampled at nodes. At corners and conductor
//! interfaces refine the grid to assess the error.

/// Vacuum permittivity in F/m.
pub use crate::em::EPSILON_0;

#[derive(Clone, Copy, Debug)]
pub enum Node {
    /// Prescribed potential in V.
    Electrode(f64),
    /// Free volume charge density in C/m³.
    Charge(f64),
}

#[derive(Debug, Clone)]
pub struct Solution {
    pub shape: [usize; 3],
    /// Potential in volts, x fastest.
    pub voltage: Vec<f64>,
    /// Electric field in V/m at each node, x fastest.
    pub electric: Vec<[f64; 3]>,
    pub iterations: usize,
    pub relative_residual: f64,
}

/// Solve a rectangular, equally spaced grid by conjugate gradients. The
/// callback receives integer node coordinates, which start at `[0,0,0]`.
pub fn solve(
    shape: [usize; 3],
    spacing: f64,
    relative_permittivity: f64,
    mut node: impl FnMut([usize; 3]) -> Node,
    tolerance: f64,
    max_iterations: usize,
) -> Result<Solution, String> {
    let count = shape
        .iter()
        .try_fold(1usize, |n, &m| n.checked_mul(m))
        .filter(|n| (2..=4_194_304).contains(n))
        .ok_or("invalid electrostatic grid size")?;
    let scale = spacing * spacing / (relative_permittivity * EPSILON_0);
    if spacing <= 0.
        || !scale.is_normal()
        || scale <= 0.
        || tolerance <= 0.
        || !(0.0..1.0).contains(&tolerance)
    {
        return Err("invalid spacing, permittivity or tolerance".into());
    }
    let strides = [1, shape[0], shape[0] * shape[1]];
    let at = |i: usize| std::array::from_fn(|a| i / strides[a] % shape[a]);
    // The part of a cell that a node has along one axis.
    let half = |index: [usize; 3], a: usize| {
        if shape[a] > 1 && (index[a] == 0 || index[a] + 1 == shape[a]) {
            0.5
        } else {
            1.0
        }
    };
    let mut fixed = vec![false; count];
    let mut voltage = vec![0.; count];
    let mut b = vec![0.; count];
    for i in 0..count {
        match node(at(i)) {
            Node::Electrode(v) => {
                fixed[i] = true;
                voltage[i] = v;
            }
            Node::Charge(rho) => {
                b[i] = scale * rho * (0..3).map(|a| half(at(i), a)).product::<f64>();
            }
        }
        if !voltage[i].is_finite() || !b[i].is_finite() {
            return Err("non-finite electrostatic source".into());
        }
    }
    if !fixed.contains(&true) {
        return Err("at least one electrode is required to fix the potential".into());
    }

    let area = |index: [usize; 3], a: usize| half(index, (a + 1) % 3) * half(index, (a + 2) % 3);
    // Dividing by the diagonal undoes the part-cell weights, so the walls
    // cost no extra iterations.
    let inverse_diagonal: Vec<f64> = (0..count)
        .map(|i| {
            let index = at(i);
            let links = |a: usize| {
                usize::from(index[a] > 0) as f64 + usize::from(index[a] + 1 < shape[a]) as f64
            };
            1. / (0..3).map(|a| area(index, a) * links(a)).sum::<f64>()
        })
        .collect();

    // Applying this to a full potential includes the Dirichlet contribution.
    // Applying to search directions uses zero increments at electrodes.
    let apply = |x: &[f64], ax: &mut [f64]| {
        for (i, answer) in ax.iter_mut().enumerate() {
            if fixed[i] {
                *answer = 0.;
                continue;
            }
            let mut sum = 0.;
            let index = at(i);
            for a in 0..3 {
                let area = area(index, a);
                if index[a] > 0 {
                    sum += area * (x[i] - x[i - strides[a]])
                }
                if index[a] + 1 < shape[a] {
                    sum += area * (x[i] - x[i + strides[a]])
                }
            }
            *answer = sum;
        }
    };
    let residual = |x: &[f64], r: &mut [f64]| {
        apply(x, r);
        for (value, &source) in r.iter_mut().zip(&b) {
            *value = source - *value
        }
    };
    let dot = |x: &[f64], y: &[f64]| -> f64 { x.iter().zip(y).map(|(a, b)| a * b).sum() };
    let mut r = vec![0.; count];
    residual(&voltage, &mut r);
    let mut rr = dot(&r, &r);
    if !rr.is_finite() || (rr == 0. && r.iter().any(|&v| v != 0.)) {
        return Err("electrostatic source out of numerical range".into());
    }
    let norm0 = if rr == 0. { 1. } else { rr.sqrt() };
    let precondition = |r: &[f64], z: &mut [f64]| {
        for ((z, r), scale) in z.iter_mut().zip(r).zip(&inverse_diagonal) {
            *z = r * scale
        }
    };
    let mut p = vec![0.; count];
    precondition(&r, &mut p);
    let mut rz = dot(&r, &p);
    let mut z = p.clone();
    let mut ap = vec![0.; count];
    let mut iterations = 0;
    while rr.sqrt() / norm0 > tolerance {
        if iterations == max_iterations {
            return Err(format!(
                "potential solve did not converge in {max_iterations} iterations"
            ));
        }
        apply(&p, &mut ap);
        let denom = dot(&p, &ap);
        if denom <= 0. || !denom.is_finite() {
            return Err("electrostatic solver breakdown".into());
        }
        let alpha = rz / denom;
        for i in 0..count {
            voltage[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        iterations += 1;
        let next = dot(&r, &r);
        if !next.is_finite() {
            return Err("non-finite potential residual".into());
        }
        if next.sqrt() / norm0 <= tolerance {
            // Check the actual residual. Restart if recurrence drift matters.
            residual(&voltage, &mut r);
            rr = dot(&r, &r);
            if !rr.is_finite() {
                return Err("non-finite potential residual".into());
            }
            precondition(&r, &mut p);
            rz = dot(&r, &p);
        } else {
            precondition(&r, &mut z);
            let next_rz = dot(&r, &z);
            let beta = next_rz / rz;
            for i in 0..count {
                p[i] = z[i] + beta * p[i]
            }
            rz = next_rz;
            rr = next;
        }
    }
    let mut electric = Vec::with_capacity(count);
    for i in 0..count {
        let index = at(i);
        let field: [f64; 3] = std::array::from_fn(|a| {
            let s = strides[a];
            let v = &voltage;
            if shape[a] == 1 {
                return 0.;
            }
            if index[a] > 0 && index[a] + 1 < shape[a] {
                return (v[i - s] - v[i + s]) / (2. * spacing);
            }
            let low = index[a] == 0;
            let j = if low { i + s } else { i - s };
            let mut delta = v[i] - v[j];
            if shape[a] >= 3 {
                let k = if low { j + s } else { j - s };
                delta += 0.5 * (delta - (v[j] - v[k]));
            }
            if low {
                delta / spacing
            } else {
                -delta / spacing
            }
        });
        if !field.iter().all(|v| v.is_finite()) {
            return Err("non-finite electric field".into());
        }
        electric.push(field);
    }
    Ok(Solution {
        shape,
        voltage,
        electric,
        iterations,
        relative_residual: rr.sqrt() / norm0,
    })
}

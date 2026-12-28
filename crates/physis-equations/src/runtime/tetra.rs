//! Linear tetrahedral finite elements on a conforming mesh in metres.
use super::{State, checked_step};
use crate::{DiffusionScheme, Grid, Integrator, Program, Scalar, Term};
use std::collections::HashMap;

type Point = [f64; 3];

/// Nodal solution in the input ordering, with integral weights in m³.
#[derive(Debug)]
pub struct TetSolution {
    pub values: Vec<f64>,
    pub volumes: Vec<f64>,
    pub steps: usize,
    pub initial_integral: f64,
    pub integral: f64,
    pub volume: f64,
    pub max_courant: f64,
}

fn sub(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] - b[i])
}

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross([x, y, z]: Point, [u, v, w]: Point) -> Point {
    [y * w - z * v, z * u - x * w, x * v - y * u]
}

fn sum(xs: impl Iterator<Item = f64>) -> f64 {
    let mut s = 0.;
    let mut correction = 0.;
    for x in xs {
        let y = x - correction;
        let t = s + y;
        correction = (t - s) - y;
        s = t;
    }
    s
}

struct Operator {
    mass: Vec<f64>,
    // Each edge appears once. Pairwise fluxes cancel even on obtuse elements.
    edges: Vec<(usize, usize, f64)>,
    rate: f64,
}

impl Operator {
    fn build(points: &[Point], elements: &[[usize; 4]], diffusivity: f64) -> Result<Self, String> {
        if elements.is_empty() {
            return Err("expected at least one tetrahedron".into());
        }
        let mut mass = vec![0.; points.len()];
        let mut faces = HashMap::new();
        let mut edges = Vec::with_capacity(elements.len() * 6);
        for (t, &ids) in elements.iter().enumerate() {
            if ids.iter().any(|&i| i >= points.len()) {
                return Err(format!("unknown node in tetrahedron {t}"));
            }
            let [a, b, c, d] = ids.map(|i| points[i]);
            let [u, v, w] = [b, c, d].map(|p| sub(p, a));
            let det = dot(u, cross(v, w));
            let scale = [u, v, w]
                .map(|x| dot(x, x))
                .into_iter()
                .fold(0., f64::max)
                .sqrt();
            let vol = det.abs() / 6.;
            if !det.is_finite() || vol <= 1e-12 * scale.powi(3) {
                return Err(format!("degenerate tetrahedron {t}"));
            }
            // Opposite vertices of a shared face must lie on opposite sides.
            for i in 0..4 {
                mass[ids[i]] += vol / 4.;
                let mut face = std::array::from_fn::<_, 3, _>(|k| ids[(i + 1 + k) % 4]);
                face.sort_unstable();
                let [p, q, r] = face.map(|j| points[j]);
                let side = dot(sub(points[ids[i]], p), cross(sub(q, p), sub(r, p))).signum() as i8;
                let counts = faces.entry(face).or_insert(0_i8);
                let bit = if side > 0 { 1 } else { 2 };
                if *counts & bit != 0 {
                    return Err(format!("overlapping or non-manifold tetrahedron {t}"));
                }
                *counts |= bit;
            }
            let [gb, gc, gd] = [cross(v, w), cross(w, u), cross(u, v)].map(|x| x.map(|y| y / det));
            let ga = std::array::from_fn(|k| -gb[k] - gc[k] - gd[k]);
            let g = [ga, gb, gc, gd];
            for i in 0..4 {
                for j in i + 1..4 {
                    let (a, b) = (ids[i], ids[j]);
                    edges.push((a.min(b), a.max(b), -diffusivity * vol * dot(g[i], g[j])));
                }
            }
        }
        drop(faces);
        if mass.iter().any(|&v| !v.is_finite() || v <= 0.) {
            return Err("every node must have positive finite volume".into());
        }
        edges.sort_unstable_by_key(|&(i, j, _)| (i, j));
        edges.dedup_by(|a, b| {
            if a.0 == b.0 && a.1 == b.1 {
                b.2 += a.2;
                true
            } else {
                false
            }
        });
        let mut bound = vec![0.; points.len()];
        edges.retain(|&(_, _, k)| k != 0.);
        for &(i, j, k) in &edges {
            bound[i] += k.abs();
            bound[j] += k.abs();
        }
        // Spectral radius <= twice the maximum absolute off-diagonal
        // row sum. RK2's real stability interval is [-2,0].
        let mut rate = 0_f64;
        for (b, m) in bound.iter().zip(&mass) {
            let r = b / m;
            if !r.is_finite() {
                return Err("non-finite diffusion rate".into());
            }
            rate = rate.max(r);
        }
        Ok(Self { mass, edges, rate })
    }

    fn stage(&self, u: &[f64], rhs: &mut [f64], source: f64, dt: f64) {
        rhs.fill(0.);
        for &(i, j, k) in &self.edges {
            let flux = k * (u[j] - u[i]);
            rhs[i] += flux;
            rhs[j] -= flux;
        }
        for ((r, x), m) in rhs.iter_mut().zip(u).zip(&self.mass) {
            *r = x + dt * (*r / m + source);
        }
    }
}

/// Run a checked, single-field 3D heat law on four-node tetrahedra. Indices
/// start at zero. Boundary faces are insulated. Requires a conforming,
/// non-overlapping mesh. Local topology is checked, distant intersections
/// are the mesher's responsibility. Both element orientations are accepted.
/// Uses a lumped mass matrix and explicit SSP-RK2 with a mesh-specific CFL.
pub fn run_tetrahedral(
    p: &Program,
    points: &[Point],
    elements: &[[usize; 4]],
) -> Result<TetSolution, String> {
    if p.grid.dim != 3
        || p.grid.periodic
        || p.mask.is_some()
        || p.fields.len() != 1
        || p.equations.len() != 1
        || p.diffusion_scheme != DiffusionScheme::SecondOrder
        || !matches!(p.integrator, Integrator::Explicit | Integrator::Auto)
    {
        return Err("tetrahedral solve requires a single explicit 3D scalar field, no_flux and no grid region".into());
    }
    let eq = &p.equations[0];
    let Scalar::Const(source) = eq.source else {
        return Err("expected constant forcing on tetrahedra".into());
    };
    let mut diffusivity = 0.;
    for term in &eq.terms {
        match term {
            Term::Diffusion {
                scale: Scalar::Const(a),
                coefficient: Scalar::Const(k),
                field: 0,
            } if *a >= 0. && *k >= 0. => diffusivity += a * k,
            _ => return Err("expected uniform self-diffusion on tetrahedra".into()),
        }
    }
    if !diffusivity.is_finite() || !source.is_finite() {
        return Err("non-finite heat coefficients".into());
    }
    let mut values = Vec::with_capacity(points.len());
    for (i, &point) in points.iter().enumerate() {
        for (k, &x) in point.iter().enumerate() {
            let lo = p.grid.origin[k];
            let hi = lo + p.grid.spacing[k] * p.grid.shape[k] as f64;
            let eps = 64. * f64::EPSILON * lo.abs().max(hi.abs());
            if !x.is_finite() || x < lo - eps || x > hi + eps {
                return Err(format!("node {i} outside the declared box"));
            }
        }
        // A single sample with zero offsets evaluates x exactly at the node.
        let grid = Grid {
            dim: 3,
            shape: [1; 3],
            origin: point,
            spacing: [0.; 3],
            periodic: false,
        };
        let state = State {
            grid: &grid,
            mask: None,
            time: 0.,
            fields: &[],
        };
        values.push(state.value(&p.fields[0].initial, 0)?);
    }
    let op = Operator::build(points, elements, diffusivity)?;
    let volume = sum(op.mass.iter().copied());
    let integral = |v: &[f64]| sum(v.iter().zip(&op.mass).map(|(x, m)| x * m));
    let initial_integral = integral(&values);
    let dt = checked_step(
        p.duration.min(p.max_dt.unwrap_or(p.duration)),
        op.rate,
        p.courant,
        p.fixed_dt,
    )?;
    let count = p.duration / dt;
    if !count.is_finite() || count > 10_000_000. {
        return Err(
            "tetrahedral timestep would require over ten million steps; check element quality"
                .into(),
        );
    }
    // Avoid a spurious eighth step for a 70 ms horizon with 10 ms steps.
    let rounded = count.round();
    let steps = if rounded >= 1. && (count - rounded).abs() <= 8. * f64::EPSILON * rounded {
        rounded
    } else {
        count.ceil()
    } as usize;
    let mut tmp = vec![0.; values.len()];
    let mut next = tmp.clone();
    for s in 0..steps {
        let h = if s + 1 == steps {
            p.duration - s as f64 * dt
        } else {
            dt
        };
        op.stage(&values, &mut tmp, source, h);
        op.stage(&tmp, &mut next, source, h);
        for (v, &y) in values.iter_mut().zip(&next) {
            *v = 0.5 * *v + 0.5 * y;
            if !v.is_finite() {
                return Err(format!("non-finite temperature at step {}", s + 1));
            }
        }
    }
    let integral = integral(&values);
    if ![initial_integral, integral, volume, integral / volume]
        .into_iter()
        .all(f64::is_finite)
    {
        return Err("non-finite volume or integral".into());
    }
    Ok(TetSolution {
        steps,
        values,
        volumes: op.mass,
        volume,
        integral,
        initial_integral,
        max_courant: op.rate * dt,
    })
}

//! Groundwater head in a confined aquifer and the 1-D elastic
//! (seismic) wave equation.
//!
//! Coordinates and time are caller-chosen (SI in crate-level terms):
//! head in metres, conductivity in m/s, spacing in metres, time in seconds.
//! Standard library only.

use std::error::Error;
use std::fmt;

/// Errors from the earth module.
#[derive(Clone, Debug, PartialEq)]
pub enum EarthError {
    InvalidInput(String),
    NonFinite(String),
}

impl fmt::Display for EarthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) | Self::NonFinite(msg) => write!(f, "{msg}"),
        }
    }
}

impl Error for EarthError {}

/// Result alias for the earth module.
pub type EarthResult<T> = Result<T, EarthError>;

fn invalid(msg: &str) -> EarthError {
    EarthError::InvalidInput(msg.to_string())
}

/// Darcy flux q = -k dh/dx (specific discharge, in units of k times
/// head per length). dh_dx is the head gradient along +x, so flow runs
/// from high head to low head.
pub fn darcy_flux(conductivity: f64, dh_dx: f64) -> f64 {
    -conductivity * dh_dx
}

/// Steady head in a confined 1-D aquifer between two Dirichlet heads.
///
/// nx is the number of nodes including both boundaries; node 0 has head
/// head_left and node nx - 1 has head head_right. conductivity may be
/// given per cell (nx - 1 values, one between each pair of neighbouring
/// nodes), per node (nx values; the face conductivity between two nodes
/// is their harmonic mean), or as a single constant.
///
/// The discretisation is finite-volume: in steady state the discharge is
/// the same through every face, so the head drop across a face is
/// q dx / k_face and the (uniform) q follows from the total head drop.
/// Solving the face balances directly is exactly the tridiagonal
/// finite-volume system for this geometry, without iteration.
pub fn solve_head_1d(
    head_left: f64,
    head_right: f64,
    conductivity: &[f64],
    nx: usize,
    dx: f64,
) -> EarthResult<Vec<f64>> {
    if nx < 2 {
        return Err(invalid("nx must be at least 2"));
    }
    if !dx.is_finite() || dx <= 0.0 {
        return Err(invalid("dx must be positive and finite"));
    }
    if !head_left.is_finite() || !head_right.is_finite() {
        return Err(invalid("boundary heads must be finite"));
    }
    if conductivity.is_empty() || conductivity.iter().any(|k| !k.is_finite() || *k <= 0.0) {
        return Err(invalid(
            "conductivities must be non-empty, positive and finite",
        ));
    }
    let faces: Vec<f64> = if conductivity.len() == 1 {
        vec![conductivity[0]; nx - 1]
    } else if conductivity.len() == nx - 1 {
        conductivity.to_vec()
    } else if conductivity.len() == nx {
        (0..nx - 1)
            .map(|i| {
                let (a, b) = (conductivity[i], conductivity[i + 1]);
                2.0 * a * b / (a + b)
            })
            .collect()
    } else {
        return Err(invalid(
            "conductivity length must be 1, nx - 1 (per cell) or nx (per node)",
        ));
    };
    let resistance: f64 = faces.iter().map(|k| dx / k).sum();
    let q = -(head_right - head_left) / resistance;
    let mut heads = Vec::with_capacity(nx);
    heads.push(head_left);
    for i in 0..nx - 1 {
        let next = heads[i] - q * dx / faces[i];
        heads.push(next);
    }
    heads[nx - 1] = head_right;
    if heads.iter().any(|h| !h.is_finite()) {
        return Err(EarthError::NonFinite(
            "steady head became non-finite".to_string(),
        ));
    }
    Ok(heads)
}

/// Discharge through every face of a solved head field, using per-cell
/// (face) conductivities. Provided so callers can check continuity.
pub fn face_fluxes(heads: &[f64], face_conductivity: &[f64], dx: f64) -> Vec<f64> {
    if heads.len() < 2 || face_conductivity.len() != heads.len() - 1 || dx <= 0.0 {
        return Vec::new();
    }
    (0..heads.len() - 1)
        .map(|i| darcy_flux(face_conductivity[i], (heads[i + 1] - heads[i]) / dx))
        .collect()
}

/// Solve the elastic wave equation u_tt = c^2 u_xx on nx equally spaced
/// points (spacing dx) with fixed (zero) ends, by leapfrog time stepping.
///
/// source is the initial displacement (length nx, initial velocity zero),
/// wave_speed is c, dt the time step and steps the number of steps to
/// advance. Returns the displacement after steps steps.
///
/// The Courant number r = c dt / dx should satisfy r <= 1 for stability.
/// Larger values are not rejected up front: the scheme is run and an
/// Err(NonFinite) is returned as soon as a non-finite value appears, so an
/// unstable run is detectable rather than silently wrong.
pub fn wave1d_displacement(
    nx: usize,
    dx: f64,
    dt: f64,
    steps: usize,
    wave_speed: f64,
    source: &[f64],
) -> EarthResult<Vec<f64>> {
    if nx < 3 {
        return Err(invalid("nx must be at least 3 for a wave grid"));
    }
    if source.len() != nx {
        return Err(invalid("source length must equal nx"));
    }
    if !dx.is_finite() || dx <= 0.0 || !dt.is_finite() || dt <= 0.0 {
        return Err(invalid("dx and dt must be positive and finite"));
    }
    if !wave_speed.is_finite() || wave_speed <= 0.0 {
        return Err(invalid("wave_speed must be positive and finite"));
    }
    if source.iter().any(|v| !v.is_finite()) {
        return Err(invalid("source must be finite"));
    }
    let r = wave_speed * dt / dx;
    let r2 = r * r;
    let laplacian = |u: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; nx];
        for i in 1..nx - 1 {
            out[i] = u[i + 1] - 2.0 * u[i] + u[i - 1];
        }
        out
    };
    let mut prev = source.to_vec();
    prev[0] = 0.0;
    prev[nx - 1] = 0.0;
    {
        let lap = laplacian(&prev);
        for i in 1..nx - 1 {
            prev[i] += 0.5 * r2 * lap[i];
        }
    }
    let mut cur = prev.clone();
    cur.copy_from_slice(source);
    cur[0] = 0.0;
    cur[nx - 1] = 0.0;
    for _ in 0..steps {
        let lap = laplacian(&cur);
        let mut next = vec![0.0; nx];
        for i in 1..nx - 1 {
            next[i] = 2.0 * cur[i] - prev[i] + r2 * lap[i];
        }
        if next.iter().any(|v| !v.is_finite()) {
            return Err(EarthError::NonFinite(
                "wave solution became non-finite (unstable Courant number?)".to_string(),
            ));
        }
        prev = cur;
        cur = next;
    }
    Ok(cur)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_conductivity_gives_linear_head() {
        let heads = solve_head_1d(10.0, 4.0, &[2.0], 11, 1.0).unwrap();
        assert_eq!(heads.len(), 11);
        for (i, h) in heads.iter().enumerate() {
            let expected = 10.0 - 0.6 * i as f64;
            assert!((h - expected).abs() < 1e-12, "node {i}: {h} vs {expected}");
        }
        for i in 0..10 {
            let q = darcy_flux(2.0, (heads[i + 1] - heads[i]) / 1.0);
            assert!((q - 1.2).abs() < 1e-12, "flux {i}: {q}");
        }
    }

    #[test]
    fn layered_conductivity_flux_is_continuous() {
        let mut k_cells = vec![1.0; 10];
        k_cells.extend(vec![0.1; 10]);
        let dx = 0.5;
        let heads = solve_head_1d(10.0, 0.0, &k_cells, 21, dx).unwrap();
        let fluxes = face_fluxes(&heads, &k_cells, dx);
        assert_eq!(fluxes.len(), 20);
        let q0 = fluxes[0];
        for (i, q) in fluxes.iter().enumerate() {
            assert!((q - q0).abs() < 1e-12, "face {i}: {q} vs {q0}");
        }
        let drop_hi = heads[0] - heads[1];
        let drop_lo = heads[19] - heads[20];
        let ratio = drop_lo / drop_hi;
        assert!((ratio - 10.0).abs() < 1e-9, "drop ratio {ratio}");
        assert!(drop_lo > drop_hi);
        let mid = heads[10];
        assert!(
            (mid - (10.0 - 10.0 * 5.0 / 55.0)).abs() < 1e-12,
            "mid {mid}"
        );
    }

    #[test]
    fn nodal_conductivity_uses_harmonic_mean_faces() {
        let mut k_nodes = vec![1.0; 11];
        k_nodes.extend(vec![0.1; 11]);
        let heads = solve_head_1d(5.0, 1.0, &k_nodes, 22, 1.0).unwrap();
        let faces: Vec<f64> = (0..21)
            .map(|i| 2.0 * k_nodes[i] * k_nodes[i + 1] / (k_nodes[i] + k_nodes[i + 1]))
            .collect();
        let fluxes = face_fluxes(&heads, &faces, 1.0);
        for (i, q) in fluxes.iter().enumerate() {
            assert!((q - fluxes[0]).abs() < 1e-12, "face {i}: {q}");
        }
    }

    #[test]
    fn head_rejects_bad_inputs() {
        assert!(solve_head_1d(1.0, 0.0, &[1.0], 1, 1.0).is_err());
        assert!(solve_head_1d(1.0, 0.0, &[-1.0], 5, 1.0).is_err());
        assert!(solve_head_1d(1.0, 0.0, &[1.0, 2.0], 5, 1.0).is_err());
        assert!(solve_head_1d(1.0, 0.0, &[1.0], 5, 0.0).is_err());
    }

    fn gaussian_pulse(nx: usize, centre: usize, width: f64) -> Vec<f64> {
        (0..nx)
            .map(|i| {
                let d = i as f64 - centre as f64;
                (-d * d / (2.0 * width * width)).exp()
            })
            .collect()
    }

    #[test]
    fn wave_is_stable_at_cfl_half() {
        let nx = 201;
        let dx = 1.0;
        let c = 3000.0;
        let dt = 0.5 * dx / c;
        let src = gaussian_pulse(nx, 60, 4.0);
        let amp0 = src.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for steps in [10usize, 100, 300] {
            let u = wave1d_displacement(nx, dx, dt, steps, c, &src).unwrap();
            assert!(u.iter().all(|v| v.is_finite()));
            let amp = u.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(amp <= 1.05 * amp0 + 1e-12, "steps {steps}: amp {amp}");
            let e: f64 = u.iter().map(|v| v * v).sum();
            let e0: f64 = src.iter().map(|v| v * v).sum();
            assert!(e < 2.0 * e0, "steps {steps}: energy {e} vs {e0}");
        }
    }

    #[test]
    fn wavefront_moves_at_about_wave_speed() {
        let nx = 401;
        let dx = 1.0;
        let c = 1000.0;
        let dt = 0.5 * dx / c;
        let centre = 100usize;
        let src = gaussian_pulse(nx, centre, 3.0);
        let steps = 120usize;
        let u = wave1d_displacement(nx, dx, dt, steps, c, &src).unwrap();
        let t = steps as f64 * dt;
        let expected = centre as f64 + c * t / dx;
        let (peak_i, _) =
            (centre..nx)
                .map(|i| (i, u[i]))
                .fold((centre, f64::NEG_INFINITY), |best, cand| {
                    if cand.1 > best.1 { cand } else { best }
                });
        let shift_cells = (peak_i as f64 - expected).abs();
        assert!(
            shift_cells <= 3.0,
            "peak at {peak_i}, expected near {expected}"
        );
    }

    #[test]
    fn wave_blows_up_at_cfl_one_and_a_half() {
        let nx = 201;
        let dx = 1.0;
        let c = 1000.0;
        let dt = 1.5 * dx / c;
        let src = gaussian_pulse(nx, 100, 3.0);
        let result = wave1d_displacement(nx, dx, dt, 400, c, &src);
        match result {
            Err(EarthError::NonFinite(_)) => {}
            Ok(u) => {
                let amp = u.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                assert!(
                    !amp.is_finite() || amp > 100.0,
                    "expected blow-up at CFL 1.5, got {amp}"
                );
            }
            Err(e) => panic!("unexpected error kind: {e}"),
        }
    }
}

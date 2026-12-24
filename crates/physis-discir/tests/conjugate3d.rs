//! Three-dimensional conjugate heat transfer: a hot steel sphere in cold water.
//!
//! The transient check runs the fully coupled 3D conduction problem on a cube
//! with adiabatic walls and confirms that the flux-form scheme conserves thermal
//! energy to round-off.
//!
//! The steady-state check uses the same geometry and materials but holds the
//! inner core at `T_hot` and the far shell at the analytic far-field profile.
//! With constant conductivity in each material, the radial steady state obeys
//! `d/dr(r² dT/dr) = 0` in every region, so
//!
//! ```text
//! T(r) = A + B/r
//! ```
//!
//! in the steel and again in the water. Continuity of temperature and of
//! `k dT/dr` at the sphere radius `r1` gives the series resistance
//!
//! ```text
//! S = (1/r0 - 1/r1)/k_steel + (1/r1 - 1/r2)/k_water,
//! Q = 4*pi*(T_hot - T_cold)/S.
//! ```
//!
//! A Cartesian grid represents the spherical regions as sets of cells, so the
//! analytic reference uses the volume-equivalent radius of each voxel set. That
//! removes the leading `O(dx)` staircase offset and isolates the finite-volume
//! discretisation error, which shrinks as the grid is refined.
//!
//! The steady state is found by solving the discrete conduction operator with
//! conjugate gradients. The operator is the same face-conductance stencil used
//! by `face_fluxes3d`; the interface flux is then measured with the library's
//! own flux routine.

use physis_discir::*;
use std::f64::consts::PI;

/// Side length of the cubic domain, in metres.
const EXTENT: f64 = 1.0;
/// Radius of the hot inner core held at `HOT`.
const CORE_RADIUS: f64 = 0.05;
/// Radius of the steel sphere.
const SPHERE_RADIUS: f64 = 0.15;
/// Radius of the spherical far-field boundary held at the analytic profile.
const FAR_RADIUS: f64 = 0.35;
/// Temperature of the hot core, in kelvin.
const HOT: f64 = 600.0;
/// Temperature of the cold far field, in kelvin.
const COLD: f64 = 293.15;
/// Radius at which the steady-state profile is compared with the analytic 1/r
/// solution. It sits midway through the water shell, 10 cm from the interface.
const MEASURE_RADIUS: f64 = 0.25;
/// Grids used for the resolution study.
const RESOLUTIONS: [usize; 2] = [48, 64];
/// Transient grid; odd spacing is not required here because the sphere is large
/// enough to cover several cells at this resolution.
const TRANSIENT_N: usize = 32;
/// Number of fixed steps in the transient conservation run.
const TRANSIENT_STEPS: usize = 20;

/// The analytic piecewise `A + B/r` steady solution.
#[derive(Clone, Copy, Debug)]
struct Analytic {
    r0: f64,
    r1: f64,
    r2: f64,
    k_steel: f64,
    k_water: f64,
    heat_over_4pi: f64,
}

impl Analytic {
    fn new(r0: f64, r1: f64, r2: f64, k_steel: f64, k_water: f64) -> Self {
        let resistance = (1.0 / r0 - 1.0 / r1) / k_steel + (1.0 / r1 - 1.0 / r2) / k_water;
        Self {
            r0,
            r1,
            r2,
            k_steel,
            k_water,
            heat_over_4pi: (HOT - COLD) / resistance,
        }
    }

    fn temperature(&self, r: f64) -> f64 {
        if r <= self.r0 {
            HOT
        } else if r <= self.r1 {
            HOT - self.heat_over_4pi * (1.0 / r - 1.0 / self.r0) / self.k_steel
        } else {
            COLD + self.heat_over_4pi * (1.0 / r - 1.0 / self.r2) / self.k_water
        }
    }

    fn total_heat_flow(&self) -> f64 {
        4.0 * PI * self.heat_over_4pi
    }
}

fn harmonic_mean(a: f64, b: f64) -> f64 {
    let sum = a + b;
    if sum > 0.0 { 2.0 * a * b / sum } else { 0.0 }
}

fn volume_equivalent_radius(cells: usize, h: f64) -> f64 {
    (3.0 * cells as f64 / (4.0 * PI)).cbrt() * h
}

/// Steady-state measurement at one grid resolution.
#[derive(Clone, Copy, Debug)]
struct SteadyResult {
    resolution: usize,
    dx: f64,
    measure_radius: f64,
    temperature_error: f64,
    temperature_error_relative_to_span: f64,
    temperature_error_relative_to_local: f64,
    interface_heat_flow: f64,
    analytic_heat_flow: f64,
    interface_heat_flow_relative_error: f64,
    interface_flux: f64,
    analytic_interface_flux: f64,
    max_step_change: f64,
    cg_iterations: usize,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Solves the steady conjugate conduction problem on an `n³` grid.
fn solve_steady(n: usize) -> SteadyResult {
    let h = EXTENT / n as f64;
    let grid = Grid3D::new(
        -0.5 * EXTENT,
        -0.5 * EXTENT,
        -0.5 * EXTENT,
        0.5 * EXTENT,
        0.5 * EXTENT,
        0.5 * EXTENT,
        n,
        n,
        n,
    )
    .expect("the test grid is valid");
    let steel = Material::steel();
    let water = Material::water();
    let k_steel = steel.conductivity();
    let k_water = water.conductivity();

    let total = n * n * n;
    let mut radius = vec![0.0f64; total];
    let mut conductivity = vec![0.0f64; total];
    let mut clamped = vec![false; total];
    let mut core_cells = 0usize;
    let mut steel_cells = 0usize;
    let mut enclosed_cells = 0usize;

    for (i, j, k) in grid.iter_cells() {
        let [x, y, z] = grid.cell_center(i, j, k);
        let r = (x * x + y * y + z * z).sqrt();
        let flat = grid.flat_index(i, j, k);
        radius[flat] = r;
        conductivity[flat] = if r <= SPHERE_RADIUS { k_steel } else { k_water };
        clamped[flat] = r <= CORE_RADIUS || r >= FAR_RADIUS;
        if r <= CORE_RADIUS {
            core_cells += 1;
        }
        if r <= SPHERE_RADIUS {
            steel_cells += 1;
        }
        if r < FAR_RADIUS {
            enclosed_cells += 1;
        }
    }

    let r0 = volume_equivalent_radius(core_cells, h);
    let r1 = volume_equivalent_radius(steel_cells, h);
    let r2 = volume_equivalent_radius(enclosed_cells, h);
    let analytic = Analytic::new(r0, r1, r2, k_steel, k_water);

    // Assemble the SPD conduction operator over the unclamped cells. A face
    // conductance is the harmonic mean of the two cell conductivities, exactly
    // as in `face_fluxes3d`.
    let mut active_cells = Vec::new();
    let mut position = vec![usize::MAX; total];
    for (i, j, k) in grid.iter_cells() {
        let flat = grid.flat_index(i, j, k);
        if !clamped[flat] {
            position[flat] = active_cells.len();
            active_cells.push((i, j, k));
        }
    }
    let unknown = active_cells.len();
    let mut diagonal = vec![0.0f64; unknown];
    let mut rhs = vec![0.0f64; unknown];
    let mut neighbours: Vec<[(usize, f64); 6]> = Vec::with_capacity(unknown);
    let offsets: [(isize, isize, isize); 6] = [
        (-1, 0, 0),
        (1, 0, 0),
        (0, -1, 0),
        (0, 1, 0),
        (0, 0, -1),
        (0, 0, 1),
    ];

    for (slot, &(i, j, k)) in active_cells.iter().enumerate() {
        let flat = grid.flat_index(i, j, k);
        let mut faces = [(0usize, 0.0f64); 6];
        for (face, (di, dj, dk)) in offsets.iter().enumerate() {
            let ni = (i as isize + di) as usize;
            let nj = (j as isize + dj) as usize;
            let nk = (k as isize + dk) as usize;
            let nflat = grid.flat_index(ni, nj, nk);
            let conductance = harmonic_mean(conductivity[flat], conductivity[nflat]);
            diagonal[slot] += conductance;
            if clamped[nflat] {
                rhs[slot] += conductance * analytic.temperature(radius[nflat]);
            }
            faces[face] = (nflat, conductance);
        }
        neighbours.push(faces);
    }

    let apply = |vector: &[f64], out: &mut [f64]| {
        for slot in 0..unknown {
            let mut value = diagonal[slot] * vector[slot];
            for &(nflat, conductance) in &neighbours[slot] {
                let neighbour = position[nflat];
                if neighbour != usize::MAX {
                    value -= conductance * vector[neighbour];
                }
            }
            out[slot] = value;
        }
    };

    // Start from the analytic profile: the remaining correction is only the
    // discretisation error, so the Krylov solve converges quickly.
    let mut solution: Vec<f64> = active_cells
        .iter()
        .map(|&(i, j, k)| analytic.temperature(radius[grid.flat_index(i, j, k)]))
        .collect();
    let mut operator_solution = vec![0.0f64; unknown];
    apply(&solution, &mut operator_solution);
    let mut residual: Vec<f64> = rhs
        .iter()
        .zip(&operator_solution)
        .map(|(b, ax)| b - ax)
        .collect();
    let mut direction = residual.clone();
    let mut residual_norm_squared = dot(&residual, &residual);
    let rhs_norm = dot(&rhs, &rhs).sqrt();
    let tolerance = 1e-10 * rhs_norm.max(1.0);
    let mut iterations = 0;

    while residual_norm_squared.sqrt() > tolerance && iterations < 5_000 {
        apply(&direction, &mut operator_solution);
        let curvature = dot(&direction, &operator_solution);
        assert!(curvature > 0.0, "the conduction operator must be SPD");
        let step = residual_norm_squared / curvature;
        for slot in 0..unknown {
            solution[slot] += step * direction[slot];
            residual[slot] -= step * operator_solution[slot];
        }
        let next_norm_squared = dot(&residual, &residual);
        let beta = next_norm_squared / residual_norm_squared;
        for slot in 0..unknown {
            direction[slot] = residual[slot] + beta * direction[slot];
        }
        residual_norm_squared = next_norm_squared;
        iterations += 1;
    }
    assert!(
        residual_norm_squared.sqrt() <= tolerance,
        "steady-state solve did not converge in {iterations} iterations"
    );

    let mut field = Scalar3D::cell(grid.clone());
    field.set_bounds(Bounds3D::neumann());
    for (i, j, k) in grid.iter_cells() {
        let flat = grid.flat_index(i, j, k);
        let value = if clamped[flat] {
            analytic.temperature(radius[flat])
        } else {
            solution[position[flat]]
        };
        field.set_value(i, j, k, value);
    }

    // Build the library model with the same piecewise conductivities.
    let mut capacity = Scalar3D::cell(grid.clone());
    let mut diffusivity = Scalar3D::cell(grid.clone());
    for (i, j, k) in grid.iter_cells() {
        let flat = grid.flat_index(i, j, k);
        let (material_k, material_capacity) = if radius[flat] <= SPHERE_RADIUS {
            (k_steel, steel.volumetric_heat_capacity())
        } else {
            (k_water, water.volumetric_heat_capacity())
        };
        capacity.set_value(i, j, k, material_capacity);
        diffusivity.set_value(i, j, k, material_k / material_capacity);
    }
    let velocity = FaceVector3D::zero(&grid);
    let model = AdvectionDiffusion3D::from_fields(velocity, diffusivity)
        .with_capacity(capacity)
        .with_bounds(Bounds3D::neumann());

    // Confirm the solved field is a fixed point of the library's own transport
    // step on the unclamped cells. The clamped cells are held fixed, so a
    // single Euler step isolates the residual of the conduction operator.
    let mut euler = model.clone();
    euler.time = TimeScheme::Euler;
    let check = field
        .advance(&euler, 1.0)
        .expect("the diagnostic step is valid");
    let mut max_step_change = 0.0f64;
    for (i, j, k) in grid.iter_cells() {
        let flat = grid.flat_index(i, j, k);
        if !clamped[flat] {
            let change = (check.state.value(i as isize, j as isize, k as isize)
                - field.value(i as isize, j as isize, k as isize))
            .abs();
            max_step_change = max_step_change.max(change);
        }
    }

    // Temperature error on a shell of cells one cell wide around the radius.
    let mut error_cells = 0usize;
    let mut max_error = 0.0f64;
    let mut max_relative_local = 0.0f64;
    for (i, j, k) in grid.iter_cells() {
        let flat = grid.flat_index(i, j, k);
        if (radius[flat] - MEASURE_RADIUS).abs() <= 0.5 * h {
            let exact = analytic.temperature(radius[flat]);
            let error = (field.value(i as isize, j as isize, k as isize) - exact).abs();
            max_error = max_error.max(error);
            max_relative_local = max_relative_local.max(error / (exact - COLD));
            error_cells += 1;
        }
    }
    assert!(error_cells > 0, "the measurement shell must contain cells");

    // Total heat flow across the steel/water interface, measured by the
    // library's face fluxes and oriented out of the steel.
    let fluxes = face_fluxes3d(&field, &model);
    let mut interface_heat_flow = 0.0;
    for (i, j, k) in grid.iter_cells() {
        let here_steel = radius[grid.flat_index(i, j, k)] <= SPHERE_RADIUS;
        let mut account = |ni: usize, nj: usize, nk: usize, flux: f64| {
            let there_steel = radius[grid.flat_index(ni, nj, nk)] <= SPHERE_RADIUS;
            if here_steel != there_steel {
                let outward = if here_steel { flux } else { -flux };
                interface_heat_flow += outward * h * h;
            }
        };
        if i + 1 < n {
            account(i + 1, j, k, fluxes.x_at(i + 1, j, k));
        }
        if j + 1 < n {
            account(i, j + 1, k, fluxes.y_at(i, j + 1, k));
        }
        if k + 1 < n {
            account(i, j, k + 1, fluxes.z_at(i, j, k + 1));
        }
    }

    let analytic_heat_flow = analytic.total_heat_flow();
    let interface_area = 4.0 * PI * r1 * r1;
    SteadyResult {
        resolution: n,
        dx: h,
        measure_radius: MEASURE_RADIUS,
        temperature_error: max_error,
        temperature_error_relative_to_span: max_error / (HOT - COLD),
        temperature_error_relative_to_local: max_relative_local,
        interface_heat_flow,
        analytic_heat_flow,
        interface_heat_flow_relative_error: (interface_heat_flow - analytic_heat_flow).abs()
            / analytic_heat_flow,
        interface_flux: interface_heat_flow / interface_area,
        analytic_interface_flux: analytic_heat_flow / interface_area,
        max_step_change,
        cg_iterations: iterations,
    }
}

fn print_steady(result: &SteadyResult) {
    println!(
        "conjugate 3d steady: n={:3} dx={:.4} CG={} r={:.3} m, max library step change {:.2e} K",
        result.resolution,
        result.dx,
        result.cg_iterations,
        result.measure_radius,
        result.max_step_change
    );
    println!(
        "  temperature: max error {:.3e} K; relative to span {:.3e}, relative to local rise {:.3e}",
        result.temperature_error,
        result.temperature_error_relative_to_span,
        result.temperature_error_relative_to_local
    );
    println!(
        "  interface heat flow: {:.3} W vs analytic {:.3} W (rel {:.3e}); flux {:.1} vs {:.1} W/m2",
        result.interface_heat_flow,
        result.analytic_heat_flow,
        result.interface_heat_flow_relative_error,
        result.interface_flux,
        result.analytic_interface_flux
    );
}

#[test]
fn adiabatic_hot_sphere_conserves_energy() {
    let n = TRANSIENT_N;
    let grid = Grid3D::new(
        -0.5 * EXTENT,
        -0.5 * EXTENT,
        -0.5 * EXTENT,
        0.5 * EXTENT,
        0.5 * EXTENT,
        0.5 * EXTENT,
        n,
        n,
        n,
    )
    .expect("the test grid is valid");
    let steel = Material::steel();
    let water = Material::water();
    let sphere = Region3D::sphere(&grid, [0.0, 0.0, 0.0], SPHERE_RADIUS);
    assert!(sphere.count() > 100, "the 3D sphere must be well populated");

    let mut capacity = HeatCapacity3D::zeroed(&grid);
    capacity.assign(&sphere, &steel);
    capacity.assign(&sphere.complement(), &water);

    let mut temperature = Scalar3D::constant(grid.clone(), Location3D::Cell, COLD);
    temperature.set_bounds(Bounds3D::neumann());
    for (i, j, k) in sphere.cells() {
        temperature.set_value(i, j, k, HOT);
    }

    let mut diffusivity = Scalar3D::cell(grid.clone());
    for (i, j, k) in grid.iter_cells() {
        let conductivity = if sphere.contains(i, j, k) {
            steel.conductivity()
        } else {
            water.conductivity()
        };
        let cell_capacity = capacity.at(i as isize, j as isize, k as isize);
        diffusivity.set_value(i, j, k, conductivity / cell_capacity);
    }
    let velocity = FaceVector3D::zero(&grid);
    let model = AdvectionDiffusion3D::from_fields(velocity, diffusivity)
        .with_capacity(capacity.field().clone())
        .with_bounds(Bounds3D::neumann());

    let hot_before = {
        let mut sum = 0.0;
        for (i, j, k) in sphere.cells() {
            sum += temperature.value(i as isize, j as isize, k as isize);
        }
        sum / sphere.count() as f64
    };
    let fluid = sphere.complement();
    let cold_before = {
        let mut sum = 0.0;
        for (i, j, k) in fluid.cells() {
            sum += temperature.value(i as isize, j as isize, k as isize);
        }
        sum / fluid.count() as f64
    };

    let control = CflControl3D::default();
    let dt = control
        .clamp_dt(1.0e9, &model)
        .expect("the conduction model has a finite stability limit");
    let mut ledger = ConservationLedger3D::new();
    ledger.begin_energy(&temperature, &capacity);
    for _ in 0..TRANSIENT_STEPS {
        let step = temperature.advance(&model, dt).expect("the step is stable");
        ledger.account_flux(&step.fluxes, dt);
        temperature = step.state;
    }
    let report = ledger.finish(None, Some((&temperature, &capacity)));

    let hot_after = {
        let mut sum = 0.0;
        for (i, j, k) in sphere.cells() {
            sum += temperature.value(i as isize, j as isize, k as isize);
        }
        sum / sphere.count() as f64
    };
    let cold_after = {
        let mut sum = 0.0;
        for (i, j, k) in fluid.cells() {
            sum += temperature.value(i as isize, j as isize, k as isize);
        }
        sum / fluid.count() as f64
    };

    println!(
        "conjugate 3d transient: n={n} steps={TRANSIENT_STEPS} dt={dt:.3} s, \
         energy drift {:.3e} J (relative {:.3e})",
        report.energy_drift,
        report.energy_drift_relative()
    );
    println!(
        "  sphere mean {hot_before:.3} K -> {hot_after:.3} K, fluid mean {cold_before:.3} K -> {cold_after:.3} K"
    );

    // Adiabatic walls: nothing crosses the boundary.
    assert_eq!(report.energy_in, 0.0);
    assert_eq!(report.energy_out, 0.0);
    assert!(
        report.energy_drift_relative() < 1e-9,
        "energy drift {:e} exceeds 1e-9",
        report.energy_drift_relative()
    );
    // The hot sphere loses energy to the cold water.
    assert!(hot_after < hot_before);
    assert!(cold_after > cold_before);
}

#[test]
fn steady_conjugate_sphere_matches_analytic_at_radius() {
    let fine = solve_steady(RESOLUTIONS[1]);
    print_steady(&fine);

    assert_eq!(fine.measure_radius, MEASURE_RADIUS);
    assert!(
        fine.max_step_change < 1e-4,
        "the steady state should be a fixed point of the library step, moved by {:e} K",
        fine.max_step_change
    );
    // Away from the interface the discrete 1/r profile agrees with the analytic
    // solution to better than 1% under both normalisations.
    assert!(
        fine.temperature_error_relative_to_span < 0.01,
        "temperature error {:.3e} relative to span exceeds 1%",
        fine.temperature_error_relative_to_span
    );
    assert!(
        fine.temperature_error_relative_to_local < 0.01,
        "temperature error {:.3e} relative to local rise exceeds 1%",
        fine.temperature_error_relative_to_local
    );
    // The harmonic-mean interface conductance reproduces the analytic flux.
    assert!(
        fine.interface_heat_flow_relative_error < 0.01,
        "interface heat flow error {:.3e} exceeds 1%",
        fine.interface_heat_flow_relative_error
    );
    assert!(
        fine.interface_flux > 0.0,
        "heat must flow out of the hot sphere"
    );
}

#[test]
fn steady_error_shrinks_with_resolution() {
    let coarse = solve_steady(RESOLUTIONS[0]);
    let fine = solve_steady(RESOLUTIONS[1]);
    print_steady(&coarse);
    print_steady(&fine);

    let temperature_order = (coarse.temperature_error / fine.temperature_error).log2()
        / (RESOLUTIONS[1] as f64 / RESOLUTIONS[0] as f64).log2();
    println!(
        "  resolution trend: temperature error {:.3e} -> {:.3e} (ratio {:.2}, order {:.2}); \
         interface flux error {:.3e} -> {:.3e} (ratio {:.2})",
        coarse.temperature_error,
        fine.temperature_error,
        coarse.temperature_error / fine.temperature_error,
        temperature_order,
        coarse.interface_heat_flow_relative_error,
        fine.interface_heat_flow_relative_error,
        coarse.interface_heat_flow_relative_error / fine.interface_heat_flow_relative_error
    );

    assert!(
        fine.temperature_error < coarse.temperature_error,
        "temperature error should shrink with resolution"
    );
    assert!(
        fine.interface_heat_flow_relative_error < coarse.interface_heat_flow_relative_error,
        "interface flux error should shrink with resolution"
    );
    assert!(
        fine.temperature_error_relative_to_local < 0.01,
        "the refined temperature error should be below 1%"
    );
    assert!(
        fine.interface_heat_flow_relative_error < 0.01,
        "the refined interface flux error should be below 1%"
    );
}

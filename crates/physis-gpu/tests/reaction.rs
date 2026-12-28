//! Device pointwise reaction step against a float64 CPU reference.
//!
//! The reference follows `physis-cli`'s operator split exactly: explicit Euler
//! diffusion with clamped Neumann walls (or a Dirichlet ghost for a
//! fixed-concentration wall), the capillary wall exchange using the
//! pre-diffusion value, and the implicit Michaelis–Menten root in every region
//! cell with the products advanced by the same extent.

use physis_gpu::{Device, Grid, ReactionModel, ReactionSolver};

fn device_or_skip(test: &str) -> Option<(Device, std::sync::MutexGuard<'static, ()>)> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    match Device::new() {
        Ok(device) => Some((device, guard)),
        Err(err) => {
            eprintln!("skipping {test}: no usable GPU adapter ({err})");
            None
        }
    }
}

#[derive(Clone)]
struct Model {
    dx: f64,
    dy: f64,
    diffusivity: f64,
    wall_value: f64,
    permeability: f64,
    km: f64,
    vmax: f64,
    stoichiometry: f64,
    product_deltas: Vec<f64>,
}

impl Model {
    fn gpu(&self, grid: Grid) -> ReactionModel {
        let mut region = vec![0.0; grid.len()];
        for y in 0..grid.height() {
            for x in 0..grid.width() {
                region[grid.index(x, y)] = 1.0;
            }
        }
        ReactionModel {
            dx: self.dx,
            dy: self.dy,
            diffusivity: self.diffusivity,
            wall_value: self.wall_value,
            permeability: self.permeability,
            km: self.km,
            vmax: self.vmax,
            stoichiometry: self.stoichiometry,
            region,
        }
    }
}

struct CpuState {
    substrate: Vec<f64>,
    products: Vec<Vec<f64>>,
}

fn cpu_step(model: &Model, grid: Grid, state: &mut CpuState, dt: f64) -> (f64, f64, f64) {
    let nx = grid.width() as i32;
    let ny = grid.height() as i32;
    let n = |x: i32, y: i32| grid.index(x.clamp(0, nx - 1) as u32, y.clamp(0, ny - 1) as u32);
    let dirichlet = !model.permeability.is_finite();
    let old = state.substrate.clone();
    let mut next = vec![0.0; grid.len()];
    for y in 0..ny {
        for x in 0..nx {
            let idx = n(x, y);
            let value = old[idx];
            let west = if dirichlet && x == 0 {
                2.0 * model.wall_value - value
            } else {
                old[n(x - 1, y)]
            };
            let east = old[n(x + 1, y)];
            let south = old[n(x, y - 1)];
            let north = old[n(x, y + 1)];
            let flux_w = -model.diffusivity * (value - west) / model.dx;
            let flux_e = -model.diffusivity * (east - value) / model.dx;
            let flux_s = -model.diffusivity * (value - south) / model.dy;
            let flux_n = -model.diffusivity * (north - value) / model.dy;
            let divergence = (flux_e - flux_w) / model.dx + (flux_n - flux_s) / model.dy;
            next[idx] = value - dt * divergence;
        }
    }

    let volume = model.dx * model.dy;
    let conductance = 2.0 * model.diffusivity / model.dx;
    let mut inflow = 0.0;
    let mut outflow = 0.0;
    for y in 0..ny {
        let inside = old[n(0, y)];
        let exchanged = if dirichlet {
            // The ghost-filled Laplacian already applied this face flux; it is
            // only reported to the ledger.
            let flux = conductance * (model.wall_value - inside);
            flux * model.dy * dt
        } else {
            let face = (conductance * inside + model.permeability * model.wall_value)
                / (conductance + model.permeability);
            let flux = model.permeability * (model.wall_value - face);
            let exchanged = flux * model.dy * dt;
            next[n(0, y)] += exchanged / volume;
            exchanged
        };
        if exchanged >= 0.0 {
            inflow += exchanged;
        } else {
            outflow -= exchanged;
        }
    }

    let mut consumed = 0.0;
    let mut products = state.products.clone();
    for y in 0..ny {
        for x in 0..nx {
            let idx = n(x, y);
            let c = next[idx];
            if c <= 0.0 {
                continue;
            }
            let a = model.km - c + dt * model.stoichiometry * model.vmax;
            let discriminant = a * a + 4.0 * model.km * c;
            let updated = (0.5 * (-a + discriminant.sqrt())).clamp(0.0, c);
            consumed += (c - updated) * volume;
            let extent = (c - updated) / model.stoichiometry;
            next[idx] = updated;
            for (product, delta) in products.iter_mut().zip(&model.product_deltas) {
                product[idx] = (product[idx] + extent * delta).max(0.0);
            }
        }
    }
    state.substrate = next;
    state.products = products;
    (consumed, inflow, outflow)
}

fn relative(left: f64, right: f64) -> f64 {
    let scale = left.abs().max(right.abs()).max(1.0e-12);
    (left - right).abs() / scale
}

#[test]
fn reaction_step_matches_the_cpu_reference() {
    let Some((device, _guard)) = device_or_skip("reaction_step_matches_the_cpu_reference") else {
        return;
    };
    let grid = Grid::new(16, 16).expect("grid");
    let model = Model {
        dx: 0.01,
        dy: 0.01,
        diffusivity: 1.0e-9,
        wall_value: 0.01,
        permeability: 5.0e-3,
        km: 0.1,
        vmax: 5.0e-4,
        stoichiometry: 6.0,
        product_deltas: vec![-1.0, 6.0, 6.0, 32.0],
    };
    let dt = 0.5 * model.dx * model.dx / model.diffusivity;

    let mut substrate_initial = vec![0.0; grid.len()];
    let mut carbon_initial = vec![0.0; grid.len()];
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let idx = grid.index(x, y);
            substrate_initial[idx] = 0.002 + 0.001 * f64::from(x) / f64::from(grid.width());
            carbon_initial[idx] = 0.001;
        }
    }
    let product_initial = vec![
        carbon_initial.clone(),
        vec![0.0; grid.len()],
        vec![0.0; grid.len()],
        vec![0.0; grid.len()],
    ];

    let mut solver =
        ReactionSolver::new(&device, grid, model.gpu(grid), model.product_deltas.clone())
            .expect("solver");
    solver
        .upload_state(&substrate_initial, &product_initial)
        .expect("upload");

    let mut cpu = CpuState {
        substrate: substrate_initial.clone(),
        products: product_initial.clone(),
    };

    // One step first to check the change tracker against the CPU maximum.
    solver.step(dt).expect("step");
    let mut cpu_consumed = 0.0;
    let mut cpu_inflow = 0.0;
    let mut cpu_outflow = 0.0;
    {
        let (consumed, inflow, outflow) = cpu_step(&model, grid, &mut cpu, dt);
        cpu_consumed += consumed;
        cpu_inflow += inflow;
        cpu_outflow += outflow;
    }
    let change = solver.read_max_change().expect("max change");
    let expected_change = cpu
        .substrate
        .iter()
        .zip(&substrate_initial)
        .map(|(after, before)| (after - before).abs())
        .fold(0.0_f64, f64::max);
    // The device tracker stores the maximum as an `f32` bit pattern, so a
    // large first-step change is resolved to f32 precision.
    assert!(
        relative(change, expected_change) < 1e-7,
        "max change {change:e} disagrees with {expected_change:e}"
    );
    solver.reset_max_change();

    let steps = 199;
    for _ in 0..steps {
        solver.step(dt).expect("step");
        let (consumed, inflow, outflow) = cpu_step(&model, grid, &mut cpu, dt);
        cpu_consumed += consumed;
        cpu_inflow += inflow;
        cpu_outflow += outflow;
    }
    let (substrate, products) = solver.read_state().expect("read state");
    for (index, (gpu_value, cpu_value)) in substrate.iter().zip(&cpu.substrate).enumerate() {
        let tolerance = 1.0e-12 + 1.0e-8 * gpu_value.abs().max(cpu_value.abs());
        assert!(
            (*gpu_value - *cpu_value).abs() < tolerance,
            "substrate cell {index}: GPU {gpu_value:e}, CPU {cpu_value:e}"
        );
    }
    for (plane, (gpu_field, cpu_field)) in products.iter().zip(&cpu.products).enumerate() {
        for (index, (gpu_value, cpu_value)) in gpu_field.iter().zip(cpu_field).enumerate() {
            let tolerance = 1.0e-12 + 1.0e-8 * gpu_value.abs().max(cpu_value.abs());
            assert!(
                (*gpu_value - *cpu_value).abs() < tolerance,
                "product {plane} cell {index}: GPU {gpu_value:e}, CPU {cpu_value:e}"
            );
        }
    }
    let gpu_consumed = solver.read_consumed().expect("consumed");
    assert!(
        relative(gpu_consumed, cpu_consumed) < 1e-8,
        "consumed: GPU {gpu_consumed:e}, CPU {cpu_consumed:e}"
    );
    let (gpu_inflow, gpu_outflow) = solver.read_wall_totals().expect("wall totals");
    assert!(
        relative(gpu_inflow, cpu_inflow) < 1e-8 && relative(gpu_outflow, cpu_outflow) < 1e-8,
        "wall totals: GPU {gpu_inflow:e}/{gpu_outflow:e}, CPU {cpu_inflow:e}/{cpu_outflow:e}"
    );
    assert!(cpu_inflow > 0.0 && cpu_outflow == 0.0);
}

#[test]
fn dirichlet_wall_matches_the_cpu_reference() {
    let Some((device, _guard)) = device_or_skip("dirichlet_wall_matches_the_cpu_reference") else {
        return;
    };
    for (label, initial_level) in [("inflow", 0.002), ("outflow", 0.05)] {
        let grid = Grid::new(16, 16).expect("grid");
        let model = Model {
            dx: 0.01,
            dy: 0.01,
            diffusivity: 1.0e-9,
            wall_value: 0.01,
            permeability: f64::INFINITY,
            km: 0.1,
            vmax: 5.0e-4,
            stoichiometry: 6.0,
            product_deltas: vec![-1.0],
        };
        let dt = 0.5 * model.dx * model.dx / model.diffusivity;
        let mut substrate_initial = vec![0.0; grid.len()];
        for y in 0..grid.height() {
            for x in 0..grid.width() {
                substrate_initial[grid.index(x, y)] = initial_level;
            }
        }
        let product_initial = vec![vec![0.0; grid.len()]];

        let mut solver =
            ReactionSolver::new(&device, grid, model.gpu(grid), model.product_deltas.clone())
                .expect("solver");
        solver
            .upload_state(&substrate_initial, &product_initial)
            .expect("upload");

        let mut cpu = CpuState {
            substrate: substrate_initial.clone(),
            products: product_initial.clone(),
        };
        let steps = 200;
        let mut cpu_consumed = 0.0;
        let mut cpu_inflow = 0.0;
        let mut cpu_outflow = 0.0;
        for _ in 0..steps {
            solver.step(dt).expect("step");
            let (consumed, inflow, outflow) = cpu_step(&model, grid, &mut cpu, dt);
            cpu_consumed += consumed;
            cpu_inflow += inflow;
            cpu_outflow += outflow;
        }

        let (substrate, products) = solver.read_state().expect("read state");
        for (index, (gpu_value, cpu_value)) in substrate.iter().zip(&cpu.substrate).enumerate() {
            let tolerance = 1.0e-12 + 1.0e-8 * gpu_value.abs().max(cpu_value.abs());
            assert!(
                (*gpu_value - *cpu_value).abs() < tolerance,
                "{label}: substrate cell {index}: GPU {gpu_value:e}, CPU {cpu_value:e}"
            );
        }
        for (plane, (gpu_field, cpu_field)) in products.iter().zip(&cpu.products).enumerate() {
            for (index, (gpu_value, cpu_value)) in gpu_field.iter().zip(cpu_field).enumerate() {
                let tolerance = 1.0e-12 + 1.0e-8 * gpu_value.abs().max(cpu_value.abs());
                assert!(
                    (*gpu_value - *cpu_value).abs() < tolerance,
                    "{label}: product {plane} cell {index}: GPU {gpu_value:e}, CPU {cpu_value:e}"
                );
            }
        }
        let gpu_consumed = solver.read_consumed().expect("consumed");
        assert!(
            relative(gpu_consumed, cpu_consumed) < 1e-8,
            "{label}: consumed: GPU {gpu_consumed:e}, CPU {cpu_consumed:e}"
        );
        let (gpu_inflow, gpu_outflow) = solver.read_wall_totals().expect("wall totals");
        assert!(
            relative(gpu_inflow, cpu_inflow) < 1e-8 && relative(gpu_outflow, cpu_outflow) < 1e-8,
            "{label}: wall totals: GPU {gpu_inflow:e}/{gpu_outflow:e}, CPU {cpu_inflow:e}/{cpu_outflow:e}"
        );
        if initial_level < model.wall_value {
            assert!(
                cpu_inflow > 0.0 && cpu_outflow == 0.0,
                "{label}: expected inflow only, got {cpu_inflow:e}/{cpu_outflow:e}"
            );
        } else {
            assert!(
                cpu_outflow > 0.0 && cpu_inflow > 0.0,
                "{label}: expected both outflow and replenishment, got {cpu_inflow:e}/{cpu_outflow:e}"
            );
        }
    }
}

#[test]
fn wall_exchange_and_uptake_conserve_oxygen() {
    let Some((device, _guard)) = device_or_skip("wall_exchange_and_uptake_conserve_oxygen") else {
        return;
    };
    let grid = Grid::new(16, 16).expect("grid");
    let model = Model {
        dx: 0.01,
        dy: 0.01,
        diffusivity: 1.0e-9,
        wall_value: 0.01,
        permeability: 5.0e-3,
        km: 0.1,
        vmax: 5.0e-4,
        stoichiometry: 6.0,
        product_deltas: Vec::new(),
    };
    let dt = 0.5 * model.dx * model.dx / model.diffusivity;
    let initial = vec![0.0; grid.len()];
    let volume = model.dx * model.dy;
    let before: f64 = initial.iter().sum::<f64>() * volume;

    let mut solver =
        ReactionSolver::new(&device, grid, model.gpu(grid), Vec::new()).expect("solver");
    solver.upload_state(&initial, &[]).expect("upload");
    for _ in 0..200 {
        solver.step(dt).expect("step");
    }
    let (substrate, _) = solver.read_state().expect("read");
    let integral = {
        let mut sum = 0.0;
        for y in 0..grid.height() {
            for x in 0..grid.width() {
                sum += substrate[grid.index(x, y)];
            }
        }
        sum * volume
    };
    let consumed = solver.read_consumed().expect("consumed");
    let (inflow, outflow) = solver.read_wall_totals().expect("wall totals");
    let scale = (inflow + consumed).max(1.0e-12);
    let drift = (before + (inflow - outflow) - consumed - integral).abs() / scale;
    assert!(
        drift < 1.0e-9,
        "ledger drift {drift:e} (before {before:e}, in {inflow:e}, out {outflow:e}, consumed {consumed:e}, after {integral:e})"
    );
}

#[test]
fn sealed_zero_diffusivity_wall_stays_finite() {
    let Some((device, _guard)) = device_or_skip("sealed_zero_diffusivity_wall_stays_finite") else {
        return;
    };
    let grid = Grid::new(8, 8).expect("grid");
    let model = Model {
        dx: 0.01,
        dy: 0.01,
        diffusivity: 0.0,
        wall_value: 0.01,
        permeability: 0.0,
        km: 0.1,
        vmax: 0.0,
        stoichiometry: 1.0,
        product_deltas: Vec::new(),
    };
    let initial = vec![0.02; grid.len()];
    let mut solver =
        ReactionSolver::new(&device, grid, model.gpu(grid), Vec::new()).expect("solver");
    solver.upload_state(&initial, &[]).expect("upload");
    solver.step(0.01).expect("step");
    let (substrate, _) = solver.read_state().expect("read");
    assert!(
        substrate
            .iter()
            .all(|v| v.is_finite() && (*v - 0.02).abs() < 1e-14),
        "zero diffusivity + zero permeability poisoned substrate: {substrate:?}"
    );
}

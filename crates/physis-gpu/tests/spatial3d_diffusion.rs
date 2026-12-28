//! Device continuum diffusion against the 3D spatial solver's host scheme.
//!
//! The CPU reference is the residual-carrying rounded face flux of
//! `physis_reaction::spatial3d::SpatialSsa3::advance_continuum`, evaluated as
//! the device does (every face from the pre-step counts, then gather each
//! slot's six incident moves): every positive-axis face carries the
//! fractional part of `D (c_left − c_right) dt / h²` and materialises whole
//! molecules.

use physis_gpu::{Device, SpatialDiffusion3D};

const NO_SLOT: u32 = u32::MAX;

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

struct Graph {
    nx: usize,
    ny: usize,
    nz: usize,
    species: usize,
    spacing: f64,
    diffusivities: Vec<f64>,
    neighbours: Vec<u32>,
    flags: Vec<u32>,
}

impl Graph {
    fn cube(nx: usize, ny: usize, nz: usize, species: usize, spacing: f64, d: f64) -> Self {
        let slots = nx * ny * nz;
        let mut neighbours = vec![NO_SLOT; slots * 6];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let slot = (z * ny + y) * nx + x;
                    let mut set = |dir: usize, x: isize, y: isize, z: isize| {
                        if x >= 0
                            && y >= 0
                            && z >= 0
                            && (x as usize) < nx
                            && (y as usize) < ny
                            && (z as usize) < nz
                        {
                            let other = ((z as usize * ny) + y as usize) * nx + x as usize;
                            neighbours[slot * 6 + dir] = other as u32;
                        }
                    };
                    set(0, x as isize + 1, y as isize, z as isize);
                    set(1, x as isize - 1, y as isize, z as isize);
                    set(2, x as isize, y as isize + 1, z as isize);
                    set(3, x as isize, y as isize - 1, z as isize);
                    set(4, x as isize, y as isize, z as isize + 1);
                    set(5, x as isize, y as isize, z as isize - 1);
                }
            }
        }
        Self {
            nx,
            ny,
            nz,
            species,
            spacing,
            diffusivities: vec![d; species],
            neighbours,
            flags: vec![0; slots],
        }
    }

    fn slots(&self) -> usize {
        self.nx * self.ny * self.nz
    }
}

fn cpu_diffuse(graph: &Graph, dt: f64, counts: &mut [u64], residuals: &mut [f64]) {
    let species = graph.species;
    let slot_count = graph.slots();
    let mut moved = vec![0_i64; slot_count * 3 * species];
    let old = counts.to_vec();
    for slot in 0..slot_count {
        for axis in 0..3 {
            let neighbour = graph.neighbours[slot * 6 + axis * 2];
            if neighbour == NO_SLOT {
                continue;
            }
            let neighbour = neighbour as usize;
            let left_pinned = graph.flags[slot] & 2 != 0;
            let right_pinned = graph.flags[neighbour] & 2 != 0;
            let left_stochastic = graph.flags[slot] & 1 != 0;
            let right_stochastic = graph.flags[neighbour] & 1 != 0;
            if (left_pinned && right_pinned) || (left_stochastic && right_stochastic) {
                continue;
            }
            for kind in 0..species {
                let source = old[slot * species + kind];
                let sink = old[neighbour * species + kind];
                if source == 0 && sink == 0 {
                    continue;
                }
                let residual = &mut residuals[(slot * 3 + axis) * species + kind];
                let delta = graph.diffusivities[kind] * (source as f64 - sink as f64) * dt
                    / (graph.spacing * graph.spacing);
                *residual += delta;
                let mut m = residual.trunc();
                if m > 0.0 {
                    m = m.min(source as f64);
                } else if m < 0.0 {
                    m = -(-m).min(sink as f64);
                }
                *residual -= m;
                moved[(slot * 3 + axis) * species + kind] = m as i64;
            }
        }
    }
    for slot in 0..slot_count {
        if graph.flags[slot] & 2 != 0 {
            continue;
        }
        for kind in 0..species {
            let mut current = old[slot * species + kind] as i128;
            for axis in 0..3 {
                current -= moved[(slot * 3 + axis) * species + kind] as i128;
                let neighbour = graph.neighbours[slot * 6 + axis * 2 + 1];
                if neighbour != NO_SLOT {
                    current += moved[((neighbour as usize) * 3 + axis) * species + kind] as i128;
                }
            }
            counts[slot * species + kind] = current.max(0) as u64;
        }
    }
}

#[test]
fn device_diffusion_matches_the_gather_reference() {
    let Some((device, _guard)) = device_or_skip("device_diffusion_matches_the_gather_reference")
    else {
        return;
    };
    let graph = Graph::cube(4, 3, 2, 2, 2.0e-5, 2.0e-9);
    let slots = graph.slots();
    let species = graph.species;
    let dt = 0.05 * graph.spacing * graph.spacing / graph.diffusivities[0];
    let mut counts = vec![0_u64; slots * species];
    for z in 0..graph.nz {
        for y in 0..graph.ny {
            for x in 0..graph.nx {
                let slot = (z * graph.ny + y) * graph.nx + x;
                counts[slot * species] = 1_000_000 + (x as u64) * 250_000 + (y as u64) * 75_000;
                counts[slot * species + 1] = 500_000 + (z as u64) * 120_000;
            }
        }
    }

    let mut cpu_counts = counts.clone();
    let mut cpu_residuals = vec![0.0; slots * 3 * species];
    let mut device_residuals = vec![0.0; slots * 3 * species];
    let mut solver = SpatialDiffusion3D::new(
        &device,
        slots,
        species,
        graph.spacing,
        &graph.neighbours,
        &graph.flags,
        &graph.diffusivities,
    )
    .expect("the device diffusion solver builds");

    for step in 0..25 {
        cpu_diffuse(&graph, dt, &mut cpu_counts, &mut cpu_residuals);
        solver
            .upload_state(&counts, &device_residuals)
            .expect("upload");
        solver.step(dt).expect("step");
        let (device_counts, next_residuals) = solver.read_state().expect("readback");
        counts = device_counts;
        device_residuals = next_residuals;
        assert_eq!(counts, cpu_counts, "counts diverged at step {step}");
        for (device, cpu) in device_residuals.iter().zip(&cpu_residuals) {
            assert!(
                (device - cpu).abs() < 1.0e-9,
                "residual diverged at step {step}: device {device} vs cpu {cpu}"
            );
        }
    }
}

#[test]
fn multi_face_outflow_budget_preserves_total_molecules() {
    let Some((device, _guard)) =
        device_or_skip("multi_face_outflow_budget_preserves_total_molecules")
    else {
        return;
    };
    let graph = Graph::cube(3, 3, 3, 1, 1.0, 1.0);
    let slots = graph.slots();
    let centre = (1 * 3 + 1) * 3 + 1;
    let mut counts = vec![0_u64; slots];
    counts[centre] = 1;
    // Set carried residuals so all 6 incident faces try to pull 1 molecule out
    // of the single centre cell simultaneously.
    let mut residuals = vec![0.0_f64; slots * 3];
    for axis in 0..3 {
        residuals[centre * 3 + axis] = 0.95;
        let neg = graph.neighbours[centre * 6 + axis * 2 + 1] as usize;
        residuals[neg * 3 + axis] = -0.95;
    }
    let dt = 0.1;
    let mut solver = SpatialDiffusion3D::new(
        &device,
        slots,
        1,
        graph.spacing,
        &graph.neighbours,
        &graph.flags,
        &graph.diffusivities,
    )
    .expect("solver");
    solver.upload_state(&counts, &residuals).expect("upload");
    solver.step(dt).expect("step");
    let (next_counts, next_residuals) = solver.read_state().expect("readback");
    let total: u64 = next_counts.iter().sum();
    assert_eq!(total, 1, "phantom molecules invented: counts={next_counts:?}");
    let residual_before: f64 = residuals.iter().map(|r| r.abs()).sum();
    let residual_after: f64 = next_residuals.iter().map(|r| r.abs()).sum();
    assert!(
        residual_after > 0.0 && residual_before > 0.0,
        "trimmed outflows must be carried back into face residuals"
    );
}

#[test]
fn rejects_out_of_range_neighbour_slot() {
    let Some((device, _guard)) = device_or_skip("rejects_out_of_range_neighbour_slot") else {
        return;
    };
    let neighbours = vec![2, NO_SLOT, NO_SLOT, NO_SLOT, NO_SLOT, NO_SLOT, NO_SLOT, NO_SLOT, NO_SLOT, NO_SLOT, NO_SLOT, NO_SLOT];
    let result = SpatialDiffusion3D::new(
        &device,
        2,
        1,
        1.0,
        &neighbours,
        &[0, 0],
        &[1.0],
    );
    assert!(result.is_err(), "expected out-of-range neighbour rejection");
}

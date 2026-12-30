//! Agreement tests for the adaptive 2D device stepper.
//!
//! The host keeps the quadtree and the split/merge decisions; the device runs
//! the same transport sweep and reports the coarse–fine register.
//! These tests step a mixed-level patch on both sides and compare the brick
//! values and the register after each advance.

use physis_gpu::{AmrBrick2D, Device, DsAmrTransport2D};
use physis_space::Key;
use physis_space::refine::{Flow, Patch};

/// One GPU test at a time: the Metal driver drops map callbacks when several
/// command streams wait on it at once.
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

fn front(x: f64, y: f64) -> f64 {
    let ramp = 0.5 * (1.0 + ((x - 16.0) / 1.2).tanh());
    let band = (-((y - 8.0) / 3.0).powi(2)).exp();
    ramp * band
}

fn mixed_patch() -> Patch {
    let mut patch = Patch::uniform(1, 0, [4, 4], front).expect("the patch is valid");
    let keys: Vec<_> = patch
        .keys()
        .into_iter()
        .filter(|key| key.level() == 0 && (1..=2).contains(&key.tile()[0]))
        .collect();
    for key in keys {
        patch.split(key).expect("a base brick splits");
    }
    patch
}

fn gpu_bricks(patch: &Patch) -> Vec<(Vec<f64>, u8, [u32; 2])> {
    patch
        .bricks()
        .map(|(key, brick)| (brick.values().to_vec(), key.level(), key.tile()))
        .collect()
}

#[test]
fn device_amr_step_matches_the_cpu_patch_and_carries_the_register() {
    let Some((device, _guard)) = device_or_skip("device_amr_step_matches_the_cpu_patch") else {
        return;
    };
    check_patch(&device, mixed_patch(), [0.6, 0.0], 0.0);
}

#[test]
fn diffusion_matches_the_cpu_across_a_coarse_fine_face() {
    let Some((device, _guard)) = device_or_skip("diffusion_matches_the_cpu") else {
        return;
    };
    // A jump exactly at the level transition. D = 0.25 forces two cycles
    // even at rest, testing register collection and drainage within one dt.
    for velocity in [[0.0, 0.0], [-0.5, 0.25]] {
        let mut patch = Patch::uniform(
            1,
            0,
            // Five coarse bricks outnumber the four fine bricks which set
            // the size of the register buffers.
            [6, 1],
            |x, y| {
                if x < 8.0 { 1.0 - y / 16.0 } else { 0.0 }
            },
        )
        .unwrap();
        patch.split(Key::new(0, [1, 0])).unwrap();
        check_patch(&device, patch, velocity, 0.25);
    }
}

fn check_patch(device: &Device, mut cpu: Patch, velocity: [f64; 2], diffusivity: f64) {
    let flow = Flow::new(velocity);
    let dt = 0.5;
    let mut registers: Vec<(u8, [i64; 2], f64)> = Vec::new();
    for round in 0..3 {
        let bricks = gpu_bricks(&cpu);
        let views: Vec<AmrBrick2D<'_>> = bricks
            .iter()
            .map(|(values, level, tile)| AmrBrick2D {
                level: *level,
                tile: *tile,
                values: values.as_slice(),
            })
            .collect();
        let mut stepper = DsAmrTransport2D::new(device, 1, &views, &registers)
            .expect("the device stepper accepts the patch");
        let traffic_before = cpu.stats().register_traffic;
        if diffusivity == 0.0 {
            stepper.advance(velocity, dt).expect("the step runs");
            cpu.advance(&flow, dt);
        } else {
            stepper
                .advance_with_diffusion(velocity, dt, diffusivity)
                .expect("the diffusive step runs");
            cpu.advance_with_diffusion(&flow, dt, diffusivity);
        }
        let cpu_traffic = cpu.stats().register_traffic - traffic_before;
        assert!(cpu_traffic > 0.0, "expected a nonzero cross-level flux");
        assert!(
            (stepper.register_traffic() - cpu_traffic).abs() < 1e-11,
            "round {round}: register traffic {} vs CPU {cpu_traffic}",
            stepper.register_traffic()
        );

        let updated = stepper.read_bricks().expect("the readback works");
        for (key_values, (_, level, tile)) in updated.iter().zip(&bricks) {
            let key = Key::new(*level, *tile);
            let brick = cpu.brick(key).expect("the brick is still in the patch");
            for (gpu_value, cpu_value) in key_values.iter().zip(brick.values()) {
                assert!(
                    (gpu_value - cpu_value).abs() < 1e-11,
                    "round {round}: brick {tile:?} level {level} disagrees \
                     (GPU {gpu_value}, CPU {cpu_value})"
                );
            }
        }
        let gpu_registers = stepper.take_registers();
        let cpu_registers = cpu.register_entries();
        assert_eq!(gpu_registers.len(), cpu_registers.len());
        for (&(level, cell, mass), (cpu_level, cpu_cell, cpu_mass)) in
            gpu_registers.iter().zip(cpu_registers)
        {
            assert_eq!((level, cell), (cpu_level, cpu_cell));
            assert!(
                (mass - cpu_mass).abs() < 1e-11,
                "round {round}: pending register at {cell:?} {mass} vs CPU {cpu_mass}"
            );
        }
        registers = gpu_registers;
    }
}

#[test]
fn rejects_overlapping_and_overflowing_bricks() {
    let Some((device, _guard)) = device_or_skip("rejects_overlapping_and_overflowing_bricks")
    else {
        return;
    };
    let zeros = vec![0.0_f64; 8 * 8];
    let same_level = [
        AmrBrick2D {
            level: 0,
            tile: [0, 0],
            values: &zeros,
        },
        AmrBrick2D {
            level: 0,
            tile: [0, 0],
            values: &zeros,
        },
    ];
    assert!(DsAmrTransport2D::new(&device, 1, &same_level, &[]).is_err());

    let mixed_level = [
        AmrBrick2D {
            level: 0,
            tile: [0, 0],
            values: &zeros,
        },
        AmrBrick2D {
            level: 1,
            tile: [1, 1],
            values: &zeros,
        },
    ];
    assert!(DsAmrTransport2D::new(&device, 1, &mixed_level, &[]).is_err());

    let overflow = [AmrBrick2D {
        level: 0,
        tile: [u32::MAX, 0],
        values: &zeros,
    }];
    assert!(DsAmrTransport2D::new(&device, 0, &overflow, &[]).is_err());
}

#[test]
fn local_material_transfer_matches_cpu_across_refinement() {
    use physis_space::refine::thermal::{ThermalGrid, Transport};
    let Some((device, _guard)) = device_or_skip("local thermal transfer") else {
        return;
    };
    let mut cpu = mixed_patch();
    let mut materials = Vec::new();
    let fields = ThermalGrid::new([32, 32], 1., |index| {
        let capacity = if index[0] < 8 { 2. } else { 5. };
        let alpha = if index[0] < 8 { 0.1 } else { 0.25 };
        materials.push([capacity, alpha * capacity]);
        (alpha, capacity)
    })
    .unwrap();
    let bricks = gpu_bricks(&cpu);
    let views: Vec<_> = bricks
        .iter()
        .map(|(values, level, tile)| AmrBrick2D {
            level: *level,
            tile: *tile,
            values,
        })
        .collect();
    let mut gpu =
        DsAmrTransport2D::new_with_materials(&device, 1, &views, &[], &materials).unwrap();
    let flow = Flow::new([0.; 2]);
    for _ in 0..3 {
        cpu.advance_transport(&flow, 0.5, Transport::Thermal(&fields));
        gpu.advance([0.; 2], 0.5).unwrap();
    }
    let expected = gpu_bricks(&cpu);
    let actual = gpu.read_bricks().unwrap();
    assert_eq!(actual.len(), expected.len());
    for (got, (values, _, _)) in actual.iter().zip(expected) {
        for (a, b) in got.iter().zip(values) {
            assert!((a - b).abs() < 1e-10, "GPU {a} vs CPU {b}");
        }
    }
    assert!((gpu.register_traffic() - cpu.stats().register_traffic).abs() < 1e-9);
}

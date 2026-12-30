//! Agreement tests for the adaptive 3D device stepper.
//!
//! The host keeps the octree and the split/merge decisions; the device runs
//! the same level-by-level upwind sweep and reports the coarse–fine register.
//! These tests step a mixed-level patch on both sides and compare the brick
//! values and the register after each advance.

use physis_discir::amr3d::{Flow3, Patch3D};
use physis_gpu::{AmrBrick3D, Device, DsAmrTransport3D};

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

fn front(x: f64, y: f64, z: f64) -> f64 {
    let ramp = 0.5 * (1.0 + ((x - 16.0) / 1.2).tanh());
    let band = (-((y - 8.0) / 3.0).powi(2) - ((z - 4.0) / 1.5).powi(2)).exp();
    ramp * band
}

fn mixed_patch() -> Patch3D {
    let mut patch = Patch3D::uniform(1, 0, [4, 2, 1], front).expect("the patch is valid");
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

fn gpu_bricks(patch: &Patch3D) -> Vec<(Vec<f64>, u8, [u32; 3])> {
    patch
        .bricks()
        .map(|(key, brick)| (brick.values().to_vec(), key.level(), brick.tile()))
        .collect()
}

#[test]
fn device_amr_step_matches_the_cpu_patch_and_carries_the_register() {
    let Some((device, _guard)) = device_or_skip("device_amr_step_matches_the_cpu_patch") else {
        return;
    };
    let flow = Flow3::new([0.6, 0.0, 0.0]);
    let dt = 0.5;
    let mut cpu = mixed_patch();
    let mut registers: Vec<(u8, [i64; 3], f64)> = Vec::new();
    for round in 0..3 {
        let bricks = gpu_bricks(&cpu);
        let views: Vec<AmrBrick3D<'_>> = bricks
            .iter()
            .map(|(values, level, tile)| AmrBrick3D {
                level: *level,
                tile: *tile,
                values: values.as_slice(),
            })
            .collect();
        let mut stepper = DsAmrTransport3D::new(&device, 1, &views, &registers)
            .expect("the device stepper accepts the patch");
        stepper.advance([0.6, 0.0, 0.0], dt).expect("the step runs");

        let traffic_before = cpu.stats().register_traffic;
        cpu.advance(&flow, dt);
        let cpu_traffic = cpu.stats().register_traffic - traffic_before;
        assert!(
            (stepper.register_traffic() - cpu_traffic).abs() < 1e-11,
            "round {round}: register traffic {} vs CPU {cpu_traffic}",
            stepper.register_traffic()
        );

        let updated = stepper.read_bricks().expect("the readback works");
        for (key_values, (_, level, tile)) in updated.iter().zip(&bricks) {
            let key = cpu
                .keys()
                .into_iter()
                .find(|key| key.level() == *level && key.tile() == *tile)
                .expect("the brick is still in the patch");
            let brick = cpu.brick(key).expect("the brick exists");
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
        let gpu_total: f64 = gpu_registers.iter().map(|(_, _, mass)| mass).sum();
        let cpu_total: f64 = cpu_registers.iter().map(|(_, _, mass)| mass).sum();
        assert!(
            (gpu_total - cpu_total).abs() < 1e-10,
            "round {round}: pending register {gpu_total} vs CPU {cpu_total}"
        );
        registers = gpu_registers;
    }
}

#[test]
fn mixed_level_diffusion_matches_cpu_with_and_without_advection() {
    let Some((device, _guard)) = device_or_skip("mixed_level_diffusion") else {
        return;
    };
    // Refine only the right brick. The source straddles the level boundary,
    // and the configured depth exceeds the finest occupied level.
    let mut cpu = Patch3D::uniform(2, 0, [2, 1, 1], |x, y, z| front(x + 8.0, y + 4.0, z)).unwrap();
    let right = cpu
        .keys()
        .into_iter()
        .find(|key| key.tile()[0] == 1)
        .unwrap();
    cpu.split(right).unwrap();
    let views: Vec<_> = cpu
        .bricks()
        .map(|(key, brick)| AmrBrick3D {
            level: key.level(),
            tile: key.tile(),
            values: brick.values(),
        })
        .collect();
    let mut stepper = DsAmrTransport3D::new(&device, 2, &views, &[]).unwrap();
    let initial_mass = cpu.mass();
    let (dt, diffusivity) = (0.5, 0.1);
    for invalid in [-0.1, f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(
            stepper
                .advance_with_diffusion([0.0; 3], dt, invalid)
                .is_err()
        );
    }
    assert_eq!(stepper.dispatches(), 0);
    // Two stability cycles per advance, including a register drain between
    // cycles. Reuse the stepper so the next advance inherits pending mass.
    for velocity in [[0.0; 3], [-0.2, 0.1, -0.05]] {
        stepper
            .advance_with_diffusion(velocity, dt, diffusivity)
            .unwrap();
        cpu.advance_with_diffusion(&Flow3::new(velocity), dt, diffusivity);
        let updated = stepper.read_bricks().unwrap();
        let mut mass = 0.0;
        for (values, (key, brick)) in updated.iter().zip(cpu.bricks()) {
            mass += values.iter().sum::<f64>() / f64::from(1u32 << (3 * key.level()));
            for (gpu, host) in values.iter().zip(brick.values()) {
                assert!(
                    (gpu - host).abs() < 1e-11,
                    "{key:?}: GPU {gpu} vs CPU {host}"
                );
            }
        }
        let actual = stepper.take_registers();
        let expected = cpu.register_entries();
        assert!(!actual.is_empty());
        assert_eq!(actual.len(), expected.len());
        for ((level, cell, value), (l, id, reference)) in actual.into_iter().zip(expected) {
            assert_eq!((level, cell), (l, id));
            assert!((value - reference).abs() < 1e-11);
            mass += value;
        }
        assert!((mass - initial_mass).abs() < 1e-10);
        assert!(stepper.register_traffic() > 0.0);
        assert!((stepper.register_traffic() - cpu.stats().register_traffic).abs() < 1e-10);
    }
}

#[test]
fn rejects_overlapping_and_overflowing_bricks() {
    let Some((device, _guard)) = device_or_skip("rejects_overlapping_and_overflowing_bricks")
    else {
        return;
    };
    let zeros = vec![0.0_f64; 8 * 8 * 8];
    let same_level = [
        AmrBrick3D {
            level: 0,
            tile: [0, 0, 0],
            values: &zeros,
        },
        AmrBrick3D {
            level: 0,
            tile: [0, 0, 0],
            values: &zeros,
        },
    ];
    assert!(DsAmrTransport3D::new(&device, 1, &same_level, &[]).is_err());

    let mixed_level = [
        AmrBrick3D {
            level: 0,
            tile: [0, 0, 0],
            values: &zeros,
        },
        AmrBrick3D {
            level: 1,
            tile: [1, 1, 1],
            values: &zeros,
        },
    ];
    assert!(DsAmrTransport3D::new(&device, 1, &mixed_level, &[]).is_err());

    let overflow = [AmrBrick3D {
        level: 0,
        tile: [u32::MAX, 0, 0],
        values: &zeros,
    }];
    assert!(DsAmrTransport3D::new(&device, 0, &overflow, &[]).is_err());
}

#[test]
fn local_material_transfer_matches_cpu_across_refinement() {
    use physis_space::refine::thermal::{ThermalGrid, Transport};
    let Some((device, _guard)) = device_or_skip("local thermal transfer") else {
        return;
    };
    let mut cpu = mixed_patch();
    let mut materials = Vec::new();
    let fields = ThermalGrid::new([32, 16, 8], 1., |index| {
        let capacity = if index[0] < 8 { 2. } else { 5. };
        let alpha = if index[0] < 8 { 0.1 } else { 0.25 };
        materials.push([capacity, alpha * capacity]);
        (alpha, capacity)
    })
    .unwrap();
    let bricks = gpu_bricks(&cpu);
    let views: Vec<_> = bricks
        .iter()
        .map(|(values, level, tile)| AmrBrick3D {
            level: *level,
            tile: *tile,
            values,
        })
        .collect();
    let mut gpu =
        DsAmrTransport3D::new_with_materials(&device, 1, &views, &[], &materials).unwrap();
    let flow = Flow3::new([0.; 3]);
    for _ in 0..3 {
        cpu.advance_transport(&flow, 0.5, Transport::Thermal(&fields));
        gpu.advance([0.; 3], 0.5).unwrap();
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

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

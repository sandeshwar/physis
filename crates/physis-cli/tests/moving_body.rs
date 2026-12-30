//! Compare the published ledger with the independently integrated output field.
use std::fs;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

fn falling_source(dim: usize) -> String {
    let (example, gravity) = if dim == 2 {
        (
            include_str!("../../../examples/hot_sphere_2d.phys").to_owned(),
            "(0, -9.81)",
        )
    } else {
        (
            include_str!("../../../examples/hot_sphere_3d.phys")
                .replace("radius: 5<cm>", "radius: 16<cm>"),
            "(0, 0, -9.81)",
        )
    };
    example
        .replace("vel: (0, 0)<m/s>", "vel: (0, -0.5)<m/s>")
        .replace("vel: (0, 0, 0)<m/s>", "vel: (0, 0, -0.5)<m/s>")
        .replace(
            "    field T_s",
            &format!("    gravity: {gravity}<m/s^2>,\n    field T_s"),
        )
}

struct Run {
    report: String,
    temperature: Vec<f64>,
}

impl Run {
    fn value(&self, key: &str) -> &str {
        let prefix = format!("  \"{key}\": ");
        self.report
            .lines()
            .find_map(|line| line.strip_prefix(&prefix))
            .unwrap_or_else(|| panic!("missing {key}: {}", self.report))
            .trim_end_matches(',')
    }

    fn number(&self, key: &str) -> f64 {
        self.value(key).parse().unwrap()
    }

    fn check_field(&self, n: usize) {
        assert!(self.number("max_courant") <= 0.5 + 1e-12);
        let position: Vec<f64> = self
            .value("body_position")
            .trim_matches(['[', ']'])
            .split(',')
            .map(|v| v.trim().parse().unwrap())
            .collect();
        let dim = position.len();
        let (radius, start): (f64, &[f64]) = if dim == 2 {
            (0.05, &[1.0, 1.0])
        } else {
            (0.16, &[1.0, 1.0, 1.8])
        };
        let dx = 2.0 / n as f64;
        let solid = |mut index: usize, centre: &[f64]| {
            let mut r2 = 0.0;
            for &x in centre {
                r2 += (((index % n) as f64 + 0.5) * dx - x).powi(2);
                index /= n;
            }
            r2 <= radius * radius
        };
        let cells = n.pow(dim as u32);
        assert_eq!(self.temperature.len(), cells);
        let count = |centre: &[f64]| (0..cells).filter(|&i| solid(i, centre)).count();
        let initial = count(start);
        let current = count(&position);
        let steel = initial as f64 / current as f64;
        let water = (cells - initial) as f64 / (cells - current) as f64;
        assert_eq!(self.number("solid_volume_weight"), steel);
        assert_eq!(self.number("fluid_volume_weight"), water);

        // Subtract the common water reference temperature to avoid cancellation
        // when integrating the small excess heat over the whole tank.
        let excess = self
            .temperature
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                assert!(
                    (293.15 - 1e-7..=600.0 + 1e-7).contains(&t),
                    "cell {i} at {t} K"
                );
                let capacity = if solid(i, &position) {
                    steel * 7850.0 * 490.0
                } else {
                    water * 998.0 * 4184.0
                };
                (t - 293.15) * capacity
            })
            .sum::<f64>();
        let error =
            (excess - initial as f64 * (600.0 - 293.15) * 7850.0 * 490.0) * dx.powi(dim as i32);
        assert!(error.abs() < 0.01, "field drift {error} J");
        assert!((error - self.number("energy_drift")).abs() < 0.001);
        assert!(self.number("remap_energy_residual").abs() < 0.001);
    }
}

fn run(source: &str, grid: usize, steps: usize, backend: &str) -> Run {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "physis-motion-{}-{}.phys",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let vti = path.with_extension("vti");
    fs::write(&path, source).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_physis"))
        .arg("run")
        .arg(&path)
        .args([
            "--grid",
            &grid.to_string(),
            "--backend",
            backend,
            "--steps",
            &steps.to_string(),
            "--json",
            "--vti",
        ])
        .arg(&vti)
        .env("PHYSIS_GPU_PROJECTION3D_MIN_CELLS", "0")
        .output()
        .unwrap();
    fs::remove_file(path).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let bytes = fs::read(&vti).unwrap();
    fs::remove_file(vti).unwrap();
    let header = b"<AppendedData";
    let data = &bytes[bytes
        .windows(header.len())
        .position(|b| b == header)
        .unwrap()..];
    let data = &data[data.iter().position(|b| *b == b'_').unwrap() + 1..];
    let size = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
    let temperature = data[8..8 + size]
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let report = String::from_utf8(output.stdout).unwrap();
    Run {
        report,
        temperature,
    }
}

#[test]
fn moving_mask_conserves_heat_through_changes_of_cell_count() {
    let source = falling_source(2);
    let first = run(&source, 40, 1, "cpu");
    first.check_field(40);
    let second = run(&source, 40, 2, "cpu");
    second.check_field(40);
    assert!(
        first.number("solid_volume_weight") != 1.0 || second.number("solid_volume_weight") != 1.0
    );
    run(&source, 40, 3, "cpu").check_field(40);
    let rising = source.replace("-0.5)", "0.5)").replace("-9.81)", "9.81)");
    run(&rising, 40, 3, "cpu").check_field(40);
    run(&falling_source(3), 16, 3, "cpu").check_field(16);
}

#[test]
fn moving_and_rotating_heat_transport_agrees_on_cpu_and_gpu() {
    let Ok(device) = physis_gpu::Device::new() else {
        return;
    };
    for (dim, n) in [(2, 40), (3, 16)] {
        if dim == 3 && physis_gpu::PressureProjection3D::check_limits(&device).is_err() {
            eprintln!("adapter cannot run the 3D pressure projection");
            continue;
        }
        let source = falling_source(dim)
            .replace("omega: 0<", "omega: 2<")
            .replace("omega: (0, 0, 0)<", "omega: (0, 0, 2)<");
        let cpu = run(&source, n, 3, "cpu");
        let gpu = run(&source, n, 3, "gpu");
        assert!(gpu.value("backend").contains("gpu"));
        cpu.check_field(n);
        gpu.check_field(n);
        for (i, (a, b)) in cpu.temperature.iter().zip(&gpu.temperature).enumerate() {
            assert!((a - b).abs() < 1e-6, "cell {i}: CPU {a} K, GPU {b} K");
        }
    }
}

#[test]
fn falling_from_rest_respects_displacement_cfl_and_wall_momentum() {
    for (dim, n) in [(2, 40), (3, 16)] {
        let source = falling_source(dim)
            .replace("-0.5)<m/s>", "0)<m/s>")
            .replace("600.0<K>", "293.15<K>");
        let fall = run(&source, n, 1, "cpu");
        let distance = fall.number("body_distance_travelled");
        assert!(distance > 0.0 && distance <= 0.5 * 2.0 / n as f64);
        assert!(fall.temperature.iter().all(|&v| (v - 293.15).abs() < 1e-10));
        let floor = source
            .replace("pos: (1.0, 1.0)", "pos: (1.0, 0.05)")
            .replace("pos: (1.0, 1.0, 1.8)", "pos: (1.0, 1.0, 0.16)")
            .replace("5.0<s>", "0.01<s>");
        let contact = run(&floor, n, 1, "cpu");
        assert_eq!(contact.number("body_distance_travelled"), 0.0);
        assert!(contact.number("momentum_residual") < 1e-12);
    }
}

#[test]
fn cold_and_hot_solid_or_fluid_limit_the_first_buoyant_step() {
    for (dim, n) in [(2, 40), (3, 16)] {
        let held = falling_source(dim)
            .replace("-0.5)<m/s>", "0)<m/s>")
            .lines()
            .filter(|line| !line.contains("gravity:"))
            .collect::<Vec<_>>()
            .join("\n");
        for (water, steel) in [(293.15, 250.), (250., 296.), (300., 350.), (350., 290.)] {
            let source = held
                .replace("= 293.15<K>", &format!("= {water}<K>"))
                .replace("= 600.0<K>", &format!("= {steel}<K>"));
            let max_deviation = (water - 293.15_f64).abs().max((steel - 293.15_f64).abs());
            let acceleration = max_deviation * 2.1e-4 * 9.80665;
            let expected = (0.5 * (2.0 / n as f64) / (2. * acceleration)).sqrt();
            let step = run(&source, n, 1, "cpu").number("simulated_seconds");
            assert!(
                (step - expected).abs() < 1e-12,
                "{dim}D water {water}, steel {steel}: {step} vs {expected}"
            );
        }
    }
}

#[test]
fn a_moving_mask_touching_the_wall_conserves_momentum_and_volume() {
    for (dim, n) in [(2, 40), (3, 16)] {
        // The raster already touches the wall while the centre is still moving.
        let source = falling_source(dim)
            .replace("pos: (1.0, 1.0)", "pos: (1.0, 0.060)")
            .replace("pos: (1.0, 1.0, 1.8)", "pos: (1.0, 1.0, 0.175)");
        let contact = run(&source, n, 3, "cpu");
        assert!(contact.number("body_distance_travelled") > 0.);
        assert!(contact.number("momentum_residual") < 1e-12);
        assert!(contact.number("max_divergence") < 1e-9);
        assert!(contact.number("energy_drift_relative") < 1e-12);
    }
}

#[test]
fn torque_driven_spin_uses_the_current_wall_motion() {
    // The off-centre mask gives the incoming flow a lever arm. Initially
    // omega is zero. Release translation explicitly so the fluid torque
    // can spin up the disk while it travels against the incoming flow.
    let source = include_str!("../../../examples/hot_sphere_2d.phys")
        .replace("= (0, 0)<m/s>", "= (1, 0)<m/s>")
        .replace("vel: (0, 0)<m/s>", "vel: (-1, 0)<m/s>")
        .replace("pos: (1.0, 1.0)", "pos: (1.0, 1.014)");
    let cpu = run(&source, 40, 5, "cpu");
    assert!(cpu.number("body_angular_velocity").abs() > 1.);
    assert!(cpu.number("sphere_mean_temperature") > 599.9);
    cpu.check_field(40);
    if physis_gpu::Device::new().is_ok() {
        let gpu = run(&source, 40, 5, "gpu");
        gpu.check_field(40);
        for (a, b) in cpu.temperature.iter().zip(gpu.temperature) {
            assert!((a - b).abs() < 1e-6);
        }
    }
    // The sudden fall in forcing after the first projection makes the
    // previous pressure a poor initial guess for the next solve.
    let uniform = run(&source.replace("600.0<K>", "293.15<K>"), 40, 2, "cpu");
    assert!(uniform.number("max_divergence") < 1e-9);
    assert!(
        uniform
            .temperature
            .iter()
            .all(|&t| (t - 293.15).abs() < 1e-8)
    );
}

use physis_discir::{
    AdvectionDiffusion, Bc, Bounds, Grid2D, Location, Scalar2D, TimeScheme,
    parallel::{Backend, Diffusion},
};
use std::{f64::consts::TAU, path::Path};

fn processes() -> Backend<'static> {
    Backend::Processes(Path::new(env!("CARGO_BIN_EXE_physis-diffusion")))
}

fn initial(nx: usize, ny: usize, b: Bounds) -> Scalar2D {
    let grid = Grid2D::new(-1., 0., 1., 1., nx, ny).unwrap();
    let mut field = Scalar2D::from_fn(grid, Location::Cell, |x, y| {
        ((3. * x + 2. * y).sin() + 0.2 * x * x).abs()
    });
    field.set_bounds(b);
    field
}

fn solver(grid: &Grid2D, time: TimeScheme) -> Diffusion {
    let diffusivity = 0.2;
    let dt = 0.45 / (diffusivity * (1. / grid.dx().powi(2) + 1. / grid.dy().powi(2)));
    Diffusion {
        diffusivity,
        dt,
        time,
    }
}

#[test]
fn uneven_slabs_match_reference_and_exchange_every_stage() {
    let mixed = Bounds {
        left: Bc::Periodic,
        right: Bc::Periodic,
        ..Bounds::neumann()
    };
    for b in [Bounds::periodic(), Bounds::neumann(), mixed] {
        for time in [TimeScheme::Heun, TimeScheme::Euler] {
            let field = initial(17, 11, b);
            let cfg = solver(field.grid(), time);
            let model = AdvectionDiffusion::uniform(field.grid(), [0.; 2], cfg.diffusivity)
                .with_time(time)
                .with_bounds(b);
            let mut reference = field.clone();
            for _ in 0..13 {
                reference = reference.advance(&model, cfg.dt).unwrap().state;
            }
            let serial = cfg.run(&field, 13, 1, Backend::Threads).unwrap();
            for (i, j) in field.grid().iter_cells() {
                let (x, y) = (i as isize, j as isize);
                assert!((serial.value(x, y) - reference.value(x, y)).abs() < 1e-13);
            }
            for (n, backend) in [
                (2, Backend::Threads),
                (3, Backend::Threads),
                (4, processes()),
            ] {
                let actual = cfg.run(&field, 13, n, backend).unwrap();
                assert_eq!(actual, serial);
                assert!((actual.volume_integral() - field.volume_integral()).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn one_cell_and_one_row_per_rank_work() {
    for (width, height) in [(1, 1), (1, 5), (2, 3), (3, 1)] {
        let state = initial(width, height, Bounds::periodic());
        let cfg = solver(state.grid(), TimeScheme::Heun);
        let serial = cfg.run(&state, 7, 1, Backend::Threads).unwrap();
        for backend in [Backend::Threads, processes()] {
            let actual = cfg.run(&state, 7, height, backend).unwrap();
            assert_eq!(serial, actual);
            assert!((actual.volume_integral() - state.volume_integral()).abs() < 1e-13);
            assert_eq!(cfg.run(&state, 0, height, backend).unwrap(), state);
        }
    }
}

#[test]
fn process_rows_larger_than_pipe_buffer() {
    let state = initial(18437, 4, Bounds::periodic());
    let cfg = solver(state.grid(), TimeScheme::Heun);
    let serial = cfg.run(&state, 3, 1, Backend::Threads).unwrap();
    assert_eq!(serial, cfg.run(&state, 3, 3, processes()).unwrap());
}

#[test]
fn reject_unstable_steps_unusable_workers_and_bad_fields() {
    let mut field = initial(5, 4, Bounds::periodic());
    let cfg = solver(field.grid(), TimeScheme::Euler);
    for count in [0, 5] {
        assert!(cfg.run(&field, 1, count, Backend::Threads).is_err());
    }
    for dt in [0., -1., f64::INFINITY, 2. * cfg.dt] {
        assert!(
            Diffusion { dt, ..cfg }
                .run(&field, 1, 1, Backend::Threads)
                .is_err()
        );
    }
    assert!(
        cfg.run(
            &field,
            1,
            2,
            Backend::Processes(Path::new("no/such/diffusion/executable"))
        )
        .is_err()
    );
    field.set_bounds(Bounds::dirichlet(0.));
    assert!(cfg.run(&field, 1, 1, Backend::Threads).is_err());
    field.set_bounds(Bounds {
        top: Bc::Periodic,
        ..Bounds::neumann()
    });
    assert!(cfg.run(&field, 1, 1, Backend::Threads).is_err());
    field.set_bounds(Bounds::periodic());
    field.set_value(3, 3, f64::NAN);
    // Return and reap an already-started worker after a bad sample on rank 1.
    assert!(cfg.run(&field, 1, 2, processes()).is_err());
}

fn error(n: usize) -> f64 {
    let grid = Grid2D::square(1., n).unwrap();
    let mut field = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, y| {
        1. + (TAU * x).cos() * (TAU * y).cos()
    });
    field.set_bounds(Bounds::periodic());
    let steps = (n * n / 16) as u32;
    let cfg = Diffusion {
        dt: 0.01 / f64::from(steps),
        diffusivity: 1.,
        time: TimeScheme::Heun,
    };
    let result = cfg.run(&field, steps, 3, Backend::Threads).unwrap();
    let decay = (-2. * TAU.powi(2) * 0.01).exp();
    grid.iter_cells()
        .map(|(x, y)| {
            let (i, j) = (x as isize, y as isize);
            let expected = 1. + (field.value(i, j) - 1.) * decay;
            (result.value(i, j) - expected).abs()
        })
        .fold(0., f64::max)
}

#[test]
fn heat_equation_decays_with_second_order_spatial_accuracy() {
    let errors = [16, 32, 64].map(error);
    for pair in errors.windows(2) {
        assert!((3.8..4.2).contains(&(pair[0] / pair[1])), "{errors:?}");
    }
}

#[test]
fn rank_launchers_exchange_across_distinct_commands() {
    use std::{cell::RefCell, process::Command, time::Duration};
    let state = initial(29, 17, Bounds::periodic());
    let cfg = solver(state.grid(), TimeScheme::Heun);
    let expected = cfg.run(&state, 13, 1, Backend::Threads).unwrap();
    let launched = RefCell::new(vec![]);
    let worker = env!("CARGO_BIN_EXE_physis-diffusion");
    let command = |rank| {
        launched.borrow_mut().push(rank);
        let mut cmd = Command::new(worker);
        cmd.env("PHYSIS_TEST_RANK", format!("{rank}"));
        #[cfg(unix)]
        if rank == 1 {
            // Simulate a second host launcher. A diagnostic on stderr must
            // not contaminate binary field data on stdout.
            cmd = Command::new("sh");
            cmd.args([
                "-c",
                r#"echo "test worker on simulated host B" >&2; exec "$@""#,
                "host-b",
                worker,
            ]);
        }
        cmd
    };
    let backend = Backend::Launched {
        command: &command,
        timeout: Duration::from_secs(10),
    };
    assert_eq!(cfg.run(&state, 13, 3, backend).unwrap(), expected);
    assert_eq!(*launched.borrow(), vec![0, 1, 2]);
}

#[cfg(unix)]
#[test]
fn failed_or_stalled_launcher_aborts_all_ranks() {
    use std::{
        io::ErrorKind,
        process::Command,
        time::{Duration, Instant},
    };
    let state = initial(32, 19, Bounds::neumann());
    let cfg = solver(state.grid(), TimeScheme::Heun);
    for stall in [false, true] {
        let command = |rank| {
            if rank != 1 {
                return Command::new(env!("CARGO_BIN_EXE_physis-diffusion"));
            }
            let mut cmd = Command::new("sh");
            cmd.args([
                "-c",
                if stall {
                    "exec sleep 30"
                } else {
                    "echo 'simulated early worker exit' >&2; exit 17"
                },
            ]);
            cmd
        };
        let timeout = if stall {
            Duration::from_millis(250)
        } else {
            Duration::from_secs(8)
        };
        let start = Instant::now();
        let error = cfg
            .run(
                &state,
                4,
                3,
                Backend::Launched {
                    command: &command,
                    timeout,
                },
            )
            .unwrap_err();
        assert_eq!(error.kind() == ErrorKind::TimedOut, stall);
        assert!(start.elapsed() < Duration::from_secs(8));
    }
}

#[cfg(unix)]
#[test]
fn reject_banner_contaminating_a_remote_binary_stream() {
    use std::{io::ErrorKind, process::Command, time::Duration};
    let state = initial(7, 5, Bounds::periodic());
    let cfg = solver(state.grid(), TimeScheme::Euler);
    let command = |_| {
        let mut cmd = Command::new("sh");
        cmd.args([
            "-c",
            r#"echo 'unwanted launcher banner'; exec "$@""#,
            "host-c",
            env!("CARGO_BIN_EXE_physis-diffusion"),
        ]);
        cmd
    };
    let backend = Backend::Launched {
        command: &command,
        timeout: Duration::from_secs(8),
    };
    let err = cfg.run(&state, 10, 1, backend).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidData);
}

#[test]
fn remote_verification_rejects_ambiguous_or_unsafe_destinations() {
    for hosts in [
        "",
        "a",
        "a,",
        "A,a",
        "a,-invalid",
        "a,host name",
        "a,b;date",
        "a,user@host",
    ] {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_physis-diffusion"))
            .args(["--hosts", hosts])
            .env("PATH", "")
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("distinct trusted SSH"));
    }
}

#[cfg(unix)]
#[test]
fn distributed_check_compares_to_serial_with_a_local_transport() {
    use std::{fs, os::unix::fs::PermissionsExt, process::Command};
    let dir = std::env::temp_dir().join(format!("physis-launch-test-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("ssh");
    fs::write(
        &path,
        r#"#!/bin/sh
set -eu
[ "$1" = "-T" ] && shift
while [ "$1" = "-o" ]; do shift 2; done
case "$1" in
  east|west|north) ;;
  *) exit 3 ;;
esac
[ "$2" = "physis-diffusion" ] || exit 4
shift 2
exec "$WORKER" "$@"
"#,
    )
    .unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
    let worker = env!("CARGO_BIN_EXE_physis-diffusion");
    let out = Command::new(worker)
        .args(["--hosts", "east,west,north"])
        .env("PATH", &dir)
        .env("WORKER", worker)
        .output()
        .unwrap();
    fs::remove_dir_all(dir).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let csv = String::from_utf8(out.stdout).unwrap();
    let values = csv.lines().nth(1).unwrap().split(',').collect::<Vec<_>>();
    assert_eq!(values[..2], ["3", "32"]);
    assert_eq!(values[3].parse::<f64>().unwrap(), 0.);
}

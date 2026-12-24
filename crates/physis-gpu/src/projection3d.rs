//! 3D pressure projection on the device.
//!
//! The momentum projection of `physis-discir`'s 3D incompressible flow is a
//! masked seven-point Poisson solve for the kinematic pressure `φ = p / ρ`
//! followed by `u ← u* − dt ∇φ` on the three staggered face families. This
//! module is the three-dimensional twin of [`crate::PressureProjection`]: it
//! carries the same Jacobi-preconditioned conjugate-gradient solve in
//! double-single, with the same convergence test, exact-residual checkpoints,
//! zero-mean gauge and body-face rules as `flow3d`'s `pressure3d`.
//!
//! # Solver
//!
//! [`PressureProjection3D`] compiles a Jacobi-preconditioned conjugate-gradient
//! solve over the cell-centred fluid mask (solid cells pinned to zero, walls
//! Neumann, periodic sides wrapped when both opposing sides are periodic). The
//! CG recurrence is kept on the device in a compact scalar block: a chunk of
//! iterations runs in one submission and the host reads the residual only at
//! chunk boundaries. Convergence is evaluated on the device against the same
//! `1e-11` relative residual the CPU solve uses, and an exact-residual restart
//! guards against recursive-residual drift.
//!
//! The Jacobi preconditioner is far weaker than the CPU solve's IC(0), so the
//! device solve takes more iterations (roughly proportional to the grid size
//! rather than to its square root); [`PressureSolution3D::iterations`] and
//! [`PressureSolution3D::convergence`] report the cost.
//!
//! # Velocity update
//!
//! [`PressureProjection3D::project`] also subtracts `dt ∇φ` on the staggered
//! faces, keeping faces touching the immersed body at their predicted value
//! and enforcing the wall/periodic velocity conditions, exactly as
//! `flow3d`'s `step` does on the host.

use crate::device::{Device, GpuError};
use crate::float_float::{Ds, WGSL as DS_WGSL};
use crate::grid3d::Grid3D;
use crate::projection::{ConvergenceSample, ProjectionBc};
use crate::support::{map_buffer, read_back, storage_entry};
use crate::velocity3d::{StaggeredVelocity3D, face_counts};

const PROJECTION3D_WGSL: &str = include_str!("projection3d.wgsl");

/// Compute workgroup size of the reduction kernels.
const WORKGROUP: u32 = 256;

/// Largest number of reduction workgroups; partials hold two sums per group.
const MAX_GROUPS: u32 = 256;

/// Size of the kernel parameter block, in bytes.
const PARAMS_BYTES: u64 = 144;

/// Scalar block slots (`vec2<f32>` double-single pairs): `rz`, `bn2`, `alpha`,
/// `beta`, `residual2`, `mean`, `exact residual2`.
const SCALAR_SLOTS: usize = 7;

/// Control slots (`u32`): recursive `done`, exact-residual `done`.
const CONTROL_SLOTS: usize = 2;

/// Iterations between exact-residual restarts, matching the 2D device solve.
const RESTART_INTERVAL: usize = 4096;

/// Boundary conditions on the six sides of the 3D pressure grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectionBounds3D {
    /// Low `x` side.
    pub left: ProjectionBc,
    /// High `x` side.
    pub right: ProjectionBc,
    /// Low `y` side.
    pub bottom: ProjectionBc,
    /// High `y` side.
    pub top: ProjectionBc,
    /// Low `z` side.
    pub back: ProjectionBc,
    /// High `z` side.
    pub front: ProjectionBc,
}

impl ProjectionBounds3D {
    /// No-slip walls on every side (a closed tank).
    #[must_use]
    pub fn no_slip() -> Self {
        Self {
            left: ProjectionBc::NoSlip,
            right: ProjectionBc::NoSlip,
            bottom: ProjectionBc::NoSlip,
            top: ProjectionBc::NoSlip,
            back: ProjectionBc::NoSlip,
            front: ProjectionBc::NoSlip,
        }
    }

    /// Periodic in all three directions.
    #[must_use]
    pub fn periodic() -> Self {
        Self {
            left: ProjectionBc::Periodic,
            right: ProjectionBc::Periodic,
            bottom: ProjectionBc::Periodic,
            top: ProjectionBc::Periodic,
            back: ProjectionBc::Periodic,
            front: ProjectionBc::Periodic,
        }
    }

    /// Periodic streamwise (`x`), no-slip channel walls (`y` and `z`).
    #[must_use]
    pub fn channel() -> Self {
        Self {
            left: ProjectionBc::Periodic,
            right: ProjectionBc::Periodic,
            bottom: ProjectionBc::NoSlip,
            top: ProjectionBc::NoSlip,
            back: ProjectionBc::NoSlip,
            front: ProjectionBc::NoSlip,
        }
    }
}

/// Configuration of one 3D projection solve.
#[derive(Clone, Copy, Debug)]
pub struct ProjectionConfig3D {
    /// Cell width in metres.
    pub dx: f64,
    /// Cell height in metres.
    pub dy: f64,
    /// Cell depth in metres.
    pub dz: f64,
    /// Boundary conditions of the pressure domain.
    pub bounds: ProjectionBounds3D,
    /// Relative residual tolerance of the Poisson solve.
    pub tolerance: f64,
    /// Maximum number of CG iterations.
    pub max_iterations: usize,
    /// Iterations between host syncs / exact-residual checks.
    pub checkpoint: usize,
}

impl ProjectionConfig3D {
    /// Defaults for a cell size: no-slip walls, `1e-11` tolerance, 4000
    /// iterations and a 64-iteration checkpoint.
    #[must_use]
    pub fn new(dx: f64, dy: f64, dz: f64) -> Self {
        Self {
            dx,
            dy,
            dz,
            bounds: ProjectionBounds3D::no_slip(),
            tolerance: 1.0e-11,
            max_iterations: 4000,
            checkpoint: 64,
        }
    }

    /// Sets the boundary conditions.
    #[must_use]
    pub fn with_bounds(mut self, bounds: ProjectionBounds3D) -> Self {
        self.bounds = bounds;
        self
    }

    /// Sets the relative residual tolerance.
    #[must_use]
    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// Sets the iteration budget.
    #[must_use]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Sets the number of iterations between host syncs.
    #[must_use]
    pub fn with_checkpoint(mut self, checkpoint: usize) -> Self {
        self.checkpoint = checkpoint;
        self
    }
}

/// Result of solving the 3D pressure Poisson equation on the device.
#[derive(Clone, Debug)]
pub struct PressureSolution3D {
    /// Kinematic pressure potential with zero mean over the fluid cells,
    /// row-major `i + nx * (j + ny * k)`.
    pub pressure: Vec<f64>,
    /// CG iterations taken.
    pub iterations: usize,
    /// Final relative residual.
    pub residual: f64,
    /// Blocking host readbacks used to observe convergence.
    pub host_syncs: usize,
    /// Residual samples at each host sync.
    pub convergence: Vec<ConvergenceSample>,
}

/// Result of projecting a staggered 3D predictor velocity on the device.
#[derive(Clone, Debug)]
pub struct ProjectionOutcome3D {
    /// Corrected `x`-face velocity, `i + (nx + 1) * (j + ny * k)`.
    pub velocity_x: Vec<f64>,
    /// Corrected `y`-face velocity, `i + nx * (j + (ny + 1) * k)`.
    pub velocity_y: Vec<f64>,
    /// Corrected `z`-face velocity, `i + nx * (j + ny * k)`.
    pub velocity_z: Vec<f64>,
    /// Kinematic pressure potential with zero mean over the fluid cells.
    pub pressure: Vec<f64>,
    /// CG iterations taken.
    pub iterations: usize,
    /// Final relative residual.
    pub residual: f64,
    /// Blocking host readbacks used to observe convergence.
    pub host_syncs: usize,
    /// Residual samples at each host sync.
    pub convergence: Vec<ConvergenceSample>,
}

struct Pipelines3D {
    rhs_partial: wgpu::ComputePipeline,
    rhs_sum_partial: wgpu::ComputePipeline,
    mean_finalize: wgpu::ComputePipeline,
    center_rhs_partial: wgpu::ComputePipeline,
    bnorm_finalize: wgpu::ComputePipeline,
    restart_apply: wgpu::ComputePipeline,
    restart_finalize: wgpu::ComputePipeline,
    verify_apply: wgpu::ComputePipeline,
    verify_finalize: wgpu::ComputePipeline,
    apply_partial: wgpu::ComputePipeline,
    apply_finalize: wgpu::ComputePipeline,
    update_partial: wgpu::ComputePipeline,
    update_finalize: wgpu::ComputePipeline,
    direction: wgpu::ComputePipeline,
    gauge_partial: wgpu::ComputePipeline,
    gauge_finalize: wgpu::ComputePipeline,
    gauge_subtract: wgpu::ComputePipeline,
    update_u: wgpu::ComputePipeline,
    update_v: wgpu::ComputePipeline,
    update_w: wgpu::ComputePipeline,
}

struct ProjectionBuffers3D {
    params: wgpu::Buffer,
    b: wgpu::Buffer,
    x: wgpu::Buffer,
    xc: wgpu::Buffer,
    velocity: StaggeredVelocity3D,
    scalars: wgpu::Buffer,
    control: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// A GPU-resident 3D Jacobi-PCG pressure projection.
pub struct PressureProjection3D<'a> {
    device: &'a Device,
    grid: Grid3D,
    config: ProjectionConfig3D,
    nx: u32,
    ny: u32,
    nz: u32,
    cells: usize,
    groups: u32,
    fluid_count: u32,
    fluid_host: Vec<bool>,
    pipelines: Pipelines3D,
    buffers: ProjectionBuffers3D,
}

impl<'a> PressureProjection3D<'a> {
    /// Compiles the projection kernels and allocates the double-single planes.
    ///
    /// `body` is an optional cell mask in `i + nx * (j + ny * k)` order (true
    /// on the immersed body). `None` treats every cell as fluid.
    ///
    /// # Errors
    ///
    /// Rejects an invalid cell size or tolerance, a body mask of the wrong
    /// length, or a grid that does not fit the adapter's limits.
    pub fn new(
        device: &'a Device,
        grid: Grid3D,
        config: ProjectionConfig3D,
        body: Option<&[bool]>,
    ) -> Result<Self, GpuError> {
        if !(config.dx.is_finite()
            && config.dx > 0.0
            && config.dy.is_finite()
            && config.dy > 0.0
            && config.dz.is_finite()
            && config.dz > 0.0)
        {
            return Err(GpuError::InvalidConfig(
                "cell size must be positive and finite".to_owned(),
            ));
        }
        if !(config.tolerance.is_finite() && config.tolerance > 0.0) {
            return Err(GpuError::InvalidConfig(
                "tolerance must be positive and finite".to_owned(),
            ));
        }
        if config.max_iterations == 0 {
            return Err(GpuError::InvalidConfig(
                "max_iterations must be positive".to_owned(),
            ));
        }
        let nx = grid.nx();
        let ny = grid.ny();
        let nz = grid.nz();
        let cells = (nx as usize) * (ny as usize) * (nz as usize);
        if u32::try_from(cells).is_err() {
            return Err(GpuError::InvalidConfig(
                "grid has too many cells for the device solver".to_owned(),
            ));
        }
        if let Some(body) = body
            && body.len() != cells
        {
            return Err(GpuError::InvalidConfig(format!(
                "body mask needs {nx} x {ny} x {nz} cells, got {}",
                body.len()
            )));
        }
        let groups = u32::try_from(cells.div_ceil(WORKGROUP as usize))
            .unwrap_or(MAX_GROUPS)
            .clamp(1, MAX_GROUPS);

        let mut fluid = vec![0_u32; cells];
        let mut diag = vec![0.0_f64; cells];
        let mut inv_diag = vec![0.0_f64; cells];
        let inv_dx2 = 1.0 / (config.dx * config.dx);
        let inv_dy2 = 1.0 / (config.dy * config.dy);
        let inv_dz2 = 1.0 / (config.dz * config.dz);
        let wrap_x = config.bounds.left == ProjectionBc::Periodic
            && config.bounds.right == ProjectionBc::Periodic;
        let wrap_y = config.bounds.bottom == ProjectionBc::Periodic
            && config.bounds.top == ProjectionBc::Periodic;
        let wrap_z = config.bounds.back == ProjectionBc::Periodic
            && config.bounds.front == ProjectionBc::Periodic;
        let nxu = nx as usize;
        let nyu = ny as usize;
        let nzu = nz as usize;
        let is_fluid = |i: usize, j: usize, k: usize| {
            let index = i + nxu * (j + nyu * k);
            body.is_none_or(|body| !body[index])
        };
        let mut fluid_count = 0_u32;
        for k in 0..nzu {
            for j in 0..nyu {
                for i in 0..nxu {
                    let index = i + nxu * (j + nyu * k);
                    if !is_fluid(i, j, k) {
                        diag[index] = 1.0;
                        inv_diag[index] = 1.0;
                        continue;
                    }
                    fluid[index] = 1;
                    fluid_count += 1;
                    let mut sum = 0.0;
                    let west = if i > 0 {
                        is_fluid(i - 1, j, k)
                    } else {
                        wrap_x && is_fluid(nxu - 1, j, k)
                    };
                    let east = if i + 1 < nxu {
                        is_fluid(i + 1, j, k)
                    } else {
                        wrap_x && is_fluid(0, j, k)
                    };
                    let south = if j > 0 {
                        is_fluid(i, j - 1, k)
                    } else {
                        wrap_y && is_fluid(i, nyu - 1, k)
                    };
                    let north = if j + 1 < nyu {
                        is_fluid(i, j + 1, k)
                    } else {
                        wrap_y && is_fluid(i, 0, k)
                    };
                    let back = if k > 0 {
                        is_fluid(i, j, k - 1)
                    } else {
                        wrap_z && is_fluid(i, j, nzu - 1)
                    };
                    let front = if k + 1 < nzu {
                        is_fluid(i, j, k + 1)
                    } else {
                        wrap_z && is_fluid(i, j, 0)
                    };
                    if west {
                        sum += inv_dx2;
                    }
                    if east {
                        sum += inv_dx2;
                    }
                    if south {
                        sum += inv_dy2;
                    }
                    if north {
                        sum += inv_dy2;
                    }
                    if back {
                        sum += inv_dz2;
                    }
                    if front {
                        sum += inv_dz2;
                    }
                    diag[index] = sum;
                    inv_diag[index] = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                }
            }
        }

        let wgpu_device = device.wgpu_device();
        let module = wgpu_device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("physis projection3d kernel"),
            source: wgpu::ShaderSource::Wgsl(format!("{DS_WGSL}\n{PROJECTION3D_WGSL}").into()),
        });
        let layout = make_layout(
            wgpu_device,
            "physis projection3d layout",
            &[
                uniform_entry(0, PARAMS_BYTES),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, false),
                storage_entry(9, false),
                storage_entry(10, false),
                storage_entry(11, false),
                storage_entry(12, false),
                storage_entry(13, false),
                storage_entry(14, false),
                storage_entry(15, false),
                storage_entry(16, false),
            ],
        );
        let pipeline = |entry: &str| {
            make_pipeline(
                wgpu_device,
                &format!("physis projection3d {entry}"),
                &module,
                &layout,
                entry,
            )
        };
        let pipelines = Pipelines3D {
            rhs_partial: pipeline("rhs_partial"),
            rhs_sum_partial: pipeline("rhs_sum_partial"),
            mean_finalize: pipeline("mean_finalize"),
            center_rhs_partial: pipeline("center_rhs_partial"),
            bnorm_finalize: pipeline("bnorm_finalize"),
            restart_apply: pipeline("restart_apply"),
            restart_finalize: pipeline("restart_finalize"),
            verify_apply: pipeline("verify_apply"),
            verify_finalize: pipeline("verify_finalize"),
            apply_partial: pipeline("apply_partial"),
            apply_finalize: pipeline("apply_finalize"),
            update_partial: pipeline("update_partial"),
            update_finalize: pipeline("update_finalize"),
            direction: pipeline("direction"),
            gauge_partial: pipeline("gauge_partial"),
            gauge_finalize: pipeline("gauge_finalize"),
            gauge_subtract: pipeline("gauge_subtract"),
            update_u: pipeline("update_u"),
            update_v: pipeline("update_v"),
            update_w: pipeline("update_w"),
        };

        let pair_len = (cells * 8) as u64;
        let pair = |label: &str| {
            wgpu_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: pair_len,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let velocity = StaggeredVelocity3D::zeros(device, grid);
        let params = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis projection3d params"),
            size: PARAMS_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let fluid_buffer = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis projection3d fluid mask"),
            size: (cells * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let diag_buffer = pair("physis projection3d diagonal");
        let inv_diag_buffer = pair("physis projection3d inverse diagonal");
        let b = pair("physis projection3d rhs");
        let x = pair("physis projection3d pressure");
        let xc = pair("physis projection3d pressure compensation");
        let r = pair("physis projection3d residual");
        let z = pair("physis projection3d preconditioned residual");
        let p = pair("physis projection3d direction");
        let ap = pair("physis projection3d operator");
        let partials = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis projection3d partials"),
            size: u64::from(2 * MAX_GROUPS) * 8,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scalars = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis projection3d scalars"),
            size: (SCALAR_SLOTS * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let control = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis projection3d control"),
            size: (CONTROL_SLOTS * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        device
            .queue()
            .write_buffer(&fluid_buffer, 0, &u32_bytes(&fluid));
        device
            .queue()
            .write_buffer(&diag_buffer, 0, &interleave(&diag));
        device
            .queue()
            .write_buffer(&inv_diag_buffer, 0, &interleave(&inv_diag));

        let bind_group = wgpu_device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("physis projection3d bind group"),
            layout: &layout,
            entries: &[
                bind(0, &params),
                bind(1, &fluid_buffer),
                bind(2, &diag_buffer),
                bind(3, &inv_diag_buffer),
                bind(4, &b),
                bind(5, &x),
                bind(6, &r),
                bind(7, &z),
                bind(8, &p),
                bind(9, &ap),
                bind(10, velocity.x_buffer()),
                bind(11, velocity.y_buffer()),
                bind(12, velocity.z_buffer()),
                bind(13, &partials),
                bind(14, &scalars),
                bind(15, &control),
                bind(16, &xc),
            ],
        });

        Ok(Self {
            device,
            grid,
            config,
            nx,
            ny,
            nz,
            cells,
            groups,
            fluid_count,
            fluid_host: fluid.iter().map(|&value| value != 0).collect(),
            pipelines,
            buffers: ProjectionBuffers3D {
                params,
                b,
                x,
                xc,
                velocity,
                scalars,
                control,
                bind_group,
            },
        })
    }

    /// The grid this solver operates on.
    #[must_use]
    pub fn grid(&self) -> Grid3D {
        self.grid
    }

    /// Number of fluid (non-body) cells in the solve.
    #[must_use]
    pub fn fluid_cells(&self) -> u32 {
        self.fluid_count
    }

    /// Handle to the device buffers holding the corrected staggered velocity.
    ///
    /// The handle can be passed to
    /// [`crate::DsTransportSolver3D::new_coupled_with_velocity`] so the
    /// coupled transport kernels read this projection's corrected velocity
    /// without a host round trip. The buffers hold the last projected velocity
    /// (zero before the first projection).
    #[must_use]
    pub fn velocity(&self) -> StaggeredVelocity3D {
        self.buffers.velocity.clone()
    }

    /// Solves `-L φ = rhs` with zero-mean `rhs` and returns the zero-mean
    /// potential.
    ///
    /// The right-hand side is given on the cell-centred grid, row-major
    /// `i + nx * (j + ny * k)`, and is projected to zero mean over the fluid
    /// cells on the device before the solve. The velocity update is not
    /// applied; use [`Self::project`] for the full projection.
    ///
    /// # Errors
    ///
    /// Rejects a right-hand side or initial guess of the wrong length, or a
    /// device readback failure.
    pub fn solve(
        &mut self,
        rhs: &[f64],
        initial: Option<&[f64]>,
    ) -> Result<PressureSolution3D, GpuError> {
        if rhs.len() != self.cells {
            return Err(GpuError::InvalidConfig(format!(
                "right-hand side needs {} values, got {}",
                self.cells,
                rhs.len()
            )));
        }
        self.write_params(1.0);
        self.device
            .queue()
            .write_buffer(&self.buffers.b, 0, &interleave(rhs));
        self.upload_guess(initial)?;
        self.encode_rhs_summary()?;
        let cg = self.run_cg()?;
        let pressure = self.read_pressure()?;
        Ok(PressureSolution3D {
            pressure,
            iterations: cg.iterations,
            residual: cg.residual,
            host_syncs: cg.host_syncs + 1,
            convergence: cg.convergence,
        })
    }

    /// Projects a staggered predictor velocity: solves
    /// `-L φ = -(1/dt) div(u*)`, zero-means `φ`, and returns `u* - dt ∇φ`.
    ///
    /// `velocity_x` is `i + (nx + 1) * (j + ny * k)` for `i in 0..=nx`,
    /// `velocity_y` is `i + nx * (j + (ny + 1) * k)` for `j in 0..=ny`, and
    /// `velocity_z` is `i + nx * (j + ny * k)` for `k in 0..=nz`. Wall-normal
    /// faces are pinned and periodic faces are tied before the divergence is
    /// taken, matching `flow3d`'s stagger enforcement.
    ///
    /// This copies the corrected velocity back to the host. To leave it on the
    /// device for [`crate::DsTransportSolver3D`], use
    /// [`Self::project_resident`] with the handle from [`Self::velocity`].
    ///
    /// # Errors
    ///
    /// Rejects a non-positive step, velocity arrays of the wrong shape, or a
    /// device readback failure.
    pub fn project(
        &mut self,
        velocity_x: &[f64],
        velocity_y: &[f64],
        velocity_z: &[f64],
        dt: f64,
        initial: Option<&[f64]>,
    ) -> Result<ProjectionOutcome3D, GpuError> {
        let cg = self.run_projection(velocity_x, velocity_y, velocity_z, dt, initial)?;
        let pressure = self.read_pressure()?;
        let velocity_x = self.read_face_pairs(self.buffers.velocity.x_buffer())?;
        let velocity_y = self.read_face_pairs(self.buffers.velocity.y_buffer())?;
        let velocity_z = self.read_face_pairs(self.buffers.velocity.z_buffer())?;
        Ok(ProjectionOutcome3D {
            velocity_x,
            velocity_y,
            velocity_z,
            pressure,
            iterations: cg.iterations,
            residual: cg.residual,
            host_syncs: cg.host_syncs + 4,
            convergence: cg.convergence,
        })
    }

    /// Projects a staggered predictor velocity and keeps the corrected faces
    /// on the device.
    ///
    /// Identical to [`Self::project`] except the corrected staggered velocity
    /// is not copied back to the host: it stays in the buffers exposed by
    /// [`Self::velocity`] for a coupled
    /// [`crate::DsTransportSolver3D`] to read directly. The pressure potential
    /// is returned for the caller's warm start.
    ///
    /// # Errors
    ///
    /// Rejects a non-positive step, velocity arrays of the wrong shape, or a
    /// device readback failure.
    pub fn project_resident(
        &mut self,
        velocity_x: &[f64],
        velocity_y: &[f64],
        velocity_z: &[f64],
        dt: f64,
        initial: Option<&[f64]>,
    ) -> Result<PressureSolution3D, GpuError> {
        let cg = self.run_projection(velocity_x, velocity_y, velocity_z, dt, initial)?;
        let pressure = self.read_pressure()?;
        Ok(PressureSolution3D {
            pressure,
            iterations: cg.iterations,
            residual: cg.residual,
            host_syncs: cg.host_syncs + 2,
            convergence: cg.convergence,
        })
    }

    /// Uploads the predictor, solves the pressure equation and updates the
    /// staggered velocity in the device buffers.
    fn run_projection(
        &mut self,
        velocity_x: &[f64],
        velocity_y: &[f64],
        velocity_z: &[f64],
        dt: f64,
        initial: Option<&[f64]>,
    ) -> Result<CgOutcome, GpuError> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(GpuError::InvalidConfig(
                "time step must be positive and finite".to_owned(),
            ));
        }
        let (faces_x, faces_y, faces_z) = face_counts(self.grid);
        if velocity_x.len() != faces_x || velocity_y.len() != faces_y || velocity_z.len() != faces_z
        {
            return Err(GpuError::InvalidConfig(format!(
                "staggered velocity needs {faces_x} x, {faces_y} y and {faces_z} z faces, got {} / {} / {}",
                velocity_x.len(),
                velocity_y.len(),
                velocity_z.len()
            )));
        }
        let mut vx = velocity_x.to_vec();
        let mut vy = velocity_y.to_vec();
        let mut vz = velocity_z.to_vec();
        self.enforce_velocity_bounds(&mut vx, &mut vy, &mut vz);

        self.write_params(dt);
        self.device
            .queue()
            .write_buffer(self.buffers.velocity.x_buffer(), 0, &interleave(&vx));
        self.device
            .queue()
            .write_buffer(self.buffers.velocity.y_buffer(), 0, &interleave(&vy));
        self.device
            .queue()
            .write_buffer(self.buffers.velocity.z_buffer(), 0, &interleave(&vz));
        self.upload_guess(initial)?;
        self.encode_rhs_from_velocity()?;
        let cg = self.run_cg()?;
        self.encode_velocity_update()?;
        Ok(cg)
    }

    fn write_params(&self, dt: f64) {
        let mut data = [0_u8; PARAMS_BYTES as usize];
        write_u32(&mut data, 0, self.nx);
        write_u32(&mut data, 4, self.ny);
        write_u32(&mut data, 8, self.nz);
        write_u32(&mut data, 12, self.cells as u32);
        let wrap_x = self.config.bounds.left == ProjectionBc::Periodic
            && self.config.bounds.right == ProjectionBc::Periodic;
        let wrap_y = self.config.bounds.bottom == ProjectionBc::Periodic
            && self.config.bounds.top == ProjectionBc::Periodic;
        let wrap_z = self.config.bounds.back == ProjectionBc::Periodic
            && self.config.bounds.front == ProjectionBc::Periodic;
        write_u32(&mut data, 16, u32::from(wrap_x));
        write_u32(&mut data, 20, u32::from(wrap_y));
        write_u32(&mut data, 24, u32::from(wrap_z));
        write_u32(&mut data, 28, self.groups);
        write_u32(
            &mut data,
            32,
            u32::from(self.config.bounds.left == ProjectionBc::NoSlip),
        );
        write_u32(
            &mut data,
            36,
            u32::from(self.config.bounds.right == ProjectionBc::NoSlip),
        );
        write_u32(
            &mut data,
            40,
            u32::from(self.config.bounds.bottom == ProjectionBc::NoSlip),
        );
        write_u32(
            &mut data,
            44,
            u32::from(self.config.bounds.top == ProjectionBc::NoSlip),
        );
        write_u32(
            &mut data,
            48,
            u32::from(self.config.bounds.back == ProjectionBc::NoSlip),
        );
        write_u32(
            &mut data,
            52,
            u32::from(self.config.bounds.front == ProjectionBc::NoSlip),
        );
        write_u32(&mut data, 56, self.fluid_count);
        let dx = self.config.dx;
        let dy = self.config.dy;
        let dz = self.config.dz;
        write_ds(&mut data, 64, Ds::from_f64(1.0 / dx));
        write_ds(&mut data, 72, Ds::from_f64(1.0 / dy));
        write_ds(&mut data, 80, Ds::from_f64(1.0 / dz));
        write_ds(&mut data, 88, Ds::from_f64(1.0 / (dx * dx)));
        write_ds(&mut data, 96, Ds::from_f64(1.0 / (dy * dy)));
        write_ds(&mut data, 104, Ds::from_f64(1.0 / (dz * dz)));
        write_ds(&mut data, 112, Ds::from_f64(1.0 / dt));
        write_ds(&mut data, 120, Ds::from_f64(dt));
        let tolerance = self.config.tolerance;
        write_ds(&mut data, 128, Ds::from_f64(tolerance * tolerance));
        data[136..140].copy_from_slice(&1.0_f32.to_le_bytes());
        self.device
            .queue()
            .write_buffer(&self.buffers.params, 0, &data);
    }

    /// Uploads the warm-start potential, zero-mean over the fluid cells with
    /// body cells pinned to zero.
    fn upload_guess(&self, initial: Option<&[f64]>) -> Result<(), GpuError> {
        let mut guess = vec![0.0; self.cells];
        if let Some(initial) = initial {
            if initial.len() != self.cells {
                return Err(GpuError::InvalidConfig(format!(
                    "initial guess needs {} values, got {}",
                    self.cells,
                    initial.len()
                )));
            }
            let mut sum = 0.0;
            for (index, &value) in initial.iter().enumerate() {
                if self.fluid_host[index] {
                    sum += value;
                    guess[index] = value;
                }
            }
            if self.fluid_count > 0 {
                let mean = sum / f64::from(self.fluid_count);
                for (index, value) in guess.iter_mut().enumerate() {
                    if self.fluid_host[index] {
                        *value -= mean;
                    }
                }
            }
        }
        let zero = vec![0.0_f64; self.cells];
        self.device
            .queue()
            .write_buffer(&self.buffers.x, 0, &interleave(&guess));
        self.device
            .queue()
            .write_buffer(&self.buffers.xc, 0, &interleave(&zero));
        Ok(())
    }

    fn enforce_velocity_bounds(
        &self,
        velocity_x: &mut [f64],
        velocity_y: &mut [f64],
        velocity_z: &mut [f64],
    ) {
        let nx = self.nx as usize;
        let ny = self.ny as usize;
        let nz = self.nz as usize;
        let bounds = self.config.bounds;
        let ux = |i: usize, j: usize, k: usize| i + (nx + 1) * (j + ny * k);
        let vy = |i: usize, j: usize, k: usize| i + nx * (j + (ny + 1) * k);
        let wz = |i: usize, j: usize, k: usize| i + nx * (j + ny * k);
        if bounds.left == ProjectionBc::NoSlip {
            for k in 0..nz {
                for j in 0..ny {
                    velocity_x[ux(0, j, k)] = 0.0;
                }
            }
        }
        if bounds.right == ProjectionBc::NoSlip {
            for k in 0..nz {
                for j in 0..ny {
                    velocity_x[ux(nx, j, k)] = 0.0;
                }
            }
        }
        if bounds.left == ProjectionBc::Periodic && bounds.right == ProjectionBc::Periodic {
            for k in 0..nz {
                for j in 0..ny {
                    velocity_x[ux(nx, j, k)] = velocity_x[ux(0, j, k)];
                }
            }
        }
        if bounds.bottom == ProjectionBc::NoSlip {
            for k in 0..nz {
                for i in 0..nx {
                    velocity_y[vy(i, 0, k)] = 0.0;
                }
            }
        }
        if bounds.top == ProjectionBc::NoSlip {
            for k in 0..nz {
                for i in 0..nx {
                    velocity_y[vy(i, ny, k)] = 0.0;
                }
            }
        }
        if bounds.bottom == ProjectionBc::Periodic && bounds.top == ProjectionBc::Periodic {
            for k in 0..nz {
                for i in 0..nx {
                    velocity_y[vy(i, ny, k)] = velocity_y[vy(i, 0, k)];
                }
            }
        }
        if bounds.back == ProjectionBc::NoSlip {
            for j in 0..ny {
                for i in 0..nx {
                    velocity_z[wz(i, j, 0)] = 0.0;
                }
            }
        }
        if bounds.front == ProjectionBc::NoSlip {
            for j in 0..ny {
                for i in 0..nx {
                    velocity_z[wz(i, j, nz)] = 0.0;
                }
            }
        }
        if bounds.back == ProjectionBc::Periodic && bounds.front == ProjectionBc::Periodic {
            for j in 0..ny {
                for i in 0..nx {
                    velocity_z[wz(i, j, nz)] = velocity_z[wz(i, j, 0)];
                }
            }
        }
    }

    /// Runs the RHS centring pass for a right-hand side already written to
    /// `b`.
    fn encode_rhs_summary(&mut self) -> Result<(), GpuError> {
        let mut encoder = self.encoder();
        self.pass(&mut encoder, &self.pipelines.rhs_sum_partial, self.groups);
        self.pass(&mut encoder, &self.pipelines.mean_finalize, 1);
        self.pass(
            &mut encoder,
            &self.pipelines.center_rhs_partial,
            self.groups,
        );
        self.pass(&mut encoder, &self.pipelines.bnorm_finalize, 1);
        self.device.queue().submit(Some(encoder.finish()));
        Ok(())
    }

    fn encode_rhs_from_velocity(&mut self) -> Result<(), GpuError> {
        let mut encoder = self.encoder();
        self.pass(&mut encoder, &self.pipelines.rhs_partial, self.groups);
        self.pass(&mut encoder, &self.pipelines.mean_finalize, 1);
        self.pass(
            &mut encoder,
            &self.pipelines.center_rhs_partial,
            self.groups,
        );
        self.pass(&mut encoder, &self.pipelines.bnorm_finalize, 1);
        self.device.queue().submit(Some(encoder.finish()));
        Ok(())
    }

    fn encode_restart(&self, encoder: &mut wgpu::CommandEncoder) {
        self.pass(encoder, &self.pipelines.restart_apply, self.groups);
        self.pass(encoder, &self.pipelines.restart_finalize, 1);
    }

    fn encode_verify(&self, encoder: &mut wgpu::CommandEncoder) {
        self.pass(encoder, &self.pipelines.verify_apply, self.groups);
        self.pass(encoder, &self.pipelines.verify_finalize, 1);
    }

    fn encode_iteration(&self, encoder: &mut wgpu::CommandEncoder) {
        self.pass(encoder, &self.pipelines.apply_partial, self.groups);
        self.pass(encoder, &self.pipelines.apply_finalize, 1);
        self.pass(encoder, &self.pipelines.update_partial, self.groups);
        self.pass(encoder, &self.pipelines.update_finalize, 1);
        self.pass(encoder, &self.pipelines.direction, self.groups);
    }

    fn encode_gauge(&self, encoder: &mut wgpu::CommandEncoder) {
        self.pass(encoder, &self.pipelines.gauge_partial, self.groups);
        self.pass(encoder, &self.pipelines.gauge_finalize, 1);
        self.pass(encoder, &self.pipelines.gauge_subtract, self.groups);
    }

    fn encode_velocity_update(&mut self) -> Result<(), GpuError> {
        let mut encoder = self.encoder();
        self.pass(&mut encoder, &self.pipelines.update_u, self.face_groups_x());
        self.pass(&mut encoder, &self.pipelines.update_v, self.face_groups_y());
        self.pass(&mut encoder, &self.pipelines.update_w, self.face_groups_z());
        self.device.queue().submit(Some(encoder.finish()));
        Ok(())
    }

    fn face_groups_x(&self) -> u32 {
        let faces = (self.nx as usize + 1) * self.ny as usize * self.nz as usize;
        (faces as u32).div_ceil(WORKGROUP)
    }

    fn face_groups_y(&self) -> u32 {
        let faces = self.nx as usize * (self.ny as usize + 1) * self.nz as usize;
        (faces as u32).div_ceil(WORKGROUP)
    }

    fn face_groups_z(&self) -> u32 {
        let faces = self.nx as usize * self.ny as usize * (self.nz as usize + 1);
        (faces as u32).div_ceil(WORKGROUP)
    }

    fn encoder(&self) -> wgpu::CommandEncoder {
        self.device
            .wgpu_device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("physis projection3d encoder"),
            })
    }

    fn pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        groups: u32,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("physis projection3d pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.buffers.bind_group, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }

    fn run_cg(&mut self) -> Result<CgOutcome, GpuError> {
        let config = self.config;
        let mut syncs = 0usize;
        let mut iterations = 0usize;
        let mut convergence = Vec::new();
        let mut since_restart = 0usize;

        let mut encoder = self.encoder();
        self.encode_restart(&mut encoder);
        let report = self.submit_and_read(encoder, &mut syncs)?;
        convergence.push(ConvergenceSample {
            iterations: 0,
            residual: report.residual,
        });
        if report.done {
            let residual = report.residual;
            let mut encoder = self.encoder();
            self.encode_gauge(&mut encoder);
            self.device.queue().submit(Some(encoder.finish()));
            return Ok(CgOutcome {
                iterations,
                residual,
                host_syncs: syncs,
                convergence,
            });
        }

        // Residual at the previous restart boundary, for detecting the
        // double-single precision floor at large grids.
        let mut last_restart_residual: Option<f64> = None;

        loop {
            if iterations >= config.max_iterations {
                break;
            }
            let mut chunk = (config.max_iterations - iterations).min(config.checkpoint.max(1));
            chunk = chunk.min(RESTART_INTERVAL - since_restart);
            let mut encoder = self.encoder();
            for _ in 0..chunk {
                self.encode_iteration(&mut encoder);
            }
            iterations += chunk;
            since_restart += chunk;
            if since_restart >= RESTART_INTERVAL {
                self.encode_restart(&mut encoder);
                since_restart = 0;
                let report = self.submit_and_read(encoder, &mut syncs)?;
                convergence.push(ConvergenceSample {
                    iterations,
                    residual: report.residual,
                });
                if report.done {
                    break;
                }
                if let Some(previous) = last_restart_residual
                    && report.residual >= 0.99 * previous
                {
                    // No progress across a full restart window: the iterate
                    // has reached the double-single precision floor.
                    break;
                }
                last_restart_residual = Some(report.residual);
            } else {
                self.encode_verify(&mut encoder);
                let report = self.submit_and_read(encoder, &mut syncs)?;
                convergence.push(ConvergenceSample {
                    iterations,
                    residual: report.exact_residual,
                });
                if report.exact_done {
                    break;
                }
                if report.done {
                    // The recursive residual crossed the tolerance without the
                    // exact one; rebuild from `b - A x` and continue.
                    let mut encoder = self.encoder();
                    self.encode_restart(&mut encoder);
                    let restart = self.submit_and_read(encoder, &mut syncs)?;
                    since_restart = 0;
                    if restart.done {
                        break;
                    }
                }
            }
        }
        let residual = convergence
            .last()
            .map_or(f64::INFINITY, |sample| sample.residual);
        let mut encoder = self.encoder();
        self.encode_gauge(&mut encoder);
        self.device.queue().submit(Some(encoder.finish()));
        Ok(CgOutcome {
            iterations,
            residual,
            host_syncs: syncs,
            convergence,
        })
    }

    fn submit_and_read(
        &self,
        encoder: wgpu::CommandEncoder,
        syncs: &mut usize,
    ) -> Result<Report, GpuError> {
        let staging = self
            .device
            .wgpu_device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("physis projection3d report"),
                size: 64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        let mut encoder = encoder;
        encoder.copy_buffer_to_buffer(
            &self.buffers.scalars,
            0,
            &staging,
            0,
            (SCALAR_SLOTS * 8) as u64,
        );
        encoder.copy_buffer_to_buffer(
            &self.buffers.control,
            0,
            &staging,
            (SCALAR_SLOTS * 8) as u64,
            (CONTROL_SLOTS * 4) as u64,
        );
        self.device.queue().submit(Some(encoder.finish()));
        let bytes = map_buffer(self.device, &staging, 64)?;
        *syncs += 1;
        let scalar = |index: usize| -> f64 {
            let offset = index * 8;
            let hi = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            let lo = f32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap());
            f64::from(hi) + f64::from(lo)
        };
        let control_offset = SCALAR_SLOTS * 8;
        let control = |index: usize| -> u32 {
            let offset = control_offset + index * 4;
            u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
        };
        let residual = scalar(4).max(0.0).sqrt();
        let exact_residual = scalar(6).max(0.0).sqrt();
        Ok(Report {
            residual,
            exact_residual,
            done: control(0) != 0,
            exact_done: control(1) != 0,
        })
    }

    fn read_pressure(&self) -> Result<Vec<f64>, GpuError> {
        let primary = self.read_pairs(&self.buffers.x, self.cells)?;
        let compensation = self.read_pairs(&self.buffers.xc, self.cells)?;
        Ok(primary
            .iter()
            .zip(&compensation)
            .map(|(value, correction)| value + correction)
            .collect())
    }

    fn read_pairs(&self, buffer: &wgpu::Buffer, pairs: usize) -> Result<Vec<f64>, GpuError> {
        let raw = read_back(self.device, buffer, (pairs * 8) as u64)?;
        Ok(raw
            .chunks_exact(2)
            .map(|chunk| f64::from(chunk[0]) + f64::from(chunk[1]))
            .collect())
    }

    fn read_face_pairs(&self, buffer: &wgpu::Buffer) -> Result<Vec<f64>, GpuError> {
        self.read_pairs(buffer, (buffer.size() / 8) as usize)
    }
}

struct CgOutcome {
    iterations: usize,
    residual: f64,
    host_syncs: usize,
    convergence: Vec<ConvergenceSample>,
}

struct Report {
    residual: f64,
    exact_residual: f64,
    done: bool,
    exact_done: bool,
}

fn write_u32(data: &mut [u8], offset: usize, value: u32) {
    data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn bind(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn write_ds(data: &mut [u8], offset: usize, value: Ds) {
    data[offset..offset + 4].copy_from_slice(&value.hi.to_le_bytes());
    data[offset + 4..offset + 8].copy_from_slice(&value.lo.to_le_bytes());
}

fn interleave(values: &[f64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 8);
    for &value in values {
        let pair = Ds::from_f64(value);
        bytes.extend_from_slice(&pair.hi.to_le_bytes());
        bytes.extend_from_slice(&pair.lo.to_le_bytes());
    }
    bytes
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn make_layout(
    device: &wgpu::Device,
    label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    })
}

fn make_pipeline(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    layout: &wgpu::BindGroupLayout,
    entry: &str,
) -> wgpu::ComputePipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn uniform_entry(binding: u32, bytes: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(bytes),
        },
        count: None,
    }
}

#[cfg(test)]
mod tests {
    use super::PROJECTION3D_WGSL;
    use crate::float_float::WGSL as DS_WGSL;

    #[test]
    fn kernel_parses_and_validates() {
        let source = format!("{DS_WGSL}\n{PROJECTION3D_WGSL}");
        match naga::front::wgsl::parse_str(&source) {
            Ok(module) => {
                let mut validator = naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::all(),
                );
                if let Err(error) = validator.validate(&module) {
                    panic!("projection3d failed validation: {error:?}");
                }
            }
            Err(error) => panic!(
                "projection3d failed to parse: {}",
                error.emit_to_string(&source)
            ),
        }
    }
}

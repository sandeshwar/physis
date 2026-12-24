//! Pressure projection on the device.
//!
//! The momentum projection of `physis-discir`'s 2D incompressible flow is a
//! masked five-point Poisson solve for the kinematic pressure `φ = p / ρ`
//! followed by `u ← u* − dt ∇φ` on the staggered faces. This module carries the
//! same operator on the GPU in double-single, so the pressure solve that used
//! to be a host-side sweep per CG iteration no longer needs the host.
//!
//! # Solver
//!
//! [`PressureProjection`] compiles a Jacobi-preconditioned conjugate-gradient
//! solve over the cell-centred fluid mask (solid cells pinned to zero, walls
//! Neumann, periodic sides wrapped when both opposing sides are periodic). The
//! CG recurrence is kept on the device in a compact scalar block: a chunk of
//! iterations runs in one submission and the host reads the residual only at
//! chunk boundaries. Convergence is evaluated on the device against the same
//! `1e-11` relative residual the CPU solve uses, and a periodic exact-residual
//! restart (every 256 iterations, matching `flow/pressure.rs`) guards against
//! recursive-residual drift.
//!
//! The Jacobi preconditioner is far weaker than the CPU solve's IC(0), so the
//! device solve takes more iterations (roughly proportional to the grid size
//! rather than to its square root); [`PressureSolution::iterations`] and
//! [`PressureSolution::convergence`] report the cost.
//!
//! # Velocity update
//!
//! [`PressureProjection::project`] also subtracts `dt ∇φ` on the staggered
//! faces, keeping faces touching the immersed body at their predicted value
//! and enforcing the wall/periodic velocity conditions, exactly as
//! `flow::project_velocity` does on the host.

use crate::device::{Device, GpuError};
use crate::float_float::{Ds, WGSL as DS_WGSL};
use crate::stencil::Grid;
use crate::support::{map_buffer, read_back, storage_entry};

const PROJECTION_WGSL: &str = include_str!("projection.wgsl");

/// Compute workgroup size of the reduction kernels.
const WORKGROUP: u32 = 256;

/// Largest number of reduction workgroups; partials hold two sums per group.
const MAX_GROUPS: u32 = 256;

/// Size of the kernel parameter block, in bytes.
const PARAMS_BYTES: u64 = 112;

/// Scalar block slots (`vec2<f32>` double-single pairs): `rz`, `bn2`, `alpha`,
/// `beta`, `residual2`, `mean`, `exact residual2`.
const SCALAR_SLOTS: usize = 7;

/// Control slots (`u32`): recursive `done`, exact-residual `done`.
const CONTROL_SLOTS: usize = 2;

/// Iterations between exact-residual restarts, matching the CPU solver.
const RESTART_INTERVAL: usize = 4096;

/// Boundary condition on one side of the pressure domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectionBc {
    /// A no-slip wall: the pressure has zero normal gradient (mirrored ghost).
    NoSlip,
    /// A periodic side, wrapped when both opposing sides are periodic.
    Periodic,
}

/// Boundary conditions on the four sides of the pressure grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectionBounds {
    /// Low `x` side.
    pub left: ProjectionBc,
    /// High `x` side.
    pub right: ProjectionBc,
    /// Low `y` side.
    pub bottom: ProjectionBc,
    /// High `y` side.
    pub top: ProjectionBc,
}

impl ProjectionBounds {
    /// No-slip walls on every side (a closed tank).
    #[must_use]
    pub fn no_slip() -> Self {
        Self {
            left: ProjectionBc::NoSlip,
            right: ProjectionBc::NoSlip,
            bottom: ProjectionBc::NoSlip,
            top: ProjectionBc::NoSlip,
        }
    }

    /// Periodic in both directions.
    #[must_use]
    pub fn periodic() -> Self {
        Self {
            left: ProjectionBc::Periodic,
            right: ProjectionBc::Periodic,
            bottom: ProjectionBc::Periodic,
            top: ProjectionBc::Periodic,
        }
    }

    /// Periodic streamwise (`x`), no-slip channel walls (`y`).
    #[must_use]
    pub fn channel() -> Self {
        Self {
            left: ProjectionBc::Periodic,
            right: ProjectionBc::Periodic,
            bottom: ProjectionBc::NoSlip,
            top: ProjectionBc::NoSlip,
        }
    }
}

/// Configuration of one projection solve.
#[derive(Clone, Copy, Debug)]
pub struct ProjectionConfig {
    /// Cell width in metres.
    pub dx: f64,
    /// Cell height in metres.
    pub dy: f64,
    /// Boundary conditions of the pressure domain.
    pub bounds: ProjectionBounds,
    /// Relative residual tolerance of the Poisson solve.
    pub tolerance: f64,
    /// Maximum number of CG iterations.
    pub max_iterations: usize,
    /// Iterations between host syncs / exact-residual checks.
    pub checkpoint: usize,
}

impl ProjectionConfig {
    /// Defaults for a cell size: no-slip walls, `1e-11` tolerance, 4000
    /// iterations and a 64-iteration checkpoint.
    #[must_use]
    pub fn new(dx: f64, dy: f64) -> Self {
        Self {
            dx,
            dy,
            bounds: ProjectionBounds::no_slip(),
            tolerance: 1.0e-11,
            max_iterations: 4000,
            checkpoint: 64,
        }
    }

    /// Sets the boundary conditions.
    #[must_use]
    pub fn with_bounds(mut self, bounds: ProjectionBounds) -> Self {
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

/// One residual sample of the CG convergence curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConvergenceSample {
    /// Iterations completed at the sample.
    pub iterations: usize,
    /// Relative residual `||r|| / ||b||` at the sample.
    pub residual: f64,
}

/// Result of solving the pressure Poisson equation on the device.
#[derive(Clone, Debug)]
pub struct PressureSolution {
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

/// Result of projecting a staggered predictor velocity on the device.
#[derive(Clone, Debug)]
pub struct ProjectionOutcome {
    /// Corrected `x`-face velocity, row-major `j * (nx + 1) + i`.
    pub velocity_x: Vec<f64>,
    /// Corrected `y`-face velocity, row-major `j * nx + i`.
    pub velocity_y: Vec<f64>,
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

struct Pipelines {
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
}

struct ProjectionBuffers {
    params: wgpu::Buffer,
    b: wgpu::Buffer,
    x: wgpu::Buffer,
    xc: wgpu::Buffer,
    velocity_x: wgpu::Buffer,
    velocity_y: wgpu::Buffer,
    scalars: wgpu::Buffer,
    control: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// A GPU-resident Jacobi-PCG pressure projection.
pub struct PressureProjection<'a> {
    device: &'a Device,
    grid: Grid,
    config: ProjectionConfig,
    nx: u32,
    ny: u32,
    cells: usize,
    groups: u32,
    fluid_count: u32,
    fluid_host: Vec<bool>,
    pipelines: Pipelines,
    buffers: ProjectionBuffers,
}

impl<'a> PressureProjection<'a> {
    /// Compiles the projection kernels and allocates the double-single planes.
    ///
    /// `body` is an optional row-major `j * nx + i` cell mask (true on the
    /// immersed body). `None` treats every cell as fluid.
    ///
    /// # Errors
    ///
    /// Rejects an invalid cell size or tolerance, a body mask of the wrong
    /// length, or a grid that does not fit the adapter's limits.
    pub fn new(
        device: &'a Device,
        grid: Grid,
        config: ProjectionConfig,
        body: Option<&[bool]>,
    ) -> Result<Self, GpuError> {
        if !(config.dx.is_finite() && config.dx > 0.0 && config.dy.is_finite() && config.dy > 0.0) {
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
        let nx = grid.width();
        let ny = grid.height();
        let cells = (nx as usize) * (ny as usize);
        if let Some(body) = body
            && body.len() != cells
        {
            return Err(GpuError::InvalidConfig(format!(
                "body mask needs {nx} x {ny} cells, got {}",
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
        let wrap_x = config.bounds.left == ProjectionBc::Periodic
            && config.bounds.right == ProjectionBc::Periodic;
        let wrap_y = config.bounds.bottom == ProjectionBc::Periodic
            && config.bounds.top == ProjectionBc::Periodic;
        let mut fluid_count = 0_u32;
        for j in 0..ny as usize {
            for i in 0..nx as usize {
                let index = j * nx as usize + i;
                let is_fluid = body.is_none_or(|body| !body[index]);
                if !is_fluid {
                    diag[index] = 1.0;
                    inv_diag[index] = 1.0;
                    continue;
                }
                fluid[index] = 1;
                fluid_count += 1;
                let mut sum = 0.0;
                let west = if i > 0 {
                    body.is_none_or(|body| !body[j * nx as usize + i - 1])
                } else {
                    wrap_x && body.is_none_or(|body| !body[j * nx as usize + nx as usize - 1])
                };
                let east = if i + 1 < nx as usize {
                    body.is_none_or(|body| !body[j * nx as usize + i + 1])
                } else {
                    wrap_x && body.is_none_or(|body| !body[j * nx as usize])
                };
                let south = if j > 0 {
                    body.is_none_or(|body| !body[(j - 1) * nx as usize + i])
                } else {
                    wrap_y && body.is_none_or(|body| !body[(ny as usize - 1) * nx as usize + i])
                };
                let north = if j + 1 < ny as usize {
                    body.is_none_or(|body| !body[(j + 1) * nx as usize + i])
                } else {
                    wrap_y && body.is_none_or(|body| !body[i])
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
                diag[index] = sum;
                inv_diag[index] = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            }
        }

        let wgpu_device = device.wgpu_device();
        let module = wgpu_device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("physis projection kernel"),
            source: wgpu::ShaderSource::Wgsl(format!("{DS_WGSL}\n{PROJECTION_WGSL}").into()),
        });
        let layout = make_layout(
            wgpu_device,
            "physis projection layout",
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
            ],
        );
        let pipeline = |entry: &str| {
            make_pipeline(
                wgpu_device,
                &format!("physis projection {entry}"),
                &module,
                &layout,
                entry,
            )
        };
        let pipelines = Pipelines {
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
        let faces_x = ((nx as usize + 1) * ny as usize) as u64 * 8;
        let faces_y = (nx as usize * (ny as usize + 1)) as u64 * 8;
        let velocity_buffer = |label: &str, size: u64| {
            wgpu_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let params = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis projection params"),
            size: PARAMS_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let fluid_buffer = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis projection fluid mask"),
            size: (cells * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let diag_buffer = pair("physis projection diagonal");
        let inv_diag_buffer = pair("physis projection inverse diagonal");
        let b = pair("physis projection rhs");
        let x = pair("physis projection pressure");
        let xc = pair("physis projection pressure compensation");
        let r = pair("physis projection residual");
        let z = pair("physis projection preconditioned residual");
        let p = pair("physis projection direction");
        let ap = pair("physis projection operator");
        let velocity_x = velocity_buffer("physis projection velocity x", faces_x);
        let velocity_y = velocity_buffer("physis projection velocity y", faces_y);
        let partials = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis projection partials"),
            size: u64::from(2 * MAX_GROUPS) * 8,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scalars = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis projection scalars"),
            size: (SCALAR_SLOTS * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let control = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis projection control"),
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
            label: Some("physis projection bind group"),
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
                bind(10, &velocity_x),
                bind(11, &velocity_y),
                bind(12, &partials),
                bind(13, &scalars),
                bind(14, &control),
                bind(15, &xc),
            ],
        });

        Ok(Self {
            device,
            grid,
            config,
            nx,
            ny,
            cells,
            groups,
            fluid_count,
            fluid_host: fluid.iter().map(|&value| value != 0).collect(),
            pipelines,
            buffers: ProjectionBuffers {
                params,
                b,
                x,
                xc,
                velocity_x,
                velocity_y,
                scalars,
                control,
                bind_group,
            },
        })
    }

    /// The grid this solver operates on.
    #[must_use]
    pub fn grid(&self) -> Grid {
        self.grid
    }

    /// Number of fluid (non-body) cells in the solve.
    #[must_use]
    pub fn fluid_cells(&self) -> u32 {
        self.fluid_count
    }

    /// Solves `-L φ = rhs` with zero-mean `rhs` and returns the zero-mean
    /// potential.
    ///
    /// The right-hand side is given on the cell-centred grid, row-major
    /// `j * nx + i`, and is projected to zero mean over the fluid cells on the
    /// device before the solve. The velocity update is not applied; use
    /// [`Self::project`] for the full projection.
    ///
    /// # Errors
    ///
    /// Rejects a right-hand side or initial guess of the wrong length, or a
    /// device readback failure.
    pub fn solve(
        &mut self,
        rhs: &[f64],
        initial: Option<&[f64]>,
    ) -> Result<PressureSolution, GpuError> {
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
        Ok(PressureSolution {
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
    /// `velocity_x` is row-major `j * (nx + 1) + i` for `i in 0..=nx`,
    /// `j in 0..ny`; `velocity_y` is `j * nx + i` for `i in 0..nx`,
    /// `j in 0..=ny`. Wall-normal faces are pinned and periodic faces are tied
    /// before the divergence is taken, matching `flow::project_velocity`.
    ///
    /// # Errors
    ///
    /// Rejects a non-positive step, velocity arrays of the wrong shape, or a
    /// device readback failure.
    pub fn project(
        &mut self,
        velocity_x: &[f64],
        velocity_y: &[f64],
        dt: f64,
        initial: Option<&[f64]>,
    ) -> Result<ProjectionOutcome, GpuError> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(GpuError::InvalidConfig(
                "time step must be positive and finite".to_owned(),
            ));
        }
        let faces_x = (self.nx as usize + 1) * self.ny as usize;
        let faces_y = self.nx as usize * (self.ny as usize + 1);
        if velocity_x.len() != faces_x || velocity_y.len() != faces_y {
            return Err(GpuError::InvalidConfig(format!(
                "staggered velocity needs {faces_x} x faces and {faces_y} y faces, got {} / {}",
                velocity_x.len(),
                velocity_y.len()
            )));
        }
        let mut vx = velocity_x.to_vec();
        let mut vy = velocity_y.to_vec();
        self.enforce_velocity_bounds(&mut vx, &mut vy);

        self.write_params(dt);
        self.device
            .queue()
            .write_buffer(&self.buffers.velocity_x, 0, &interleave(&vx));
        self.device
            .queue()
            .write_buffer(&self.buffers.velocity_y, 0, &interleave(&vy));
        self.upload_guess(initial)?;
        self.encode_rhs_from_velocity()?;
        let cg = self.run_cg()?;
        self.encode_velocity_update()?;
        let pressure = self.read_pressure()?;
        let velocity_x = self.read_pairs(&self.buffers.velocity_x)?;
        let velocity_y = self.read_pairs(&self.buffers.velocity_y)?;
        Ok(ProjectionOutcome {
            velocity_x,
            velocity_y,
            pressure,
            iterations: cg.iterations,
            residual: cg.residual,
            host_syncs: cg.host_syncs + 3,
            convergence: cg.convergence,
        })
    }

    fn write_params(&self, dt: f64) {
        let mut data = [0_u8; PARAMS_BYTES as usize];
        write_u32(&mut data, 0, self.nx);
        write_u32(&mut data, 4, self.ny);
        write_u32(&mut data, 8, self.cells as u32);
        write_u32(&mut data, 12, self.groups);
        let wrap_x = self.config.bounds.left == ProjectionBc::Periodic
            && self.config.bounds.right == ProjectionBc::Periodic;
        let wrap_y = self.config.bounds.bottom == ProjectionBc::Periodic
            && self.config.bounds.top == ProjectionBc::Periodic;
        write_u32(&mut data, 16, u32::from(wrap_x));
        write_u32(&mut data, 20, u32::from(wrap_y));
        write_u32(
            &mut data,
            24,
            u32::from(self.config.bounds.left == ProjectionBc::NoSlip),
        );
        write_u32(
            &mut data,
            28,
            u32::from(self.config.bounds.right == ProjectionBc::NoSlip),
        );
        write_u32(
            &mut data,
            32,
            u32::from(self.config.bounds.bottom == ProjectionBc::NoSlip),
        );
        write_u32(
            &mut data,
            36,
            u32::from(self.config.bounds.top == ProjectionBc::NoSlip),
        );
        write_u32(&mut data, 40, self.fluid_count);
        let dx = self.config.dx;
        let dy = self.config.dy;
        write_ds(&mut data, 48, Ds::from_f64(1.0 / dx));
        write_ds(&mut data, 56, Ds::from_f64(1.0 / dy));
        write_ds(&mut data, 64, Ds::from_f64(1.0 / (dx * dx)));
        write_ds(&mut data, 72, Ds::from_f64(1.0 / (dy * dy)));
        write_ds(&mut data, 80, Ds::from_f64(1.0 / dt));
        write_ds(&mut data, 88, Ds::from_f64(dt));
        let tolerance = self.config.tolerance;
        write_ds(&mut data, 96, Ds::from_f64(tolerance * tolerance));
        data[104..108].copy_from_slice(&1.0_f32.to_le_bytes());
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
                let fluid = self.is_fluid(index);
                if fluid {
                    sum += value;
                    guess[index] = value;
                }
            }
            if self.fluid_count > 0 {
                let mean = sum / f64::from(self.fluid_count);
                for (index, value) in guess.iter_mut().enumerate() {
                    if self.is_fluid(index) {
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

    fn is_fluid(&self, index: usize) -> bool {
        self.fluid_host[index]
    }

    fn enforce_velocity_bounds(&self, velocity_x: &mut [f64], velocity_y: &mut [f64]) {
        let nx = self.nx as usize;
        let ny = self.ny as usize;
        let bounds = self.config.bounds;
        if bounds.left == ProjectionBc::NoSlip {
            for j in 0..ny {
                velocity_x[j * (nx + 1)] = 0.0;
            }
        }
        if bounds.right == ProjectionBc::NoSlip {
            for j in 0..ny {
                velocity_x[j * (nx + 1) + nx] = 0.0;
            }
        }
        if bounds.left == ProjectionBc::Periodic && bounds.right == ProjectionBc::Periodic {
            for j in 0..ny {
                velocity_x[j * (nx + 1) + nx] = velocity_x[j * (nx + 1)];
            }
        }
        if bounds.bottom == ProjectionBc::NoSlip {
            velocity_y[..nx].fill(0.0);
        }
        if bounds.top == ProjectionBc::NoSlip {
            for i in 0..nx {
                velocity_y[ny * nx + i] = 0.0;
            }
        }
        if bounds.bottom == ProjectionBc::Periodic && bounds.top == ProjectionBc::Periodic {
            for i in 0..nx {
                velocity_y[ny * nx + i] = velocity_y[i];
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
        self.device.queue().submit(Some(encoder.finish()));
        Ok(())
    }

    fn face_groups_x(&self) -> u32 {
        let faces = (self.nx as usize + 1) * self.ny as usize;
        (faces as u32).div_ceil(WORKGROUP)
    }

    fn face_groups_y(&self) -> u32 {
        let faces = self.nx as usize * (self.ny as usize + 1);
        (faces as u32).div_ceil(WORKGROUP)
    }

    fn encoder(&self) -> wgpu::CommandEncoder {
        self.device
            .wgpu_device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("physis projection encoder"),
            })
    }

    fn pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        groups: u32,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("physis projection pass"),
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
                label: Some("physis projection report"),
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
        let primary = self.read_pairs(&self.buffers.x)?;
        let compensation = self.read_pairs(&self.buffers.xc)?;
        Ok(primary
            .iter()
            .zip(&compensation)
            .map(|(value, correction)| value + correction)
            .collect())
    }

    fn read_pairs(&self, buffer: &wgpu::Buffer) -> Result<Vec<f64>, GpuError> {
        let pairs = if std::ptr::eq(buffer, &self.buffers.velocity_x) {
            (self.nx as usize + 1) * self.ny as usize
        } else if std::ptr::eq(buffer, &self.buffers.velocity_y) {
            self.nx as usize * (self.ny as usize + 1)
        } else {
            self.cells
        };
        let raw = read_back(self.device, buffer, (pairs * 8) as u64)?;
        Ok(raw
            .chunks_exact(2)
            .map(|chunk| f64::from(chunk[0]) + f64::from(chunk[1]))
            .collect())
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
    use super::PROJECTION_WGSL;
    use crate::float_float::WGSL as DS_WGSL;

    #[test]
    fn kernel_parses_and_validates() {
        let source = format!("{DS_WGSL}\n{PROJECTION_WGSL}");
        match naga::front::wgsl::parse_str(&source) {
            Ok(module) => {
                let mut validator = naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::all(),
                );
                if let Err(error) = validator.validate(&module) {
                    panic!("projection failed validation: {error:?}");
                }
            }
            Err(error) => panic!(
                "projection failed to parse: {}",
                error.emit_to_string(&source)
            ),
        }
    }
}

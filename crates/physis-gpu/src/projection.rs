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
//! # Coarse-grid correction
//!
//! A geometric V-cycle wraps the Jacobi-PCG solve. On each cycle the fine
//! residual is smoothed by damped Jacobi, restricted by a 4-child average to
//! a 2x coarser masked five-point Laplacian, and the coarse correction is
//! prolongated piecewise-constantly back and smoothed again, recursively until
//! the grid is 2 cells wide. The coarsest level is solved with the same
//! Jacobi-PCG kernels as the fine solve. The V-cycle keeps the same `1e-11`
//! relative exact-residual criterion and only replaces the iterations, not the
//! converged problem. [`ProjectionConfig::with_coarse_correction`] turns it off
//! for comparison; without a coarse hierarchy the solver falls back to the fine
//! Jacobi-PCG recurrence.
//!
//! # Velocity update
//!
//! [`PressureProjection::project`] also subtracts `dt ∇φ` on the staggered
//! faces, keeping faces touching the immersed body at their predicted value
//! and enforcing the wall/periodic velocity conditions, exactly as
//! `flow::project_velocity` does on the host.

use crate::device::{Device, GpuError};
use crate::float_float::{Ds, shader_source};
use crate::stencil::Grid;
use crate::support::{map_buffer, read_back, storage_entry, unit_gain};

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

/// Damped-Jacobi smoothing sweeps before and after each coarse correction.
const V_SMOOTH_SWEEPS: u32 = 4;

/// Jacobi-PCG iterations used to solve the coarsest V-cycle level.
const COARSEST_ITERATIONS: usize = 2;

/// V-cycles recorded between host residual checks.
const V_CYCLE_CHUNK: usize = 2;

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
    /// Whether to apply the geometric V-cycle coarse-grid correction.
    pub coarse_correction: bool,
}

impl ProjectionConfig {
    /// Defaults for a cell size: no-slip walls, `1e-11` tolerance, 4000
    /// iterations, a 64-iteration checkpoint and coarse-grid correction on.
    #[must_use]
    pub fn new(dx: f64, dy: f64) -> Self {
        Self {
            dx,
            dy,
            bounds: ProjectionBounds::no_slip(),
            tolerance: 1.0e-11,
            max_iterations: 4000,
            checkpoint: 64,
            coarse_correction: true,
        }
    }

    /// Enables or disables the V-cycle coarse-grid correction.
    ///
    /// With the correction disabled the solver runs the Jacobi-preconditioned
    /// CG recurrence alone, which is the comparison baseline.
    #[must_use]
    pub fn with_coarse_correction(mut self, coarse_correction: bool) -> Self {
        self.coarse_correction = coarse_correction;
        self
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
    /// Solver iterations taken: V-cycles with the coarse correction enabled,
    /// Jacobi-PCG iterations otherwise.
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
    /// Solver iterations taken: V-cycles with the coarse correction enabled,
    /// Jacobi-PCG iterations otherwise.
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
    smooth_x: wgpu::ComputePipeline,
    smooth_commit: wgpu::ComputePipeline,
    restrict_residual: wgpu::ComputePipeline,
    prolongate_add: wgpu::ComputePipeline,
    clear_x: wgpu::ComputePipeline,
    update_u: wgpu::ComputePipeline,
    update_v: wgpu::ComputePipeline,
}

/// One level of the geometric V-cycle: the masked five-point Laplacian and
/// its Jacobi diagonal on a grid (the fine grid or one of its 2x coarsenings).
struct LevelData {
    nx: u32,
    ny: u32,
    cells: usize,
    dx: f64,
    dy: f64,
    fluid: Vec<bool>,
    diag: Vec<f64>,
    inv_diag: Vec<f64>,
    fluid_count: u32,
}

fn level_groups(cells: usize) -> u32 {
    u32::try_from(cells.div_ceil(WORKGROUP as usize))
        .unwrap_or(MAX_GROUPS)
        .clamp(1, MAX_GROUPS)
}

fn build_level(dims: [u32; 2], spacing: [f64; 2], wrap: [bool; 2], fluid: Vec<bool>) -> LevelData {
    let [nx, ny] = dims;
    let [dx, dy] = spacing;
    let cells = (nx as usize) * (ny as usize);
    let inv_dx2 = 1.0 / (dx * dx);
    let inv_dy2 = 1.0 / (dy * dy);
    let nxu = nx as usize;
    let nyu = ny as usize;
    let is_fluid = |i: usize, j: usize| fluid[j * nxu + i];
    let mut diag = vec![0.0_f64; cells];
    let mut inv_diag = vec![0.0_f64; cells];
    let mut fluid_count = 0_u32;
    for j in 0..nyu {
        for i in 0..nxu {
            let index = j * nxu + i;
            if !is_fluid(i, j) {
                diag[index] = 1.0;
                inv_diag[index] = 1.0;
                continue;
            }
            fluid_count += 1;
            let mut sum = 0.0;
            let west = if i > 0 {
                is_fluid(i - 1, j)
            } else {
                wrap[0] && is_fluid(nxu - 1, j)
            };
            let east = if i + 1 < nxu {
                is_fluid(i + 1, j)
            } else {
                wrap[0] && is_fluid(0, j)
            };
            let south = if j > 0 {
                is_fluid(i, j - 1)
            } else {
                wrap[1] && is_fluid(i, nyu - 1)
            };
            let north = if j + 1 < nyu {
                is_fluid(i, j + 1)
            } else {
                wrap[1] && is_fluid(i, 0)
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
    LevelData {
        nx,
        ny,
        cells,
        dx,
        dy,
        fluid,
        diag,
        inv_diag,
        fluid_count,
    }
}

/// A coarse cell is fluid when any of its four fine children is fluid.
fn coarsen_mask(fine: &LevelData) -> Vec<bool> {
    let c_nx = (fine.nx / 2) as usize;
    let c_ny = (fine.ny / 2) as usize;
    let f_nx = fine.nx as usize;
    let mut mask = vec![false; c_nx * c_ny];
    for cj in 0..c_ny {
        for ci in 0..c_nx {
            let mut any = false;
            for dj in 0..2 {
                for di in 0..2 {
                    let index = (2 * ci + di) + f_nx * (2 * cj + dj);
                    any |= fine.fluid[index];
                }
            }
            mask[ci + c_nx * cj] = any;
        }
    }
    mask
}

fn write_level_params(
    device: &Device,
    buffer: &wgpu::Buffer,
    data: &LevelData,
    bounds: ProjectionBounds,
    tolerance: f64,
) {
    let mut bytes = [0_u8; PARAMS_BYTES as usize];
    write_u32(&mut bytes, 0, data.nx);
    write_u32(&mut bytes, 4, data.ny);
    write_u32(&mut bytes, 8, data.cells as u32);
    write_u32(&mut bytes, 12, level_groups(data.cells));
    let wrap_x = bounds.left == ProjectionBc::Periodic && bounds.right == ProjectionBc::Periodic;
    let wrap_y = bounds.bottom == ProjectionBc::Periodic && bounds.top == ProjectionBc::Periodic;
    write_u32(&mut bytes, 16, u32::from(wrap_x));
    write_u32(&mut bytes, 20, u32::from(wrap_y));
    write_u32(
        &mut bytes,
        24,
        u32::from(bounds.left == ProjectionBc::NoSlip),
    );
    write_u32(
        &mut bytes,
        28,
        u32::from(bounds.right == ProjectionBc::NoSlip),
    );
    write_u32(
        &mut bytes,
        32,
        u32::from(bounds.bottom == ProjectionBc::NoSlip),
    );
    write_u32(
        &mut bytes,
        36,
        u32::from(bounds.top == ProjectionBc::NoSlip),
    );
    write_u32(&mut bytes, 40, data.fluid_count);
    write_ds(&mut bytes, 48, Ds::from_f64(1.0 / data.dx));
    write_ds(&mut bytes, 56, Ds::from_f64(1.0 / data.dy));
    write_ds(&mut bytes, 64, Ds::from_f64(1.0 / (data.dx * data.dx)));
    write_ds(&mut bytes, 72, Ds::from_f64(1.0 / (data.dy * data.dy)));
    write_ds(&mut bytes, 80, Ds::from_f64(1.0));
    write_ds(&mut bytes, 88, Ds::from_f64(1.0));
    write_ds(&mut bytes, 96, Ds::from_f64(tolerance * tolerance));
    bytes[104..108].copy_from_slice(&1.0_f32.to_le_bytes());
    device.queue().write_buffer(buffer, 0, &bytes);
}

struct CoarseBuffers {
    params: wgpu::Buffer,
    fluid: wgpu::Buffer,
    diag: wgpu::Buffer,
    inv_diag: wgpu::Buffer,
    b: wgpu::Buffer,
    x: wgpu::Buffer,
    xc: wgpu::Buffer,
    r: wgpu::Buffer,
    z: wgpu::Buffer,
    p: wgpu::Buffer,
    ap: wgpu::Buffer,
    partials: wgpu::Buffer,
    scalars: wgpu::Buffer,
    control: wgpu::Buffer,
}

struct CoarseLevel {
    groups: u32,
    bind_group: wgpu::BindGroup,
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
    /// Factor on the right-hand side and potential held by the device.
    gain: f64,
    coarse: Vec<CoarseLevel>,
}

impl<'a> PressureProjection<'a> {
    // All projection entry points share the same bind group layout.
    const STORAGE_BUFFERS: u32 = 18;

    /// Checks the storage buffer binding limit before compiling the 2D projection.
    pub fn check_limits(device: &Device) -> Result<(), GpuError> {
        let available = device
            .wgpu_device()
            .limits()
            .max_storage_buffers_per_shader_stage;
        Self::check_storage_buffers(available)
    }

    fn check_storage_buffers(available: u32) -> Result<(), GpuError> {
        crate::support::check_storage_buffers("2D projection", Self::STORAGE_BUFFERS, available)
    }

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
        // Staggered velocity updates use one thread per face and a
        // one-dimensional dispatch. These are the largest grid buffers.
        let faces_x = (u64::from(nx) + 1) * u64::from(ny);
        let faces_y = u64::from(nx) * (u64::from(ny) + 1);
        let largest_face_count = faces_x.max(faces_y);
        crate::support::check_workload(
            &device.wgpu_device().limits(),
            "2D projection",
            Self::STORAGE_BUFFERS,
            largest_face_count * 8,
            [(largest_face_count as u32).div_ceil(WORKGROUP), 1, 1],
            [WORKGROUP, 1, 1],
        )?;
        let groups = level_groups(cells);
        let wrap = [
            config.bounds.left == ProjectionBc::Periodic
                && config.bounds.right == ProjectionBc::Periodic,
            config.bounds.bottom == ProjectionBc::Periodic
                && config.bounds.top == ProjectionBc::Periodic,
        ];
        let mut fluid_mask = vec![true; cells];
        if let Some(body) = body {
            for (index, mask) in fluid_mask.iter_mut().enumerate() {
                *mask = !body[index];
            }
        }
        let fine_data = build_level([nx, ny], [config.dx, config.dy], wrap, fluid_mask);
        let fluid_count = fine_data.fluid_count;
        let mut level_data = vec![fine_data];
        loop {
            let last = level_data.last().expect("at least one level");
            if last.nx < 4 || last.ny < 4 {
                break;
            }
            if last.nx % 2 != 0 || last.ny % 2 != 0 {
                break;
            }
            let mask = coarsen_mask(last);
            let next = build_level(
                [last.nx / 2, last.ny / 2],
                [last.dx * 2.0, last.dy * 2.0],
                wrap,
                mask,
            );
            level_data.push(next);
        }

        let wgpu_device = device.wgpu_device();
        let module = wgpu_device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("physis projection kernel"),
            source: shader_source(wgpu_device, PROJECTION_WGSL),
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
                storage_entry(16, false),
                storage_entry(17, false),
                storage_entry(18, false),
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
            smooth_x: pipeline("smooth_x"),
            smooth_commit: pipeline("smooth_commit"),
            restrict_residual: pipeline("restrict_residual"),
            prolongate_add: pipeline("prolongate_add"),
            clear_x: pipeline("clear_x"),
            update_u: pipeline("update_u"),
            update_v: pipeline("update_v"),
        };

        let pair = |pairs: usize, label: &str| {
            wgpu_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (pairs * 8) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let partials_buffer = |label: &str| {
            wgpu_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: u64::from(2 * MAX_GROUPS) * 8,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let scalar_buffer = |label: &str| {
            wgpu_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (SCALAR_SLOTS * 8) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let control_buffer = |label: &str| {
            wgpu_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (CONTROL_SLOTS * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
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
        let diag_buffer = pair(cells, "physis projection diagonal");
        let inv_diag_buffer = pair(cells, "physis projection inverse diagonal");
        let b = pair(cells, "physis projection rhs");
        let x = pair(cells, "physis projection pressure");
        let xc = pair(cells, "physis projection pressure compensation");
        let r = pair(cells, "physis projection residual");
        let z = pair(cells, "physis projection preconditioned residual");
        let p = pair(cells, "physis projection direction");
        let ap = pair(cells, "physis projection operator");
        let velocity_x = velocity_buffer("physis projection velocity x", faces_x * 8);
        let velocity_y = velocity_buffer("physis projection velocity y", faces_y * 8);
        let partials = partials_buffer("physis projection partials");
        let scalars = scalar_buffer("physis projection scalars");
        let control = control_buffer("physis projection control");

        let fine = &level_data[0];
        let fluid_u32: Vec<u32> = fine.fluid.iter().map(|&value| u32::from(value)).collect();
        device
            .queue()
            .write_buffer(&fluid_buffer, 0, &u32_bytes(&fluid_u32));
        device
            .queue()
            .write_buffer(&diag_buffer, 0, &interleave(&fine.diag));
        device
            .queue()
            .write_buffer(&inv_diag_buffer, 0, &interleave(&fine.inv_diag));

        let dummy = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis projection dummy"),
            size: 8,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let mut coarse_buffers = Vec::new();
        for (index, data) in level_data.iter().enumerate().skip(1) {
            let label = format!("physis projection level {index}");
            let params = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{label} params")),
                size: PARAMS_BYTES,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let fluid = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{label} fluid")),
                size: (data.cells * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let diag = pair(data.cells, &format!("{label} diagonal"));
            let inv_diag = pair(data.cells, &format!("{label} inverse diagonal"));
            let b = pair(data.cells, &format!("{label} rhs"));
            let x = pair(data.cells, &format!("{label} iterate"));
            let xc = pair(data.cells, &format!("{label} compensation"));
            let r = pair(data.cells, &format!("{label} residual"));
            let z = pair(data.cells, &format!("{label} preconditioned"));
            let p = pair(data.cells, &format!("{label} direction"));
            let ap = pair(data.cells, &format!("{label} operator"));
            let partials = partials_buffer(&format!("{label} partials"));
            let scalars = scalar_buffer(&format!("{label} scalars"));
            let control = control_buffer(&format!("{label} control"));
            write_level_params(device, &params, data, config.bounds, config.tolerance);
            let fluid_u32: Vec<u32> = data.fluid.iter().map(|&value| u32::from(value)).collect();
            device
                .queue()
                .write_buffer(&fluid, 0, &u32_bytes(&fluid_u32));
            device
                .queue()
                .write_buffer(&diag, 0, &interleave(&data.diag));
            device
                .queue()
                .write_buffer(&inv_diag, 0, &interleave(&data.inv_diag));
            coarse_buffers.push(CoarseBuffers {
                params,
                fluid,
                diag,
                inv_diag,
                b,
                x,
                xc,
                r,
                z,
                p,
                ap,
                partials,
                scalars,
                control,
            });
        }

        let coarse: Vec<CoarseLevel> = coarse_buffers
            .iter()
            .enumerate()
            .map(|(index, level)| {
                let next = coarse_buffers.get(index + 1);
                let bind_group = wgpu_device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("physis projection coarse bind group"),
                    layout: &layout,
                    entries: &[
                        bind(0, &level.params),
                        bind(1, &level.fluid),
                        bind(2, &level.diag),
                        bind(3, &level.inv_diag),
                        bind(4, &level.b),
                        bind(5, &level.x),
                        bind(6, &level.r),
                        bind(7, &level.z),
                        bind(8, &level.p),
                        bind(9, &level.ap),
                        bind(10, &dummy),
                        bind(11, &dummy),
                        bind(12, &level.partials),
                        bind(13, &level.scalars),
                        bind(14, &level.control),
                        bind(15, &level.xc),
                        bind(16, next.map_or(&dummy, |coarse| &coarse.b)),
                        bind(17, next.map_or(&dummy, |coarse| &coarse.x)),
                        bind(18, next.map_or(&dummy, |coarse| &coarse.xc)),
                    ],
                });
                let data = &level_data[index + 1];
                CoarseLevel {
                    groups: level_groups(data.cells),
                    bind_group,
                }
            })
            .collect();

        let first_coarse = coarse_buffers.first();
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
                bind(16, first_coarse.map_or(&dummy, |level| &level.b)),
                bind(17, first_coarse.map_or(&dummy, |level| &level.x)),
                bind(18, first_coarse.map_or(&dummy, |level| &level.xc)),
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
            fluid_host: level_data[0].fluid.clone(),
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
            gain: 1.0,
            coarse,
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
        if self.fluid_count == 0 {
            return Ok(PressureSolution {
                pressure: vec![0.0; self.cells],
                iterations: 0,
                residual: 0.0,
                host_syncs: 0,
                convergence: vec![ConvergenceSample {
                    iterations: 0,
                    residual: 0.0,
                }],
            });
        }
        self.gain = unit_gain(rhs.iter().fold(0.0, |a, b| a.max(b.abs())));
        let rhs: Vec<f64> = rhs.iter().map(|value| value * self.gain).collect();
        self.write_params(1.0);
        self.device
            .queue()
            .write_buffer(&self.buffers.b, 0, &interleave(&rhs));
        self.upload_guess(initial)?;
        self.encode_rhs_summary()?;
        let cg = self.run_solver()?;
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

        if self.fluid_count == 0 {
            let zero = vec![0.0; self.cells];
            self.device
                .queue()
                .write_buffer(&self.buffers.velocity_x, 0, &interleave(&vx));
            self.device
                .queue()
                .write_buffer(&self.buffers.velocity_y, 0, &interleave(&vy));
            self.device
                .queue()
                .write_buffer(&self.buffers.x, 0, &interleave(&zero));
            self.device
                .queue()
                .write_buffer(&self.buffers.xc, 0, &interleave(&zero));
            return Ok(ProjectionOutcome {
                velocity_x: vx,
                velocity_y: vy,
                pressure: zero,
                iterations: 0,
                residual: 0.0,
                host_syncs: 0,
                convergence: vec![ConvergenceSample {
                    iterations: 0,
                    residual: 0.0,
                }],
            });
        }

        self.gain = unit_gain(self.largest_divergence(&vx, &vy) / dt);
        self.write_params(dt);
        self.device
            .queue()
            .write_buffer(&self.buffers.velocity_x, 0, &interleave(&vx));
        self.device
            .queue()
            .write_buffer(&self.buffers.velocity_y, 0, &interleave(&vy));
        self.upload_guess(initial)?;
        self.encode_rhs_from_velocity()?;
        let cg = self.run_solver()?;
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

    /// Largest divergence of a staggered velocity over the fluid cells.
    fn largest_divergence(&self, vx: &[f64], vy: &[f64]) -> f64 {
        let nx = self.nx as usize;
        let mut largest = 0.0_f64;
        for (cell, _) in self
            .fluid_host
            .iter()
            .enumerate()
            .filter(|(_, fluid)| **fluid)
        {
            let x = cell + cell / nx;
            let divergence =
                (vx[x + 1] - vx[x]) / self.config.dx + (vy[cell + nx] - vy[cell]) / self.config.dy;
            largest = largest.max(divergence.abs());
        }
        largest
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
        write_ds(&mut data, 80, Ds::from_f64(self.gain / dt));
        write_ds(&mut data, 88, Ds::from_f64(dt / self.gain));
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
                        *value = (*value - mean) * self.gain;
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

    fn level_bind_group(&self, level: usize) -> &wgpu::BindGroup {
        if level == 0 {
            &self.buffers.bind_group
        } else {
            &self.coarse[level - 1].bind_group
        }
    }

    fn level_groups(&self, level: usize) -> u32 {
        if level == 0 {
            self.groups
        } else {
            self.coarse[level - 1].groups
        }
    }

    fn pass_level(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        level: usize,
        groups: u32,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("physis projection level pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, self.level_bind_group(level), &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }

    fn encode_coarsest_cg(&self, encoder: &mut wgpu::CommandEncoder, level: usize) {
        let groups = self.level_groups(level);
        self.pass_level(encoder, &self.pipelines.rhs_sum_partial, level, groups);
        self.pass_level(encoder, &self.pipelines.mean_finalize, level, 1);
        self.pass_level(encoder, &self.pipelines.center_rhs_partial, level, groups);
        self.pass_level(encoder, &self.pipelines.bnorm_finalize, level, 1);
        self.pass_level(encoder, &self.pipelines.restart_apply, level, groups);
        self.pass_level(encoder, &self.pipelines.restart_finalize, level, 1);
        for _ in 0..COARSEST_ITERATIONS {
            self.pass_level(encoder, &self.pipelines.apply_partial, level, groups);
            self.pass_level(encoder, &self.pipelines.apply_finalize, level, 1);
            self.pass_level(encoder, &self.pipelines.update_partial, level, groups);
            self.pass_level(encoder, &self.pipelines.update_finalize, level, 1);
            self.pass_level(encoder, &self.pipelines.direction, level, groups);
        }
        self.pass_level(encoder, &self.pipelines.gauge_partial, level, groups);
        self.pass_level(encoder, &self.pipelines.gauge_finalize, level, 1);
        self.pass_level(encoder, &self.pipelines.gauge_subtract, level, groups);
    }

    fn encode_vcycle(&self, encoder: &mut wgpu::CommandEncoder, level: usize) {
        if level == self.coarse.len() {
            self.encode_coarsest_cg(encoder, level);
            return;
        }
        let groups = self.level_groups(level);
        for _ in 0..V_SMOOTH_SWEEPS {
            self.pass_level(encoder, &self.pipelines.smooth_x, level, groups);
            self.pass_level(encoder, &self.pipelines.smooth_commit, level, groups);
        }
        let coarse_groups = self.level_groups(level + 1);
        self.pass_level(
            encoder,
            &self.pipelines.restrict_residual,
            level,
            coarse_groups,
        );
        self.pass_level(encoder, &self.pipelines.clear_x, level + 1, coarse_groups);
        self.encode_vcycle(encoder, level + 1);
        self.pass_level(encoder, &self.pipelines.prolongate_add, level, groups);
        for _ in 0..V_SMOOTH_SWEEPS {
            self.pass_level(encoder, &self.pipelines.smooth_x, level, groups);
            self.pass_level(encoder, &self.pipelines.smooth_commit, level, groups);
        }
    }

    fn run_solver(&mut self) -> Result<CgOutcome, GpuError> {
        if self.config.coarse_correction && !self.coarse.is_empty() {
            self.run_vcycle()
        } else {
            self.run_cg()
        }
    }

    fn run_vcycle(&mut self) -> Result<CgOutcome, GpuError> {
        let config = self.config;
        let mut syncs = 0usize;
        let mut iterations = 0usize;
        let mut convergence = Vec::new();

        let mut encoder = self.encoder();
        self.encode_verify(&mut encoder);
        let report = self.submit_and_read(encoder, &mut syncs)?;
        convergence.push(ConvergenceSample {
            iterations: 0,
            residual: report.exact_residual,
        });
        let mut previous = report.exact_residual;
        let mut stalls = 0usize;
        if report.exact_done {
            let mut encoder = self.encoder();
            self.encode_gauge(&mut encoder);
            self.device.queue().submit(Some(encoder.finish()));
            return Ok(CgOutcome {
                iterations,
                residual: report.exact_residual,
                host_syncs: syncs,
                convergence,
            });
        }

        while iterations < config.max_iterations {
            let chunk = V_CYCLE_CHUNK.min(config.max_iterations - iterations);
            let mut encoder = self.encoder();
            for _ in 0..chunk {
                self.encode_vcycle(&mut encoder, 0);
            }
            iterations += chunk;
            self.encode_verify(&mut encoder);
            let report = self.submit_and_read(encoder, &mut syncs)?;
            convergence.push(ConvergenceSample {
                iterations,
                residual: report.exact_residual,
            });
            if report.exact_done {
                break;
            }
            if report.exact_residual >= 0.999 * previous {
                stalls += 1;
                if stalls >= 3 {
                    break;
                }
            } else {
                stalls = 0;
            }
            previous = report.exact_residual;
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
                        convergence.push(ConvergenceSample {
                            iterations,
                            residual: restart.residual,
                        });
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
            .map(|(value, correction)| (value + correction) / self.gain)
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
    fn projection_checks_storage_buffer_limit() {
        assert!(matches!(
            super::PressureProjection::check_storage_buffers(17),
            Err(crate::GpuError::LimitExceeded(_))
        ));
        super::PressureProjection::check_storage_buffers(18).unwrap();
    }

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

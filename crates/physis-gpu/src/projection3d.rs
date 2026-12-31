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
//! # Coarse-grid correction
//!
//! A geometric V-cycle wraps the Jacobi-PCG solve. On each cycle the fine
//! residual is smoothed by damped Jacobi, restricted by an 8-child average to
//! a 2x coarser masked seven-point Laplacian, and the coarse correction is
//! prolongated piecewise-constantly back and smoothed again, recursively until
//! the grid is 4 cells wide in every direction. The coarsest level is solved
//! with the same Jacobi-PCG kernels as the fine solve. The V-cycle keeps the
//! same `1e-11` relative exact-residual criterion and only replaces the
//! iterations, not the converged problem. [`ProjectionConfig3D::with_coarse_correction`]
//! turns it off for comparison; without a coarse hierarchy the solver falls
//! back to the fine Jacobi-PCG recurrence.
//!
//! # Velocity update
//!
//! [`PressureProjection3D::project`] also subtracts `dt ∇φ` on the staggered
//! faces, keeping faces touching the immersed body at their predicted value
//! and enforcing the wall/periodic velocity conditions, exactly as
//! `flow3d`'s `step` does on the host.

use crate::device::{Device, GpuError};
use crate::float_float::{Ds, shader_source};
use crate::grid3d::Grid3D;
use crate::projection::{ConvergenceSample, ProjectionBc};
use crate::support::{map_buffer, read_back, storage_entry, unit_gain};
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

/// Damped-Jacobi smoothing sweeps before and after each coarse correction.
const V_SMOOTH_SWEEPS: u32 = 4;

/// Jacobi-PCG iterations used to solve the coarsest V-cycle level.
const COARSEST_ITERATIONS: usize = 2;

/// V-cycles recorded between host residual checks.
const V_CYCLE_CHUNK: usize = 2;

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
    /// Whether to apply the geometric V-cycle coarse-grid correction.
    pub coarse_correction: bool,
}

impl ProjectionConfig3D {
    /// Defaults for a cell size: no-slip walls, `1e-11` tolerance, 4000
    /// iterations, a 64-iteration checkpoint and coarse-grid correction on.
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

/// One level of the geometric V-cycle: the masked seven-point Laplacian and
/// its Jacobi diagonal on a grid (the fine grid or one of its 2x coarsenings).
struct LevelData {
    nx: u32,
    ny: u32,
    nz: u32,
    cells: usize,
    dx: f64,
    dy: f64,
    dz: f64,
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

fn build_level(dims: [u32; 3], spacing: [f64; 3], wrap: [bool; 3], fluid: Vec<bool>) -> LevelData {
    let [nx, ny, nz] = dims;
    let [dx, dy, dz] = spacing;
    let cells = (nx as usize) * (ny as usize) * (nz as usize);
    let inv_dx2 = 1.0 / (dx * dx);
    let inv_dy2 = 1.0 / (dy * dy);
    let inv_dz2 = 1.0 / (dz * dz);
    let nxu = nx as usize;
    let nyu = ny as usize;
    let nzu = nz as usize;
    let is_fluid = |i: usize, j: usize, k: usize| fluid[i + nxu * (j + nyu * k)];
    let mut diag = vec![0.0_f64; cells];
    let mut inv_diag = vec![0.0_f64; cells];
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
                fluid_count += 1;
                let mut sum = 0.0;
                let west = if i > 0 {
                    is_fluid(i - 1, j, k)
                } else {
                    wrap[0] && is_fluid(nxu - 1, j, k)
                };
                let east = if i + 1 < nxu {
                    is_fluid(i + 1, j, k)
                } else {
                    wrap[0] && is_fluid(0, j, k)
                };
                let south = if j > 0 {
                    is_fluid(i, j - 1, k)
                } else {
                    wrap[1] && is_fluid(i, nyu - 1, k)
                };
                let north = if j + 1 < nyu {
                    is_fluid(i, j + 1, k)
                } else {
                    wrap[1] && is_fluid(i, 0, k)
                };
                let back = if k > 0 {
                    is_fluid(i, j, k - 1)
                } else {
                    wrap[2] && is_fluid(i, j, nzu - 1)
                };
                let front = if k + 1 < nzu {
                    is_fluid(i, j, k + 1)
                } else {
                    wrap[2] && is_fluid(i, j, 0)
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
    LevelData {
        nx,
        ny,
        nz,
        cells,
        dx,
        dy,
        dz,
        fluid,
        diag,
        inv_diag,
        fluid_count,
    }
}

/// A coarse cell is fluid when any of its eight fine children is fluid.
fn coarsen_mask(fine: &LevelData) -> Vec<bool> {
    let c_nx = (fine.nx / 2) as usize;
    let c_ny = (fine.ny / 2) as usize;
    let c_nz = (fine.nz / 2) as usize;
    let f_nx = fine.nx as usize;
    let f_ny = fine.ny as usize;
    let mut mask = vec![false; c_nx * c_ny * c_nz];
    for ck in 0..c_nz {
        for cj in 0..c_ny {
            for ci in 0..c_nx {
                let mut any = false;
                for dk in 0..2 {
                    for dj in 0..2 {
                        for di in 0..2 {
                            let index =
                                (2 * ci + di) + f_nx * ((2 * cj + dj) + f_ny * (2 * ck + dk));
                            any |= fine.fluid[index];
                        }
                    }
                }
                mask[ci + c_nx * (cj + c_ny * ck)] = any;
            }
        }
    }
    mask
}

fn write_level_params(
    device: &Device,
    buffer: &wgpu::Buffer,
    data: &LevelData,
    bounds: ProjectionBounds3D,
    tolerance: f64,
) {
    let mut bytes = [0_u8; PARAMS_BYTES as usize];
    write_u32(&mut bytes, 0, data.nx);
    write_u32(&mut bytes, 4, data.ny);
    write_u32(&mut bytes, 8, data.nz);
    write_u32(&mut bytes, 12, data.cells as u32);
    let wrap_x = bounds.left == ProjectionBc::Periodic && bounds.right == ProjectionBc::Periodic;
    let wrap_y = bounds.bottom == ProjectionBc::Periodic && bounds.top == ProjectionBc::Periodic;
    let wrap_z = bounds.back == ProjectionBc::Periodic && bounds.front == ProjectionBc::Periodic;
    write_u32(&mut bytes, 16, u32::from(wrap_x));
    write_u32(&mut bytes, 20, u32::from(wrap_y));
    write_u32(&mut bytes, 24, u32::from(wrap_z));
    write_u32(&mut bytes, 28, level_groups(data.cells));
    write_u32(
        &mut bytes,
        32,
        u32::from(bounds.left == ProjectionBc::NoSlip),
    );
    write_u32(
        &mut bytes,
        36,
        u32::from(bounds.right == ProjectionBc::NoSlip),
    );
    write_u32(
        &mut bytes,
        40,
        u32::from(bounds.bottom == ProjectionBc::NoSlip),
    );
    write_u32(
        &mut bytes,
        44,
        u32::from(bounds.top == ProjectionBc::NoSlip),
    );
    write_u32(
        &mut bytes,
        48,
        u32::from(bounds.back == ProjectionBc::NoSlip),
    );
    write_u32(
        &mut bytes,
        52,
        u32::from(bounds.front == ProjectionBc::NoSlip),
    );
    write_u32(&mut bytes, 56, data.fluid_count);
    write_ds(&mut bytes, 64, Ds::from_f64(1.0 / data.dx));
    write_ds(&mut bytes, 72, Ds::from_f64(1.0 / data.dy));
    write_ds(&mut bytes, 80, Ds::from_f64(1.0 / data.dz));
    write_ds(&mut bytes, 88, Ds::from_f64(1.0 / (data.dx * data.dx)));
    write_ds(&mut bytes, 96, Ds::from_f64(1.0 / (data.dy * data.dy)));
    write_ds(&mut bytes, 104, Ds::from_f64(1.0 / (data.dz * data.dz)));
    write_ds(&mut bytes, 112, Ds::from_f64(1.0));
    write_ds(&mut bytes, 120, Ds::from_f64(1.0));
    write_ds(&mut bytes, 128, Ds::from_f64(tolerance * tolerance));
    bytes[136..140].copy_from_slice(&1.0_f32.to_le_bytes());
    device.queue().write_buffer(buffer, 0, &bytes);
}

struct CoarseBuffers3D {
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

struct CoarseLevel3D {
    groups: u32,
    bind_group: wgpu::BindGroup,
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
    smooth_x: wgpu::ComputePipeline,
    smooth_commit: wgpu::ComputePipeline,
    restrict_residual: wgpu::ComputePipeline,
    prolongate_add: wgpu::ComputePipeline,
    clear_x: wgpu::ComputePipeline,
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
    /// Factor on the right-hand side and potential held by the device.
    gain: f64,
    coarse: Vec<CoarseLevel3D>,
}

impl<'a> PressureProjection3D<'a> {
    // All projection entry points share the same bind group layout.
    const STORAGE_BUFFERS: u32 = 19;

    /// Checks the storage buffer binding limit before compiling the 3D projection.
    pub fn check_limits(device: &Device) -> Result<(), GpuError> {
        let available = device
            .wgpu_device()
            .limits()
            .max_storage_buffers_per_shader_stage;
        Self::check_storage_buffers(available)
    }

    fn check_storage_buffers(available: u32) -> Result<(), GpuError> {
        crate::support::check_storage_buffers("3D projection", Self::STORAGE_BUFFERS, available)
    }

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
        // Staggered velocity updates use one thread per face and a
        // one-dimensional dispatch. These are the largest grid buffers.
        let (faces_x, faces_y, faces_z) = face_counts(grid);
        let largest_face_count = faces_x.max(faces_y).max(faces_z) as u64;
        crate::support::check_workload(
            &device.wgpu_device().limits(),
            "3D projection",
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
            config.bounds.back == ProjectionBc::Periodic
                && config.bounds.front == ProjectionBc::Periodic,
        ];
        let mut fluid_mask = vec![true; cells];
        if let Some(body) = body {
            for (index, mask) in fluid_mask.iter_mut().enumerate() {
                *mask = !body[index];
            }
        }
        let fine_data = build_level(
            [nx, ny, nz],
            [config.dx, config.dy, config.dz],
            wrap,
            fluid_mask,
        );
        let fluid_count = fine_data.fluid_count;
        let mut level_data = vec![fine_data];
        loop {
            let last = level_data.last().expect("at least one level");
            if last.nx < 4 || last.ny < 4 || last.nz < 4 {
                break;
            }
            if last.nx % 2 != 0 || last.ny % 2 != 0 || last.nz % 2 != 0 {
                break;
            }
            let mask = coarsen_mask(last);
            let next = build_level(
                [last.nx / 2, last.ny / 2, last.nz / 2],
                [last.dx * 2.0, last.dy * 2.0, last.dz * 2.0],
                wrap,
                mask,
            );
            level_data.push(next);
        }

        let wgpu_device = device.wgpu_device();
        let module = wgpu_device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("physis projection3d kernel"),
            source: shader_source(wgpu_device, PROJECTION3D_WGSL),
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
                storage_entry(17, false),
                storage_entry(18, false),
                storage_entry(19, false),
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
            smooth_x: pipeline("smooth_x"),
            smooth_commit: pipeline("smooth_commit"),
            restrict_residual: pipeline("restrict_residual"),
            prolongate_add: pipeline("prolongate_add"),
            clear_x: pipeline("clear_x"),
            update_u: pipeline("update_u"),
            update_v: pipeline("update_v"),
            update_w: pipeline("update_w"),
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
        let diag_buffer = pair(cells, "physis projection3d diagonal");
        let inv_diag_buffer = pair(cells, "physis projection3d inverse diagonal");
        let b = pair(cells, "physis projection3d rhs");
        let x = pair(cells, "physis projection3d pressure");
        let xc = pair(cells, "physis projection3d pressure compensation");
        let r = pair(cells, "physis projection3d residual");
        let z = pair(cells, "physis projection3d preconditioned residual");
        let p = pair(cells, "physis projection3d direction");
        let ap = pair(cells, "physis projection3d operator");
        let partials = partials_buffer("physis projection3d partials");
        let scalars = scalar_buffer("physis projection3d scalars");
        let control = control_buffer("physis projection3d control");

        let fluid_u32: Vec<u32> = level_data[0]
            .fluid
            .iter()
            .map(|&value| u32::from(value))
            .collect();
        device
            .queue()
            .write_buffer(&fluid_buffer, 0, &u32_bytes(&fluid_u32));
        device
            .queue()
            .write_buffer(&diag_buffer, 0, &interleave(&level_data[0].diag));
        device
            .queue()
            .write_buffer(&inv_diag_buffer, 0, &interleave(&level_data[0].inv_diag));

        let dummy = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis projection3d dummy"),
            size: 8,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let mut coarse_buffers = Vec::new();
        for (index, data) in level_data.iter().enumerate().skip(1) {
            let label = format!("physis projection3d level {index}");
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
            coarse_buffers.push(CoarseBuffers3D {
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

        let coarse: Vec<CoarseLevel3D> = coarse_buffers
            .iter()
            .enumerate()
            .map(|(index, level)| {
                let next = coarse_buffers.get(index + 1);
                let bind_group = wgpu_device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("physis projection3d coarse bind group"),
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
                        bind(12, &dummy),
                        bind(13, &level.partials),
                        bind(14, &level.scalars),
                        bind(15, &level.control),
                        bind(16, &level.xc),
                        bind(17, next.map_or(&dummy, |coarse| &coarse.b)),
                        bind(18, next.map_or(&dummy, |coarse| &coarse.x)),
                        bind(19, next.map_or(&dummy, |coarse| &coarse.xc)),
                    ],
                });
                let data = &level_data[index + 1];
                CoarseLevel3D {
                    groups: level_groups(data.cells),
                    bind_group,
                }
            })
            .collect();

        let first_coarse = coarse_buffers.first();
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
                bind(17, first_coarse.map_or(&dummy, |level| &level.b)),
                bind(18, first_coarse.map_or(&dummy, |level| &level.x)),
                bind(19, first_coarse.map_or(&dummy, |level| &level.xc)),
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
            fluid_host: level_data[0].fluid.clone(),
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
            gain: 1.0,
            coarse,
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
        if self.fluid_count == 0 {
            return Ok(PressureSolution3D {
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

        if self.fluid_count == 0 {
            let zero = vec![0.0; self.cells];
            self.device
                .queue()
                .write_buffer(self.buffers.velocity.x_buffer(), 0, &interleave(&vx));
            self.device
                .queue()
                .write_buffer(self.buffers.velocity.y_buffer(), 0, &interleave(&vy));
            self.device
                .queue()
                .write_buffer(self.buffers.velocity.z_buffer(), 0, &interleave(&vz));
            self.device
                .queue()
                .write_buffer(&self.buffers.x, 0, &interleave(&zero));
            self.device
                .queue()
                .write_buffer(&self.buffers.xc, 0, &interleave(&zero));
            return Ok(CgOutcome {
                iterations: 0,
                residual: 0.0,
                host_syncs: 0,
                convergence: vec![ConvergenceSample {
                    iterations: 0,
                    residual: 0.0,
                }],
            });
        }

        self.gain = unit_gain(self.largest_divergence(&vx, &vy, &vz) / dt);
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
        let cg = self.run_solver()?;
        self.encode_velocity_update()?;
        Ok(cg)
    }

    /// Largest divergence of a staggered velocity over the fluid cells.
    fn largest_divergence(&self, vx: &[f64], vy: &[f64], vz: &[f64]) -> f64 {
        let [nx, ny] = [self.nx, self.ny].map(|n| n as usize);
        let config = &self.config;
        let mut largest = 0.0_f64;
        for (cell, _) in self
            .fluid_host
            .iter()
            .enumerate()
            .filter(|(_, fluid)| **fluid)
        {
            let (i, j, k) = (cell % nx, cell / nx % ny, cell / nx / ny);
            let x = i + (nx + 1) * (j + ny * k);
            let y = i + nx * (j + (ny + 1) * k);
            let divergence = (vx[x + 1] - vx[x]) / config.dx
                + (vy[y + nx] - vy[y]) / config.dy
                + (vz[cell + nx * ny] - vz[cell]) / config.dz;
            largest = largest.max(divergence.abs());
        }
        largest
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
        write_ds(&mut data, 112, Ds::from_f64(self.gain / dt));
        write_ds(&mut data, 120, Ds::from_f64(dt / self.gain));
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
            label: Some("physis projection3d level pass"),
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
        // These are sums of squares. Clamping with max(0) would turn
        // a NaN into an apparent zero residual at the host checkpoint.
        let residual = scalar(4).sqrt();
        let exact_residual = scalar(6).sqrt();
        if !residual.is_finite() || !exact_residual.is_finite() {
            return Err(GpuError::Readback(
                "invalid 3D pressure residual".to_owned(),
            ));
        }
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
            .map(|(value, correction)| (value + correction) / self.gain)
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
    fn projection_checks_storage_buffer_limit() {
        assert!(matches!(
            super::PressureProjection3D::check_storage_buffers(18),
            Err(crate::GpuError::LimitExceeded(_))
        ));
        super::PressureProjection3D::check_storage_buffers(19).unwrap();
    }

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

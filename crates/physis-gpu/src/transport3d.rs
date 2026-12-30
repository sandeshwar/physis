//! Double-single 3D flux-form advection–diffusion.
//!
//! This is the GPU counterpart of `physis-discir`'s `AdvectionDiffusion3D`:
//! the same conservative face flux
//! `capacity * u * phi - k * dphi/dn` over the 7-point stencil, with capacity
//! from the upwind cell, harmonically averaged conductivity
//! `k = capacity * diffusivity`, piecewise cell properties, Neumann walls and
//! the CPU solver's direction-consistent upwind reconstruction.
//!
//! Both advective schemes (`Upwind`, `SecondOrderUpwind`,
//! `LimitedSecondOrderUpwind`) and both time integrators (`Euler`, `Heun`) are
//! implemented, defaulting to the CPU solver's defaults. The state can use
//! Neumann walls, Dirichlet walls (`cell ghost = 2 * wall - interior`, matching
//! `physis-discir`) or periodic wrap on each side independently. The full wall
//! flux — advective and, for Dirichlet, diffusive — is summed by a parallel
//! balance pass so the host ledger sees the same `in`/`out` amounts the CPU
//! ledger reports.
//!
//! # Layout and dispatches
//!
//! The field is held in the same haloed layout as `physis-discir`'s
//! `Scalar3D`: `(nx + 2) * (ny + 2) * (nz + 2)` double-single pairs. A Heun
//! step is two cell-parallel stage dispatches (`transport3d_stage.wgsl`) and
//! one boundary-balance dispatch; an Euler step is the same with one stage.
//! The balance pass is a single 256-thread workgroup with a grid-stride loop
//! over the six walls and a workgroup-memory reduction, so it scales with the
//! wall area rather than the volume.
//!
//! Steps are batched into one command buffer (up to [`MAX_BATCH`] with the
//! same step length), and every step gets a slot in the balance parameter and
//! totals rings. Timestamps around the cell-parallel passes, when the adapter
//! supports `TIMESTAMP_QUERY`, report GPU-only time separately from the host
//! wall clock.
//!
//! [`DsTransportSolver3D::new_coupled`] builds the staggered-velocity twin for
//! a coupled 3D flow: [`CoupledModel3D`] carries the flat `x`, `y` and `z` face
//! velocities and [`DsTransportSolver3D::update_velocity`] re-uploads them
//! before the next step. Its kernels reproduce `face_fluxes3d` with a
//! staggered `FaceVector3D`, including the direction-consistent upwind
//! reconstruction and the time-averaged boundary ledger.
//!
//! [`DsTransportSolver3D::new_coupled_with_velocity`] instead binds a shared
//! [`crate::StaggeredVelocity3D`] handle, typically from
//! [`crate::PressureProjection3D::velocity`], so the corrected faces never
//! leave the device. Call [`DsTransportSolver3D::flush_steps`] before the next
//! projection overwrites those buffers.

use crate::device::{Device, GpuError};
use crate::float_float::{Ds, shader_source};
use crate::grid3d::Grid3D;
use crate::support::{MAX_PENDING_BATCHES, map_buffer, read_back, storage_entry};
use crate::transport::MaterialBuffers;
use crate::velocity3d::StaggeredVelocity3D;

pub(crate) const STAGE_WGSL: &str = concat!(
    include_str!("transport3d_stage.wgsl"),
    "\n",
    include_str!("transport3d_boundary.wgsl")
);
const BALANCE_WGSL: &str = concat!(
    include_str!("transport3d_balance.wgsl"),
    "\n",
    include_str!("transport3d_boundary.wgsl")
);
const COUPLED_STAGE_WGSL: &str = concat!(
    include_str!("transport3d_coupled_stage.wgsl"),
    "\n",
    include_str!("transport3d_boundary.wgsl")
);
const COUPLED_BALANCE_WGSL: &str = concat!(
    include_str!("transport3d_coupled_balance.wgsl"),
    "\n",
    include_str!("transport3d_boundary.wgsl")
);

/// Bytes of the stage parameter block.
pub(crate) const STAGE_PARAMS_BYTES: u64 = 192;

/// Bytes of one balance parameter block.
const BALANCE_PARAMS_BYTES: u64 = 224;

/// Bytes of one step's boundary totals: `(in, out)` as double-single pairs.
pub(crate) const TOTALS_BYTES: u64 = 16;

/// Largest number of steps recorded into one command buffer.
pub(crate) const MAX_BATCH: u32 = 32;

/// Advective face reconstruction, matching `physis_discir::AdvectionScheme`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AdvectionScheme3D {
    /// First-order upwind: the value of the upstream cell.
    Upwind,
    /// Second-order upwind, `1.5 phi_upstream - 0.5 phi_far_upstream`.
    #[default]
    SecondOrderUpwind,
    /// TVD-limited second-order upwind with a minmod slope limiter,
    /// `phi_upstream + 0.5 minmod(upstream - far, downstream - upstream)`.
    /// Monotone: the face value stays inside the bracket of the upstream and
    /// downstream cells.
    LimitedSecondOrderUpwind,
}

impl AdvectionScheme3D {
    pub(crate) fn code(self) -> u32 {
        match self {
            Self::Upwind => 0,
            Self::SecondOrderUpwind => 1,
            Self::LimitedSecondOrderUpwind => 2,
        }
    }
}

/// Boundary condition on one side of a 3D transport domain.
///
/// These match `physis_discir::grid3d::Bc`: [`Self::Neumann`] mirrors the
/// adjacent interior cell, [`Self::Dirichlet`] puts the wall value on the
/// boundary face so a cell ghost is `2 * wall - interior`, and
/// [`Self::Periodic`] wraps to the opposite side.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum TransportBc3D {
    /// Adiabatic/reflective wall (the default).
    #[default]
    Neumann,
    /// Fixed wall value on the boundary face.
    Dirichlet(f64),
    /// Wrap around to the opposite side.
    Periodic,
}

impl TransportBc3D {
    fn code(self) -> u32 {
        match self {
            Self::Neumann => 0,
            Self::Dirichlet(_) => 1,
            Self::Periodic => 2,
        }
    }

    fn wall(self) -> f64 {
        match self {
            Self::Dirichlet(value) => value,
            Self::Neumann | Self::Periodic => 0.0,
        }
    }
}

/// Boundary conditions for all six sides of a 3D transport domain.
///
/// The side names match `physis_discir::grid3d::Bounds3D`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TransportBounds3D {
    /// Low `x` side.
    pub left: TransportBc3D,
    /// High `x` side.
    pub right: TransportBc3D,
    /// Low `y` side.
    pub bottom: TransportBc3D,
    /// High `y` side.
    pub top: TransportBc3D,
    /// Low `z` side.
    pub back: TransportBc3D,
    /// High `z` side.
    pub front: TransportBc3D,
}

impl TransportBounds3D {
    /// Adiabatic/reflective walls on every side.
    #[must_use]
    pub fn neumann() -> Self {
        Self::default()
    }

    /// Periodic in all three directions.
    #[must_use]
    pub fn periodic() -> Self {
        Self {
            left: TransportBc3D::Periodic,
            right: TransportBc3D::Periodic,
            bottom: TransportBc3D::Periodic,
            top: TransportBc3D::Periodic,
            back: TransportBc3D::Periodic,
            front: TransportBc3D::Periodic,
        }
    }

    /// The same prescribed value on every side.
    #[must_use]
    pub fn dirichlet(value: f64) -> Self {
        let side = TransportBc3D::Dirichlet(value);
        Self {
            left: side,
            right: side,
            bottom: side,
            top: side,
            back: side,
            front: side,
        }
    }

    fn validate(self) -> Result<(), GpuError> {
        let sides = [
            self.left,
            self.right,
            self.bottom,
            self.top,
            self.back,
            self.front,
        ];
        for side in sides {
            if let TransportBc3D::Dirichlet(value) = side
                && !value.is_finite()
            {
                return Err(GpuError::InvalidConfig(
                    "Dirichlet wall value must be finite".to_owned(),
                ));
            }
        }
        Ok(())
    }
}

/// Time integration, matching `physis_discir::TimeScheme`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TimeScheme3D {
    /// One forward Euler stage.
    Euler,
    /// Two-stage Heun.
    #[default]
    Heun,
}

impl TimeScheme3D {
    pub(crate) fn code(self) -> u32 {
        match self {
            Self::Euler => 0,
            Self::Heun => 1,
        }
    }
}

/// Coefficients and control for one 3D thermal advection–diffusion solve.
///
/// `capacity` and `diffusivity` are haloed fields on the same [`Grid3D`] the
/// solver is built for, with the layout of `physis_discir`'s `Scalar3D`; the
/// velocity is uniform, like the 2D [`crate::TransportModel`].
#[derive(Debug, Clone)]
pub struct TransportModel3D {
    /// Cell width in metres.
    pub dx: f64,
    /// Cell height in metres.
    pub dy: f64,
    /// Cell depth in metres.
    pub dz: f64,
    /// Uniform face velocity in m/s.
    pub velocity: [f64; 3],
    /// Volumetric heat capacity in J/(m³·K), haloed.
    pub capacity: Vec<f64>,
    /// Thermal diffusivity in m²/s, haloed.
    pub diffusivity: Vec<f64>,
    /// Advective face reconstruction.
    pub scheme: AdvectionScheme3D,
    /// Time integrator.
    pub time: TimeScheme3D,
    /// Boundary conditions of the transported state. Material properties wrap
    /// at periodic boundaries and extend to physical walls.
    pub bounds: TransportBounds3D,
    /// Largest admissible local Courant number.
    pub max_courant: f64,
}

impl TransportModel3D {
    /// Builds a model with the CPU solver's defaults: second-order upwind and
    /// Heun.
    pub fn new(
        dx: f64,
        dy: f64,
        dz: f64,
        velocity: [f64; 3],
        capacity: Vec<f64>,
        diffusivity: Vec<f64>,
        max_courant: f64,
    ) -> Self {
        let max_courant = if max_courant.is_finite() && max_courant > 0.0 {
            max_courant.min(1.0)
        } else {
            0.5
        };
        Self {
            dx,
            dy,
            dz,
            velocity,
            capacity,
            diffusivity,
            scheme: AdvectionScheme3D::default(),
            time: TimeScheme3D::default(),
            bounds: TransportBounds3D::neumann(),
            max_courant,
        }
    }

    /// Selects the advective reconstruction.
    #[must_use]
    pub fn with_scheme(mut self, scheme: AdvectionScheme3D) -> Self {
        self.scheme = scheme;
        self
    }

    /// Selects the time integrator.
    #[must_use]
    pub fn with_time(mut self, time: TimeScheme3D) -> Self {
        self.time = time;
        self
    }

    /// Selects the boundary conditions of the transported state.
    #[must_use]
    pub fn with_bounds(mut self, bounds: TransportBounds3D) -> Self {
        self.bounds = bounds;
        self
    }

    /// Local CFL rate of cell `(x, y, z)` for a unit step, matching
    /// `CflControl3D::local_cfl` in `physis-discir`.
    pub(crate) fn rate(&self, index: usize) -> f64 {
        let diffusivity = self.diffusivity[index];
        let advective = 2.0 * self.velocity[0].abs() / self.dx
            + 2.0 * self.velocity[1].abs() / self.dy
            + 2.0 * self.velocity[2].abs() / self.dz;
        let diffusive = 2.0
            * diffusivity
            * (1.0 / (self.dx * self.dx) + 1.0 / (self.dy * self.dy) + 1.0 / (self.dz * self.dz));
        advective + diffusive
    }
}

/// Coefficients and control for one coupled 3D thermal–flow solve.
///
/// This is the three-dimensional twin of [`crate::CoupledModel`]: a
/// cell-centred temperature advected by a staggered (x-face, y-face, z-face)
/// velocity field, with piecewise capacity/diffusivity, harmonically averaged
/// conductivity `k = capacity * diffusivity`, configurable boundaries and Heun.
///
/// The face velocities are flat and halo-free, matching
/// [`crate::PressureProjection3D`]:
///
/// - `velocity_x[i + (nx + 1) * (j + ny * k)]` for `i in 0..=nx`;
/// - `velocity_y[i + nx * (j + (ny + 1) * k)]` for `j in 0..=ny`;
/// - `velocity_z[i + nx * (j + ny * k)]` for `k in 0..=nz`.
///
/// The advective reconstruction is direction-consistent per face: for a
/// positive face speed the upstream cell is the one before the face and the
/// far cell two cells upstream, matching `physis-discir`'s
/// `face_fluxes3d` after commit 1618310.
#[derive(Debug, Clone)]
pub struct CoupledModel3D {
    /// Cell width in metres.
    pub dx: f64,
    /// Cell height in metres.
    pub dy: f64,
    /// Cell depth in metres.
    pub dz: f64,
    /// `x` face velocity in m/s.
    pub velocity_x: Vec<f64>,
    /// `y` face velocity in m/s.
    pub velocity_y: Vec<f64>,
    /// `z` face velocity in m/s.
    pub velocity_z: Vec<f64>,
    /// Volumetric heat capacity in J/(m³·K), haloed.
    pub capacity: Vec<f64>,
    /// Thermal diffusivity in m²/s, haloed.
    pub diffusivity: Vec<f64>,
    /// Advective face reconstruction.
    pub scheme: AdvectionScheme3D,
    /// Time integrator.
    pub time: TimeScheme3D,
    /// Boundary conditions of the transported state. Material properties wrap
    /// at periodic boundaries and extend to physical walls.
    pub bounds: TransportBounds3D,
    /// Largest admissible local Courant number.
    pub max_courant: f64,
}

impl CoupledModel3D {
    /// Builds a coupled model with the CPU coupled path's defaults: TVD-limited
    /// second-order upwind (minmod) and Heun.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        dx: f64,
        dy: f64,
        dz: f64,
        velocity_x: Vec<f64>,
        velocity_y: Vec<f64>,
        velocity_z: Vec<f64>,
        capacity: Vec<f64>,
        diffusivity: Vec<f64>,
        max_courant: f64,
    ) -> Self {
        let max_courant = if max_courant.is_finite() && max_courant > 0.0 {
            max_courant.min(1.0)
        } else {
            0.5
        };
        Self {
            dx,
            dy,
            dz,
            velocity_x,
            velocity_y,
            velocity_z,
            capacity,
            diffusivity,
            scheme: AdvectionScheme3D::LimitedSecondOrderUpwind,
            time: TimeScheme3D::default(),
            bounds: TransportBounds3D::neumann(),
            max_courant,
        }
    }

    /// Selects the advective reconstruction.
    #[must_use]
    pub fn with_scheme(mut self, scheme: AdvectionScheme3D) -> Self {
        self.scheme = scheme;
        self
    }

    /// Selects the time integrator.
    #[must_use]
    pub fn with_time(mut self, time: TimeScheme3D) -> Self {
        self.time = time;
        self
    }

    /// Selects the boundary conditions of the transported state.
    #[must_use]
    pub fn with_bounds(mut self, bounds: TransportBounds3D) -> Self {
        self.bounds = bounds;
        self
    }
}

/// The quantities one 3D transport step applied.
#[derive(Debug, Clone, Copy)]
pub struct LocalStep3D {
    /// Step length actually applied, in seconds.
    pub dt: f64,
    /// Largest local Courant number at that step.
    pub max_courant: f64,
}

/// GPU-only time accumulated from timestamp queries.
#[derive(Debug, Clone, Copy)]
pub struct GpuTiming3D {
    /// Steps that contributed a timestamp pair.
    pub steps: u32,
    /// Sum of the per-step GPU durations, in seconds.
    pub seconds: f64,
}

struct Pipelines3D {
    stage1: wgpu::ComputePipeline,
    stage2: wgpu::ComputePipeline,
    balance: wgpu::ComputePipeline,
}

struct Layouts3D {
    stage: wgpu::BindGroupLayout,
    balance: wgpu::BindGroupLayout,
}

/// Uniform-velocity (direction-consistent upwind, Euler or Heun) state.
struct UniformState3D {
    materials: MaterialBuffers,
    velocity: [f64; 3],
    scheme: AdvectionScheme3D,
    time: TimeScheme3D,
    bounds: TransportBounds3D,
    pipelines: Pipelines3D,
    params_stage: wgpu::Buffer,
    stage1_groups: [wgpu::BindGroup; 3],
    stage2_groups: [wgpu::BindGroup; 3],
    euler_groups: [wgpu::BindGroup; 3],
    balance_groups: [wgpu::BindGroup; 3],
}

/// Coupled (staggered-velocity, Euler or Heun) state.
struct CoupledState3D {
    scheme: AdvectionScheme3D,
    time: TimeScheme3D,
    bounds: TransportBounds3D,
    diffusivity: Vec<f64>,
    stage1: wgpu::ComputePipeline,
    stage2: wgpu::ComputePipeline,
    balance: wgpu::ComputePipeline,
    params_stage: wgpu::Buffer,
    stage1_groups: [wgpu::BindGroup; 3],
    stage2_groups: [wgpu::BindGroup; 3],
    euler_groups: [wgpu::BindGroup; 3],
    balance_groups: [wgpu::BindGroup; 3],
    velocity: StaggeredVelocity3D,
}

/// Which 3D transport step the solver was built for.
enum Mode3D {
    Uniform(Box<UniformState3D>),
    Coupled(Box<CoupledState3D>),
}

impl Mode3D {
    fn time(&self) -> TimeScheme3D {
        match self {
            Self::Uniform(state) => state.time,
            Self::Coupled(state) => state.time,
        }
    }
}

/// One submitted batch whose boundary totals have not been read back yet.
struct PendingBatch3D {
    steps: u32,
    dt: f64,
    totals: wgpu::Buffer,
    query_slot: Option<usize>,
}

/// A GPU-resident double-single 3D thermal transport solver.
pub struct DsTransportSolver3D<'a> {
    device: &'a Device,
    grid: Grid3D,
    dx: f64,
    dy: f64,
    dz: f64,
    max_courant: f64,
    max_rate: f64,
    mode: Mode3D,
    params_balance: wgpu::Buffer,
    param_stride: u64,
    state: Vec<wgpu::Buffer>,
    totals: wgpu::Buffer,
    timestamps: bool,
    query_pool: Vec<wgpu::QuerySet>,
    query_next: usize,
    batch_query_slot: Option<usize>,
    encoder: Option<wgpu::CommandEncoder>,
    batch_steps: u32,
    batch_dt: f64,
    batch_limit: u32,
    pending: Vec<PendingBatch3D>,
    current: usize,
    boundary_in: f64,
    boundary_out: f64,
    gpu_seconds: f64,
    gpu_steps: u32,
}

impl<'a> DsTransportSolver3D<'a> {
    fn uniform_rate(grid: Grid3D, model: &TransportModel3D) -> Result<f64, GpuError> {
        let len = grid.len();
        if model.capacity.len() != len || model.diffusivity.len() != len {
            return Err(GpuError::InvalidConfig(format!(
                "capacity/diffusivity need {len} haloed values, got {} / {}",
                model.capacity.len(),
                model.diffusivity.len()
            )));
        }
        if !(model.dx.is_finite()
            && model.dx > 0.0
            && model.dy.is_finite()
            && model.dy > 0.0
            && model.dz.is_finite()
            && model.dz > 0.0)
        {
            return Err(GpuError::InvalidConfig(
                "cell size must be positive and finite".to_owned(),
            ));
        }
        if model.velocity.iter().any(|speed| !speed.is_finite()) {
            return Err(GpuError::InvalidConfig(
                "velocity must be finite".to_owned(),
            ));
        }
        model.bounds.validate()?;
        for z in 0..grid.nz() {
            for y in 0..grid.ny() {
                for x in 0..grid.nx() {
                    let index = grid.index(x, y, z);
                    let capacity = model.capacity[index];
                    if !(capacity.is_finite() && capacity > 0.0) {
                        return Err(GpuError::InvalidConfig(
                            "capacity must be positive and finite".to_owned(),
                        ));
                    }
                    let diffusivity = model.diffusivity[index];
                    if !(diffusivity.is_finite() && diffusivity >= 0.0) {
                        return Err(GpuError::InvalidConfig(
                            "diffusivity must be non-negative and finite".to_owned(),
                        ));
                    }
                }
            }
        }

        let mut max_rate = 0.0_f64;
        for z in 0..grid.nz() {
            for y in 0..grid.ny() {
                for x in 0..grid.nx() {
                    let rate = model.rate(grid.index(x, y, z));
                    if !rate.is_finite() {
                        return Err(GpuError::InvalidConfig(
                            "local CFL rate is not finite".to_owned(),
                        ));
                    }
                    max_rate = max_rate.max(rate);
                }
            }
        }

        Ok(max_rate)
    }

    /// Refreshes the material planes of a uniform-velocity model in place.
    pub fn update_materials(&mut self, model: &TransportModel3D) -> Result<(), GpuError> {
        let Mode3D::Uniform(state) = &self.mode else {
            return Err(GpuError::InvalidConfig(
                "expected a uniform-velocity model".to_owned(),
            ));
        };
        if self.dx != model.dx
            || self.dy != model.dy
            || self.dz != model.dz
            || state.velocity != model.velocity
            || state.bounds != model.bounds
            || state.time != model.time
            || state.scheme != model.scheme
        {
            return Err(GpuError::InvalidConfig(
                "material updates require unchanged geometry, velocity, bounds and schemes"
                    .to_owned(),
            ));
        }
        let max_rate = Self::uniform_rate(self.grid, model)?;
        self.flush()?;
        let Mode3D::Uniform(state) = &self.mode else {
            unreachable!()
        };
        state
            .materials
            .write(self.device, &model.capacity, &model.diffusivity);
        self.max_rate = max_rate;
        self.max_courant = model.max_courant;
        Ok(())
    }

    /// Compiles the kernels and allocates the double-single planes.
    pub fn new(
        device: &'a Device,
        grid: Grid3D,
        model: TransportModel3D,
    ) -> Result<Self, GpuError> {
        let max_rate = Self::uniform_rate(grid, &model)?;
        check_grid3d(device, grid, 6)?;
        let wgpu_device = device.wgpu_device();
        let stage_module =
            shader_module(wgpu_device, "physis transport 3d stage kernel", STAGE_WGSL);
        let balance_module = shader_module(
            wgpu_device,
            "physis transport 3d balance kernel",
            BALANCE_WGSL,
        );

        let layouts = Layouts3D {
            stage: make_layout(
                wgpu_device,
                "physis transport 3d stage layout",
                &[
                    uniform_entry(0, STAGE_PARAMS_BYTES),
                    storage_entry(1, true),
                    storage_entry(2, false),
                    storage_entry(3, true),
                    storage_entry(4, true),
                    storage_entry(5, true),
                    storage_entry(6, false),
                ],
            ),
            balance: make_layout(
                wgpu_device,
                "physis transport 3d balance layout",
                &[
                    uniform_entry_dynamic(0, BALANCE_PARAMS_BYTES),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, true),
                    storage_entry(4, true),
                    storage_entry(5, false),
                ],
            ),
        };
        let pipelines = Pipelines3D {
            stage1: make_pipeline(
                wgpu_device,
                "physis transport 3d stage1 pipeline",
                &stage_module,
                &layouts.stage,
                "stage1",
            ),
            stage2: make_pipeline(
                wgpu_device,
                "physis transport 3d stage2 pipeline",
                &stage_module,
                &layouts.stage,
                "stage2",
            ),
            balance: make_pipeline(
                wgpu_device,
                "physis transport 3d balance pipeline",
                &balance_module,
                &layouts.balance,
                "balance",
            ),
        };

        let new_pair = |label: &str| pair_buffer(device, label, grid);
        let state = vec![
            new_pair("physis transport 3d state A"),
            new_pair("physis transport 3d state B"),
            new_pair("physis transport 3d state C"),
        ];
        let materials = MaterialBuffers {
            capacity: new_pair("physis transport 3d capacity"),
            conductivity: new_pair("physis transport 3d conductivity"),
            inverse: new_pair("physis transport 3d inverse capacity"),
        };
        materials.write(device, &model.capacity, &model.diffusivity);
        let params_stage = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis transport 3d stage params"),
            size: STAGE_PARAMS_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        device.queue().write_buffer(
            &params_stage,
            0,
            &stage_params_bytes(
                grid,
                &ModelBits {
                    dx: model.dx,
                    dy: model.dy,
                    dz: model.dz,
                    velocity: model.velocity,
                    scheme: model.scheme,
                    time: model.time,
                    bounds: model.bounds,
                },
                0.0,
            ),
        );

        let param_stride = crate::support::uniform_stride(
            BALANCE_PARAMS_BYTES,
            wgpu_device.limits().min_uniform_buffer_offset_alignment,
        );
        let params_balance = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis transport 3d balance params"),
            size: u64::from(MAX_BATCH) * param_stride,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let totals = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis transport 3d boundary totals"),
            size: u64::from(MAX_BATCH) * TOTALS_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let make_group =
            |label: &str, layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry]| {
                wgpu_device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries,
                })
            };
        let stage_group =
            |state_buf: &wgpu::Buffer, half_buf: &wgpu::Buffer, out_buf: &wgpu::Buffer| {
                make_group(
                    "physis transport 3d stage bind group",
                    &layouts.stage,
                    &[
                        bind(0, &params_stage),
                        bind(1, state_buf),
                        bind(2, half_buf),
                        bind(3, &materials.capacity),
                        bind(4, &materials.conductivity),
                        bind(5, &materials.inverse),
                        bind(6, out_buf),
                    ],
                )
            };
        let stage1_groups: [wgpu::BindGroup; 3] = std::array::from_fn(|cur| {
            stage_group(&state[cur], &state[(cur + 2) % 3], &state[(cur + 1) % 3])
        });
        let stage2_groups: [wgpu::BindGroup; 3] = std::array::from_fn(|cur| {
            stage_group(&state[(cur + 1) % 3], &state[(cur + 2) % 3], &state[cur])
        });
        let euler_groups: [wgpu::BindGroup; 3] = std::array::from_fn(|cur| {
            stage_group(&state[cur], &state[(cur + 2) % 3], &state[(cur + 1) % 3])
        });

        let balance_group = |base: &wgpu::Buffer, predicted: &wgpu::Buffer| {
            make_group(
                "physis transport 3d balance bind group",
                &layouts.balance,
                &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &params_balance,
                            offset: 0,
                            size: wgpu::BufferSize::new(BALANCE_PARAMS_BYTES),
                        }),
                    },
                    bind(1, base),
                    bind(2, predicted),
                    bind(3, &materials.capacity),
                    bind(4, &materials.conductivity),
                    bind(5, &totals),
                ],
            )
        };
        let balance_groups: [wgpu::BindGroup; 3] =
            std::array::from_fn(|cur| balance_group(&state[cur], &state[(cur + 1) % 3]));

        let timestamps = device.supports_timestamps();
        let query_pool = if timestamps {
            (0..MAX_PENDING_BATCHES)
                .map(|slot| {
                    wgpu_device.create_query_set(&wgpu::QuerySetDescriptor {
                        label: Some(&format!("physis transport 3d timestamps {slot}")),
                        ty: wgpu::QueryType::Timestamp,
                        count: 2 * MAX_BATCH,
                    })
                })
                .collect()
        } else {
            Vec::new()
        };

        Ok(Self {
            device,
            grid,
            dx: model.dx,
            dy: model.dy,
            dz: model.dz,
            max_courant: model.max_courant,
            max_rate,
            mode: Mode3D::Uniform(Box::new(UniformState3D {
                materials,
                velocity: model.velocity,
                scheme: model.scheme,
                time: model.time,
                bounds: model.bounds,
                pipelines,
                params_stage,
                stage1_groups,
                stage2_groups,
                euler_groups,
                balance_groups,
            })),
            params_balance,
            param_stride,
            state,
            totals,
            timestamps,
            query_pool,
            query_next: 0,
            batch_query_slot: None,
            encoder: None,
            batch_steps: 0,
            batch_dt: 0.0,
            batch_limit: MAX_BATCH,
            pending: Vec::new(),
            current: 0,
            boundary_in: 0.0,
            boundary_out: 0.0,
            gpu_seconds: 0.0,
            gpu_steps: 0,
        })
    }

    /// Compiles the coupled 3D transport kernels for a staggered velocity
    /// field.
    ///
    /// This is the library half of the 3D coupled thermal–flow step: the
    /// caller supplies the cell-centred temperature with [`Self::upload_state`]
    /// and advances it with [`Self::step`], which reproduces
    /// `physis-discir`'s `AdvectionDiffusion3D` step with a staggered
    /// `FaceVector3D` (direction-consistent TVD-limited second-order upwind,
    /// harmonic conductivity, configurable boundaries and Heun by default).
    /// [`Self::update_velocity`]
    /// re-uploads the projected velocity before the next step.
    pub fn new_coupled(
        device: &'a Device,
        grid: Grid3D,
        model: CoupledModel3D,
    ) -> Result<Self, GpuError> {
        let velocity = StaggeredVelocity3D::from_host(
            device,
            grid,
            &model.velocity_x,
            &model.velocity_y,
            &model.velocity_z,
        )?;
        Self::new_coupled_with_velocity(device, grid, model, velocity)
    }

    /// Builds a coupled solver that reads its staggered velocity from an
    /// existing device handle instead of owning and uploading its own copy.
    ///
    /// `velocity` is typically [`crate::PressureProjection3D::velocity`]: the
    /// transport kernels then read the projection's corrected faces with no
    /// host round trip. The model's `velocity_x`, `velocity_y` and
    /// `velocity_z` are not uploaded; they only seed the initial CFL rate that
    /// [`Self::stable_dt`] clamps against. [`Self::update_velocity`] refreshes
    /// the rate from host arrays and writes through the shared buffers.
    pub fn new_coupled_with_velocity(
        device: &'a Device,
        grid: Grid3D,
        model: CoupledModel3D,
        velocity: StaggeredVelocity3D,
    ) -> Result<Self, GpuError> {
        velocity.check_device(device)?;
        if velocity.grid() != grid {
            return Err(GpuError::InvalidConfig(
                "shared velocity was built for a different grid".to_owned(),
            ));
        }
        let len = grid.len();
        let nx = grid.nx() as usize;
        let ny = grid.ny() as usize;
        let nz = grid.nz() as usize;
        if model.capacity.len() != len || model.diffusivity.len() != len {
            return Err(GpuError::InvalidConfig(format!(
                "capacity/diffusivity need {len} haloed values, got {} / {}",
                model.capacity.len(),
                model.diffusivity.len()
            )));
        }
        let x_faces = (nx + 1) * ny * nz;
        let y_faces = nx * (ny + 1) * nz;
        let z_faces = nx * ny * (nz + 1);
        if model.velocity_x.len() != x_faces
            || model.velocity_y.len() != y_faces
            || model.velocity_z.len() != z_faces
        {
            return Err(GpuError::InvalidConfig(format!(
                "staggered velocity needs {x_faces} x faces, {y_faces} y faces and {z_faces} z faces, got {} / {} / {}",
                model.velocity_x.len(),
                model.velocity_y.len(),
                model.velocity_z.len()
            )));
        }
        if !(model.dx.is_finite()
            && model.dx > 0.0
            && model.dy.is_finite()
            && model.dy > 0.0
            && model.dz.is_finite()
            && model.dz > 0.0)
        {
            return Err(GpuError::InvalidConfig(
                "cell size must be positive and finite".to_owned(),
            ));
        }
        for z in 0..grid.nz() {
            for y in 0..grid.ny() {
                for x in 0..grid.nx() {
                    let index = grid.index(x, y, z);
                    let capacity = model.capacity[index];
                    if !(capacity.is_finite() && capacity > 0.0) {
                        return Err(GpuError::InvalidConfig(
                            "capacity must be positive and finite".to_owned(),
                        ));
                    }
                    let diffusivity = model.diffusivity[index];
                    if !(diffusivity.is_finite() && diffusivity >= 0.0) {
                        return Err(GpuError::InvalidConfig(
                            "diffusivity must be non-negative and finite".to_owned(),
                        ));
                    }
                }
            }
        }
        if model
            .velocity_x
            .iter()
            .chain(&model.velocity_y)
            .chain(&model.velocity_z)
            .any(|speed| !speed.is_finite())
        {
            return Err(GpuError::InvalidConfig(
                "velocity must be finite".to_owned(),
            ));
        }
        model.bounds.validate()?;
        check_grid3d(device, grid, 9)?;

        let max_rate = coupled_max_rate3d(
            &model.velocity_x,
            &model.velocity_y,
            &model.velocity_z,
            &model.diffusivity,
            nx,
            ny,
            nz,
            model.dx,
            model.dy,
            model.dz,
        )?;

        let wgpu_device = device.wgpu_device();
        let stage_module = shader_module(
            wgpu_device,
            "physis transport 3d coupled stage kernel",
            COUPLED_STAGE_WGSL,
        );
        let balance_module = shader_module(
            wgpu_device,
            "physis transport 3d coupled balance kernel",
            COUPLED_BALANCE_WGSL,
        );

        let stage_layout = make_layout(
            wgpu_device,
            "physis transport 3d coupled stage layout",
            &[
                uniform_entry(0, STAGE_PARAMS_BYTES),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
                storage_entry(7, true),
                storage_entry(8, true),
                storage_entry(9, true),
            ],
        );
        let balance_layout = make_layout(
            wgpu_device,
            "physis transport 3d coupled balance layout",
            &[
                uniform_entry_dynamic(0, BALANCE_PARAMS_BYTES),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, true),
                storage_entry(7, true),
                storage_entry(8, false),
            ],
        );
        let stage1 = make_pipeline(
            wgpu_device,
            "physis transport 3d coupled stage1 pipeline",
            &stage_module,
            &stage_layout,
            "stage1",
        );
        let stage2 = make_pipeline(
            wgpu_device,
            "physis transport 3d coupled stage2 pipeline",
            &stage_module,
            &stage_layout,
            "stage2",
        );
        let balance = make_pipeline(
            wgpu_device,
            "physis transport 3d coupled balance pipeline",
            &balance_module,
            &balance_layout,
            "balance",
        );

        let new_pair = |label: &str| pair_buffer(device, label, grid);
        let state = vec![
            new_pair("physis transport 3d state A"),
            new_pair("physis transport 3d state B"),
            new_pair("physis transport 3d state C"),
        ];
        let capacity = new_pair("physis transport 3d capacity");
        let conductivity = new_pair("physis transport 3d conductivity");
        let inv_capacity = new_pair("physis transport 3d inverse capacity");
        let write_pairs = |buffer: &wgpu::Buffer, values: &[f64]| {
            device.queue().write_buffer(buffer, 0, &interleave(values));
        };
        write_pairs(&capacity, &model.capacity);
        let conductivity_field: Vec<f64> = model
            .capacity
            .iter()
            .zip(&model.diffusivity)
            .map(|(capacity, diffusivity)| capacity * diffusivity)
            .collect();
        write_pairs(&conductivity, &conductivity_field);
        let inv_capacity_field: Vec<f64> = model
            .capacity
            .iter()
            .map(|capacity| if *capacity > 0.0 { 1.0 / capacity } else { 0.0 })
            .collect();
        write_pairs(&inv_capacity, &inv_capacity_field);

        let params_stage = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis transport 3d coupled stage params"),
            size: STAGE_PARAMS_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        device.queue().write_buffer(
            &params_stage,
            0,
            &stage_params_bytes(
                grid,
                &ModelBits {
                    dx: model.dx,
                    dy: model.dy,
                    dz: model.dz,
                    velocity: [0.0; 3],
                    scheme: model.scheme,
                    time: model.time,
                    bounds: model.bounds,
                },
                0.0,
            ),
        );

        let param_stride = crate::support::uniform_stride(
            BALANCE_PARAMS_BYTES,
            wgpu_device.limits().min_uniform_buffer_offset_alignment,
        );
        let params_balance = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis transport 3d coupled balance params"),
            size: u64::from(MAX_BATCH) * param_stride,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let totals = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis transport 3d boundary totals"),
            size: u64::from(MAX_BATCH) * TOTALS_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let make_group =
            |label: &str, layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry]| {
                wgpu_device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries,
                })
            };
        let stage_group =
            |state_buf: &wgpu::Buffer, half_buf: &wgpu::Buffer, out_buf: &wgpu::Buffer| {
                make_group(
                    "physis transport 3d coupled stage bind group",
                    &stage_layout,
                    &[
                        bind(0, &params_stage),
                        bind(1, state_buf),
                        bind(2, half_buf),
                        bind(3, &capacity),
                        bind(4, &conductivity),
                        bind(5, &inv_capacity),
                        bind(6, out_buf),
                        bind(7, velocity.x_buffer()),
                        bind(8, velocity.y_buffer()),
                        bind(9, velocity.z_buffer()),
                    ],
                )
            };
        let stage1_groups: [wgpu::BindGroup; 3] = std::array::from_fn(|cur| {
            stage_group(&state[cur], &state[(cur + 2) % 3], &state[(cur + 1) % 3])
        });
        let stage2_groups: [wgpu::BindGroup; 3] = std::array::from_fn(|cur| {
            stage_group(&state[(cur + 1) % 3], &state[(cur + 2) % 3], &state[cur])
        });
        let euler_groups: [wgpu::BindGroup; 3] = std::array::from_fn(|cur| {
            stage_group(&state[cur], &state[(cur + 2) % 3], &state[(cur + 1) % 3])
        });
        let balance_groups: [wgpu::BindGroup; 3] = std::array::from_fn(|cur| {
            make_group(
                "physis transport 3d coupled balance bind group",
                &balance_layout,
                &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &params_balance,
                            offset: 0,
                            size: wgpu::BufferSize::new(BALANCE_PARAMS_BYTES),
                        }),
                    },
                    bind(1, &state[cur]),
                    bind(2, &state[(cur + 1) % 3]),
                    bind(3, &capacity),
                    bind(4, &conductivity),
                    bind(5, velocity.x_buffer()),
                    bind(6, velocity.y_buffer()),
                    bind(7, velocity.z_buffer()),
                    bind(8, &totals),
                ],
            )
        });

        let timestamps = device.supports_timestamps();
        let query_pool = if timestamps {
            (0..MAX_PENDING_BATCHES)
                .map(|slot| {
                    wgpu_device.create_query_set(&wgpu::QuerySetDescriptor {
                        label: Some(&format!("physis transport 3d timestamps {slot}")),
                        ty: wgpu::QueryType::Timestamp,
                        count: 2 * MAX_BATCH,
                    })
                })
                .collect()
        } else {
            Vec::new()
        };

        Ok(Self {
            device,
            grid,
            dx: model.dx,
            dy: model.dy,
            dz: model.dz,
            max_courant: model.max_courant,
            max_rate,
            mode: Mode3D::Coupled(Box::new(CoupledState3D {
                scheme: model.scheme,
                time: model.time,
                bounds: model.bounds,
                diffusivity: model.diffusivity,
                stage1,
                stage2,
                balance,
                params_stage,
                stage1_groups,
                stage2_groups,
                euler_groups,
                balance_groups,
                velocity,
            })),
            params_balance,
            param_stride,
            state,
            totals,
            timestamps,
            query_pool,
            query_next: 0,
            batch_query_slot: None,
            encoder: None,
            batch_steps: 0,
            batch_dt: 0.0,
            batch_limit: MAX_BATCH,
            pending: Vec::new(),
            current: 0,
            boundary_in: 0.0,
            boundary_out: 0.0,
            gpu_seconds: 0.0,
            gpu_steps: 0,
        })
    }

    /// The grid this solver operates on.
    #[must_use]
    pub fn grid(&self) -> Grid3D {
        self.grid
    }

    /// Largest admissible step, or infinity when nothing moves and the domain
    /// has no diffusivity.
    #[must_use]
    pub fn stable_dt(&self) -> f64 {
        if self.max_rate > 0.0 {
            self.max_courant / self.max_rate
        } else {
            f64::INFINITY
        }
    }

    /// Cell volume `dx * dy * dz` in m³.
    #[must_use]
    pub fn cell_volume(&self) -> f64 {
        self.dx * self.dy * self.dz
    }

    /// Whether device timestamps are being collected.
    #[must_use]
    pub fn timestamps_enabled(&self) -> bool {
        self.timestamps
    }

    /// Caps how many steps share one submission. Set to 1 for an unbatched
    /// reference run. Readback can still be deferred until several submissions
    /// are pending.
    pub fn set_batch_limit(&mut self, limit: u32) {
        self.batch_limit = limit.clamp(1, MAX_BATCH);
    }

    /// Boundary amounts in joules (or scalar units) for batches read back
    /// since the last [`Self::upload_state`]. Call [`Self::read_f64`] first to
    /// include all recorded and submitted steps.
    #[must_use]
    pub fn boundary_totals(&self) -> (f64, f64) {
        (self.boundary_in, self.boundary_out)
    }

    /// GPU-only time accumulated from timestamp queries, or `None` when the
    /// adapter has no timestamp support.
    #[must_use]
    pub fn gpu_timings(&self) -> Option<GpuTiming3D> {
        if !self.timestamps {
            return None;
        }
        (self.gpu_steps > 0).then_some(GpuTiming3D {
            steps: self.gpu_steps,
            seconds: self.gpu_seconds,
        })
    }

    /// Uploads a haloed `f64` state and resets the boundary account.
    pub fn upload_state(&mut self, field: &[f64]) -> Result<(), GpuError> {
        if field.len() != self.grid.len() {
            return Err(GpuError::InvalidConfig(format!(
                "field has {} elements, grid needs {}",
                field.len(),
                self.grid.len()
            )));
        }
        self.flush()?;
        self.collect_pending()?;
        let bytes = interleave(field);
        for buffer in &self.state {
            self.device.queue().write_buffer(buffer, 0, &bytes);
        }
        self.current = 0;
        self.boundary_in = 0.0;
        self.boundary_out = 0.0;
        self.gpu_seconds = 0.0;
        self.gpu_steps = 0;
        Ok(())
    }

    /// CFL number of a step of `dt` seconds at the solver's largest local
    /// rate.
    #[must_use]
    pub fn courant(&self, dt: f64) -> f64 {
        dt * self.max_rate
    }

    /// Replaces the staggered velocity of a coupled solver.
    ///
    /// A 3D momentum step produces a new velocity every step; call this before
    /// [`Self::step`] to advance the temperature with it. The stability limit
    /// is recomputed so the next [`Self::stable_dt`] reflects the new velocity.
    ///
    /// For a solver built with [`Self::new_coupled_with_velocity`], this writes
    /// through to the shared buffers, replacing whatever the projection left
    /// there.
    pub fn update_velocity(
        &mut self,
        velocity_x: &[f64],
        velocity_y: &[f64],
        velocity_z: &[f64],
    ) -> Result<(), GpuError> {
        let nx = self.grid.nx() as usize;
        let ny = self.grid.ny() as usize;
        let nz = self.grid.nz() as usize;
        let x_faces = (nx + 1) * ny * nz;
        let y_faces = nx * (ny + 1) * nz;
        let z_faces = nx * ny * (nz + 1);
        if velocity_x.len() != x_faces || velocity_y.len() != y_faces || velocity_z.len() != z_faces
        {
            return Err(GpuError::InvalidConfig(format!(
                "staggered velocity needs {x_faces} x faces, {y_faces} y faces and {z_faces} z faces, got {} / {} / {}",
                velocity_x.len(),
                velocity_y.len(),
                velocity_z.len()
            )));
        }
        if velocity_x
            .iter()
            .chain(velocity_y)
            .chain(velocity_z)
            .any(|speed| !speed.is_finite())
        {
            return Err(GpuError::InvalidConfig(
                "velocity must be finite".to_owned(),
            ));
        }
        let Mode3D::Coupled(state) = &self.mode else {
            return Err(GpuError::InvalidConfig(
                "update_velocity needs a coupled solver".to_owned(),
            ));
        };
        let max_rate = coupled_max_rate3d(
            velocity_x,
            velocity_y,
            velocity_z,
            &state.diffusivity,
            nx,
            ny,
            nz,
            self.dx,
            self.dy,
            self.dz,
        )?;
        // Steps recorded before the new velocity must keep the old one. Queue
        // writes are ordered after submissions, so flushing is enough; the
        // boundary totals are collected later at the census readback.
        self.flush()?;
        let Mode3D::Coupled(state) = &self.mode else {
            unreachable!("mode checked above");
        };
        self.device
            .queue()
            .write_buffer(state.velocity.x_buffer(), 0, &interleave(velocity_x));
        self.device
            .queue()
            .write_buffer(state.velocity.y_buffer(), 0, &interleave(velocity_y));
        self.device
            .queue()
            .write_buffer(state.velocity.z_buffer(), 0, &interleave(velocity_z));
        self.max_rate = max_rate;
        Ok(())
    }

    /// Advances one step of at most `requested` seconds, clamped to
    /// [`Self::stable_dt`] exactly like `CflControl3D::clamp_dt` on the CPU
    /// path. The step is recorded into the current submission batch. The
    /// host collects completed work at [`Self::read_f64`] or when the pending
    /// batch pool fills.
    pub fn step(&mut self, requested: f64) -> Result<LocalStep3D, GpuError> {
        if !(requested.is_finite() && requested > 0.0) {
            return Err(GpuError::InvalidConfig(
                "requested time step must be positive and finite".to_owned(),
            ));
        }
        let dt = requested.min(self.stable_dt());
        let max_courant = dt * self.max_rate;

        if self.batch_steps > 0 && (dt != self.batch_dt || self.batch_steps >= self.batch_limit) {
            self.flush()?;
        }
        if self.batch_steps == 0 {
            self.batch_dt = dt;
            if self.pending.len() >= MAX_PENDING_BATCHES {
                self.drain_timings()?;
                self.collect_pending()?;
            }
            if self.timestamps {
                self.batch_query_slot = Some(self.query_next);
                self.query_next = (self.query_next + 1) % MAX_PENDING_BATCHES;
            }
            // The stage buffer holds every cell-parallel parameter and is
            // rewritten once per batch when the step length changes.
            self.write_stage_params(dt);
        }

        let slot = self.batch_steps;
        let bytes = self.balance_params_bytes(slot);
        self.device.queue().write_buffer(
            &self.params_balance,
            u64::from(slot) * self.param_stride,
            &bytes,
        );

        let source = self.current;
        self.record_step(source, slot)?;
        self.current = match self.mode.time() {
            TimeScheme3D::Euler => (source + 1) % 3,
            TimeScheme3D::Heun => source,
        };
        self.batch_steps += 1;

        Ok(LocalStep3D { dt, max_courant })
    }

    fn write_stage_params(&self, dt: f64) {
        match &self.mode {
            Mode3D::Uniform(state) => {
                let bytes = stage_params_bytes(
                    self.grid,
                    &ModelBits {
                        dx: self.dx,
                        dy: self.dy,
                        dz: self.dz,
                        velocity: state.velocity,
                        scheme: state.scheme,
                        time: state.time,
                        bounds: state.bounds,
                    },
                    dt,
                );
                self.device
                    .queue()
                    .write_buffer(&state.params_stage, 0, &bytes);
            }
            Mode3D::Coupled(state) => {
                let bytes = stage_params_bytes(
                    self.grid,
                    &ModelBits {
                        dx: self.dx,
                        dy: self.dy,
                        dz: self.dz,
                        velocity: [0.0; 3],
                        scheme: state.scheme,
                        time: state.time,
                        bounds: state.bounds,
                    },
                    dt,
                );
                self.device
                    .queue()
                    .write_buffer(&state.params_stage, 0, &bytes);
            }
        }
    }

    fn balance_params_bytes(&self, slot: u32) -> [u8; BALANCE_PARAMS_BYTES as usize] {
        match &self.mode {
            Mode3D::Uniform(state) => balance_params_bytes(
                self.grid,
                &ModelBits {
                    dx: self.dx,
                    dy: self.dy,
                    dz: self.dz,
                    velocity: state.velocity,
                    scheme: state.scheme,
                    time: state.time,
                    bounds: state.bounds,
                },
                slot,
            ),
            Mode3D::Coupled(state) => balance_params_bytes(
                self.grid,
                &ModelBits {
                    dx: self.dx,
                    dy: self.dy,
                    dz: self.dz,
                    velocity: [0.0; 3],
                    scheme: state.scheme,
                    time: state.time,
                    bounds: state.bounds,
                },
                slot,
            ),
        }
    }

    fn record_step(&mut self, source: usize, slot: u32) -> Result<(), GpuError> {
        let (groups_x, groups_y, groups_z) = self.grid.dispatch_groups();
        let dynamic_offset = (u64::from(slot) * self.param_stride) as u32;
        let mut encoder =
            match self.encoder.take() {
                Some(encoder) => encoder,
                None => self.device.wgpu_device().create_command_encoder(
                    &wgpu::CommandEncoderDescriptor {
                        label: Some("physis transport 3d batch encoder"),
                    },
                ),
            };

        let time = self.mode.time();
        match &self.mode {
            Mode3D::Uniform(state) => match time {
                TimeScheme3D::Euler => {
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("physis transport 3d Euler stage"),
                            timestamp_writes: self.stamp(Some(2 * slot), Some(2 * slot + 1)),
                        });
                        pass.set_pipeline(&state.pipelines.stage1);
                        pass.set_bind_group(0, &state.euler_groups[source], &[]);
                        pass.dispatch_workgroups(groups_x, groups_y, groups_z);
                    }
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("physis transport 3d balance"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&state.pipelines.balance);
                        pass.set_bind_group(0, &state.balance_groups[source], &[dynamic_offset]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                }
                TimeScheme3D::Heun => {
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("physis transport 3d Heun stage 1"),
                            timestamp_writes: self.stamp(Some(2 * slot), None),
                        });
                        pass.set_pipeline(&state.pipelines.stage1);
                        pass.set_bind_group(0, &state.stage1_groups[source], &[]);
                        pass.dispatch_workgroups(groups_x, groups_y, groups_z);
                    }
                    // The balance pass reads the base state and the predictor,
                    // so it runs before stage 2 overwrites the base plane.
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("physis transport 3d balance"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&state.pipelines.balance);
                        pass.set_bind_group(0, &state.balance_groups[source], &[dynamic_offset]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("physis transport 3d Heun stage 2"),
                            timestamp_writes: self.stamp(None, Some(2 * slot + 1)),
                        });
                        pass.set_pipeline(&state.pipelines.stage2);
                        pass.set_bind_group(0, &state.stage2_groups[source], &[]);
                        pass.dispatch_workgroups(groups_x, groups_y, groups_z);
                    }
                }
            },
            Mode3D::Coupled(state) => match time {
                TimeScheme3D::Euler => {
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("physis transport 3d coupled Euler stage"),
                            timestamp_writes: self.stamp(Some(2 * slot), Some(2 * slot + 1)),
                        });
                        pass.set_pipeline(&state.stage1);
                        pass.set_bind_group(0, &state.euler_groups[source], &[]);
                        pass.dispatch_workgroups(groups_x, groups_y, groups_z);
                    }
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("physis transport 3d coupled balance"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&state.balance);
                        pass.set_bind_group(0, &state.balance_groups[source], &[dynamic_offset]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                }
                TimeScheme3D::Heun => {
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("physis transport 3d coupled Heun stage 1"),
                            timestamp_writes: self.stamp(Some(2 * slot), None),
                        });
                        pass.set_pipeline(&state.stage1);
                        pass.set_bind_group(0, &state.stage1_groups[source], &[]);
                        pass.dispatch_workgroups(groups_x, groups_y, groups_z);
                    }
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("physis transport 3d coupled balance"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&state.balance);
                        pass.set_bind_group(0, &state.balance_groups[source], &[dynamic_offset]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("physis transport 3d coupled Heun stage 2"),
                            timestamp_writes: self.stamp(None, Some(2 * slot + 1)),
                        });
                        pass.set_pipeline(&state.stage2);
                        pass.set_bind_group(0, &state.stage2_groups[source], &[]);
                        pass.dispatch_workgroups(groups_x, groups_y, groups_z);
                    }
                }
            },
        }
        self.encoder = Some(encoder);
        Ok(())
    }

    fn stamp(
        &self,
        begin: Option<u32>,
        end: Option<u32>,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        if begin.is_none() && end.is_none() {
            return None;
        }
        self.batch_query_slot
            .and_then(|slot| self.query_pool.get(slot))
            .map(|query_set| wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: begin,
                end_of_pass_write_index: end,
            })
    }

    /// Submits the recorded batch and queues its totals and timestamps.
    fn flush(&mut self) -> Result<(), GpuError> {
        if self.batch_steps == 0 {
            return Ok(());
        }
        let steps = self.batch_steps;
        let bytes = u64::from(steps) * TOTALS_BYTES;
        let mut encoder = self
            .encoder
            .take()
            .expect("batch encoder exists while steps are pending");

        let totals = staging_buffer(self.device, "physis transport 3d totals batch", bytes);
        encoder.copy_buffer_to_buffer(&self.totals, 0, &totals, 0, bytes);

        let query_slot = self.batch_query_slot.take();
        self.device.queue().submit(Some(encoder.finish()));
        self.pending.push(PendingBatch3D {
            steps,
            dt: self.batch_dt,
            totals,
            query_slot,
        });
        self.batch_steps = 0;
        Ok(())
    }

    /// Resolves and maps the timestamps of every batch that still holds a
    /// query slot.
    fn drain_timings(&mut self) -> Result<(), GpuError> {
        if !self.timestamps {
            return Ok(());
        }
        for index in 0..self.pending.len() {
            let Some(slot) = self.pending[index].query_slot.take() else {
                continue;
            };
            let steps = self.pending[index].steps;
            let bytes = u64::from(steps) * TOTALS_BYTES;
            let resolve = self
                .device
                .wgpu_device()
                .create_buffer(&wgpu::BufferDescriptor {
                    label: Some("physis transport 3d timestamp resolve"),
                    size: bytes,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
            let staging =
                staging_buffer(self.device, "physis transport 3d timestamps batch", bytes);
            let mut encoder =
                self.device
                    .wgpu_device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("physis transport 3d timestamp encoder"),
                    });
            encoder.resolve_query_set(&self.query_pool[slot], 0..2 * steps, &resolve, 0);
            encoder.copy_buffer_to_buffer(&resolve, 0, &staging, 0, bytes);
            self.device.queue().submit(Some(encoder.finish()));
            let bytes = map_buffer(self.device, &staging, bytes)
                .map_err(|error| GpuError::Readback(format!("timestamps: {error}")))?;
            let period = f64::from(self.device.timestamp_period());
            for step in 0..steps as usize {
                let offset = step * 16;
                let begin = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
                let end = u64::from_le_bytes(bytes[offset + 8..offset + 16].try_into().unwrap());
                if end >= begin {
                    self.gpu_seconds += (end - begin) as f64 * period * 1.0e-9;
                    self.gpu_steps += 1;
                }
            }
        }
        Ok(())
    }

    /// Maps every submitted batch's boundary totals into the host ledger.
    fn collect_pending(&mut self) -> Result<(), GpuError> {
        let pending = std::mem::take(&mut self.pending);
        for batch in pending {
            let bytes = u64::from(batch.steps) * TOTALS_BYTES;
            let totals = map_buffer(self.device, &batch.totals, bytes)
                .map_err(|error| GpuError::Readback(format!("boundary totals: {error}")))?;
            for step in 0..batch.steps as usize {
                let offset = step * 16;
                let in_hi = f32::from_le_bytes(totals[offset..offset + 4].try_into().unwrap());
                let in_lo = f32::from_le_bytes(totals[offset + 4..offset + 8].try_into().unwrap());
                let out_hi =
                    f32::from_le_bytes(totals[offset + 8..offset + 12].try_into().unwrap());
                let out_lo =
                    f32::from_le_bytes(totals[offset + 12..offset + 16].try_into().unwrap());
                self.boundary_in += (f64::from(in_hi) + f64::from(in_lo)) * batch.dt;
                self.boundary_out += (f64::from(out_hi) + f64::from(out_lo)) * batch.dt;
            }
        }
        Ok(())
    }

    /// Submits the steps recorded so far without waiting for the device.
    ///
    /// When this solver shares its velocity buffers with
    /// [`crate::PressureProjection3D`], the next projection overwrites those
    /// buffers. Call this before that projection so the queued thermal steps
    /// execute against the velocity they were recorded with.
    pub fn flush_steps(&mut self) -> Result<(), GpuError> {
        self.flush()
    }

    /// Copies the current state back, recombining each pair into an `f64`.
    ///
    /// This submits any pending batch and waits for the device, so it is also
    /// the barrier the census audit relies on.
    pub fn read_f64(&mut self) -> Result<Vec<f64>, GpuError> {
        self.flush()?;
        let floats = read_back(
            self.device,
            &self.state[self.current],
            (self.grid.len() as u64) * 8,
        )
        .map_err(|error| GpuError::Readback(format!("state: {error}")))?;
        self.drain_timings()?;
        self.collect_pending()?;
        Ok(floats
            .chunks_exact(2)
            .map(|pair| f64::from(pair[0]) + f64::from(pair[1]))
            .collect())
    }
}

/// Spacing, velocity and scheme of a solver, bundled for parameter encoding.
pub(crate) struct ModelBits {
    pub(crate) dx: f64,
    pub(crate) dy: f64,
    pub(crate) dz: f64,
    pub(crate) velocity: [f64; 3],
    pub(crate) scheme: AdvectionScheme3D,
    pub(crate) time: TimeScheme3D,
    pub(crate) bounds: TransportBounds3D,
}

/// Largest local CFL rate over a staggered velocity field, matching
/// `CflControl3D::local_cfl` in `physis-discir`.
#[allow(clippy::too_many_arguments)]
fn coupled_max_rate3d(
    velocity_x: &[f64],
    velocity_y: &[f64],
    velocity_z: &[f64],
    diffusivity: &[f64],
    nx: usize,
    ny: usize,
    nz: usize,
    dx: f64,
    dy: f64,
    dz: f64,
) -> Result<f64, GpuError> {
    let mut max_rate = 0.0_f64;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let x_index = i + (nx + 1) * (j + ny * k);
                let y_index = i + nx * (j + (ny + 1) * k);
                let z_index = i + nx * (j + ny * k);
                let u_west = velocity_x[x_index];
                let u_east = velocity_x[x_index + 1];
                let v_south = velocity_y[y_index];
                let v_north = velocity_y[y_index + nx];
                let w_back = velocity_z[z_index];
                let w_front = velocity_z[z_index + nx * ny];
                let index = (k + 1) * (ny + 2) * (nx + 2) + (j + 1) * (nx + 2) + (i + 1);
                let alpha = diffusivity[index];
                let rate = (u_west.abs() + u_east.abs()) / dx
                    + (v_south.abs() + v_north.abs()) / dy
                    + (w_back.abs() + w_front.abs()) / dz
                    + 2.0 * alpha * (1.0 / (dx * dx) + 1.0 / (dy * dy) + 1.0 / (dz * dz));
                if !rate.is_finite() {
                    return Err(GpuError::InvalidConfig(
                        "local CFL rate is not finite".to_owned(),
                    ));
                }
                max_rate = max_rate.max(rate);
            }
        }
    }
    Ok(max_rate)
}

// ---------------------------------------------------------------------------
// Conservation audit
// ---------------------------------------------------------------------------

/// Kahan-compensated `sum(phi * volume)` over the interior of a haloed 3D
/// field.
///
/// `volume` is the cell volume `dx * dy * dz`; the factor is constant over the
/// domain and therefore does not move a relative drift, but keeping it makes
/// the total the physical energy in joules.
#[must_use]
pub fn conserved_mass3d(field: &[f64], grid: Grid3D, volume: f64) -> f64 {
    assert_eq!(field.len(), grid.len(), "field length must match grid");
    let mut sum = KahanSum::new();
    for z in 0..grid.nz() {
        for y in 0..grid.ny() {
            for x in 0..grid.nx() {
                sum.add(field[grid.index(x, y, z)] * volume);
            }
        }
    }
    sum.value()
}

/// Kahan-compensated `sum(capacity * phi * volume)` over the interior of a
/// haloed 3D field.
#[must_use]
pub fn conserved_energy3d(field: &[f64], capacity: &[f64], grid: Grid3D, volume: f64) -> f64 {
    assert_eq!(field.len(), grid.len(), "field length must match grid");
    assert_eq!(
        capacity.len(),
        grid.len(),
        "capacity length must match grid"
    );
    let mut sum = KahanSum::new();
    for z in 0..grid.nz() {
        for y in 0..grid.ny() {
            for x in 0..grid.nx() {
                let index = grid.index(x, y, z);
                sum.add(capacity[index] * field[index] * volume);
            }
        }
    }
    sum.value()
}

/// Kahan-compensated `f64` sum, so the audit itself does not hide the drift it
/// measures.
#[derive(Debug, Clone, Default)]
struct KahanSum {
    sum: f64,
    compensation: f64,
}

impl KahanSum {
    fn new() -> Self {
        Self::default()
    }

    fn add(&mut self, value: f64) {
        let total = self.sum + value;
        self.compensation += if self.sum.abs() >= value.abs() {
            (self.sum - total) + value
        } else {
            (value - total) + self.sum
        };
        self.sum = total;
    }

    fn value(&self) -> f64 {
        self.sum + self.compensation
    }
}

/// A census conservation record for a 3D transport run.
///
/// The initial capacity-weighted energy is measured from the first field;
/// every [`Self::record`] recomputes the energy after a census readback and
/// folds in the solver's cumulative boundary totals, so the reported drift is
/// `(final - initial) - (in - out)` like `ConservationReport3D` on the CPU.
#[derive(Debug, Clone)]
pub struct ConservationAudit3D {
    grid: Grid3D,
    volume: f64,
    capacity: Vec<f64>,
    initial: f64,
    final_total: f64,
    boundary_in: f64,
    boundary_out: f64,
    max_relative_drift: f64,
    buckets: usize,
}

impl ConservationAudit3D {
    /// Starts an audit from `field` with the solver's `capacity` and cell
    /// `volume`.
    pub fn new(grid: Grid3D, volume: f64, capacity: &[f64], field: &[f64]) -> Self {
        let initial = conserved_energy3d(field, capacity, grid, volume);
        Self {
            grid,
            volume,
            capacity: capacity.to_vec(),
            initial,
            final_total: initial,
            boundary_in: 0.0,
            boundary_out: 0.0,
            max_relative_drift: 0.0,
            buckets: 0,
        }
    }

    /// Records a census readback and the solver's cumulative boundary amounts.
    pub fn record(&mut self, field: &[f64], boundary_in: f64, boundary_out: f64) {
        self.final_total = conserved_energy3d(field, &self.capacity, self.grid, self.volume);
        self.boundary_in = boundary_in;
        self.boundary_out = boundary_out;
        let drift = self.drift();
        let scale = self
            .initial
            .abs()
            .max((boundary_in - boundary_out).abs())
            .max(f64::MIN_POSITIVE);
        self.max_relative_drift = self.max_relative_drift.max(drift.abs() / scale);
        self.buckets += 1;
    }

    /// Initial conserved energy.
    #[must_use]
    pub fn initial(&self) -> f64 {
        self.initial
    }

    /// Most recent conserved energy.
    #[must_use]
    pub fn final_total(&self) -> f64 {
        self.final_total
    }

    /// `(final - initial) - (in - out)` at the latest census.
    #[must_use]
    pub fn drift(&self) -> f64 {
        (self.final_total - self.initial) - (self.boundary_in - self.boundary_out)
    }

    /// Largest relative drift seen at any census.
    #[must_use]
    pub fn max_relative_drift(&self) -> f64 {
        self.max_relative_drift
    }

    /// Relative drift at the latest census.
    #[must_use]
    pub fn relative_drift(&self) -> f64 {
        let scale = self
            .initial
            .abs()
            .max((self.boundary_in - self.boundary_out).abs())
            .max(f64::MIN_POSITIVE);
        self.drift().abs() / scale
    }

    /// Number of census readbacks recorded.
    #[must_use]
    pub fn buckets(&self) -> usize {
        self.buckets
    }
}

// ---------------------------------------------------------------------------
// Buffers, layouts and parameter encoding
// ---------------------------------------------------------------------------

/// Check both the cell-parallel stage and the 256-thread wall reduction.
pub(crate) fn check_grid3d(
    device: &Device,
    grid: Grid3D,
    storage_buffers: u32,
) -> Result<(), GpuError> {
    use crate::grid3d::{WORKGROUP_X, WORKGROUP_Y, WORKGROUP_Z};
    let limits = device.wgpu_device().limits();
    let (groups_x, groups_y, groups_z) = grid.dispatch_groups();
    let bytes = grid.len() as u64 * 8;
    crate::support::check_workload(
        &limits,
        "3D transport",
        storage_buffers,
        bytes,
        [groups_x, groups_y, groups_z],
        [WORKGROUP_X, WORKGROUP_Y, WORKGROUP_Z],
    )?;
    crate::support::check_workload(
        &limits,
        "3D transport balance",
        storage_buffers - 1,
        bytes,
        [1, 1, 1],
        [256, 1, 1],
    )
}

pub(crate) fn shader_module(device: &wgpu::Device, label: &str, body: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: shader_source(device, body),
    })
}

pub(crate) fn make_layout(
    device: &wgpu::Device,
    label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    })
}

pub(crate) fn make_pipeline(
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

pub(crate) fn bind(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

pub(crate) fn staging_buffer(device: &Device, label: &str, size: u64) -> wgpu::Buffer {
    device.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub(crate) fn pair_buffer(device: &Device, label: &str, grid: Grid3D) -> wgpu::Buffer {
    device.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (grid.len() as u64) * 8,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

pub(crate) fn uniform_entry(binding: u32, bytes: u64) -> wgpu::BindGroupLayoutEntry {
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

pub(crate) fn uniform_entry_dynamic(binding: u32, bytes: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: wgpu::BufferSize::new(bytes),
        },
        count: None,
    }
}

/// Splits `f64` values into interleaved double-single `(hi, lo)` `f32`s.
pub(crate) fn interleave(values: &[f64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 8);
    for &value in values {
        let pair = Ds::from_f64(value);
        bytes.extend_from_slice(&pair.hi.to_le_bytes());
        bytes.extend_from_slice(&pair.lo.to_le_bytes());
    }
    bytes
}

pub(crate) fn put_ds(data: &mut [u8], offset: usize, value: f64) {
    let pair = Ds::from_f64(value);
    data[offset..offset + 4].copy_from_slice(&pair.hi.to_le_bytes());
    data[offset + 4..offset + 8].copy_from_slice(&pair.lo.to_le_bytes());
}

pub(crate) fn put_u32(data: &mut [u8], offset: usize, value: u32) {
    data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

/// Encodes the stage kernel's uniform block.
pub(crate) fn stage_params_bytes(
    grid: Grid3D,
    model: &ModelBits,
    dt: f64,
) -> [u8; STAGE_PARAMS_BYTES as usize] {
    let mut data = [0_u8; STAGE_PARAMS_BYTES as usize];
    put_u32(&mut data, 0, grid.nx());
    put_u32(&mut data, 4, grid.ny());
    put_u32(&mut data, 8, grid.nz());
    put_u32(&mut data, 12, model.scheme.code());
    put_u32(&mut data, 16, grid.stride_x());
    put_u32(&mut data, 20, grid.stride_y());
    put_u32(&mut data, 24, model.time.code());
    put_u32(&mut data, 28, 0);
    put_ds(&mut data, 32, 1.0 / model.dx);
    put_ds(&mut data, 40, 1.0 / model.dy);
    put_ds(&mut data, 48, 1.0 / model.dz);
    put_ds(&mut data, 56, 0.0);
    put_ds(&mut data, 64, model.velocity[0]);
    put_ds(&mut data, 72, model.velocity[1]);
    put_ds(&mut data, 80, model.velocity[2]);
    put_ds(&mut data, 88, dt);
    put_bounds(&mut data, 96, model.bounds);
    data[176..180].copy_from_slice(&1.0_f32.to_le_bytes());
    data
}

/// Encodes one slot of the balance kernel's uniform ring.
fn balance_params_bytes(
    grid: Grid3D,
    model: &ModelBits,
    slot: u32,
) -> [u8; BALANCE_PARAMS_BYTES as usize] {
    let mut data = [0_u8; BALANCE_PARAMS_BYTES as usize];
    put_u32(&mut data, 0, grid.nx());
    put_u32(&mut data, 4, grid.ny());
    put_u32(&mut data, 8, grid.nz());
    put_u32(&mut data, 12, slot);
    put_u32(&mut data, 16, grid.stride_x());
    put_u32(&mut data, 20, grid.stride_y());
    put_u32(&mut data, 24, model.scheme.code());
    put_u32(&mut data, 28, model.time.code());
    put_ds(&mut data, 32, 1.0 / model.dx);
    put_ds(&mut data, 40, 1.0 / model.dy);
    put_ds(&mut data, 48, 1.0 / model.dz);
    put_ds(&mut data, 56, 0.0);
    put_ds(&mut data, 64, model.velocity[0]);
    put_ds(&mut data, 72, model.velocity[1]);
    put_ds(&mut data, 80, model.velocity[2]);
    put_ds(&mut data, 88, 0.0);
    put_ds(&mut data, 96, model.dy * model.dz);
    put_ds(&mut data, 104, model.dx * model.dz);
    put_ds(&mut data, 112, model.dx * model.dy);
    put_ds(&mut data, 120, 0.0);
    put_bounds(&mut data, 128, model.bounds);
    data[208..212].copy_from_slice(&1.0_f32.to_le_bytes());
    data
}

/// Writes the boundary block shared by the stage and balance uniforms.
fn put_bounds(data: &mut [u8], offset: usize, bounds: TransportBounds3D) {
    put_u32(data, offset, bounds.left.code());
    put_u32(data, offset + 4, bounds.right.code());
    put_u32(data, offset + 8, bounds.bottom.code());
    put_u32(data, offset + 12, bounds.top.code());
    put_u32(data, offset + 16, bounds.back.code());
    put_u32(data, offset + 20, bounds.front.code());
    put_u32(data, offset + 24, 0);
    put_u32(data, offset + 28, 0);
    put_ds(data, offset + 32, bounds.left.wall());
    put_ds(data, offset + 40, bounds.right.wall());
    put_ds(data, offset + 48, bounds.bottom.wall());
    put_ds(data, offset + 56, bounds.top.wall());
    put_ds(data, offset + 64, bounds.back.wall());
    put_ds(data, offset + 72, bounds.front.wall());
}

#[cfg(test)]
mod tests {
    use super::{BALANCE_WGSL, COUPLED_BALANCE_WGSL, COUPLED_STAGE_WGSL, STAGE_WGSL};
    use crate::float_float::WGSL as DS_WGSL;

    #[test]
    fn kernels_parse_and_validate() {
        for (label, body) in [
            ("stage", STAGE_WGSL),
            ("balance", BALANCE_WGSL),
            ("coupled stage", COUPLED_STAGE_WGSL),
            ("coupled balance", COUPLED_BALANCE_WGSL),
        ] {
            let source = format!("{DS_WGSL}\n{body}");
            match naga::front::wgsl::parse_str(&source) {
                Ok(module) => {
                    let mut validator = naga::valid::Validator::new(
                        naga::valid::ValidationFlags::all(),
                        naga::valid::Capabilities::all(),
                    );
                    if let Err(error) = validator.validate(&module) {
                        panic!("{label} failed validation: {error:?}");
                    }
                }
                Err(error) => {
                    panic!("{label} failed to parse: {}", error.emit_to_string(&source))
                }
            }
        }
    }
}

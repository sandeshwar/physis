//! Double-single flux-form advection–diffusion for the thermal step.
//!
//! This is the GPU counterpart of `physis-discir`'s `face_fluxes` +
//! `Scalar2D::advance_local`: the same conservative face fluxes
//! (`capacity * u * phi - k * dphi/dn`, second-order upwind, harmonically
//! averaged conductivity, piecewise cell properties) assembled and applied on
//! the device in double-single, with the same two-level local time stepping
//! (fine cells step twice at half the coarse step, coarse cells use the
//! time-averaged flux, and the fine/coarse interface flux therefore cancels
//! exactly). A moving fluid instead takes one Heun step in every cell, as on the
//! CPU: stage 1 predicts all cells over the whole step, and the coarse pass
//! applies the averaged flux to all of them.
//!
//! Walls are Neumann on every side: every cell read clamps into the interior,
//! which is the ghost value the CPU reference fills at a mirror boundary. The
//! boundary flux through the walls is zero by construction for a still fluid,
//! and any advective flow through them is summed by a small on-device kernel so
//! the host ledger sees the same `in`/`out` amounts the CPU ledger reports.
//!
//! # Dispatches and submission
//!
//! One local step is four dispatches, down from nine:
//!
//! 1. fine stage 1: the nine x faces and nine y faces of every 8x8 tile are
//!    computed into workgroup memory, then the tile's cells are updated from
//!    the staged fluxes (`transport_stage.wgsl`);
//! 2. fine stage 2: the same kernel over stage 1's output;
//! 3. coarse update + combine: `average_update` and `combine` fused into one
//!    pass (`transport_coarse.wgsl`);
//! 4. balance: the wall flux totals into a per-step slot of a ring
//!    (`transport_balance.wgsl`).
//!
//! With a uniform fine bucket there are no coarse cells, so the coarse pass is
//! skipped and stage 2 writes the final state directly: three dispatches.
//!
//! Steps are also batched: up to [`MAX_BATCH`] steps with the same coarse step
//! are recorded into one command buffer and submitted together, with one
//! uniform slot per step for the balance bookkeeping. The host collects
//! timings and boundary totals at [`DsTransportSolver::read_f64`] or when
//! the pending batch pool fills.
//!
//! When the adapter supports `TIMESTAMP_QUERY`, every step is bracketed by
//! timestamps around its compute passes, so [`DsTransportSolver::gpu_timings`]
//! reports GPU-only time next to the host wall clock.

use crate::device::{Device, GpuError};
use crate::float_float::{Ds, shader_source};
use crate::stencil::Grid;
use crate::support::{MAX_PENDING_BATCHES, check_grid, map_buffer, read_back, storage_entry};

const STAGE_WGSL: &str = include_str!("transport_stage.wgsl");
const COARSE_WGSL: &str = include_str!("transport_coarse.wgsl");
const BALANCE_WGSL: &str = include_str!("transport_balance.wgsl");
const COUPLED_WGSL: &str = include_str!("transport_coupled.wgsl");

/// Compute workgroup extent; must match `@workgroup_size` in the kernels.
const WORKGROUP: u32 = 8;

/// Bytes of the kernel parameter block: `dims`, `geom` and `speed` `vec4`s.
pub(crate) const PARAMS_BYTES: u64 = 48;

/// Bytes of the coupled kernel parameter block: `dims` and `geom` `vec4`s,
/// then the double-single `(inv_dx, inv_dy, dt)` pairs and a runtime `one`.
const COUPLED_PARAMS_BYTES: u64 = 64;

/// Bytes of one step's boundary totals: `(in, out)` as double-single pairs.
const TOTALS_BYTES: u64 = 16;

/// Largest number of steps recorded into one command buffer. The parameter and
/// totals rings are sized for this many slots.
const MAX_BATCH: u32 = 32;

/// Coefficients and control for one thermal advection–diffusion solve.
///
/// `capacity`, `conductivity` and the velocity are piecewise/uniform fields on
/// the same haloed [`Grid`] the solver is built for. All values are SI and
/// `f64`; the solver splits them into double-single pairs on upload.
#[derive(Debug, Clone)]
pub struct TransportModel {
    /// Cell width in metres.
    pub dx: f64,
    /// Cell height in metres.
    pub dy: f64,
    /// Uniform face velocity in m/s.
    pub velocity: [f64; 2],
    /// Volumetric heat capacity in J/(m³·K), haloed, one value per grid slot.
    pub capacity: Vec<f64>,
    /// Thermal diffusivity in m²/s, haloed, one value per grid slot.
    pub diffusivity: Vec<f64>,
    /// Largest admissible local Courant number.
    pub max_courant: f64,
    /// Cells at or above this local Courant number step in the fine bucket.
    pub substep_threshold: f64,
}

impl TransportModel {
    /// Builds a model with the CPU reference's default sub-stepping threshold
    /// (half the maximum Courant number).
    pub fn new(
        dx: f64,
        dy: f64,
        velocity: [f64; 2],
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
            velocity,
            capacity,
            diffusivity,
            max_courant,
            substep_threshold: 0.5 * max_courant,
        }
    }

    /// Whether cells are split into buckets. A moving fluid takes one Heun step
    /// everywhere, because Euler substeps amplify second-order upwind advection.
    pub(crate) fn splits(&self) -> bool {
        self.velocity == [0.0, 0.0]
    }

    /// Local CFL rate of cell `(x, y)` for a unit step, matching
    /// `CflControl::local_cfl` in `physis-discir`.
    pub(crate) fn rate(&self, x: usize, y: usize, stride: usize) -> f64 {
        let index = (y + 1) * stride + (x + 1);
        let diffusivity = self.diffusivity[index];
        let advective =
            (2.0 * self.velocity[0].abs()) / self.dx + (2.0 * self.velocity[1].abs()) / self.dy;
        let diffusive = 2.0 * diffusivity * (1.0 / (self.dx * self.dx) + 1.0 / (self.dy * self.dy));
        advective + diffusive
    }
}

/// Coefficients and control for one coupled thermal–flow step.
///
/// This is the GPU counterpart of `physis-discir`'s coupled thermal model:
/// temperature is advected by a staggered (x-face, y-face) velocity with
/// minmod-limited second-order upwind, capacity from the upwind cell,
/// harmonically averaged conductivity `k = capacity * diffusivity`, Neumann
/// walls on every side and Heun (two-stage) time integration.
///
/// The capacity and diffusivity are haloed fields on the grid, as in
/// [`TransportModel`]. A body is an optional cell mask: faces touching the
/// body are penalized, so their advective speed is zero (no flux from the
/// fluid side) and their conductivity is the harmonic mean that carries the
/// body's own `capacity * diffusivity`.
#[derive(Debug, Clone)]
pub struct CoupledModel {
    /// Cell width in metres.
    pub dx: f64,
    /// Cell height in metres.
    pub dy: f64,
    /// `x` face velocity in m/s, row-major `j * (nx + 1) + i` for
    /// `i in 0..=nx`, `j in 0..ny`.
    pub velocity_x: Vec<f64>,
    /// `y` face velocity in m/s, row-major `j * nx + i` for
    /// `i in 0..nx`, `j in 0..=ny`.
    pub velocity_y: Vec<f64>,
    /// Volumetric heat capacity in J/(m³·K), haloed, one value per grid slot.
    pub capacity: Vec<f64>,
    /// Thermal diffusivity in m²/s, haloed, one value per grid slot.
    pub diffusivity: Vec<f64>,
    /// Optional immersed body mask, row-major `j * nx + i` (`nx * ny` cells).
    pub body: Option<Vec<bool>>,
    /// Largest admissible local Courant number.
    pub max_courant: f64,
}

impl CoupledModel {
    /// Builds a coupled model without a body.
    #[must_use]
    pub fn new(
        dx: f64,
        dy: f64,
        velocity_x: Vec<f64>,
        velocity_y: Vec<f64>,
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
            velocity_x,
            velocity_y,
            capacity,
            diffusivity,
            body: None,
            max_courant,
        }
    }

    /// Marks the cells occupied by the immersed body.
    #[must_use]
    pub fn with_body(mut self, body: Vec<bool>) -> Self {
        self.body = Some(body);
        self
    }
}

/// The quantities one local step applied.
#[derive(Debug, Clone, Copy)]
pub struct LocalStep {
    /// Coarse step length in seconds.
    pub coarse_dt: f64,
    /// Half step used by the fine bucket.
    pub fine_dt: f64,
    /// Largest local Courant number at the coarse step.
    pub max_courant: f64,
    /// Cells that advanced twice.
    pub fine_cells: usize,
    /// Cells that advanced once.
    pub coarse_cells: usize,
}

/// GPU-only time accumulated from timestamp queries.
#[derive(Debug, Clone, Copy)]
pub struct GpuTiming {
    /// Steps that contributed a timestamp pair.
    pub steps: u32,
    /// Sum of the per-step GPU durations, in seconds.
    pub seconds: f64,
}

struct Pipelines {
    stage: wgpu::ComputePipeline,
    coarse: wgpu::ComputePipeline,
    balance: wgpu::ComputePipeline,
}

struct Layouts {
    stage: wgpu::BindGroupLayout,
    coarse: wgpu::BindGroupLayout,
    balance: wgpu::BindGroupLayout,
}

/// Uniform-velocity (two-level local time stepping) state.
struct UniformState {
    velocity: [f64; 2],
    fine_cells: usize,
    coarse_cells: usize,
    mixed: bool,
    pipelines: Pipelines,
    params_stage: wgpu::Buffer,
    params_coarse: wgpu::Buffer,
    stage_groups: [wgpu::BindGroup; 2],
    stage2_groups: [wgpu::BindGroup; 2],
    coarse_groups: [wgpu::BindGroup; 2],
}

/// Retain the material planes independently of the pipeline and bindings.
/// Rerasterising a body updates their contents in place.
pub(crate) struct MaterialBuffers {
    pub capacity: wgpu::Buffer,
    pub conductivity: wgpu::Buffer,
    pub inverse: wgpu::Buffer,
}

impl MaterialBuffers {
    pub fn write(&self, device: &Device, capacity: &[f64], diffusivity: &[f64]) {
        let write = |buffer: &wgpu::Buffer, values: &[f64]| {
            device.queue().write_buffer(buffer, 0, &interleave(values));
        };
        write(&self.capacity, capacity);
        let mut scratch: Vec<_> = capacity
            .iter()
            .zip(diffusivity)
            .map(|(c, d)| c * d)
            .collect();
        write(&self.conductivity, &scratch);
        for (out, &c) in scratch.iter_mut().zip(capacity) {
            *out = if c > 0.0 { 1.0 / c } else { 0.0 };
        }
        write(&self.inverse, &scratch);
    }
}

/// Coupled (staggered-velocity, Heun) state.
struct CoupledState {
    materials: MaterialBuffers,
    stage1: wgpu::ComputePipeline,
    stage2: wgpu::ComputePipeline,
    balance: wgpu::ComputePipeline,
    params: wgpu::Buffer,
    stage1_groups: [wgpu::BindGroup; 3],
    stage2_groups: [wgpu::BindGroup; 3],
    velocity_x: wgpu::Buffer,
    velocity_y: wgpu::Buffer,
    body: Option<Vec<bool>>,
    diffusivity: Vec<f64>,
}

/// Which thermal step the solver was built for.
enum Mode {
    Uniform(Box<UniformState>),
    Coupled(Box<CoupledState>),
}

/// One submitted batch whose boundary totals and timestamps have not been read
/// back yet.
struct PendingBatch {
    steps: u32,
    dt: f64,
    totals: wgpu::Buffer,
    query_slot: Option<usize>,
}

/// A GPU-resident double-single thermal transport solver.
pub struct DsTransportSolver<'a> {
    device: &'a Device,
    grid: Grid,
    dx: f64,
    dy: f64,
    max_courant: f64,
    max_rate: f64,
    mode: Mode,
    params_balance: wgpu::Buffer,
    param_stride: u64,
    balance_group: wgpu::BindGroup,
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
    pending: Vec<PendingBatch>,
    current: usize,
    boundary_in: f64,
    boundary_out: f64,
    gpu_seconds: f64,
    gpu_steps: u32,
}

impl<'a> DsTransportSolver<'a> {
    /// Compiles the kernels and allocates the double-single planes.
    pub fn new(device: &'a Device, grid: Grid, model: TransportModel) -> Result<Self, GpuError> {
        let len = grid.len();
        let stride = grid.stride() as usize;
        if model.capacity.len() != len || model.diffusivity.len() != len {
            return Err(GpuError::InvalidConfig(format!(
                "capacity/diffusivity need {len} haloed values, got {} / {}",
                model.capacity.len(),
                model.diffusivity.len()
            )));
        }
        if !(model.dx.is_finite() && model.dx > 0.0 && model.dy.is_finite() && model.dy > 0.0) {
            return Err(GpuError::InvalidConfig(
                "cell size must be positive and finite".to_owned(),
            ));
        }
        for y in 0..grid.height() as usize {
            for x in 0..grid.width() as usize {
                let index = (y + 1) * stride + (x + 1);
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
        check_grid(device, grid, 8, 9)?;

        let mut max_rate = 0.0_f64;
        let mut mask = vec![0.0_f32; len];
        let mut stage_mask = mask.clone();
        let mut total_rate = Vec::with_capacity(len);
        for y in 0..grid.height() as usize {
            for x in 0..grid.width() as usize {
                let rate = model.rate(x, y, stride);
                if !rate.is_finite() {
                    return Err(GpuError::InvalidConfig(
                        "local CFL rate is not finite".to_owned(),
                    ));
                }
                max_rate = max_rate.max(rate);
                total_rate.push(rate);
            }
        }
        let dt_limit = if max_rate > 0.0 {
            model.max_courant / max_rate
        } else {
            f64::INFINITY
        };
        let mut fine_cells = 0;
        for (index, rate) in total_rate.into_iter().enumerate() {
            let x = index % grid.width() as usize;
            let y = index / grid.width() as usize;
            let is_fine = model.splits() && rate * dt_limit >= model.substep_threshold;
            fine_cells += usize::from(is_fine);
            let index = (y + 1) * stride + (x + 1);
            mask[index] = f32::from(u8::from(is_fine));
            stage_mask[index] = f32::from(u8::from(is_fine || !model.splits()));
        }
        let coarse_cells = (grid.width() as usize * grid.height() as usize) - fine_cells;
        let mixed = coarse_cells > 0;

        let wgpu_device = device.wgpu_device();
        let module = |label: &str, body: &str| {
            wgpu_device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: shader_source(wgpu_device, body),
            })
        };
        let stage_module = module("physis transport stage kernel", STAGE_WGSL);
        let coarse_module = module("physis transport coarse kernel", COARSE_WGSL);
        let balance_module = module("physis transport balance kernel", BALANCE_WGSL);

        let make_layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            wgpu_device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let layouts = Layouts {
            stage: make_layout(
                "physis transport stage layout",
                &[
                    uniform_entry(0, PARAMS_BYTES),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, true),
                    storage_entry(4, true),
                    storage_entry(5, true),
                    storage_entry(6, false),
                    storage_entry(7, false),
                    storage_entry(8, false),
                ],
            ),
            coarse: make_layout(
                "physis transport coarse layout",
                &[
                    uniform_entry(0, PARAMS_BYTES),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, true),
                    storage_entry(4, true),
                    storage_entry(5, true),
                    storage_entry(6, true),
                    storage_entry(7, true),
                    storage_entry(8, true),
                    storage_entry(9, false),
                ],
            ),
            balance: make_layout(
                "physis transport balance layout",
                &[
                    uniform_entry_dynamic(0, PARAMS_BYTES),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, true),
                    storage_entry(4, true),
                    storage_entry(5, false),
                ],
            ),
        };

        let make_pipeline = |label: &str,
                             module: &wgpu::ShaderModule,
                             layout: &wgpu::BindGroupLayout,
                             entry: &str| {
            let pipeline_layout =
                wgpu_device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(label),
                    bind_group_layouts: &[Some(layout)],
                    immediate_size: 0,
                });
            wgpu_device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipelines = Pipelines {
            stage: make_pipeline(
                "physis transport stage pipeline",
                &stage_module,
                &layouts.stage,
                "stage",
            ),
            coarse: make_pipeline(
                "physis transport coarse pipeline",
                &coarse_module,
                &layouts.coarse,
                "coarse_update",
            ),
            balance: make_pipeline(
                "physis transport balance pipeline",
                &balance_module,
                &layouts.balance,
                "balance",
            ),
        };

        let new_pair = |label: &str| pair_buffer(device, label, grid);
        let state = [
            new_pair("physis transport state A"),
            new_pair("physis transport state B"),
        ];
        let fine_first = new_pair("physis transport fine first");
        let fine_second = new_pair("physis transport fine second");
        let flux_first_x = new_pair("physis transport flux first x");
        let flux_first_y = new_pair("physis transport flux first y");
        let flux_second_x = new_pair("physis transport flux second x");
        let flux_second_y = new_pair("physis transport flux second y");
        let capacity = new_pair("physis transport capacity");
        let conductivity = new_pair("physis transport conductivity");
        let inv_capacity = new_pair("physis transport inverse capacity");

        let write_pairs = |buffer: &wgpu::Buffer, values: &[f64]| {
            let bytes = interleave(values);
            device.queue().write_buffer(buffer, 0, &bytes);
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

        let mask_plane = |values: &[f32]| {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let buffer = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("physis transport mask"),
                size: bytes.len() as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            device.queue().write_buffer(&buffer, 0, &bytes);
            buffer
        };
        let mask_buffer = mask_plane(&mask);
        let stage_mask_buffer = mask_plane(&stage_mask);

        // One `(in, out)` double-single pair per step of a batch.
        let totals = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis transport boundary totals"),
            size: u64::from(MAX_BATCH) * TOTALS_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let dims = [grid.width(), grid.height(), grid.stride(), 0];
        let geometry = [model.dx as f32, model.dy as f32, 0.0, 1.0];
        let speed = [
            model.velocity[0] as f32,
            model.velocity[1] as f32,
            (1.0 / model.dx) as f32,
            (1.0 / model.dy) as f32,
        ];
        let params_stage = params_buffer(
            device,
            "physis transport stage params",
            dims,
            geometry,
            speed,
        );
        let params_coarse = params_buffer(
            device,
            "physis transport coarse params",
            dims,
            geometry,
            speed,
        );

        let param_stride = crate::support::uniform_stride(
            PARAMS_BYTES,
            wgpu_device.limits().min_uniform_buffer_offset_alignment,
        );
        let params_balance = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis transport balance params"),
            size: u64::from(MAX_BATCH) * param_stride,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let timestamps = device.supports_timestamps();
        let query_pool = if timestamps {
            (0..MAX_PENDING_BATCHES)
                .map(|slot| {
                    wgpu_device.create_query_set(&wgpu::QuerySetDescriptor {
                        label: Some(&format!("physis transport timestamps {slot}")),
                        ty: wgpu::QueryType::Timestamp,
                        count: 2 * MAX_BATCH,
                    })
                })
                .collect()
        } else {
            Vec::new()
        };

        let make_group =
            |label: &str, layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry]| {
                wgpu_device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries,
                })
            };
        let stage_group = |state_buf: &wgpu::Buffer, target: &wgpu::Buffer| {
            make_group(
                "physis transport stage bind group",
                &layouts.stage,
                &[
                    bind(0, &params_stage),
                    bind(1, state_buf),
                    bind(2, &capacity),
                    bind(3, &conductivity),
                    bind(4, &inv_capacity),
                    bind(5, &stage_mask_buffer),
                    bind(6, &flux_first_x),
                    bind(7, &flux_first_y),
                    bind(8, target),
                ],
            )
        };
        let stage_groups = [
            stage_group(&state[0], &fine_first),
            stage_group(&state[1], &fine_first),
        ];

        // Stage 2 writes `fine_second` when the coarse bucket needs it, and the
        // final state directly when every cell is fine.
        let stage2_group = |flux_x: &wgpu::Buffer, flux_y: &wgpu::Buffer, target: &wgpu::Buffer| {
            make_group(
                "physis transport stage 2 bind group",
                &layouts.stage,
                &[
                    bind(0, &params_stage),
                    bind(1, &fine_first),
                    bind(2, &capacity),
                    bind(3, &conductivity),
                    bind(4, &inv_capacity),
                    bind(5, &stage_mask_buffer),
                    bind(6, flux_x),
                    bind(7, flux_y),
                    bind(8, target),
                ],
            )
        };
        let stage2_groups = if mixed {
            [
                stage2_group(&flux_second_x, &flux_second_y, &fine_second),
                stage2_group(&flux_second_x, &flux_second_y, &fine_second),
            ]
        } else {
            [
                stage2_group(&flux_second_x, &flux_second_y, &state[1]),
                stage2_group(&flux_second_x, &flux_second_y, &state[0]),
            ]
        };

        let coarse_group = |source: usize| {
            make_group(
                "physis transport coarse bind group",
                &layouts.coarse,
                &[
                    bind(0, &params_coarse),
                    bind(1, &state[source]),
                    bind(2, &flux_first_x),
                    bind(3, &flux_first_y),
                    bind(4, &flux_second_x),
                    bind(5, &flux_second_y),
                    bind(6, &inv_capacity),
                    bind(7, &mask_buffer),
                    bind(8, &fine_second),
                    bind(9, &state[1 - source]),
                ],
            )
        };
        let coarse_groups = [coarse_group(0), coarse_group(1)];

        let balance_group = make_group(
            "physis transport balance bind group",
            &layouts.balance,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &params_balance,
                        offset: 0,
                        size: wgpu::BufferSize::new(PARAMS_BYTES),
                    }),
                },
                bind(1, &flux_first_x),
                bind(2, &flux_first_y),
                bind(3, &flux_second_x),
                bind(4, &flux_second_y),
                bind(5, &totals),
            ],
        );

        Ok(Self {
            device,
            grid,
            dx: model.dx,
            dy: model.dy,
            max_courant: model.max_courant,
            max_rate,
            mode: Mode::Uniform(Box::new(UniformState {
                velocity: model.velocity,
                fine_cells,
                coarse_cells,
                mixed,
                pipelines,
                params_stage,
                params_coarse,
                stage_groups,
                stage2_groups,
                coarse_groups,
            })),
            params_balance,
            param_stride,
            balance_group,
            state: state.to_vec(),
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

    fn prepare_coupled(grid: Grid, model: &mut CoupledModel) -> Result<f64, GpuError> {
        let len = grid.len();
        let stride = grid.stride() as usize;
        let nx = grid.width() as usize;
        let ny = grid.height() as usize;
        if model.capacity.len() != len || model.diffusivity.len() != len {
            return Err(GpuError::InvalidConfig(format!(
                "capacity/diffusivity need {len} haloed values, got {} / {}",
                model.capacity.len(),
                model.diffusivity.len()
            )));
        }
        if model.velocity_x.len() != (nx + 1) * ny || model.velocity_y.len() != nx * (ny + 1) {
            return Err(GpuError::InvalidConfig(format!(
                "staggered velocity needs {} x faces and {} y faces, got {} / {}",
                (nx + 1) * ny,
                nx * (ny + 1),
                model.velocity_x.len(),
                model.velocity_y.len()
            )));
        }
        if let Some(body) = &model.body
            && body.len() != nx * ny
        {
            return Err(GpuError::InvalidConfig(format!(
                "body mask needs {nx} x {ny} cells, got {}",
                body.len()
            )));
        }
        if !(model.dx.is_finite() && model.dx > 0.0 && model.dy.is_finite() && model.dy > 0.0) {
            return Err(GpuError::InvalidConfig(
                "cell size must be positive and finite".to_owned(),
            ));
        }
        for y in 0..ny {
            for x in 0..nx {
                let index = (y + 1) * stride + (x + 1);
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
        if model
            .velocity_x
            .iter()
            .chain(&model.velocity_y)
            .any(|speed| !speed.is_finite())
        {
            return Err(GpuError::InvalidConfig(
                "velocity must be finite".to_owned(),
            ));
        }

        let velocity_x = &mut model.velocity_x;
        let velocity_y = &mut model.velocity_y;
        if let Some(body) = &model.body {
            penalize_body_faces(nx, ny, body, velocity_x, velocity_y);
        }

        let max_rate = coupled_max_rate(
            velocity_x,
            velocity_y,
            &model.diffusivity,
            grid,
            model.dx,
            model.dy,
        )?;

        Ok(max_rate)
    }

    /// Refreshes material coefficients, mask, and velocity while keeping
    /// the temperature, accumulated boundary totals, and compiled kernels.
    pub fn update_coupled(&mut self, mut model: CoupledModel) -> Result<(), GpuError> {
        if !self.is_coupled() || self.dx != model.dx || self.dy != model.dy {
            return Err(GpuError::InvalidConfig(
                "expected a coupled model with unchanged spacing".to_owned(),
            ));
        }
        let max_rate = Self::prepare_coupled(self.grid, &mut model)?;
        self.flush()?;
        let Mode::Coupled(state) = &mut self.mode else {
            unreachable!()
        };
        state
            .materials
            .write(self.device, &model.capacity, &model.diffusivity);
        self.device
            .queue()
            .write_buffer(&state.velocity_x, 0, &interleave(&model.velocity_x));
        self.device
            .queue()
            .write_buffer(&state.velocity_y, 0, &interleave(&model.velocity_y));
        state.body = model.body;
        state.diffusivity = model.diffusivity;
        self.max_rate = max_rate;
        self.max_courant = model.max_courant;
        Ok(())
    }

    /// Compiles the coupled thermal kernels for a staggered velocity field.
    ///
    /// This is the library half of the coupled thermal–flow step: the caller
    /// supplies the cell-centred temperature with [`Self::upload_state`] and
    /// advances it with [`Self::step`], which reproduces `physis-discir`'s
    /// `flow.thermal_model` (`AdvectionScheme::LimitedSecondOrderUpwind`,
    /// `TimeScheme::Heun`, harmonic conductivity and Neumann walls). Body faces
    /// carry the body's own conductivity and no advective flux.
    pub fn new_coupled(
        device: &'a Device,
        grid: Grid,
        mut model: CoupledModel,
    ) -> Result<Self, GpuError> {
        let max_rate = Self::prepare_coupled(grid, &mut model)?;
        check_grid(device, grid, 8, 12)?;
        let velocity_x = model.velocity_x;
        let velocity_y = model.velocity_y;
        let wgpu_device = device.wgpu_device();
        let balance_module =
            shader_module(wgpu_device, "physis coupled balance kernel", BALANCE_WGSL);
        let coupled_module =
            shader_module(wgpu_device, "physis coupled stage kernel", COUPLED_WGSL);

        let coupled_layout = make_layout(
            wgpu_device,
            "physis coupled layout",
            &[
                uniform_entry(0, COUPLED_PARAMS_BYTES),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, true),
                storage_entry(7, true),
                storage_entry(8, false),
                storage_entry(9, false),
                storage_entry(10, false),
                storage_entry(11, false),
                storage_entry(12, false),
            ],
        );
        let balance_layout = make_layout(
            wgpu_device,
            "physis coupled balance layout",
            &[
                uniform_entry_dynamic(0, PARAMS_BYTES),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
            ],
        );
        let stage1 = make_pipeline(
            wgpu_device,
            "physis coupled stage1 pipeline",
            &coupled_module,
            &coupled_layout,
            "stage1",
        );
        let stage2 = make_pipeline(
            wgpu_device,
            "physis coupled stage2 pipeline",
            &coupled_module,
            &coupled_layout,
            "stage2",
        );
        let balance_pipeline = make_pipeline(
            wgpu_device,
            "physis coupled balance pipeline",
            &balance_module,
            &balance_layout,
            "balance",
        );

        let new_pair = |label: &str| pair_buffer(device, label, grid);
        let state = vec![
            new_pair("physis coupled state A"),
            new_pair("physis coupled state B"),
            new_pair("physis coupled state C"),
        ];
        let flux_first_x = new_pair("physis coupled flux first x");
        let flux_first_y = new_pair("physis coupled flux first y");
        let flux_second_x = new_pair("physis coupled flux second x");
        let flux_second_y = new_pair("physis coupled flux second y");
        let capacity_buffer = new_pair("physis coupled capacity");
        let conductivity_buffer = new_pair("physis coupled conductivity");
        let inv_capacity_buffer = new_pair("physis coupled inverse capacity");
        let velocity_x_buffer =
            velocity_pair_buffer(device, "physis coupled velocity x", velocity_x.len());
        let velocity_y_buffer =
            velocity_pair_buffer(device, "physis coupled velocity y", velocity_y.len());

        let write_pairs = |buffer: &wgpu::Buffer, values: &[f64]| {
            device.queue().write_buffer(buffer, 0, &interleave(values));
        };
        let materials = MaterialBuffers {
            capacity: capacity_buffer,
            conductivity: conductivity_buffer,
            inverse: inv_capacity_buffer,
        };
        materials.write(device, &model.capacity, &model.diffusivity);
        write_pairs(&velocity_x_buffer, &velocity_x);
        write_pairs(&velocity_y_buffer, &velocity_y);

        let totals = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis coupled boundary totals"),
            size: u64::from(MAX_BATCH) * TOTALS_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let dims = [grid.width(), grid.height(), grid.stride(), 0];
        let params = coupled_params_buffer(
            device,
            "physis coupled params",
            dims,
            model.dx,
            model.dy,
            0.0,
        );

        let param_stride = crate::support::uniform_stride(
            PARAMS_BYTES,
            wgpu_device.limits().min_uniform_buffer_offset_alignment,
        );
        let params_balance = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis coupled balance params"),
            size: u64::from(MAX_BATCH) * param_stride,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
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

        // `base`, `predicted` and `final` rotate through the three state
        // buffers; a step never writes a plane it reads.
        let stage1_groups: [wgpu::BindGroup; 3] = std::array::from_fn(|r| {
            let base = &state[r];
            let predicted = &state[(r + 1) % 3];
            make_group(
                "physis coupled stage1 bind group",
                &coupled_layout,
                &[
                    bind(0, &params),
                    bind(1, base),
                    bind(2, base),
                    bind(3, &materials.capacity),
                    bind(4, &materials.conductivity),
                    bind(5, &materials.inverse),
                    bind(6, &velocity_x_buffer),
                    bind(7, &velocity_y_buffer),
                    bind(8, &flux_first_x),
                    bind(9, &flux_first_y),
                    bind(10, &flux_second_x),
                    bind(11, &flux_second_y),
                    bind(12, predicted),
                ],
            )
        });
        let stage2_groups: [wgpu::BindGroup; 3] = std::array::from_fn(|r| {
            let base = &state[r];
            let predicted = &state[(r + 1) % 3];
            let final_state = &state[(r + 2) % 3];
            make_group(
                "physis coupled stage2 bind group",
                &coupled_layout,
                &[
                    bind(0, &params),
                    bind(1, base),
                    bind(2, predicted),
                    bind(3, &materials.capacity),
                    bind(4, &materials.conductivity),
                    bind(5, &materials.inverse),
                    bind(6, &velocity_x_buffer),
                    bind(7, &velocity_y_buffer),
                    bind(8, &flux_first_x),
                    bind(9, &flux_first_y),
                    bind(10, &flux_second_x),
                    bind(11, &flux_second_y),
                    bind(12, final_state),
                ],
            )
        });

        let balance_group = make_group(
            "physis coupled balance bind group",
            &balance_layout,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &params_balance,
                        offset: 0,
                        size: wgpu::BufferSize::new(PARAMS_BYTES),
                    }),
                },
                bind(1, &flux_first_x),
                bind(2, &flux_first_y),
                bind(3, &flux_second_x),
                bind(4, &flux_second_y),
                bind(5, &totals),
            ],
        );

        let timestamps = device.supports_timestamps();
        let query_pool = if timestamps {
            (0..MAX_PENDING_BATCHES)
                .map(|slot| {
                    wgpu_device.create_query_set(&wgpu::QuerySetDescriptor {
                        label: Some(&format!("physis coupled timestamps {slot}")),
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
            max_courant: model.max_courant,
            max_rate,
            mode: Mode::Coupled(Box::new(CoupledState {
                materials,
                stage1,
                stage2,
                balance: balance_pipeline,
                params,
                stage1_groups,
                stage2_groups,
                velocity_x: velocity_x_buffer,
                velocity_y: velocity_y_buffer,
                body: model.body,
                diffusivity: model.diffusivity,
            })),
            params_balance,
            param_stride,
            balance_group,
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
    pub fn grid(&self) -> Grid {
        self.grid
    }

    /// Largest admissible coarse step, or infinity when nothing moves and the
    /// domain has no diffusivity.
    #[must_use]
    pub fn stable_dt(&self) -> f64 {
        if self.max_rate > 0.0 {
            self.max_courant / self.max_rate
        } else {
            f64::INFINITY
        }
    }

    /// Cells that advance twice per local step.
    ///
    /// The coupled Heun step advances every cell once, so it has no fine
    /// bucket; this returns `0`.
    #[must_use]
    pub fn fine_cells(&self) -> usize {
        match &self.mode {
            Mode::Uniform(state) => state.fine_cells,
            Mode::Coupled(_) => 0,
        }
    }

    /// Cells that advance once per local step.
    #[must_use]
    pub fn coarse_cells(&self) -> usize {
        match &self.mode {
            Mode::Uniform(state) => state.coarse_cells,
            Mode::Coupled(_) => self.grid.cells() as usize,
        }
    }

    /// Compute dispatches issued per local step: four when both buckets are
    /// populated, three when every cell is in the fine bucket, and three for
    /// the coupled step (two Heun stages and the boundary balance).
    #[must_use]
    pub fn dispatches_per_step(&self) -> u32 {
        match &self.mode {
            Mode::Uniform(state) => {
                if state.mixed {
                    4
                } else {
                    3
                }
            }
            Mode::Coupled(_) => 3,
        }
    }

    /// Whether this solver runs the coupled (staggered-velocity) step.
    #[must_use]
    pub fn is_coupled(&self) -> bool {
        matches!(self.mode, Mode::Coupled(_))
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

    /// GPU-only time accumulated from timestamp queries over the steps read
    /// back so far, or `None` when the adapter has no timestamp support.
    #[must_use]
    pub fn gpu_timings(&self) -> Option<GpuTiming> {
        if !self.timestamps {
            return None;
        }
        (self.gpu_steps > 0).then_some(GpuTiming {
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

    /// Replaces the staggered velocity of a coupled solver.
    ///
    /// The momentum step produces a new velocity every step; call this before
    /// [`Self::step`] to advance the temperature with it. The body-face
    /// penalty is re-applied and the stability limit is recomputed, so the
    /// next [`Self::stable_dt`] reflects the new velocity.
    pub fn update_velocity(
        &mut self,
        velocity_x: &[f64],
        velocity_y: &[f64],
    ) -> Result<(), GpuError> {
        let nx = self.grid.width() as usize;
        let ny = self.grid.height() as usize;
        if velocity_x.len() != (nx + 1) * ny || velocity_y.len() != nx * (ny + 1) {
            return Err(GpuError::InvalidConfig(format!(
                "staggered velocity needs {} x faces and {} y faces, got {} / {}",
                (nx + 1) * ny,
                nx * (ny + 1),
                velocity_x.len(),
                velocity_y.len()
            )));
        }
        if velocity_x
            .iter()
            .chain(velocity_y)
            .any(|speed| !speed.is_finite())
        {
            return Err(GpuError::InvalidConfig(
                "velocity must be finite".to_owned(),
            ));
        }
        let Mode::Coupled(state) = &self.mode else {
            return Err(GpuError::InvalidConfig(
                "update_velocity needs a coupled solver".to_owned(),
            ));
        };
        let mut penalized_x = std::borrow::Cow::Borrowed(velocity_x);
        let mut penalized_y = std::borrow::Cow::Borrowed(velocity_y);
        if let Some(body) = &state.body {
            penalize_body_faces(nx, ny, body, penalized_x.to_mut(), penalized_y.to_mut());
        }
        let max_rate = coupled_max_rate(
            &penalized_x,
            &penalized_y,
            &state.diffusivity,
            self.grid,
            self.dx,
            self.dy,
        )?;

        // Queue writes follow previously submitted work. Keep the pending
        // batches intact until both their timings and totals are collected.
        self.flush()?;
        let Mode::Coupled(state) = &self.mode else {
            unreachable!("mode checked above");
        };
        self.device
            .queue()
            .write_buffer(&state.velocity_x, 0, &interleave(&penalized_x));
        self.device
            .queue()
            .write_buffer(&state.velocity_y, 0, &interleave(&penalized_y));
        self.max_rate = max_rate;
        Ok(())
    }

    /// Advances one step of at most `requested` seconds.
    ///
    /// For the uniform-velocity model this is one two-level local step whose
    /// coarse step is clamped to [`Self::stable_dt`], exactly like
    /// `CflControl::clamp_dt` on the CPU path. For the coupled model it is one
    /// Heun step (`physis-discir`'s `Scalar2D::advance`). The step is recorded
    /// into the current submission batch. The host collects completed work
    /// at [`Self::read_f64`] or when the pending batch pool fills.
    pub fn step(&mut self, requested: f64) -> Result<LocalStep, GpuError> {
        if !(requested.is_finite() && requested > 0.0) {
            return Err(GpuError::InvalidConfig(
                "requested time step must be positive and finite".to_owned(),
            ));
        }
        let coarse_dt = requested.min(self.stable_dt());
        let fine_dt = 0.5 * coarse_dt;
        let max_courant = coarse_dt * self.max_rate;

        if self.batch_steps > 0
            && (coarse_dt != self.batch_dt || self.batch_steps >= self.batch_limit)
        {
            self.flush()?;
        }
        if self.batch_steps == 0 {
            self.batch_dt = coarse_dt;
            if self.pending.len() >= MAX_PENDING_BATCHES {
                self.drain_timings()?;
                self.collect_pending()?;
            }
            if self.timestamps {
                self.batch_query_slot = Some(self.query_next);
                self.query_next = (self.query_next + 1) % MAX_PENDING_BATCHES;
            }
            match &self.mode {
                Mode::Uniform(state) => {
                    let moving = state.velocity != [0.0, 0.0];
                    let stage_dt = if moving { coarse_dt } else { fine_dt };
                    let geometry = [self.dx as f32, self.dy as f32, stage_dt as f32, 1.0];
                    let speed = [
                        state.velocity[0] as f32,
                        state.velocity[1] as f32,
                        (1.0 / self.dx) as f32,
                        (1.0 / self.dy) as f32,
                    ];
                    let dims = [
                        self.grid.width(),
                        self.grid.height(),
                        self.grid.stride(),
                        u32::from(state.mixed),
                    ];
                    self.device.queue().write_buffer(
                        &state.params_stage,
                        0,
                        &params_bytes(dims, geometry, speed),
                    );
                    let coarse_geometry = [self.dx as f32, self.dy as f32, coarse_dt as f32, 1.0];
                    self.device.queue().write_buffer(
                        &state.params_coarse,
                        0,
                        &params_bytes(dims, coarse_geometry, speed),
                    );
                }
                Mode::Coupled(state) => {
                    let dims = [self.grid.width(), self.grid.height(), self.grid.stride(), 0];
                    self.device.queue().write_buffer(
                        &state.params,
                        0,
                        &coupled_params_bytes(dims, self.dx, self.dy, coarse_dt),
                    );
                }
            }
        }

        let slot = self.batch_steps;
        let dims = [
            self.grid.width(),
            self.grid.height(),
            self.grid.stride(),
            slot,
        ];
        self.device.queue().write_buffer(
            &self.params_balance,
            u64::from(slot) * self.param_stride,
            &params_bytes(dims, [self.dx as f32, self.dy as f32, 0.0, 1.0], [0.0; 4]),
        );

        let source = self.current;
        self.record_step(source, slot)?;
        self.current = match self.mode {
            Mode::Uniform(_) => 1 - source,
            Mode::Coupled(_) => (source + 2) % 3,
        };
        self.batch_steps += 1;

        Ok(LocalStep {
            coarse_dt,
            fine_dt,
            max_courant,
            fine_cells: self.fine_cells(),
            coarse_cells: self.coarse_cells(),
        })
    }

    fn record_step(&mut self, source: usize, slot: u32) -> Result<(), GpuError> {
        let groups_x = self.grid.width().div_ceil(WORKGROUP);
        let groups_y = self.grid.height().div_ceil(WORKGROUP);
        let mut encoder =
            match self.encoder.take() {
                Some(encoder) => encoder,
                None => self.device.wgpu_device().create_command_encoder(
                    &wgpu::CommandEncoderDescriptor {
                        label: Some("physis transport batch encoder"),
                    },
                ),
            };

        let balance_pipeline = match &self.mode {
            Mode::Uniform(state) => {
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("physis transport fine stage (first)"),
                        timestamp_writes: self.stamp(Some(2 * slot), None),
                    });
                    pass.set_pipeline(&state.pipelines.stage);
                    pass.set_bind_group(0, &state.stage_groups[source], &[]);
                    pass.dispatch_workgroups(groups_x, groups_y, 1);
                }
                {
                    let stage2 = if state.mixed { 0 } else { source };
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("physis transport fine stage (second)"),
                        timestamp_writes: self.stamp(None, (!state.mixed).then_some(2 * slot + 1)),
                    });
                    pass.set_pipeline(&state.pipelines.stage);
                    pass.set_bind_group(0, &state.stage2_groups[stage2], &[]);
                    pass.dispatch_workgroups(groups_x, groups_y, 1);
                }
                if state.mixed {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("physis transport coarse update and combine"),
                        timestamp_writes: self.stamp(None, Some(2 * slot + 1)),
                    });
                    pass.set_pipeline(&state.pipelines.coarse);
                    pass.set_bind_group(0, &state.coarse_groups[source], &[]);
                    pass.dispatch_workgroups(groups_x, groups_y, 1);
                }
                &state.pipelines.balance
            }
            Mode::Coupled(state) => {
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("physis coupled stage 1 (fluxes + predicted)"),
                        timestamp_writes: self.stamp(Some(2 * slot), None),
                    });
                    pass.set_pipeline(&state.stage1);
                    pass.set_bind_group(0, &state.stage1_groups[source % 3], &[]);
                    pass.dispatch_workgroups(groups_x, groups_y, 1);
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("physis coupled stage 2 (averaged flux + update)"),
                        timestamp_writes: self.stamp(None, Some(2 * slot + 1)),
                    });
                    pass.set_pipeline(&state.stage2);
                    pass.set_bind_group(0, &state.stage2_groups[source % 3], &[]);
                    pass.dispatch_workgroups(groups_x, groups_y, 1);
                }
                &state.balance
            }
        };
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("physis transport balance"),
                timestamp_writes: None,
            });
            pass.set_pipeline(balance_pipeline);
            pass.set_bind_group(
                0,
                &self.balance_group,
                &[(u64::from(slot) * self.param_stride) as u32],
            );
            pass.dispatch_workgroups(1, 1, 1);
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

    /// Submits the recorded batch and queues its totals and timestamps for a
    /// later readback.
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

        let totals = staging_buffer(self.device, "physis transport totals batch", bytes);
        encoder.copy_buffer_to_buffer(&self.totals, 0, &totals, 0, bytes);

        let query_slot = self.batch_query_slot.take();

        self.device.queue().submit(Some(encoder.finish()));
        self.pending.push(PendingBatch {
            steps,
            dt: self.batch_dt,
            totals,
            query_slot,
        });
        self.batch_steps = 0;
        Ok(())
    }

    /// Resolves and maps the timestamps of every batch that still holds a query
    /// slot, folding the per-step durations into the GPU timing.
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
                    label: Some("physis transport timestamp resolve"),
                    size: bytes,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
            let staging = staging_buffer(self.device, "physis transport timestamps batch", bytes);
            let mut encoder =
                self.device
                    .wgpu_device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("physis transport timestamp encoder"),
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

    /// Maps every submitted batch's boundary totals into the host-side ledger.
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

/// Zeroes the velocity on every face touching an immersed body cell, matching
/// `brinkman::FaceMask`: no advective flux crosses a penalized body face.
fn penalize_body_faces(
    nx: usize,
    ny: usize,
    body: &[bool],
    velocity_x: &mut [f64],
    velocity_y: &mut [f64],
) {
    for j in 0..ny {
        for i in 0..=nx {
            let west = i > 0 && body[j * nx + i - 1];
            let east = i < nx && body[j * nx + i];
            if west || east {
                velocity_x[j * (nx + 1) + i] = 0.0;
            }
        }
    }
    for j in 0..=ny {
        for i in 0..nx {
            if j > 0 && body[(j - 1) * nx + i] {
                velocity_y[j * nx + i] = 0.0;
            }
            if j < ny && body[j * nx + i] {
                velocity_y[j * nx + i] = 0.0;
            }
        }
    }
}

/// Largest staggered CFL rate, matching the local CFL in physis-discir.
fn coupled_max_rate(
    velocity_x: &[f64],
    velocity_y: &[f64],
    diffusivity: &[f64],
    grid: Grid,
    dx: f64,
    dy: f64,
) -> Result<f64, GpuError> {
    let nx = grid.width() as usize;
    let ny = grid.height() as usize;
    let stride = grid.stride() as usize;
    let mut max_rate = 0.0_f64;
    for y in 0..ny {
        for x in 0..nx {
            let u_west = velocity_x[y * (nx + 1) + x];
            let u_east = velocity_x[y * (nx + 1) + x + 1];
            let v_south = velocity_y[y * nx + x];
            let v_north = velocity_y[(y + 1) * nx + x];
            let advective =
                (u_west.abs() + u_east.abs()) / dx + (v_south.abs() + v_north.abs()) / dy;
            let alpha = diffusivity[(y + 1) * stride + (x + 1)];
            let diffusive = 2.0 * alpha * (1.0 / (dx * dx) + 1.0 / (dy * dy));
            let rate = advective + diffusive;
            if !rate.is_finite() {
                return Err(GpuError::InvalidConfig(
                    "local CFL rate is not finite".to_owned(),
                ));
            }
            max_rate = max_rate.max(rate);
        }
    }

    Ok(max_rate)
}

/// Encodes the coupled kernel uniform block: `dims`, `geom` and the
/// double-single `inv_dx`, `inv_dy` and `dt` scalars.
fn coupled_params_bytes(dims: [u32; 4], dx: f64, dy: f64, dt: f64) -> [u8; 64] {
    let mut data = [0_u8; 64];
    for (slot, value) in dims.iter().enumerate() {
        data[slot * 4..slot * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    for (slot, value) in [dx as f32, dy as f32, 0.0_f32, 1.0_f32].iter().enumerate() {
        data[16 + slot * 4..20 + slot * 4].copy_from_slice(&value.to_le_bytes());
    }
    let inv_dx = Ds::from_f64(1.0 / dx);
    let inv_dy = Ds::from_f64(1.0 / dy);
    let dt = Ds::from_f64(dt);
    data[32..36].copy_from_slice(&inv_dx.hi.to_le_bytes());
    data[36..40].copy_from_slice(&inv_dx.lo.to_le_bytes());
    data[40..44].copy_from_slice(&inv_dy.hi.to_le_bytes());
    data[44..48].copy_from_slice(&inv_dy.lo.to_le_bytes());
    data[48..52].copy_from_slice(&dt.hi.to_le_bytes());
    data[52..56].copy_from_slice(&dt.lo.to_le_bytes());
    data[56..60].copy_from_slice(&1.0_f32.to_le_bytes());
    data
}

fn coupled_params_buffer(
    device: &Device,
    label: &str,
    dims: [u32; 4],
    dx: f64,
    dy: f64,
    dt: f64,
) -> wgpu::Buffer {
    let buffer = device.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: COUPLED_PARAMS_BYTES,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    device
        .queue()
        .write_buffer(&buffer, 0, &coupled_params_bytes(dims, dx, dy, dt));
    buffer
}

/// Storage buffer for a flat, halo-free staggered velocity plane.
fn velocity_pair_buffer(device: &Device, label: &str, faces: usize) -> wgpu::Buffer {
    device.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (faces as u64) * 8,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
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

pub(crate) fn pair_buffer(device: &Device, label: &str, grid: Grid) -> wgpu::Buffer {
    device.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (grid.len() as u64) * 8,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

pub(crate) fn params_bytes(dims: [u32; 4], geometry: [f32; 4], speed: [f32; 4]) -> [u8; 48] {
    let mut data = [0_u8; 48];
    for (slot, value) in dims.iter().enumerate() {
        data[slot * 4..slot * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    for (slot, value) in geometry.iter().enumerate() {
        data[16 + slot * 4..20 + slot * 4].copy_from_slice(&value.to_le_bytes());
    }
    for (slot, value) in speed.iter().enumerate() {
        data[32 + slot * 4..36 + slot * 4].copy_from_slice(&value.to_le_bytes());
    }
    data
}

pub(crate) fn params_buffer(
    device: &Device,
    label: &str,
    dims: [u32; 4],
    geometry: [f32; 4],
    speed: [f32; 4],
) -> wgpu::Buffer {
    let buffer = device.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: PARAMS_BYTES,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    device
        .queue()
        .write_buffer(&buffer, 0, &params_bytes(dims, geometry, speed));
    buffer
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

#[cfg(test)]
mod tests {
    use super::{BALANCE_WGSL, COARSE_WGSL, COUPLED_WGSL, STAGE_WGSL};
    use crate::float_float::WGSL as DS_WGSL;

    #[test]
    fn kernels_parse_and_validate() {
        for (label, body) in [
            ("stage", STAGE_WGSL),
            ("coarse", COARSE_WGSL),
            ("coupled", COUPLED_WGSL),
            ("balance", BALANCE_WGSL),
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
                Err(error) => panic!("{label} failed to parse: {}", error.emit_to_string(&source)),
            }
        }
    }
}

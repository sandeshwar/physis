//! Double-single flux-form advection–diffusion for the thermal step.
//!
//! This is the GPU counterpart of `physis-discir`'s `face_fluxes` +
//! `Scalar2D::advance_local`: the same conservative face fluxes
//! (`capacity * u * phi - k * dphi/dn`, second-order upwind, harmonically
//! averaged conductivity, piecewise cell properties) assembled and applied on
//! the device in double-single, with the same two-level local time stepping
//! (fine cells step twice at half the coarse step, coarse cells use the
//! time-averaged flux, and the fine/coarse interface flux therefore cancels
//! exactly).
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
//! uniform slot per step for the balance bookkeeping. The per-step device wait
//! and 16-byte totals readback are gone; the host waits only when
//! [`DsTransportSolver::read_f64`] is called (the census readback).
//!
//! When the adapter supports `TIMESTAMP_QUERY`, every step is bracketed by
//! timestamps around its compute passes, so [`DsTransportSolver::gpu_timings`]
//! reports GPU-only time next to the host wall clock.

use crate::device::{Device, GpuError};
use crate::float_float::{Ds, WGSL as DS_WGSL};
use crate::stencil::Grid;
use crate::support::{check_grid, map_buffer, read_back, storage_entry};

const STAGE_WGSL: &str = include_str!("transport_stage.wgsl");
const COARSE_WGSL: &str = include_str!("transport_coarse.wgsl");
const BALANCE_WGSL: &str = include_str!("transport_balance.wgsl");

/// Compute workgroup extent; must match `@workgroup_size` in the kernels.
const WORKGROUP: u32 = 8;

/// Bytes of the kernel parameter block: `dims`, `geom` and `speed` `vec4`s.
const PARAMS_BYTES: u64 = 48;

/// Bytes of one step's boundary totals: `(in, out)` as double-single pairs.
const TOTALS_BYTES: u64 = 16;

/// Largest number of steps recorded into one command buffer. The parameter and
/// totals rings are sized for this many slots.
const MAX_BATCH: u32 = 32;

/// Timestamp query sets are pooled: Metal caps how many counter sample buffers
/// can exist at once, so batches reuse a small pool and the host drains it when
/// it fills.
const QUERY_POOL: usize = 8;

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

    /// Local CFL rate of cell `(x, y)` for a unit step, matching
    /// `CflControl::local_cfl` in `physis-discir`.
    fn rate(&self, x: usize, y: usize, stride: usize) -> f64 {
        let index = (y + 1) * stride + (x + 1);
        let diffusivity = self.diffusivity[index];
        let advective =
            (2.0 * self.velocity[0].abs()) / self.dx + (2.0 * self.velocity[1].abs()) / self.dy;
        let diffusive = 2.0 * diffusivity * (1.0 / (self.dx * self.dx) + 1.0 / (self.dy * self.dy));
        advective + diffusive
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
    velocity: [f64; 2],
    max_courant: f64,
    max_rate: f64,
    fine_cells: usize,
    coarse_cells: usize,
    mixed: bool,
    pipelines: Pipelines,
    params_stage: wgpu::Buffer,
    params_coarse: wgpu::Buffer,
    params_balance: wgpu::Buffer,
    param_stride: u64,
    stage_groups: [wgpu::BindGroup; 2],
    stage2_groups: [wgpu::BindGroup; 2],
    coarse_groups: [wgpu::BindGroup; 2],
    balance_group: wgpu::BindGroup,
    state: [wgpu::Buffer; 2],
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
        check_grid(device, grid, 25)?;

        let mut max_rate = 0.0_f64;
        let mut mask = vec![0.0_f32; len];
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
            let is_fine = rate * dt_limit >= model.substep_threshold;
            fine_cells += usize::from(is_fine);
            mask[(y + 1) * stride + (x + 1)] = if is_fine { 1.0 } else { 0.0 };
        }
        let coarse_cells = (grid.width() as usize * grid.height() as usize) - fine_cells;
        let mixed = coarse_cells > 0;

        let wgpu_device = device.wgpu_device();
        let module = |label: &str, body: &str| {
            wgpu_device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(format!("{DS_WGSL}\n{body}").into()),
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

        let mask_bytes: Vec<u8> = mask.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mask_buffer = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis transport mask"),
            size: (len as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        device.queue().write_buffer(&mask_buffer, 0, &mask_bytes);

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

        let alignment = u64::from(
            wgpu_device
                .limits()
                .min_uniform_buffer_offset_alignment
                .max(PARAMS_BYTES as u32),
        );
        let param_stride = PARAMS_BYTES.div_ceil(alignment) * alignment;
        let params_balance = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis transport balance params"),
            size: u64::from(MAX_BATCH) * param_stride,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let timestamps = device.supports_timestamps();
        let query_pool = if timestamps {
            (0..QUERY_POOL)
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
                    bind(5, &mask_buffer),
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
                    bind(5, &mask_buffer),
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
            velocity: model.velocity,
            max_courant: model.max_courant,
            max_rate,
            fine_cells,
            coarse_cells,
            mixed,
            pipelines,
            params_stage,
            params_coarse,
            params_balance,
            param_stride,
            stage_groups,
            stage2_groups,
            coarse_groups,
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
    #[must_use]
    pub fn fine_cells(&self) -> usize {
        self.fine_cells
    }

    /// Cells that advance once per local step.
    #[must_use]
    pub fn coarse_cells(&self) -> usize {
        self.coarse_cells
    }

    /// Compute dispatches issued per local step: four when both buckets are
    /// populated, three when every cell is in the fine bucket.
    #[must_use]
    pub fn dispatches_per_step(&self) -> u32 {
        if self.mixed { 4 } else { 3 }
    }

    /// Whether device timestamps are being collected.
    #[must_use]
    pub fn timestamps_enabled(&self) -> bool {
        self.timestamps
    }

    /// Caps how many steps share one submission. `1` submits and reads the
    /// boundary totals every step, which is the unbatched reference path used
    /// to check that batching does not move the conservation audit.
    pub fn set_batch_limit(&mut self, limit: u32) {
        self.batch_limit = limit.clamp(1, MAX_BATCH);
    }

    /// Boundary amounts accumulated since the last [`Self::upload_state`], in
    /// joules (or scalar units) over the whole time integrated so far.
    ///
    /// Steps still held in the current batch are included once they have been
    /// submitted, which [`Self::read_f64`] forces.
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

    /// Advances one two-level local step of at most `requested` seconds.
    ///
    /// The coarse step is clamped to [`Self::stable_dt`], exactly like
    /// `CflControl::clamp_dt` on the CPU path. The step is recorded into the
    /// current submission batch and returns without waiting for the device;
    /// [`Self::read_f64`] or a batch boundary flushes it.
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
            if self.pending.len() >= QUERY_POOL {
                self.drain_timings()?;
            }
            if self.timestamps {
                self.batch_query_slot = Some(self.query_next);
                self.query_next = (self.query_next + 1) % QUERY_POOL;
            }
            let geometry = [self.dx as f32, self.dy as f32, fine_dt as f32, 1.0];
            let speed = [
                self.velocity[0] as f32,
                self.velocity[1] as f32,
                (1.0 / self.dx) as f32,
                (1.0 / self.dy) as f32,
            ];
            let dims = [
                self.grid.width(),
                self.grid.height(),
                self.grid.stride(),
                u32::from(self.mixed),
            ];
            self.device.queue().write_buffer(
                &self.params_stage,
                0,
                &params_bytes(dims, geometry, speed),
            );
            let coarse_geometry = [self.dx as f32, self.dy as f32, coarse_dt as f32, 1.0];
            self.device.queue().write_buffer(
                &self.params_coarse,
                0,
                &params_bytes(dims, coarse_geometry, speed),
            );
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
        self.current = 1 - source;
        self.batch_steps += 1;

        Ok(LocalStep {
            coarse_dt,
            fine_dt,
            max_courant,
            fine_cells: self.fine_cells,
            coarse_cells: self.coarse_cells,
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

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("physis transport fine stage (first)"),
                timestamp_writes: self.stamp(Some(2 * slot), None),
            });
            pass.set_pipeline(&self.pipelines.stage);
            pass.set_bind_group(0, &self.stage_groups[source], &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        }
        {
            let stage2 = if self.mixed { 0 } else { source };
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("physis transport fine stage (second)"),
                timestamp_writes: self.stamp(None, (!self.mixed).then_some(2 * slot + 1)),
            });
            pass.set_pipeline(&self.pipelines.stage);
            pass.set_bind_group(0, &self.stage2_groups[stage2], &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        }
        if self.mixed {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("physis transport coarse update and combine"),
                timestamp_writes: self.stamp(None, Some(2 * slot + 1)),
            });
            pass.set_pipeline(&self.pipelines.coarse);
            pass.set_bind_group(0, &self.coarse_groups[source], &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("physis transport balance"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.balance);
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

/// Splits `f64` values into interleaved double-single `(hi, lo)` `f32`s.
fn interleave(values: &[f64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 8);
    for &value in values {
        let pair = Ds::from_f64(value);
        bytes.extend_from_slice(&pair.hi.to_le_bytes());
        bytes.extend_from_slice(&pair.lo.to_le_bytes());
    }
    bytes
}

fn bind(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn staging_buffer(device: &Device, label: &str, size: u64) -> wgpu::Buffer {
    device.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn pair_buffer(device: &Device, label: &str, grid: Grid) -> wgpu::Buffer {
    device.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (grid.len() as u64) * 8,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

fn params_bytes(dims: [u32; 4], geometry: [f32; 4], speed: [f32; 4]) -> [u8; 48] {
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

fn params_buffer(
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

fn uniform_entry_dynamic(binding: u32, bytes: u64) -> wgpu::BindGroupLayoutEntry {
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
    use super::{BALANCE_WGSL, COARSE_WGSL, STAGE_WGSL};
    use crate::float_float::WGSL as DS_WGSL;

    #[test]
    fn kernels_parse_and_validate() {
        for (label, body) in [
            ("stage", STAGE_WGSL),
            ("coarse", COARSE_WGSL),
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

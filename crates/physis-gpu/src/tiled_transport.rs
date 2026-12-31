//! Tiled double-single transport on the device.
//!
//! [`DsTiledTransportSolver`] cuts the domain into a rectangular brick
//! decomposition and runs the same two-level advection–diffusion kernel as
//! [`DsTransportSolver`](crate::DsTransportSolver) over every brick at once.
//! The bricks are packed into one field: each brick owns a `tile_w x tile_h`
//! window whose real cells sit [`HALO`] cells inside, so a brick's stencil
//! never crosses into another brick's storage. A small device-side gather
//! kernel fills the halo cells from the real cells of the brick that owns the
//! corresponding global cell (clamping at the domain edge, matching the dense
//! kernel's Neumann walls).
//!
//! The halo is four cells wide because the second-order upwind reconstruction
//! reads two cells upstream and the stage kernel's workgroup tiles are eight
//! cells wide; a four-cell halo keeps every brick's real cells aligned to a
//! workgroup boundary, so no workgroup ever straddles two bricks. Running the
//! dense kernels over the packed layout therefore reproduces the dense solver
//! bit for bit while keeping the brick layout on the device.
//!
//! The gather is a single extra dispatch per state plane per step: two gathers
//! (before the first and second fine stages) plus the same two stage
//! dispatches, optional coarse dispatch and boundary-balance pass the dense
//! solver issues. The field stays on the device between steps. Because
//! the halo follows a fixed geometric exchange,
//! this driver currently advances every brick at the same local step;
//! brick-level sleeping and multi-rate buckets stay on the CPU path in
//! `physis-discir::tiled`.

use crate::device::{Device, GpuError};
use crate::stencil::Grid;
use crate::support::{MAX_PENDING_BATCHES, check_grid, map_buffer, read_back, storage_entry};
use crate::transport::{
    LocalStep, PARAMS_BYTES, TransportModel, bind, interleave, make_layout, make_pipeline,
    params_buffer, params_bytes, shader_module, staging_buffer, uniform_entry,
    uniform_entry_dynamic,
};

const STAGE_WGSL: &str = include_str!("transport_stage.wgsl");
const COARSE_WGSL: &str = include_str!("transport_coarse.wgsl");
const GATHER_WGSL: &str = include_str!("transport_gather.wgsl");
const BALANCE_WGSL: &str = include_str!("transport_tiled_balance.wgsl");

/// Compute workgroup extent; must match `@workgroup_size` in the kernels.
const WORKGROUP: u32 = 8;

/// Cells of padding on each side of a brick window.
///
/// The dense second-order upwind reconstruction reads two cells upstream, so
/// two halo layers would be enough numerically. Four layers keep every brick's
/// window a multiple of the eight-cell workgroup, so a workgroup never spans
/// two bricks and the staged fluxes stay inside one brick.
const HALO: u32 = 4;

/// Bytes of the gather kernel parameter block: three `vec4<u32>`s.
const GATHER_PARAMS_BYTES: u64 = 48;

/// Bytes of the balance kernel parameter block: four `vec4`s.
const BALANCE_PARAMS_BYTES: u64 = 64;

/// Bytes of one step's boundary totals: `(in, out)` as double-single pairs.
const TOTALS_BYTES: u64 = 16;

/// Largest number of steps recorded into one command buffer.
const MAX_BATCH: u32 = 32;

/// One submitted batch whose boundary totals have not been read back yet.
struct PendingBatch {
    steps: u32,
    dt: f64,
    totals: wgpu::Buffer,
}

/// A GPU-resident double-single transport solver over a brick decomposition.
pub struct DsTiledTransportSolver<'a> {
    device: &'a Device,
    grid: Grid,
    bricks: [u32; 2],
    side: [u32; 2],
    tile: [u32; 2],
    tiled_width: u32,
    tiled_height: u32,
    tiled_stride: u32,
    tiled_len: usize,
    dx: f64,
    dy: f64,
    speed: [f32; 4],
    max_courant: f64,
    max_rate: f64,
    fine_cells: usize,
    coarse_cells: usize,
    mixed: bool,
    stage_pipeline: wgpu::ComputePipeline,
    coarse_pipeline: Option<wgpu::ComputePipeline>,
    gather_pipeline: wgpu::ComputePipeline,
    balance_pipeline: wgpu::ComputePipeline,
    params_stage: wgpu::Buffer,
    params_coarse: wgpu::Buffer,
    params_balance: wgpu::Buffer,
    param_stride: u64,
    balance_group: wgpu::BindGroup,
    totals: wgpu::Buffer,
    state: [wgpu::Buffer; 2],
    stage_groups: [wgpu::BindGroup; 2],
    stage2_groups: [wgpu::BindGroup; 2],
    coarse_groups: Option<[wgpu::BindGroup; 2]>,
    gather_groups: [wgpu::BindGroup; 3],
    pending: Vec<PendingBatch>,
    boundary_in: f64,
    boundary_out: f64,
    batch_limit: u32,
    batch_steps: u32,
    batch_dt: f64,
    current: usize,
    encoder: Option<wgpu::CommandEncoder>,
}

impl<'a> DsTiledTransportSolver<'a> {
    /// Compiles the kernels and allocates the tiled double-single planes.
    ///
    /// `bricks` counts the bricks along `x` and `y`; each brick's cell extent
    /// must be a multiple of eight and divide the grid exactly.
    pub fn new(
        device: &'a Device,
        grid: Grid,
        bricks: [u32; 2],
        model: TransportModel,
    ) -> Result<Self, GpuError> {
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

        if bricks[0] == 0 || bricks[1] == 0 {
            return Err(GpuError::InvalidConfig(
                "a tiled transport needs at least one brick per axis".to_owned(),
            ));
        }
        let nx = grid.width();
        let ny = grid.height();
        if !nx.is_multiple_of(bricks[0]) || !ny.is_multiple_of(bricks[1]) {
            return Err(GpuError::InvalidConfig(format!(
                "{}x{} bricks do not tile a {nx}x{ny} grid",
                bricks[0], bricks[1]
            )));
        }
        let side = [nx / bricks[0], ny / bricks[1]];
        if !side[0].is_multiple_of(WORKGROUP) || !side[1].is_multiple_of(WORKGROUP) {
            return Err(GpuError::InvalidConfig(format!(
                "brick extents {}x{} must be multiples of {}",
                side[0], side[1], WORKGROUP
            )));
        }

        let tile = [side[0] + 2 * HALO, side[1] + 2 * HALO];
        let tiled_width = bricks[0] * tile[0];
        let tiled_height = bricks[1] * tile[1];
        let tiled_grid = Grid::new(tiled_width, tiled_height)?;
        let tiled_stride = tiled_grid.stride();
        let tiled_len = tiled_grid.len();
        check_grid(device, tiled_grid, 8, 9)?;

        let mut max_rate = 0.0_f64;
        let mut rates = vec![0.0_f64; (nx as usize) * (ny as usize)];
        for y in 0..ny as usize {
            for x in 0..nx as usize {
                let rate = model.rate(x, y, stride);
                if !rate.is_finite() {
                    return Err(GpuError::InvalidConfig(
                        "local CFL rate is not finite".to_owned(),
                    ));
                }
                max_rate = max_rate.max(rate);
                rates[y * nx as usize + x] = rate;
            }
        }
        let dt_limit = if max_rate > 0.0 {
            model.max_courant / max_rate
        } else {
            f64::INFINITY
        };
        let mut fine_cells = 0usize;
        let (mask_plane, stage_mask_plane) = {
            let mut plane = vec![0.0_f32; tiled_len];
            let mut stage_plane = plane.clone();
            for y in 0..ny as usize {
                for x in 0..nx as usize {
                    let is_fine = model.splits()
                        && rates[y * nx as usize + x] * dt_limit >= model.substep_threshold;
                    fine_cells += usize::from(is_fine);
                    let tx = (x as u32 / side[0]) * tile[0] + HALO + (x as u32 % side[0]);
                    let ty = (y as u32 / side[1]) * tile[1] + HALO + (y as u32 % side[1]);
                    let index = slot(tx, ty, tiled_stride);
                    plane[index] = f32::from(u8::from(is_fine));
                    stage_plane[index] = f32::from(u8::from(is_fine || !model.splits()));
                }
            }
            (plane, stage_plane)
        };
        let coarse_cells = (nx as usize * ny as usize) - fine_cells;
        let mixed = coarse_cells > 0;

        let (capacity_plane, conductivity_plane, inv_capacity_plane) = {
            let mut capacity = vec![0.0_f64; tiled_len];
            let mut conductivity = vec![0.0_f64; tiled_len];
            let mut inv_capacity = vec![0.0_f64; tiled_len];
            for y in 0..ny as usize {
                for x in 0..nx as usize {
                    let tx = (x as u32 / side[0]) * tile[0] + HALO + (x as u32 % side[0]);
                    let ty = (y as u32 / side[1]) * tile[1] + HALO + (y as u32 % side[1]);
                    let destination = slot(tx, ty, tiled_stride);
                    let source = (y + 1) * stride + (x + 1);
                    let cap = model.capacity[source];
                    capacity[destination] = cap;
                    conductivity[destination] = cap * model.diffusivity[source];
                    inv_capacity[destination] = if cap > 0.0 { 1.0 / cap } else { 0.0 };
                }
            }
            (capacity, conductivity, inv_capacity)
        };

        let wgpu_device = device.wgpu_device();
        let stage_module = shader_module(wgpu_device, "physis tiled transport stage", STAGE_WGSL);
        let coarse_module =
            shader_module(wgpu_device, "physis tiled transport coarse", COARSE_WGSL);
        let gather_module = wgpu_device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("physis tiled transport gather"),
            source: wgpu::ShaderSource::Wgsl(GATHER_WGSL.into()),
        });

        let stage_layout = make_layout(
            wgpu_device,
            "physis tiled transport stage layout",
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
        );
        let coarse_layout = make_layout(
            wgpu_device,
            "physis tiled transport coarse layout",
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
        );
        let gather_layout = make_layout(
            wgpu_device,
            "physis tiled transport gather layout",
            &[
                uniform_entry(0, GATHER_PARAMS_BYTES),
                storage_entry(1, false),
            ],
        );

        let stage_pipeline = make_pipeline(
            wgpu_device,
            "physis tiled transport stage pipeline",
            &stage_module,
            &stage_layout,
            "stage",
        );
        let coarse_pipeline = mixed.then(|| {
            make_pipeline(
                wgpu_device,
                "physis tiled transport coarse pipeline",
                &coarse_module,
                &coarse_layout,
                "coarse_update",
            )
        });
        let gather_pipeline = make_pipeline(
            wgpu_device,
            "physis tiled transport gather pipeline",
            &gather_module,
            &gather_layout,
            "gather",
        );

        let balance_module =
            shader_module(wgpu_device, "physis tiled transport balance", BALANCE_WGSL);
        let balance_layout = make_layout(
            wgpu_device,
            "physis tiled transport balance layout",
            &[
                uniform_entry_dynamic(0, BALANCE_PARAMS_BYTES),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
            ],
        );
        let balance_pipeline = make_pipeline(
            wgpu_device,
            "physis tiled transport balance pipeline",
            &balance_module,
            &balance_layout,
            "balance",
        );

        let totals = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis tiled transport boundary totals"),
            size: u64::from(MAX_BATCH) * TOTALS_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let param_stride = crate::support::uniform_stride(
            BALANCE_PARAMS_BYTES,
            wgpu_device.limits().min_uniform_buffer_offset_alignment,
        );
        let params_balance = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis tiled transport balance params"),
            size: u64::from(MAX_BATCH) * param_stride,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let pair_bytes = (tiled_len as u64) * 8;
        let plane_buffer = |label: &str| {
            wgpu_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: pair_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let state = [
            plane_buffer("physis tiled transport state A"),
            plane_buffer("physis tiled transport state B"),
        ];
        let fine_first = plane_buffer("physis tiled transport fine first");
        let fine_second = mixed.then(|| plane_buffer("physis tiled transport fine second"));
        let flux_first_x = plane_buffer("physis tiled transport flux first x");
        let flux_first_y = plane_buffer("physis tiled transport flux first y");
        let flux_second_x = plane_buffer("physis tiled transport flux second x");
        let flux_second_y = plane_buffer("physis tiled transport flux second y");
        let capacity = plane_buffer("physis tiled transport capacity");
        let conductivity = plane_buffer("physis tiled transport conductivity");
        let inv_capacity = plane_buffer("physis tiled transport inverse capacity");
        let mask_buffer = |values: &[f32]| {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let buffer = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("physis tiled transport mask"),
                size: bytes.len() as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            device.queue().write_buffer(&buffer, 0, &bytes);
            buffer
        };
        let mask = mask_buffer(&mask_plane);
        let stage_mask = mask_buffer(&stage_mask_plane);

        let write_plane = |buffer: &wgpu::Buffer, values: &[f64]| {
            device.queue().write_buffer(buffer, 0, &interleave(values));
        };
        write_plane(&capacity, &capacity_plane);
        write_plane(&conductivity, &conductivity_plane);
        write_plane(&inv_capacity, &inv_capacity_plane);

        let dims = [tiled_width, tiled_height, tiled_stride, 0];
        let geometry = [model.dx as f32, model.dy as f32, 0.0, 1.0];
        let speed = [
            model.velocity[0] as f32,
            model.velocity[1] as f32,
            (1.0 / model.dx) as f32,
            (1.0 / model.dy) as f32,
        ];
        let params_stage = params_buffer(
            device,
            "physis tiled transport stage params",
            dims,
            geometry,
            speed,
        );
        let params_coarse = params_buffer(
            device,
            "physis tiled transport coarse params",
            dims,
            geometry,
            speed,
        );

        let gather_params = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis tiled transport gather params"),
            size: GATHER_PARAMS_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        device.queue().write_buffer(
            &gather_params,
            0,
            &gather_params_bytes(
                [tiled_width, tiled_height, tiled_stride, tile[0]],
                [tile[1], side[0], side[1], HALO],
                [nx, ny, 0, 0],
            ),
        );

        let make_group =
            |label: &str, layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry]| {
                wgpu_device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries,
                })
            };
        let stage_group = |source: usize| {
            make_group(
                "physis tiled transport stage bind group",
                &stage_layout,
                &[
                    bind(0, &params_stage),
                    bind(1, &state[source]),
                    bind(2, &capacity),
                    bind(3, &conductivity),
                    bind(4, &inv_capacity),
                    bind(5, &stage_mask),
                    bind(6, &flux_first_x),
                    bind(7, &flux_first_y),
                    bind(8, &fine_first),
                ],
            )
        };
        let stage_groups = [stage_group(0), stage_group(1)];

        let stage2_groups = std::array::from_fn(|source| {
            let target: &wgpu::Buffer = match &fine_second {
                Some(fine_second) => fine_second,
                None => &state[1 - source],
            };
            make_group(
                "physis tiled transport stage 2 bind group",
                &stage_layout,
                &[
                    bind(0, &params_stage),
                    bind(1, &fine_first),
                    bind(2, &capacity),
                    bind(3, &conductivity),
                    bind(4, &inv_capacity),
                    bind(5, &stage_mask),
                    bind(6, &flux_second_x),
                    bind(7, &flux_second_y),
                    bind(8, target),
                ],
            )
        });

        let coarse_groups = fine_second.as_ref().map(|fine_second| {
            std::array::from_fn(|source| {
                make_group(
                    "physis tiled transport coarse bind group",
                    &coarse_layout,
                    &[
                        bind(0, &params_coarse),
                        bind(1, &state[source]),
                        bind(2, &flux_first_x),
                        bind(3, &flux_first_y),
                        bind(4, &flux_second_x),
                        bind(5, &flux_second_y),
                        bind(6, &inv_capacity),
                        bind(7, &mask),
                        bind(8, fine_second),
                        bind(9, &state[1 - source]),
                    ],
                )
            })
        });

        let gather_group = |label: &str, buffer: &wgpu::Buffer| {
            make_group(
                label,
                &gather_layout,
                &[bind(0, &gather_params), bind(1, buffer)],
            )
        };
        let gather_groups = [
            gather_group("physis tiled transport gather state A", &state[0]),
            gather_group("physis tiled transport gather state B", &state[1]),
            gather_group("physis tiled transport gather fine first", &fine_first),
        ];

        let balance_group = make_group(
            "physis tiled transport balance bind group",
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
                bind(1, &flux_first_x),
                bind(2, &flux_first_y),
                bind(3, &flux_second_x),
                bind(4, &flux_second_y),
                bind(5, &totals),
            ],
        );

        // Fill the static coefficient halos once; the state halos are gathered
        // before each stage because the state changes every step.
        let groups_x = tiled_width.div_ceil(WORKGROUP);
        let groups_y = tiled_height.div_ceil(WORKGROUP);
        let mut encoder = wgpu_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("physis tiled transport coefficient gather"),
        });
        for (label, buffer) in [
            ("capacity", &capacity),
            ("conductivity", &conductivity),
            ("inv capacity", &inv_capacity),
        ] {
            let group = gather_group(&format!("physis tiled gather {label}"), buffer);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("physis tiled transport coefficient gather"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&gather_pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        }
        device.queue().submit(Some(encoder.finish()));

        Ok(Self {
            device,
            grid,
            bricks,
            side,
            tile,
            tiled_width,
            tiled_height,
            tiled_stride,
            tiled_len,
            dx: model.dx,
            dy: model.dy,
            speed,
            max_courant: model.max_courant,
            max_rate,
            fine_cells,
            coarse_cells,
            mixed,
            stage_pipeline,
            coarse_pipeline,
            gather_pipeline,
            balance_pipeline,
            params_stage,
            params_coarse,
            params_balance,
            param_stride,
            balance_group,
            totals,
            state,
            stage_groups,
            stage2_groups,
            coarse_groups,
            gather_groups,
            pending: Vec::new(),
            boundary_in: 0.0,
            boundary_out: 0.0,
            batch_limit: MAX_BATCH,
            batch_steps: 0,
            batch_dt: 0.0,
            current: 0,
            encoder: None,
        })
    }

    /// The grid this solver operates on.
    #[must_use]
    pub fn grid(&self) -> Grid {
        self.grid
    }

    /// Bricks along `x` and `y`.
    #[must_use]
    pub fn bricks(&self) -> [u32; 2] {
        self.bricks
    }

    /// Real cells along one brick's `x` and `y` axes.
    #[must_use]
    pub fn brick_extents(&self) -> [u32; 2] {
        self.side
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

    /// Compute dispatches issued per local step: two halo gathers, the two
    /// fine stages, the boundary balance and, when both buckets are populated,
    /// the coarse update.
    #[must_use]
    pub fn dispatches_per_step(&self) -> u32 {
        if self.mixed { 6 } else { 5 }
    }

    /// Caps how many steps share one submission.
    pub fn set_batch_limit(&mut self, limit: u32) {
        self.batch_limit = limit.clamp(1, MAX_BATCH);
    }

    /// Uploads a haloed `f64` state into every brick's real cells.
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
        let mut plane = vec![0.0_f64; self.tiled_len];
        for y in 0..self.grid.height() {
            for x in 0..self.grid.width() {
                let tx = (x / self.side[0]) * self.tile[0] + HALO + (x % self.side[0]);
                let ty = (y / self.side[1]) * self.tile[1] + HALO + (y % self.side[1]);
                plane[slot(tx, ty, self.tiled_stride)] = field[self.grid.index(x, y)];
            }
        }
        let bytes = interleave(&plane);
        for buffer in &self.state {
            self.device.queue().write_buffer(buffer, 0, &bytes);
        }
        self.current = 0;
        self.boundary_in = 0.0;
        self.boundary_out = 0.0;
        Ok(())
    }

    /// Boundary amounts in joules (or scalar units) for batches read back
    /// since the last [`Self::upload_state`]. Call [`Self::read_f64`] first to
    /// include all recorded and submitted steps.
    #[must_use]
    pub fn boundary_totals(&self) -> (f64, f64) {
        (self.boundary_in, self.boundary_out)
    }

    /// Advances one two-level local step of at most `requested` seconds.
    ///
    /// Like [`DsTransportSolver::step`](crate::DsTransportSolver::step), the
    /// coarse step is clamped to [`Self::stable_dt`], the fine bucket advances
    /// twice at half the coarse step, and the coarse bucket uses the
    /// time-averaged flux. Steps are recorded into the current batch and
    /// submitted by [`Self::read_f64`], a batch boundary or a step-size change.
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
                self.collect_pending()?;
            }
            let dims = [
                self.tiled_width,
                self.tiled_height,
                self.tiled_stride,
                // The low bit requests all faces. Higher bits locate the walls.
                (HALO << 1) | u32::from(self.mixed),
            ];
            let speed = [self.speed[0], self.speed[1], self.speed[2], self.speed[3]];
            let moving = self.speed[0] != 0.0 || self.speed[1] != 0.0;
            let stage_dt = if moving { coarse_dt } else { fine_dt };
            let geometry = [self.dx as f32, self.dy as f32, stage_dt as f32, 1.0];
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
        self.device.queue().write_buffer(
            &self.params_balance,
            u64::from(slot) * self.param_stride,
            &balance_params_bytes(
                [self.tiled_width, self.tiled_height, self.tiled_stride, slot],
                [self.tile[0], self.tile[1], HALO, self.bricks[0]],
                [
                    self.grid.width(),
                    self.grid.height(),
                    self.side[0],
                    self.side[1],
                ],
                [self.dx as f32, self.dy as f32, 0.0, 1.0],
            ),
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
        let groups_x = self.tiled_width.div_ceil(WORKGROUP);
        let groups_y = self.tiled_height.div_ceil(WORKGROUP);
        let mut encoder =
            match self.encoder.take() {
                Some(encoder) => encoder,
                None => self.device.wgpu_device().create_command_encoder(
                    &wgpu::CommandEncoderDescriptor {
                        label: Some("physis tiled transport batch encoder"),
                    },
                ),
            };

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("physis tiled transport gather state"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.gather_pipeline);
            pass.set_bind_group(0, &self.gather_groups[source], &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("physis tiled transport fine stage (first)"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.stage_pipeline);
            pass.set_bind_group(0, &self.stage_groups[source], &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("physis tiled transport gather fine first"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.gather_pipeline);
            pass.set_bind_group(0, &self.gather_groups[2], &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("physis tiled transport fine stage (second)"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.stage_pipeline);
            pass.set_bind_group(0, &self.stage2_groups[source], &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        }
        if let (Some(coarse_pipeline), Some(coarse_groups)) =
            (&self.coarse_pipeline, &self.coarse_groups)
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("physis tiled transport coarse update and combine"),
                timestamp_writes: None,
            });
            pass.set_pipeline(coarse_pipeline);
            pass.set_bind_group(0, &coarse_groups[source], &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("physis tiled transport boundary balance"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.balance_pipeline);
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

    fn flush(&mut self) -> Result<(), GpuError> {
        if self.batch_steps == 0 {
            return Ok(());
        }
        let steps = self.batch_steps;
        let bytes = u64::from(steps) * TOTALS_BYTES;
        let encoder = self.encoder.take().expect("encoder exists while batched");
        let totals = staging_buffer(self.device, "physis tiled transport totals batch", bytes);
        let mut encoder = encoder;
        encoder.copy_buffer_to_buffer(&self.totals, 0, &totals, 0, bytes);
        self.device.queue().submit(Some(encoder.finish()));
        self.pending.push(PendingBatch {
            steps,
            dt: self.batch_dt,
            totals,
        });
        self.batch_steps = 0;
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
    /// This submits any pending batch and waits for the device.
    pub fn read_f64(&mut self) -> Result<Vec<f64>, GpuError> {
        self.flush()?;
        let floats = read_back(
            self.device,
            &self.state[self.current],
            (self.tiled_len as u64) * 8,
        )
        .map_err(|error| GpuError::Readback(format!("state: {error}")))?;
        self.collect_pending()?;
        let mut out = vec![0.0_f64; self.grid.len()];
        for y in 0..self.grid.height() {
            for x in 0..self.grid.width() {
                let tx = (x / self.side[0]) * self.tile[0] + HALO + (x % self.side[0]);
                let ty = (y / self.side[1]) * self.tile[1] + HALO + (y % self.side[1]);
                let index = slot(tx, ty, self.tiled_stride);
                out[self.grid.index(x, y)] =
                    f64::from(floats[2 * index]) + f64::from(floats[2 * index + 1]);
            }
        }
        Ok(out)
    }
}

fn slot(tx: u32, ty: u32, stride: u32) -> usize {
    (ty as usize + 1) * stride as usize + (tx as usize + 1)
}

fn gather_params_bytes(dims: [u32; 4], tiles: [u32; 4], domain: [u32; 4]) -> [u8; 48] {
    let mut data = [0_u8; 48];
    for (slot, value) in dims.iter().enumerate() {
        data[slot * 4..slot * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    for (slot, value) in tiles.iter().enumerate() {
        data[16 + slot * 4..20 + slot * 4].copy_from_slice(&value.to_le_bytes());
    }
    for (slot, value) in domain.iter().enumerate() {
        data[32 + slot * 4..36 + slot * 4].copy_from_slice(&value.to_le_bytes());
    }
    data
}

fn balance_params_bytes(
    dims: [u32; 4],
    tiles: [u32; 4],
    domain: [u32; 4],
    geom: [f32; 4],
) -> [u8; 64] {
    let mut data = [0_u8; 64];
    for (slot, value) in dims.iter().enumerate() {
        data[slot * 4..slot * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    for (slot, value) in tiles.iter().enumerate() {
        data[16 + slot * 4..20 + slot * 4].copy_from_slice(&value.to_le_bytes());
    }
    for (slot, value) in domain.iter().enumerate() {
        data[32 + slot * 4..36 + slot * 4].copy_from_slice(&value.to_le_bytes());
    }
    for (slot, value) in geom.iter().enumerate() {
        data[48 + slot * 4..52 + slot * 4].copy_from_slice(&value.to_le_bytes());
    }
    data
}

#[cfg(test)]
mod tests {
    use super::{BALANCE_WGSL, GATHER_WGSL};
    use crate::float_float::WGSL as DS_WGSL;

    #[test]
    fn kernels_parse_and_validate() {
        for (label, source) in [
            ("gather", GATHER_WGSL.to_owned()),
            ("balance", format!("{DS_WGSL}\n{BALANCE_WGSL}")),
        ] {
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

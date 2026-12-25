//! Tiled double-single 3D transport on the device.
//!
//! [`DsTiledTransportSolver3D`] cuts a 3D domain into a rectangular brick
//! decomposition and runs the same flux-form advection–diffusion kernel as
//! [`DsTransportSolver3D`](crate::DsTransportSolver3D) over every brick at
//! once. Each brick owns a `tile_x x tile_y x tile_z` window whose real cells
//! sit [`HALO`] cells inside, so a brick's stencil never crosses into another
//! brick's storage. A device-side gather fills the halo cells from the real
//! cells of the brick that owns the corresponding global cell, clamping at the
//! domain edge so the result matches the dense kernel's Neumann walls.
//!
//! The halo is four cells wide because the second-order upwind reconstruction
//! reads two cells upstream and the stage kernel's workgroup tiles are
//! `8 x 8 x 4`; a four-cell halo keeps every brick's real cells aligned to a
//! workgroup boundary, so no workgroup ever straddles two bricks. Running the
//! dense 3D stage kernel over the packed layout therefore reproduces the dense
//! solver bit for bit while keeping the brick layout on the device.
//!
//! The add/update schedule is the dense one: before each stage the state's
//! halos are gathered, the stage kernel runs over the packed field, and a
//! tiled boundary-balance pass sums the six global walls onto the host ledger.
//! Nothing round-trips through the host between steps. Because the halo is a
//! fixed geometric exchange rather than an adaptive schedule, every brick
//! advances together; brick-level sleeping and multi-rate buckets stay on the
//! CPU path in `physis-discir::tiled3d`. Only Neumann walls are supported
//! (the conduction path's boundary condition).

use crate::device::{Device, GpuError};
use crate::grid3d::{Grid3D, WORKGROUP_X, WORKGROUP_Y, WORKGROUP_Z};
use crate::support::{map_buffer, read_back, storage_entry};
use crate::transport3d::{
    AdvectionScheme3D, LocalStep3D, MAX_BATCH, ModelBits, STAGE_PARAMS_BYTES, TOTALS_BYTES,
    TimeScheme3D, TransportBounds3D, TransportModel3D, bind, check_grid3d, interleave, make_layout,
    make_pipeline, pair_buffer, put_ds, put_u32, shader_module, stage_params_bytes, staging_buffer,
    uniform_entry, uniform_entry_dynamic,
};

const STAGE_WGSL: &str = include_str!("transport3d_stage.wgsl");
const GATHER_WGSL: &str = include_str!("transport3d_gather.wgsl");
const BALANCE_WGSL: &str = include_str!("transport3d_tiled_balance.wgsl");

/// Cells of padding on each side of a brick window.
///
/// The second-order upwind reconstruction reads two cells upstream, so two
/// halo layers would be enough numerically. Four layers keep every brick's
/// window aligned to the `8 x 8 x 4` stage workgroup, so a workgroup never
/// spans two bricks.
const HALO: u32 = 4;

/// Bytes of the gather kernel parameter block: four `vec4<u32>`s.
const GATHER_PARAMS_BYTES: u64 = 64;

/// Bytes of the tiled balance kernel parameter block.
const BALANCE_PARAMS_BYTES: u64 = 208;

/// One submitted batch whose boundary totals have not been read back yet.
struct PendingBatch {
    steps: u32,
    dt: f64,
    totals: wgpu::Buffer,
}

/// A GPU-resident double-single 3D transport solver over a brick decomposition.
pub struct DsTiledTransportSolver3D<'a> {
    device: &'a Device,
    grid: Grid3D,
    bricks: [u32; 3],
    side: [u32; 3],
    tile: [u32; 3],
    tiled_grid: Grid3D,
    dx: f64,
    dy: f64,
    dz: f64,
    velocity: [f64; 3],
    scheme: AdvectionScheme3D,
    time: TimeScheme3D,
    max_courant: f64,
    max_rate: f64,
    stage1_pipeline: wgpu::ComputePipeline,
    stage2_pipeline: wgpu::ComputePipeline,
    gather_pipeline: wgpu::ComputePipeline,
    balance_pipeline: wgpu::ComputePipeline,
    params_stage: wgpu::Buffer,
    params_balance: wgpu::Buffer,
    param_stride: u64,
    totals: wgpu::Buffer,
    state: [wgpu::Buffer; 3],
    stage1_groups: [wgpu::BindGroup; 3],
    stage2_groups: [wgpu::BindGroup; 3],
    euler_groups: [wgpu::BindGroup; 3],
    balance_groups: [wgpu::BindGroup; 3],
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

impl<'a> DsTiledTransportSolver3D<'a> {
    /// Compiles the kernels and allocates the tiled double-single planes.
    ///
    /// `bricks` counts the bricks along `x`, `y` and `z`; each brick's cell
    /// extent must be a multiple of the stage workgroup (`8`, `8`, `4`) and
    /// divide the grid exactly. Only Neumann walls are supported.
    pub fn new(
        device: &'a Device,
        grid: Grid3D,
        bricks: [u32; 3],
        model: TransportModel3D,
    ) -> Result<Self, GpuError> {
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
        if model.bounds != TransportBounds3D::neumann() {
            return Err(GpuError::InvalidConfig(
                "the tiled 3D transport solver supports Neumann walls only".to_owned(),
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

        if bricks[0] == 0 || bricks[1] == 0 || bricks[2] == 0 {
            return Err(GpuError::InvalidConfig(
                "a tiled transport needs at least one brick per axis".to_owned(),
            ));
        }
        let nx = grid.nx();
        let ny = grid.ny();
        let nz = grid.nz();
        if !nx.is_multiple_of(bricks[0])
            || !ny.is_multiple_of(bricks[1])
            || !nz.is_multiple_of(bricks[2])
        {
            return Err(GpuError::InvalidConfig(format!(
                "{}x{}x{} bricks do not tile a {nx}x{ny}x{nz} grid",
                bricks[0], bricks[1], bricks[2]
            )));
        }
        let side = [nx / bricks[0], ny / bricks[1], nz / bricks[2]];
        if !side[0].is_multiple_of(WORKGROUP_X)
            || !side[1].is_multiple_of(WORKGROUP_Y)
            || !side[2].is_multiple_of(WORKGROUP_Z)
        {
            return Err(GpuError::InvalidConfig(format!(
                "brick extents {}x{}x{} must be multiples of {WORKGROUP_X}x{WORKGROUP_Y}x{WORKGROUP_Z}",
                side[0], side[1], side[2]
            )));
        }

        let tile = [side[0] + 2 * HALO, side[1] + 2 * HALO, side[2] + 2 * HALO];
        let tiled_grid = Grid3D::new(
            bricks[0] * tile[0],
            bricks[1] * tile[1],
            bricks[2] * tile[2],
        )?;
        check_grid3d(device, tiled_grid, 12)?;

        let mut max_rate = 0.0_f64;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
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

        let (capacity_plane, conductivity_plane, inv_capacity_plane) = {
            let mut capacity = vec![0.0_f64; tiled_grid.len()];
            let mut conductivity = vec![0.0_f64; tiled_grid.len()];
            let mut inv_capacity = vec![0.0_f64; tiled_grid.len()];
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let (tx, ty, tz) = pack(x, y, z, side, tile);
                        let destination = tiled_grid.index(tx, ty, tz);
                        let source = grid.index(x, y, z);
                        let cap = model.capacity[source];
                        capacity[destination] = cap;
                        conductivity[destination] = cap * model.diffusivity[source];
                        inv_capacity[destination] = if cap > 0.0 { 1.0 / cap } else { 0.0 };
                    }
                }
            }
            (capacity, conductivity, inv_capacity)
        };

        let wgpu_device = device.wgpu_device();
        let stage_module =
            shader_module(wgpu_device, "physis tiled transport 3d stage", STAGE_WGSL);
        let gather_module =
            shader_module(wgpu_device, "physis tiled transport 3d gather", GATHER_WGSL);
        let balance_module = shader_module(
            wgpu_device,
            "physis tiled transport 3d balance",
            BALANCE_WGSL,
        );

        let stage_layout = make_layout(
            wgpu_device,
            "physis tiled transport 3d stage layout",
            &[
                uniform_entry(0, STAGE_PARAMS_BYTES),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
            ],
        );
        let gather_layout = make_layout(
            wgpu_device,
            "physis tiled transport 3d gather layout",
            &[
                uniform_entry(0, GATHER_PARAMS_BYTES),
                storage_entry(1, false),
            ],
        );
        let balance_layout = make_layout(
            wgpu_device,
            "physis tiled transport 3d balance layout",
            &[
                uniform_entry_dynamic(0, BALANCE_PARAMS_BYTES),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
            ],
        );

        let stage1_pipeline = make_pipeline(
            wgpu_device,
            "physis tiled transport 3d stage1 pipeline",
            &stage_module,
            &stage_layout,
            "stage1",
        );
        let stage2_pipeline = make_pipeline(
            wgpu_device,
            "physis tiled transport 3d stage2 pipeline",
            &stage_module,
            &stage_layout,
            "stage2",
        );
        let gather_pipeline = make_pipeline(
            wgpu_device,
            "physis tiled transport 3d gather pipeline",
            &gather_module,
            &gather_layout,
            "gather",
        );
        let balance_pipeline = make_pipeline(
            wgpu_device,
            "physis tiled transport 3d balance pipeline",
            &balance_module,
            &balance_layout,
            "balance",
        );

        let new_pair = |label: &str| pair_buffer(device, label, tiled_grid);
        let state = [
            new_pair("physis tiled transport 3d state A"),
            new_pair("physis tiled transport 3d state B"),
            new_pair("physis tiled transport 3d state C"),
        ];
        let capacity = new_pair("physis tiled transport 3d capacity");
        let conductivity = new_pair("physis tiled transport 3d conductivity");
        let inv_capacity = new_pair("physis tiled transport 3d inverse capacity");

        let write_pairs = |buffer: &wgpu::Buffer, values: &[f64]| {
            device.queue().write_buffer(buffer, 0, &interleave(values));
        };
        write_pairs(&capacity, &capacity_plane);
        write_pairs(&conductivity, &conductivity_plane);
        write_pairs(&inv_capacity, &inv_capacity_plane);

        let params_stage = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis tiled transport 3d stage params"),
            size: STAGE_PARAMS_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let model_bits = ModelBits {
            dx: model.dx,
            dy: model.dy,
            dz: model.dz,
            velocity: model.velocity,
            scheme: model.scheme,
            time: model.time,
            bounds: model.bounds,
        };
        device.queue().write_buffer(
            &params_stage,
            0,
            &stage_params_bytes(tiled_grid, &model_bits, 0.0),
        );

        let alignment = u64::from(
            wgpu_device
                .limits()
                .min_uniform_buffer_offset_alignment
                .max(BALANCE_PARAMS_BYTES as u32),
        );
        let param_stride = BALANCE_PARAMS_BYTES.div_ceil(alignment) * alignment;
        let params_balance = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis tiled transport 3d balance params"),
            size: u64::from(MAX_BATCH) * param_stride,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let totals = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis tiled transport 3d boundary totals"),
            size: u64::from(MAX_BATCH) * TOTALS_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let gather_params = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis tiled transport 3d gather params"),
            size: GATHER_PARAMS_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        device.queue().write_buffer(
            &gather_params,
            0,
            &gather_params_bytes(
                [tiled_grid.nx(), tiled_grid.ny(), tiled_grid.nz(), tile[0]],
                [tile[1], tile[2], side[0], side[1]],
                [side[2], HALO, nx, ny],
                [nz, 0, 0, 0],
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
        let stage_group =
            |state_buf: &wgpu::Buffer, half_buf: &wgpu::Buffer, out_buf: &wgpu::Buffer| {
                make_group(
                    "physis tiled transport 3d stage bind group",
                    &stage_layout,
                    &[
                        bind(0, &params_stage),
                        bind(1, state_buf),
                        bind(2, half_buf),
                        bind(3, &capacity),
                        bind(4, &conductivity),
                        bind(5, &inv_capacity),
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
        let balance_groups: [wgpu::BindGroup; 3] = std::array::from_fn(|cur| {
            make_group(
                "physis tiled transport 3d balance bind group",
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
                    bind(5, &totals),
                ],
            )
        });
        let gather_group = |label: &str, buffer: &wgpu::Buffer| {
            make_group(
                label,
                &gather_layout,
                &[bind(0, &gather_params), bind(1, buffer)],
            )
        };
        let gather_groups = [
            gather_group("physis tiled transport 3d gather A", &state[0]),
            gather_group("physis tiled transport 3d gather B", &state[1]),
            gather_group("physis tiled transport 3d gather C", &state[2]),
        ];

        // Fill the static coefficient halos once; the state halos are gathered
        // before each stage because the state changes every step.
        let groups = dispatch_groups(tiled_grid);
        let mut encoder = wgpu_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("physis tiled transport 3d coefficient gather"),
        });
        for (label, buffer) in [
            ("capacity", &capacity),
            ("conductivity", &conductivity),
            ("inv capacity", &inv_capacity),
        ] {
            let group = gather_group(&format!("physis tiled 3d gather {label}"), buffer);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("physis tiled transport 3d coefficient gather"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&gather_pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, groups.2);
        }
        device.queue().submit(Some(encoder.finish()));

        Ok(Self {
            device,
            grid,
            bricks,
            side,
            tile,
            tiled_grid,
            dx: model.dx,
            dy: model.dy,
            dz: model.dz,
            velocity: model.velocity,
            scheme: model.scheme,
            time: model.time,
            max_courant: model.max_courant,
            max_rate,
            stage1_pipeline,
            stage2_pipeline,
            gather_pipeline,
            balance_pipeline,
            params_stage,
            params_balance,
            param_stride,
            totals,
            state,
            stage1_groups,
            stage2_groups,
            euler_groups,
            balance_groups,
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
    pub fn grid(&self) -> Grid3D {
        self.grid
    }

    /// Bricks along `x`, `y` and `z`.
    #[must_use]
    pub fn bricks(&self) -> [u32; 3] {
        self.bricks
    }

    /// Real cells along one brick's `x`, `y` and `z` axes.
    #[must_use]
    pub fn brick_extents(&self) -> [u32; 3] {
        self.side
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

    /// Compute dispatches issued per local step: two halo gathers, the two
    /// Heun stages and the boundary balance (or one gather, one Euler stage and
    /// the balance).
    #[must_use]
    pub fn dispatches_per_step(&self) -> u32 {
        match self.time {
            TimeScheme3D::Heun => 5,
            TimeScheme3D::Euler => 3,
        }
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
        let mut plane = vec![0.0_f64; self.tiled_grid.len()];
        for z in 0..self.grid.nz() {
            for y in 0..self.grid.ny() {
                for x in 0..self.grid.nx() {
                    let (tx, ty, tz) = pack(x, y, z, self.side, self.tile);
                    plane[self.tiled_grid.index(tx, ty, tz)] = field[self.grid.index(x, y, z)];
                }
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

    /// Boundary amounts accumulated since the last [`Self::upload_state`], in
    /// joules (or scalar units) over the whole time integrated so far.
    #[must_use]
    pub fn boundary_totals(&self) -> (f64, f64) {
        (self.boundary_in, self.boundary_out)
    }

    /// Advances one step of at most `requested` seconds, clamped to
    /// [`Self::stable_dt`] exactly like the dense solver. The step is recorded
    /// into the current submission batch and returns without waiting for the
    /// device; [`Self::read_f64`] or a batch boundary flushes it.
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
            let model = ModelBits {
                dx: self.dx,
                dy: self.dy,
                dz: self.dz,
                velocity: self.velocity,
                scheme: self.scheme,
                time: self.time,
                bounds: TransportBounds3D::neumann(),
            };
            let bytes = stage_params_bytes(self.tiled_grid, &model, dt);
            self.device
                .queue()
                .write_buffer(&self.params_stage, 0, &bytes);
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
        self.current = match self.time {
            TimeScheme3D::Euler => (source + 1) % 3,
            TimeScheme3D::Heun => source,
        };
        self.batch_steps += 1;

        Ok(LocalStep3D { dt, max_courant })
    }

    fn record_step(&mut self, source: usize, slot: u32) -> Result<(), GpuError> {
        let (groups_x, groups_y, groups_z) = dispatch_groups(self.tiled_grid);
        let dynamic_offset = (u64::from(slot) * self.param_stride) as u32;
        let mut encoder =
            match self.encoder.take() {
                Some(encoder) => encoder,
                None => self.device.wgpu_device().create_command_encoder(
                    &wgpu::CommandEncoderDescriptor {
                        label: Some("physis tiled transport 3d batch encoder"),
                    },
                ),
            };

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("physis tiled transport 3d gather state"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.gather_pipeline);
            pass.set_bind_group(0, &self.gather_groups[source], &[]);
            pass.dispatch_workgroups(groups_x, groups_y, groups_z);
        }
        match self.time {
            TimeScheme3D::Euler => {
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("physis tiled transport 3d Euler stage"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.stage1_pipeline);
                    pass.set_bind_group(0, &self.euler_groups[source], &[]);
                    pass.dispatch_workgroups(groups_x, groups_y, groups_z);
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("physis tiled transport 3d balance"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.balance_pipeline);
                    pass.set_bind_group(0, &self.balance_groups[source], &[dynamic_offset]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
            }
            TimeScheme3D::Heun => {
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("physis tiled transport 3d Heun stage 1"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.stage1_pipeline);
                    pass.set_bind_group(0, &self.stage1_groups[source], &[]);
                    pass.dispatch_workgroups(groups_x, groups_y, groups_z);
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("physis tiled transport 3d gather predictor"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.gather_pipeline);
                    pass.set_bind_group(0, &self.gather_groups[(source + 1) % 3], &[]);
                    pass.dispatch_workgroups(groups_x, groups_y, groups_z);
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("physis tiled transport 3d balance"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.balance_pipeline);
                    pass.set_bind_group(0, &self.balance_groups[source], &[dynamic_offset]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("physis tiled transport 3d Heun stage 2"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.stage2_pipeline);
                    pass.set_bind_group(0, &self.stage2_groups[source], &[]);
                    pass.dispatch_workgroups(groups_x, groups_y, groups_z);
                }
            }
        }
        self.encoder = Some(encoder);
        Ok(())
    }

    fn balance_params_bytes(&self, slot: u32) -> [u8; BALANCE_PARAMS_BYTES as usize] {
        let mut data = [0_u8; BALANCE_PARAMS_BYTES as usize];
        put_u32(&mut data, 0, self.grid.nx());
        put_u32(&mut data, 4, self.grid.ny());
        put_u32(&mut data, 8, self.grid.nz());
        put_u32(&mut data, 12, slot);
        put_u32(&mut data, 16, self.tiled_grid.stride_x());
        put_u32(&mut data, 20, self.tiled_grid.stride_y());
        put_u32(&mut data, 24, self.scheme.code());
        put_u32(&mut data, 28, self.time.code());
        put_u32(&mut data, 32, self.tiled_grid.nx());
        put_u32(&mut data, 36, self.tiled_grid.ny());
        put_u32(&mut data, 40, self.tiled_grid.nz());
        put_u32(&mut data, 44, self.tile[0]);
        put_u32(&mut data, 48, self.tile[1]);
        put_u32(&mut data, 52, self.tile[2]);
        put_u32(&mut data, 56, self.side[0]);
        put_u32(&mut data, 60, self.side[1]);
        put_u32(&mut data, 64, self.side[2]);
        put_u32(&mut data, 68, HALO);
        put_u32(&mut data, 72, self.bricks[0]);
        put_u32(&mut data, 76, self.bricks[1]);
        put_u32(&mut data, 80, self.bricks[2]);
        put_ds(&mut data, 96, 1.0 / self.dx);
        put_ds(&mut data, 104, 1.0 / self.dy);
        put_ds(&mut data, 112, 1.0 / self.dz);
        put_ds(&mut data, 128, self.velocity[0]);
        put_ds(&mut data, 136, self.velocity[1]);
        put_ds(&mut data, 144, self.velocity[2]);
        put_ds(&mut data, 160, self.dy * self.dz);
        put_ds(&mut data, 168, self.dx * self.dz);
        put_ds(&mut data, 176, self.dx * self.dy);
        data[192..196].copy_from_slice(&1.0_f32.to_le_bytes());
        data
    }

    fn flush(&mut self) -> Result<(), GpuError> {
        if self.batch_steps == 0 {
            return Ok(());
        }
        let steps = self.batch_steps;
        let bytes = u64::from(steps) * TOTALS_BYTES;
        let mut encoder = self.encoder.take().expect("encoder exists while batched");
        let totals = staging_buffer(self.device, "physis tiled transport 3d totals batch", bytes);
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
            (self.tiled_grid.len() as u64) * 8,
        )
        .map_err(|error| GpuError::Readback(format!("state: {error}")))?;
        self.collect_pending()?;
        let mut out = vec![0.0_f64; self.grid.len()];
        for z in 0..self.grid.nz() {
            for y in 0..self.grid.ny() {
                for x in 0..self.grid.nx() {
                    let (tx, ty, tz) = pack(x, y, z, self.side, self.tile);
                    let index = self.tiled_grid.index(tx, ty, tz);
                    out[self.grid.index(x, y, z)] =
                        f64::from(floats[2 * index]) + f64::from(floats[2 * index + 1]);
                }
            }
        }
        Ok(out)
    }
}

fn pack(x: u32, y: u32, z: u32, side: [u32; 3], tile: [u32; 3]) -> (u32, u32, u32) {
    let tx = (x / side[0]) * tile[0] + HALO + (x % side[0]);
    let ty = (y / side[1]) * tile[1] + HALO + (y % side[1]);
    let tz = (z / side[2]) * tile[2] + HALO + (z % side[2]);
    (tx, ty, tz)
}

fn dispatch_groups(grid: Grid3D) -> (u32, u32, u32) {
    (
        grid.nx().div_ceil(WORKGROUP_X),
        grid.ny().div_ceil(WORKGROUP_Y),
        grid.nz().div_ceil(WORKGROUP_Z),
    )
}

fn gather_params_bytes(
    dims: [u32; 4],
    tiles: [u32; 4],
    domain: [u32; 4],
    extra: [u32; 4],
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
    for (slot, value) in extra.iter().enumerate() {
        data[48 + slot * 4..52 + slot * 4].copy_from_slice(&value.to_le_bytes());
    }
    data
}

#[cfg(test)]
mod tests {
    use super::{BALANCE_WGSL, GATHER_WGSL, STAGE_WGSL};
    use crate::float_float::WGSL as DS_WGSL;

    #[test]
    fn kernels_parse_and_validate() {
        for (label, body) in [
            ("stage", STAGE_WGSL),
            ("gather", GATHER_WGSL),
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
                Err(error) => {
                    panic!("{label} failed to parse: {}", error.emit_to_string(&source))
                }
            }
        }
    }
}

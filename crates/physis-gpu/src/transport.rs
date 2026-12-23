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
//! The host still owns the initial upload, the CFL control (which bucket each
//! cell belongs to is decided once, in `f64`, from the same formula as
//! `CflControl::local_cfl`), the census readbacks and the conservation
//! accumulation. See `docs/adr/0011-gpu-run.md`.

use crate::device::{Device, GpuError};
use crate::float_float::{Ds, WGSL as DS_WGSL};
use crate::stencil::Grid;
use crate::support::{check_grid, read_back, storage_entry};

const FLUX_WGSL: &str = include_str!("transport_flux.wgsl");
const UPDATE_WGSL: &str = include_str!("transport_update.wgsl");
const AVERAGE_WGSL: &str = include_str!("transport_average.wgsl");
const COMBINE_WGSL: &str = include_str!("transport_combine.wgsl");
const BALANCE_WGSL: &str = include_str!("transport_balance.wgsl");

/// Compute workgroup extent; must match `@workgroup_size` in the kernels.
const WORKGROUP: u32 = 8;

/// Bytes of the kernel parameter block: `dims`, `geom` and `speed` `vec4`s.
const PARAMS_BYTES: u64 = 48;

/// Bytes of the footprint-selection block read by the combine kernel.
const DIMS_BYTES: u64 = 16;

/// Bytes of the boundary totals: `(in, out)` as double-single pairs.
const TOTALS_BYTES: u64 = 16;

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

struct Pipelines {
    flux_x: wgpu::ComputePipeline,
    flux_y: wgpu::ComputePipeline,
    update: wgpu::ComputePipeline,
    average: wgpu::ComputePipeline,
    combine: wgpu::ComputePipeline,
    balance: wgpu::ComputePipeline,
}

struct Layouts {
    flux: wgpu::BindGroupLayout,
    update: wgpu::BindGroupLayout,
    average: wgpu::BindGroupLayout,
    combine: wgpu::BindGroupLayout,
    balance: wgpu::BindGroupLayout,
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
    pipelines: Pipelines,
    layouts: Layouts,
    params_flux: wgpu::Buffer,
    params_fine: wgpu::Buffer,
    params_coarse: wgpu::Buffer,
    params_combine: wgpu::Buffer,
    params_balance: wgpu::Buffer,
    state: [wgpu::Buffer; 2],
    fine_first: wgpu::Buffer,
    fine_second: wgpu::Buffer,
    coarse: wgpu::Buffer,
    flux_first_x: wgpu::Buffer,
    flux_first_y: wgpu::Buffer,
    flux_second_x: wgpu::Buffer,
    flux_second_y: wgpu::Buffer,
    capacity: wgpu::Buffer,
    conductivity: wgpu::Buffer,
    inv_capacity: wgpu::Buffer,
    mask: wgpu::Buffer,
    totals: wgpu::Buffer,
    current: usize,
    boundary_in: f64,
    boundary_out: f64,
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

        let wgpu_device = device.wgpu_device();
        let module = |label: &str, body: &str| {
            wgpu_device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(format!("{DS_WGSL}\n{body}").into()),
            })
        };
        let flux_module = module("physis transport flux kernel", FLUX_WGSL);
        let update_module = module("physis transport update kernel", UPDATE_WGSL);
        let average_module = module("physis transport average kernel", AVERAGE_WGSL);
        let combine_module = module("physis transport combine kernel", COMBINE_WGSL);
        let balance_module = module("physis transport balance kernel", BALANCE_WGSL);

        let make_layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            wgpu_device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let layouts = Layouts {
            flux: make_layout(
                "physis transport flux layout",
                &[
                    uniform_entry(0, PARAMS_BYTES),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, true),
                    storage_entry(4, false),
                ],
            ),
            update: make_layout(
                "physis transport update layout",
                &[
                    uniform_entry(0, PARAMS_BYTES),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, true),
                    storage_entry(4, true),
                    storage_entry(5, true),
                    storage_entry(6, false),
                ],
            ),
            average: make_layout(
                "physis transport average layout",
                &[
                    uniform_entry(0, PARAMS_BYTES),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, true),
                    storage_entry(4, true),
                    storage_entry(5, true),
                    storage_entry(6, true),
                    storage_entry(7, false),
                ],
            ),
            combine: make_layout(
                "physis transport combine layout",
                &[
                    uniform_entry(0, DIMS_BYTES),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, true),
                    storage_entry(4, false),
                ],
            ),
            balance: make_layout(
                "physis transport balance layout",
                &[
                    uniform_entry(0, PARAMS_BYTES),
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
            flux_x: make_pipeline(
                "physis transport flux x pipeline",
                &flux_module,
                &layouts.flux,
                "flux_x",
            ),
            flux_y: make_pipeline(
                "physis transport flux y pipeline",
                &flux_module,
                &layouts.flux,
                "flux_y",
            ),
            update: make_pipeline(
                "physis transport update pipeline",
                &update_module,
                &layouts.update,
                "update",
            ),
            average: make_pipeline(
                "physis transport average pipeline",
                &average_module,
                &layouts.average,
                "average_update",
            ),
            combine: make_pipeline(
                "physis transport combine pipeline",
                &combine_module,
                &layouts.combine,
                "combine",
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
        let coarse = new_pair("physis transport coarse");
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

        let totals = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis transport boundary totals"),
            size: TOTALS_BYTES,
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
        let params_flux = params_buffer(
            device,
            "physis transport flux params",
            dims,
            geometry,
            speed,
        );
        let params_fine = params_buffer(
            device,
            "physis transport fine params",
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
        let params_balance = params_buffer(
            device,
            "physis transport balance params",
            dims,
            geometry,
            speed,
        );
        let params_combine = dims_buffer(device, "physis transport combine params", dims);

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
            pipelines,
            layouts,
            params_flux,
            params_fine,
            params_coarse,
            params_combine,
            params_balance,
            state,
            fine_first,
            fine_second,
            coarse,
            flux_first_x,
            flux_first_y,
            flux_second_x,
            flux_second_y,
            capacity,
            conductivity,
            inv_capacity,
            mask: mask_buffer,
            totals,
            current: 0,
            boundary_in: 0.0,
            boundary_out: 0.0,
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

    /// Boundary amounts accumulated since the last [`Self::upload_state`], in
    /// joules (or scalar units) over the whole time integrated so far.
    #[must_use]
    pub fn boundary_totals(&self) -> (f64, f64) {
        (self.boundary_in, self.boundary_out)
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
        let bytes = interleave(field);
        for buffer in &self.state {
            self.device.queue().write_buffer(buffer, 0, &bytes);
        }
        self.current = 0;
        self.boundary_in = 0.0;
        self.boundary_out = 0.0;
        Ok(())
    }

    /// Advances one two-level local step of at most `requested` seconds.
    ///
    /// The coarse step is clamped to [`Self::stable_dt`], exactly like
    /// `CflControl::clamp_dt` on the CPU path.
    pub fn step(&mut self, requested: f64) -> Result<LocalStep, GpuError> {
        if !(requested.is_finite() && requested > 0.0) {
            return Err(GpuError::InvalidConfig(
                "requested time step must be positive and finite".to_owned(),
            ));
        }
        let coarse_dt = requested.min(self.stable_dt());
        let fine_dt = 0.5 * coarse_dt;
        let max_courant = coarse_dt * self.max_rate;

        let dims = [self.grid.width(), self.grid.height(), self.grid.stride(), 0];
        let geometry = [self.dx as f32, self.dy as f32, 0.0, 1.0];
        let speed = [
            self.velocity[0] as f32,
            self.velocity[1] as f32,
            (1.0 / self.dx) as f32,
            (1.0 / self.dy) as f32,
        ];
        self.device.queue().write_buffer(
            &self.params_fine,
            0,
            &params_bytes(
                [dims[0], dims[1], dims[2], 1],
                [geometry[0], geometry[1], fine_dt as f32, 1.0],
                speed,
            ),
        );
        self.device.queue().write_buffer(
            &self.params_coarse,
            0,
            &params_bytes(
                [dims[0], dims[1], dims[2], 0],
                [geometry[0], geometry[1], coarse_dt as f32, 1.0],
                speed,
            ),
        );

        let source = self.current;
        let target = 1 - self.current;

        let bind_flux = |source: &wgpu::Buffer, target: &wgpu::Buffer| {
            self.device
                .wgpu_device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("physis transport flux bind group"),
                    layout: &self.layouts.flux,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.params_flux.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: source.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.capacity.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self.conductivity.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: target.as_entire_binding(),
                        },
                    ],
                })
        };
        let bind_update = |params: &wgpu::Buffer,
                           source: &wgpu::Buffer,
                           flux_x: &wgpu::Buffer,
                           flux_y: &wgpu::Buffer,
                           target: &wgpu::Buffer| {
            self.device
                .wgpu_device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("physis transport update bind group"),
                    layout: &self.layouts.update,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: source.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: flux_x.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: flux_y.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: self.inv_capacity.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: self.mask.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: target.as_entire_binding(),
                        },
                    ],
                })
        };

        let groups_x = (self.grid.width() + 1).div_ceil(WORKGROUP);
        let groups_y = (self.grid.height() + 1).div_ceil(WORKGROUP);
        let interior_x = self.grid.width().div_ceil(WORKGROUP);
        let interior_y = self.grid.height().div_ceil(WORKGROUP);

        let mut encoder =
            self.device
                .wgpu_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("physis transport encoder"),
                });
        let mut dispatch = |pipeline: &wgpu::ComputePipeline,
                            bind_group: &wgpu::BindGroup,
                            groups: (u32, u32),
                            label: &str| {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
        };

        let first_x_group = bind_flux(&self.state[source], &self.flux_first_x);
        let first_y_group = bind_flux(&self.state[source], &self.flux_first_y);
        dispatch(
            &self.pipelines.flux_x,
            &first_x_group,
            (groups_x, self.grid.height().div_ceil(WORKGROUP)),
            "physis transport flux x (first)",
        );
        dispatch(
            &self.pipelines.flux_y,
            &first_y_group,
            (interior_x, groups_y),
            "physis transport flux y (first)",
        );
        let first_update = bind_update(
            &self.params_fine,
            &self.state[source],
            &self.flux_first_x,
            &self.flux_first_y,
            &self.fine_first,
        );
        dispatch(
            &self.pipelines.update,
            &first_update,
            (interior_x, interior_y),
            "physis transport fine update (first)",
        );

        let second_x_group = bind_flux(&self.fine_first, &self.flux_second_x);
        let second_y_group = bind_flux(&self.fine_first, &self.flux_second_y);
        dispatch(
            &self.pipelines.flux_x,
            &second_x_group,
            (groups_x, self.grid.height().div_ceil(WORKGROUP)),
            "physis transport flux x (second)",
        );
        dispatch(
            &self.pipelines.flux_y,
            &second_y_group,
            (interior_x, groups_y),
            "physis transport flux y (second)",
        );
        let second_update = bind_update(
            &self.params_fine,
            &self.fine_first,
            &self.flux_second_x,
            &self.flux_second_y,
            &self.fine_second,
        );
        dispatch(
            &self.pipelines.update,
            &second_update,
            (interior_x, interior_y),
            "physis transport fine update (second)",
        );

        let average_group =
            self.device
                .wgpu_device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("physis transport average bind group"),
                    layout: &self.layouts.average,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.params_coarse.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.state[source].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.flux_first_x.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self.flux_first_y.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: self.flux_second_x.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: self.flux_second_y.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: self.inv_capacity.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: self.coarse.as_entire_binding(),
                        },
                    ],
                });
        dispatch(
            &self.pipelines.average,
            &average_group,
            (interior_x, interior_y),
            "physis transport coarse update",
        );

        let combine_group =
            self.device
                .wgpu_device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("physis transport combine bind group"),
                    layout: &self.layouts.combine,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.params_combine.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.mask.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.fine_second.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self.coarse.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: self.state[target].as_entire_binding(),
                        },
                    ],
                });
        dispatch(
            &self.pipelines.combine,
            &combine_group,
            (interior_x, interior_y),
            "physis transport combine",
        );

        let balance_group =
            self.device
                .wgpu_device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("physis transport balance bind group"),
                    layout: &self.layouts.balance,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.params_balance.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.flux_first_x.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.flux_first_y.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self.flux_second_x.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: self.flux_second_y.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: self.totals.as_entire_binding(),
                        },
                    ],
                });
        dispatch(
            &self.pipelines.balance,
            &balance_group,
            (1, 1),
            "physis transport balance",
        );

        self.device.queue().submit(Some(encoder.finish()));
        self.device.wait()?;

        let floats = read_back(self.device, &self.totals, TOTALS_BYTES)?;
        self.boundary_in += (f64::from(floats[0]) + f64::from(floats[1])) * coarse_dt;
        self.boundary_out += (f64::from(floats[2]) + f64::from(floats[3])) * coarse_dt;
        self.current = target;

        Ok(LocalStep {
            coarse_dt,
            fine_dt,
            max_courant,
            fine_cells: self.fine_cells,
            coarse_cells: self.coarse_cells,
        })
    }

    /// Copies the current state back, recombining each pair into an `f64`.
    pub fn read_f64(&self) -> Result<Vec<f64>, GpuError> {
        let floats = read_back(
            self.device,
            &self.state[self.current],
            (self.grid.len() as u64) * 8,
        )?;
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

fn dims_buffer(device: &Device, label: &str, dims: [u32; 4]) -> wgpu::Buffer {
    let buffer = device.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: DIMS_BYTES,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut data = [0_u8; DIMS_BYTES as usize];
    for (slot, value) in dims.iter().enumerate() {
        data[slot * 4..slot * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    device.queue().write_buffer(&buffer, 0, &data);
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

#[cfg(test)]
mod tests {
    use super::{AVERAGE_WGSL, BALANCE_WGSL, COMBINE_WGSL, FLUX_WGSL, UPDATE_WGSL};
    use crate::float_float::WGSL as DS_WGSL;

    #[test]
    fn kernels_parse_and_validate() {
        for (label, body) in [
            ("flux", FLUX_WGSL),
            ("update", UPDATE_WGSL),
            ("average", AVERAGE_WGSL),
            ("combine", COMBINE_WGSL),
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

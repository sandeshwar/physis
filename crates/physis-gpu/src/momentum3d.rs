//! Three-dimensional momentum prediction on the device.
//!
//! The first half of the 3D coupled flow step — advection, explicit viscosity,
//! Boussinesq buoyancy and Brinkman penalization on the staggered MAC velocity
//! — carried in double-single on the GPU. It mirrors
//! [`IncompressibleFlow3D::predict_velocity`] (the host reference in
//! `physis-discir`), including the TVD-limited second-order-upwind advection,
//! the no-slip wall ghosts, the body-face mask for buoyancy and the penalty
//! relaxation toward the rigid-body velocity field.
//!
//! [`IncompressibleFlow3D::predict_velocity`]:
//!     https://docs.rs/physis-discir

use crate::device::{Device, GpuError};
use crate::float_float::{Ds, shader_source};
use crate::grid3d::Grid3D;
use crate::momentum::MomentumBc;
use crate::support::{map_buffer, storage_entry};

const MOMENTUM3D_WGSL: &str = include_str!("momentum3d.wgsl");

/// Compute workgroup extent; must match `@workgroup_size` in the kernels.
const WORKGROUP: u32 = 64;

/// Bytes of the kernel parameter block.
const PARAMS_BYTES: u64 = 384;

/// Upper bound on workgroups per dispatch; larger grids use a grid-stride loop.
const MAX_GROUPS: u32 = 4096;

/// Boundary conditions on the six sides of the momentum domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MomentumBounds3D {
    /// Low `x` side.
    pub left: MomentumBc,
    /// High `x` side.
    pub right: MomentumBc,
    /// Low `y` side.
    pub bottom: MomentumBc,
    /// High `y` side.
    pub top: MomentumBc,
    /// Low `z` side.
    pub back: MomentumBc,
    /// High `z` side.
    pub front: MomentumBc,
}

impl MomentumBounds3D {
    /// No-slip walls on every side.
    #[must_use]
    pub fn no_slip() -> Self {
        Self {
            left: MomentumBc::NoSlip,
            right: MomentumBc::NoSlip,
            bottom: MomentumBc::NoSlip,
            top: MomentumBc::NoSlip,
            back: MomentumBc::NoSlip,
            front: MomentumBc::NoSlip,
        }
    }

    /// Periodic in every direction.
    #[must_use]
    pub fn periodic() -> Self {
        Self {
            left: MomentumBc::Periodic,
            right: MomentumBc::Periodic,
            bottom: MomentumBc::Periodic,
            top: MomentumBc::Periodic,
            back: MomentumBc::Periodic,
            front: MomentumBc::Periodic,
        }
    }

    /// Periodic streamwise `x` and span `z`, no-slip channel walls in `y`.
    #[must_use]
    pub fn channel() -> Self {
        Self {
            left: MomentumBc::Periodic,
            right: MomentumBc::Periodic,
            bottom: MomentumBc::NoSlip,
            top: MomentumBc::NoSlip,
            back: MomentumBc::Periodic,
            front: MomentumBc::Periodic,
        }
    }
}

impl Default for MomentumBounds3D {
    fn default() -> Self {
        Self::no_slip()
    }
}

/// Momentum advection reconstruction for the 3D predictor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MomentumAdvection3D {
    /// First-order upwind.
    Upwind,
    /// Unlimited second-order upwind.
    SecondOrderUpwind,
    /// TVD-limited second-order upwind (the coupled flow default).
    LimitedSecondOrderUpwind,
}

impl MomentumAdvection3D {
    fn code(self) -> u32 {
        match self {
            Self::Upwind => 0,
            Self::SecondOrderUpwind => 1,
            Self::LimitedSecondOrderUpwind => 2,
        }
    }
}

/// Boussinesq buoyancy parameters in three dimensions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MomentumBuoyancy3D {
    /// Gravitational acceleration in m/s².
    pub gravity: [f64; 3],
    /// Volumetric thermal expansion coefficient in 1/K.
    pub beta: f64,
    /// Reference temperature in K.
    pub t_ref: f64,
}

/// Brinkman penalization parameters for an immersed 3D body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MomentumBrinkman3D {
    /// Penalty time `η` in seconds.
    pub penalty_time: f64,
    /// Velocity the penalty enforces at the body centre, in m/s.
    pub solid_velocity: [f64; 3],
    /// Angular velocity about [`Self::solid_pivot`] in rad/s.
    pub solid_angular_velocity: [f64; 3],
    /// Pivot of the body rotation, in metres.
    pub solid_pivot: [f64; 3],
    /// Penalization passes per step.
    pub passes: usize,
}

/// Configuration of one 3D momentum prediction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MomentumConfig3D {
    /// Cell width in metres.
    pub dx: f64,
    /// Cell height in metres.
    pub dy: f64,
    /// Cell depth in metres.
    pub dz: f64,
    /// Domain origin in metres.
    pub origin: [f64; 3],
    /// Kinematic viscosity `ν` in m²/s.
    pub kinematic_viscosity: f64,
    /// Reference density in kg/m³ (used by the Brinkman drag diagnostic).
    pub density: f64,
    /// Uniform body acceleration in m/s².
    pub body_force: [f64; 3],
    /// Optional Boussinesq coupling.
    pub buoyancy: Option<MomentumBuoyancy3D>,
    /// Optional immersed no-slip penalization.
    pub brinkman: Option<MomentumBrinkman3D>,
    /// Boundary conditions.
    pub bounds: MomentumBounds3D,
    /// Tangential velocity of the `z = z_max` lid in m/s.
    pub lid_velocity: [f64; 3],
    /// Normal inflow speed at an [`MomentumBc::Inflow`] side, in m/s.
    pub inflow_velocity: f64,
    /// Momentum advection reconstruction.
    pub advection: MomentumAdvection3D,
}

impl MomentumConfig3D {
    /// Defaults for a cell size: no body forcing, unit density, no-slip walls.
    #[must_use]
    pub fn new(dx: f64, dy: f64, dz: f64) -> Self {
        Self {
            dx,
            dy,
            dz,
            origin: [0.0, 0.0, 0.0],
            kinematic_viscosity: 0.0,
            density: 1.0,
            body_force: [0.0, 0.0, 0.0],
            buoyancy: None,
            brinkman: None,
            bounds: MomentumBounds3D::no_slip(),
            lid_velocity: [0.0, 0.0, 0.0],
            inflow_velocity: 0.0,
            advection: MomentumAdvection3D::LimitedSecondOrderUpwind,
        }
    }

    /// Sets the kinematic viscosity.
    #[must_use]
    pub fn with_viscosity(mut self, kinematic_viscosity: f64) -> Self {
        self.kinematic_viscosity = kinematic_viscosity;
        self
    }

    /// Sets the reference density.
    #[must_use]
    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// Sets the domain origin.
    #[must_use]
    pub fn with_origin(mut self, origin: [f64; 3]) -> Self {
        self.origin = origin;
        self
    }

    /// Sets a uniform body acceleration.
    #[must_use]
    pub fn with_body_force(mut self, body_force: [f64; 3]) -> Self {
        self.body_force = body_force;
        self
    }

    /// Enables Boussinesq buoyancy.
    #[must_use]
    pub fn with_buoyancy(mut self, buoyancy: MomentumBuoyancy3D) -> Self {
        self.buoyancy = Some(buoyancy);
        self
    }

    /// Enables Brinkman penalization.
    #[must_use]
    pub fn with_brinkman(mut self, brinkman: MomentumBrinkman3D) -> Self {
        self.brinkman = Some(brinkman);
        self
    }

    /// Sets the boundary conditions.
    #[must_use]
    pub fn with_bounds(mut self, bounds: MomentumBounds3D) -> Self {
        self.bounds = bounds;
        self
    }

    /// Sets the tangential velocity of the `z = z_max` lid.
    #[must_use]
    pub fn with_lid_velocity(mut self, lid_velocity: [f64; 3]) -> Self {
        self.lid_velocity = lid_velocity;
        self
    }

    /// Sets the normal inflow speed.
    #[must_use]
    pub fn with_inflow(mut self, inflow_velocity: f64) -> Self {
        self.inflow_velocity = inflow_velocity;
        self
    }

    /// Sets the momentum advection reconstruction.
    #[must_use]
    pub fn with_advection(mut self, advection: MomentumAdvection3D) -> Self {
        self.advection = advection;
        self
    }
}

/// Result of one 3D device momentum prediction.
#[derive(Clone, Debug)]
pub struct MomentumOutcome3D {
    /// Predicted `x`-face velocity, flat `i + (nx + 1) * (j + ny * k)`.
    pub velocity_x: Vec<f64>,
    /// Predicted `y`-face velocity, flat `i + nx * (j + (ny + 1) * k)`.
    pub velocity_y: Vec<f64>,
    /// Predicted `z`-face velocity, flat `i + nx * (j + ny * k)`.
    pub velocity_z: Vec<f64>,
    /// Momentum the Brinkman penalty removed from the fluid, kg·m/s.
    pub drag: [f64; 3],
    /// Torque impulse the penalty delivered, kg·m²/s.
    pub penalty_torque: [f64; 3],
}

struct Momentum3DBuffers {
    params: wgpu::Buffer,
    u_in: wgpu::Buffer,
    v_in: wgpu::Buffer,
    w_in: wgpu::Buffer,
    temperature: wgpu::Buffer,
    body: wgpu::Buffer,
    uc: wgpu::Buffer,
    vc: wgpu::Buffer,
    wc: wgpu::Buffer,
    flux_x: wgpu::Buffer,
    flux_y: wgpu::Buffer,
    flux_z: wgpu::Buffer,
    adv_u: wgpu::Buffer,
    adv_v: wgpu::Buffer,
    adv_w: wgpu::Buffer,
    u_pred: wgpu::Buffer,
    v_pred: wgpu::Buffer,
    w_pred: wgpu::Buffer,
    partials: wgpu::Buffer,
    diag: wgpu::Buffer,
    staging: wgpu::Buffer,
}

struct Momentum3DPipelines {
    cell_velocity: wgpu::ComputePipeline,
    face_flux: wgpu::ComputePipeline,
    adv_cell: wgpu::ComputePipeline,
    predict: wgpu::ComputePipeline,
    penalize: wgpu::ComputePipeline,
    penalty_finalize: wgpu::ComputePipeline,
    enforce: wgpu::ComputePipeline,
}

/// A device momentum predictor over a staggered 3D MAC grid.
pub struct MomentumPredictor3D<'a> {
    device: &'a Device,
    nx: u32,
    ny: u32,
    nz: u32,
    groups: u32,
    buffers: Momentum3DBuffers,
    pipelines: Momentum3DPipelines,
    bind_group: wgpu::BindGroup,
}

impl<'a> MomentumPredictor3D<'a> {
    /// Builds the device predictor for `grid`.
    ///
    /// The config is written on every [`Self::predict`] call, so the same
    /// predictor can follow a moving body and a changing solid velocity.
    ///
    /// # Errors
    ///
    /// Rejects an invalid config, an unsupported outlet boundary or a grid too
    /// large for the adapter's limits.
    // All 3D momentum entry points share the same bind group layout.
    const STORAGE_BUFFERS: u32 = 19;

    /// Checks the storage buffer binding limit before compiling the 3D momentum predictor.
    pub fn check_limits(device: &Device) -> Result<(), GpuError> {
        let available = device
            .wgpu_device()
            .limits()
            .max_storage_buffers_per_shader_stage;
        Self::check_storage_buffers(available)
    }

    fn check_storage_buffers(available: u32) -> Result<(), GpuError> {
        crate::support::check_storage_buffers("3D momentum", Self::STORAGE_BUFFERS, available)
    }

    pub fn new(
        device: &'a Device,
        grid: Grid3D,
        config: &MomentumConfig3D,
    ) -> Result<Self, GpuError> {
        validate_config(config)?;
        Self::check_limits(device)?;
        if grid.nx() < 2 || grid.ny() < 2 || grid.nz() < 2 {
            return Err(GpuError::InvalidConfig(
                "3D momentum prediction needs at least a 2x2x2 grid".to_owned(),
            ));
        }
        let nx = grid.nx();
        let ny = grid.ny();
        let nz = grid.nz();
        let cells = u64::from(nx) * u64::from(ny) * u64::from(nz);
        let faces_x = u64::from(nx + 1) * u64::from(ny) * u64::from(nz);
        let faces_y = u64::from(nx) * u64::from(ny + 1) * u64::from(nz);
        let faces_z = u64::from(nx) * u64::from(ny) * u64::from(nz + 1);
        let total_faces = faces_x + faces_y + faces_z;

        let limit = device.limits();
        let max_groups = limit
            .max_compute_workgroups_per_dimension
            .clamp(1, MAX_GROUPS);
        let needed = (cells.max(total_faces)).div_ceil(u64::from(WORKGROUP));
        let groups = u32::try_from(needed.min(u64::from(max_groups)).max(1))
            .map_err(|_| GpuError::LimitExceeded("grid needs too many workgroups".to_owned()))?;

        let wgpu_device = device.wgpu_device();
        let bytes_of = |elements: u64, stride: u64| -> Result<u64, GpuError> {
            elements
                .checked_mul(stride)
                .ok_or_else(|| GpuError::LimitExceeded("3D momentum buffers overflow".to_owned()))
        };
        let u_bytes = bytes_of(faces_x, 8)?;
        let v_bytes = bytes_of(faces_y, 8)?;
        let w_bytes = bytes_of(faces_z, 8)?;
        let cell_bytes = bytes_of(cells, 8)?;
        let body_bytes = bytes_of(cells, 4)?;
        let flux_x_bytes = bytes_of(faces_x * 3, 8)?;
        let flux_y_bytes = bytes_of(faces_y * 3, 8)?;
        let flux_z_bytes = bytes_of(faces_z * 3, 8)?;
        let partials_bytes = bytes_of(u64::from(groups) * 6, 8)?;
        let staging_bytes = (u_bytes + v_bytes + w_bytes)
            .checked_add(48)
            .ok_or_else(|| GpuError::LimitExceeded("3D momentum readback overflows".to_owned()))?;
        for (label, size) in [
            ("fields", cell_bytes),
            ("staggered u", u_bytes),
            ("staggered v", v_bytes),
            ("staggered w", w_bytes),
            ("flux x", flux_x_bytes),
            ("flux y", flux_y_bytes),
            ("flux z", flux_z_bytes),
            ("partials", partials_bytes),
            ("momentum readback", staging_bytes),
        ] {
            if size > limit.max_storage_buffer_binding_size || size > limit.max_buffer_size {
                return Err(GpuError::LimitExceeded(format!(
                    "3D momentum {label} needs {size} bytes, above the adapter limit"
                )));
            }
        }

        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let field = |label: &str, size: u64| {
            wgpu_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: storage,
                mapped_at_creation: false,
            })
        };
        let params = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis 3D momentum params"),
            size: PARAMS_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let buffers = Momentum3DBuffers {
            params,
            u_in: field("physis 3D momentum u_in", u_bytes),
            v_in: field("physis 3D momentum v_in", v_bytes),
            w_in: field("physis 3D momentum w_in", w_bytes),
            temperature: field("physis 3D momentum temperature", cell_bytes),
            body: field("physis 3D momentum body", body_bytes),
            uc: field("physis 3D momentum uc", cell_bytes),
            vc: field("physis 3D momentum vc", cell_bytes),
            wc: field("physis 3D momentum wc", cell_bytes),
            flux_x: field("physis 3D momentum flux_x", flux_x_bytes),
            flux_y: field("physis 3D momentum flux_y", flux_y_bytes),
            flux_z: field("physis 3D momentum flux_z", flux_z_bytes),
            adv_u: field("physis 3D momentum adv_u", cell_bytes),
            adv_v: field("physis 3D momentum adv_v", cell_bytes),
            adv_w: field("physis 3D momentum adv_w", cell_bytes),
            u_pred: field("physis 3D momentum u_pred", u_bytes),
            v_pred: field("physis 3D momentum v_pred", v_bytes),
            w_pred: field("physis 3D momentum w_pred", w_bytes),
            partials: field("physis 3D momentum partials", partials_bytes),
            diag: field("physis 3D momentum diag", 48),
            staging: wgpu_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("physis 3D momentum readback"),
                size: staging_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        };

        let layout_entries = momentum3d_layout_entries();
        let layout = wgpu_device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("physis 3D momentum layout"),
            entries: &layout_entries,
        });
        let pipeline_layout = wgpu_device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("physis 3D momentum pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = wgpu_device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("physis 3D momentum kernels"),
            source: shader_source(wgpu_device, MOMENTUM3D_WGSL),
        });
        let pipeline = |entry: &str| {
            wgpu_device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipelines = Momentum3DPipelines {
            cell_velocity: pipeline("cell_velocity"),
            face_flux: pipeline("face_flux"),
            adv_cell: pipeline("adv_cell_kernel"),
            predict: pipeline("predict"),
            penalize: pipeline("penalize"),
            penalty_finalize: pipeline("penalty_finalize"),
            enforce: pipeline("enforce"),
        };

        let bind_group = wgpu_device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("physis 3D momentum bind group"),
            layout: &layout,
            entries: &[
                bind(0, &buffers.params),
                bind(1, &buffers.u_in),
                bind(2, &buffers.v_in),
                bind(3, &buffers.w_in),
                bind(4, &buffers.temperature),
                bind(5, &buffers.body),
                bind(6, &buffers.uc),
                bind(7, &buffers.vc),
                bind(8, &buffers.wc),
                bind(9, &buffers.flux_x),
                bind(10, &buffers.flux_y),
                bind(11, &buffers.flux_z),
                bind(12, &buffers.adv_u),
                bind(13, &buffers.adv_v),
                bind(14, &buffers.adv_w),
                bind(15, &buffers.u_pred),
                bind(16, &buffers.v_pred),
                bind(17, &buffers.w_pred),
                bind(18, &buffers.partials),
                bind(19, &buffers.diag),
            ],
        });

        Ok(Self {
            device,
            nx,
            ny,
            nz,
            groups,
            buffers,
            pipelines,
            bind_group,
        })
    }

    /// Width in cells.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.nx
    }

    /// Height in cells.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.ny
    }

    /// Depth in cells.
    #[must_use]
    pub fn depth(&self) -> u32 {
        self.nz
    }

    /// Predicts the staggered face velocity for one step of length `dt`.
    ///
    /// `velocity_x`, `velocity_y` and `velocity_z` use the usual 3D MAC
    /// layouts. `temperature` is required when buoyancy is configured; `body`
    /// is the cell mask of the immersed body (required for Brinkman
    /// penalization). `dt` must already be clamped to the stability limit, as
    /// `IncompressibleFlow3D::predict_velocity` clamps it.
    ///
    /// # Errors
    ///
    /// Rejects an invalid step, arrays of the wrong shape, a missing
    /// temperature for buoyancy, or a device readback failure.
    #[allow(clippy::too_many_arguments)]
    pub fn predict(
        &mut self,
        config: &MomentumConfig3D,
        dt: f64,
        velocity_x: &[f64],
        velocity_y: &[f64],
        velocity_z: &[f64],
        temperature: Option<&[f64]>,
        body: Option<&[bool]>,
    ) -> Result<MomentumOutcome3D, GpuError> {
        validate_config(config)?;
        if !(dt.is_finite() && dt > 0.0) {
            return Err(GpuError::InvalidConfig(
                "time step must be positive and finite".to_owned(),
            ));
        }
        if config.buoyancy.is_some() && temperature.is_none() {
            return Err(GpuError::InvalidConfig(
                "buoyancy is enabled but no temperature was supplied".to_owned(),
            ));
        }
        let nx = self.nx as usize;
        let ny = self.ny as usize;
        let nz = self.nz as usize;
        let cells = nx * ny * nz;
        let faces_x = (nx + 1) * ny * nz;
        let faces_y = nx * (ny + 1) * nz;
        let faces_z = nx * ny * (nz + 1);
        if velocity_x.len() != faces_x || velocity_y.len() != faces_y || velocity_z.len() != faces_z
        {
            return Err(GpuError::InvalidConfig(format!(
                "staggered velocity needs {faces_x} x, {faces_y} y and {faces_z} z faces, got {} / {} / {}",
                velocity_x.len(),
                velocity_y.len(),
                velocity_z.len()
            )));
        }
        if let Some(temperature) = temperature
            && temperature.len() != cells
        {
            return Err(GpuError::InvalidConfig(format!(
                "temperature needs {cells} cell values, got {}",
                temperature.len()
            )));
        }
        if let Some(body) = body
            && body.len() != cells
        {
            return Err(GpuError::InvalidConfig(format!(
                "body mask needs {cells} cells, got {}",
                body.len()
            )));
        }

        let has_body = body.is_some();
        let penalize = has_body && config.brinkman.is_some();
        self.write_params(config, dt, has_body);
        let queue = self.device.queue();
        queue.write_buffer(&self.buffers.u_in, 0, &interleave(velocity_x));
        queue.write_buffer(&self.buffers.v_in, 0, &interleave(velocity_y));
        queue.write_buffer(&self.buffers.w_in, 0, &interleave(velocity_z));
        if let Some(temperature) = temperature {
            queue.write_buffer(&self.buffers.temperature, 0, &interleave(temperature));
        }
        if let Some(body) = body {
            queue.write_buffer(&self.buffers.body, 0, &body_bytes(body));
        }

        let mut encoder =
            self.device
                .wgpu_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("physis 3D momentum encoder"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("physis 3D momentum passes"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.bind_group, &[]);
            let mut dispatch = |pipeline: &wgpu::ComputePipeline, groups: u32| {
                pass.set_pipeline(pipeline);
                pass.dispatch_workgroups(groups, 1, 1);
            };
            dispatch(&self.pipelines.cell_velocity, self.groups);
            dispatch(&self.pipelines.face_flux, self.groups);
            dispatch(&self.pipelines.adv_cell, self.groups);
            dispatch(&self.pipelines.predict, self.groups);
            if penalize {
                dispatch(&self.pipelines.penalize, self.groups);
                dispatch(&self.pipelines.penalty_finalize, 1);
            }
            dispatch(&self.pipelines.enforce, self.groups);
        }

        let u_bytes = (faces_x as u64) * 8;
        let v_bytes = (faces_y as u64) * 8;
        let w_bytes = (faces_z as u64) * 8;
        encoder.copy_buffer_to_buffer(&self.buffers.u_pred, 0, &self.buffers.staging, 0, u_bytes);
        encoder.copy_buffer_to_buffer(
            &self.buffers.v_pred,
            0,
            &self.buffers.staging,
            u_bytes,
            v_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &self.buffers.w_pred,
            0,
            &self.buffers.staging,
            u_bytes + v_bytes,
            w_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &self.buffers.diag,
            0,
            &self.buffers.staging,
            u_bytes + v_bytes + w_bytes,
            48,
        );
        queue.submit(Some(encoder.finish()));

        let raw = map_buffer(
            self.device,
            &self.buffers.staging,
            u_bytes + v_bytes + w_bytes + 48,
        )?;
        let floats: Vec<f32> = raw
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        let velocity_x = pairs_to_f64(&floats[..(faces_x * 2)]);
        let velocity_y = pairs_to_f64(&floats[faces_x * 2..(faces_x + faces_y) * 2]);
        let velocity_z =
            pairs_to_f64(&floats[(faces_x + faces_y) * 2..(faces_x + faces_y + faces_z) * 2]);
        let diag = &floats[(faces_x + faces_y + faces_z) * 2..];
        let (drag, penalty_torque) = if penalize {
            (
                [
                    f64::from(diag[0]) + f64::from(diag[1]),
                    f64::from(diag[2]) + f64::from(diag[3]),
                    f64::from(diag[4]) + f64::from(diag[5]),
                ],
                [
                    f64::from(diag[6]) + f64::from(diag[7]),
                    f64::from(diag[8]) + f64::from(diag[9]),
                    f64::from(diag[10]) + f64::from(diag[11]),
                ],
            )
        } else {
            ([0.0; 3], [0.0; 3])
        };
        Ok(MomentumOutcome3D {
            velocity_x,
            velocity_y,
            velocity_z,
            drag,
            penalty_torque,
        })
    }

    fn write_params(&self, config: &MomentumConfig3D, dt: f64, has_body: bool) {
        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let bounds = config.bounds;
        let buoyancy = config.buoyancy;
        let brinkman = config.brinkman;
        let penalty_time = brinkman.map_or(1.0, |value| value.penalty_time);
        let decay = if brinkman.is_some() {
            (-dt / penalty_time).exp()
        } else {
            0.0
        };
        let mut data = [0_u8; PARAMS_BYTES as usize];
        write_u32(&mut data, 0, nx);
        write_u32(&mut data, 4, ny);
        write_u32(&mut data, 8, nz);
        write_u32(&mut data, 12, self.groups);
        write_u32(&mut data, 16, bounds.left.code());
        write_u32(&mut data, 20, bounds.right.code());
        write_u32(&mut data, 24, bounds.bottom.code());
        write_u32(&mut data, 28, bounds.top.code());
        write_u32(&mut data, 32, bounds.back.code());
        write_u32(&mut data, 36, bounds.front.code());
        write_u32(&mut data, 40, config.advection.code());
        write_u32(&mut data, 44, u32::from(buoyancy.is_some()));
        write_u32(&mut data, 48, u32::from(has_body));
        write_u32(&mut data, 52, u32::from(has_body && brinkman.is_some()));
        write_u32(
            &mut data,
            56,
            brinkman.map_or(1, |value| value.passes.max(1)) as u32,
        );

        let dx = config.dx;
        let dy = config.dy;
        let dz = config.dz;
        write_ds(&mut data, 64, Ds::from_f64(dx));
        write_ds(&mut data, 72, Ds::from_f64(dy));
        write_ds(&mut data, 80, Ds::from_f64(dz));
        write_ds(&mut data, 88, Ds::from_f64(config.origin[0]));
        write_ds(&mut data, 96, Ds::from_f64(config.origin[1]));
        write_ds(&mut data, 104, Ds::from_f64(config.origin[2]));
        write_ds(&mut data, 112, Ds::from_f64(dt));
        write_ds(&mut data, 120, Ds::from_f64(config.kinematic_viscosity));
        write_ds(&mut data, 128, Ds::from_f64(config.body_force[0]));
        write_ds(&mut data, 136, Ds::from_f64(config.body_force[1]));
        write_ds(&mut data, 144, Ds::from_f64(config.body_force[2]));
        let buoyancy = buoyancy.unwrap_or(MomentumBuoyancy3D {
            gravity: [0.0; 3],
            beta: 0.0,
            t_ref: 0.0,
        });
        write_ds(&mut data, 152, Ds::from_f64(buoyancy.gravity[0]));
        write_ds(&mut data, 160, Ds::from_f64(buoyancy.gravity[1]));
        write_ds(&mut data, 168, Ds::from_f64(buoyancy.gravity[2]));
        write_ds(&mut data, 176, Ds::from_f64(buoyancy.beta));
        write_ds(&mut data, 184, Ds::from_f64(buoyancy.t_ref));
        write_ds(&mut data, 192, Ds::from_f64(penalty_time));
        let brinkman = brinkman.unwrap_or(MomentumBrinkman3D {
            penalty_time: 1.0,
            solid_velocity: [0.0; 3],
            solid_angular_velocity: [0.0; 3],
            solid_pivot: [0.0; 3],
            passes: 1,
        });
        write_ds(&mut data, 200, Ds::from_f64(brinkman.solid_velocity[0]));
        write_ds(&mut data, 208, Ds::from_f64(brinkman.solid_velocity[1]));
        write_ds(&mut data, 216, Ds::from_f64(brinkman.solid_velocity[2]));
        write_ds(
            &mut data,
            224,
            Ds::from_f64(brinkman.solid_angular_velocity[0]),
        );
        write_ds(
            &mut data,
            232,
            Ds::from_f64(brinkman.solid_angular_velocity[1]),
        );
        write_ds(
            &mut data,
            240,
            Ds::from_f64(brinkman.solid_angular_velocity[2]),
        );
        write_ds(&mut data, 248, Ds::from_f64(brinkman.solid_pivot[0]));
        write_ds(&mut data, 256, Ds::from_f64(brinkman.solid_pivot[1]));
        write_ds(&mut data, 264, Ds::from_f64(brinkman.solid_pivot[2]));
        write_ds(&mut data, 272, Ds::from_f64(config.density));
        write_ds(&mut data, 280, Ds::from_f64(config.lid_velocity[0]));
        write_ds(&mut data, 288, Ds::from_f64(config.lid_velocity[1]));
        write_ds(&mut data, 296, Ds::from_f64(config.lid_velocity[2]));
        write_ds(&mut data, 304, Ds::from_f64(config.inflow_velocity));
        write_ds(&mut data, 312, Ds::from_f64(dx * dy * dz));
        write_ds(&mut data, 320, Ds::from_f64(decay));
        write_ds(&mut data, 328, Ds::from_f64(1.0 / dx));
        write_ds(&mut data, 336, Ds::from_f64(1.0 / dy));
        write_ds(&mut data, 344, Ds::from_f64(1.0 / dz));
        write_ds(&mut data, 352, Ds::from_f64(1.0 / (dx * dx)));
        write_ds(&mut data, 360, Ds::from_f64(1.0 / (dy * dy)));
        write_ds(&mut data, 368, Ds::from_f64(1.0 / (dz * dz)));
        data[376..380].copy_from_slice(&1.0_f32.to_le_bytes());
        self.device
            .queue()
            .write_buffer(&self.buffers.params, 0, &data);
    }
}

fn validate_config(config: &MomentumConfig3D) -> Result<(), GpuError> {
    if !(config.dx.is_finite()
        && config.dx > 0.0
        && config.dy.is_finite()
        && config.dy > 0.0
        && config.dz.is_finite()
        && config.dz > 0.0)
    {
        return Err(GpuError::InvalidConfig(
            "cell spacing must be positive and finite".to_owned(),
        ));
    }
    if !config.kinematic_viscosity.is_finite() || config.kinematic_viscosity < 0.0 {
        return Err(GpuError::InvalidConfig(
            "kinematic viscosity must be non-negative and finite".to_owned(),
        ));
    }
    if !config.density.is_finite() || config.density <= 0.0 {
        return Err(GpuError::InvalidConfig(
            "density must be positive and finite".to_owned(),
        ));
    }
    if let Some(brinkman) = config.brinkman
        && (brinkman.penalty_time <= 0.0 || !brinkman.penalty_time.is_finite())
    {
        return Err(GpuError::InvalidConfig(
            "Brinkman penalty time must be positive and finite".to_owned(),
        ));
    }
    let bounds = config.bounds;
    for bc in [
        bounds.left,
        bounds.right,
        bounds.bottom,
        bounds.top,
        bounds.back,
        bounds.front,
    ] {
        if bc == MomentumBc::Outflow {
            return Err(GpuError::InvalidConfig(
                "outflow boundaries are not supported by the 3D device momentum predictor"
                    .to_owned(),
            ));
        }
    }
    Ok(())
}

fn momentum3d_layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    let uniform = wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(PARAMS_BYTES),
        },
        count: None,
    };
    let mut entries = vec![uniform];
    for binding in 1..=5 {
        entries.push(storage_entry(binding, true));
    }
    for binding in 6..=19 {
        entries.push(storage_entry(binding, false));
    }
    entries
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

fn body_bytes(values: &[bool]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &value in values {
        bytes.extend_from_slice(&u32::from(value).to_le_bytes());
    }
    bytes
}

fn pairs_to_f64(floats: &[f32]) -> Vec<f64> {
    floats
        .chunks_exact(2)
        .map(|pair| f64::from(pair[0]) + f64::from(pair[1]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::MOMENTUM3D_WGSL;
    use crate::float_float::WGSL as DS_WGSL;

    #[test]
    fn kernel_parses_and_validates() {
        let source = format!("{DS_WGSL}\n{MOMENTUM3D_WGSL}");
        match naga::front::wgsl::parse_str(&source) {
            Ok(module) => {
                let mut validator = naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::all(),
                );
                if let Err(error) = validator.validate(&module) {
                    panic!("3D momentum failed validation: {error:?}");
                }
            }
            Err(error) => panic!(
                "3D momentum failed to parse: {}",
                error.emit_to_string(&source)
            ),
        }
    }

    #[test]
    fn storage_buffer_limit_check() {
        assert!(super::MomentumPredictor3D::check_storage_buffers(18).is_err());
        super::MomentumPredictor3D::check_storage_buffers(19).unwrap();
    }
}

//! Device-resident pointwise reaction step for the 2D tissue solve.
//!
//! `physis-cli`'s reaction path operator-splits a single diffusing substrate
//! into explicit-Euler diffusion with Neumann walls, a capillary wall exchange
//! on the `x = 0` column and an implicit-Euler Michaelis–Menten uptake in the
//! tissue region. The staged `DsTransportSolver` route read the whole field
//! back after every diffusion step so the host could apply the exchange, the
//! uptake and the ledger. [`ReactionSolver`] instead runs all three in one
//! double-single dispatch on the device and keeps the running consumption and
//! wall-channel totals on the device too, so a step takes no host readback
//! until the next census.
//!
//! A fixed-concentration wall (`p → ∞`, `permeability = f64::INFINITY`) uses
//! the Dirichlet ghost on the `x = 0` face, `2 * wall - interior`, exactly as
//! the host `Bc::Dirichlet` does; its boundary diffusive flux is accumulated
//! into the same wall-channel totals.
//!
//! The operator split matches the CPU reference exactly: the wall exchange
//! reads the pre-diffusion value (`old`), the uptake starts from the post-wall
//! value, and the implicit root is the positive solution of
//! `(c_new - c)(Km + c_new) + n Vmax dt c_new = 0` clamped to `[0, c]`.
//! Product species advance by the same extent and are clamped at zero.
//!
//! Steps are batched: up to [`MAX_BATCH`] dispatches with the same `dt` are
//! encoded into one command buffer, and the two state planes alternate so the
//! stencil reads the previous step's output without a host round-trip.

use crate::device::{Device, GpuError};
use crate::float_float::{Ds, shader_source};
use crate::stencil::Grid;
use crate::support::{check_workload, read_back, storage_entry};

const REACTION_WGSL: &str = include_str!("reaction.wgsl");

/// Compute workgroup extent along `x`; must match `@workgroup_size` in the
/// kernel (`@workgroup_size(64)`).
const WORKGROUP: u32 = 64;

/// Bytes of the kernel parameter block: two `vec4`s followed by eleven
/// double-single pairs and two `u32`s, padded to the uniform alignment.
const PARAMS_BYTES: u64 = 128;

/// Largest number of dispatches recorded into one command buffer.
const MAX_BATCH: u32 = 256;

/// Coefficients for one reaction–diffusion model.
///
/// The substrate is the only diffusing species; every other species in the
/// reaction network is immobile and advanced by the same reaction extent.
#[derive(Debug, Clone)]
pub struct ReactionModel {
    /// Cell width in metres.
    pub dx: f64,
    /// Cell height in metres.
    pub dy: f64,
    /// Uniform substrate diffusivity in m²/s.
    pub diffusivity: f64,
    /// Fixed concentration held at the vessel wall, `mol/m³`.
    pub wall_value: f64,
    /// Capillary-wall permeability, `m/s`. `f64::INFINITY` selects the
    /// fixed-concentration (Dirichlet) wall.
    pub permeability: f64,
    /// Half-saturation concentration, `mol/m³`.
    pub km: f64,
    /// Saturated reaction rate, `mol/(m³ s)`.
    pub vmax: f64,
    /// Stoichiometric consumption coefficient of the substrate (`-delta > 0`).
    pub stoichiometry: f64,
    /// Region mask, haloed, one value per grid slot (`1` inside, `0` outside).
    pub region: Vec<f64>,
}

/// A GPU-resident reaction–diffusion solver.
pub struct ReactionSolver<'a> {
    device: &'a Device,
    grid: Grid,
    model: ReactionModel,
    product_count: u32,
    pipeline: wgpu::ComputePipeline,
    groups: [wgpu::BindGroup; 2],
    state: [wgpu::Buffer; 2],
    products: wgpu::Buffer,
    consumed: wgpu::Buffer,
    wall_in: wgpu::Buffer,
    wall_out: wgpu::Buffer,
    max_change: wgpu::Buffer,
    params: wgpu::Buffer,
    encoder: Option<wgpu::CommandEncoder>,
    current: usize,
    batch_steps: u32,
    batch_dt: f64,
    batch_limit: u32,
}

impl<'a> ReactionSolver<'a> {
    /// Compiles the reaction kernel and allocates the double-single planes.
    ///
    /// # Errors
    ///
    /// Returns a message when the model is malformed, the grid exceeds the
    /// adapter limits, or a buffer cannot be created.
    pub fn new(
        device: &'a Device,
        grid: Grid,
        model: ReactionModel,
        product_deltas: Vec<f64>,
    ) -> Result<Self, GpuError> {
        if model.region.len() != grid.len() {
            return Err(GpuError::InvalidConfig(format!(
                "reaction region needs {} values, got {}",
                grid.len(),
                model.region.len()
            )));
        }
        if !(model.dx.is_finite() && model.dx > 0.0 && model.dy.is_finite() && model.dy > 0.0) {
            return Err(GpuError::InvalidConfig(
                "cell size must be positive and finite".to_owned(),
            ));
        }
        if !(model.diffusivity.is_finite() && model.diffusivity >= 0.0) {
            return Err(GpuError::InvalidConfig(
                "diffusivity must be non-negative and finite".to_owned(),
            ));
        }
        if model.permeability.is_nan() || model.permeability < 0.0 {
            return Err(GpuError::InvalidConfig(
                "wall permeability must be non-negative (finite, or infinite for a \
                 fixed-concentration wall)"
                    .to_owned(),
            ));
        }
        if !(model.wall_value.is_finite() && model.wall_value >= 0.0) {
            return Err(GpuError::InvalidConfig(
                "wall value must be finite and non-negative".to_owned(),
            ));
        }
        if !(model.km.is_finite() && model.km > 0.0) {
            return Err(GpuError::InvalidConfig(
                "Km must be positive and finite".to_owned(),
            ));
        }
        if !(model.vmax.is_finite() && model.vmax >= 0.0) {
            return Err(GpuError::InvalidConfig(
                "Vmax must be non-negative and finite".to_owned(),
            ));
        }
        if !(model.stoichiometry.is_finite() && model.stoichiometry > 0.0) {
            return Err(GpuError::InvalidConfig(
                "substrate stoichiometry must be positive and finite".to_owned(),
            ));
        }
        if product_deltas.iter().any(|delta| !delta.is_finite()) {
            return Err(GpuError::InvalidConfig(
                "product stoichiometries must be finite".to_owned(),
            ));
        }
        if product_deltas.len() > u32::MAX as usize {
            return Err(GpuError::InvalidConfig(
                "too many product species".to_owned(),
            ));
        }
        // All products share one double-single buffer, with a dummy plane
        // for zero-product reactions.
        let product_planes = product_deltas.len().max(1) as u64;
        let slots = grid.len() as u64 * product_planes;
        if slots > u64::from(u32::MAX) {
            return Err(GpuError::InvalidConfig(
                "product buffer exceeds 32-bit shader indexing".to_owned(),
            ));
        }
        let wgpu_device = device.wgpu_device();
        check_workload(
            &wgpu_device.limits(),
            "reaction",
            9,
            8 * slots,
            [grid.width().div_ceil(WORKGROUP), grid.height(), 1],
            [WORKGROUP, 1, 1],
        )?;
        let module = wgpu_device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("physis reaction kernel"),
            source: shader_source(wgpu_device, REACTION_WGSL),
        });
        let layout = wgpu_device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("physis reaction layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(PARAMS_BYTES),
                    },
                    count: None,
                },
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, false),
                storage_entry(9, false),
            ],
        });
        let pipeline_layout = wgpu_device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("physis reaction pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = wgpu_device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("physis reaction pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("step"),
            compilation_options: Default::default(),
            cache: None,
        });

        let pair = |label: &str, values: usize| pair_buffer(device, label, values);
        let state = [
            pair("physis reaction state A", grid.len()),
            pair("physis reaction state B", grid.len()),
        ];
        let product_count = product_deltas.len();
        let product_slots = product_count.max(1) * grid.len();
        let products = pair("physis reaction products", product_slots);
        let mut delta_values = product_deltas.clone();
        if delta_values.is_empty() {
            delta_values.push(0.0);
        }
        let product_deltas_buffer = pair("physis reaction product deltas", delta_values.len());
        device
            .queue()
            .write_buffer(&product_deltas_buffer, 0, &interleave(&delta_values));
        let consumed = pair("physis reaction consumed", grid.cells() as usize);
        let wall_in = pair("physis reaction wall in", grid.height() as usize);
        let wall_out = pair("physis reaction wall out", grid.height() as usize);
        let max_change = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis reaction max change"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        device
            .queue()
            .write_buffer(&max_change, 0, &0_u32.to_le_bytes());

        let region_bytes: Vec<u8> = model
            .region
            .iter()
            .flat_map(|value| (*value as f32).to_le_bytes())
            .collect();
        let region = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis reaction region"),
            size: (grid.len() as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        device.queue().write_buffer(&region, 0, &region_bytes);

        let params = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis reaction params"),
            size: PARAMS_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let make_group = |state_in: &wgpu::Buffer, state_out: &wgpu::Buffer| {
            wgpu_device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("physis reaction bind group"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params.as_entire_binding(),
                    },
                    bind(1, state_in),
                    bind(2, state_out),
                    bind(3, &products),
                    bind(4, &product_deltas_buffer),
                    bind(5, &region),
                    bind(6, &consumed),
                    bind(7, &wall_in),
                    bind(8, &wall_out),
                    bind(9, &max_change),
                ],
            })
        };
        let groups = [
            make_group(&state[0], &state[1]),
            make_group(&state[1], &state[0]),
        ];

        Ok(Self {
            device,
            grid,
            model,
            product_count: product_count as u32,
            pipeline,
            groups,
            state,
            products,
            consumed,
            wall_in,
            wall_out,
            max_change,
            params,
            encoder: None,
            current: 0,
            batch_steps: 0,
            batch_dt: f64::NAN,
            batch_limit: MAX_BATCH,
        })
    }

    /// Limits how many steps are recorded into one command buffer.
    #[must_use]
    pub fn with_batch_limit(mut self, limit: u32) -> Self {
        self.batch_limit = limit.max(1);
        self
    }

    /// Uploads the haloed substrate and product fields and resets the state
    /// parity to plane zero.
    ///
    /// # Errors
    ///
    /// Returns a message when the fields do not match the grid.
    pub fn upload_state(
        &mut self,
        substrate: &[f64],
        products: &[Vec<f64>],
    ) -> Result<(), GpuError> {
        if substrate.len() != self.grid.len() {
            return Err(GpuError::InvalidConfig(format!(
                "substrate has {} elements, grid needs {}",
                substrate.len(),
                self.grid.len()
            )));
        }
        if products.len() != self.product_count as usize {
            return Err(GpuError::InvalidConfig(format!(
                "expected {} product fields, got {}",
                self.product_count,
                products.len()
            )));
        }
        if products.iter().any(|field| field.len() != self.grid.len()) {
            return Err(GpuError::InvalidConfig(format!(
                "every product field needs {} elements",
                self.grid.len()
            )));
        }
        self.flush();
        let bytes = interleave(substrate);
        for buffer in &self.state {
            self.device.queue().write_buffer(buffer, 0, &bytes);
        }
        let mut flat = Vec::with_capacity(products.len() * self.grid.len());
        for field in products {
            flat.extend_from_slice(field);
        }
        if !flat.is_empty() {
            self.device
                .queue()
                .write_buffer(&self.products, 0, &interleave(&flat));
        }
        self.current = 0;
        Ok(())
    }

    /// Records one reaction step of `requested` seconds.
    ///
    /// The step is encoded into the current batch and returns without waiting
    /// for the device; [`Self::read_state`] or a census readback submits it.
    ///
    /// # Errors
    ///
    /// Returns a message when `requested` is not positive and finite.
    pub fn step(&mut self, requested: f64) -> Result<(), GpuError> {
        if !(requested.is_finite() && requested > 0.0) {
            return Err(GpuError::InvalidConfig(
                "requested time step must be positive and finite".to_owned(),
            ));
        }
        if self.batch_steps > 0
            && (requested != self.batch_dt || self.batch_steps >= self.batch_limit)
        {
            self.flush();
        }
        if self.batch_steps == 0 {
            self.batch_dt = requested;
            self.write_params(requested);
        }
        let device = self.device.wgpu_device();
        let encoder = self.encoder.get_or_insert_with(|| {
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("physis reaction encoder"),
            })
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("physis reaction step"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.groups[self.current], &[]);
            pass.dispatch_workgroups(self.grid.width().div_ceil(WORKGROUP), self.grid.height(), 1);
        }
        self.current ^= 1;
        self.batch_steps += 1;
        Ok(())
    }

    /// Submits the current batch without waiting for the device.
    fn flush(&mut self) {
        if let Some(encoder) = self.encoder.take() {
            self.device.queue().submit(Some(encoder.finish()));
        }
        self.batch_steps = 0;
    }

    /// Writes the double-single parameter block for `dt`.
    fn write_params(&mut self, dt: f64) {
        let dx = self.model.dx;
        let dy = self.model.dy;
        let alpha_x = dt * self.model.diffusivity / (dx * dx);
        let alpha_y = dt * self.model.diffusivity / (dy * dy);
        let wall_time_area = dy * dt;
        let conductance = 2.0 * self.model.diffusivity / dx;
        let four_km = 4.0 * self.model.km;
        let a_base = self.model.km + dt * self.model.stoichiometry * self.model.vmax;
        let volume = dx * dy;
        let dirichlet = !self.model.permeability.is_finite();
        let permeability = if dirichlet {
            0.0
        } else {
            self.model.permeability
        };
        let mut data = [0_u8; PARAMS_BYTES as usize];
        data[0..4].copy_from_slice(&self.grid.width().to_le_bytes());
        data[4..8].copy_from_slice(&self.grid.height().to_le_bytes());
        data[8..12].copy_from_slice(&self.grid.stride().to_le_bytes());
        data[12..16].copy_from_slice(&(self.grid.len() as u32).to_le_bytes());
        data[16..20].copy_from_slice(&1.0_f32.to_le_bytes());
        put_ds(&mut data, 32, alpha_x);
        put_ds(&mut data, 40, alpha_y);
        put_ds(&mut data, 48, wall_time_area);
        put_ds(&mut data, 56, conductance);
        put_ds(&mut data, 64, permeability);
        put_ds(&mut data, 72, self.model.wall_value);
        put_ds(&mut data, 80, four_km);
        put_ds(&mut data, 88, a_base);
        put_ds(&mut data, 96, self.model.stoichiometry);
        put_ds(&mut data, 104, volume);
        data[112..116].copy_from_slice(&self.product_count.to_le_bytes());
        data[116..120].copy_from_slice(&u32::from(dirichlet).to_le_bytes());
        self.device.queue().write_buffer(&self.params, 0, &data);
    }

    /// Reads back the haloed substrate and product planes, combining each
    /// double-single pair into an `f64`.
    ///
    /// # Errors
    ///
    /// Returns a message when the readback fails.
    pub fn read_state(&mut self) -> Result<(Vec<f64>, Vec<Vec<f64>>), GpuError> {
        self.flush();
        let substrate = self.read_plane(&self.state[self.current], "reaction state")?;
        let mut products = Vec::with_capacity(self.product_count as usize);
        if self.product_count > 0 {
            let bytes = (self.product_count as usize * self.grid.len()) as u64 * 8;
            let raw = read_back(self.device, &self.products, bytes)
                .map_err(|error| GpuError::Readback(format!("reaction products: {error}")))?;
            let decoded: Vec<f64> = raw
                .chunks_exact(2)
                .map(|pair| f64::from(pair[0]) + f64::from(pair[1]))
                .collect();
            for plane in decoded.chunks(self.grid.len()) {
                products.push(plane.to_vec());
            }
        }
        Ok((substrate, products))
    }

    /// Reads and sums the accumulated uptake over the region.
    ///
    /// # Errors
    ///
    /// Returns a message when the readback fails.
    pub fn read_consumed(&mut self) -> Result<f64, GpuError> {
        self.flush();
        let slots = self.grid.cells();
        let raw = read_back(self.device, &self.consumed, slots * 8)
            .map_err(|error| GpuError::Readback(format!("reaction consumed: {error}")))?;
        Ok(raw
            .chunks_exact(2)
            .map(|pair| f64::from(pair[0]) + f64::from(pair[1]))
            .sum())
    }

    /// Reads the accumulated wall-channel inflow and outflow (per unit
    /// thickness), both non-negative.
    ///
    /// # Errors
    ///
    /// Returns a message when the readback fails.
    pub fn read_wall_totals(&mut self) -> Result<(f64, f64), GpuError> {
        self.flush();
        let bytes = self.grid.height() as u64 * 8;
        let inflow = read_back(self.device, &self.wall_in, bytes)
            .map_err(|error| GpuError::Readback(format!("reaction wall inflow: {error}")))?
            .chunks_exact(2)
            .map(|pair| f64::from(pair[0]) + f64::from(pair[1]))
            .sum();
        let outflow = read_back(self.device, &self.wall_out, bytes)
            .map_err(|error| GpuError::Readback(format!("reaction wall outflow: {error}")))?
            .chunks_exact(2)
            .map(|pair| f64::from(pair[0]) + f64::from(pair[1]))
            .sum();
        Ok((inflow, outflow))
    }

    /// Reads the largest per-cell substrate change recorded since the last
    /// reset, computed over the reaction region.
    ///
    /// # Errors
    ///
    /// Returns a message when the readback fails.
    pub fn read_max_change(&mut self) -> Result<f64, GpuError> {
        self.flush();
        let raw = read_back(self.device, &self.max_change, 4)
            .map_err(|error| GpuError::Readback(format!("reaction max change: {error}")))?;
        Ok(f64::from(raw[0]))
    }

    /// Resets the per-cell change tracker.
    pub fn reset_max_change(&mut self) {
        self.device
            .queue()
            .write_buffer(&self.max_change, 0, &0_u32.to_le_bytes());
    }

    /// Resets the consumption and wall-channel accumulators.
    pub fn reset_accumulators(&mut self) {
        let zero_consumed = vec![0_u8; self.grid.cells() as usize * 8];
        self.device
            .queue()
            .write_buffer(&self.consumed, 0, &zero_consumed);
        let zero_wall = vec![0_u8; self.grid.height() as usize * 8];
        self.device
            .queue()
            .write_buffer(&self.wall_in, 0, &zero_wall);
        self.device
            .queue()
            .write_buffer(&self.wall_out, 0, &zero_wall);
        self.reset_max_change();
    }

    fn read_plane(&self, buffer: &wgpu::Buffer, label: &str) -> Result<Vec<f64>, GpuError> {
        let raw = read_back(self.device, buffer, self.grid.len() as u64 * 8)
            .map_err(|error| GpuError::Readback(format!("{label}: {error}")))?;
        Ok(raw
            .chunks_exact(2)
            .map(|pair| f64::from(pair[0]) + f64::from(pair[1]))
            .collect())
    }
}

fn bind(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn pair_buffer(device: &Device, label: &str, values: usize) -> wgpu::Buffer {
    device.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (values.max(1) as u64) * 8,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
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

fn put_ds(data: &mut [u8], offset: usize, value: f64) {
    let pair = Ds::from_f64(value);
    data[offset..offset + 4].copy_from_slice(&pair.hi.to_le_bytes());
    data[offset + 4..offset + 8].copy_from_slice(&pair.lo.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::REACTION_WGSL;
    use crate::float_float::WGSL as DS_WGSL;

    #[test]
    fn kernel_parses_and_validates() {
        let source = format!("{DS_WGSL}\n{REACTION_WGSL}");
        let module = naga::front::wgsl::parse_str(&source).expect("kernel parses");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("kernel passes naga validation");
    }
}

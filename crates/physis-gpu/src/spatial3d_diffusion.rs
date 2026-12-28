//! Device continuum diffusion for the 3D spatial reaction solver.
//!
//! The 3D spatial reaction solver keeps integer molecule counts per cell and
//! advances its continuum (and hybrid) cells with a residual-carrying rounded
//! edge flux: the fractional part of `D (c_left − c_right) dt / h²` is carried
//! in a per-face residual and only whole molecules move, so the molecule
//! ledger closes exactly. [`SpatialDiffusion3D`] runs that edge flux on the
//! device over the solver's slot graph. The continuum reactions, the
//! permeable wall exchange and the stochastic SSA event loop stay on the host.
//!
//! Each [`Self::step`] encodes two dispatches in one command buffer:
//!
//! 1. `edge_flux` computes the positive-axis faces from the old counts,
//!    updates the carried residuals and records the integer moves;
//! 2. `apply_counts` gathers each slot's incident moves into its counts.
//!
//! The host uploads counts and residuals before a step and reads them back
//! afterwards (`read_state`), so the solver can keep the host ledger and the
//! census bookkeeping unchanged.

use crate::device::{Device, GpuError};
use crate::float_float::{Ds, shader_source};
use crate::support::{read_back, storage_entry};

const DIFFUSION_WGSL: &str = include_str!("spatial3d_diffusion.wgsl");

/// Compute workgroup extent along `x`; must match `@workgroup_size` in the
/// kernel (`@workgroup_size(64)`).
const WORKGROUP: u32 = 64;

/// Bytes of the kernel parameter block: two `u32`s, a runtime `1.0` and a
/// pad word.
const PARAMS_BYTES: u64 = 16;

/// A device-resident continuum diffusion step for a 3D spatial slot graph.
pub struct SpatialDiffusion3D<'a> {
    device: &'a Device,
    slots: u32,
    species: u32,
    spacing: f64,
    diffusivities: Vec<f64>,
    pipeline_flux: wgpu::ComputePipeline,
    pipeline_budget: wgpu::ComputePipeline,
    pipeline_apply: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    counts: wgpu::Buffer,
    residuals: wgpu::Buffer,
    alpha: wgpu::Buffer,
}

impl<'a> SpatialDiffusion3D<'a> {
    /// Compiles the diffusion kernels and allocates the slot-graph buffers.
    ///
    /// `neighbours` holds six entries per slot (`+x, −x, +y, −y, +z, −z`)
    /// with `u32::MAX` for a missing neighbour; `flags` sets bit 0 for a
    /// stochastic slot and bit 1 for a pinned slot; `diffusivities` is per
    /// species in m²/s.
    ///
    /// # Errors
    ///
    /// Returns a message when the slot graph is malformed or exceeds the
    /// adapter limits.
    pub fn new(
        device: &'a Device,
        slots: usize,
        species: usize,
        spacing: f64,
        neighbours: &[u32],
        flags: &[u32],
        diffusivities: &[f64],
    ) -> Result<Self, GpuError> {
        if slots == 0 || slots > u32::MAX as usize {
            return Err(GpuError::InvalidConfig(format!(
                "slot count {slots} is outside the u32 range"
            )));
        }
        if species == 0 || species > u32::MAX as usize {
            return Err(GpuError::InvalidConfig(format!(
                "species count {species} is outside the u32 range"
            )));
        }
        let neighbour_len = slots
            .checked_mul(6)
            .ok_or_else(|| GpuError::LimitExceeded("neighbour table length overflows".to_owned()))?;
        if u32::try_from(neighbour_len).is_err() {
            return Err(GpuError::LimitExceeded(
                "neighbour table length exceeds u32 indexing".to_owned(),
            ));
        }
        if neighbours.len() != neighbour_len {
            return Err(GpuError::InvalidConfig(format!(
                "neighbour table needs {neighbour_len} entries, got {}",
                neighbours.len()
            )));
        }
        if let Some((index, &neighbour)) = neighbours
            .iter()
            .enumerate()
            .find(|&(_, &n)| n != u32::MAX && n as usize >= slots)
        {
            return Err(GpuError::InvalidConfig(format!(
                "neighbour entry {index} references slot {neighbour}, outside 0..{slots}"
            )));
        }
        if flags.len() != slots {
            return Err(GpuError::InvalidConfig(format!(
                "flags need {slots} entries, got {}",
                flags.len()
            )));
        }
        if diffusivities.len() != species {
            return Err(GpuError::InvalidConfig(format!(
                "diffusivities need {species} entries, got {}",
                diffusivities.len()
            )));
        }
        if !(spacing.is_finite() && spacing > 0.0) {
            return Err(GpuError::InvalidConfig(
                "cell spacing must be positive and finite".to_owned(),
            ));
        }
        if diffusivities
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(GpuError::InvalidConfig(
                "diffusivities must be finite and non-negative".to_owned(),
            ));
        }

        let slots_u32 = slots as u32;
        let species_u32 = species as u32;
        let slot_species = slots
            .checked_mul(species)
            .ok_or_else(|| GpuError::LimitExceeded("slots * species overflows".to_owned()))?;
        if u32::try_from(slot_species).is_err() {
            return Err(GpuError::LimitExceeded(
                "slots * species exceeds u32 indexing".to_owned(),
            ));
        }
        let faces = slots
            .checked_mul(3)
            .and_then(|v| v.checked_mul(species))
            .ok_or_else(|| GpuError::LimitExceeded("edge residual count overflows".to_owned()))?;
        if u32::try_from(faces).is_err() {
            return Err(GpuError::LimitExceeded(
                "edge residual count exceeds u32 indexing".to_owned(),
            ));
        }
        let check = |bytes: u64, label: &str| -> Result<(), GpuError> {
            let limits = device.limits();
            if bytes > limits.max_storage_buffer_binding_size {
                return Err(GpuError::LimitExceeded(format!(
                    "{label} needs {bytes} bytes but max storage binding is {} bytes",
                    limits.max_storage_buffer_binding_size
                )));
            }
            if bytes > limits.max_buffer_size {
                return Err(GpuError::LimitExceeded(format!(
                    "{label} needs {bytes} bytes but max buffer size is {} bytes",
                    limits.max_buffer_size
                )));
            }
            Ok(())
        };
        let counts_bytes = (slot_species as u64)
            .checked_mul(8)
            .ok_or_else(|| GpuError::LimitExceeded("counts buffer size overflows".to_owned()))?;
        let faces_bytes = (faces as u64)
            .checked_mul(8)
            .ok_or_else(|| GpuError::LimitExceeded("edge residual buffer size overflows".to_owned()))?;
        let neighbours_bytes = (neighbour_len as u64)
            .checked_mul(4)
            .ok_or_else(|| GpuError::LimitExceeded("neighbour buffer size overflows".to_owned()))?;
        check(counts_bytes, "counts")?;
        check(faces_bytes, "edge residuals")?;
        check(neighbours_bytes, "neighbour table")?;
        let groups = slot_species.div_ceil(WORKGROUP as usize) as u32;
        if groups > device.limits().max_compute_workgroups_per_dimension {
            return Err(GpuError::LimitExceeded(format!(
                "diffusion dispatch needs {groups} workgroups, limit is {}",
                device.limits().max_compute_workgroups_per_dimension
            )));
        }

        let wgpu_device = device.wgpu_device();
        let module = wgpu_device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("physis spatial 3D diffusion kernel"),
            source: shader_source(wgpu_device, DIFFUSION_WGSL),
        });
        let layout = wgpu_device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("physis spatial 3D diffusion layout"),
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
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, true),
            ],
        });
        let pipeline_layout = wgpu_device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("physis spatial 3D diffusion pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline_flux = wgpu_device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("physis spatial 3D diffusion flux"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("edge_flux"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pipeline_budget =
            wgpu_device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("physis spatial 3D diffusion budget"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("budget_outflows"),
                compilation_options: Default::default(),
                cache: None,
            });
        let pipeline_apply =
            wgpu_device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("physis spatial 3D diffusion counts"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("apply_counts"),
                compilation_options: Default::default(),
                cache: None,
            });

        let counts = pair_buffer(device, "physis spatial 3D counts", slots * species);
        let residuals = pair_buffer(device, "physis spatial 3D residuals", faces);
        let moved = pair_buffer(device, "physis spatial 3D moved", faces);
        let alpha = pair_buffer(device, "physis spatial 3D alpha", species);
        let neighbour_buffer = u32_buffer(device, "physis spatial 3D neighbours", neighbours);
        let flag_buffer = u32_buffer(device, "physis spatial 3D flags", flags);
        let params = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis spatial 3D diffusion params"),
            size: PARAMS_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut data = [0_u8; PARAMS_BYTES as usize];
        data[0..4].copy_from_slice(&slots_u32.to_le_bytes());
        data[4..8].copy_from_slice(&species_u32.to_le_bytes());
        data[8..12].copy_from_slice(&1.0_f32.to_le_bytes());
        device.queue().write_buffer(&params, 0, &data);

        let group = wgpu_device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("physis spatial 3D diffusion bind group"),
            layout: &layout,
            entries: &[
                bind(0, &params),
                bind(1, &counts),
                bind(2, &residuals),
                bind(3, &moved),
                bind(4, &flag_buffer),
                bind(5, &neighbour_buffer),
                bind(6, &alpha),
            ],
        });

        Ok(Self {
            device,
            slots: slots_u32,
            species: species_u32,
            spacing,
            diffusivities: diffusivities.to_vec(),
            pipeline_flux,
            pipeline_budget,
            pipeline_apply,
            group,
            counts,
            residuals,
            alpha,
        })
    }

    /// Uploads the slot-major counts and positive-axis residuals.
    ///
    /// # Errors
    ///
    /// Returns a message when the slices do not match the slot graph.
    pub fn upload_state(&mut self, counts: &[u64], residuals: &[f64]) -> Result<(), GpuError> {
        let count_values = self.slots as usize * self.species as usize;
        let face_values = self.slots as usize * 3 * self.species as usize;
        if counts.len() != count_values {
            return Err(GpuError::InvalidConfig(format!(
                "counts need {count_values} values, got {}",
                counts.len()
            )));
        }
        if residuals.len() != face_values {
            return Err(GpuError::InvalidConfig(format!(
                "residuals need {face_values} values, got {}",
                residuals.len()
            )));
        }
        let count_values: Vec<f64> = counts.iter().map(|value| *value as f64).collect();
        self.device
            .queue()
            .write_buffer(&self.counts, 0, &interleave(&count_values));
        self.device
            .queue()
            .write_buffer(&self.residuals, 0, &interleave(residuals));
        Ok(())
    }

    /// Runs one diffusion step of `dt` seconds on the device state.
    ///
    /// # Errors
    ///
    /// Returns a message when `dt` is not positive and finite.
    pub fn step(&mut self, dt: f64) -> Result<(), GpuError> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(GpuError::InvalidConfig(
                "time step must be positive and finite".to_owned(),
            ));
        }
        let scale = dt / (self.spacing * self.spacing);
        let alpha: Vec<f64> = self
            .diffusivities
            .iter()
            .map(|diffusivity| diffusivity * scale)
            .collect();
        self.device
            .queue()
            .write_buffer(&self.alpha, 0, &interleave(&alpha));

        let groups =
            (self.slots as usize * self.species as usize).div_ceil(WORKGROUP as usize) as u32;
        let mut encoder =
            self.device
                .wgpu_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("physis spatial 3D diffusion encoder"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("physis spatial 3D diffusion face fluxes"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline_flux);
            pass.set_bind_group(0, &self.group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("physis spatial 3D diffusion outflow budget"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline_budget);
            pass.set_bind_group(0, &self.group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("physis spatial 3D diffusion counts"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline_apply);
            pass.set_bind_group(0, &self.group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        self.device.queue().submit(Some(encoder.finish()));
        Ok(())
    }

    /// Reads back the counts and carried positive-axis residuals.
    ///
    /// # Errors
    ///
    /// Returns a message when the readback fails.
    pub fn read_state(&mut self) -> Result<(Vec<u64>, Vec<f64>), GpuError> {
        let count_values = self.slots as usize * self.species as usize;
        let face_values = self.slots as usize * 3 * self.species as usize;
        let raw_counts = read_back(self.device, &self.counts, count_values as u64 * 8)
            .map_err(|error| GpuError::Readback(format!("spatial 3D counts: {error}")))?;
        let counts = raw_counts
            .chunks_exact(2)
            .map(|pair| {
                let value = f64::from(pair[0]) + f64::from(pair[1]);
                value.round().max(0.0) as u64
            })
            .collect();
        let raw_residuals = read_back(self.device, &self.residuals, face_values as u64 * 8)
            .map_err(|error| GpuError::Readback(format!("spatial 3D residuals: {error}")))?;
        let residuals = raw_residuals
            .chunks_exact(2)
            .map(|pair| f64::from(pair[0]) + f64::from(pair[1]))
            .collect();
        Ok((counts, residuals))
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

fn u32_buffer(device: &Device, label: &str, values: &[u32]) -> wgpu::Buffer {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let buffer = device.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.len().max(4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    device.queue().write_buffer(&buffer, 0, &bytes);
    buffer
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

#[cfg(test)]
mod tests {
    use super::DIFFUSION_WGSL;
    use crate::float_float::WGSL as DS_WGSL;

    #[test]
    fn kernel_parses_and_validates() {
        let source = format!("{DS_WGSL}\n{DIFFUSION_WGSL}");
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

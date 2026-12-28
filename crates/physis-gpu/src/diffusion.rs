//! Double-single SSP-RK2 for uniform scalar diffusion and constant forcing.
use crate::float_float::{Ds, shader_source};
use crate::support::{check_workload, read_back, storage_entry, uniform_entry};
use crate::{Device, GpuError};
use wgpu::util::DeviceExt;

/// A uniform scalar field resident on the device with one predictor buffer.
/// Grids use cell-centred values in x-fastest order. Inactive axes have
/// extent one and must receive zero diffusion number.
pub struct DiffusionStepper<'a> {
    device: &'a Device,
    field: wgpu::Buffer,
    uniform: wgpu::Buffer,
    bindings: [wgpu::BindGroup; 2],
    stages: [wgpu::ComputePipeline; 2],
    shape: [u32; 3],
    periodic: bool,
    scale: f64,
    groups: [u32; 3],
    failed: bool,
}

fn invalid(msg: &str) -> GpuError {
    GpuError::InvalidConfig(msg.into())
}

fn encode(value: f64) -> Result<Ds, GpuError> {
    if value != 0. && !(value as f32).is_normal() {
        return Err(invalid("diffusion value outside double-single range"));
    }
    Ok(Ds::from_f64(value))
}

impl<'a> DiffusionStepper<'a> {
    /// Upload the initial field once. The source scale bounds the magnitude
    /// of the accumulated constant forcing over the requested time span.
    pub fn new(
        device: &'a Device,
        shape: [usize; 3],
        periodic: bool,
        values: &[f64],
        source_scale: f64,
    ) -> Result<Self, GpuError> {
        let count = shape
            .iter()
            .try_fold(1usize, |a, &n| a.checked_mul(n))
            .filter(|&n| (1..=16_777_216).contains(&n) && values.len() == n)
            .ok_or_else(|| invalid("invalid diffusion grid or field length"))?;
        if !source_scale.is_finite() || !values.iter().all(|v| v.is_finite()) {
            return Err(invalid("initial field and forcing must be finite"));
        }
        let mut scale = values
            .iter()
            .fold(source_scale.abs(), |s, v| s.max(v.abs()));
        if scale == 0. {
            scale = 1.;
        }
        let threads = (count as u32).div_ceil(128);
        // The WGSL index uses a fixed width of 8192 × 128 for large fields.
        let groups = [threads.min(8192), threads.div_ceil(8192), 1];
        let gpu = device.wgpu_device();
        let size = count as u64 * 8;
        check_workload(&gpu.limits(), "diffusion", 2, size, groups, [128, 1, 1])?;
        let mut data = Vec::with_capacity(size as usize);
        for &value in values {
            let d = encode(value / scale)?;
            if value != 0. && d.hi == 0. {
                return Err(invalid("initial field underflows double-single range"));
            }
            data.extend_from_slice(&d.hi.to_le_bytes());
            data.extend_from_slice(&d.lo.to_le_bytes());
        }
        let scope = gpu.push_error_scope(wgpu::ErrorFilter::Validation);
        let field = gpu.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("diffusion field"),
            contents: &data,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let predictor = gpu.create_buffer(&wgpu::BufferDescriptor {
            label: Some("diffusion predictor"),
            size,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let uniform = gpu.create_buffer(&wgpu::BufferDescriptor {
            label: Some("diffusion constants"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = gpu.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("diffusion layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(64),
                    },
                    ..uniform_entry(0)
                },
                storage_entry(1, true),
                storage_entry(2, false),
            ],
        });
        let bindings = [(&field, &predictor), (&predictor, &field)].map(|(input, output)| {
            gpu.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("diffusion fields"),
                layout: &layout,
                entries: &[(0, &uniform), (1, input), (2, output)].map(|(binding, b)| {
                    wgpu::BindGroupEntry {
                        binding,
                        resource: b.as_entire_binding(),
                    }
                }),
            })
        });
        let pipeline_layout = gpu.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = gpu.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("SSP-RK2 diffusion"),
            source: shader_source(gpu, include_str!("diffusion.wgsl")),
        });
        let stages = ["predict", "correct"].map(|entry| {
            gpu.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        if let Some(err) = crate::device::block_on(scope.pop()) {
            return Err(invalid(&format!("diffusion pipeline failed: {err}")));
        }
        Ok(Self {
            device,
            field,
            uniform,
            bindings,
            stages,
            shape: shape.map(|v| v as u32),
            periodic,
            scale,
            groups,
            failed: false,
        })
    }

    /// Advance by `steps` with per-axis numbers D dt / dx² and source
    /// increment S dt. Enforce the explicit outflow limit before dispatch.
    pub fn advance(
        &mut self,
        numbers: [f64; 3],
        increment: f64,
        mut steps: u32,
    ) -> Result<(), GpuError> {
        self.check_state()?;
        let mut outflow = 0.;
        let mut words = [0u32; 16];
        words[..3].copy_from_slice(&self.shape);
        words[3] = u32::from(self.periodic);
        for (axis, &number) in numbers.iter().enumerate() {
            let n = self.shape[axis];
            if number < 0. || (n == 1 && number != 0.) {
                return Err(invalid("invalid diffusion number"));
            }
            outflow += number * if n == 2 && !self.periodic { 1. } else { 2. };
        }
        if outflow > 1. + 16. * f64::EPSILON {
            return Err(invalid("diffusion step exceeds CFL limit"));
        }
        for (i, value) in numbers
            .into_iter()
            .chain([increment / self.scale])
            .enumerate()
        {
            let d = encode(value)?;
            if i == 3 && increment != 0. && value == 0. {
                return Err(invalid("forcing underflows double-single range"));
            }
            words[4 + i] = d.hi.to_bits();
            words[8 + i] = d.lo.to_bits();
        }
        words[12] = 1_f32.to_bits();
        self.failed = true;
        self.device
            .queue()
            .write_buffer(&self.uniform, 0, &words.map(u32::to_le_bytes).concat());
        while steps > 0 {
            let batch = steps.min(128);
            let mut encoder =
                self.device
                    .wgpu_device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("diffusion batch"),
                    });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: None,
                });
                for _ in 0..batch {
                    for stage in 0..2 {
                        pass.set_pipeline(&self.stages[stage]);
                        pass.set_bind_group(0, &self.bindings[stage], &[]);
                        pass.dispatch_workgroups(self.groups[0], self.groups[1], 1);
                    }
                }
            }
            self.device.queue().submit(Some(encoder.finish()));
            steps -= batch;
            if steps > 0 {
                self.device.wait()?;
            }
        }
        self.failed = false;
        Ok(())
    }

    fn check_state(&self) -> Result<(), GpuError> {
        if self.failed {
            return Err(GpuError::Readback("diffusion solver invalidated".into()));
        }
        Ok(())
    }

    /// Copy the current full step to the host.
    pub fn read(&self) -> Result<Vec<f64>, GpuError> {
        self.check_state()?;
        let data = read_back(self.device, &self.field, self.field.size())?;
        data.chunks_exact(2)
            .map(|p| {
                let x = Ds { hi: p[0], lo: p[1] }.to_f64() * self.scale;
                if x.is_finite() {
                    Ok(x)
                } else {
                    Err(GpuError::Readback("non-finite diffusion result".into()))
                }
            })
            .collect()
    }
}

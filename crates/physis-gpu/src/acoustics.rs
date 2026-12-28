//! Batched double-single linear acoustics and scalar diffraction.
use crate::float_float::{Ds, shader_source};
use crate::support::{check_workload, read_back, storage_entry, uniform_entry};
use crate::{Device, GpuError};
use wgpu::util::DeviceExt;

/// Two resident time levels. Upload once, alternate the bindings, then
/// download only the time levels requested by the caller.
pub struct WaveStepper<'a> {
    device: &'a Device,
    buffers: [wgpu::Buffer; 2],
    bindings: [wgpu::BindGroup; 2],
    current: usize,
    count: usize,
    scale: f64,
    pipeline: wgpu::ComputePipeline,
    failed: bool,
}
impl<'a> WaveStepper<'a> {
    /// X varies fastest. Pass the current and preceding fields, the mask of
    /// active cells, c dt/dx and whether walls have zero normal derivative.
    /// With rigid=false, excluded and exterior nodes are held at zero.
    pub fn new(
        device: &'a Device,
        shape: [usize; 3],
        fields: [&[f64]; 2],
        mask: &[bool],
        courant: f64,
        rigid: bool,
    ) -> Result<Self, GpuError> {
        let invalid = |s: &str| GpuError::InvalidConfig(s.into());
        let count = shape
            .iter()
            .try_fold(1usize, |n, &s| n.checked_mul(s))
            .filter(|n| (2..=4194304).contains(n))
            .ok_or_else(|| invalid("invalid wave size"))?;
        let k = courant * courant;
        let dim = shape.iter().filter(|&&n| n > 1).count();
        if mask.len() != count
            || !mask.iter().any(|&a| a)
            || fields.iter().any(|f| f.len() != count)
            || courant <= 0.
            || !(k as f32).is_normal()
            || k * dim as f64 >= 1.
        {
            return Err(invalid("invalid wave shape, mask or Courant number"));
        }
        let mut scale = 0_f64;
        for f in fields {
            for (&v, &active) in f.iter().zip(mask) {
                if !v.is_finite() || (!active && v != 0.) {
                    return Err(invalid(
                        "wave fields must be finite with zero excluded nodes",
                    ));
                }
                scale = scale.max(v.abs());
            }
        }
        if scale == 0. {
            scale = 1.;
        }
        let gpu = device.wgpu_device();
        check_workload(
            &gpu.limits(),
            "acoustics",
            3,
            count as u64 * 8,
            [(count as u32).div_ceil(128), 1, 1],
            [128, 1, 1],
        )?;
        let [x, y, z] = shape.map(|s| s as u32);
        let k = Ds::from_f64(k);
        let params = [
            x,
            y,
            z,
            count as u32,
            k.hi.to_bits(),
            k.lo.to_bits(),
            1_f32.to_bits(),
            u32::from(rigid),
        ];
        let create = |bytes: &[u8], usage| {
            gpu.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("wave data"),
                contents: bytes,
                usage,
            })
        };
        let uniform = create(
            &params.map(u32::to_le_bytes).concat(),
            wgpu::BufferUsages::UNIFORM,
        );
        let mask_bytes: Vec<_> = mask
            .iter()
            .flat_map(|&x| u32::from(x).to_le_bytes())
            .collect();
        let mask = create(&mask_bytes, wgpu::BufferUsages::STORAGE);
        let buffers = fields.map(|f| {
            let mut bytes = Vec::with_capacity(count * 8);
            for x in f {
                let v = Ds::from_f64(x / scale);
                bytes.extend_from_slice(&v.hi.to_le_bytes());
                bytes.extend_from_slice(&v.lo.to_le_bytes());
            }
            create(
                &bytes,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            )
        });
        let layout = gpu.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wave layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, true),
            ],
        });
        let bindings = [0, 1].map(|i| {
            gpu.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("wave fields"),
                layout: &layout,
                entries: &[
                    (0, &uniform),
                    (1, &buffers[i]),
                    (2, &buffers[1 - i]),
                    (3, &mask),
                ]
                .map(|(binding, b)| wgpu::BindGroupEntry {
                    binding,
                    resource: b.as_entire_binding(),
                }),
            })
        });
        let pipeline_layout = gpu.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let scope = gpu.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = gpu.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scalar waves"),
            source: shader_source(gpu, include_str!("acoustics.wgsl")),
        });
        let pipeline = gpu.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("advance"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(err) = crate::device::block_on(scope.pop()) {
            return Err(invalid(&format!("scalar wave pipeline failed: {err}")));
        }
        Ok(Self {
            device,
            buffers,
            bindings,
            current: 0,
            count,
            scale,
            pipeline,
            failed: false,
        })
    }
    pub fn advance(&mut self, mut steps: u32) -> Result<(), GpuError> {
        if self.failed {
            return Err(GpuError::Readback("wave solver invalidated".into()));
        }
        self.failed = true;
        while steps > 0 {
            let batch = steps.min(256);
            let mut encoder =
                self.device
                    .wgpu_device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("scalar waves"),
                    });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                for _ in 0..batch {
                    pass.set_bind_group(0, &self.bindings[self.current], &[]);
                    pass.dispatch_workgroups((self.count as u32).div_ceil(128), 1, 1);
                    self.current = 1 - self.current;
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
    pub fn read(&self) -> Result<Vec<f64>, GpuError> {
        if self.failed {
            return Err(GpuError::Readback("wave solver invalidated".into()));
        }
        let data = read_back(
            self.device,
            &self.buffers[self.current],
            self.count as u64 * 8,
        )?;
        data.chunks_exact(2)
            .map(|p| {
                let x = Ds { hi: p[0], lo: p[1] }.to_f64() * self.scale;
                if x.is_finite() {
                    Ok(x)
                } else {
                    Err(GpuError::Readback("non-finite wave".into()))
                }
            })
            .collect()
    }
}

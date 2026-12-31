//! Double-single SSP-RK2 or SSP-RK3 for uniform diffusion with sparse linear
//! reactions.
use crate::float_float::{Ds, shader_source};
use crate::support::{check_workload, read_back, storage_entry};
use crate::{Device, GpuError};
use wgpu::util::DeviceExt;

/// Coefficients per second for one component of a reaction–diffusion system.
#[derive(Debug, Clone, Copy)]
pub struct DiffusionRow<'a> {
    /// D / dx² for each coordinate axis.
    pub rates: [f64; 3],
    /// Spatially constant source.
    pub source: f64,
    /// Pairs of field index and linear source multiplier in the input units.
    pub reactions: &'a [(usize, f64)],
}

/// One dispatch of a time step.
struct Stage {
    pipeline: wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
}

impl Stage {
    fn new(
        gpu: &wgpu::Device,
        entry_point: &str,
        params: &wgpu::Buffer,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        old: Option<&wgpu::Buffer>,
    ) -> Self {
        let mut buffers = vec![(params, true), (input, true), (output, false)];
        buffers.extend(old.map(|old| (old, true)));
        let slots = (0..).zip(&buffers);
        let layout = gpu.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("diffusion layout"),
            entries: &slots
                .clone()
                .map(|(binding, &(_, read_only))| storage_entry(binding, read_only))
                .collect::<Vec<_>>(),
        });
        let bindings = gpu.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("diffusion fields"),
            layout: &layout,
            entries: &slots
                .map(|(binding, (buffer, _))| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect::<Vec<_>>(),
        });
        let pipeline_layout = gpu.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = gpu.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("diffusion"),
            source: shader_source(gpu, include_str!("diffusion.wgsl")),
        });
        let pipeline = gpu.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { pipeline, bindings }
    }
}

/// A field bank resident on the device with one shared predictor buffer.
/// Grids use cell-centred values in x-fastest order. Inactive axes have
/// extent one and must receive zero diffusion number.
pub struct DiffusionStepper<'a> {
    device: &'a Device,
    field: wgpu::Buffer,
    predictor: wgpu::Buffer,
    params: wgpu::Buffer,
    stages: Vec<Stage>,
    shape: [u32; 3],
    periodic: bool,
    mask_offset: u32,
    scales: Vec<f64>,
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

// Pack a cell's six open faces and its own activity into one byte.
// The kernels of all stages share these bytes across all components.
// A vec4<u32> stores 16 cells in the tail of the parameter buffer.
fn pack_region(shape: [usize; 3], periodic: bool, mask: &[bool]) -> Vec<u8> {
    let mut packed = vec![0_u8; mask.len().next_multiple_of(16)];
    for (i, &on) in mask.iter().enumerate() {
        if !on {
            continue;
        }
        let mut bits = 64;
        let mut stride = 1;
        for (axis, n) in shape.into_iter().enumerate() {
            if n > 1 {
                let j = i / stride % n;
                let l = if j > 0 {
                    Some(i - stride)
                } else {
                    periodic.then(|| i + (n - 1) * stride)
                };
                let r = if j + 1 < n {
                    Some(i + stride)
                } else {
                    periodic.then(|| i - (n - 1) * stride)
                };
                if l.is_some_and(|k| mask[k]) {
                    bits |= 1 << (axis * 2);
                }
                if r.is_some_and(|k| mask[k]) {
                    bits |= 2 << (axis * 2);
                }
            }
            stride *= n;
        }
        packed[i] = bits;
    }
    packed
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
        Self::new_many(device, shape, periodic, &[(values, source_scale)])
    }

    /// Upload a set of components once in field-major order. Each component
    /// has its own magnitude scale to preserve precision across different units.
    pub fn new_many(
        device: &'a Device,
        shape: [usize; 3],
        periodic: bool,
        fields: &[(&[f64], f64)],
    ) -> Result<Self, GpuError> {
        Self::new_many_with_mask(device, shape, periodic, fields, None)
    }

    /// Upload a shared, static region along with the fields. A false cell
    /// has a zero placeholder and exchanges no flux, even across periodic
    /// seams. The precomputed six-face connectivity remains resident on
    /// the device until the solver is dropped.
    pub fn new_many_with_mask(
        device: &'a Device,
        shape: [usize; 3],
        periodic: bool,
        fields: &[(&[f64], f64)],
        mask: Option<&[bool]>,
    ) -> Result<Self, GpuError> {
        let n = fields.len();
        let cells = shape
            .iter()
            .try_fold(1usize, |a, &n| a.checked_mul(n))
            .filter(|&m| m > 0 && (1..=256).contains(&n) && m <= 16_777_216 / n)
            .ok_or_else(|| invalid("invalid diffusion grid or component count"))?;
        if mask.is_some_and(|m| m.len() != cells || !m.contains(&true)) {
            return Err(invalid(
                "expected a nonempty active region covering the grid",
            ));
        }
        let mask = mask.filter(|m| m.contains(&false));
        let count = cells * n;
        let mut scales = Vec::with_capacity(n);
        for &(values, source_scale) in fields {
            if values.len() != cells
                || !source_scale.is_finite()
                || !values.iter().all(|v| v.is_finite())
            {
                return Err(invalid(
                    "expected finite initial fields and forcing on a common grid",
                ));
            }
            let scale = values
                .iter()
                .enumerate()
                .filter(|(i, _)| mask.is_none_or(|m| m[*i]))
                .fold(source_scale.abs(), |s, (_, v)| s.max(v.abs()));
            scales.push(if scale == 0. { 1. } else { scale });
        }
        let threads = (count as u32).div_ceil(128);
        // The WGSL index uses a fixed width of 8192 × 128 for large fields.
        let groups = [threads.min(8192), threads.div_ceil(8192), 1];
        let gpu = device.wgpu_device();
        let size = count as u64 * 8;
        // Two header vectors, three vectors per row and at most n reaction
        // entries per row. Only the populated prefix is sent on each batch.
        let prefix_size = ((2 + 3 * n + n * n) * 16) as u64;
        let params_size = prefix_size + mask.map_or(0, |m| m.len().next_multiple_of(16) as u64);
        check_workload(
            &gpu.limits(),
            "diffusion",
            3,
            size.max(params_size),
            groups,
            [128, 1, 1],
        )?;
        let mut data = Vec::with_capacity(size as usize);
        for (&(values, _), &scale) in fields.iter().zip(&scales) {
            for (i, &value) in values.iter().enumerate() {
                let value = if mask.is_some_and(|m| !m[i]) {
                    0.
                } else {
                    value
                };
                let d = encode(value / scale)?;
                if value != 0. && d.hi == 0. {
                    return Err(invalid("initial field underflows double-single range"));
                }
                data.extend_from_slice(&d.hi.to_le_bytes());
                data.extend_from_slice(&d.lo.to_le_bytes());
            }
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
        let params = gpu.create_buffer(&wgpu::BufferDescriptor {
            label: Some("diffusion constants"),
            size: params_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mask_offset = if let Some(active) = mask {
            let packed = pack_region(shape, periodic, active);
            device.queue().write_buffer(&params, prefix_size, &packed);
            // Relative to the runtime-sized array after the two header vectors.
            (prefix_size / 16 - 2) as u32
        } else {
            0
        };
        let stages = vec![
            Stage::new(gpu, "predict", &params, &field, &predictor, None),
            Stage::new(gpu, "correct", &params, &predictor, &field, None),
        ];
        if let Some(err) = crate::device::block_on(scope.pop()) {
            return Err(invalid(&format!("diffusion pipeline failed: {err}")));
        }
        Ok(Self {
            device,
            field,
            predictor,
            params,
            stages,
            shape: shape.map(|v| v as u32),
            periodic,
            mask_offset,
            scales,
            groups,
            failed: false,
        })
    }

    /// Take three stages per step (SSP-RK3) instead of two. Reactions that
    /// feed back between fields need this: they can oscillate without
    /// damping, which two stages amplify at any step size.
    pub fn with_three_stages(mut self) -> Result<Self, GpuError> {
        let gpu = self.device.wgpu_device();
        let size = self.field.size();
        check_workload(
            &gpu.limits(),
            "diffusion",
            4,
            size,
            self.groups,
            [128, 1, 1],
        )?;
        let scope = gpu.push_error_scope(wgpu::ErrorFilter::Validation);
        let middle = gpu.create_buffer(&wgpu::BufferDescriptor {
            label: Some("diffusion middle stage"),
            size,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let (params, field, predictor) = (&self.params, &self.field, &self.predictor);
        self.stages = vec![
            Stage::new(gpu, "predict", params, field, predictor, None),
            Stage::new(gpu, "middle", params, predictor, &middle, Some(field)),
            Stage::new(gpu, "finish", params, &middle, field, None),
        ];
        if let Some(err) = crate::device::block_on(scope.pop()) {
            return Err(invalid(&format!("diffusion pipeline failed: {err}")));
        }
        Ok(self)
    }

    /// Advance by `steps` with per-axis numbers D dt / dx² and source
    /// increment S dt. Enforce the explicit outflow limit before dispatch.
    pub fn advance(
        &mut self,
        numbers: [f64; 3],
        increment: f64,
        steps: u32,
    ) -> Result<(), GpuError> {
        self.advance_many(
            &[DiffusionRow {
                rates: numbers,
                source: increment,
                reactions: &[],
            }],
            1.,
            steps,
        )
    }

    /// Advance all components synchronously. The caller must choose a step
    /// stable for its reactions. The diffusion CFL is checked for each row.
    pub fn advance_many(
        &mut self,
        rows: &[DiffusionRow<'_>],
        dt: f64,
        mut steps: u32,
    ) -> Result<(), GpuError> {
        self.check_state()?;
        let n = self.scales.len();
        if rows.len() != n || !dt.is_finite() || dt <= 0. {
            return Err(invalid(
                "expected one row per component and positive finite timestep",
            ));
        }
        let mut words = vec![0u32; 8 + 12 * n];
        words[..3].copy_from_slice(&self.shape);
        words[3] = u32::from(self.periodic);
        words[4] = 1_f32.to_bits();
        words[5] = self.shape.iter().product();
        words[6] = self.mask_offset;
        for (j, row) in rows.iter().enumerate() {
            let offset = 8 + 12 * j;
            let mut outflow = 0.;
            for (axis, &rate) in row.rates.iter().enumerate() {
                let number = rate * dt;
                let width = self.shape[axis];
                if rate < 0. || (width == 1 && rate != 0.) || (number == 0. && rate != 0.) {
                    return Err(invalid("invalid diffusion number"));
                }
                outflow += number * if width == 2 && !self.periodic { 1. } else { 2. };
                let d = encode(number)?;
                words[offset + axis] = d.hi.to_bits();
                words[offset + axis + 4] = d.lo.to_bits();
            }
            if outflow > 1. + 16. * f64::EPSILON {
                return Err(invalid("diffusion step exceeds CFL limit"));
            }
            let force = encode((row.source * dt) / self.scales[j])?;
            if row.source != 0. && force.hi == 0. {
                return Err(invalid("forcing underflows double-single range"));
            }
            words[offset + 3] = force.hi.to_bits();
            words[offset + 7] = force.lo.to_bits();
            if row.reactions.len() > n {
                return Err(invalid("reaction row exceeds component count"));
            }
            words[offset + 8] = ((words.len() - 8) / 4) as u32;
            for &(i, c) in row.reactions {
                if i >= n {
                    return Err(invalid("reaction field index out of range"));
                }
                let a = encode((c * dt) * (self.scales[i] / self.scales[j]))?;
                if c != 0. && a.hi == 0. {
                    return Err(invalid("reaction underflows double-single range"));
                }
                words.extend_from_slice(&[i as u32, a.hi.to_bits(), a.lo.to_bits(), 0]);
            }
            words[offset + 9] = ((words.len() - 8) / 4) as u32;
        }
        self.failed = true;
        let bytes: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        self.device.queue().write_buffer(&self.params, 0, &bytes);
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
                    for stage in &self.stages {
                        pass.set_pipeline(&stage.pipeline);
                        pass.set_bind_group(0, &stage.bindings, &[]);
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

    /// Copy the current full step to the host for a single field.
    pub fn read(&self) -> Result<Vec<f64>, GpuError> {
        if self.scales.len() != 1 {
            return Err(invalid("use read_many for multiple fields"));
        }
        Ok(self.read_many()?.pop().unwrap())
    }

    /// Read all components with one transfer after a complete step.
    pub fn read_many(&self) -> Result<Vec<Vec<f64>>, GpuError> {
        self.check_state()?;
        let data = read_back(self.device, &self.field, self.field.size())?;
        data.chunks_exact(data.len() / self.scales.len())
            .zip(&self.scales)
            .map(|(values, scale)| {
                values
                    .chunks_exact(2)
                    .map(|p| {
                        let x = Ds { hi: p[0], lo: p[1] }.to_f64() * scale;
                        if x.is_finite() {
                            Ok(x)
                        } else {
                            Err(GpuError::Readback("non-finite diffusion result".into()))
                        }
                    })
                    .collect()
            })
            .collect()
    }
}

//! Double-single five-point stencil runner.
//!
//! The field is held as two `f32` planes, `hi` and `lo`, whose sum carries the
//! value at roughly 45-48 bits of mantissa. Every step issues two dispatches
//! with no device-wide barrier between them:
//!
//! 1. `hi_pass` evaluates the stencil over the high plane in double-single
//!    arithmetic and writes `(hi, lo)` of the result.
//! 2. `lo_pass` adds the linear contribution of the low plane.
//!
//! The pair is ping-ponged, so a step costs 2 dispatches and 8 bytes per cell
//! of state instead of the plain `f32` path's 1 dispatch and 4 bytes.

use crate::audit::{AuditedStencil, DriftReport, run_audit};
use crate::device::{Device, GpuError};
use crate::float_float::{Ds, WGSL as DS_WGSL};
use crate::stencil::{Boundary, Grid};
use crate::support::{
    check_grid, field_buffer, params_buffer, read_back, storage_entry, uniform_entry,
};

const KERNEL: &str = include_str!("stencil_ds.wgsl");

/// A GPU-resident double-single stencil solver.
pub struct DsStencilSolver<'a> {
    device: &'a Device,
    grid: Grid,
    boundary: Boundary,
    hi_pipeline: wgpu::ComputePipeline,
    lo_pipeline: wgpu::ComputePipeline,
    bind_groups: [wgpu::BindGroup; 2],
    hi: [wgpu::Buffer; 2],
    lo: [wgpu::Buffer; 2],
    current: usize,
}

impl<'a> DsStencilSolver<'a> {
    /// Compiles both passes and allocates the ping-pong hi/lo planes.
    pub fn new(device: &'a Device, grid: Grid, boundary: Boundary) -> Result<Self, GpuError> {
        check_grid(device, grid, 4)?;

        let wgpu_device = device.wgpu_device();
        let hi = [
            field_buffer(device, "physis ds hi A", grid),
            field_buffer(device, "physis ds hi B", grid),
        ];
        let lo = [
            field_buffer(device, "physis ds lo A", grid),
            field_buffer(device, "physis ds lo B", grid),
        ];
        let params = params_buffer(device, "physis ds params", grid, boundary);

        let layout = wgpu_device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("physis ds bind group layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
            ],
        });
        let pipeline_layout = wgpu_device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("physis ds pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = wgpu_device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("physis ds stencil kernel"),
            source: wgpu::ShaderSource::Wgsl(format!("{DS_WGSL}\n{KERNEL}").into()),
        });
        let make_pipeline = |label: &str, entry_point: &str| {
            wgpu_device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let hi_pipeline = make_pipeline("physis ds hi pipeline", "hi_pass");
        let lo_pipeline = make_pipeline("physis ds lo pipeline", "lo_pass");

        let make_bind_group = |source: usize, target: usize| {
            wgpu_device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("physis ds bind group"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: hi[source].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: lo[source].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: hi[target].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: lo[target].as_entire_binding(),
                    },
                ],
            })
        };
        let bind_groups = [make_bind_group(0, 1), make_bind_group(1, 0)];

        Ok(Self {
            device,
            grid,
            boundary,
            hi_pipeline,
            lo_pipeline,
            bind_groups,
            hi,
            lo,
            current: 0,
        })
    }

    /// The grid this solver operates on.
    #[must_use]
    pub fn grid(&self) -> Grid {
        self.grid
    }

    /// The boundary condition applied at the halo.
    #[must_use]
    pub fn boundary(&self) -> Boundary {
        self.boundary
    }

    /// Uploads a haloed `f64` field, splitting each value into `(hi, lo)`.
    pub fn upload_f64(&mut self, field: &[f64]) -> Result<(), GpuError> {
        let pairs: Vec<Ds> = field.iter().map(|&v| Ds::from_f64(v)).collect();
        self.upload_ds(&pairs)
    }

    /// Uploads a haloed `f32` field with an empty low plane.
    pub fn upload_f32(&mut self, field: &[f32]) -> Result<(), GpuError> {
        let pairs: Vec<Ds> = field.iter().map(|&v| Ds::from_f32(v)).collect();
        self.upload_ds(&pairs)
    }

    /// Uploads an explicit haloed `(hi, lo)` field.
    pub fn upload_ds(&mut self, field: &[Ds]) -> Result<(), GpuError> {
        if field.len() != self.grid.len() {
            return Err(GpuError::InvalidConfig(format!(
                "field has {} elements, grid needs {}",
                field.len(),
                self.grid.len()
            )));
        }
        let hi_bytes: Vec<u8> = field.iter().flat_map(|v| v.hi.to_le_bytes()).collect();
        let lo_bytes: Vec<u8> = field.iter().flat_map(|v| v.lo.to_le_bytes()).collect();
        for buffer in &self.hi {
            self.device.queue().write_buffer(buffer, 0, &hi_bytes);
        }
        for buffer in &self.lo {
            self.device.queue().write_buffer(buffer, 0, &lo_bytes);
        }
        self.current = 0;
        Ok(())
    }

    /// Dispatches both passes `iterations` times and waits for completion.
    pub fn step(&mut self, iterations: u32) -> Result<(), GpuError> {
        if iterations == 0 {
            return Ok(());
        }
        let (groups_x, groups_y) = self.grid.dispatch_groups();
        let mut encoder =
            self.device
                .wgpu_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("physis ds stencil encoder"),
                });
        for _ in 0..iterations {
            for pipeline in [&self.hi_pipeline, &self.lo_pipeline] {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("physis ds stencil pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.bind_groups[self.current], &[]);
                pass.dispatch_workgroups(groups_x, groups_y, 1);
            }
            self.current ^= 1;
        }
        self.device.queue().submit(Some(encoder.finish()));
        self.device.wait()
    }

    /// Copies the current `hi` and `lo` planes back to the host.
    pub fn read_planes(&self) -> Result<(Vec<f32>, Vec<f32>), GpuError> {
        let byte_len = (self.grid.len() as u64) * 4;
        let hi = read_back(self.device, &self.hi[self.current], byte_len)?;
        let lo = read_back(self.device, &self.lo[self.current], byte_len)?;
        Ok((hi, lo))
    }

    /// Copies the field back, recombining each pair into an `f64`.
    pub fn read_f64(&self) -> Result<Vec<f64>, GpuError> {
        let (hi, lo) = self.read_planes()?;
        Ok(hi
            .iter()
            .zip(&lo)
            .map(|(&h, &l)| f64::from(h) + f64::from(l))
            .collect())
    }

    /// Advances `steps`, reading back every `bucket_steps` and auditing the
    /// conserved quantity in `f64` on the host.
    ///
    /// With [`Boundary::Reflective`] the discrete sum is exactly conserved, so
    /// the reported drift is the accumulated arithmetic error of the pair.
    pub fn run_audited(&mut self, steps: u32, bucket_steps: u32) -> Result<DriftReport, GpuError> {
        run_audit(self, self.grid, steps, bucket_steps)
    }
}

impl AuditedStencil for DsStencilSolver<'_> {
    fn audit_step(&mut self, steps: u32) -> Result<(), GpuError> {
        self.step(steps)
    }

    fn audit_field(&self) -> Result<Vec<f64>, GpuError> {
        self.read_f64()
    }
}

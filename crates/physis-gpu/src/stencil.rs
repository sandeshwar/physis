//! 2D five-point stencil: WGSL kernel, GPU runner and CPU reference.

use std::sync::mpsc;

use crate::device::{Device, GpuError};

/// Diffusivity used by both the GPU kernel and the CPU reference.
pub const STENCIL_ALPHA: f32 = 0.1;

/// Compute workgroup extent; must match `@workgroup_size` in `kernel.wgsl`.
const WORKGROUP: u32 = 8;

const KERNEL: &str = include_str!("kernel.wgsl");

/// A cell-centred 2D grid with a one-cell halo on every side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    width: u32,
    height: u32,
}

impl Grid {
    /// Creates a grid with the given number of interior cells per axis.
    pub fn new(width: u32, height: u32) -> Result<Self, GpuError> {
        if width == 0 || height == 0 {
            return Err(GpuError::InvalidConfig(
                "grid width and height must be positive".to_owned(),
            ));
        }
        Ok(Self { width, height })
    }

    /// Interior width in cells.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Interior height in cells.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Number of cells per row including both halo cells.
    #[must_use]
    pub fn stride(&self) -> u32 {
        self.width + 2
    }

    /// Total number of `f32` elements in the haloed field.
    #[must_use]
    pub fn len(&self) -> usize {
        ((self.width as u64 + 2) * (self.height as u64 + 2)) as usize
    }

    /// True when the grid has no interior cells, which cannot happen.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Number of interior cells.
    #[must_use]
    pub fn cells(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    /// Buffer offset of interior cell `(x, y)`.
    #[must_use]
    pub fn index(&self, x: u32, y: u32) -> usize {
        (y as usize + 1) * self.stride() as usize + (x as usize + 1)
    }

    fn dispatch_groups(&self) -> (u32, u32) {
        (
            self.width.div_ceil(WORKGROUP),
            self.height.div_ceil(WORKGROUP),
        )
    }
}

/// Fills a haloed field with a smooth, non-negative test pattern.
#[must_use]
pub fn smooth_field(grid: Grid) -> Vec<f32> {
    let mut field = vec![0.0; grid.len()];
    let pi = std::f64::consts::PI;
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let u = (f64::from(x) + 0.5) / f64::from(grid.width()) * pi;
            let v = (f64::from(y) + 0.5) / f64::from(grid.height()) * pi;
            let value = 0.75 + 0.2 * u.sin() * v.cos() + 0.05 * (2.0 * u).cos();
            field[grid.index(x, y)] = value as f32;
        }
    }
    field
}

/// Runs the identical stencil in `f64` on the CPU.
///
/// The input is the haloed initial field; halo cells stay zero so the
/// boundary condition matches the GPU kernel.
#[must_use]
pub fn cpu_reference(field: &[f32], grid: Grid, iterations: u32) -> Vec<f64> {
    assert_eq!(field.len(), grid.len(), "field length must match grid");
    let alpha = f64::from(STENCIL_ALPHA);
    let stride = grid.stride() as usize;
    let mut current: Vec<f64> = field.iter().map(|&v| f64::from(v)).collect();
    let mut next = current.clone();

    for _ in 0..iterations {
        for y in 0..grid.height() {
            for x in 0..grid.width() {
                let index = grid.index(x, y);
                let centre = current[index];
                let neighbours = current[index - 1]
                    + current[index + 1]
                    + current[index - stride]
                    + current[index + stride];
                next[index] = centre + alpha * (neighbours - 4.0 * centre);
            }
        }
        std::mem::swap(&mut current, &mut next);
    }
    current
}

/// Maximum element-wise relative error over the interior cells.
#[must_use]
pub fn max_relative_error(gpu: &[f32], reference: &[f64], grid: Grid) -> f64 {
    assert_eq!(gpu.len(), grid.len(), "GPU field length must match grid");
    assert_eq!(
        reference.len(),
        grid.len(),
        "reference field length must match grid"
    );
    let mut worst = 0.0_f64;
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let index = grid.index(x, y);
            let expected = reference[index];
            let difference = (f64::from(gpu[index]) - expected).abs();
            let scale = expected.abs().max(1.0e-6);
            worst = worst.max(difference / scale);
        }
    }
    worst
}

/// A GPU-resident stencil solver with ping-pong storage buffers.
pub struct StencilSolver<'a> {
    device: &'a Device,
    grid: Grid,
    pipeline: wgpu::ComputePipeline,
    bind_groups: [wgpu::BindGroup; 2],
    buffers: [wgpu::Buffer; 2],
    current: usize,
}

impl<'a> StencilSolver<'a> {
    /// Compiles the kernel and allocates buffers for `grid`.
    pub fn new(device: &'a Device, grid: Grid) -> Result<Self, GpuError> {
        let limits = device.limits();
        let buffer_bytes = (grid.len() as u64) * 4;
        if buffer_bytes > limits.max_storage_buffer_binding_size {
            return Err(GpuError::LimitExceeded(format!(
                "field needs {buffer_bytes} bytes but max storage binding is {} bytes",
                limits.max_storage_buffer_binding_size
            )));
        }
        if buffer_bytes > limits.max_buffer_size {
            return Err(GpuError::LimitExceeded(format!(
                "field needs {buffer_bytes} bytes but max buffer size is {} bytes",
                limits.max_buffer_size
            )));
        }
        let (groups_x, groups_y) = grid.dispatch_groups();
        let max_groups = limits.max_compute_workgroups_per_dimension;
        if groups_x > max_groups || groups_y > max_groups {
            return Err(GpuError::LimitExceeded(format!(
                "dispatch of {groups_x}x{groups_y} workgroups exceeds {max_groups} per axis"
            )));
        }

        let wgpu_device = device.wgpu_device();
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let buffers = [
            wgpu_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("physis stencil A"),
                size: buffer_bytes,
                usage,
                mapped_at_creation: false,
            }),
            wgpu_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("physis stencil B"),
                size: buffer_bytes,
                usage,
                mapped_at_creation: false,
            }),
        ];

        let mut params_data = [0_u8; 16];
        params_data[0..4].copy_from_slice(&grid.width().to_le_bytes());
        params_data[4..8].copy_from_slice(&grid.height().to_le_bytes());
        params_data[8..12].copy_from_slice(&grid.stride().to_le_bytes());
        params_data[12..16].copy_from_slice(&STENCIL_ALPHA.to_le_bytes());
        let params = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis stencil params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        device.queue().write_buffer(&params, 0, &params_data);

        let layout = wgpu_device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("physis stencil bind group layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
        });

        let pipeline_layout = wgpu_device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("physis stencil pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = wgpu_device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("physis stencil kernel"),
            source: wgpu::ShaderSource::Wgsl(KERNEL.into()),
        });
        let pipeline = wgpu_device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("physis stencil pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let make_bind_group = |source: &wgpu::Buffer, target: &wgpu::Buffer| {
            wgpu_device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("physis stencil bind group"),
                layout: &layout,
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
                        resource: target.as_entire_binding(),
                    },
                ],
            })
        };
        let bind_groups = [
            make_bind_group(&buffers[0], &buffers[1]),
            make_bind_group(&buffers[1], &buffers[0]),
        ];

        Ok(Self {
            device,
            grid,
            pipeline,
            bind_groups,
            buffers,
            current: 0,
        })
    }

    /// The grid this solver operates on.
    #[must_use]
    pub fn grid(&self) -> Grid {
        self.grid
    }

    /// Uploads a haloed initial field into both ping-pong buffers.
    pub fn upload(&mut self, field: &[f32]) -> Result<(), GpuError> {
        if field.len() != self.grid.len() {
            return Err(GpuError::InvalidConfig(format!(
                "field has {} elements, grid needs {}",
                field.len(),
                self.grid.len()
            )));
        }
        let bytes: Vec<u8> = field.iter().flat_map(|v| v.to_le_bytes()).collect();
        for buffer in &self.buffers {
            self.device.queue().write_buffer(buffer, 0, &bytes);
        }
        self.current = 0;
        Ok(())
    }

    /// Dispatches the stencil `iterations` times and waits for completion.
    pub fn step(&mut self, iterations: u32) -> Result<(), GpuError> {
        if iterations == 0 {
            return Ok(());
        }
        let (groups_x, groups_y) = self.grid.dispatch_groups();
        let mut encoder =
            self.device
                .wgpu_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("physis stencil encoder"),
                });
        for _ in 0..iterations {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("physis stencil pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.bind_groups[self.current], &[]);
                pass.dispatch_workgroups(groups_x, groups_y, 1);
            }
            self.current ^= 1;
        }
        self.device.queue().submit(Some(encoder.finish()));
        self.device.wait()
    }

    /// Copies the current field back to the host.
    pub fn read(&self) -> Result<Vec<f32>, GpuError> {
        let buffer = &self.buffers[self.current];
        let byte_len = (self.grid.len() as u64) * 4;
        let staging = self
            .device
            .wgpu_device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("physis stencil readback"),
                size: byte_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        let mut encoder =
            self.device
                .wgpu_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("physis stencil readback encoder"),
                });
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, byte_len);
        self.device.queue().submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (sender, receiver) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.device.wait()?;
        receiver
            .recv()
            .map_err(|err| GpuError::Readback(err.to_string()))?
            .map_err(|err| GpuError::Readback(err.to_string()))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|err| GpuError::Readback(err.to_string()))?;
        let field = mapped
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        drop(mapped);
        staging.unmap();
        Ok(field)
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(16),
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

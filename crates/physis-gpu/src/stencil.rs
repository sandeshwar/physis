//! 2D five-point stencil: WGSL kernel, GPU runner and CPU reference.

use crate::audit::{AuditedStencil, DriftReport, run_audit};
use crate::device::{Device, GpuError};
use crate::support::{
    check_grid, field_buffer, params_buffer, read_back, storage_entry, uniform_entry,
};

/// Diffusivity used by both the GPU kernel and the CPU reference.
pub const STENCIL_ALPHA: f32 = 0.1;

/// Compute workgroup extent; must match `@workgroup_size` in `kernel.wgsl`.
const WORKGROUP: u32 = 8;

const KERNEL: &str = include_str!("kernel.wgsl");

/// Boundary condition applied through the one-cell halo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Boundary {
    /// Halo cells stay zero, so the field leaks out of the domain.
    #[default]
    Dirichlet,
    /// Ghost cells mirror the adjacent interior cell. The discrete sum is then
    /// exactly conserved, which makes it the right mode for a drift audit.
    Reflective,
}

impl Boundary {
    /// Numeric code shared with the WGSL kernels.
    #[must_use]
    pub fn code(self) -> u32 {
        match self {
            Self::Dirichlet => 0,
            Self::Reflective => 1,
        }
    }

    /// Neighbour index for the CPU reference, replicating the kernel's clamp.
    fn neighbour(self, x: u32, y: u32, dx: i64, dy: i64, grid: Grid) -> u32 {
        let (mut nx, mut ny) = (i64::from(x) + dx, i64::from(y) + dy);
        if self == Self::Reflective {
            nx = nx.clamp(0, i64::from(grid.width) - 1);
            ny = ny.clamp(0, i64::from(grid.height) - 1);
        }
        ((ny + 1) * i64::from(grid.stride()) + (nx + 1)) as u32
    }
}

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
        crate::support::check_grid_shape(&[width, height])?;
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

    pub(crate) fn dispatch_groups(&self) -> (u32, u32) {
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
/// boundary condition matches the `Dirichlet` GPU kernel.
#[must_use]
pub fn cpu_reference(field: &[f32], grid: Grid, iterations: u32) -> Vec<f64> {
    cpu_reference_with(field, grid, iterations, Boundary::Dirichlet)
}

/// Runs the stencil in `f64` on the CPU with an explicit boundary condition.
///
/// This is the precision oracle used by every GPU accuracy check, not a
/// fallback executor.
#[must_use]
pub fn cpu_reference_with(
    field: &[f32],
    grid: Grid,
    iterations: u32,
    boundary: Boundary,
) -> Vec<f64> {
    assert_eq!(field.len(), grid.len(), "field length must match grid");
    let alpha = f64::from(STENCIL_ALPHA);
    let mut current: Vec<f64> = field.iter().map(|&v| f64::from(v)).collect();
    let mut next = current.clone();

    for _ in 0..iterations {
        for y in 0..grid.height() {
            for x in 0..grid.width() {
                let index = grid.index(x, y);
                let centre = current[index];
                let neighbours = [(-1, 0), (1, 0), (0, -1), (0, 1)]
                    .iter()
                    .map(|&(dx, dy)| current[boundary.neighbour(x, y, dx, dy, grid) as usize])
                    .sum::<f64>();
                next[index] = centre + alpha * (neighbours - 4.0 * centre);
            }
        }
        std::mem::swap(&mut current, &mut next);
    }
    current
}

/// Same as [`cpu_reference_with`] but over an `f64` initial field.
///
/// Used to seed the double-single path from a reference-quality field: the
/// GPU comparison then isolates the kernel's arithmetic from the `f32` rounding
/// of the initial condition.
#[must_use]
pub fn cpu_reference_f64(
    field: &[f64],
    grid: Grid,
    iterations: u32,
    boundary: Boundary,
) -> Vec<f64> {
    assert_eq!(field.len(), grid.len(), "field length must match grid");
    let alpha = f64::from(STENCIL_ALPHA);
    let mut current = field.to_vec();
    let mut next = current.clone();

    for _ in 0..iterations {
        for y in 0..grid.height() {
            for x in 0..grid.width() {
                let index = grid.index(x, y);
                let centre = current[index];
                let neighbours = [(-1, 0), (1, 0), (0, -1), (0, 1)]
                    .iter()
                    .map(|&(dx, dy)| current[boundary.neighbour(x, y, dx, dy, grid) as usize])
                    .sum::<f64>();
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

/// Maximum element-wise relative error between two `f64` interior fields.
#[must_use]
pub fn max_relative_error_f64(gpu: &[f64], reference: &[f64], grid: Grid) -> f64 {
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
            let scale = expected.abs().max(1.0e-6);
            worst = worst.max((gpu[index] - expected).abs() / scale);
        }
    }
    worst
}

/// A GPU-resident stencil solver with ping-pong storage buffers.
pub struct StencilSolver<'a> {
    device: &'a Device,
    grid: Grid,
    boundary: Boundary,
    pipeline: wgpu::ComputePipeline,
    bind_groups: [wgpu::BindGroup; 2],
    buffers: [wgpu::Buffer; 2],
    current: usize,
}

impl<'a> StencilSolver<'a> {
    /// Compiles the kernel and allocates buffers for `grid` with a zero halo.
    pub fn new(device: &'a Device, grid: Grid) -> Result<Self, GpuError> {
        Self::with_boundary(device, grid, Boundary::Dirichlet)
    }

    /// Compiles the kernel and allocates buffers for `grid`.
    pub fn with_boundary(
        device: &'a Device,
        grid: Grid,
        boundary: Boundary,
    ) -> Result<Self, GpuError> {
        check_grid(device, grid, 4, 2)?;

        let wgpu_device = device.wgpu_device();
        let buffers = [
            field_buffer(device, "physis stencil A", grid),
            field_buffer(device, "physis stencil B", grid),
        ];
        let params = params_buffer(device, "physis stencil params", grid, boundary);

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
            boundary,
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

    /// The boundary condition applied at the halo.
    #[must_use]
    pub fn boundary(&self) -> Boundary {
        self.boundary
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
        read_back(
            self.device,
            &self.buffers[self.current],
            (self.grid.len() as u64) * 4,
        )
    }

    /// Advances `steps`, reading back every `bucket_steps` to audit the
    /// conserved quantity in `f64` on the host.
    ///
    /// Only meaningful with [`Boundary::Reflective`], where the discrete sum is
    /// exactly conserved and any drift is arithmetic error.
    pub fn run_audited(&mut self, steps: u32, bucket_steps: u32) -> Result<DriftReport, GpuError> {
        run_audit(self, self.grid, steps, bucket_steps)
    }
}

impl AuditedStencil for StencilSolver<'_> {
    fn audit_step(&mut self, steps: u32) -> Result<(), GpuError> {
        self.step(steps)
    }

    fn audit_field(&self) -> Result<Vec<f64>, GpuError> {
        Ok(self.read()?.into_iter().map(f64::from).collect())
    }
}

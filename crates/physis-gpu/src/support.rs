//! Small helpers shared by the `f32` and double-single stencil runners.

use std::sync::mpsc;

use crate::device::{Device, GpuError};
use crate::stencil::{Boundary, Grid, STENCIL_ALPHA};

/// Size of the kernel parameter block: `(width, height, stride, boundary)` and
/// `(alpha, 0, 0, 0)`, i.e. two `vec4`s.
pub(crate) const PARAMS_BYTES: u64 = 32;

/// Keep pending readbacks bounded on long runs. A timed batch also needs a
/// timestamp query set, which Metal limits to a small pool.
pub(crate) const MAX_PENDING_BATCHES: usize = 8;

/// Each dynamic offset must be a multiple of the device alignment, even
/// when a single uniform block is larger than that alignment.
pub(crate) fn uniform_stride(bytes: u64, alignment: u32) -> u64 {
    bytes.next_multiple_of(u64::from(alignment))
}

#[test]
fn dynamic_uniform_blocks_respect_the_adapter_alignment() {
    assert_eq!(uniform_stride(48, 32), 64);
    assert_eq!(uniform_stride(48, 16), 48);
    assert_eq!(uniform_stride(224, 64), 256);
    assert_eq!(uniform_stride(64, 256), 256);
}

/// Check a pipeline's entire storage binding count before wgpu builds its layout.
pub(crate) fn check_storage_buffers(
    kernel: &str,
    required: u32,
    available: u32,
) -> Result<(), GpuError> {
    if available < required {
        return Err(GpuError::LimitExceeded(format!(
            "{kernel} needs {required} storage buffers per shader stage, device supports {available}"
        )));
    }
    Ok(())
}

/// Haloed fields and staggered face arrays are indexed by u32 in WGSL.
/// Reject oversized grids before any host or device arithmetic can wrap.
pub(crate) fn check_grid_shape(extents: &[u32]) -> Result<(), GpuError> {
    extents
        .iter()
        .try_fold(1_u32, |len, extent| len.checked_mul(extent.checked_add(2)?))
        .ok_or_else(|| {
            GpuError::InvalidConfig("haloed grid exceeds 32-bit shader indexing".to_owned())
        })?;
    Ok(())
}

#[test]
fn grid_rejects_overflow_in_halo_and_volume() {
    use crate::grid3d::Grid3D;
    assert!(Grid::new(u32::MAX, 1).is_err());
    assert!(Grid::new(65534, 65534).is_err());
    assert!(Grid::new(65533, 65533).is_ok());
    assert!(Grid3D::new(1, 1, u32::MAX).is_err());
    assert!(Grid3D::cube(2048).is_err());
    assert!(Grid3D::cube(1024).is_ok());
}

/// Compare the largest individual allocation and binding to the device
/// limits. Storage planes are separate buffers, each limited independently.
pub(crate) fn check_workload(
    limits: &wgpu::Limits,
    kernel: &str,
    storage_buffers: u32,
    buffer_bytes: u64,
    groups: [u32; 3],
    workgroup: [u32; 3],
) -> Result<(), GpuError> {
    check_storage_buffers(
        kernel,
        storage_buffers,
        limits.max_storage_buffers_per_shader_stage,
    )?;
    let max_bytes = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    if buffer_bytes > max_bytes {
        return Err(GpuError::LimitExceeded(format!(
            "{kernel} needs a {buffer_bytes} byte field, device supports {max_bytes} bytes per storage buffer"
        )));
    }
    let max_groups = limits.max_compute_workgroups_per_dimension;
    if groups.iter().any(|&count| count > max_groups) {
        return Err(GpuError::LimitExceeded(format!(
            "{kernel} dispatch of {groups:?} workgroups exceeds {max_groups} per axis"
        )));
    }
    let [x, y, z] = workgroup;
    if x > limits.max_compute_workgroup_size_x
        || y > limits.max_compute_workgroup_size_y
        || z > limits.max_compute_workgroup_size_z
        || x * y * z > limits.max_compute_invocations_per_workgroup
    {
        return Err(GpuError::LimitExceeded(format!(
            "{kernel} workgroup of {workgroup:?} exceeds device limits"
        )));
    }
    Ok(())
}

/// All 2D transport and stencil kernels use an 8x8 workgroup.
pub(crate) fn check_grid(
    device: &Device,
    grid: Grid,
    bytes_per_cell: u64,
    storage_buffers: u32,
) -> Result<(), GpuError> {
    let (groups_x, groups_y) = grid.dispatch_groups();
    check_workload(
        &device.wgpu_device().limits(),
        "2D grid",
        storage_buffers,
        grid.len() as u64 * bytes_per_cell,
        [groups_x, groups_y, 1],
        [8, 8, 1],
    )
}

#[test]
fn workload_checks_individual_fields_and_dispatch_limits() {
    let limits = wgpu::Limits {
        max_storage_buffers_per_shader_stage: 9,
        max_storage_buffer_binding_size: 1024,
        max_buffer_size: 2048,
        max_compute_workgroups_per_dimension: 8,
        max_compute_workgroup_size_x: 128,
        ..Default::default()
    };
    let check = |buffers, bytes, groups, threads| {
        check_workload(
            &limits,
            "test",
            buffers,
            bytes,
            [groups, 1, 1],
            [threads, 1, 1],
        )
    };
    assert!(check(9, 1024, 8, 128).is_ok());
    assert!(check(9, 2048, 8, 128).is_err());
    assert!(check(12, 1024, 8, 128).is_err());
    assert!(check(9, 1024, 9, 128).is_err());
    assert!(check(9, 1024, 8, 256).is_err());
}

/// Encodes the kernel uniform block for `grid` and `boundary`.
pub(crate) fn params_bytes(
    grid: Grid,
    boundary: Boundary,
    alpha: f32,
) -> [u8; PARAMS_BYTES as usize] {
    let mut data = [0_u8; PARAMS_BYTES as usize];
    data[0..4].copy_from_slice(&grid.width().to_le_bytes());
    data[4..8].copy_from_slice(&grid.height().to_le_bytes());
    data[8..12].copy_from_slice(&grid.stride().to_le_bytes());
    data[12..16].copy_from_slice(&boundary.code().to_le_bytes());
    data[16..20].copy_from_slice(&alpha.to_le_bytes());
    // Exactly 1.0: lights up `ds_opaque_sub` in the double-single kernels.
    data[20..24].copy_from_slice(&1.0_f32.to_le_bytes());
    data
}

/// Creates the uniform buffer holding the kernel parameters.
pub(crate) fn params_buffer(
    device: &Device,
    label: &str,
    grid: Grid,
    boundary: Boundary,
) -> wgpu::Buffer {
    let buffer = device.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: PARAMS_BYTES,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    device
        .queue()
        .write_buffer(&buffer, 0, &params_bytes(grid, boundary, STENCIL_ALPHA));
    buffer
}

/// Creates a storage buffer sized for one `f32` field of `grid`.
pub(crate) fn field_buffer(device: &Device, label: &str, grid: Grid) -> wgpu::Buffer {
    device.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (grid.len() as u64) * 4,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

pub(crate) fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(PARAMS_BYTES),
        },
        count: None,
    }
}

pub(crate) fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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

/// Power of two that brings `largest` close to one, or one for zero.
///
/// The device multiplies residuals below `1e-11` of the right-hand side with
/// each other. In `f32` those products underflow for a right-hand side below
/// about `1e-8`, and the solve would take its first iterate as converged.
/// Scaling a linear equation by a power of two changes no digit of its result.
pub(crate) fn unit_gain(largest: f64) -> f64 {
    if largest > 0.0 && largest.is_finite() {
        (-largest.log2().round()).clamp(-100.0, 100.0).exp2()
    } else {
        1.0
    }
}

/// Copies a storage buffer into host memory and decodes it as `f32`s.
pub(crate) fn read_back(
    device: &Device,
    source: &wgpu::Buffer,
    byte_len: u64,
) -> Result<Vec<f32>, GpuError> {
    let staging = device.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("physis readback"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder =
        device
            .wgpu_device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("physis readback encoder"),
            });
    encoder.copy_buffer_to_buffer(source, 0, &staging, 0, byte_len);
    device.queue().submit(Some(encoder.finish()));

    let bytes = map_buffer(device, &staging, byte_len)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}

/// Maps an already-submitted `MAP_READ` buffer and returns its bytes.
pub(crate) fn map_buffer(
    device: &Device,
    buffer: &wgpu::Buffer,
    byte_len: u64,
) -> Result<Vec<u8>, GpuError> {
    let slice = buffer.slice(..byte_len);
    let (sender, receiver) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    device.wait()?;
    receiver
        .recv()
        .map_err(|err| GpuError::Readback(err.to_string()))?
        .map_err(|err| GpuError::Readback(err.to_string()))?;

    let mapped = slice
        .get_mapped_range()
        .map_err(|err| GpuError::Readback(err.to_string()))?;
    let bytes = mapped.to_vec();
    drop(mapped);
    buffer.unmap();
    Ok(bytes)
}

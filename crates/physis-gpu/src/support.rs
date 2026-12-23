//! Small helpers shared by the `f32` and double-single stencil runners.

use std::sync::mpsc;

use crate::device::{Device, GpuError};
use crate::stencil::{Boundary, Grid, STENCIL_ALPHA};

/// Size of the kernel parameter block: `(width, height, stride, boundary)` and
/// `(alpha, 0, 0, 0)`, i.e. two `vec4`s.
pub(crate) const PARAMS_BYTES: u64 = 32;

/// Validates that `grid` fits the adapter's buffer and dispatch limits for a
/// solver holding `planes` `f32` fields.
pub(crate) fn check_grid(device: &Device, grid: Grid, planes: u64) -> Result<(), GpuError> {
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
    let total = buffer_bytes * planes;
    if total > limits.max_buffer_size {
        return Err(GpuError::LimitExceeded(format!(
            "{planes} fields need {total} bytes but max buffer size is {} bytes",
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
    Ok(())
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

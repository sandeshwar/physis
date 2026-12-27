//! Shared device-resident staggered face velocity for the 3D solvers.
//!
//! [`StaggeredVelocity3D`] is a cheap handle around the three double-single
//! face buffers that [`crate::PressureProjection3D`] writes and
//! [`crate::DsTransportSolver3D`] reads. Both solvers share the same device
//! allocations through this handle, so the corrected velocity stays on the
//! device between the projection and the coupled thermal step.

use crate::device::{Device, GpuError};
use crate::float_float::Ds;
use crate::grid3d::Grid3D;
use crate::support::read_back;

/// Number of faces on each staggered face family of `grid`.
pub(crate) fn face_counts(grid: Grid3D) -> (usize, usize, usize) {
    let nx = grid.nx() as usize;
    let ny = grid.ny() as usize;
    let nz = grid.nz() as usize;
    ((nx + 1) * ny * nz, nx * (ny + 1) * nz, nx * ny * (nz + 1))
}

/// Host copies of the three staggered face families: `(x, y, z)`.
pub type FaceVelocityHost3D = (Vec<f64>, Vec<f64>, Vec<f64>);

/// A handle to the three staggered face-velocity buffers on the device.
///
/// The buffers hold double-single `(hi, lo)` pairs in the flat layouts the
/// projection and the coupled transport solver use:
/// `velocity_x[i + (nx + 1) * (j + ny * k)]` for `i in 0..=nx`,
/// `velocity_y[i + nx * (j + (ny + 1) * k)]` for `j in 0..=ny`, and
/// `velocity_z[i + nx * (j + ny * k)]` for `k in 0..=nz`.
///
/// The handle is cheap to clone (`wgpu::Buffer` is reference-counted); the
/// buffers live until the last handle and the solvers bound to them are
/// dropped. Ownership is explicit: [`crate::PressureProjection3D`] allocates
/// the buffers and exposes them with `velocity()`; passing that handle to
/// [`crate::DsTransportSolver3D::new_coupled_with_velocity`] makes the
/// transport kernel read the projection's corrected velocity with no host
/// round trip. `update_velocity` on such a solver writes through the shared
/// buffers.
#[derive(Clone)]
pub struct StaggeredVelocity3D {
    device: wgpu::Device,
    grid: Grid3D,
    x: wgpu::Buffer,
    y: wgpu::Buffer,
    z: wgpu::Buffer,
}

impl StaggeredVelocity3D {
    /// Allocates zero-filled device buffers for the three face families.
    #[must_use]
    pub fn zeros(device: &Device, grid: Grid3D) -> Self {
        let (faces_x, faces_y, faces_z) = face_counts(grid);
        let buffer = |label: &str, faces: usize| {
            device.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (faces * 8) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        Self {
            device: device.wgpu_device().clone(),
            grid,
            x: buffer("physis staggered velocity x", faces_x),
            y: buffer("physis staggered velocity y", faces_y),
            z: buffer("physis staggered velocity z", faces_z),
        }
    }

    /// Allocates device buffers and uploads a host staggered velocity.
    ///
    /// # Errors
    ///
    /// Rejects arrays of the wrong shape or with non-finite values.
    pub fn from_host(
        device: &Device,
        grid: Grid3D,
        velocity_x: &[f64],
        velocity_y: &[f64],
        velocity_z: &[f64],
    ) -> Result<Self, GpuError> {
        Self::validate_host(grid, velocity_x, velocity_y, velocity_z)?;
        let (x, y, z) = face_counts(grid);
        let limits = device.limits();
        let bytes = x.max(y).max(z) as u64 * 8;
        if bytes
            > limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size)
        {
            return Err(GpuError::LimitExceeded(format!(
                "staggered velocity needs a {bytes} byte storage buffer"
            )));
        }
        let handle = Self::zeros(device, grid);
        handle.upload(device, velocity_x, velocity_y, velocity_z);
        Ok(handle)
    }

    /// Uploads a host staggered velocity into the shared buffers.
    ///
    /// # Errors
    ///
    /// Rejects arrays of the wrong shape or with non-finite values.
    pub fn write_host(
        &self,
        device: &Device,
        velocity_x: &[f64],
        velocity_y: &[f64],
        velocity_z: &[f64],
    ) -> Result<(), GpuError> {
        self.check_device(device)?;
        Self::validate_host(self.grid, velocity_x, velocity_y, velocity_z)?;
        self.upload(device, velocity_x, velocity_y, velocity_z);
        Ok(())
    }

    pub(crate) fn check_device(&self, device: &Device) -> Result<(), GpuError> {
        if device.wgpu_device() != &self.device {
            return Err(GpuError::InvalidConfig(
                "shared velocity was allocated on a different device".to_owned(),
            ));
        }
        Ok(())
    }

    fn validate_host(
        grid: Grid3D,
        velocity_x: &[f64],
        velocity_y: &[f64],
        velocity_z: &[f64],
    ) -> Result<(), GpuError> {
        let (faces_x, faces_y, faces_z) = face_counts(grid);
        if velocity_x.len() != faces_x || velocity_y.len() != faces_y || velocity_z.len() != faces_z
        {
            return Err(GpuError::InvalidConfig(format!(
                "staggered velocity needs {faces_x} x, {faces_y} y and {faces_z} z faces, got {} / {} / {}",
                velocity_x.len(),
                velocity_y.len(),
                velocity_z.len()
            )));
        }
        if velocity_x
            .iter()
            .chain(velocity_y)
            .chain(velocity_z)
            .any(|speed| !speed.is_finite())
        {
            return Err(GpuError::InvalidConfig(
                "velocity must be finite".to_owned(),
            ));
        }
        Ok(())
    }

    fn upload(&self, device: &Device, velocity_x: &[f64], velocity_y: &[f64], velocity_z: &[f64]) {
        let queue = device.queue();
        queue.write_buffer(&self.x, 0, &interleave(velocity_x));
        queue.write_buffer(&self.y, 0, &interleave(velocity_y));
        queue.write_buffer(&self.z, 0, &interleave(velocity_z));
    }

    /// Copies the shared buffers back to the host as `f64` arrays.
    ///
    /// This is a diagnostic readback; the device-resident path does not call
    /// it.
    ///
    /// # Errors
    ///
    /// Rejects a different device or returns a readback failure.
    pub fn read_host(&self, device: &Device) -> Result<FaceVelocityHost3D, GpuError> {
        self.check_device(device)?;
        Ok((
            read_face_pairs(device, &self.x)?,
            read_face_pairs(device, &self.y)?,
            read_face_pairs(device, &self.z)?,
        ))
    }

    /// The grid this velocity was allocated for.
    #[must_use]
    pub fn grid(&self) -> Grid3D {
        self.grid
    }

    pub(crate) fn x_buffer(&self) -> &wgpu::Buffer {
        &self.x
    }

    pub(crate) fn y_buffer(&self) -> &wgpu::Buffer {
        &self.y
    }

    pub(crate) fn z_buffer(&self) -> &wgpu::Buffer {
        &self.z
    }
}

fn read_face_pairs(device: &Device, buffer: &wgpu::Buffer) -> Result<Vec<f64>, GpuError> {
    let raw = read_back(device, buffer, buffer.size())?;
    Ok(raw
        .chunks_exact(2)
        .map(|chunk| f64::from(chunk[0]) + f64::from(chunk[1]))
        .collect())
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

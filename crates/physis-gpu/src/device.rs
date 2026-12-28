//! GPU device acquisition.
//!
//! [`Device`] owns a `wgpu` adapter, logical device and queue. Adapter choice
//! prefers Metal, then any native backend, and finally a software fallback.

use std::fmt;
use std::future::Future;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};

/// Errors produced while setting up or using the GPU.
#[derive(Debug)]
pub enum GpuError {
    /// No adapter could be created for any backend.
    NoAdapter(String),
    /// Creating the logical device failed.
    DeviceRequest(String),
    /// The requested grid or stencil configuration is invalid.
    InvalidConfig(String),
    /// The grid does not fit the adapter's buffer or dispatch limits.
    LimitExceeded(String),
    /// Reading results back from the GPU failed.
    Readback(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter(msg) => write!(f, "no GPU adapter available: {msg}"),
            Self::DeviceRequest(msg) => write!(f, "creating the GPU device failed: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "invalid configuration: {msg}"),
            Self::LimitExceeded(msg) => write!(f, "configuration exceeds GPU limits: {msg}"),
            Self::Readback(msg) => write!(f, "GPU readback failed: {msg}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// Human-readable details about the selected adapter.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    /// Adapter name, for example `Apple M4 Max`.
    pub name: String,
    /// Backend that will execute the kernels.
    pub backend: wgpu::Backend,
    /// Driver description reported by the adapter.
    pub driver: String,
    /// Discrete, integrated, virtual or software device type.
    pub device_type: wgpu::DeviceType,
}

impl fmt::Display for DeviceInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} (backend {}, {:?})",
            self.name, self.backend, self.device_type
        )
    }
}

/// A snapshot of the adapter limits that constrain Physis kernels.
#[derive(Debug, Clone, Copy)]
pub struct LimitsSnapshot {
    /// Largest single storage buffer binding, in bytes.
    pub max_storage_buffer_binding_size: u64,
    /// Largest allocation, in bytes.
    pub max_buffer_size: u64,
    /// Largest workgroup count along one axis.
    pub max_compute_workgroups_per_dimension: u32,
    /// Largest total invocation count in one workgroup.
    pub max_compute_invocations_per_workgroup: u32,
    /// Largest workgroup extent along x.
    pub max_compute_workgroup_size_x: u32,
}

/// A ready-to-use GPU compute device.
pub struct Device {
    _instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: DeviceInfo,
    limits: LimitsSnapshot,
    features: wgpu::Features,
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Device")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

impl Device {
    /// Requests the best available adapter, preferring Metal.
    ///
    /// Tries a Metal-only instance first, then every compiled-in backend, then
    /// a software fallback adapter. Returns [`GpuError::NoAdapter`] when the
    /// machine has no usable GPU.
    pub fn new() -> Result<Self, GpuError> {
        let mut attempts = Vec::new();

        let candidates = [
            ("metal", wgpu::Backends::METAL, false),
            ("all backends", wgpu::Backends::all(), false),
            ("software fallback", wgpu::Backends::all(), true),
        ];

        for (label, backends, fallback) in candidates {
            if backends.is_empty() {
                continue;
            }
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends,
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            });
            for power_preference in [
                wgpu::PowerPreference::HighPerformance,
                wgpu::PowerPreference::LowPower,
            ] {
                let options = wgpu::RequestAdapterOptions {
                    power_preference,
                    force_fallback_adapter: fallback,
                    compatible_surface: None,
                    apply_limit_buckets: false,
                };
                match block_on(instance.request_adapter(&options)) {
                    Ok(adapter) => return Self::from_adapter(instance, adapter),
                    Err(err) => attempts.push(format!("{label}/{power_preference:?}: {err}")),
                }
            }
        }

        Err(GpuError::NoAdapter(attempts.join("; ")))
    }

    fn from_adapter(instance: wgpu::Instance, adapter: wgpu::Adapter) -> Result<Self, GpuError> {
        let info = adapter.get_info();
        let adapter_limits = adapter.limits();
        let features = adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("physis-gpu"),
            required_features: features,
            required_limits: adapter_limits.clone(),
            ..Default::default()
        }))
        .map_err(|err| GpuError::DeviceRequest(err.to_string()))?;

        device.on_uncaptured_error(Arc::new(|error| {
            eprintln!("physis-gpu uncaptured wgpu error: {error}");
        }));
        device.set_device_lost_callback(|reason, message| {
            eprintln!("physis-gpu device lost ({reason:?}): {message}");
        });

        let limits = LimitsSnapshot {
            max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
            max_buffer_size: adapter_limits.max_buffer_size,
            max_compute_workgroups_per_dimension: adapter_limits
                .max_compute_workgroups_per_dimension,
            max_compute_invocations_per_workgroup: adapter_limits
                .max_compute_invocations_per_workgroup,
            max_compute_workgroup_size_x: adapter_limits.max_compute_workgroup_size_x,
        };

        Ok(Self {
            _instance: instance,
            adapter,
            device,
            queue,
            info: DeviceInfo {
                name: info.name,
                backend: info.backend,
                driver: info.driver,
                device_type: info.device_type,
            },
            limits,
            features,
        })
    }

    /// Features the logical device was created with.
    #[must_use]
    pub fn features(&self) -> wgpu::Features {
        self.features
    }

    /// Whether GPU timestamp queries can be used for device-only timing.
    #[must_use]
    pub fn supports_timestamps(&self) -> bool {
        self.features.contains(wgpu::Features::TIMESTAMP_QUERY)
    }

    /// Nanoseconds per timestamp tick.
    #[must_use]
    pub fn timestamp_period(&self) -> f32 {
        self.queue.get_timestamp_period()
    }

    /// Details of the selected adapter.
    #[must_use]
    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// Limits that constrain kernel dispatch and buffer sizes.
    #[must_use]
    pub fn limits(&self) -> LimitsSnapshot {
        self.limits
    }

    /// The underlying `wgpu` adapter.
    #[must_use]
    pub fn adapter(&self) -> &wgpu::Adapter {
        &self.adapter
    }

    /// The underlying logical device.
    #[must_use]
    pub fn wgpu_device(&self) -> &wgpu::Device {
        &self.device
    }

    /// The queue used to submit work.
    #[must_use]
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Blocks until all submitted GPU work has finished.
    pub fn wait(&self) -> Result<(), GpuError> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|err| GpuError::Readback(err.to_string()))
    }
}

/// Minimal executor for the `wgpu` futures, which resolve from driver threads.
pub(crate) fn block_on<F: Future>(future: F) -> F::Output {
    struct ThreadWaker(std::thread::Thread);

    impl Wake for ThreadWaker {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }

    let waker = Waker::from(Arc::new(ThreadWaker(std::thread::current())));
    let mut context = Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(output) => return output,
            Poll::Pending => std::thread::park(),
        }
    }
}

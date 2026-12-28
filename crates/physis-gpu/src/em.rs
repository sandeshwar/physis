//! Source-free periodic Maxwell propagation, using the same SI units,
//! staggered layout and leapfrog energy as the CPU Yee solver.

use crate::float_float::{Ds, shader_source};
use crate::support::{PARAMS_BYTES, check_workload, read_back, storage_entry, uniform_entry};
use crate::{Device, GpuError};
use wgpu::util::DeviceExt;

const C: f64 = 299_792_458.;
const EPSILON_0: f64 = 8.854_187_818_8e-12;
const MU_0: f64 = 1. / (EPSILON_0 * C * C);
const WORKGROUP: u32 = 128;
const FIELD_BYTES: u64 = 3 * 8;
type Vector = [f64; 3];

/// A periodic, lossless Yee lattice in one, two or three dimensions.
///
/// Each step runs two ordered double-single dispatches, updating B then E.
/// The device holds E and cB scaled by a common amplitude to keep both in
/// range. As with other double-single kernels, values tiny enough to become
/// subnormal in f32 after scaling may round to zero. Diagnostics use f64 on
/// the host after each call to [Self::advance].
pub struct YeeSolver<'a> {
    device: &'a Device,
    size: [usize; 3],
    dx: f64,
    dt: f64,
    steps: u64,
    scale: f64,
    electric: Vec<Vector>,
    magnetic: Vec<Vector>,
    dielectric: Vec<Vector>,
    groups: u32,
    faraday: wgpu::ComputePipeline,
    ampere: wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
    e: wgpu::Buffer,
    cb: wgpu::Buffer,
    // A failed readback may leave device state ahead of the host clock.
    failed: bool,
}

impl<'a> YeeSolver<'a> {
    /// Upload fields in x-fastest order on cubic cells of side `dx` metres.
    /// Use a single cell for each inactive axis. E (V/m) and relative
    /// permittivity are sampled at edge midpoints, B (T) at face centres.
    /// E starts at zero time and B half a step (`dt/2` seconds) earlier.
    /// Materials are stationary, nonmagnetic, with relative permittivity ≥1.
    ///
    /// The vacuum Courant number must be below 1/√(active axes). The grid
    /// limit is 4,194,304 cells, subject to device buffer and dispatch limits.
    pub fn new(
        device: &'a Device,
        size: [usize; 3],
        dx: f64,
        dt: f64,
        electric: &[Vector],
        magnetic: &[Vector],
        dielectric: &[Vector],
    ) -> Result<Self, GpuError> {
        let invalid = |message: &str| GpuError::InvalidConfig(message.into());
        let dims = size.iter().filter(|&&s| s > 1).count();
        if dims == 0 || size.contains(&0) {
            return Err(invalid(
                "Yee grid needs positive sizes and at least one active axis",
            ));
        }
        let count = size
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .filter(|&n| n <= 4_194_304)
            .ok_or_else(|| invalid("Yee grid exceeds 4,194,304 cells"))?;
        if [electric, magnetic, dielectric]
            .iter()
            .any(|v| v.len() != count)
        {
            return Err(invalid("Yee fields and dielectric must match grid size"));
        }
        let courant = C * (dt / dx);
        if !dx.powi(3).is_finite()
            || dx.powi(3) <= 0.
            || dt <= 0.
            || !dt.is_finite()
            || !(courant as f32).is_normal()
        {
            return Err(invalid(
                "Yee spacing and time step must be positive and representable",
            ));
        }
        if courant >= 1. / (dims as f64).sqrt() {
            return Err(invalid("Yee CFL limit exceeded"));
        }
        if dielectric
            .iter()
            .flatten()
            .any(|&er| er < 1. || !((courant / er) as f32).is_normal())
        {
            return Err(invalid(
                "expected finite relative permittivity >= 1 with representable Yee coefficient",
            ));
        }
        let mut scale = 0_f64;
        for value in electric
            .iter()
            .flatten()
            .copied()
            .chain(magnetic.iter().flatten().map(|b| C * b))
        {
            if !value.is_finite() {
                return Err(invalid("Yee fields E and cB must be finite"));
            }
            scale = scale.max(value.abs());
        }
        if scale == 0. {
            scale = 1.;
        }

        let gpu = device.wgpu_device();
        let groups = (count as u32).div_ceil(WORKGROUP);
        check_workload(
            &gpu.limits(),
            "Yee",
            3,
            count as u64 * FIELD_BYTES,
            [groups, 1, 1],
            [WORKGROUP, 1, 1],
        )?;

        let [nx, ny, nz] = size.map(|s| s as u32);
        let k = Ds::from_f64(courant);
        let mut params = [0; PARAMS_BYTES as usize];
        for (dst, value) in params.chunks_exact_mut(4).zip([
            nx,
            ny,
            nz,
            count as u32,
            k.hi.to_bits(),
            k.lo.to_bits(),
            1_f32.to_bits(),
            0,
        ]) {
            dst.copy_from_slice(&value.to_le_bytes());
        }
        let uniform = gpu.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Yee parameters"),
            contents: &params,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let upload = |label, field: &[Vector], convert: &dyn Fn(f64) -> f64| {
            let mut bytes = Vec::with_capacity(count * FIELD_BYTES as usize);
            for &value in field.iter().flatten() {
                let pair = Ds::from_f64(convert(value));
                bytes.extend_from_slice(&pair.hi.to_le_bytes());
                bytes.extend_from_slice(&pair.lo.to_le_bytes());
            }
            gpu.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: &bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            })
        };
        let e = upload("Yee E", electric, &|v| v / scale);
        let cb = upload("Yee cB", magnetic, &|v| (C * v) / scale);
        let factor = upload("Yee electric coefficient", dielectric, &|er| courant / er);
        let layout = gpu.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Yee field layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, true),
            ],
        });
        let bindings = gpu.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Yee fields"),
            layout: &layout,
            entries: &[(0, &uniform), (1, &e), (2, &cb), (3, &factor)].map(|(binding, buffer)| {
                wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                }
            }),
        });
        let pipeline_layout = gpu.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Yee pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = gpu.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Yee curls"),
            source: shader_source(gpu, include_str!("em.wgsl")),
        });
        let pipeline = |entry| {
            gpu.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Ok(Self {
            device,
            size,
            dx,
            dt,
            steps: 0,
            scale,
            groups,
            electric: electric.to_vec(),
            magnetic: magnetic.to_vec(),
            dielectric: dielectric.to_vec(),
            faraday: pipeline("faraday"),
            ampere: pipeline("ampere"),
            bindings,
            e,
            cb,
            failed: false,
        })
    }

    /// Advance both fields and read back the final state only. After a
    /// device or readback failure the last valid snapshot remains available
    /// for inspection, and a new solver is needed to continue.
    pub fn advance(&mut self, steps: u32) -> Result<(), GpuError> {
        if self.failed {
            return Err(GpuError::Readback(
                "Yee device state invalidated by previous failure".into(),
            ));
        }
        if steps == 0 {
            return Ok(());
        }
        let end = self
            .steps
            .checked_add(u64::from(steps))
            .filter(|&n| n <= 1 << 53 && (n as f64 * self.dt).is_finite())
            .ok_or_else(|| {
                GpuError::InvalidConfig("Yee time outside representable range".into())
            })?;

        self.failed = true;
        // Bound command memory independently of the requested simulation length.
        let mut remaining = steps;
        while remaining > 0 {
            let batch = remaining.min(256);
            let mut encoder =
                self.device
                    .wgpu_device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("Yee solver"),
                    });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Yee leapfrog"),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, &self.bindings, &[]);
                for _ in 0..batch {
                    for pipeline in [&self.faraday, &self.ampere] {
                        pass.set_pipeline(pipeline);
                        pass.dispatch_workgroups(self.groups, 1, 1);
                    }
                }
            }
            self.device.queue().submit(Some(encoder.finish()));
            remaining -= batch;
            if remaining > 0 {
                self.device.wait()?;
            }
        }
        let read = |buffer: &wgpu::Buffer, unit: f64| -> Result<Vec<Vector>, GpuError> {
            let raw = read_back(
                self.device,
                buffer,
                self.electric.len() as u64 * FIELD_BYTES,
            )?;
            let mut values = Vec::with_capacity(self.electric.len());
            for words in raw.chunks_exact(6) {
                let v = std::array::from_fn(|a| {
                    let pair = Ds {
                        hi: words[2 * a],
                        lo: words[2 * a + 1],
                    };
                    pair.to_f64() * (self.scale / unit)
                });
                if !v.into_iter().all(f64::is_finite) {
                    return Err(GpuError::Readback("non-finite Yee field".into()));
                }
                values.push(v);
            }
            Ok(values)
        };
        let electric = read(&self.e, 1.)?;
        let magnetic = read(&self.cb, C)?;
        self.electric = electric;
        self.magnetic = magnetic;
        self.steps = end;
        self.failed = false;
        Ok(())
    }

    /// Time of the electric field in seconds.
    #[must_use]
    pub fn time(&self) -> f64 {
        self.steps as f64 * self.dt
    }

    /// Edge samples of E in V/m at [Self::time].
    #[must_use]
    pub fn electric(&self) -> &[Vector] {
        &self.electric
    }

    /// Face samples of B in tesla, half a time step behind E.
    #[must_use]
    pub fn magnetic(&self) -> &[Vector] {
        &self.magnetic
    }

    fn neighbors(&self, i: usize, forward: bool) -> [usize; 3] {
        let [nx, ny, _] = self.size;
        std::array::from_fn(|a| {
            let stride = [1, nx, nx * ny][a];
            let n = self.size[a];
            let j = i / stride % n;
            match forward {
                true if j + 1 == n => i - (n - 1) * stride,
                true => i + stride,
                false if j == 0 => i + (n - 1) * stride,
                false => i - stride,
            }
        })
    }

    /// Discrete leapfrog energy (joules). Magnetic energy uses the product
    /// of B at the neighboring half steps, with the second reconstructed
    /// from the electric field via Faraday's law.
    #[must_use]
    pub fn energy(&self) -> f64 {
        let mut sum = 0.;
        let mut correction = 0.;
        for (i, &e) in self.electric.iter().enumerate() {
            let next = self.neighbors(i, true);
            for a in 0..3 {
                let j = (a + 1) % 3;
                let k = (a + 2) % 3;
                let curl = (self.electric[next[j]][k] - e[k]) - (self.electric[next[k]][j] - e[j]);
                let b = self.magnetic[i][a];
                let density = EPSILON_0 * self.dielectric[i][a] * e[a] * e[a]
                    + b * (b - (self.dt / self.dx) * curl) / MU_0;
                let y = density - correction;
                let t = sum + y;
                correction = (t - sum) - y;
                sum = t;
            }
        }
        0.5 * sum * self.dx.powi(3)
    }

    /// Maximal absolute discrete divergences of D (C/m³) and B (T/m).
    #[must_use]
    pub fn divergence_norms(&self) -> (f64, f64) {
        let mut max_d = 0_f64;
        let mut max_b = 0_f64;
        for i in 0..self.electric.len() {
            let prev = self.neighbors(i, false);
            let next = self.neighbors(i, true);
            let mut d = 0.;
            let mut b = 0.;
            for a in 0..3 {
                d += self.dielectric[i][a] * self.electric[i][a]
                    - self.dielectric[prev[a]][a] * self.electric[prev[a]][a];
                b += self.magnetic[next[a]][a] - self.magnetic[i][a];
            }
            max_d = max_d.max(d.abs());
            max_b = max_b.max(b.abs());
        }
        (EPSILON_0 * max_d / self.dx, max_b / self.dx)
    }
}

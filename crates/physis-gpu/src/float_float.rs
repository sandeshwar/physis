//! Double-single (float-float) arithmetic.
//!
//! The shader side lives in [`WGSL`]; this module holds the path-independent
//! host mirror of the same algorithms plus a conformance probe that runs the
//! WGSL primitives on the GPU and returns their raw results, so the exactness
//! of `two_sum` / `two_prod` can be asserted rather than assumed.

use crate::device::{Device, GpuError};
use crate::support::{read_back, storage_entry};

/// WGSL source for the double-single primitives (concatenated into kernels).
pub const WGSL: &str = concat!(
    "const DS_SPLIT_PRODUCT = false;\n",
    include_str!("float_float.wgsl")
);

/// Software adapters such as llvmpipe may lower WGSL fma to separate
/// multiply and add operations. Select the non-fused residual at compile
/// time so hardware adapters keep the original fast path.
pub(crate) fn shader_source(device: &wgpu::Device, body: &str) -> wgpu::ShaderSource<'static> {
    let prelude = if device.adapter_info().device_type == wgpu::DeviceType::Cpu {
        concat!(
            "const DS_SPLIT_PRODUCT = true;\n",
            include_str!("float_float.wgsl")
        )
    } else {
        WGSL
    };
    wgpu::ShaderSource::Wgsl(format!("{prelude}\n{body}").into())
}

const PROBE_WGSL: &str = include_str!("probe.wgsl");

/// Floats written per probed input pair.
const PROBE_STRIDE: usize = 10;

/// A double-single value: the exact sum of `hi` and `lo`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ds {
    /// High (rounded) part.
    pub hi: f32,
    /// Low (residual) part.
    pub lo: f32,
}

impl Ds {
    /// Exact value of the pair widened to `f64`.
    #[must_use]
    pub fn to_f64(self) -> f64 {
        f64::from(self.hi) + f64::from(self.lo)
    }

    /// Pair representing `v` with an empty residual.
    #[must_use]
    pub fn from_f32(v: f32) -> Self {
        Self { hi: v, lo: 0.0 }
    }

    /// Splits an `f64` into a double-single pair.
    ///
    /// Used by the host to upload `f64` fields as `(hi, lo)` with the residual
    /// of the `f64 -> f32` rounding kept in `lo`.
    #[must_use]
    pub fn from_f64(v: f64) -> Self {
        let hi = v as f32;
        let lo = (v - f64::from(hi)) as f32;
        Self { hi, lo }
    }

    /// Knuth two-sum; the returned pair sums to `a + b` exactly.
    #[must_use]
    pub fn two_sum(a: f32, b: f32) -> Self {
        let s = a + b;
        let b_virtual = s - a;
        let a_virtual = s - b_virtual;
        Self {
            hi: s,
            lo: (a - a_virtual) + (b - b_virtual),
        }
    }

    /// Fast two-sum for `|a| >= |b|`.
    #[must_use]
    pub fn quick_two_sum(a: f32, b: f32) -> Self {
        let s = a + b;
        Self {
            hi: s,
            lo: b - (s - a),
        }
    }

    /// Dekker product; the returned pair multiplies to `a * b` exactly.
    ///
    /// Mirrors `ds_two_prod` in `float_float.wgsl`: the residual comes from a
    /// fused multiply-add, which is exact by IEEE 754 and cannot be reassociated
    /// away by the shader compiler's fast-math pass.
    #[must_use]
    pub fn two_prod(a: f32, b: f32) -> Self {
        let p = a * b;
        Self {
            hi: p,
            lo: a.mul_add(b, -p),
        }
    }

    /// Multiplies by an `f32` scalar, keeping the exact product residual.
    #[must_use]
    pub fn mul_f32(self, b: f32) -> Self {
        let p = Self::two_prod(self.hi, b);
        Self {
            hi: p.hi,
            lo: self.lo.mul_add(b, p.lo),
        }
    }
}

impl std::ops::Add for Ds {
    type Output = Self;

    /// Adds two double-single values.
    ///
    /// The result is not renormalised: the low part may be a few `ulp(hi)` wide.
    /// See `ds_add` in `float_float.wgsl` for why the hot path avoids a second
    /// `quick_two_sum`.
    fn add(self, other: Self) -> Self {
        let s = Self::two_sum(self.hi, other.hi);
        Self {
            hi: s.hi,
            lo: s.lo + (self.lo + other.lo),
        }
    }
}

impl std::ops::Sub for Ds {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self + Self {
            hi: -other.hi,
            lo: -other.lo,
        }
    }
}

impl std::ops::Mul<Ds> for Ds {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        let p = Self::two_prod(self.hi, other.hi);
        Self {
            hi: p.hi,
            lo: self.hi.mul_add(other.lo, self.lo.mul_add(other.hi, p.lo)),
        }
    }
}

/// Results of the WGSL primitives for one input pair.
#[derive(Debug, Clone, Copy)]
pub struct PrimitiveCheck {
    /// `ds_two_sum(a, b)`.
    pub two_sum: Ds,
    /// `ds_quick_two_sum(a, b)`.
    pub quick_two_sum: Ds,
    /// `ds_two_prod(a, b)`.
    pub two_prod: Ds,
    /// `ds_add(ds_from_f32(a), ds_from_f32(b))`.
    pub ds_add: Ds,
    /// `ds_mul_f32(ds_from_f32(a), b)`.
    pub ds_mul_f32: Ds,
}

/// Runs the WGSL double-single primitives on the GPU for each input pair.
///
/// This is the conformance probe used by the tests: it lets a host-side
/// implementation of the same algorithms be compared against what the GPU
/// actually computes, including the effect of `Metal` fast-math on the
/// error-free transforms.
pub fn probe_primitives(
    device: &Device,
    inputs: &[(f32, f32)],
) -> Result<Vec<PrimitiveCheck>, GpuError> {
    if inputs.is_empty() {
        return Ok(Vec::new());
    }
    let wgpu_device = device.wgpu_device();
    let queue = device.queue();

    let input_floats: Vec<f32> = inputs.iter().flat_map(|&(a, b)| [a, b]).collect();
    let input_bytes: Vec<u8> = input_floats.iter().flat_map(|v| v.to_le_bytes()).collect();
    let output_bytes = (inputs.len() * PROBE_STRIDE * 4) as u64;

    let input_buffer = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("physis ds probe input"),
        size: input_bytes.len() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&input_buffer, 0, &input_bytes);

    let output_buffer = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("physis ds probe output"),
        size: output_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let mut params_data = [0_u8; 16];
    params_data[0..4].copy_from_slice(&(inputs.len() as u32).to_le_bytes());
    params_data[4..8].copy_from_slice(&1.0_f32.to_le_bytes());
    let params = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("physis ds probe params"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&params, 0, &params_data);

    let layout = wgpu_device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("physis ds probe layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(16),
                },
                count: None,
            },
            storage_entry(1, true),
            storage_entry(2, false),
        ],
    });
    let pipeline_layout = wgpu_device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("physis ds probe pipeline layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let shader = wgpu_device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("physis ds probe kernel"),
        source: shader_source(wgpu_device, PROBE_WGSL),
    });
    let pipeline = wgpu_device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("physis ds probe pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("probe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bind_group = wgpu_device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("physis ds probe bind group"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: input_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: output_buffer.as_entire_binding(),
            },
        ],
    });

    let mut encoder = wgpu_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("physis ds probe encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("physis ds probe pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        let groups = (inputs.len() as u32).div_ceil(64);
        pass.dispatch_workgroups(groups, 1, 1);
    }
    queue.submit(Some(encoder.finish()));

    let floats = read_back(device, &output_buffer, output_bytes)?;
    Ok(floats
        .chunks_exact(PROBE_STRIDE)
        .map(|chunk| PrimitiveCheck {
            two_sum: Ds {
                hi: chunk[0],
                lo: chunk[1],
            },
            quick_two_sum: Ds {
                hi: chunk[2],
                lo: chunk[3],
            },
            two_prod: Ds {
                hi: chunk[4],
                lo: chunk[5],
            },
            ds_add: Ds {
                hi: chunk[6],
                lo: chunk[7],
            },
            ds_mul_f32: Ds {
                hi: chunk[8],
                lo: chunk[9],
            },
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::Ds;

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 11) as f64) / ((1_u64 << 53) as f64)
    }

    #[test]
    fn two_sum_is_exact() {
        let mut state = 0x1234_5678_9abc_def0;
        for _ in 0..10_000 {
            let a = (lcg(&mut state) * 2.0 - 1.0) as f32;
            let b = (lcg(&mut state) * 1e-3 - 5e-4) as f32;
            let s = Ds::two_sum(a, b);
            assert_eq!(
                s.to_f64(),
                f64::from(a) + f64::from(b),
                "two_sum({a:e}, {b:e}) lost bits"
            );
        }
    }

    #[test]
    fn two_prod_is_exact() {
        let mut state = 0x0bad_c0de_dead_beef;
        for _ in 0..10_000 {
            let a = (lcg(&mut state) * 2.0 - 1.0) as f32;
            let b = (lcg(&mut state) * 2.0 - 1.0) as f32;
            let p = Ds::two_prod(a, b);
            assert_eq!(
                p.to_f64(),
                f64::from(a) * f64::from(b),
                "two_prod({a:e}, {b:e}) lost bits"
            );
        }
    }

    #[test]
    fn ds_add_and_mul_keep_full_precision() {
        let mut state = 0xfeed_face_0000_0001;
        let mut worst = 0.0_f64;
        for _ in 0..10_000 {
            let a = Ds::from_f64(lcg(&mut state) * 2.0 - 1.0);
            let b = Ds::from_f64(lcg(&mut state) * 2.0 - 1.0);
            let c = (lcg(&mut state) * 2.0 - 1.0) as f32;

            let sum = a + b;
            let expect_sum = a.to_f64() + b.to_f64();
            let sum_scale = a.to_f64().abs() + b.to_f64().abs();
            worst = worst.max((sum.to_f64() - expect_sum).abs() / sum_scale);

            let scaled = a.mul_f32(c);
            let expect_scaled = a.to_f64() * f64::from(c);
            let scaled_scale = a.to_f64().abs() * f64::from(c.abs().max(1.0e-30));
            worst = worst.max((scaled.to_f64() - expect_scaled).abs() / scaled_scale);

            let product = a * b;
            let expect_product = a.to_f64() * b.to_f64();
            let product_scale = sum_scale * sum_scale;
            worst = worst.max((product.to_f64() - expect_product).abs() / product_scale);
        }
        assert!(
            worst < 2.0e-14,
            "double-single operations drifted by {worst:.3e}"
        );
    }
}

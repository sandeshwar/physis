//! Device stepping for an adaptive 3D cubic-brick patch.
//!
//! [`DsAmrTransport3D`] is the device counterpart of
//! `physis_discir::amr3d::Patch3D::advance_with_diffusion`: it keeps one dense
//! view per refinement level and runs the same advection-diffusion sweep in
//! double-single, with the same subcycling schedule (`dt / 2^level` per level,
//! finer levels stepping twice as often). The host keeps the octree, the
//! split/merge decisions and the per-brick indicators; this driver only steps
//! the brick values and reports the coarse–fine register mass the finer levels
//! hand to coarser cells.
//!
//! The lookup mirrors `Patch3D::step_level`: a cell face probes the owner of
//! the face centre; if one coarser-or-equal cell covers the whole face the flux
//! uses that single neighbour, otherwise the face is split into `2^(max_level -
//! level)` sub-probes and each finer-than-self probe is skipped because the
//! finer cell owns that flux. Octree alignment guarantees a coarse neighbour
//! always covers the whole face of a finer cell, so cross-level register
//! entries come from the fast path and a partial face only meets equal-level
//! cells.

use std::collections::BTreeMap;

use crate::device::{Device, GpuError};
use crate::float_float::Ds;
use crate::support::{map_buffer, storage_entry};
use crate::transport::{make_pipeline, shader_module};

const STEP_WGSL: &str = concat!(
    include_str!("amr_heat.wgsl"),
    include_str!("amr3d_step.wgsl")
);
const DRAIN_WGSL: &str = include_str!("amr3d_drain.wgsl");

/// Cells per brick side, matching `physis_space::refine3d::BRICK_SIDE`.
pub const BRICK_SIDE: usize = 8;
const BRICK_CELLS: usize = BRICK_SIDE * BRICK_SIDE * BRICK_SIDE;

/// Refinement levels `0..=3`, matching `physis_discir::amr3d::MAX_LEVEL`.
const MAX_LEVELS: usize = 4;
const MAX_LEVEL: u8 = 3;

/// Bytes of the parameter block shared by the step and drain kernels.
const PARAMS_BYTES: u64 = 208;

/// Compute workgroup extent; matches `@workgroup_size` in both kernels.
const WORKGROUP: u32 = 64;

/// One brick handed to the device stepper.
#[derive(Debug, Clone, Copy)]
pub struct AmrBrick3D<'a> {
    /// Refinement level of the brick.
    pub level: u8,
    /// Tile index at that level.
    pub tile: [u32; 3],
    /// `8 * 8 * 8` cell values in `(k, j, i)` order.
    pub values: &'a [f64],
}

/// Per-level dense storage held by the device stepper.
#[derive(Clone, Copy)]
struct LevelView {
    dims: [u32; 3],
    offset: u32,
    /// Dense cells in the level grid.
    dense: u32,
    /// Occupied cells listed in the dispatch list.
    occupied: u32,
    /// First index of this level's cells in the concatenated cell list.
    cell_offset: u32,
}

/// A GPU-resident stepper for one adaptive 3D brick layout.
pub struct DsAmrTransport3D<'a> {
    device: &'a Device,
    max_level: u32,
    used_level: u32,
    thermal_limit: Option<f64>,
    levels: [LevelView; MAX_LEVELS],
    total_cells: usize,
    brick_slots: Vec<(u8, Vec<u32>)>,
    host_occupied: Vec<bool>,
    registers: BTreeMap<(u8, [i64; 3]), f64>,
    register_traffic: f64,
    dispatches: u32,
    values: wgpu::Buffer,
    out: wgpu::Buffer,
    reg_slots: wgpu::Buffer,
    reg_values: wgpu::Buffer,
    params: wgpu::Buffer,
    step_pipeline: wgpu::ComputePipeline,
    step_group: wgpu::BindGroup,
    drain_layout: wgpu::BindGroupLayout,
    drain_pipeline: wgpu::ComputePipeline,
    drain_slots: wgpu::Buffer,
    drain_mass: wgpu::Buffer,
    drain_group: wgpu::BindGroup,
    drain_capacity: u32,
}

impl<'a> DsAmrTransport3D<'a> {
    /// Builds a device stepper for `bricks`, a sparse patch over
    /// `extents` base cells.
    ///
    /// `max_level` is the configured split limit (it fixes the sub-probe
    /// resolution, matching `Patch3D`), and `initial_registers` are the
    /// pending coarse–fine register entries handed to the run as
    /// `(level, [gx, gy, gz], mass)`.
    ///
    /// # Errors
    ///
    /// Returns an invalid-configuration error if the bricks do not all have
    /// `8^3` values, use a level above `max_level`, or exceed the adapter's
    /// buffer limits.
    pub fn new(
        device: &'a Device,
        max_level: u8,
        bricks: &[AmrBrick3D<'_>],
        initial_registers: &[(u8, [i64; 3], f64)],
    ) -> Result<Self, GpuError> {
        Self::new_with_materials(device, max_level, bricks, initial_registers, &[])
    }

    /// Builds a conductive heat patch with x-fastest base cells containing
    /// [volumetric capacity, conductivity / spacing²]. An empty slice uses
    /// the uniform scalar solver. Thermal patches require zero advection.
    ///
    /// # Errors
    /// Rejects invalid brick layouts, materials or unsupported buffer sizes.
    pub fn new_with_materials(
        device: &'a Device,
        max_level: u8,
        bricks: &[AmrBrick3D<'_>],
        initial_registers: &[(u8, [i64; 3], f64)],
        materials: &[[f64; 2]],
    ) -> Result<Self, GpuError> {
        if max_level > MAX_LEVEL {
            return Err(GpuError::InvalidConfig(format!(
                "level {max_level} is above the maximum {MAX_LEVEL}"
            )));
        }
        if bricks.is_empty() {
            return Err(GpuError::InvalidConfig(
                "an adaptive brick patch needs at least one brick".to_owned(),
            ));
        }
        let mut used_level = 0u8;
        let mut base_extent = [0u32; 3];
        let mut boxes: Vec<([u32; 3], [u32; 3])> = Vec::with_capacity(bricks.len());
        for (index, brick) in bricks.iter().enumerate() {
            if brick.values.len() != BRICK_CELLS {
                return Err(GpuError::InvalidConfig(format!(
                    "brick {index} has {} values, expected {BRICK_CELLS}",
                    brick.values.len()
                )));
            }
            if brick.level > max_level {
                return Err(GpuError::InvalidConfig(format!(
                    "brick {index} is at level {} above max level {max_level}",
                    brick.level
                )));
            }
            let refine = 1u32 << brick.level;
            if !(BRICK_SIDE as u32).is_multiple_of(refine) {
                return Err(GpuError::InvalidConfig(format!(
                    "brick {index} at level {} is not aligned to base cells",
                    brick.level
                )));
            }
            let cell_span = BRICK_SIDE as u32 / refine;
            let mut lo = [0u32; 3];
            let mut hi = [0u32; 3];
            used_level = used_level.max(brick.level);
            for (axis, extent) in base_extent.iter_mut().enumerate() {
                let start = brick.tile[axis].checked_mul(cell_span).ok_or_else(|| {
                    GpuError::LimitExceeded("brick extent overflows u32".to_owned())
                })?;
                let end = brick.tile[axis]
                    .checked_add(1)
                    .and_then(|t| t.checked_mul(cell_span))
                    .ok_or_else(|| {
                        GpuError::LimitExceeded("brick extent overflows u32".to_owned())
                    })?;
                lo[axis] = start;
                hi[axis] = end;
                *extent = (*extent).max(end);
            }
            boxes.push((lo, hi));
        }
        boxes.sort_unstable_by_key(|(lo, _)| lo[0]);
        for (i, &(lo_a, hi_a)) in boxes.iter().enumerate() {
            for &(lo_b, hi_b) in &boxes[i + 1..] {
                if lo_b[0] >= hi_a[0] {
                    break;
                }
                if lo_a[1] < hi_b[1] && lo_b[1] < hi_a[1] && lo_a[2] < hi_b[2] && lo_b[2] < hi_a[2]
                {
                    return Err(GpuError::InvalidConfig(
                        "adaptive brick patch contains overlapping bricks".to_owned(),
                    ));
                }
            }
        }
        if base_extent.contains(&0) {
            return Err(GpuError::InvalidConfig(
                "the brick patch covers no base cells".to_owned(),
            ));
        }

        let mut levels = [LevelView {
            dims: [0; 3],
            offset: 0,
            dense: 0,
            occupied: 0,
            cell_offset: 0,
        }; MAX_LEVELS];
        let mut total_cells = 0u32;
        for level in 0..=used_level {
            let scale = 1u32 << level;
            let dx = base_extent[0]
                .checked_mul(scale)
                .ok_or_else(|| GpuError::LimitExceeded("dense level views overflow".to_owned()))?;
            let dy = base_extent[1]
                .checked_mul(scale)
                .ok_or_else(|| GpuError::LimitExceeded("dense level views overflow".to_owned()))?;
            let dz = base_extent[2]
                .checked_mul(scale)
                .ok_or_else(|| GpuError::LimitExceeded("dense level views overflow".to_owned()))?;
            let dense = dx
                .checked_mul(dy)
                .and_then(|v| v.checked_mul(dz))
                .ok_or_else(|| GpuError::LimitExceeded("dense level views overflow".to_owned()))?;
            levels[level as usize] = LevelView {
                dims: [dx, dy, dz],
                offset: total_cells,
                dense,
                occupied: 0,
                cell_offset: 0,
            };
            total_cells = total_cells
                .checked_add(dense)
                .ok_or_else(|| GpuError::LimitExceeded("dense level views overflow".to_owned()))?;
        }

        let total = total_cells as usize;
        let mut values_host = vec![0.0f64; total];
        let mut occupancy_host = vec![0u32; total];
        let mut cells_by_level: Vec<Vec<u32>> = vec![Vec::new(); usize::from(used_level) + 1];
        let mut brick_slots = Vec::with_capacity(bricks.len());
        for brick in bricks {
            let level = brick.level as usize;
            let view = &levels[level];
            let mut slots = Vec::with_capacity(BRICK_CELLS);
            for k in 0..BRICK_SIDE {
                for j in 0..BRICK_SIDE {
                    for i in 0..BRICK_SIDE {
                        let gx = brick.tile[0]
                            .checked_mul(BRICK_SIDE as u32)
                            .and_then(|v| v.checked_add(i as u32))
                            .ok_or_else(|| {
                                GpuError::LimitExceeded("brick cell index overflows u32".to_owned())
                            })?;
                        let gy = brick.tile[1]
                            .checked_mul(BRICK_SIDE as u32)
                            .and_then(|v| v.checked_add(j as u32))
                            .ok_or_else(|| {
                                GpuError::LimitExceeded("brick cell index overflows u32".to_owned())
                            })?;
                        let gz = brick.tile[2]
                            .checked_mul(BRICK_SIDE as u32)
                            .and_then(|v| v.checked_add(k as u32))
                            .ok_or_else(|| {
                                GpuError::LimitExceeded("brick cell index overflows u32".to_owned())
                            })?;
                        let slot = gz
                            .checked_mul(view.dims[1])
                            .and_then(|v| v.checked_add(gy))
                            .and_then(|v| v.checked_mul(view.dims[0]))
                            .and_then(|v| v.checked_add(gx))
                            .and_then(|v| v.checked_add(view.offset))
                            .ok_or_else(|| {
                                GpuError::LimitExceeded("brick cell slot overflows u32".to_owned())
                            })?;
                        if occupancy_host[slot as usize] != 0 {
                            return Err(GpuError::InvalidConfig(
                                "adaptive brick patch contains overlapping bricks".to_owned(),
                            ));
                        }
                        values_host[slot as usize] =
                            brick.values[(k * BRICK_SIDE + j) * BRICK_SIDE + i];
                        occupancy_host[slot as usize] = 1;
                        cells_by_level[level].push(slot);
                        slots.push(slot);
                    }
                }
            }
            brick_slots.push((brick.level, slots));
        }
        let mut cell_offset = 0u32;
        for (level, cells) in cells_by_level.iter().enumerate() {
            levels[level].occupied = cells.len() as u32;
            levels[level].cell_offset = cell_offset;
            cell_offset += cells.len() as u32;
        }

        let mut cells_all = Vec::new();
        for cells in &cells_by_level {
            cells_all.extend_from_slice(cells);
        }
        if cells_all.is_empty() {
            cells_all.push(0);
        }

        let mut registers = BTreeMap::new();
        for &(level, cell, mass) in initial_registers {
            if mass != 0.0 {
                *registers.entry((level, cell)).or_insert(0.0) += mass;
            }
        }

        let wgpu_device = device.wgpu_device();
        let queue = device.queue();
        let values_bytes = (total as u64) * 8;
        let occupancy_bytes = (total as u64) * 4;
        let cells_bytes = (cells_all.len() as u64) * 4;
        let max_fine_cells = cells_by_level
            .iter()
            .skip(1)
            .map(Vec::len)
            .max()
            .unwrap_or(0)
            .max(1);
        let reg_entries = (max_fine_cells as u64) * 6;
        let reg_slots_bytes = reg_entries * 4;
        let reg_values_bytes = reg_entries * 8;
        for (label, bytes) in [
            ("amr3d values", values_bytes),
            ("amr3d occupancy", occupancy_bytes),
            ("amr3d cells", cells_bytes),
            ("amr3d register slots", reg_slots_bytes),
            ("amr3d register values", reg_values_bytes),
        ] {
            check_buffer(device, label, bytes)?;
        }

        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let make_storage = |label: &str, bytes: u64| {
            wgpu_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(4),
                usage: storage,
                mapped_at_creation: false,
            })
        };
        if !materials.is_empty() && materials.len() != levels[0].dense as usize {
            return Err(GpuError::InvalidConfig(
                "thermal properties must cover the base grid".into(),
            ));
        }
        let material_bytes = (materials.len().max(1) as u64) * 16;
        check_buffer(device, "AMR material grid", material_bytes)?;
        let material_buffer = make_storage("AMR material grid", material_bytes);
        let mut thermal_limit: Option<f64> = None;
        if !materials.is_empty() {
            let mut data = Vec::with_capacity(material_bytes as usize);
            for &[capacity, conductivity] in materials {
                if !(capacity > 0.
                    && conductivity >= 0.
                    && (conductivity / capacity).is_finite()
                    && (capacity as f32).is_normal()
                    && (conductivity == 0. || (conductivity as f32).is_normal()))
                {
                    return Err(GpuError::InvalidConfig(
                        "invalid AMR thermal properties".into(),
                    ));
                }
                thermal_limit = Some(
                    thermal_limit
                        .unwrap_or_default()
                        .max(conductivity / capacity),
                );
                data.extend_from_slice(&ds_bytes(capacity));
                data.extend_from_slice(&ds_bytes(conductivity));
            }
            queue.write_buffer(&material_buffer, 0, &data);
        }
        let values = make_storage("physis amr3d values", values_bytes);
        let out = make_storage("physis amr3d out", values_bytes);
        let occupancy = make_storage("physis amr3d occupancy", occupancy_bytes);
        let cells_buffer = make_storage("physis amr3d cells", cells_bytes);
        let reg_slots = make_storage("physis amr3d reg slots", reg_slots_bytes);
        let reg_values = make_storage("physis amr3d reg values", reg_values_bytes);
        let drain_slots = make_storage("physis amr3d drain slots", 4);
        let drain_mass = make_storage("physis amr3d drain mass", 8);

        let values_bytes_all: Vec<u8> = values_host
            .iter()
            .flat_map(|value| ds_bytes(*value))
            .collect();
        queue.write_buffer(&values, 0, &values_bytes_all);
        let occupancy_bytes_all: Vec<u8> = occupancy_host
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        queue.write_buffer(&occupancy, 0, &occupancy_bytes_all);
        let cells_bytes_all: Vec<u8> = cells_all
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        queue.write_buffer(&cells_buffer, 0, &cells_bytes_all);

        let params = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis amr3d params"),
            size: PARAMS_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let step_layout = wgpu_device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("physis amr3d step layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, true),
            ],
        });
        let step_module = shader_module(wgpu_device, "physis amr3d step", STEP_WGSL);
        let step_pipeline = make_pipeline(
            wgpu_device,
            "physis amr3d step pipeline",
            &step_module,
            &step_layout,
            "step",
        );
        let step_group = wgpu_device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("physis amr3d step group"),
            layout: &step_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: values.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: occupancy.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: cells_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: reg_slots.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: reg_values.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: material_buffer.as_entire_binding(),
                },
            ],
        });

        let drain_layout = wgpu_device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("physis amr3d drain layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, true),
                storage_entry(3, true),
            ],
        });
        let drain_module = shader_module(wgpu_device, "physis amr3d drain", DRAIN_WGSL);
        let drain_pipeline = make_pipeline(
            wgpu_device,
            "physis amr3d drain pipeline",
            &drain_module,
            &drain_layout,
            "drain",
        );
        let drain_group = make_drain_group(
            wgpu_device,
            &drain_layout,
            &params,
            &values,
            &drain_slots,
            &drain_mass,
        );

        Ok(Self {
            device,
            max_level: u32::from(max_level),
            used_level: u32::from(used_level),
            thermal_limit,
            levels,
            total_cells: total,
            brick_slots,
            host_occupied: occupancy_host.iter().map(|value| *value != 0).collect(),
            registers,
            register_traffic: 0.0,
            dispatches: 0,
            values,
            out,
            reg_slots,
            reg_values,
            params,
            step_pipeline,
            step_group,
            drain_layout,
            drain_pipeline,
            drain_slots,
            drain_mass,
            drain_group,
            drain_capacity: 1,
        })
    }

    /// Finest level present in the uploaded patch.
    #[must_use]
    pub fn used_level(&self) -> u8 {
        self.used_level as u8
    }

    /// Advances every brick by `dt` at the coarsest level, subcycling finer
    /// levels exactly like `Patch3D::advance`.
    ///
    /// `velocity` is in base cells per unit time.
    ///
    /// # Errors
    ///
    /// Returns a GPU error if a dispatch or a register readback fails.
    pub fn advance(&mut self, velocity: [f64; 3], dt: f64) -> Result<(), GpuError> {
        self.advance_with_diffusion(velocity, dt, 0.0)
    }

    /// Advances all levels with conservative upwind advection and diffusion.
    /// Diffusivity is in base cells squared per unit time. As on the CPU,
    /// the whole hierarchy takes extra cycles when diffusion needs a smaller
    /// step. Each cycle retains the usual fine-level subcycling.
    ///
    /// # Errors
    ///
    /// Rejects non-finite inputs, negative diffusivity and an excessive cycle
    /// count. Propagates errors from GPU dispatches and register readback.
    pub fn advance_with_diffusion(
        &mut self,
        velocity: [f64; 3],
        dt: f64,
        diffusivity: f64,
    ) -> Result<(), GpuError> {
        if dt <= 0.0 {
            return Ok(());
        }
        if !dt.is_finite()
            || !velocity.iter().all(|v| v.is_finite())
            || !diffusivity.is_finite()
            || diffusivity < 0.0
        {
            return Err(GpuError::InvalidConfig(
                "AMR transport requires finite inputs and non-negative diffusivity".to_owned(),
            ));
        }
        if self.thermal_limit.is_some() && velocity.iter().any(|v| *v != 0.) {
            return Err(GpuError::InvalidConfig(
                "adaptive heat advection requires the CPU boundary ledger".into(),
            ));
        }
        let diffusivity = self.thermal_limit.unwrap_or(diffusivity);
        let used = self.used_level;
        let substeps = 1u32 << used;
        let cycles = if diffusivity > 0.0 || velocity.iter().any(|v| *v != 0.) {
            // Mirror Patch3D's bound on outgoing face weights at the finest
            // occupied level. This is independent of the configured split cap.
            let h = 1.0 / f64::from(substeps);
            let speed = velocity.iter().map(|v| v.abs()).sum::<f64>();
            let rate = speed + 4.0 * velocity.len() as f64 * diffusivity / h;
            let cycles = (dt * rate).ceil().max(1.0);
            if cycles > f64::from(u32::MAX) {
                return Err(GpuError::LimitExceeded(
                    "AMR diffusion cycle count exceeds u32".to_owned(),
                ));
            }
            cycles as u32
        } else {
            1
        };
        let cycle_dt = dt / f64::from(cycles);
        for _ in 0..cycles {
            self.step_level(0, velocity, cycle_dt, diffusivity)?;
        }
        Ok(())
    }

    /// Reads every brick's values back, in the order they were uploaded.
    ///
    /// # Errors
    ///
    /// Returns a GPU error if the readback fails.
    pub fn read_bricks(&self) -> Result<Vec<Vec<f64>>, GpuError> {
        let raw = read_bytes(self.device, &self.values, (self.total_cells as u64) * 8)?;
        let mut flat = Vec::with_capacity(self.total_cells);
        for chunk in raw.chunks_exact(8) {
            let pair = decode_ds(chunk);
            flat.push(pair.to_f64());
        }
        Ok(self
            .brick_slots
            .iter()
            .map(|(_, slots)| slots.iter().map(|&slot| flat[slot as usize]).collect())
            .collect())
    }

    /// Pending coarse–fine register mass as `(level, global cell, mass)`.
    #[must_use]
    pub fn take_registers(&self) -> Vec<(u8, [i64; 3], f64)> {
        self.registers
            .iter()
            .map(|(&(level, cell), &mass)| (level, cell, mass))
            .collect()
    }

    /// Cumulative absolute register mass routed through the coarse–fine
    /// register during this stepper's advances.
    #[must_use]
    pub fn register_traffic(&self) -> f64 {
        self.register_traffic
    }

    /// Compute dispatches issued since construction.
    #[must_use]
    pub fn dispatches(&self) -> u32 {
        self.dispatches
    }

    fn step_level(
        &mut self,
        level: u32,
        velocity: [f64; 3],
        dt: f64,
        diffusivity: f64,
    ) -> Result<(), GpuError> {
        self.drain_registers(level)?;
        // Both child substeps must sample the same coarse starting state.
        if level < self.used_level {
            for _ in 0..2 {
                self.step_level(level + 1, velocity, 0.5 * dt, diffusivity)?;
            }
        }
        let view = &self.levels[level as usize];
        let count = view.occupied;
        if count == 0 {
            return Ok(());
        }
        let params = self.step_params(level, velocity, dt, diffusivity, count);
        let queue = self.device.queue();
        queue.write_buffer(&self.params, 0, &params);
        let groups = count.div_ceil(WORKGROUP);
        let max_groups = self.device.limits().max_compute_workgroups_per_dimension;
        if groups > max_groups {
            return Err(GpuError::LimitExceeded(format!(
                "amr3d level {level} needs {groups} workgroups, limit is {max_groups}"
            )));
        }
        let mut encoder =
            self.device
                .wgpu_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("physis amr3d step encoder"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("physis amr3d step"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.step_pipeline);
            pass.set_bind_group(0, &self.step_group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        let level_bytes = u64::from(view.dense) * 8;
        let start = u64::from(view.offset) * 8;
        encoder.copy_buffer_to_buffer(&self.out, start, &self.values, start, level_bytes);
        queue.submit(Some(encoder.finish()));
        self.dispatches += 1;

        if level > 0 && (diffusivity > 0.0 || velocity.iter().any(|component| *component != 0.0)) {
            self.collect_registers(count)?;
        }
        Ok(())
    }

    /// Drops register entries for `level` into their cells before the level
    /// steps, matching `Patch3D::step_level`.
    fn drain_registers(&mut self, level: u32) -> Result<(), GpuError> {
        let keys: Vec<(u8, [i64; 3])> = self
            .registers
            .keys()
            .filter(|(entry_level, _)| u32::from(*entry_level) == level)
            .copied()
            .collect();
        if keys.is_empty() {
            return Ok(());
        }
        let view = &self.levels[level as usize];
        let inv_volume = 1.0 / (1.0 / f64::from(1u32 << level)).powi(3);
        let mut slots = Vec::with_capacity(keys.len());
        let mut masses = Vec::with_capacity(keys.len());
        for key in keys {
            let Some(mass) = self.registers.remove(&key) else {
                continue;
            };
            let [gx, gy, gz] = key.1;
            if gx < 0 || gy < 0 || gz < 0 {
                continue;
            }
            let (gx, gy, gz) = (gx as u32, gy as u32, gz as u32);
            if gx >= view.dims[0] || gy >= view.dims[1] || gz >= view.dims[2] {
                continue;
            }
            let slot = view.offset + (gz * view.dims[1] + gy) * view.dims[0] + gx;
            if !self.host_occupied[slot as usize] {
                continue;
            }
            slots.push(slot);
            masses.push(Ds::from_f64(mass * inv_volume));
        }
        if slots.is_empty() {
            return Ok(());
        }
        self.ensure_drain_capacity(slots.len() as u32)?;
        let queue = self.device.queue();
        let slot_bytes: Vec<u8> = slots.iter().flat_map(|slot| slot.to_le_bytes()).collect();
        let mass_bytes: Vec<u8> = masses
            .iter()
            .flat_map(|mass| [mass.hi.to_le_bytes(), mass.lo.to_le_bytes()].concat())
            .collect();
        queue.write_buffer(&self.drain_slots, 0, &slot_bytes);
        queue.write_buffer(&self.drain_mass, 0, &mass_bytes);
        let params = self.drain_params(slots.len() as u32);
        queue.write_buffer(&self.params, 0, &params);
        let groups = (slots.len() as u32).div_ceil(WORKGROUP);
        let mut encoder =
            self.device
                .wgpu_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("physis amr3d drain encoder"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("physis amr3d drain"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.drain_pipeline);
            pass.set_bind_group(0, &self.drain_group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        queue.submit(Some(encoder.finish()));
        self.dispatches += 1;
        Ok(())
    }

    fn ensure_drain_capacity(&mut self, needed: u32) -> Result<(), GpuError> {
        if needed <= self.drain_capacity {
            return Ok(());
        }
        let capacity = needed.next_power_of_two();
        let slots_bytes = u64::from(capacity) * 4;
        let mass_bytes = u64::from(capacity) * 8;
        check_buffer(self.device, "amr3d drain slots", slots_bytes)?;
        check_buffer(self.device, "amr3d drain mass", mass_bytes)?;
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let wgpu_device = self.device.wgpu_device();
        self.drain_slots = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis amr3d drain slots"),
            size: slots_bytes,
            usage,
            mapped_at_creation: false,
        });
        self.drain_mass = wgpu_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("physis amr3d drain mass"),
            size: mass_bytes,
            usage,
            mapped_at_creation: false,
        });
        self.drain_group = make_drain_group(
            wgpu_device,
            &self.drain_layout,
            &self.params,
            &self.values,
            &self.drain_slots,
            &self.drain_mass,
        );
        self.drain_capacity = capacity;
        Ok(())
    }

    fn collect_registers(&mut self, count: u32) -> Result<(), GpuError> {
        let entries = u64::from(count) * 6;
        let slots_raw = read_bytes(self.device, &self.reg_slots, entries * 4)?;
        let values_raw = read_bytes(self.device, &self.reg_values, entries * 8)?;
        for index in 0..entries as usize {
            let slot_plus_one = u32::from_le_bytes([
                slots_raw[index * 4],
                slots_raw[index * 4 + 1],
                slots_raw[index * 4 + 2],
                slots_raw[index * 4 + 3],
            ]);
            if slot_plus_one == 0 {
                continue;
            }
            let mass = decode_ds(&values_raw[index * 8..index * 8 + 8]).to_f64();
            self.register_traffic += mass.abs();
            if let Some((target_level, cell)) = self.decode_slot(slot_plus_one - 1) {
                *self.registers.entry((target_level, cell)).or_insert(0.0) += mass;
            }
        }
        Ok(())
    }

    fn decode_slot(&self, slot: u32) -> Option<(u8, [i64; 3])> {
        for (level, view) in self.levels.iter().enumerate() {
            if slot < view.offset || slot >= view.offset + view.dense {
                continue;
            }
            let local = slot - view.offset;
            let gx = local % view.dims[0];
            let gy = (local / view.dims[0]) % view.dims[1];
            let gz = local / (view.dims[0] * view.dims[1]);
            return Some((level as u8, [i64::from(gx), i64::from(gy), i64::from(gz)]));
        }
        None
    }

    fn step_params(
        &self,
        level: u32,
        velocity: [f64; 3],
        dt: f64,
        diffusivity: f64,
        count: u32,
    ) -> [u8; PARAMS_BYTES as usize] {
        let mut data = [0u8; PARAMS_BYTES as usize];
        let h = 1.0 / f64::from(1u32 << level);
        let step = 1.0 / f64::from(1u32 << self.max_level);
        let inv_volume = 1.0 / (h * h * h);
        self.write_preamble(&mut data, level, count);
        // The last two words of each level's offset record hold D / distance
        // for that neighbour. Compute the ratio before rounding to double-single.
        for neighbour in 0..MAX_LEVELS {
            let other_h = 1.0 / f64::from(1u32 << neighbour);
            let distance = 0.5 * (h + other_h);
            write_ds(
                &mut data,
                64 + 16 * neighbour + 8,
                Ds::from_f64(diffusivity / distance),
            );
        }
        write_ds(&mut data, 144, Ds::from_f64(h * h * dt));
        write_ds(&mut data, 152, Ds::from_f64(step * step * dt));
        write_ds(&mut data, 160, Ds::from_f64(inv_volume));
        write_ds(&mut data, 168, Ds::from_f64(velocity[0]));
        write_ds(&mut data, 176, Ds::from_f64(velocity[1]));
        write_ds(&mut data, 184, Ds::from_f64(velocity[2]));
        write_ds(&mut data, 192, Ds::from_f64(1.0));
        data
    }

    fn drain_params(&self, count: u32) -> [u8; PARAMS_BYTES as usize] {
        let mut data = [0u8; PARAMS_BYTES as usize];
        self.write_preamble(&mut data, 0, count);
        write_ds(&mut data, 192, Ds::from_f64(1.0));
        data
    }

    fn write_preamble(&self, data: &mut [u8; PARAMS_BYTES as usize], level: u32, count: u32) {
        for (index, view) in self.levels.iter().enumerate() {
            let base = index * 16;
            data[base..base + 4].copy_from_slice(&view.dims[0].to_le_bytes());
            data[base + 4..base + 8].copy_from_slice(&view.dims[1].to_le_bytes());
            data[base + 8..base + 12].copy_from_slice(&view.dims[2].to_le_bytes());
            let offset_base = 64 + index * 16;
            data[offset_base..offset_base + 4].copy_from_slice(&view.offset.to_le_bytes());
            data[offset_base + 4..offset_base + 8].copy_from_slice(&view.cell_offset.to_le_bytes());
        }
        data[128..132].copy_from_slice(&level.to_le_bytes());
        data[132..136].copy_from_slice(&self.used_level.to_le_bytes());
        data[136..140].copy_from_slice(&self.max_level.to_le_bytes());
        data[140..144].copy_from_slice(&count.to_le_bytes());
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

fn make_drain_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    params: &wgpu::Buffer,
    values: &wgpu::Buffer,
    slots: &wgpu::Buffer,
    mass: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("physis amr3d drain group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: values.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: slots.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: mass.as_entire_binding(),
            },
        ],
    })
}

fn check_buffer(device: &Device, label: &str, bytes: u64) -> Result<(), GpuError> {
    let limits = device.limits();
    if bytes > limits.max_storage_buffer_binding_size {
        return Err(GpuError::LimitExceeded(format!(
            "{label} needs {bytes} bytes but the max storage binding is {} bytes",
            limits.max_storage_buffer_binding_size
        )));
    }
    if bytes > limits.max_buffer_size {
        return Err(GpuError::LimitExceeded(format!(
            "{label} needs {bytes} bytes but the max buffer size is {} bytes",
            limits.max_buffer_size
        )));
    }
    Ok(())
}

fn ds_bytes(value: f64) -> [u8; 8] {
    let pair = Ds::from_f64(value);
    let hi = pair.hi.to_le_bytes();
    let lo = pair.lo.to_le_bytes();
    [hi[0], hi[1], hi[2], hi[3], lo[0], lo[1], lo[2], lo[3]]
}

fn decode_ds(bytes: &[u8]) -> Ds {
    Ds {
        hi: f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        lo: f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
    }
}

fn write_ds(data: &mut [u8], offset: usize, value: Ds) {
    data[offset..offset + 4].copy_from_slice(&value.hi.to_le_bytes());
    data[offset + 4..offset + 8].copy_from_slice(&value.lo.to_le_bytes());
}

fn read_bytes(device: &Device, source: &wgpu::Buffer, byte_len: u64) -> Result<Vec<u8>, GpuError> {
    let staging = device.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("physis amr3d readback"),
        size: byte_len.max(4),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if byte_len > 0 {
        let mut encoder =
            device
                .wgpu_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("physis amr3d readback encoder"),
                });
        encoder.copy_buffer_to_buffer(source, 0, &staging, 0, byte_len);
        device.queue().submit(Some(encoder.finish()));
    }
    map_buffer(device, &staging, byte_len.max(4))
}

#[cfg(test)]
mod tests {
    use super::{DRAIN_WGSL, STEP_WGSL};
    use crate::float_float::WGSL as DS_WGSL;

    #[test]
    fn kernels_parse_and_validate() {
        for (name, body) in [("step", STEP_WGSL), ("drain", DRAIN_WGSL)] {
            let source = format!("{DS_WGSL}\n{body}");
            let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|error| {
                panic!("amr3d {name} parses: {}", error.emit_to_string(&source))
            });
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            validator
                .validate(&module)
                .unwrap_or_else(|error| panic!("amr3d {name} validates: {error}"));
        }
    }
}

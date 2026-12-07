// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: Apache-2.0

//! Evaluation of a [`LandmarkField`] on a grid on the GPU, as
//! [`LandmarkField::evaluate_grid`] does on the CPU.
//!
//! A fitted field can have coefficients far larger than the displacement it describes (terms that
//! largely cancel), so the device works in double-single arithmetic (pairs of `f32`, about 44
//! significant bits) and never evaluates an exponential: with `G = MᵀM` for the grid's matrix
//! `M` (direction times spacing) the squared distance of a voxel to a landmark is
//! `Σ G_aa Δ_a² + 2 Σ_{a<b} G_ab Δ_a Δ_b` in index offsets `Δ`, so the host tabulates, per
//! landmark and axis, `G_aa Δ_a²` and `exp(−G_aa Δ_a² / ρ²)` over the landmark's support in
//! `f64`, and the device multiplies the three factors. Off-diagonal terms (sheared or rounded
//! directions) enter through a third-order series, used while it is exact to about 1e-10 (the
//! cross term below 1e-3 of `ρ²` everywhere in the support); grids beyond that are evaluated on
//! the CPU. A voxel takes a landmark's term where the squared distance is at most `(4ρ)²`, as on
//! the CPU, and the terms are added in landmark order.
//!
//! The host splits the grid into tiles of 8 × 8 × 8 voxels (8 × 8 × 1 for grids thinner than eight
//! voxels or when eight slices exceed the storage binding limit) and lists per tile the landmarks whose support meets it; large grids run in slabs of
//! whole tiles along the third axis, each within the device's storage binding limit.

use bytemuck::{Pod, Zeroable};
use fastwarp_reg::field_ops::VectorField;
use fastwarp_reg::landmark::{LandmarkField, CUTOFF_RADII};
use fastwarp_reg::linalg::{mat3_inverse, Vec3};
use fastwarp_reg::Grid;
use rayon::prelude::*;

use crate::device::{block_gpu, GpuContext};
use crate::error::{GpuError, GpuResult};

const SRC: &str = include_str!("shaders/landmark_eval.wgsl");
const TILE_XY: usize = 8;
const TILE_Z: usize = 8;
const MAX_CROSS: f64 = 1e-3;
const STORAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_SRC)
    .union(wgpu::BufferUsages::COPY_DST);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    size: [u32; 4],
    tiles: [u32; 4],
    zero: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuLandmark {
    lo: [i32; 4],
    hi: [i32; 4],
    base: [u32; 4],
    c_hi: [f32; 4],
    c_lo: [f32; 4],
    cross: [f32; 4],
    centre: [f32; 4],
    c_hh: [f32; 4],
    c_hl: [f32; 4],
}

type Built = (GpuLandmark, Vec<[f32; 4]>, f64);

struct Prepared {
    landmarks: Vec<GpuLandmark>,
    tables: Vec<[f32; 4]>,
    tiles: [usize; 3],
    tile_z: usize,
    crossed: bool,
}

/// The compiled landmark evaluation kernel.
pub struct GpuLandmarkEval {
    pipeline: wgpu::ComputePipeline,
}

impl GpuLandmarkEval {
    /// Compiles the kernel; an error on wasm32 (use [`Self::new_async`]).
    pub fn new(ctx: &GpuContext) -> GpuResult<Self> {
        block_gpu("GpuLandmarkEval::new", Self::new_async(ctx))
    }

    /// Async [`Self::new`].
    pub async fn new_async(ctx: &GpuContext) -> GpuResult<Self> {
        let pipeline = ctx
            .compile_async("k_landmark_eval", SRC, "k_landmark_eval")
            .await?;
        Ok(Self { pipeline })
    }

    /// Whether [`Self::evaluate_grid`] runs `field` on `grid` on the device (`false`: the
    /// grid's axes are too far from orthogonal for the series of the cross term, and the CPU
    /// evaluates it, or the grid's direction is singular, and [`Self::evaluate_grid`] fails).
    pub fn runs_on_device(field: &LandmarkField, grid: &Grid) -> bool {
        field.is_empty() || matches!(prepare(field, grid, 1), Ok(Some(_)))
    }

    /// `field` at every voxel of `grid`, within about 1e-10 of the largest sum of absolute
    /// terms of [`LandmarkField::evaluate_grid`]; see [`Self::runs_on_device`] for the grids
    /// evaluated on the CPU. An error on wasm32 (use [`Self::evaluate_grid_async`]).
    pub fn evaluate_grid(
        &self,
        ctx: &GpuContext,
        field: &LandmarkField,
        grid: &Grid,
    ) -> GpuResult<VectorField> {
        block_gpu(
            "GpuLandmarkEval::evaluate_grid",
            self.evaluate_grid_async(ctx, field, grid),
        )
    }

    /// Async [`Self::evaluate_grid`].
    pub async fn evaluate_grid_async(
        &self,
        ctx: &GpuContext,
        field: &LandmarkField,
        grid: &Grid,
    ) -> GpuResult<VectorField> {
        let size = grid.size();
        let (nx, ny, nz) = (size[0], size[1], size[2]);
        let plane = nx * ny;
        let mut data: Vec<Vec3> = vec![[0.0; 3]; grid.num_voxels()];
        let prep = if field.is_empty() {
            None
        } else {
            let limit = ctx.device.limits().max_storage_buffer_binding_size;
            let tile_z = if nz < TILE_Z || (3 * plane * TILE_Z * 4) as u64 > limit {
                1
            } else {
                TILE_Z
            };
            match prepare(field, grid, tile_z)? {
                Some(p) => Some(p),
                None => {
                    return field
                        .evaluate_grid(grid)
                        .map_err(|e| GpuError::Invalid(e.to_string()))
                }
            }
        };
        if let Some(prep) = prep.filter(|p| !p.landmarks.is_empty()) {
            let limits = ctx.device.limits();
            let limit = limits.max_storage_buffer_binding_size;
            let max_groups = u64::from(limits.max_compute_workgroups_per_dimension);
            if prep.tiles[0] as u64 > max_groups || prep.tiles[1] as u64 > max_groups {
                return Err(GpuError::Invalid(format!(
                    "landmark grid {size:?} needs more than {max_groups} workgroups along an axis"
                )));
            }
            let slab_bytes = (3 * plane * prep.tile_z * 4) as u64;
            if slab_bytes > limit {
                return Err(GpuError::Invalid(format!(
                    "one slab of {} voxels of the landmark grid exceeds the storage binding limit",
                    plane * prep.tile_z
                )));
            }
            for (what, bytes) in [
                (
                    "landmarks",
                    prep.landmarks.len() * std::mem::size_of::<GpuLandmark>(),
                ),
                ("landmark tables", prep.tables.len() * 16),
            ] {
                if bytes as u64 > limit {
                    return Err(GpuError::Invalid(format!(
                        "the {what} exceed the storage binding limit"
                    )));
                }
            }
            let depth = ((limit / slab_bytes) as usize)
                .min(max_groups as usize)
                .min(prep.tiles[2])
                .max(1);
            let landmarks = buffer_with(ctx, "landmarks", bytemuck::cast_slice(&prep.landmarks))?;
            let tables = buffer_with(ctx, "landmark tables", bytemuck::cast_slice(&prep.tables))?;
            let mut t0 = 0;
            while t0 < prep.tiles[2] {
                let mut d = depth.min(prep.tiles[2] - t0);
                let (offsets, ids) = loop {
                    let lists = tile_lists(&prep, t0, d);
                    if (lists.1.len() as u64) * 4 <= limit || d == 1 {
                        break lists;
                    }
                    d = d.div_ceil(2);
                };
                if (ids.len() as u64) * 4 > limit {
                    return Err(GpuError::Invalid(
                        "the landmark lists of one slab exceed the storage binding limit".into(),
                    ));
                }
                let k0 = t0 * prep.tile_z;
                let k1 = ((t0 + d) * prep.tile_z).min(nz);
                let voxels = plane * (k1 - k0);
                let params = Params {
                    size: [nx as u32, ny as u32, (k1 - k0) as u32, prep.tile_z as u32],
                    tiles: [
                        prep.tiles[0] as u32,
                        prep.tiles[1] as u32,
                        k0 as u32,
                        u32::from(prep.crossed),
                    ],
                    zero: [0; 4],
                };
                let uniform = ctx.uniform("landmark params", &params)?;
                let offsets =
                    buffer_with(ctx, "landmark tile offsets", bytemuck::cast_slice(&offsets))?;
                let ids = buffer_with(ctx, "landmark tile lists", bytemuck::cast_slice(&ids))?;
                let out_bytes = (3 * voxels * 4) as u64;
                let out = ctx.scoped("landmark field", out_bytes, || {
                    ctx.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("landmark field"),
                        size: out_bytes,
                        usage: STORAGE,
                        mapped_at_creation: false,
                    })
                })?;
                let bind = ctx.bind(
                    &self.pipeline,
                    &[&uniform, &landmarks, &tables, &offsets, &ids, &out],
                )?;
                let mut encoder =
                    ctx.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("landmark eval"),
                        });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("landmark eval"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.pipeline);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(prep.tiles[0] as u32, prep.tiles[1] as u32, d as u32);
                }
                ctx.queue.submit([encoder.finish()]);
                let slab = &mut data[k0 * plane..k1 * plane];
                ctx.read_bytes_with_async(&out, out_bytes, move |bytes| {
                    let owned: Vec<f32>;
                    let values: &[f32] = match bytemuck::try_cast_slice(bytes) {
                        Ok(v) => v,
                        Err(_) => {
                            owned = bytemuck::pod_collect_to_vec(bytes);
                            &owned
                        }
                    };
                    const CHUNK: usize = 1 << 14;
                    slab.par_chunks_mut(CHUNK)
                        .enumerate()
                        .for_each(|(c, part)| {
                            for (k, cell) in part.iter_mut().enumerate() {
                                let v = c * CHUNK + k;
                                *cell = [
                                    f64::from(values[v]),
                                    f64::from(values[voxels + v]),
                                    f64::from(values[2 * voxels + v]),
                                ];
                            }
                        });
                })
                .await?;
                t0 += d;
            }
        }
        VectorField::from_vec(*grid, data).map_err(|e| GpuError::Invalid(e.to_string()))
    }
}

fn buffer_with(ctx: &GpuContext, label: &str, bytes: &[u8]) -> GpuResult<wgpu::Buffer> {
    let size = (bytes.len() as u64).max(16).next_multiple_of(16);
    let buffer = ctx.scoped(label, size, || {
        ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: STORAGE,
            mapped_at_creation: false,
        })
    })?;
    if !bytes.is_empty() {
        ctx.queue.write_buffer(&buffer, 0, bytes);
    }
    Ok(buffer)
}

fn split(v: f64) -> (f32, f32) {
    let hi = v as f32;
    (hi, (v - f64::from(hi)) as f32)
}

fn high_bits(v: f32) -> f32 {
    f32::from_bits(v.to_bits() & 0xffff_f000)
}

fn axis_range(centre: f64, half: f64, n: usize) -> Option<(usize, usize)> {
    let lo = (centre - half).ceil().max(0.0);
    let hi = (centre + half).floor().min(n as f64 - 1.0);
    if !(lo.is_finite() && hi.is_finite()) || lo > hi {
        return None;
    }
    Some((lo as usize, hi as usize))
}

fn prepare(field: &LandmarkField, grid: &Grid, tile_z: usize) -> GpuResult<Option<Prepared>> {
    let size = grid.size();
    let spacing = grid.spacing();
    let mut m = grid.direction();
    for row in &mut m {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell *= spacing[c];
        }
    }
    let inverse = mat3_inverse(&m)
        .ok_or_else(|| GpuError::Invalid("landmark grid: singular direction".into()))?;
    let half_per_mm: Vec3 = std::array::from_fn(|a| {
        let r = inverse[a];
        (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt()
    });
    let g = |a: usize, b: usize| (0..3).map(|r| m[r][a] * m[r][b]).sum::<f64>();
    let gram = [g(0, 0), g(1, 1), g(2, 2)];
    let cross = [2.0 * g(0, 1), 2.0 * g(0, 2), 2.0 * g(1, 2)];
    let crossed = cross.iter().any(|c| *c != 0.0);
    let ext = [TILE_XY, TILE_XY, tile_z];
    let tiles = [
        size[0].div_ceil(ext[0]),
        size[1].div_ceil(ext[1]),
        size[2].div_ceil(ext[2]),
    ];
    let built: Vec<Option<Built>> = field
        .centres()
        .par_iter()
        .zip(field.radii().par_iter())
        .zip(field.coefficients().par_iter())
        .map(|((&t, &rho), &c)| {
            let (lo, hi, index) = support(grid, t, rho, &half_per_mm)?;
            let inv_r2 = 1.0 / (rho * rho);
            let reach = [0, 1, 2].map(|a| {
                (hi[a] as f64 - index[a])
                    .abs()
                    .max((index[a] - lo[a] as f64).abs())
            });
            let bound = (cross[0].abs() * reach[0] * reach[1]
                + cross[1].abs() * reach[0] * reach[2]
                + cross[2].abs() * reach[1] * reach[2])
                * inv_r2;
            let mut table = Vec::with_capacity((0..3).map(|a| hi[a] - lo[a] + 1).sum());
            let mut base = [0u32; 4];
            for a in 0..3 {
                base[a] = table.len() as u32;
                for i in lo[a]..=hi[a] {
                    let delta = i as f64 - index[a];
                    let q = gram[a] * delta * delta;
                    let (e_hi, e_lo) = split((-q * inv_r2).exp());
                    let (q_hi, q_lo) = split(q);
                    table.push([e_hi, e_lo, q_hi, q_lo]);
                }
            }
            let reach2 = (CUTOFF_RADII * rho) * (CUTOFF_RADII * rho);
            let parts = [split(c[0]), split(c[1]), split(c[2]), split(reach2)];
            let c_hh = parts.map(|p| high_bits(p.0));
            let landmark = GpuLandmark {
                lo: [lo[0] as i32, lo[1] as i32, lo[2] as i32, 0],
                hi: [hi[0] as i32, hi[1] as i32, hi[2] as i32, 0],
                base,
                c_hi: parts.map(|p| p.0),
                c_lo: parts.map(|p| p.1),
                cross: [cross[0] as f32, cross[1] as f32, cross[2] as f32, 0.0],
                centre: [
                    (index[0] - lo[0] as f64) as f32,
                    (index[1] - lo[1] as f64) as f32,
                    (index[2] - lo[2] as f64) as f32,
                    inv_r2 as f32,
                ],
                c_hh,
                c_hl: [0, 1, 2, 3].map(|a| parts[a].0 - c_hh[a]),
            };
            Some((landmark, table, bound))
        })
        .collect();
    if built
        .iter()
        .flatten()
        .any(|(_, _, bound)| *bound > MAX_CROSS)
    {
        return Ok(None);
    }
    let mut landmarks = Vec::with_capacity(built.len());
    let mut tables: Vec<[f32; 4]> =
        Vec::with_capacity(built.iter().flatten().map(|(_, t, _)| t.len()).sum());
    for (mut landmark, table, _) in built.into_iter().flatten() {
        let start = tables.len() as u32;
        for a in 0..3 {
            landmark.base[a] += start;
        }
        tables.extend_from_slice(&table);
        landmarks.push(landmark);
    }
    if landmarks.len() > u32::MAX as usize || tables.len() > u32::MAX as usize {
        return Err(GpuError::Invalid(
            "too many landmarks for the GPU path".into(),
        ));
    }
    Ok(Some(Prepared {
        landmarks,
        tables,
        tiles,
        tile_z: ext[2],
        crossed,
    }))
}

fn support(
    grid: &Grid,
    t: Vec3,
    rho: f64,
    half_per_mm: &Vec3,
) -> Option<([usize; 3], [usize; 3], Vec3)> {
    let size = grid.size();
    let index = grid.point_to_index(t);
    let reach = CUTOFF_RADII * rho;
    let mut lo = [0usize; 3];
    let mut hi = [0usize; 3];
    for a in 0..3 {
        let half = reach * half_per_mm[a] * (1.0 + 1e-12) + 1e-9;
        let (l, h) = axis_range(index[a], half, size[a])?;
        lo[a] = l;
        hi[a] = h;
    }
    Some((lo, hi, index))
}

fn tile_lists(prep: &Prepared, t0: usize, depth: usize) -> (Vec<u32>, Vec<u32>) {
    let [tx, ty, _] = prep.tiles;
    let ext = [TILE_XY, TILE_XY, prep.tile_z];
    let boxes: Vec<([usize; 3], [usize; 3])> = prep
        .landmarks
        .iter()
        .map(|l| {
            (
                [0, 1, 2].map(|a| l.lo[a] as usize / ext[a]),
                [0, 1, 2].map(|a| l.hi[a] as usize / ext[a]),
            )
        })
        .collect();
    let rows: Vec<Vec<Vec<u32>>> = (0..depth * ty)
        .into_par_iter()
        .map(|r| {
            let (z, y) = (t0 + r / ty, r % ty);
            let mut row: Vec<Vec<u32>> = vec![Vec::new(); tx];
            for (l, (lo, hi)) in boxes.iter().enumerate() {
                if z < lo[2] || z > hi[2] || y < lo[1] || y > hi[1] {
                    continue;
                }
                for list in &mut row[lo[0]..=hi[0]] {
                    list.push(l as u32);
                }
            }
            row
        })
        .collect();
    let mut offsets = Vec::with_capacity(depth * ty * tx + 1);
    offsets.push(0u32);
    let mut total = 0u32;
    for list in rows.iter().flatten() {
        total += list.len() as u32;
        offsets.push(total);
    }
    let mut ids = Vec::with_capacity(total as usize);
    for list in rows.iter().flatten() {
        ids.extend_from_slice(list);
    }
    (offsets, ids)
}

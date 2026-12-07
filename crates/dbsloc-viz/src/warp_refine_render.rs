// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::sync::Arc;
use std::time::Instant;

use fastwarp_reg::dense_field::compose_field;
use fastwarp_reg::field_ops::VectorField;
use fastwarp_reg::transform::{DisplacementField, TransformChain, TransformElem};
use fastwarp_reg::Grid;
use rayon::prelude::*;

use crate::atlas_marching::{
    crop_field, nonzero_crop, prepare_mask_values, read_nifti_volume_f32, split_hemisphere,
    LeadRoiSource,
};
use crate::error::{VizError, VizResult};
use crate::refine_volume::{Affine, RefinePlane, RefineVolume, VolumeGeometry};

pub(crate) type P3 = [f64; 3];
pub(crate) type Segment = [[f32; 2]; 2];

pub(crate) const MAX_PANE_SIDE: usize = 512;
pub(crate) const MAX_PREVIEW_FACTOR: u32 = 4;

pub(crate) fn flip_xy(p: P3) -> P3 {
    [-p[0], -p[1], p[2]]
}

fn add3(a: P3, b: P3) -> P3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn reg_error(what: &str, e: impl std::fmt::Display) -> VizError {
    VizError::NiftiLoad(format!("{what}: {e}"))
}

fn catmull_rom(t: f64) -> [f64; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        0.5 * (-t3 + 2.0 * t2 - t),
        0.5 * (3.0 * t3 - 5.0 * t2 + 2.0),
        0.5 * (-3.0 * t3 + 4.0 * t2 + t),
        0.5 * (t3 - t2),
    ]
}

#[derive(Clone, Debug)]
pub(crate) struct GridField {
    grid: Grid,
    data: Vec<[f32; 3]>,
    active: Option<([i64; 3], [i64; 3])>,
}

impl GridField {
    pub(crate) fn zeros(grid: Grid) -> Self {
        Self {
            data: vec![[0.0; 3]; grid.num_voxels()],
            grid,
            active: None,
        }
    }

    pub(crate) fn from_vector_field(field: &VectorField) -> Self {
        let data = field
            .data()
            .iter()
            .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
            .collect();
        let mut out = Self {
            grid: *field.grid(),
            data,
            active: None,
        };
        out.refresh_active();
        out
    }

    pub(crate) fn data_mut(&mut self) -> &mut [[f32; 3]] {
        &mut self.data
    }

    pub(crate) fn grid(&self) -> &Grid {
        &self.grid
    }

    pub(crate) fn include_box(&mut self, lo: [i64; 3], hi: [i64; 3]) {
        self.active = Some(match self.active {
            Some((a, b)) => (
                [a[0].min(lo[0]), a[1].min(lo[1]), a[2].min(lo[2])],
                [b[0].max(hi[0]), b[1].max(hi[1]), b[2].max(hi[2])],
            ),
            None => (lo, hi),
        });
    }

    pub(crate) fn clear(&mut self) {
        let Some((lo, hi)) = self.active.take() else {
            return;
        };
        let size = self.grid.size();
        for k in lo[2].max(0)..=hi[2].min(size[2] as i64 - 1) {
            for j in lo[1].max(0)..=hi[1].min(size[1] as i64 - 1) {
                for i in lo[0].max(0)..=hi[0].min(size[0] as i64 - 1) {
                    let idx = self.grid.linear_index(i as usize, j as usize, k as usize);
                    self.data[idx] = [0.0; 3];
                }
            }
        }
    }

    pub(crate) fn refresh_active(&mut self) {
        let mut lo = [i64::MAX; 3];
        let mut hi = [i64::MIN; 3];
        for (idx, v) in self.data.iter().enumerate() {
            if v.iter().all(|c| *c == 0.0) {
                continue;
            }
            let ijk = self.grid.ijk(idx);
            for a in 0..3 {
                lo[a] = lo[a].min(ijk[a] as i64);
                hi[a] = hi[a].max(ijk[a] as i64);
            }
        }
        self.active = (lo[0] <= hi[0]).then_some((lo, hi));
    }

    #[cfg(test)]
    pub(crate) fn is_zero(&self) -> bool {
        self.active.is_none()
    }

    pub(crate) fn cubic(&self, p_lps: P3) -> P3 {
        let Some((lo, hi)) = self.active else {
            return [0.0; 3];
        };
        let size = self.grid.size();
        let c = self.grid.point_to_index(p_lps);
        let mut first = [0i64; 3];
        let mut len = [0usize; 3];
        let mut w = [[0.0f64; 4]; 3];
        for a in 0..3 {
            if !c[a].is_finite() {
                return [0.0; 3];
            }
            let n = size[a] as i64;
            if n < 1 {
                return [0.0; 3];
            }
            let x = c[a].clamp(0.0, (n - 1) as f64);
            let mut i = x.floor() as i64;
            let mut f = x - i as f64;
            if i >= n - 1 {
                i = n - 1;
                f = 0.0;
            }
            let left = i >= 1;
            let right = i + 2 < n;
            (first[a], len[a]) = if f == 0.0 {
                w[a][0] = 1.0;
                (i, 1)
            } else if left && right {
                w[a] = catmull_rom(f);
                (i - 1, 4)
            } else if right {
                w[a][..3].copy_from_slice(&[
                    (f - 1.0) * (f - 2.0) / 2.0,
                    -f * (f - 2.0),
                    f * (f - 1.0) / 2.0,
                ]);
                (i, 3)
            } else if left {
                w[a][..3].copy_from_slice(&[
                    f * (f - 1.0) / 2.0,
                    (1.0 + f) * (1.0 - f),
                    (f + 1.0) * f / 2.0,
                ]);
                (i - 1, 3)
            } else {
                w[a][..2].copy_from_slice(&[1.0 - f, f]);
                (i, 2)
            };
            if first[a] + len[a] as i64 - 1 < lo[a] || first[a] > hi[a] {
                return [0.0; 3];
            }
        }
        let mut out = [0.0f64; 3];
        for (dk, wk) in w[2][..len[2]].iter().enumerate() {
            let k = (first[2] + dk as i64) as usize;
            for (dj, wj) in w[1][..len[1]].iter().enumerate() {
                let j = (first[1] + dj as i64) as usize;
                let wjk = wj * wk;
                for (di, wi) in w[0][..len[0]].iter().enumerate() {
                    let i = (first[0] + di as i64) as usize;
                    let v = &self.data[self.grid.linear_index(i, j, k)];
                    let ww = wi * wjk;
                    out[0] += ww * f64::from(v[0]);
                    out[1] += ww * f64::from(v[1]);
                    out[2] += ww * f64::from(v[2]);
                }
            }
        }
        out
    }
}

pub(crate) struct DenseMap {
    field: DisplacementField,
    chain: TransformChain,
}

impl DenseMap {
    pub(crate) fn new(chain: TransformChain, grid: &Grid) -> VizResult<Self> {
        let field = compose_field(&chain, grid).map_err(|e| reg_error("dense field", e))?;
        Ok(Self { field, chain })
    }

    pub(crate) fn map(&self, p_lps: P3) -> P3 {
        match self.field.displacement_at(p_lps) {
            Some(d) => add3(p_lps, d),
            None => self.chain.apply(p_lps),
        }
    }
}

pub(crate) fn first_field_grid(chain: &TransformChain) -> Option<Grid> {
    chain.queue().iter().find_map(|e| match e {
        TransformElem::DisplacementField(f) => Some(*f.grid()),
        _ => None,
    })
}

pub(crate) struct Mapping {
    pub(crate) dense: DenseMap,
    pub(crate) correction: Option<GridField>,
    pub(crate) temporary: Option<GridField>,
}

impl Mapping {
    pub(crate) fn corrected_lps(&self, y_lps: P3) -> P3 {
        let z = match &self.temporary {
            Some(w) => add3(y_lps, w.cubic(y_lps)),
            None => y_lps,
        };
        match &self.correction {
            Some(u) => add3(z, u.cubic(z)),
            None => z,
        }
    }

    pub(crate) fn map_ras(&self, y_ras: P3, automatic: bool) -> P3 {
        let y = flip_xy(y_ras);
        let q = if automatic { y } else { self.corrected_lps(y) };
        flip_xy(self.dense.map(q))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PaneGrid {
    pub(crate) plane: RefinePlane,
    pub(crate) slice: usize,
    pub(crate) nu: usize,
    pub(crate) nv: usize,
    origin: P3,
    du: P3,
    dv: P3,
}

impl PaneGrid {
    pub(crate) fn new(
        geom: &VolumeGeometry,
        plane: RefinePlane,
        slice: usize,
        step_mm: f64,
    ) -> Self {
        let (eu, ev) = geom.plane_extent_mm(plane);
        let step = step_mm.max(1e-3);
        let nu = ((eu / step).round() as usize).clamp(2, MAX_PANE_SIDE);
        let nv = ((ev / step).round() as usize).clamp(2, MAX_PANE_SIDE);
        let s = slice as f64;
        let at = |a: f64, b: f64| {
            geom.world_for_plane_uv(plane, (a + 0.5) / nu as f64, (b + 0.5) / nv as f64, s)
        };
        let origin = at(0.0, 0.0);
        let pu = at(1.0, 0.0);
        let pv = at(0.0, 1.0);
        Self {
            plane,
            slice,
            nu,
            nv,
            origin,
            du: [pu[0] - origin[0], pu[1] - origin[1], pu[2] - origin[2]],
            dv: [pv[0] - origin[0], pv[1] - origin[1], pv[2] - origin[2]],
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.nu * self.nv
    }

    #[cfg(test)]
    pub(crate) fn axis_aligned(nu: usize, nv: usize, origin: P3, step: f64) -> Self {
        Self {
            plane: RefinePlane::Axial,
            slice: 0,
            nu,
            nv,
            origin,
            du: [step, 0.0, 0.0],
            dv: [0.0, step, 0.0],
        }
    }

    pub(crate) fn point(&self, a: f64, b: f64) -> P3 {
        [
            self.origin[0] + a * self.du[0] + b * self.dv[0],
            self.origin[1] + a * self.du[1] + b * self.dv[1],
            self.origin[2] + a * self.du[2] + b * self.dv[2],
        ]
    }

    pub(crate) fn uv(&self, a: f32, b: f32) -> (f64, f64) {
        (
            (f64::from(a) + 0.5) / self.nu as f64,
            (f64::from(b) + 0.5) / self.nv as f64,
        )
    }
}

pub(crate) const DISPLAY_GRID_MIN_MM: f64 = 1.0;

pub(crate) fn display_grid(fixed: &Grid) -> VizResult<Grid> {
    let sp = fixed.spacing();
    let finest = sp[0].min(sp[1]).min(sp[2]);
    if finest >= DISPLAY_GRID_MIN_MM {
        return Ok(*fixed);
    }
    let n = fixed.size();
    let size = [0, 1, 2].map(|a| {
        let extent = n[a].saturating_sub(1) as f64 * sp[a];
        (extent / DISPLAY_GRID_MIN_MM - 1e-9).ceil() as usize + 1
    });
    Grid::new(
        size,
        [DISPLAY_GRID_MIN_MM; 3],
        fixed.origin(),
        fixed.direction(),
    )
    .map_err(|e| VizError::Refine(format!("the display grid: {e}")))
}

pub(crate) fn full_step_mm(geom: &VolumeGeometry) -> f64 {
    let sp = geom.spacing();
    let fine = sp[0].min(sp[1]).min(sp[2]) * 0.5;
    let mut longest: f64 = 0.0;
    for plane in RefinePlane::ALL {
        let (eu, ev) = geom.plane_extent_mm(plane);
        longest = longest.max(eu).max(ev);
    }
    fine.max(longest / MAX_PANE_SIDE as f64)
}

fn to_f32(p: P3) -> [f32; 3] {
    [p[0] as f32, p[1] as f32, p[2] as f32]
}

pub(crate) fn fixed_points(g: &PaneGrid, out: &mut Vec<[f32; 3]>) {
    out.clear();
    out.resize(g.len(), [0.0; 3]);
    out.par_chunks_mut(g.nu).enumerate().for_each(|(b, row)| {
        for (a, o) in row.iter_mut().enumerate() {
            *o = to_f32(g.point(a as f64, b as f64));
        }
    });
}

pub(crate) fn mapped_points(g: &PaneGrid, m: &Mapping, automatic: bool, out: &mut Vec<[f32; 3]>) {
    out.clear();
    out.resize(g.len(), [0.0; 3]);
    out.par_chunks_mut(g.nu).enumerate().for_each(|(b, row)| {
        for (a, o) in row.iter_mut().enumerate() {
            *o = to_f32(m.map_ras(g.point(a as f64, b as f64), automatic));
        }
    });
}

pub(crate) fn sample_volume(vol: &RefineVolume, pts: &[[f32; 3]], out: &mut Vec<f32>) {
    out.clear();
    out.resize(pts.len(), f32::NAN);
    out.par_chunks_mut(1024)
        .zip(pts.par_chunks(1024))
        .for_each(|(o, p)| {
            for (v, q) in o.iter_mut().zip(p) {
                let ijk = vol.world_to_voxel_f([f64::from(q[0]), f64::from(q[1]), f64::from(q[2])]);
                *v = vol.sample_trilinear(ijk);
            }
        });
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Window {
    pub(crate) center: f32,
    pub(crate) width: f32,
}

impl Window {
    fn grey(self, v: f32) -> f32 {
        let w = self.width.max(1e-6);
        ((v - (self.center - 0.5 * w)) / w).clamp(0.0, 1.0)
    }
}

pub(crate) struct Compose<'a> {
    pub(crate) subject: Option<(&'a [f32], Window)>,
    pub(crate) template: Option<(&'a [f32], Window, f32)>,
}

pub(crate) fn compose_rgba(n: usize, c: &Compose<'_>, out: &mut Vec<u8>) {
    out.clear();
    out.resize(n * 4, 255);
    out.par_chunks_mut(4 * 1024)
        .enumerate()
        .for_each(|(chunk, px)| {
            let start = chunk * 1024;
            for (k, p) in px.chunks_mut(4).enumerate() {
                let i = start + k;
                let mut g = match c.subject {
                    Some((vals, w)) => {
                        let v = vals[i];
                        if v.is_finite() {
                            w.grey(v)
                        } else {
                            0.0
                        }
                    }
                    None => 0.0,
                };
                if let Some((vals, w, alpha)) = c.template {
                    let v = vals[i];
                    if v.is_finite() && alpha > 0.0 {
                        g = g * (1.0 - alpha) + w.grey(v) * alpha;
                    }
                }
                let b = (g * 255.0).round() as u8;
                p[0] = b;
                p[1] = b;
                p[2] = b;
            }
        });
}

fn lerp_edge(a: f32, b: f32, level: f32) -> f32 {
    let d = b - a;
    if d.abs() < 1e-12 {
        0.5
    } else {
        ((level - a) / d).clamp(0.0, 1.0)
    }
}

pub(crate) fn contour_segments(
    values: &[f32],
    width: usize,
    height: usize,
    level: f32,
    offset: [f32; 2],
    out: &mut Vec<Segment>,
) {
    if width < 2 || height < 2 || values.len() < width * height {
        return;
    }
    let val = |a: usize, b: usize| {
        let v = values[b * width + a];
        if v.is_finite() {
            v
        } else {
            0.0
        }
    };
    for b in 0..height - 1 {
        for a in 0..width - 1 {
            let v0 = val(a, b);
            let v1 = val(a + 1, b);
            let v2 = val(a + 1, b + 1);
            let v3 = val(a, b + 1);
            let case = usize::from(v0 >= level)
                | (usize::from(v1 >= level) << 1)
                | (usize::from(v2 >= level) << 2)
                | (usize::from(v3 >= level) << 3);
            if case == 0 || case == 15 {
                continue;
            }
            let x = offset[0] + a as f32;
            let y = offset[1] + b as f32;
            let e0 = [x + lerp_edge(v0, v1, level), y];
            let e1 = [x + 1.0, y + lerp_edge(v1, v2, level)];
            let e2 = [x + lerp_edge(v3, v2, level), y + 1.0];
            let e3 = [x, y + lerp_edge(v0, v3, level)];
            let centre_in = 0.25 * (v0 + v1 + v2 + v3) >= level;
            match case {
                1 | 14 => out.push([e3, e0]),
                2 | 13 => out.push([e0, e1]),
                3 | 12 => out.push([e3, e1]),
                4 | 11 => out.push([e1, e2]),
                6 | 9 => out.push([e0, e2]),
                7 | 8 => out.push([e3, e2]),
                5 => {
                    if centre_in {
                        out.push([e3, e2]);
                        out.push([e0, e1]);
                    } else {
                        out.push([e3, e0]);
                        out.push([e1, e2]);
                    }
                }
                10 => {
                    if centre_in {
                        out.push([e3, e0]);
                        out.push([e1, e2]);
                    } else {
                        out.push([e3, e2]);
                        out.push([e0, e1]);
                    }
                }
                _ => {}
            }
        }
    }
}

pub(crate) struct AtlasMask {
    vol: RefineVolume,
    level: f32,
    lo: [f32; 3],
    hi: [f32; 3],
}

impl AtlasMask {
    pub(crate) fn from_parts(
        dims: [usize; 3],
        affine: Affine,
        data: Vec<f32>,
        level: f32,
    ) -> VizResult<Self> {
        let vol = RefineVolume::from_parts(dims, affine, data)?;
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for corner in 0..8usize {
            let ijk = [0, 1, 2].map(|a| {
                if corner >> a & 1 == 1 {
                    dims[a] as f64 - 0.5
                } else {
                    -0.5
                }
            });
            let w = vol.voxel_to_world_f(ijk);
            for a in 0..3 {
                lo[a] = lo[a].min(w[a] as f32);
                hi[a] = hi[a].max(w[a] as f32);
            }
        }
        Ok(Self { vol, level, lo, hi })
    }

    pub(crate) fn load(src: &LeadRoiSource) -> VizResult<Option<Self>> {
        let (hdr, n0, n1, n2, mut data) = read_nifti_volume_f32(&src.path)?;
        let dims = (n0, n1, n2);
        if let Some(split) = src.split {
            split_hemisphere(&hdr, dims, &mut data, split);
        }
        let Some(level) = prepare_mask_values(&mut data, src.threshold) else {
            return Ok(None);
        };
        let Some((origin, sub)) = nonzero_crop(dims, &data, 1) else {
            return Ok(None);
        };
        let cropped = crop_field(dims, &data, origin, sub);
        let mut affine = fastwarp_core::nifti_affine::header_affine(&hdr);
        let o = origin.map(|v| v as f64);
        for row in affine.iter_mut().take(3) {
            row[3] += row[0] * o[0] + row[1] * o[1] + row[2] * o[2];
        }
        Self::from_parts([sub.0, sub.1, sub.2], affine, cropped, level).map(Some)
    }

    fn contains(&self, p: &[f32; 3]) -> bool {
        (0..3).all(|a| p[a] >= self.lo[a] && p[a] <= self.hi[a])
    }

    fn overlaps(&self, lo: &[f32; 3], hi: &[f32; 3]) -> bool {
        (0..3).all(|a| self.lo[a] <= hi[a] && self.hi[a] >= lo[a])
    }
}

pub(crate) fn points_bounds(pts: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in pts {
        if p.iter().all(|v| v.is_finite()) {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
    }
    (lo, hi)
}

pub(crate) fn structure_contours(
    mask: &AtlasMask,
    pts: &[[f32; 3]],
    nu: usize,
    nv: usize,
    bounds: &([f32; 3], [f32; 3]),
    scratch: &mut Vec<f32>,
    out: &mut Vec<Segment>,
) {
    out.clear();
    if !mask.overlaps(&bounds.0, &bounds.1) || pts.len() < nu * nv {
        return;
    }
    let (mut a0, mut a1, mut b0, mut b1) = (usize::MAX, 0usize, usize::MAX, 0usize);
    for b in 0..nv {
        for a in 0..nu {
            if mask.contains(&pts[b * nu + a]) {
                a0 = a0.min(a);
                a1 = a1.max(a);
                b0 = b0.min(b);
                b1 = b1.max(b);
            }
        }
    }
    if a0 == usize::MAX {
        return;
    }
    let a0 = a0.saturating_sub(1);
    let b0 = b0.saturating_sub(1);
    let a1 = (a1 + 1).min(nu - 1);
    let b1 = (b1 + 1).min(nv - 1);
    let w = a1 - a0 + 1;
    let h = b1 - b0 + 1;
    scratch.clear();
    scratch.resize(w * h, 0.0);
    for bb in 0..h {
        for aa in 0..w {
            let p = &pts[(b0 + bb) * nu + a0 + aa];
            scratch[bb * w + aa] = if mask.contains(p) {
                let ijk =
                    mask.vol
                        .world_to_voxel_f([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
                mask.vol.sample_trilinear(ijk)
            } else {
                0.0
            };
        }
    }
    contour_segments(scratch, w, h, mask.level, [a0 as f32, b0 as f32], out);
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PreviewScheduler {
    settle_s: f64,
    budget_ms: f64,
    last_change_s: Option<f64>,
    ns_per_sample: Option<f64>,
}

impl PreviewScheduler {
    pub(crate) fn new(budget_ms: f64, settle_s: f64) -> Self {
        Self {
            settle_s,
            budget_ms,
            last_change_s: None,
            ns_per_sample: None,
        }
    }

    pub(crate) fn note_change(&mut self, now_s: f64) {
        self.last_change_s = Some(now_s);
    }

    pub(crate) fn interacting(&self, now_s: f64) -> bool {
        self.last_change_s
            .is_some_and(|t| now_s - t < self.settle_s && now_s >= t)
    }

    pub(crate) fn settles_in(&self, now_s: f64) -> Option<f64> {
        self.last_change_s
            .filter(|_| self.interacting(now_s))
            .map(|t| (t + self.settle_s - now_s).max(0.0))
    }

    pub(crate) fn factor(&self, now_s: f64, full_samples: usize) -> u32 {
        if !self.interacting(now_s) {
            return 1;
        }
        let Some(ns) = self.ns_per_sample else {
            return 2;
        };
        let full_ms = ns * full_samples as f64 / 1e6;
        (1..=MAX_PREVIEW_FACTOR)
            .find(|f| full_ms / f64::from(f * f) <= self.budget_ms)
            .unwrap_or(MAX_PREVIEW_FACTOR)
    }

    pub(crate) fn record(&mut self, samples: usize, elapsed_s: f64) {
        if samples < 1024 || !elapsed_s.is_finite() || elapsed_s <= 0.0 {
            return;
        }
        let ns = elapsed_s * 1e9 / samples as f64;
        self.ns_per_sample = Some(match self.ns_per_sample {
            Some(old) => 0.7 * old + 0.3 * ns,
            None => ns,
        });
    }

    #[cfg(test)]
    pub(crate) fn ns_per_sample(&self) -> Option<f64> {
        self.ns_per_sample
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LayerSpace {
    Native,
    Template,
}

pub(crate) struct LayerRef<'a> {
    pub(crate) vol: &'a RefineVolume,
    pub(crate) id: u64,
    pub(crate) window: Window,
}

pub(crate) struct PaneInputs<'a> {
    pub(crate) fixed_space: LayerSpace,
    pub(crate) mapping: &'a Mapping,
    pub(crate) map_rev: u64,
    pub(crate) automatic: bool,
    pub(crate) subject: Option<LayerRef<'a>>,
    pub(crate) template: Option<(LayerRef<'a>, f32)>,
    pub(crate) atlas: &'a [(usize, Arc<AtlasMask>)],
    pub(crate) atlas_rev: u64,
    pub(crate) hide_subject: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct RgbaKey {
    native_ver: u64,
    template_ver: u64,
    subject: Option<(u64, Window)>,
    template: Option<(u64, Window, f32)>,
    hide_subject: bool,
}

#[derive(Default)]
pub(crate) struct PaneRender {
    grid: Option<PaneGrid>,
    geo_ver: u64,
    map_key: Option<(u64, u64, bool)>,
    map_ver: u64,
    fixed: Vec<[f32; 3]>,
    mapped: Vec<[f32; 3]>,
    subj_key: Option<(u64, u64)>,
    subj: Vec<f32>,
    tmpl_key: Option<(u64, u64)>,
    tmpl: Vec<f32>,
    atlas_key: Option<(u64, u64)>,
    contours: Vec<(usize, Vec<Segment>)>,
    rgba_key: Option<RgbaKey>,
    rgba: Vec<u8>,
    image_ver: u64,
    scratch: Vec<f32>,
    segs: Vec<Segment>,
    work_ver: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PaneUpdate {
    pub(crate) image_changed: bool,
    pub(crate) mapped: bool,
    pub(crate) samples: usize,
    pub(crate) seconds: f64,
}

impl PaneRender {
    pub(crate) fn grid(&self) -> Option<&PaneGrid> {
        self.grid.as_ref()
    }

    pub(crate) fn rgba(&self) -> &[u8] {
        &self.rgba
    }

    pub(crate) fn image_version(&self) -> u64 {
        self.image_ver
    }

    pub(crate) fn contours(&self) -> &[(usize, Vec<Segment>)] {
        &self.contours
    }

    fn next(&mut self) -> u64 {
        self.work_ver += 1;
        self.work_ver
    }

    pub(crate) fn update(&mut self, grid: PaneGrid, inp: &PaneInputs<'_>) -> PaneUpdate {
        let started = Instant::now();
        let mut up = PaneUpdate::default();
        if self.grid != Some(grid) {
            self.grid = Some(grid);
            fixed_points(&grid, &mut self.fixed);
            self.geo_ver = self.next();
        }
        let map_key = (self.geo_ver, inp.map_rev, inp.automatic);
        if self.map_key != Some(map_key) {
            mapped_points(&grid, inp.mapping, inp.automatic, &mut self.mapped);
            self.map_key = Some(map_key);
            self.map_ver = self.next();
            up.mapped = true;
            up.samples = grid.len();
        }
        let (native_ver, template_ver) = match inp.fixed_space {
            LayerSpace::Template => (self.map_ver, self.geo_ver),
            LayerSpace::Native => (self.geo_ver, self.map_ver),
        };
        let (native_pts, template_pts) = match inp.fixed_space {
            LayerSpace::Template => (&self.mapped, &self.fixed),
            LayerSpace::Native => (&self.fixed, &self.mapped),
        };
        if let Some(s) = &inp.subject {
            let key = (native_ver, s.id);
            if self.subj_key != Some(key) {
                sample_volume(s.vol, native_pts, &mut self.subj);
                self.subj_key = Some(key);
            }
        }
        if let Some((t, alpha)) = &inp.template {
            if *alpha > 0.0 {
                let key = (template_ver, t.id);
                if self.tmpl_key != Some(key) {
                    sample_volume(t.vol, template_pts, &mut self.tmpl);
                    self.tmpl_key = Some(key);
                }
            }
        }
        let atlas_key = (template_ver, inp.atlas_rev);
        if self.atlas_key != Some(atlas_key) {
            let bounds = points_bounds(template_pts);
            let mut contours = std::mem::take(&mut self.contours);
            contours.clear();
            for (id, mask) in inp.atlas {
                structure_contours(
                    mask,
                    template_pts,
                    grid.nu,
                    grid.nv,
                    &bounds,
                    &mut self.scratch,
                    &mut self.segs,
                );
                if !self.segs.is_empty() {
                    contours.push((*id, self.segs.clone()));
                }
            }
            self.contours = contours;
            self.atlas_key = Some(atlas_key);
        }
        let subj_part = inp.subject.as_ref().map(|s| (s.id, s.window));
        let tmpl_part = inp
            .template
            .as_ref()
            .filter(|(_, a)| *a > 0.0)
            .map(|(t, a)| (t.id, t.window, *a));
        let rgba_key = RgbaKey {
            native_ver,
            template_ver,
            subject: subj_part,
            template: tmpl_part,
            hide_subject: inp.hide_subject,
        };
        if self.rgba_key != Some(rgba_key) {
            let n = grid.len();
            let subject = subj_part
                .filter(|_| !inp.hide_subject && self.subj.len() == n)
                .map(|(_, w)| (self.subj.as_slice(), w));
            let template = tmpl_part
                .filter(|_| self.tmpl.len() == n)
                .map(|(_, w, a)| (self.tmpl.as_slice(), w, a));
            compose_rgba(n, &Compose { subject, template }, &mut self.rgba);
            self.rgba_key = Some(rgba_key);
            self.image_ver = self.next();
            up.image_changed = true;
        }
        up.seconds = started.elapsed().as_secs_f64();
        up
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use fastwarp_reg::transform::AffineTransform;

    fn ident() -> [[f64; 3]; 3] {
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    }

    fn grid(size: [usize; 3], spacing: f64, origin: [f64; 3]) -> Grid {
        Grid::new(size, [spacing; 3], origin, ident()).unwrap()
    }

    fn ras_affine(step: f64, origin: [f64; 3]) -> Affine {
        [
            [step, 0.0, 0.0, origin[0]],
            [0.0, step, 0.0, origin[1]],
            [0.0, 0.0, step, origin[2]],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }

    fn dense_identity(g: &Grid) -> DenseMap {
        DenseMap::new(TransformChain::new(), g).unwrap()
    }

    #[test]
    fn catmull_rom_reproduces_nodes_and_linear_fields() {
        let g = grid([10, 12, 9], 2.0, [-10.0, -12.0, -8.0]);
        let f = VectorField::from_fn(g, |p| {
            [0.3 * p[0] - 0.1 * p[2] + 1.0, 0.2 * p[1], -0.05 * p[0]]
        });
        let gf = GridField::from_vector_field(&f);
        let node = g.index_to_point([4.0, 5.0, 3.0]);
        let v = gf.cubic(node);
        let want = f.data()[g.linear_index(4, 5, 3)];
        for a in 0..3 {
            assert!((v[a] - want[a]).abs() < 1e-5, "{v:?} {want:?}");
        }
        let p = g.index_to_point([3.3, 6.7, 4.25]);
        let v = gf.cubic(p);
        let want = [0.3 * p[0] - 0.1 * p[2] + 1.0, 0.2 * p[1], -0.05 * p[0]];
        for a in 0..3 {
            assert!((v[a] - want[a]).abs() < 1e-4, "{v:?} {want:?}");
        }
        let p = g.index_to_point([0.4, 10.6, 7.5]);
        let v = gf.cubic(p);
        let want = [0.3 * p[0] - 0.1 * p[2] + 1.0, 0.2 * p[1], -0.05 * p[0]];
        for a in 0..3 {
            assert!((v[a] - want[a]).abs() < 1e-4, "{v:?} {want:?}");
        }
        let outside = gf.cubic(g.index_to_point([-3.0, 5.0, 20.0]));
        let edge = gf.cubic(g.index_to_point([0.0, 5.0, 8.0]));
        assert_eq!(outside, edge);
        assert_eq!(gf.cubic([f64::NAN, 0.0, 0.0]), [0.0; 3]);
    }

    #[test]
    fn active_box_skips_only_zero_regions() {
        let g = grid([20, 20, 20], 2.0, [0.0; 3]);
        let mut gf = GridField::zeros(g);
        assert!(gf.is_zero());
        let i = g.linear_index(10, 10, 10);
        gf.data_mut()[i] = [1.0, -2.0, 0.5];
        gf.refresh_active();
        assert!(!gf.is_zero());
        let near = g.index_to_point([11.5, 10.0, 10.0]);
        assert!(gf.cubic(near)[0].abs() > 0.0);
        let far = g.index_to_point([2.0, 10.0, 10.0]);
        assert_eq!(gf.cubic(far), [0.0; 3]);
        let edge = g.index_to_point([12.9, 10.0, 10.0]);
        let mut brute = GridField::zeros(g);
        brute.data_mut()[i] = [1.0, -2.0, 0.5];
        brute.active = Some(([0; 3], [19; 3]));
        assert_eq!(gf.cubic(edge), brute.cubic(edge));
    }

    #[test]
    fn dense_map_matches_the_chain_inside_and_outside_its_grid() {
        let g = grid([16, 16, 16], 2.0, [-16.0; 3]);
        let field = DisplacementField::from_fn(g, |p| {
            [0.5 * (p[1] / 9.0).sin(), 0.3, -0.2 * (p[0] / 7.0).cos()]
        });
        let affine = AffineTransform::new(
            [[1.0, 0.05, 0.0], [-0.05, 1.0, 0.0], [0.0, 0.0, 1.02]],
            [3.0, -1.0, 2.0],
            [0.0; 3],
        );
        let chain = TransformChain::from_queue(vec![
            TransformElem::Affine(affine),
            TransformElem::DisplacementField(field),
        ]);
        let dense = DenseMap::new(chain.clone(), &g).unwrap();
        for p in [[0.0, 0.0, 0.0], [3.3, -7.1, 5.0], [-11.0, 9.0, -2.5]] {
            let a = dense.map(p);
            let b = chain.apply(p);
            for k in 0..3 {
                assert!((a[k] - b[k]).abs() < 1e-4, "{a:?} {b:?}");
            }
        }
        let outside = [80.0, 0.0, 0.0];
        assert_eq!(dense.map(outside), chain.apply(outside));
    }

    #[test]
    fn mapping_applies_the_temporary_field_before_the_correction() {
        let g = grid([20, 20, 20], 2.0, [-20.0; 3]);
        let dense = dense_identity(&g);
        let u = GridField::from_vector_field(&VectorField::from_fn(g, |p| [0.1 * p[0], 0.0, 0.0]));
        let w = GridField::from_vector_field(&VectorField::from_fn(g, |_| [0.0, 1.0, 0.0]));
        let m = Mapping {
            dense,
            correction: Some(u),
            temporary: Some(w),
        };
        let y = [-4.0, -2.0, 3.0];
        let got = m.map_ras(y, false);
        let y_lps = flip_xy(y);
        let z = [y_lps[0], y_lps[1] + 1.0, y_lps[2]];
        let want = flip_xy([z[0] + 0.1 * z[0], z[1], z[2]]);
        for k in 0..3 {
            assert!((got[k] - want[k]).abs() < 1e-4, "{got:?} {want:?}");
        }
        let auto = m.map_ras(y, true);
        for k in 0..3 {
            assert!((auto[k] - y[k]).abs() < 1e-5);
        }
    }

    #[test]
    fn pane_grid_points_follow_the_pane_mapping() {
        let geom =
            VolumeGeometry::new([30, 40, 20], ras_affine(1.5, [-20.0, -30.0, -10.0])).unwrap();
        let g = PaneGrid::new(&geom, RefinePlane::Coronal, 17, 1.0);
        assert_eq!((g.nu, g.nv), (45, 30));
        for (a, b) in [(0usize, 0usize), (10, 20), (44, 29)] {
            let p = g.point(a as f64, b as f64);
            let (u, v, d) = geom.plane_uv_for_world(RefinePlane::Coronal, p, 17);
            let (gu, gv) = g.uv(a as f32, b as f32);
            assert!((u - gu).abs() < 1e-9 && (v - gv).abs() < 1e-9 && d.abs() < 1e-9);
        }
        let big = PaneGrid::new(&geom, RefinePlane::Axial, 0, 0.01);
        assert_eq!((big.nu, big.nv), (MAX_PANE_SIDE, MAX_PANE_SIDE));
        assert!((full_step_mm(&geom) - 0.75).abs() < 1e-12);
    }

    #[test]
    fn marching_squares_outlines_a_disc() {
        let n = 41usize;
        let r = 12.0f32;
        let values: Vec<f32> = (0..n * n)
            .map(|i| {
                let (a, b) = ((i % n) as f32 - 20.0, (i / n) as f32 - 20.0);
                if (a * a + b * b).sqrt() <= r {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let mut segs = Vec::new();
        contour_segments(&values, n, n, 0.5, [0.0, 0.0], &mut segs);
        assert!(segs.len() > 40);
        for s in &segs {
            for p in s {
                let d = ((p[0] - 20.0).powi(2) + (p[1] - 20.0).powi(2)).sqrt();
                assert!((d - r).abs() < 1.0, "{d}");
            }
        }
        segs.clear();
        contour_segments(&[2.0; 16], 4, 4, 0.5, [0.0, 0.0], &mut segs);
        assert!(segs.is_empty());
        let saddle = [1.0, 0.0, 0.0, 1.0];
        contour_segments(&saddle, 2, 2, 0.5, [3.0, 4.0], &mut segs);
        assert_eq!(segs.len(), 2);
        assert!(segs.iter().flatten().all(|p| p[0] >= 3.0 && p[1] >= 4.0));
    }

    #[test]
    fn scheduler_goes_coarse_while_interacting_and_back_to_full() {
        let mut s = PreviewScheduler::new(20.0, 0.15);
        assert_eq!(s.factor(0.0, 500_000), 1);
        s.note_change(1.0);
        assert_eq!(s.factor(1.01, 500_000), 2);
        s.record(500_000, 0.060);
        assert_eq!(s.factor(1.05, 500_000), 2);
        s.record(500_000, 0.200);
        assert!(s.factor(1.05, 500_000) >= 3);
        assert_eq!(s.factor(1.05, 10_000), 1);
        assert!(s.settles_in(1.05).is_some_and(|w| (w - 0.10).abs() < 1e-9));
        assert_eq!(s.factor(1.2, 500_000), 1);
        assert!(s.settles_in(1.2).is_none());
        s.record(10, 1.0);
        let before = s.ns_per_sample();
        s.record(10, 1.0);
        assert_eq!(before, s.ns_per_sample());
    }

    fn volume(
        step: f64,
        origin: [f64; 3],
        n: [usize; 3],
        f: impl Fn([f64; 3]) -> f32,
    ) -> RefineVolume {
        let aff = ras_affine(step, origin);
        let mut data = Vec::with_capacity(n[0] * n[1] * n[2]);
        for k in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    let p = [
                        origin[0] + step * i as f64,
                        origin[1] + step * j as f64,
                        origin[2] + step * k as f64,
                    ];
                    data.push(f(p));
                }
            }
        }
        RefineVolume::from_parts(n, aff, data).unwrap()
    }

    fn sphere(centre: [f64; 3], r: f64) -> AtlasMask {
        let n = [12usize; 3];
        let origin = [centre[0] - 11.0, centre[1] - 11.0, centre[2] - 11.0];
        let mut data = Vec::new();
        for k in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    let p = [
                        origin[0] + 2.0 * i as f64,
                        origin[1] + 2.0 * j as f64,
                        origin[2] + 2.0 * k as f64,
                    ];
                    let d = (0..3)
                        .map(|a| (p[a] - centre[a]).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    data.push(if d <= r { 1.0 } else { 0.0 });
                }
            }
        }
        AtlasMask::from_parts(n, ras_affine(2.0, origin), data, 0.5).unwrap()
    }

    #[test]
    fn pane_render_caches_by_stage() {
        let n = [40usize, 40, 40];
        let origin = [-40.0, -40.0, -40.0];
        let fixed = VolumeGeometry::new(n, ras_affine(2.0, origin)).unwrap();
        let g = Grid::from_ras_affine(n, &ras_affine(2.0, origin)).unwrap();
        let mapping = Mapping {
            dense: dense_identity(&g),
            correction: None,
            temporary: None,
        };
        let subj = volume(2.0, origin, n, |p| (p[0] + 50.0) as f32);
        let tmpl = volume(2.0, origin, n, |p| (p[1] + 50.0) as f32);
        let mask = sphere([0.0, 0.0, 0.0], 8.0);
        let atlas = [(3usize, Arc::new(mask))];
        let w = Window {
            center: 50.0,
            width: 100.0,
        };
        let mut inputs = PaneInputs {
            fixed_space: LayerSpace::Template,
            mapping: &mapping,
            map_rev: 1,
            automatic: false,
            subject: Some(LayerRef {
                vol: &subj,
                id: 1,
                window: w,
            }),
            template: Some((
                LayerRef {
                    vol: &tmpl,
                    id: 2,
                    window: w,
                },
                0.5,
            )),
            atlas: &atlas,
            atlas_rev: 1,
            hide_subject: false,
        };
        let pg = PaneGrid::new(&fixed, RefinePlane::Axial, 20, 1.0);
        let mut pr = PaneRender::default();
        let first = pr.update(pg, &inputs);
        assert!(first.mapped && first.image_changed);
        assert_eq!(pr.rgba().len(), pg.len() * 4);
        assert_eq!(pr.contours().len(), 1);
        assert_eq!(pr.contours()[0].0, 3);
        let again = pr.update(pg, &inputs);
        assert!(!again.mapped && !again.image_changed);
        inputs.subject = Some(LayerRef {
            vol: &subj,
            id: 1,
            window: Window {
                center: 40.0,
                width: 100.0,
            },
        });
        let wl = pr.update(pg, &inputs);
        assert!(!wl.mapped && wl.image_changed);
        inputs.map_rev = 2;
        let remap = pr.update(pg, &inputs);
        assert!(remap.mapped && remap.image_changed);
        let far = PaneGrid::new(&fixed, RefinePlane::Axial, 2, 1.0);
        pr.update(far, &inputs);
        assert!(pr.contours().is_empty());
        inputs.hide_subject = true;
        inputs.template = None;
        pr.update(pg, &inputs);
        assert!(pr.rgba().chunks(4).all(|p| p[0] == 0));
    }

    #[test]
    fn native_frame_outlines_follow_the_mapping() {
        let n = [40usize, 40, 40];
        let origin = [-40.0, -40.0, -40.0];
        let fixed = VolumeGeometry::new(n, ras_affine(2.0, origin)).unwrap();
        let g = Grid::from_ras_affine(n, &ras_affine(2.0, origin)).unwrap();
        let shift = AffineTransform::from_translation([0.0, 0.0, -10.0]);
        let mapping = Mapping {
            dense: DenseMap::new(
                TransformChain::from_queue(vec![TransformElem::Affine(shift)]),
                &g,
            )
            .unwrap(),
            correction: None,
            temporary: None,
        };
        let mask = sphere([0.0, 0.0, 10.0], 6.0);
        let atlas = [(0usize, Arc::new(mask))];
        let inputs = PaneInputs {
            fixed_space: LayerSpace::Native,
            mapping: &mapping,
            map_rev: 1,
            automatic: false,
            subject: None,
            template: None,
            atlas: &atlas,
            atlas_rev: 1,
            hide_subject: false,
        };
        let mut pr = PaneRender::default();
        pr.update(PaneGrid::new(&fixed, RefinePlane::Axial, 20, 1.0), &inputs);
        assert!(pr.contours().is_empty());
        pr.update(PaneGrid::new(&fixed, RefinePlane::Axial, 30, 1.0), &inputs);
        assert_eq!(pr.contours().len(), 1);
    }

    #[test]
    fn display_grid_is_at_most_one_millimetre_fine_and_keeps_the_extent() {
        let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let fine = Grid::new([101, 81, 61], [0.5, 0.5, 0.7], [-25.0, -20.0, -21.0], eye).unwrap();
        let g = display_grid(&fine).unwrap();
        assert_eq!(g.spacing(), [1.0; 3]);
        assert_eq!(g.size(), [51, 41, 43]);
        assert_eq!(g.origin(), fine.origin());
        for a in 0..3 {
            let want = (fine.size()[a] - 1) as f64 * fine.spacing()[a];
            assert!((g.size()[a] - 1) as f64 * g.spacing()[a] >= want - 1e-9);
        }
        let coarse = Grid::new([10, 10, 10], [2.0; 3], [0.0; 3], eye).unwrap();
        assert_eq!(display_grid(&coarse).unwrap(), coarse);
    }
}

// SPDX-FileCopyrightText: 1999-2019 Insight Software Consortium
// SPDX-FileCopyrightText: 2020-present NumFOCUS
// SPDX-FileCopyrightText: ANTs developers
// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: Apache-2.0
//
// Copyright NumFOCUS (Insight Software Consortium)
// Copyright 2026 Wyss Center for Bio and Neuroengineering
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Portions derived from `antsApplyTransforms -o [field.nii.gz,1]` (the displacement `T(x) - x` sampled at
// every reference voxel) and from ITK `itkInvertDisplacementFieldImageFilter.hxx` (the update of
// `DynamicThreadedGenerateData`: step 0.75 on the first iteration and 0.5 afterwards, each
// update clamped to the step times the largest error). See `docs/THIRD_PARTY_PORTS.md`.

//! Dense fields of transform chains and their checks, on the CPU in `f64`:
//!
//! * [`compose_field`]: a chain sampled as one displacement field on a reference grid.
//! * [`invert_field`]: the inverse of a displacement field, stopped on the largest residual in
//!   millimetres, with a Newton step for the voxels still above the tolerance and a residual map.
//! * [`jacobian_determinant`] and [`jacobian_stats`]: `det(I + ∇u)` by central differences,
//!   with folded and strongly compressed voxels and their volumes, optionally inside a mask.

use rayon::prelude::*;

use crate::error::{invalid, Result};
use crate::field_ops::{compose_displacement_fields, ordered_sum, VectorField};
use crate::grid::Grid;
use crate::linalg::{mat3_det, mat3_inverse, mat3_mul, mat3_mul_vec, Mat3, Vec3};
use crate::mask::MaskVolume;
use crate::transform::{DisplacementField, TransformChain};
use crate::volume::Volume;

/// `T(x) - x` at every voxel centre `x` of `reference` (LPS mm), as `antsApplyTransforms
/// -o [field.nii.gz,1]` writes it (`f32` values).
pub fn compose_field(chain: &TransformChain, reference: &Grid) -> Result<DisplacementField> {
    let mut data = vec![0f32; reference.num_voxels() * 3];
    data.par_chunks_mut(3).enumerate().for_each(|(idx, out)| {
        let [i, j, k] = reference.ijk(idx);
        let x = reference.index_to_point([i as f64, j as f64, k as f64]);
        let p = chain.apply(x);
        for a in 0..3 {
            out[a] = (p[a] - x[a]) as f32;
        }
    });
    DisplacementField::new(*reference, data)
}

/// Options of [`invert_field`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InversionOptions {
    /// Most fixed-point iterations (each measures the residual, then updates the inverse).
    pub max_iterations: u32,
    /// The iteration stops once the largest residual is below this (mm).
    pub max_residual_mm: f64,
    /// A voxel whose final residual is above this (mm) counts as not inverted.
    pub failed_residual_mm: f64,
    /// Whether voxels still above `max_residual_mm` after the iteration get one Newton step.
    pub newton_polish: bool,
}

impl Default for InversionOptions {
    /// 200 iterations, 0.01 mm, 0.1 mm, with the Newton step.
    fn default() -> Self {
        Self {
            max_iterations: 200,
            max_residual_mm: 0.01,
            failed_residual_mm: 0.1,
            newton_polish: true,
        }
    }
}

/// What [`invert_field`] found. The residual of a voxel `y` is `‖v(y) + u(y + v(y))‖` with `u`
/// the field, `v` the inverse and `u` taken as zero outside its grid.
#[derive(Clone, Debug, PartialEq)]
pub struct InversionReport {
    /// Fixed-point updates made.
    pub iterations: u32,
    /// Whether the iteration reached `max_residual_mm` before the Newton step.
    pub converged: bool,
    /// Voxels given a Newton step.
    pub newton_voxels: usize,
    /// Voxels whose residual the Newton step lowered (the others keep their value).
    pub newton_improved: usize,
    /// Mean residual over the grid (mm), after the Newton step.
    pub mean_residual_mm: f64,
    /// Largest residual (mm), after the Newton step.
    pub max_residual_mm: f64,
    /// Voxels with a residual above `failed_residual_mm` (not inverted).
    pub failed_voxels: usize,
    /// The residual of every voxel (mm), on the field's grid.
    pub residual_mm: Volume<f64>,
}

fn norm(v: Vec3) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn check_finite(field: &VectorField, what: &'static str) -> Result<()> {
    if field.data().iter().flatten().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(invalid(what, "the field has values that are not finite"))
    }
}

/// `∇u` (physical coordinates) of the linearly interpolated field at `p`: differences half a
/// voxel to either side in index space, one-sided where that leaves the buffer, zero outside it
/// (where the field counts as zero).
fn interpolated_gradient(field: &VectorField, p: Vec3, offset_from_index: &Mat3) -> Mat3 {
    let grid = field.grid();
    let c = grid.point_to_index(p);
    if !grid.contains_continuous_index(c) {
        return [[0.0; 3]; 3];
    }
    let size = grid.size();
    let mut by_index: Mat3 = [[0.0; 3]; 3];
    for a in 0..3 {
        let lo = (c[a] - 0.5).max(0.0);
        let hi = (c[a] + 0.5).min(size[a] as f64 - 1.0);
        if hi <= lo {
            continue;
        }
        let mut cl = c;
        let mut ch = c;
        cl[a] = lo;
        ch[a] = hi;
        let (ul, uh) = (field.interpolate_index(cl), field.interpolate_index(ch));
        for comp in 0..3 {
            by_index[comp][a] = (uh[comp] - ul[comp]) / (hi - lo);
        }
    }
    mat3_mul(&by_index, offset_from_index)
}

fn max_of(values: &[f64]) -> f64 {
    values.par_iter().copied().reduce(|| 0.0, f64::max)
}

/// The inverse `v` of `x ↦ x + u(x)` on `u`'s grid, starting from `initial` (zero when
/// `None`): ITK's fixed-point update of `InvertDisplacementFieldImageFilter`, but with errors in
/// millimetres, no zeroed boundary and a stop on the largest residual alone (the mean is not a
/// stopping rule). Then, unless switched off, one Newton step `v ← v − (I + ∇u(y + v))⁻¹ r(y)` at
/// every voxel still above `max_residual_mm`, kept only where it lowers the residual (`∇u` from
/// differences of the linearly interpolated field half a voxel apart in index space). Fails for a
/// field or initial estimate with values that are not finite.
///
/// [`crate::field_ops::invert_displacement_field`] stays ITK's filter as SyN runs it.
pub fn invert_field(
    field: &VectorField,
    initial: Option<&VectorField>,
    options: &InversionOptions,
) -> Result<(VectorField, InversionReport)> {
    for (name, value) in [
        ("max_residual_mm", options.max_residual_mm),
        ("failed_residual_mm", options.failed_residual_mm),
    ] {
        if !value.is_finite() || value < 0.0 {
            return Err(invalid(
                "invert field",
                format!("{name} must be finite and >= 0, got {value}"),
            ));
        }
    }
    check_finite(field, "invert field")?;
    if let Some(init) = initial {
        check_finite(init, "invert field")?;
    }
    let grid = *field.grid();
    let mut inverse = match initial {
        Some(init) if init.grid() != &grid => {
            return Err(invalid("invert field", "initial estimate grid differs"))
        }
        Some(init) => init.clone(),
        None => VectorField::zeros(grid),
    };
    let tolerance = options.max_residual_mm;
    let mut iterations = 0u32;
    let (mut residual, mut norms, max) = loop {
        let residual = compose_displacement_fields(field, &inverse)?;
        let norms: Vec<f64> = residual.data().par_iter().map(|e| norm(*e)).collect();
        let max = max_of(&norms);
        if max < tolerance || iterations >= options.max_iterations {
            break (residual, norms, max);
        }
        let epsilon = if iterations == 0 { 0.75 } else { 0.5 };
        let limit = epsilon * max;
        inverse
            .data_mut()
            .par_iter_mut()
            .zip(residual.data().par_iter())
            .zip(norms.par_iter())
            .for_each(|((v, e), n)| {
                let scale = if *n > limit { limit / *n } else { 1.0 };
                for a in 0..3 {
                    v[a] -= epsilon * scale * e[a];
                }
            });
        iterations += 1;
    };
    let converged = max < tolerance;
    let (mut newton_voxels, mut newton_improved) = (0usize, 0usize);
    if options.newton_polish && !converged {
        let offset_from_index = mat3_inverse(&index_to_offset(&grid))
            .ok_or_else(|| invalid("invert field", "singular grid direction"))?;
        let u = |p: Vec3| field.interpolate(p).unwrap_or([0.0; 3]);
        let outcome: Vec<(bool, bool)> = inverse
            .data_mut()
            .par_iter_mut()
            .zip(residual.data_mut().par_iter_mut())
            .zip(norms.par_iter_mut())
            .enumerate()
            .map(|(idx, ((v, r), n))| {
                if *n <= tolerance {
                    return (false, false);
                }
                let [i, j, k] = grid.ijk(idx);
                let y = grid.index_to_point([i as f64, j as f64, k as f64]);
                let p = [y[0] + v[0], y[1] + v[1], y[2] + v[2]];
                let mut m = interpolated_gradient(field, p, &offset_from_index);
                for (q, row) in m.iter_mut().enumerate() {
                    row[q] += 1.0;
                }
                let Some(inv) = mat3_inverse(&m) else {
                    return (true, false);
                };
                let step = mat3_mul_vec(&inv, *r);
                let candidate = [v[0] - step[0], v[1] - step[1], v[2] - step[2]];
                let q = u([
                    y[0] + candidate[0],
                    y[1] + candidate[1],
                    y[2] + candidate[2],
                ]);
                let rc = [
                    candidate[0] + q[0],
                    candidate[1] + q[1],
                    candidate[2] + q[2],
                ];
                let nc = norm(rc);
                if nc < *n {
                    *v = candidate;
                    *r = rc;
                    *n = nc;
                    (true, true)
                } else {
                    (true, false)
                }
            })
            .collect();
        newton_voxels = outcome.iter().filter(|o| o.0).count();
        newton_improved = outcome.iter().filter(|o| o.1).count();
    }
    let report = InversionReport {
        iterations,
        converged,
        newton_voxels,
        newton_improved,
        mean_residual_mm: ordered_sum(&norms) / grid.num_voxels() as f64,
        max_residual_mm: max_of(&norms),
        failed_voxels: norms
            .iter()
            .filter(|n| **n > options.failed_residual_mm)
            .count(),
        residual_mm: Volume::from_vec(grid, norms)?,
    };
    Ok((inverse, report))
}

/// A Jacobian determinant at or below this is a fold.
pub const FOLD_THRESHOLD: f64 = 0.0;

/// A Jacobian determinant below this is a strong compression (a fold included).
pub const STRONG_COMPRESSION_THRESHOLD: f64 = 0.2;

fn index_derivative(field: &VectorField, ijk: [usize; 3], axis: usize) -> Vec3 {
    let n = field.grid().size()[axis];
    if n < 2 {
        return [0.0; 3];
    }
    let mut lo = ijk;
    let mut hi = ijk;
    lo[axis] = ijk[axis].saturating_sub(1);
    hi[axis] = (ijk[axis] + 1).min(n - 1);
    let g = field.grid();
    let a = field.data()[g.linear_index(lo[0], lo[1], lo[2])];
    let b = field.data()[g.linear_index(hi[0], hi[1], hi[2])];
    let h = (hi[axis] - lo[axis]) as f64;
    [(b[0] - a[0]) / h, (b[1] - a[1]) / h, (b[2] - a[2]) / h]
}

fn index_to_offset(grid: &Grid) -> Mat3 {
    let s = grid.spacing();
    mat3_mul(
        &grid.direction(),
        &[[s[0], 0.0, 0.0], [0.0, s[1], 0.0], [0.0, 0.0, s[2]]],
    )
}

/// `det(I + ∇u)` at every voxel of `field`, with `∇u` in physical coordinates from central
/// differences (one-sided on the faces; an axis of one voxel contributes no derivative). Fails
/// for a field with values that are not finite.
pub fn jacobian_determinant(field: &VectorField) -> Result<Volume<f64>> {
    check_finite(field, "jacobian")?;
    let grid = *field.grid();
    let offset_from_index = mat3_inverse(&index_to_offset(&grid))
        .ok_or_else(|| invalid("jacobian", "singular grid direction"))?;
    let data: Vec<f64> = (0..grid.num_voxels())
        .into_par_iter()
        .map(|idx| {
            let ijk = grid.ijk(idx);
            let d = [
                index_derivative(field, ijk, 0),
                index_derivative(field, ijk, 1),
                index_derivative(field, ijk, 2),
            ];
            let mut by_index: Mat3 = [[0.0; 3]; 3];
            for c in 0..3 {
                for a in 0..3 {
                    by_index[c][a] = d[a][c];
                }
            }
            let mut j = mat3_mul(&by_index, &offset_from_index);
            for (q, row) in j.iter_mut().enumerate() {
                row[q] += 1.0;
            }
            mat3_det(&j)
        })
        .collect();
    Volume::from_vec(grid, data)
}

/// Jacobian determinant statistics of a field (see [`jacobian_stats`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JacobianStats {
    /// Voxels measured.
    pub voxels: usize,
    /// Smallest determinant.
    pub min: f64,
    /// Largest determinant.
    pub max: f64,
    /// Mean determinant.
    pub mean: f64,
    /// Voxels with a determinant at or below [`FOLD_THRESHOLD`].
    pub folded_voxels: usize,
    /// Their volume (mm³): the count times the voxel volume.
    pub folded_volume_mm3: f64,
    /// Voxels with a determinant below [`STRONG_COMPRESSION_THRESHOLD`] (folds included).
    pub compressed_voxels: usize,
    /// Their volume (mm³).
    pub compressed_volume_mm3: f64,
}

impl JacobianStats {
    /// Whether the field folds the image somewhere (`min ≤ 0`).
    pub fn folds(&self) -> bool {
        self.folded_voxels > 0
    }
}

/// [`jacobian_determinant`] summarised over the voxels of `field` inside `mask` (all voxels when
/// `None`). A mask on the field's grid selects its non-zero voxels; a mask on another grid is
/// tested at each voxel centre ([`MaskVolume::is_inside`]). Fails when no voxel is selected.
pub fn jacobian_stats(field: &VectorField, mask: Option<&MaskVolume>) -> Result<JacobianStats> {
    let grid = *field.grid();
    let det = jacobian_determinant(field)?;
    let selected: Vec<f64> = det
        .data()
        .par_iter()
        .enumerate()
        .filter(|(idx, _)| match mask {
            None => true,
            Some(m) if m.grid() == &grid => m.data()[*idx] != 0.0,
            Some(m) => {
                let [i, j, k] = grid.ijk(*idx);
                m.is_inside(grid.index_to_point([i as f64, j as f64, k as f64]))
            }
        })
        .map(|(_, v)| *v)
        .collect();
    if selected.is_empty() {
        return Err(invalid(
            "jacobian",
            "the mask selects no voxel of the field",
        ));
    }
    let voxel_volume = mat3_det(&index_to_offset(&grid)).abs();
    let folded_voxels = selected.iter().filter(|v| **v <= FOLD_THRESHOLD).count();
    let compressed_voxels = selected
        .iter()
        .filter(|v| **v < STRONG_COMPRESSION_THRESHOLD)
        .count();
    Ok(JacobianStats {
        voxels: selected.len(),
        min: selected.iter().copied().fold(f64::INFINITY, f64::min),
        max: selected.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        mean: ordered_sum(&selected) / selected.len() as f64,
        folded_voxels,
        folded_volume_mm3: folded_voxels as f64 * voxel_volume,
        compressed_voxels,
        compressed_volume_mm3: compressed_voxels as f64 * voxel_volume,
    })
}

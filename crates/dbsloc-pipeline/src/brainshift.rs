// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

//! The brain-shift correction (`specs/18`): an affine registration of the post-op image to the
//! anchor inside a subcortical box and mask, as Lead-DBS's subcortical refine computes it, with
//! Lead-DBS's file names so subject folders move between the two programs.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::mpsc;
use std::time::Instant;

use fastwarp_core::Mat4;
use fastwarp_reg::apply::{apply_chain, Interpolation};
use fastwarp_reg::init::{initial_transform, InitFeature};
use fastwarp_reg::linear::{LinearKind, LinearRecipe};
use fastwarp_reg::stages::{InitialTransform, StagePlan};
use fastwarp_reg::transform::itk_mat::{format_mat_as, parse_mat, MatPrecision};
use fastwarp_reg::transform::{
    read_transform_file, AffineTransform, TransformChain, TransformElem,
};
use fastwarp_reg::{Grid, MaskVolume, Vec3, Volume};
use ndarray::Array3;
use rayon::prelude::*;
use serde_json::{json, Map, Value};

use crate::bids::Subject;
use crate::derivatives;
use crate::error::{PipelineError, PipelineResult};
use crate::options::{BrainshiftMask, RunOptions};
use crate::outputs::{write_replacing, Staged};
use crate::protocol::{RunEvent, StageOutcome};
use crate::reg_backend::{RegBackend, RegChoice, Resolution};
use crate::stage_impl::{log, method_log_base};
use crate::stages::Stage;
use crate::subcortical_mask::{self, MaskSource, MASK_SPACE};

pub const BB_SIZE: [usize; 3] = [492, 492, 265];
pub const BB_VOXEL_MM: f64 = 0.22;
pub const BB_ORIGIN_RAS: [f64; 3] = [-53.0, -63.0, -25.0];
pub const BOX_VOXEL_MM: f64 = 0.4;
const LARGE_BOX_VOXELS: usize = 256;
const SHIFT_WARNING_MM: f64 = 5.0;
const OFF_REASON: &str = "off (enable with --brainshift or the GUI setting)";
pub const OFF_RESULT: &str = "skip:brainshift: off (enable with --brainshift or the GUI setting)";
const NO_POSTOP_REASON: &str = "no post-op image";
const NO_POSTOP_RESULT: &str = "skip:brainshift: no post-op image";
const TRANSFORM_FROM: &str = "anchorNative";
const TRANSFORM_TO: &str = "anchorNativeBSC";
const METHOD_LOG_SUFFIX: &str = "_desc-brainshiftmethod.json";
const S_LPS: [f64; 4] = [-1.0, -1.0, 1.0, 1.0];
const BSPLINE4_POLES: [f64; 2] = [-0.361_341_225_900_220_16, -0.013_725_429_297_339_121];
const FOV_TOLERANCE: f64 = 0.05;

fn fail(message: impl Into<String>) -> PipelineError {
    PipelineError::Message(format!("brainshift: {}", message.into()))
}

fn cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::SeqCst))
}

fn lps_to_ras(p: Vec3) -> [f64; 3] {
    [-p[0], -p[1], p[2]]
}

/// The registration schedule of every stage, chosen by the box size (`specs/18` §2.3).
#[derive(Debug, Clone, PartialEq)]
pub struct Schedule {
    pub iterations: Vec<u32>,
    pub shrink_factors: Vec<u32>,
    pub smoothing_sigmas: Vec<f64>,
}

impl Schedule {
    pub fn for_box(size: [usize; 3]) -> Schedule {
        let large = size.iter().any(|&n| n > LARGE_BOX_VOXELS);
        let (shrink_factors, smoothing_sigmas) = if large {
            (vec![12, 8, 4, 2, 1], vec![4.0, 3.0, 2.0, 1.0, 1.0])
        } else {
            (vec![8, 4, 2, 2, 1], vec![3.0, 2.0, 1.0, 0.0, 0.0])
        };
        Schedule {
            iterations: vec![1000, 500, 250, 100, 0],
            shrink_factors,
            smoothing_sigmas,
        }
    }

    fn join<T: std::fmt::Display>(values: &[T]) -> String {
        values
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("x")
    }

    fn json(&self) -> Value {
        json!({
            "convergence": format!("[{},1e-6,10]", Self::join(&self.iterations)),
            "shrink_factors": Self::join(&self.shrink_factors),
            "smoothing_sigmas": format!("{}vox", Self::join(&self.smoothing_sigmas)),
        })
    }

    fn recipe(&self, kind: LinearKind) -> LinearRecipe {
        let base = match kind {
            LinearKind::Rigid => LinearRecipe::cohort_rigid(),
            LinearKind::Affine => LinearRecipe::cohort_affine(),
        };
        LinearRecipe {
            iterations: self.iterations.clone(),
            shrink_factors: self.shrink_factors.clone(),
            smoothing_sigmas: self.smoothing_sigmas.clone(),
            ..base
        }
    }
}

/// The registration box: an axis-aligned RAS grid in anchor-native millimetres (`specs/18` §3.2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoxGrid {
    pub size: [usize; 3],
    pub voxel_mm: f64,
    pub origin_ras: [f64; 3],
}

impl BoxGrid {
    pub fn grid(&self) -> Result<Grid, String> {
        let o = self.origin_ras;
        Grid::new(
            self.size,
            [self.voxel_mm; 3],
            [-o[0], -o[1], o[2]],
            [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
        )
        .map_err(|e| e.to_string())
    }

    pub fn ras_affine(&self) -> Mat4 {
        let v = self.voxel_mm;
        let o = self.origin_ras;
        [
            [v, 0.0, 0.0, o[0]],
            [0.0, v, 0.0, o[1]],
            [0.0, 0.0, v, o[2]],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }

    fn json(&self) -> Value {
        json!({"dims": self.size, "voxel_mm": self.voxel_mm, "origin_ras": self.origin_ras})
    }
}

pub fn bb_contains_ras(p: [f64; 3]) -> bool {
    (0..3).all(|a| {
        let c = (p[a] - BB_ORIGIN_RAS[a]) / BB_VOXEL_MM;
        c >= -0.5 && c < BB_SIZE[a] as f64 - 0.5
    })
}

/// The box rule of `specs/18` §3.2: the anchor voxels whose centres `to_reference` maps into
/// `bb.nii`, cropped with a rim of `round(2 / mean voxel size)` voxels (not clamped to the image),
/// resliced to `voxel_mm` from the rounded corner positions.
pub fn box_from_anchor(
    anchor: &Grid,
    to_reference: &(dyn Fn(Vec3) -> Vec3 + Sync),
    voxel_mm: f64,
) -> Result<BoxGrid, String> {
    let empty = || ([usize::MAX; 3], [0usize; 3]);
    let merge = |a: ([usize; 3], [usize; 3]), b: ([usize; 3], [usize; 3])| {
        (
            [0, 1, 2].map(|i| a.0[i].min(b.0[i])),
            [0, 1, 2].map(|i| a.1[i].max(b.1[i])),
        )
    };
    let (lo, hi) = (0..anchor.num_voxels())
        .into_par_iter()
        .fold(empty, |acc, lin| {
            let ijk = anchor.ijk(lin);
            let p = anchor.index_to_point(ijk.map(|v| v as f64));
            if bb_contains_ras(lps_to_ras(to_reference(p))) {
                merge(acc, (ijk, ijk))
            } else {
                acc
            }
        })
        .reduce(empty, merge);
    if lo[0] == usize::MAX {
        return Err(
            "E_SCRF_box: the template box maps to an empty region of the anchor image; check the \
             normalization"
                .to_owned(),
        );
    }
    let spacing = anchor.spacing();
    let rim = (2.0 / ((spacing[0] + spacing[1] + spacing[2]) / 3.0)).round();
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for corner in 0..8 {
        let index = [0, 1, 2].map(|a| {
            if corner & (1 << a) == 0 {
                lo[a] as f64 - rim
            } else {
                hi[a] as f64 + rim
            }
        });
        let ras = lps_to_ras(anchor.index_to_point(index));
        for a in 0..3 {
            min[a] = min[a].min(ras[a]);
            max[a] = max[a].max(ras[a]);
        }
    }
    let origin_ras = min.map(f64::round);
    let size = [0, 1, 2].map(|a| ((max[a].round() - origin_ras[a]) / voxel_mm + 1.0).ceil());
    if size.iter().any(|n| !(n.is_finite() && *n >= 1.0)) {
        return Err(
            "E_SCRF_box: the template box maps to an empty region of the anchor image; check the normalization".into(),
        );
    }
    Ok(BoxGrid {
        size: size.map(|n| n as usize),
        voxel_mm,
        origin_ras,
    })
}

/// Lead-DBS's default CT tone map (`ea_tonemapct`, heuristic; `specs/18` §2.2 step 3).
pub fn tone_map_ct(v: f64) -> f64 {
    if v.is_nan() || v <= 0.0 {
        0.0
    } else if v < 80.0 {
        v / 80.0
    } else if v < 1300.0 {
        (v - 80.0) / 1220.0
    } else {
        1.0
    }
}

fn causal_init(c: &[f64], z: f64) -> f64 {
    let n = c.len();
    let horizon = (f64::EPSILON.ln() / z.abs().ln()).ceil();
    if horizon < n as f64 {
        let mut zn = z;
        let mut sum = c[0];
        for v in c.iter().take(horizon as usize).skip(1) {
            sum += zn * v;
            zn *= z;
        }
        sum
    } else {
        let iz = 1.0 / z;
        let mut zn = z;
        let mut z2n = z.powi((n - 1) as i32);
        let mut sum = c[0] + z2n * c[n - 1];
        z2n = z2n * z2n * iz;
        for v in c.iter().take(n - 1).skip(1) {
            sum += (zn + z2n) * v;
            zn *= z;
            z2n *= iz;
        }
        sum / (1.0 - zn * zn)
    }
}

fn bspline4_prefilter(c: &mut [f64]) {
    let n = c.len();
    if n < 2 {
        return;
    }
    let gain: f64 = BSPLINE4_POLES
        .iter()
        .map(|z| (1.0 - z) * (1.0 - 1.0 / z))
        .product();
    for v in c.iter_mut() {
        *v *= gain;
    }
    for z in BSPLINE4_POLES {
        c[0] = causal_init(c, z);
        for k in 1..n {
            c[k] += z * c[k - 1];
        }
        c[n - 1] = (z / (z * z - 1.0)) * (z * c[n - 2] + c[n - 1]);
        for k in (0..n - 1).rev() {
            c[k] = z * (c[k + 1] - c[k]);
        }
    }
}

fn bspline4_weights(x: f64) -> (i64, [f64; 5]) {
    let centre = (x + 0.5).floor();
    let w = x - centre;
    let w2 = w * w;
    let t = w2 / 6.0;
    let mut w0 = 0.5 - w;
    w0 *= w0;
    w0 *= w0 / 24.0;
    let t0 = w * (t - 11.0 / 24.0);
    let t1 = 19.0 / 96.0 + w2 * (0.25 - t);
    let w1 = t1 + t0;
    let w3 = t1 - t0;
    let w4 = w0 + t0 + 0.5 * w;
    let w2c = 1.0 - w0 - w1 - w3 - w4;
    (centre as i64 - 2, [w0, w1, w2c, w3, w4])
}

fn mirror(k: i64, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * n as i64 - 2;
    let k = k.abs() % period;
    if k >= n as i64 {
        (period - k) as usize
    } else {
        k as usize
    }
}

/// A 4th-degree B-spline interpolant of a volume (prefiltered coefficients, mirror boundary), the
/// interpolation SPM uses by default when it reslices (`specs/18` §2.2 step 2, G5).
pub struct BSpline4 {
    grid: Grid,
    coeff: Vec<f64>,
}

impl BSpline4 {
    pub fn new(vol: &Volume<f64>) -> BSpline4 {
        let grid = *vol.grid();
        let [nx, ny, nz] = grid.size();
        let mut coeff = vol.data().to_vec();
        coeff.par_chunks_mut(nx).for_each(bspline4_prefilter);
        coeff.par_chunks_mut(nx * ny).for_each(|slice| {
            let mut line = vec![0.0; ny];
            for i in 0..nx {
                for (j, v) in line.iter_mut().enumerate() {
                    *v = slice[i + nx * j];
                }
                bspline4_prefilter(&mut line);
                for (j, v) in line.iter().enumerate() {
                    slice[i + nx * j] = *v;
                }
            }
        });
        let plane = nx * ny;
        let lines: Vec<Vec<f64>> = (0..plane)
            .into_par_iter()
            .map(|ij| {
                let mut line: Vec<f64> = (0..nz).map(|k| coeff[ij + plane * k]).collect();
                bspline4_prefilter(&mut line);
                line
            })
            .collect();
        for (ij, line) in lines.into_iter().enumerate() {
            for (k, v) in line.into_iter().enumerate() {
                coeff[ij + plane * k] = v;
            }
        }
        BSpline4 { grid, coeff }
    }

    pub fn at_index(&self, c: Vec3) -> f64 {
        let size = self.grid.size();
        if (0..3).any(|a| !(c[a] >= -FOV_TOLERANCE && c[a] <= size[a] as f64 - 1.0 + FOV_TOLERANCE))
        {
            return 0.0;
        }
        let (bx, wx) = bspline4_weights(c[0]);
        let (by, wy) = bspline4_weights(c[1]);
        let (bz, wz) = bspline4_weights(c[2]);
        let ix = [0, 1, 2, 3, 4].map(|d| mirror(bx + d as i64, size[0]));
        let iy = [0, 1, 2, 3, 4].map(|d| mirror(by + d as i64, size[1]));
        let iz = [0, 1, 2, 3, 4].map(|d| mirror(bz + d as i64, size[2]));
        let mut sum = 0.0;
        for (c_k, w_k) in iz.iter().zip(wz) {
            let mut sy = 0.0;
            for (c_j, w_j) in iy.iter().zip(wy) {
                let row = size[0] * (c_j + size[1] * c_k);
                let mut sx = 0.0;
                for (c_i, w_i) in ix.iter().zip(wx) {
                    sx += w_i * self.coeff[row + c_i];
                }
                sy += w_j * sx;
            }
            sum += w_k * sy;
        }
        sum
    }

    pub fn resample(&self, target: &Grid) -> Result<Volume<f64>, String> {
        let data: Vec<f64> = (0..target.num_voxels())
            .into_par_iter()
            .map(|lin| {
                let p = target.index_to_point(target.ijk(lin).map(|v| v as f64));
                self.at_index(self.grid.point_to_index(p))
            })
            .collect();
        Volume::from_vec(*target, data).map_err(|e| e.to_string())
    }
}

fn identity_chain() -> TransformChain {
    TransformChain::from_queue(vec![TransformElem::Affine(
        AffineTransform::from_translation([0.0; 3]),
    )])
}

/// A post-op image resampled through the correction (`specs/18` §5): anchor grid, or template
/// grid through the forward normalization composite, which acts first.
fn corrected_image(
    src: &Volume<f64>,
    target: &Grid,
    stored: &AffineTransform,
    forward: Option<&TransformChain>,
) -> Result<Volume<f64>, String> {
    let mut queue = vec![TransformElem::Affine(*stored)];
    if let Some(f) = forward {
        queue.extend(f.queue().iter().cloned());
    }
    resample_linear(src, target, &TransformChain::from_queue(queue))
}

fn resample_linear(
    vol: &Volume<f64>,
    target: &Grid,
    chain: &TransformChain,
) -> Result<Volume<f64>, String> {
    apply_chain(vol, target, chain, Interpolation::Linear, 0.0).map_err(|e| e.to_string())
}

pub fn mean_of_present(vols: &[Volume<f64>]) -> Vec<f64> {
    let n = vols.first().map_or(0, |v| v.data().len());
    (0..n)
        .into_par_iter()
        .map(|i| {
            let (sum, count) = vols.iter().fold((0.0, 0u32), |(s, c), v| {
                let x = v.data()[i];
                if x.abs() >= 0.1 {
                    (s + x, c + 1)
                } else {
                    (s, c)
                }
            });
            if count == 0 {
                0.0
            } else {
                sum / f64::from(count)
            }
        })
        .collect()
}

pub fn sample_mask(
    mask: &MaskVolume,
    target: &Grid,
    to_mask: &(dyn Fn(Vec3) -> Vec3 + Sync),
) -> Vec<f64> {
    (0..target.num_voxels())
        .into_par_iter()
        .map(|lin| {
            let p = target.index_to_point(target.ijk(lin).map(|v| v as f64));
            f64::from(u8::from(mask.is_inside(to_mask(p))))
        })
        .collect()
}

fn invert3(a: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if !(det.is_finite() && det.abs() > 1e-12) {
        return None;
    }
    let c =
        |r0: usize, c0: usize, r1: usize, c1: usize| a[r0][c0] * a[r1][c1] - a[r0][c1] * a[r1][c0];
    Some([
        [
            c(1, 1, 2, 2) / det,
            -c(0, 1, 2, 2) / det,
            c(0, 1, 1, 2) / det,
        ],
        [
            -c(1, 0, 2, 2) / det,
            c(0, 0, 2, 2) / det,
            -c(0, 0, 1, 2) / det,
        ],
        [
            c(1, 0, 2, 1) / det,
            -c(0, 0, 2, 1) / det,
            c(0, 0, 1, 1) / det,
        ],
    ])
}

fn invert_affine4(m: &Mat4) -> Option<Mat4> {
    let a = [0, 1, 2].map(|r| [m[r][0], m[r][1], m[r][2]]);
    let ai = invert3(&a)?;
    let t = [m[0][3], m[1][3], m[2][3]];
    let ti = [0, 1, 2].map(|r| -(ai[r][0] * t[0] + ai[r][1] * t[1] + ai[r][2] * t[2]));
    Some([
        [ai[0][0], ai[0][1], ai[0][2], ti[0]],
        [ai[1][0], ai[1][1], ai[1][2], ti[1]],
        [ai[2][0], ai[2][1], ai[2][2], ti[2]],
        [0.0, 0.0, 0.0, 1.0],
    ])
}

fn finite_affine(m: &Mat4) -> bool {
    m.iter().flatten().all(|v| v.is_finite())
        && m[3] == [0.0, 0.0, 0.0, 1.0]
        && invert_affine4(m).is_some()
}

/// The brain-shift matrix `M = S · H⁻¹ · S` of an ITK affine (fixed = anchor, moving = post-op,
/// LPS): RAS millimetres, uncorrected post-op position to corrected position (`specs/18` §2.4).
pub fn scrf_matrix(a: &AffineTransform) -> Option<Mat4> {
    let off = a.offset();
    let h: Mat4 = [
        [a.matrix[0][0], a.matrix[0][1], a.matrix[0][2], off[0]],
        [a.matrix[1][0], a.matrix[1][1], a.matrix[1][2], off[1]],
        [a.matrix[2][0], a.matrix[2][1], a.matrix[2][2], off[2]],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let hi = invert_affine4(&h)?;
    let mut m = [[0.0; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            m[r][c] = S_LPS[r] * hi[r][c] * S_LPS[c];
        }
    }
    finite_affine(&m).then_some(m)
}

pub fn apply_ras(m: &Mat4, p: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|r| m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3])
}

/// The instore file bytes (ITK MATLAB v4, `AffineTransform_float_3_3`) and the affine and matrix
/// read back from them, so `converted` matches what Lead-DBS recomputes from `instore` (§4).
pub fn instore_and_matrix(
    total: &AffineTransform,
) -> Result<(Vec<u8>, AffineTransform, Mat4), String> {
    let bytes = format_mat_as(&[TransformElem::Affine(*total)], MatPrecision::Float)
        .map_err(|e| e.to_string())?;
    let stored = match parse_mat(&bytes).map_err(|e| e.to_string())?.as_slice() {
        [TransformElem::Affine(a)] => *a,
        _ => return Err("the instore file does not hold one affine transform".into()),
    };
    let m = scrf_matrix(&stored).ok_or_else(|| {
        "E_SCRF_singular: the registration result is singular or not finite".to_owned()
    })?;
    Ok((bytes, stored, m))
}

pub fn matrix_mat_bytes(m: &Mat4) -> Result<Vec<u8>, String> {
    let data: Vec<f64> = (0..4).flat_map(|c| (0..4).map(move |r| m[r][c])).collect();
    fastwarp_matfile::mat5::mat5_bytes(
        &[(
            "mat".to_owned(),
            fastwarp_matfile::Mat5Value::Double {
                dims: vec![4, 4],
                data,
            },
        )],
        true,
    )
    .map_err(|e| e.to_string())
}

pub fn read_matrix_file(path: &Path) -> Result<Mat4, String> {
    let err = || {
        format!(
            "brainshift: {}: expected a finite, invertible 4 x 4 matrix named mat",
            path.display()
        )
    };
    let vars = fastwarp_matfile::read_any(path).map_err(|_| err())?;
    let value = vars
        .iter()
        .find(|(n, _)| n == "mat")
        .map(|(_, v)| v)
        .ok_or_else(err)?;
    let rows = value.as_rows().ok_or_else(err)?;
    if rows.len() != 4 || rows.iter().any(|r| r.len() != 4) {
        return Err(err());
    }
    let m: Mat4 = [0, 1, 2, 3].map(|r| [0, 1, 2, 3].map(|c| rows[r][c]));
    if finite_affine(&m) {
        Ok(m)
    } else {
        Err(err())
    }
}

/// The active correction: `…_desc-scrf.mat` (`specs/18` §6).
#[derive(Debug, Clone, PartialEq)]
pub struct Correction {
    pub path: PathBuf,
    pub matrix: Mat4,
    pub sha256: String,
}

pub fn active(sub: &Subject) -> Result<Option<Correction>, String> {
    let path = derivatives::brainshift_transform(sub, "scrf");
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("brainshift: cannot read {}: {e}", path.display())),
    };
    let matrix = read_matrix_file(&path)?;
    Ok(Some(Correction {
        sha256: crate::sha256::sha256_hex(&bytes),
        path,
        matrix,
    }))
}

/// The note for a correction that is applied although its method log records no approval
/// (Lead-DBS's automatic mode, `specs/18` §6), or `None`.
pub fn unapproved_note(sub: &Subject, correction: &Correction) -> Option<String> {
    let log = derivatives::brainshift_method_log(sub);
    (!crate::checkreg::method_log_allows_continue(&log)).then(|| {
        let ours = std::fs::read_to_string(&log)
            .ok()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            .is_some_and(|v| v.get("reg_backend").is_some());
        format!(
            "dbsloc: note: brainshift: the correction in {} is applied although its method log does not record an approval ({})",
            correction.path.display(),
            if ours {
                "computed with the registration review off"
            } else {
                "Lead-DBS automatic mode"
            }
        )
    })
}

fn switch_paths_for_log(method_log: &Path) -> Option<(PathBuf, PathBuf)> {
    let name = method_log.file_name()?.to_str()?;
    let prefix = name.strip_suffix(METHOD_LOG_SUFFIX)?;
    let dir = method_log.parent()?.parent()?.join("transformations");
    let file = |desc: &str| {
        dir.join(format!(
            "{prefix}_from-{TRANSFORM_FROM}_to-{TRANSFORM_TO}_desc-{desc}.mat"
        ))
    };
    Some((file("converted"), file("scrf")))
}

pub fn sync_switch(method_log: &Path, approved: bool) -> std::io::Result<bool> {
    let Some((converted, switch)) = switch_paths_for_log(method_log) else {
        return Ok(false);
    };
    let old = std::fs::read(&switch).ok();
    if approved {
        let Ok(bytes) = std::fs::read(&converted) else {
            return Ok(false);
        };
        if old.as_deref() == Some(bytes.as_slice()) {
            return Ok(false);
        }
        write_replacing(&switch, &bytes)?;
        Ok(true)
    } else if old.is_some() {
        std::fs::remove_file(&switch)?;
        Ok(true)
    } else {
        Ok(false)
    }
}

pub(crate) fn locks_dir_for_log(method_log: &Path) -> Option<PathBuf> {
    Some(method_log.parent()?.parent()?.parent()?.join("locks"))
}

pub fn recorded_mask(rec: &Value) -> Option<BrainshiftMask> {
    rec.get("mask")
        .and_then(Value::as_str)
        .and_then(|m| BrainshiftMask::parse(m).ok())
        .or_else(|| {
            rec.get("method")
                .and_then(Value::as_str)
                .and_then(BrainshiftMask::from_leaddbs_method)
        })
}

/// Why an approved brain-shift result does not serve this run (`specs/18` §8.1), or `Ok`.
pub fn approved_outputs_match(sub: &Subject, opts: &RunOptions) -> Result<(), String> {
    let Some(rec) = std::fs::read_to_string(derivatives::brainshift_method_log(sub))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
    else {
        return Ok(());
    };
    if let Some(mask) = recorded_mask(&rec) {
        if mask != opts.brainshift_mask {
            return Err(format!(
                "the approved correction was computed with the {} mask, this run asks for {}",
                mask.as_str(),
                opts.brainshift_mask.as_str()
            ));
        }
    }
    let requested = opts.backend_for(Stage::Coregister);
    if requested != RegBackend::Auto {
        let made = rec
            .get("reg_backend")
            .and_then(Value::as_str)
            .unwrap_or("ants");
        if made != requested.as_str() {
            return Err(format!(
                "the approved correction was made with the {made} registration backend, this run asks for {}",
                requested.as_str()
            ));
        }
    }
    Ok(())
}

fn mask_files(
    masks: &subcortical_mask::SubcorticalMasks,
    mask: BrainshiftMask,
) -> Vec<(&'static str, PathBuf)> {
    match mask {
        BrainshiftMask::None => Vec::new(),
        BrainshiftMask::Coarse => vec![("coarse", masks.coarse.clone())],
        BrainshiftMask::CoarseFine => vec![
            ("coarse", masks.coarse.clone()),
            ("fine", masks.fine.clone()),
        ],
    }
}

pub const FINE_NEEDS_LEADDBS: &str = "E_SCRF_fine: the coarse_fine mask needs Lead-DBS's subcortical masks; the program's own masks offer the coarse step only. Set the Lead-DBS folder (--leaddbs-atlases-dir, DBSLOC_LEADDBS_ATLASES_DIR or the Lead-DBS atlases directory of the application; specs/17) or use the mask coarse";

pub fn resolved_masks(
    leaddbs_dir: Option<&Path>,
    template: Option<&Path>,
) -> subcortical_mask::SubcorticalMasks {
    let space = template.map_or_else(
        || MASK_SPACE.to_owned(),
        crate::template_catalog::infer_space,
    );
    subcortical_mask::resolve_installed(leaddbs_dir, &space)
}

pub fn fine_needs_leaddbs(
    masks: &subcortical_mask::SubcorticalMasks,
    mask: BrainshiftMask,
) -> bool {
    mask == BrainshiftMask::CoarseFine && masks.source == MaskSource::Dbsloc
}

pub fn fine_needs_leaddbs_message(leaddbs_dir: Option<&Path>) -> String {
    match leaddbs_dir {
        None => FINE_NEEDS_LEADDBS.to_owned(),
        Some(dir) => format!(
            "E_SCRF_fine: the coarse_fine mask needs Lead-DBS's subcortical masks, and the Lead-DBS folder {} has none (secondstepmask and thirdstepmask under templates/space/<space>/subcortical/); the program's own masks offer the coarse step only. Point the Lead-DBS folder to an installation that has them (specs/17) or use the mask coarse",
            crate::paths::expand_user(dir).display()
        ),
    }
}

fn fine_mask_error(opts: &RunOptions, space: &str) -> Option<String> {
    if opts.brainshift_mask != BrainshiftMask::CoarseFine {
        return None;
    }
    let masks = subcortical_mask::resolve_installed(opts.leaddbs_atlases_dir.as_deref(), space);
    fine_needs_leaddbs(&masks, opts.brainshift_mask)
        .then(|| fine_needs_leaddbs_message(opts.leaddbs_atlases_dir.as_deref()))
}

fn check_fine_masks(opts: &RunOptions, space: &str) -> PipelineResult<()> {
    match fine_mask_error(opts, space) {
        Some(msg) => Err(fail(msg)),
        None => Ok(()),
    }
}

pub fn run_level_error(opts: &RunOptions) -> Option<String> {
    if !opts.brainshift || !opts.stages.contains(&Stage::Brainshift) {
        return None;
    }
    let space = opts.normalization_template.as_deref().map_or_else(
        || MASK_SPACE.to_owned(),
        crate::template_catalog::infer_space,
    );
    fine_mask_error(opts, &space).map(|msg| format!("brainshift: {msg}"))
}

pub fn missing_mask(
    leaddbs_dir: Option<&Path>,
    template: Option<&Path>,
    mask: BrainshiftMask,
) -> Option<&'static str> {
    let masks = resolved_masks(leaddbs_dir, template);
    mask_files(&masks, mask)
        .into_iter()
        .find(|(_, p)| !p.is_file())
        .map(|(name, _)| name)
}

pub fn options_for_result(opts: &RunOptions, result: &str) -> Option<RunOptions> {
    let mask = result.strip_prefix("ok:brainshift:")?.split(':').next()?;
    let mask = BrainshiftMask::parse(mask).ok()?;
    (mask != opts.brainshift_mask).then(|| RunOptions {
        brainshift_mask: mask,
        ..opts.clone()
    })
}

pub fn lock_extra_inputs(opts: &RunOptions) -> Vec<PathBuf> {
    let Some(template) = opts.normalization_template.as_deref() else {
        return Vec::new();
    };
    let space = crate::template_catalog::infer_space(template);
    let masks = subcortical_mask::resolve_installed(opts.leaddbs_atlases_dir.as_deref(), &space);
    let mut out: Vec<PathBuf> = mask_files(&masks, opts.brainshift_mask)
        .into_iter()
        .map(|(_, p)| p)
        .collect();
    if space != MASK_SPACE {
        out.push(template.to_path_buf());
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Postop {
    Ct,
    Mri,
}

impl Postop {
    fn as_str(self) -> &'static str {
        match self {
            Postop::Ct => "CT",
            Postop::Mri => "MRI",
        }
    }
}

struct Inputs {
    postop: Postop,
    anchor: PathBuf,
    moving: Vec<(String, PathBuf)>,
    template: PathBuf,
    space: String,
    inverse: PathBuf,
    forward: Option<PathBuf>,
}

fn resolve_inputs(sub: &Subject, opts: &RunOptions) -> PipelineResult<Option<Inputs>> {
    let postop = match sub.postop_modality.as_deref() {
        Some("CT") => Postop::Ct,
        Some("MRI") => Postop::Mri,
        _ => return Ok(None),
    };
    let moving: Vec<(String, PathBuf)> = sub
        .coreg
        .anat_postop
        .iter()
        .filter(|(k, p)| {
            (k.as_str() == derivatives::CT_KEY) == (postop == Postop::Ct) && p.is_file()
        })
        .map(|(k, p)| (k.clone(), p.clone()))
        .collect();
    if moving.is_empty() {
        return Err(fail("no coregistered post-op image (run coreg first)"));
    }
    let anchor = sub
        .anchor_in_use()
        .filter(|p| p.is_file())
        .ok_or_else(|| fail("no pre-op anchor image"))?;
    let template = opts.normalization_template.clone().filter(|t| t.is_file());
    let space = template
        .as_deref()
        .map_or_else(|| "(none)".to_owned(), crate::template_catalog::infer_space);
    let no_norm = || {
        fail(format!(
            "E_SCRF_norm: no normalization of this subject for template {space} (run normalize \
             first); the subcortical masks and the registration box are carried to the subject \
             through it"
        ))
    };
    let template = template.ok_or_else(no_norm)?;
    let inverse = crate::stage_impl::normalized_inverse_composite(sub, Some(&template))
        .filter(|p| p.is_file())
        .ok_or_else(no_norm)?;
    let inverse = crate::norm_refine::automatic_composites(sub).map_or(inverse, |(_, i)| i);
    let forward = sub.norm.transform_forward.clone().filter(|p| p.is_file());
    Ok(Some(Inputs {
        postop,
        anchor,
        moving,
        template,
        space,
        inverse,
        forward,
    }))
}

struct Prepared {
    box_grid: BoxGrid,
    grid: Grid,
    fixed: Volume<f64>,
    moving: Volume<f64>,
    masks: Vec<(&'static str, Vec<f64>)>,
    mask_source: Option<MaskSource>,
    mask_paths: Vec<PathBuf>,
}

type PointMap = Box<dyn Fn(Vec3) -> Vec3 + Sync>;

fn read_chain(path: &Path) -> PipelineResult<TransformChain> {
    read_transform_file(path).map_err(|e| fail(format!("{}: {e}", path.display())))
}

fn bridge_chain(
    inputs: &Inputs,
    opts: &RunOptions,
    cancel: Option<&AtomicBool>,
    tx: Option<&mpsc::Sender<RunEvent>>,
) -> PipelineResult<Option<TransformChain>> {
    if inputs.space == MASK_SPACE {
        return Ok(None);
    }
    match crate::space_bridge::ensure_bridge(&inputs.template, opts, cancel, tx) {
        Ok(Some(b)) => read_chain(&b.composite_path()).map(Some),
        Ok(None) => Err(fail(format!(
            "E_SCRF_box: the template space {} has no bridge to {MASK_SPACE}, where the registration box is defined",
            inputs.space
        ))),
        Err(PipelineError::Cancelled) => Err(PipelineError::Cancelled),
        Err(e) => Err(fail(format!(
            "E_SCRF_box: the template space {} has no bridge to {MASK_SPACE} ({e})",
            inputs.space
        ))),
    }
}

fn to_space(
    inverse: &std::sync::Arc<TransformChain>,
    bridge: Option<&std::sync::Arc<TransformChain>>,
) -> PointMap {
    let inverse = inverse.clone();
    match bridge.cloned() {
        Some(b) => Box::new(move |p| b.apply(inverse.apply(p))),
        None => Box::new(move |p| inverse.apply(p)),
    }
}

fn prepare(
    inputs: &Inputs,
    opts: &RunOptions,
    voxel_mm: f64,
    cancel: Option<&AtomicBool>,
    tx: Option<&mpsc::Sender<RunEvent>>,
) -> PipelineResult<Prepared> {
    use std::sync::Arc;
    let inverse = Arc::new(read_chain(&inputs.inverse)?);
    let bridge = bridge_chain(inputs, opts, cancel, tx)?.map(Arc::new);
    let anchor = crate::stage_impl::load_reg_volume(&inputs.anchor, "anchor image", "brainshift")?;
    let to_box = to_space(&inverse, bridge.as_ref());
    let box_grid = box_from_anchor(anchor.grid(), to_box.as_ref(), voxel_mm).map_err(fail)?;
    let grid = box_grid.grid().map_err(fail)?;
    log(
        tx,
        format!(
            "[brainshift] registration box {}x{}x{} voxels of {} mm at RAS ({}, {}, {})",
            box_grid.size[0],
            box_grid.size[1],
            box_grid.size[2],
            voxel_mm,
            box_grid.origin_ras[0],
            box_grid.origin_ras[1],
            box_grid.origin_ras[2]
        ),
    );
    if cancelled(cancel) {
        return Err(PipelineError::Cancelled);
    }
    let fixed = BSpline4::new(&anchor).resample(&grid).map_err(fail)?;
    drop(anchor);
    let identity = identity_chain();
    let moving = match inputs.postop {
        Postop::Ct => {
            let (_, path) = &inputs.moving[0];
            let ct = crate::stage_impl::load_reg_volume(path, "coregistered CT", "brainshift")?;
            let grid_ct = *ct.grid();
            let mapped: Vec<f64> = ct.data().iter().map(|v| tone_map_ct(*v)).collect();
            drop(ct);
            let toned = Volume::from_vec(grid_ct, mapped).map_err(|e| fail(e.to_string()))?;
            resample_linear(&toned, &grid, &identity).map_err(fail)?
        }
        Postop::Mri => {
            let mut vols = Vec::with_capacity(inputs.moving.len());
            for (_, path) in &inputs.moving {
                let mr = crate::stage_impl::load_reg_volume(
                    path,
                    "coregistered post-op MR",
                    "brainshift",
                )?;
                vols.push(resample_linear(&mr, &grid, &identity).map_err(fail)?);
            }
            let mean = mean_of_present(&vols);
            if mean.iter().all(|v| v.abs() < 0.1) {
                return Err(fail(
                    "E_SCRF_moving: the post-op MR images have no voxel above 0.1 inside the registration box",
                ));
            }
            Volume::from_vec(grid, mean).map_err(|e| fail(e.to_string()))?
        }
    };
    if cancelled(cancel) {
        return Err(PipelineError::Cancelled);
    }
    let mut masks = Vec::new();
    let mut mask_source = None;
    let mut mask_paths = Vec::new();
    if opts.brainshift_mask != BrainshiftMask::None {
        let resolved =
            subcortical_mask::resolve_installed(opts.leaddbs_atlases_dir.as_deref(), &inputs.space);
        if let Some(note) = &resolved.note {
            log(tx, format!("dbsloc: note: brainshift: {note}"));
        }
        let mask_bridge = if resolved.space == inputs.space {
            None
        } else {
            bridge.as_ref()
        };
        let to_mask = to_space(&inverse, mask_bridge);
        for (name, path) in mask_files(&resolved, opts.brainshift_mask) {
            subcortical_mask::require(&path, "brainshift").map_err(PipelineError::Message)?;
            let mask = subcortical_mask::load_mask(&path).map_err(fail)?;
            let data = sample_mask(&mask, &grid, to_mask.as_ref());
            if !data.iter().any(|v| *v != 0.0) {
                return Err(fail(format!(
                    "E_SCRF_mask_empty: the {name} mask has no voxel inside the registration box; check the normalization"
                )));
            }
            masks.push((name, data));
            mask_paths.push(path);
        }
        mask_source = Some(resolved.source);
    }
    Ok(Prepared {
        box_grid,
        grid,
        fixed,
        moving,
        masks,
        mask_source,
        mask_paths,
    })
}

fn mask_volume(grid: &Grid, data: &[f64]) -> PipelineResult<MaskVolume> {
    MaskVolume::new(*grid, data.to_vec()).map_err(|e| fail(e.to_string()))
}

/// The stage plan of the in-process registration (`specs/18` §3.5): S1 rigid and S2 affine on the
/// box, S3 / S4 affine inside the coarse / fine mask on both sides, centre of mass twice when masks
/// are used.
pub(crate) fn stage_plan(
    fixed: &Volume<f64>,
    moving: &Volume<f64>,
    masks: &[MaskVolume],
    schedule: &Schedule,
) -> PipelineResult<StagePlan> {
    let mut linear = vec![
        schedule.recipe(LinearKind::Rigid),
        schedule.recipe(LinearKind::Affine),
    ];
    for m in masks {
        linear.push(
            schedule
                .recipe(LinearKind::Affine)
                .with_mask(m.clone())
                .with_moving_mask(m.clone()),
        );
    }
    let initial = if masks.is_empty() {
        InitialTransform::CentreOfMass
    } else {
        let once = initial_transform(fixed, moving, InitFeature::CentreOfMass)
            .map_err(|e| fail(format!("centre of mass: {e}")))?;
        let t = once.translation.map(|v| 2.0 * v);
        InitialTransform::Affine(AffineTransform::new(once.matrix, t, once.center))
    };
    Ok(StagePlan {
        initial,
        linear,
        syn: Vec::new(),
        winsorize: Some((0.005, 0.995)),
        histogram_matching: true,
        linear_check: None,
    })
}

/// The `antsRegistration` argv of `specs/18` §3.6.
pub(crate) fn ants_argv(
    exe: &Path,
    fixed: &Path,
    moving: &Path,
    prefix: &Path,
    masks: &[PathBuf],
    schedule: &Schedule,
) -> Vec<String> {
    let f = fixed.to_string_lossy().into_owned();
    let m = moving.to_string_lossy().into_owned();
    let init = format!("[{f},{m},1]");
    let mut a: Vec<String> = vec![
        exe.to_string_lossy().into_owned(),
        "--verbose".into(),
        "1".into(),
        "--dimensionality".into(),
        "3".into(),
        "--float".into(),
        "1".into(),
        "--output".into(),
        prefix.to_string_lossy().into_owned(),
        "--interpolation".into(),
        "Linear".into(),
        "--use-histogram-matching".into(),
        "1".into(),
        "--winsorize-image-intensities".into(),
        "[0.005,0.995]".into(),
        "--random-seed".into(),
        fastwarp_reg::linear::COHORT_RANDOM_SEED.to_string(),
        "--initial-moving-transform".into(),
        init.clone(),
    ];
    for kind in [LinearKind::Rigid, LinearKind::Affine] {
        a.extend(schedule.recipe(kind).to_ants_args(&f, &m));
        if !masks.is_empty() {
            a.extend(["--masks".to_owned(), "[NULL,NULL]".to_owned()]);
        }
    }
    for (i, mask) in masks.iter().enumerate() {
        if i == 0 {
            a.extend(["--initial-moving-transform".to_owned(), init.clone()]);
        }
        a.extend(schedule.recipe(LinearKind::Affine).to_ants_args(&f, &m));
        let p = mask.to_string_lossy();
        a.extend(["--masks".to_owned(), format!("[{p},{p}]")]);
    }
    a
}

struct Registered {
    total: AffineTransform,
    extra: Map<String, Value>,
}

fn save_f32(vol: &Volume<f64>, path: &Path) -> PipelineResult<()> {
    let data: Vec<f32> = vol.data().iter().map(|v| *v as f32).collect();
    Volume::from_vec(*vol.grid(), data)
        .and_then(|v| v.save_nifti(path))
        .map_err(|e| fail(format!("{}: {e}", path.display())))
}

fn save_mask(box_grid: &BoxGrid, grid: &Grid, data: &[f64], path: &Path) -> PipelineResult<()> {
    let [nx, ny, nz] = grid.size();
    let arr = Array3::from_shape_fn((nx, ny, nz), |(i, j, k)| {
        u8::from(data[grid.linear_index(i, j, k)] != 0.0)
    });
    crate::nifti_io::write_u8_3d(path, &arr, &box_grid.ras_affine())
        .map_err(|e| fail(e.to_string()))
}

fn register_native(
    engine: &dyn crate::reg_backend::RegEngine,
    prepared: &Prepared,
    schedule: &Schedule,
    threads: Option<u32>,
    cancel: Option<&AtomicBool>,
    tx: Option<&mpsc::Sender<RunEvent>>,
) -> PipelineResult<Registered> {
    log(
        tx,
        format!("[brainshift] in-process registration on {}", engine.label()),
    );
    let masks = prepared
        .masks
        .iter()
        .map(|(_, d)| mask_volume(&prepared.grid, d))
        .collect::<PipelineResult<Vec<_>>>()?;
    let plan = stage_plan(&prepared.fixed, &prepared.moving, &masks, schedule)?;
    let started = Instant::now();
    let out = crate::reg_backend::with_worker_threads(threads, || {
        engine.register_stages_cancellable(
            &plan,
            std::slice::from_ref(&prepared.fixed),
            std::slice::from_ref(&prepared.moving),
            None,
            cancel,
        )
    })
    .map_err(fail)?
    .map_err(|e| {
        crate::reg_backend::cancelled_or(e, |e| {
            fail(format!(
                "the registration on {} failed: {e}",
                engine.label()
            ))
        })
    })?;
    let mut extra = Map::new();
    extra.insert(
        "reg_timings".into(),
        json!({
            "preprocess_s": out.timings.preprocess_s,
            "linear_s": out.timings.linear_s,
            "total_s": started.elapsed().as_secs_f64(),
        }),
    );
    extra.insert(
        "reg_levels".into(),
        Value::Array(
            out.linear
                .iter()
                .map(crate::stage_impl::linear_levels)
                .collect(),
        ),
    );
    Ok(Registered {
        total: out.total,
        extra,
    })
}

fn register_ants(
    sub: &Subject,
    opts: &RunOptions,
    exe: &Path,
    prepared: &Prepared,
    schedule: &Schedule,
    cancel: Option<&AtomicBool>,
    tx: Option<&mpsc::Sender<RunEvent>>,
) -> PipelineResult<Registered> {
    let work = derivatives::brainshift_root(sub).join(format!(
        "{}work-{}",
        crate::outputs::PARTIAL_PREFIX,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work)?;
    let run = || -> PipelineResult<Registered> {
        let fixed = work.join("fixed.nii.gz");
        let moving = work.join("moving.nii.gz");
        save_f32(&prepared.fixed, &fixed)?;
        save_f32(&prepared.moving, &moving)?;
        let mut masks = Vec::new();
        for (name, data) in &prepared.masks {
            let p = work.join(format!("{name}.nii.gz"));
            let vol =
                Volume::from_vec(prepared.grid, data.clone()).map_err(|e| fail(e.to_string()))?;
            save_f32(&vol, &p)?;
            masks.push(p);
        }
        let prefix = work.join("bs_");
        let argv = ants_argv(exe, &fixed, &moving, &prefix, &masks, schedule);
        log(
            tx,
            format!("[brainshift] antsRegistration {} stage(s)", 2 + masks.len()),
        );
        let started = Instant::now();
        let mut cmd = crate::stage_impl::command_from(&argv, opts);
        crate::stage_impl::spawn_logged(&mut cmd, "brainshift", cancel, tx).map_err(
            |e| match e {
                PipelineError::ToolFailed { code, .. } => {
                    fail(format!("antsRegistration failed with {code}"))
                }
                other => other,
            },
        )?;
        let mat = crate::derivatives::suffixed(&prefix, derivatives::ANTS_AFFINE_SUFFIX);
        let total = match read_chain(&mat)?.queue() {
            [TransformElem::Affine(a)] => *a,
            _ => {
                return Err(fail(format!(
                    "{}: expected one affine transform",
                    mat.display()
                )))
            }
        };
        let mut extra = Map::new();
        extra.insert(
            "reg_timings".into(),
            json!({"total_s": started.elapsed().as_secs_f64()}),
        );
        extra.insert("reg_levels".into(), Value::Null);
        Ok(Registered { total, extra })
    };
    let out = run();
    let _ = std::fs::remove_dir_all(&work);
    out
}

struct Corrected {
    source: PathBuf,
    target: PathBuf,
    grid_of: PathBuf,
    template: bool,
}

fn corrected_images(sub: &Subject, inputs: &Inputs) -> Vec<Corrected> {
    let mut out = Vec::new();
    for (key, coreg) in sub.coreg.anat_postop.iter().filter(|(_, p)| p.is_file()) {
        out.push(Corrected {
            source: coreg.clone(),
            target: derivatives::coreg_brainshift_image(sub, key),
            grid_of: inputs.anchor.clone(),
            template: false,
        });
        let plain = derivatives::norm_postop_image(sub, key, &inputs.space);
        if inputs.forward.is_some() && plain.is_file() {
            out.push(Corrected {
                source: coreg.clone(),
                target: derivatives::norm_brainshift_image(sub, key, &inputs.space),
                grid_of: plain,
                template: true,
            });
        }
    }
    out
}

fn grid_of(path: &Path) -> PipelineResult<Grid> {
    let g = crate::nifti_io::read_grid(path).map_err(|e| fail(e.to_string()))?;
    Grid::from_ras_affine(g.dims, &g.affine).map_err(|e| fail(format!("{}: {e}", path.display())))
}

fn shift_stats(m: &Mat4, grid: &Grid, inside: Option<&[f64]>) -> (f64, f64) {
    let (sum, max, n) = (0..grid.num_voxels())
        .into_par_iter()
        .filter(|lin| inside.is_none_or(|d| d[*lin] != 0.0))
        .map(|lin| {
            let p = lps_to_ras(grid.index_to_point(grid.ijk(lin).map(|v| v as f64)));
            let q = apply_ras(m, p);
            let d = ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2)).sqrt();
            (d, d, 1usize)
        })
        .reduce(
            || (0.0, 0.0, 0),
            |a, b| (a.0 + b.0, a.1.max(b.1), a.2 + b.2),
        );
    if n == 0 {
        (0.0, 0.0)
    } else {
        (sum / n as f64, max)
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

pub(crate) struct Config {
    pub voxel_mm: f64,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            voxel_mm: BOX_VOXEL_MM,
        }
    }
}

/// The note of a run with the stage off while a switch of an earlier run stays active (`specs/18` §6).
pub fn off_but_active_note(sub: &Subject) -> Option<String> {
    let switch = derivatives::brainshift_transform(sub, "scrf");
    switch.is_file().then(|| {
        format!(
            "dbsloc: note: brainshift: the step is off, but the correction {} of an earlier run stays active and reconstruct applies it; reject it in the brainshift review or delete the file to stop using it",
            switch.display()
        )
    })
}

pub fn off_outcome() -> StageOutcome {
    StageOutcome::skipped_as(OFF_REASON, OFF_RESULT)
}

pub fn run_brainshift(
    sub: &Subject,
    opts: &RunOptions,
    review: Option<&crate::checkreg::ReviewSetup>,
    cancel: Option<&AtomicBool>,
    tx: Option<&mpsc::Sender<RunEvent>>,
) -> PipelineResult<StageOutcome> {
    if !opts.brainshift {
        return Ok(off_outcome());
    }
    let Some(inputs) = resolve_inputs(sub, opts)? else {
        return Ok(StageOutcome::skipped_as(NO_POSTOP_REASON, NO_POSTOP_RESULT));
    };
    let reg =
        crate::reg_backend::choose_for_run(opts.backend_for(Stage::Coregister)).map_err(fail)?;
    run_with(
        sub,
        opts,
        &inputs,
        reg,
        &Config::default(),
        review,
        cancel,
        tx,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_with(
    sub: &Subject,
    opts: &RunOptions,
    inputs: &Inputs,
    mut reg: RegChoice,
    config: &Config,
    review: Option<&crate::checkreg::ReviewSetup>,
    cancel: Option<&AtomicBool>,
    tx: Option<&mpsc::Sender<RunEvent>>,
) -> PipelineResult<StageOutcome> {
    let mut current = opts.clone();
    while let Some(mask) =
        compute_once(sub, &current, inputs, &mut reg, config, review, cancel, tx)?
    {
        log(
            tx,
            format!(
                "dbsloc: note: brainshift: computing the correction again with the mask {}, as asked in the review",
                mask.as_str()
            ),
        );
        current.brainshift_mask = mask;
    }
    Ok(StageOutcome::done(format!(
        "ok:brainshift:{}:{}",
        current.brainshift_mask.as_str(),
        reg.resolution.as_str()
    )))
}

#[allow(clippy::too_many_arguments)]
fn compute_once(
    sub: &Subject,
    opts: &RunOptions,
    inputs: &Inputs,
    reg: &mut RegChoice,
    config: &Config,
    review: Option<&crate::checkreg::ReviewSetup>,
    cancel: Option<&AtomicBool>,
    tx: Option<&mpsc::Sender<RunEvent>>,
) -> PipelineResult<Option<BrainshiftMask>> {
    check_fine_masks(opts, &inputs.space)?;
    let ants = match reg.engine {
        None => Some(crate::stage_impl::require_binary(
            "antsRegistration",
            "brainshift",
        )?),
        Some(_) => None,
    };
    let prepared = prepare(inputs, opts, config.voxel_mm, cancel, tx)?;
    let schedule = Schedule::for_box(prepared.box_grid.size);
    let registered = match (reg.engine.as_deref(), ants.as_deref()) {
        (Some(engine), _) => {
            match register_native(
                engine,
                &prepared,
                &schedule,
                opts.ants_max_threads,
                cancel,
                tx,
            ) {
                Ok(r) => r,
                Err(PipelineError::Cancelled) => return Err(PipelineError::Cancelled),
                Err(e) if reg.requested == RegBackend::Auto => {
                    let exe = crate::stage_impl::require_binary("antsRegistration", "brainshift")
                        .map_err(|_| PipelineError::Message(e.to_string()))?;
                    let note = format!("{e}; the step runs on ANTs");
                    log(tx, format!("dbsloc: note: {note}"));
                    *reg = RegChoice {
                        requested: reg.requested,
                        resolution: Resolution::Ants { reason: Some(note) },
                        engine: None,
                    };
                    register_ants(sub, opts, &exe, &prepared, &schedule, cancel, tx)?
                }
                Err(e) => return Err(e),
            }
        }
        (None, Some(exe)) => register_ants(sub, opts, exe, &prepared, &schedule, cancel, tx)?,
        (None, None) => return Err(fail("no registration backend")),
    };
    if cancelled(cancel) {
        return Err(PipelineError::Cancelled);
    }
    let (instore, stored, matrix) = instore_and_matrix(&registered.total).map_err(fail)?;
    let converted = matrix_mat_bytes(&matrix).map_err(fail)?;
    write_outputs(
        sub,
        opts,
        inputs,
        &prepared,
        &stored,
        &instore,
        &converted,
        &matrix,
        reg,
        registered.extra,
        &schedule,
        cancel,
        tx,
    )?;
    if opts.checkreg {
        let paths = crate::checkreg::BrainshiftPaths {
            anat_moving: moving_image(sub, inputs.postop),
            anat_anchor: derivatives::brainshift_anchor_image(sub),
            anat_scrf: Some(scrf_image(sub, inputs.postop)),
            log_method: derivatives::brainshift_method_log(sub),
        };
        let gate = crate::checkreg::run_brainshift_checkreg(sub, opts, &paths, review, cancel, tx);
        if let Err(crate::checkreg::GateError::Recompute(mask)) = gate {
            crate::checkreg::set_approval(&paths.log_method, "brainshift", None, false, false)?;
            return Ok(Some(mask));
        }
        let synced = sync_switch(
            &paths.log_method,
            crate::checkreg::method_log_allows_continue(&paths.log_method),
        );
        gate.map_err(PipelineError::from)?;
        synced?;
    }
    Ok(None)
}

pub fn review_paths(sub: &Subject) -> Option<crate::checkreg::BrainshiftPaths> {
    let postop = [Postop::Ct, Postop::Mri]
        .into_iter()
        .find(|p| moving_image(sub, *p).is_file())?;
    Some(crate::checkreg::BrainshiftPaths {
        anat_moving: moving_image(sub, postop),
        anat_anchor: derivatives::brainshift_anchor_image(sub),
        anat_scrf: Some(scrf_image(sub, postop)),
        log_method: derivatives::brainshift_method_log(sub),
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReviewSummary {
    pub mask: Option<BrainshiftMask>,
    pub shift_mean_mm: Option<f64>,
    pub shift_max_mm: Option<f64>,
    pub mask_source: Option<MaskSource>,
    pub mask_dir: Option<PathBuf>,
}

pub fn review_summary(method_log: &Path) -> Option<ReviewSummary> {
    let rec: Value = serde_json::from_str(&std::fs::read_to_string(method_log).ok()?).ok()?;
    let shift = rec.get("shift_mm");
    let read = |k: &str| shift.and_then(|s| s.get(k)).and_then(Value::as_f64);
    Some(ReviewSummary {
        mask: recorded_mask(&rec),
        shift_mean_mm: read("mean"),
        shift_max_mm: read("max"),
        mask_source: rec
            .get("mask_source")
            .and_then(Value::as_str)
            .and_then(MaskSource::parse),
        mask_dir: rec
            .get("mask_files")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .and_then(|p| Path::new(p).parent())
            .map(Path::to_path_buf),
    })
}

fn moving_image(sub: &Subject, postop: Postop) -> PathBuf {
    match postop {
        Postop::Ct => derivatives::brainshift_moving_ct(sub),
        Postop::Mri => derivatives::brainshift_moving_mri(sub),
    }
}

fn scrf_image(sub: &Subject, postop: Postop) -> PathBuf {
    match postop {
        Postop::Ct => derivatives::brainshift_scrf_ct(sub),
        Postop::Mri => derivatives::brainshift_scrf_mri(sub),
    }
}

#[allow(clippy::too_many_arguments)]
fn write_outputs(
    sub: &Subject,
    opts: &RunOptions,
    inputs: &Inputs,
    prepared: &Prepared,
    stored: &AffineTransform,
    instore: &[u8],
    converted: &[u8],
    matrix: &Mat4,
    reg: &RegChoice,
    reg_extra: Map<String, Value>,
    schedule: &Schedule,
    cancel: Option<&AtomicBool>,
    tx: Option<&mpsc::Sender<RunEvent>>,
) -> PipelineResult<()> {
    let anchor_out = derivatives::brainshift_anchor_image(sub);
    let moving_out = moving_image(sub, inputs.postop);
    let scrf_out = scrf_image(sub, inputs.postop);
    let coarse_out = derivatives::brainshift_mask_image(sub, subcortical_mask::LEADDBS_COARSE_STEM);
    let fine_out = derivatives::brainshift_mask_image(sub, subcortical_mask::LEADDBS_FINE_STEM);
    let instore_out = derivatives::brainshift_transform(sub, "instore");
    let converted_out = derivatives::brainshift_transform(sub, "converted");
    let switch_out = derivatives::brainshift_transform(sub, "scrf");
    let inside = match opts.brainshift_mask {
        BrainshiftMask::None => None,
        BrainshiftMask::Coarse => prepared.masks.first().map(|(_, d)| d.as_slice()),
        BrainshiftMask::CoarseFine => prepared.masks.last().map(|(_, d)| d.as_slice()),
    };
    let (mean, max) = shift_stats(matrix, &prepared.grid, inside);
    if max > SHIFT_WARNING_MM {
        log(
            tx,
            format!(
                "dbsloc: warning: brainshift: the correction moves the subcortical region by up to {max:.1} mm (mean {mean:.1} mm); check it in the review"
            ),
        );
    }
    let mut extra = Map::new();
    extra.insert("mask".into(), json!(opts.brainshift_mask.as_str()));
    extra.insert(
        "mask_source".into(),
        json!(prepared.mask_source.map(MaskSource::as_str)),
    );
    extra.insert(
        "mask_files".into(),
        json!(prepared
            .mask_paths
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect::<Vec<_>>()),
    );
    extra.insert(
        "mask_sha256".into(),
        json!(prepared
            .mask_paths
            .iter()
            .map(|p| crate::sha256::file_sha256_hex(p).ok())
            .collect::<Vec<_>>()),
    );
    extra.insert("postop_modality".into(), json!(inputs.postop.as_str()));
    extra.insert(
        "moving".into(),
        json!(inputs
            .moving
            .iter()
            .map(|(_, p)| crate::stage_impl::file_name_of(p))
            .collect::<Vec<_>>()),
    );
    extra.insert(
        "anchor".into(),
        json!(crate::stage_impl::file_name_of(&inputs.anchor)),
    );
    extra.insert("anchor_modality".into(), json!(sub.anchor_modality));
    extra.insert("template_space".into(), json!(inputs.space));
    extra.insert("box".into(), prepared.box_grid.json());
    extra.insert("schedule".into(), schedule.json());
    extra.insert(
        "matrix_native_to_scrf_4x4".into(),
        json!(matrix.iter().map(|r| r.to_vec()).collect::<Vec<_>>()),
    );
    extra.insert(
        "shift_mm".into(),
        json!({"mean": round3(mean), "max": round3(max)}),
    );
    extra.extend(reg_extra);
    let mut mlog = method_log_base(
        opts.brainshift_mask.leaddbs_method(),
        reg.resolution.as_str(),
    );
    mlog.extend(crate::stage_impl::reg_record(reg, Some(extra)));
    let log_out = derivatives::brainshift_method_log(sub);
    let corrected = corrected_images(sub, inputs);
    let mut targets = vec![
        log_out.clone(),
        anchor_out.clone(),
        moving_out.clone(),
        scrf_out.clone(),
        coarse_out.clone(),
        fine_out.clone(),
        instore_out.clone(),
        converted_out.clone(),
        switch_out.clone(),
    ];
    let other_moving = match inputs.postop {
        Postop::Ct => [
            derivatives::brainshift_moving_mri(sub),
            derivatives::brainshift_scrf_mri(sub),
        ],
        Postop::Mri => [
            derivatives::brainshift_moving_ct(sub),
            derivatives::brainshift_scrf_ct(sub),
        ],
    };
    targets.extend(other_moving);
    targets.extend(corrected.iter().map(|c| c.target.clone()));
    for key in sub.coreg.anat_postop.keys() {
        targets.push(derivatives::coreg_brainshift_image(sub, key));
        targets.push(derivatives::norm_brainshift_image(sub, key, &inputs.space));
    }
    let mut seen = std::collections::HashSet::new();
    targets.retain(|t| seen.insert(t.clone()));
    for t in &targets {
        if let Some(parent) = t.parent() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let staged = Staged::new(targets)?;
    let body = || -> PipelineResult<()> {
        save_f32(&prepared.fixed, &staged.tmp(&anchor_out))?;
        save_f32(&prepared.moving, &staged.tmp(&moving_out))?;
        let chain = TransformChain::from_queue(vec![TransformElem::Affine(*stored)]);
        let scrf = resample_linear(&prepared.moving, &prepared.grid, &chain).map_err(fail)?;
        save_f32(&scrf, &staged.tmp(&scrf_out))?;
        for (name, data) in &prepared.masks {
            let out = if *name == "fine" {
                &fine_out
            } else {
                &coarse_out
            };
            save_mask(&prepared.box_grid, &prepared.grid, data, &staged.tmp(out))?;
        }
        crate::stage_impl::write_method_log(&staged.tmp(&log_out), mlog.clone())?;
        std::fs::write(staged.tmp(&instore_out), instore)?;
        std::fs::write(staged.tmp(&converted_out), converted)?;
        if !opts.checkreg {
            std::fs::write(staged.tmp(&switch_out), converted)?;
        }
        let forward = match &inputs.forward {
            Some(p) if corrected.iter().any(|c| c.template) => Some(read_chain(p)?),
            _ => None,
        };
        for c in &corrected {
            if cancelled(cancel) {
                return Err(PipelineError::Cancelled);
            }
            let src = crate::stage_impl::load_reg_volume(
                &c.source,
                "coregistered post-op image",
                "brainshift",
            )?;
            let target_grid = grid_of(&c.grid_of)?;
            let through = if c.template { forward.as_ref() } else { None };
            let out = corrected_image(&src, &target_grid, stored, through).map_err(fail)?;
            save_f32(&out, &staged.tmp(&c.target))?;
        }
        Ok(())
    };
    let lock = crate::stage_impl::stage_lock(sub, "brainshift");
    staged.finish(body(), Some(&lock))?;

    log(
        tx,
        format!(
            "[brainshift] correction computed: shift {mean:.2} mm mean, {max:.2} mm max{}",
            if opts.checkreg {
                "; it applies once approved"
            } else {
                "; applied (registration review off)"
            }
        ),
    );
    Ok(())
}

/// A point warp that applies the brain-shift matrix before `inner` (`specs/18` §7.2).
pub struct ScrfPointWarp<'a> {
    pub inner: Box<dyn crate::point_warp::PointWarp + 'a>,
    pub matrix: Mat4,
}

impl crate::point_warp::PointWarp for ScrfPointWarp<'_> {
    fn to_template(
        &self,
        pts: &[[f64; 3]],
    ) -> Result<Vec<[f64; 3]>, crate::point_warp::PointWarpError> {
        let moved: Vec<[f64; 3]> = pts.iter().map(|p| apply_ras(&self.matrix, *p)).collect();
        self.inner.to_template(&moved)
    }
}

fn as_xyz(v: &Value) -> Option<[f64; 3]> {
    let a = v.as_array()?;
    if a.len() < 3 {
        return None;
    }
    Some([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?])
}

fn moved_side(side: &Value, m: &Mat4) -> Value {
    let mut out = side.clone();
    let Some(obj) = out.as_object_mut() else {
        return out;
    };
    for field in ["coords_mm", "trajectory"] {
        if let Some(rows) = obj.get_mut(field).and_then(Value::as_array_mut) {
            for r in rows.iter_mut() {
                if let Some(p) = as_xyz(r) {
                    *r = json!(apply_ras(m, p));
                }
            }
        }
    }
    if let Some(markers) = obj.get_mut("markers").and_then(Value::as_object_mut) {
        for name in ["head", "tail", "x", "y"] {
            if let Some(v) = markers.get_mut(name) {
                if let Some(p) = as_xyz(v) {
                    *v = json!(apply_ras(m, p));
                }
            }
        }
    }
    let ht = obj
        .get("markers")
        .and_then(|mk| Some((as_xyz(mk.get("head")?)?, as_xyz(mk.get("tail")?)?)));
    if let Some((h, t)) = ht {
        let v = [t[0] - h[0], t[1] - h[1], t[2] - h[2]];
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if n > 1e-9 {
            obj.insert("trajvector".into(), json!([v[0] / n, v[1] / n, v[2] / n]));
        }
    }
    out
}

/// The `scrf` block of `reco` (`M` applied to every native point, `specs/18` §7.2) when
/// `correction` is set; without one the block is dropped. `meta.brainshift` records the state.
pub fn set_scrf_block(reco: &mut Value, correction: Option<&Correction>, mask: Option<&str>) {
    let Some(obj) = reco.as_object_mut() else {
        return;
    };
    match correction {
        Some(c) if obj.get("native").is_some_and(Value::is_object) => {
            let mut block = Map::new();
            if let Some(native) = obj.get("native").and_then(Value::as_object) {
                for key in crate::ct_recon::SIDE_KEYS {
                    if let Some(side) = native.get(key) {
                        block.insert(key.to_owned(), moved_side(side, &c.matrix));
                    }
                }
            }
            let mut rebuilt = Map::new();
            for (k, v) in std::mem::take(obj) {
                if k == "scrf" {
                    continue;
                }
                let after_native = k == "native";
                rebuilt.insert(k, v);
                if after_native {
                    rebuilt.insert("scrf".into(), Value::Object(block.clone()));
                }
            }
            *obj = rebuilt;
        }
        _ => {
            obj.remove("scrf");
        }
    }
    let meta = obj
        .entry("meta")
        .or_insert_with(|| Value::Object(Map::new()));
    if let Some(meta) = meta.as_object_mut() {
        meta.insert(
            "brainshift".into(),
            json!({
                "active": correction.is_some(),
                "transform_sha256": correction.map(|c| c.sha256.clone()),
                "mask": correction.and(mask),
            }),
        );
    }
}

pub fn subject_mask(sub: &Subject) -> Option<String> {
    std::fs::read_to_string(derivatives::brainshift_method_log(sub))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .as_ref()
        .and_then(recorded_mask)
        .map(|m| m.as_str().to_owned())
}

/// Recomputes the `scrf` block of a reconstruction from its native block with the subject's
/// current correction (orientation and manual-correction writes, `specs/18` §7.2).
pub fn sync_scrf_block(sub: &Subject, reco: &mut Value, log: &mut dyn FnMut(String)) {
    match active(sub) {
        Ok(c) => {
            let changed = reconstruction_state_change(sub, reco);
            let recorded = reco.pointer("/meta/brainshift").cloned();
            let mask = subject_mask(sub);
            set_scrf_block(reco, c.as_ref(), mask.as_deref());
            if let Some(why) = changed {
                if let Some(meta) = reco.get_mut("meta").and_then(Value::as_object_mut) {
                    match recorded {
                        Some(old) => meta.insert("brainshift".into(), old),
                        None => meta.remove("brainshift"),
                    };
                }
                log(format!(
                    "dbsloc: warning: {why}; the template block is not rebuilt here; run reconstruct again"
                ));
            }
        }
        Err(e) => log(format!("dbsloc: warning: {e}; the scrf block is left out")),
    }
}

/// The reason the reconstruction `reco` was built with another brain-shift state than the subject
/// has now (`specs/18` §7.2), `None` when it matches.
pub fn reconstruction_state_change(sub: &Subject, reco: &Value) -> Option<String> {
    let now = match active(sub) {
        Ok(c) => c,
        Err(e) => return Some(e),
    };
    let recorded = reco.get("meta").and_then(|m| m.get("brainshift"));
    let was_active = recorded
        .and_then(|b| b.get("active"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let was_sha = recorded
        .and_then(|b| b.get("transform_sha256"))
        .and_then(Value::as_str);
    match (&now, was_active) {
        (None, false) => None,
        (Some(c), true) if was_sha == Some(c.sha256.as_str()) => None,
        (None, true) => Some(
            "the brain-shift correction was switched off since the reconstruction was made"
                .to_owned(),
        ),
        (Some(_), false) => Some(
            "the brain-shift correction was switched on since the reconstruction was made"
                .to_owned(),
        ),
        (Some(_), true) => {
            Some("the brain-shift correction changed since the reconstruction was made".to_owned())
        }
    }
}

/// Why an approved `reconstruct` does not serve this run (`specs/18` §6, §8.1), or `Ok`.
pub fn reconstruction_matches_switch(sub: &Subject) -> Result<(), String> {
    let Some(reco) = std::fs::read_to_string(sub.reconstruction_json())
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
    else {
        return Ok(());
    };
    match reconstruction_state_change(sub, &reco) {
        Some(why) => Err(why),
        None => Ok(()),
    }
}

/// The warning a reader logs when the reconstruction was built with another brain-shift state
/// than the subject has now (`specs/18` §7.2), or `None`.
pub fn stale_state_warning(sub: &Subject, reco: &Value, reader: &str) -> Option<String> {
    reconstruction_state_change(sub, reco).map(|_| {
        format!(
            "dbsloc: warning: {reader}: the reconstruction was built with another brain-shift state than the subject has now; run reconstruct again"
        )
    })
}

/// The normalized post-op image the template-path reconstruction traces (`specs/18` §7.2, D8):
/// the `rec-brainshift` image of `plain` while a correction is active, else `plain`.
pub fn traced_norm_image(sub: &Subject, plain: PathBuf, log: &mut dyn FnMut(String)) -> PathBuf {
    if !matches!(active(sub), Ok(Some(_))) {
        return plain;
    }
    let key = sub
        .norm
        .anat_postop
        .iter()
        .find(|(_, p)| **p == plain)
        .map(|(k, _)| k.clone());
    let space = plain
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.split('_').find_map(|part| part.strip_prefix("space-")))
        .map(str::to_owned)
        .or_else(|| sub.norm.template_space.clone());
    let corrected = match (key, space) {
        (Some(k), Some(space)) => Some(derivatives::norm_brainshift_image(sub, &k, &space)),
        _ => None,
    };
    match corrected {
        Some(c) if c.is_file() => c,
        _ => {
            log(format!(
                "dbsloc: warning: reconstruct: the brain-shift correction is active but {} has no corrected (rec-brainshift) image; run brainshift again; the uncorrected image is traced",
                plain.display()
            ));
            plain
        }
    }
}

#[cfg(test)]
#[path = "brainshift_tests.rs"]
mod tests;

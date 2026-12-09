// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use fastwarp_reg::apply::{apply_chain, Interpolation};
use fastwarp_reg::landmark::{FitOptions, LandmarkField};
use fastwarp_reg::pyramid::SigmaUnits;
use fastwarp_reg::recipe::{SynMetric, SynRecipe, COHORT_CC_RADIUS};
use fastwarp_reg::stages::{InitialTransform, StagePlan};
use fastwarp_reg::transform::ants_io::{with_suffix, COMPOSITE_SUFFIX, INVERSE_COMPOSITE_SUFFIX};
use fastwarp_reg::transform::{CompositePair, DisplacementField, TransformChain, TransformElem};
use fastwarp_reg::{lps_to_ras, ras_to_lps, Grid, Volume};
use rayon::prelude::*;

use crate::bids::Subject;
use crate::derivatives;
use crate::error::{PipelineError, PipelineResult};
use crate::norm_refine::{
    fail, landmarks, merge_changes, norm_files, read_chain, read_record, Frame, Record,
    RecordChanges,
};
use crate::options::RunOptions;
use crate::stages::Stage;

pub const SNAP_MARGIN_MIN_MM: f64 = 30.0;
const CROP_EPS: f64 = 1e-6;
const ZERO_CORRECTION_MM: f64 = 1e-6;
const SPACING_TOL: f64 = 1e-6;
const CORRECTION_CHUNK: usize = 1 << 18;
pub const SNAP_WINSORIZE: (f32, f32) = (0.005, 0.995);
pub const SNAP_RANDOM_SEED: u32 = fastwarp_reg::linear::COHORT_RANDOM_SEED;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SnapMode {
    #[default]
    LastCorrection,
    AllCorrections,
}

impl SnapMode {
    pub fn as_str(self) -> &'static str {
        match self {
            SnapMode::LastCorrection => "last_correction",
            SnapMode::AllCorrections => "all_corrections",
        }
    }
}

pub fn quicksyn_syn_stage() -> SynRecipe {
    SynRecipe {
        gradient_step: 0.1,
        update_field_variance: 3.0,
        total_field_variance: 0.0,
        cc_radius: COHORT_CC_RADIUS,
        mi_bins: 32,
        channel_metrics: vec![SynMetric::Mattes],
        channel_weights: vec![1.0],
        iterations: vec![100, 100, 70, 50, 0],
        convergence_threshold: 1e-6,
        convergence_window: 10,
        shrink_factors: vec![10, 6, 4, 2, 1],
        smoothing_sigmas: vec![5.0, 3.0, 2.0, 1.0, 0.0],
        sigma_units: SigmaUnits::Voxels,
        fixed_mask: None,
        moving_mask: None,
    }
}

pub fn snap_plan() -> StagePlan {
    StagePlan {
        initial: InitialTransform::CentreOfMass,
        linear: Vec::new(),
        syn: vec![quicksyn_syn_stage()],
        winsorize: Some(SNAP_WINSORIZE),
        histogram_matching: false,
        linear_check: None,
    }
}

pub fn snap_mark(mode: SnapMode, previous_target: &[[f64; 3]]) -> Value {
    json!({"mode": mode.as_str(), "previous_target": previous_target})
}

#[derive(Debug, Clone, Copy)]
pub struct SnapImages<'a> {
    pub subject: &'a Path,
    pub template: &'a Path,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SnapMoved {
    pub index: usize,
    pub name: String,
    pub previous_target: Vec<[f64; 3]>,
    pub target: Vec<[f64; 3]>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SnapOutcome {
    pub mode: SnapMode,
    pub moved: Vec<SnapMoved>,
    pub engine: String,
    pub grid: [usize; 3],
    pub seconds: f64,
}

impl SnapOutcome {
    pub fn landmarks(&self) -> usize {
        self.moved.iter().map(|m| m.target.len()).sum()
    }

    pub fn apply(&self, changes: &mut RecordChanges) {
        for m in &self.moved {
            if let Some(c) = changes.corrections.get_mut(m.index) {
                c.target.clone_from(&m.target);
                c.snap = Some(snap_mark(self.mode, &m.previous_target));
            }
        }
    }
}

pub struct Registered {
    pub pair: CompositePair,
    pub engine: String,
}

pub type Register<'a> = dyn Fn(&StagePlan, &Volume<f64>, &Volume<f64>, Option<&AtomicBool>) -> PipelineResult<Registered>
    + 'a;

pub fn affected(record: &Record, mode: SnapMode) -> Vec<usize> {
    match mode {
        SnapMode::AllCorrections => (0..record.corrections.len())
            .filter(|i| record.corrections[*i].include && !record.corrections[*i].target.is_empty())
            .collect(),
        SnapMode::LastCorrection => record
            .corrections
            .iter()
            .rposition(|c| c.include && !c.target.is_empty())
            .into_iter()
            .collect(),
    }
}

pub fn crop_box(
    grid: &Grid,
    points_ras: &[[f64; 3]],
    margin_mm: f64,
) -> Option<([usize; 3], [usize; 3])> {
    if points_ras.is_empty() || !margin_mm.is_finite() {
        return None;
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in points_ras {
        let q = ras_to_lps(*p);
        for a in 0..3 {
            lo[a] = lo[a].min(q[a]);
            hi[a] = hi[a].max(q[a]);
        }
    }
    let mut ilo = [f64::INFINITY; 3];
    let mut ihi = [f64::NEG_INFINITY; 3];
    for corner in 0..8u8 {
        let c: [f64; 3] = std::array::from_fn(|a| {
            if corner & (1 << a) == 0 {
                lo[a] - margin_mm
            } else {
                hi[a] + margin_mm
            }
        });
        let idx = grid.point_to_index(c);
        for a in 0..3 {
            ilo[a] = ilo[a].min(idx[a]);
            ihi[a] = ihi[a].max(idx[a]);
        }
    }
    let size = grid.size();
    let mut start = [0usize; 3];
    let mut count = [0usize; 3];
    for a in 0..3 {
        let s = (ilo[a] + 0.5 - CROP_EPS).ceil().max(0.0);
        let e = (ihi[a] - 0.5 + CROP_EPS).floor().min(size[a] as f64 - 1.0);
        if !(s.is_finite() && e.is_finite()) || e < s {
            return None;
        }
        start[a] = s as usize;
        count[a] = (e - s) as usize + 1;
    }
    Some((start, count))
}

fn is_affine(chain: &TransformChain) -> bool {
    chain
        .queue()
        .iter()
        .all(|e| matches!(e, TransformElem::Affine(_)))
}

fn correction_is_zero(record: &Record) -> PipelineResult<bool> {
    Ok(landmarks(record)?
        .iter()
        .all(|l| (0..3).all(|a| (l.source[a] - l.target[a]).abs() < ZERO_CORRECTION_MM)))
}

pub fn hardened_spacing(moving: &Grid, fixed: &Grid) -> [f64; 3] {
    let floor = fixed
        .spacing()
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    moving.spacing().map(|s| {
        if s < floor * (1.0 - SPACING_TOL) {
            floor
        } else {
            s
        }
    })
}

pub fn folded_grid(subject: &Grid, to_world: &TransformChain) -> Option<Grid> {
    if !is_affine(to_world) {
        return None;
    }
    let origin = to_world.apply(subject.origin());
    let mut spacing = [0.0; 3];
    let mut direction = [[0.0; 3]; 3];
    for a in 0..3 {
        let mut idx = [0.0; 3];
        idx[a] = 1.0;
        let p = to_world.apply(subject.index_to_point(idx));
        let col: [f64; 3] = std::array::from_fn(|r| p[r] - origin[r]);
        let n = col.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !(n.is_finite() && n > 0.0) {
            return None;
        }
        spacing[a] = n;
        for r in 0..3 {
            direction[r][a] = col[r] / n;
        }
    }
    for a in 0..3 {
        for b in (a + 1)..3 {
            let dot: f64 = (0..3).map(|r| direction[r][a] * direction[r][b]).sum();
            if dot.abs() > 1e-6 {
                return None;
            }
        }
    }
    Grid::new(subject.size(), spacing, origin, direction).ok()
}

pub fn resampled_grid(
    subject: &Grid,
    to_world: &TransformChain,
    spacing: [f64; 3],
) -> PipelineResult<Grid> {
    let size = subject.size();
    let frame = Grid::new(size, spacing, subject.origin(), subject.direction())
        .map_err(|e| fail(format!("refine: the Snap image grid: {e}")))?;
    let positions = |a: usize| -> Vec<f64> {
        let n = size[a];
        std::iter::once(-0.5)
            .chain((0..n).map(|v| v as f64))
            .chain(std::iter::once(n as f64 - 0.5))
            .collect()
    };
    let axes: [Vec<f64>; 3] = std::array::from_fn(positions);
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for face in 0..3 {
        let (b, c) = ((face + 1) % 3, (face + 2) % 3);
        for side in [-0.5, size[face] as f64 - 0.5] {
            for &u in &axes[b] {
                for &v in &axes[c] {
                    let mut idx = [0.0; 3];
                    idx[face] = side;
                    idx[b] = u;
                    idx[c] = v;
                    let w = to_world.apply(subject.index_to_point(idx));
                    if !w.iter().all(|x| x.is_finite()) {
                        continue;
                    }
                    let q = frame.point_to_index(w);
                    for a in 0..3 {
                        lo[a] = lo[a].min(q[a]);
                        hi[a] = hi[a].max(q[a]);
                    }
                }
            }
        }
    }
    if !lo.iter().chain(hi.iter()).all(|v| v.is_finite()) {
        return Err(fail(
            "refine: Snap: the automatic transform maps the image to no finite point",
        ));
    }
    let count: [usize; 3] =
        std::array::from_fn(|a| ((hi[a] - lo[a] - CROP_EPS).ceil().max(1.0)) as usize);
    let origin = frame.index_to_point(lo.map(|v| v + 0.5));
    Grid::new(count, spacing, origin, subject.direction())
        .map_err(|e| fail(format!("refine: the Snap image grid: {e}")))
}

fn sub_grid(grid: &Grid, start: [usize; 3], count: [usize; 3]) -> PipelineResult<Grid> {
    let origin = grid.index_to_point(start.map(|v| v as f64));
    Grid::new(count, grid.spacing(), origin, grid.direction())
        .map_err(|e| fail(format!("refine: the Snap region: {e}")))
}

fn crop_volume(vol: &Volume<f64>, start: [usize; 3], grid: Grid) -> PipelineResult<Volume<f64>> {
    let src = vol.grid();
    let data: Vec<f64> = (0..grid.num_voxels())
        .map(|idx| {
            let [i, j, k] = grid.ijk(idx);
            vol.data()[src.linear_index(i + start[0], j + start[1], k + start[2])]
        })
        .collect();
    Volume::from_vec(grid, data).map_err(|e| fail(format!("refine: the Snap region: {e}")))
}

pub(crate) fn moving_chain(
    record: &Record,
    automatic: &TransformChain,
    grid: &Grid,
) -> PipelineResult<TransformChain> {
    let lms = landmarks(record)?;
    let mut chain = automatic.clone();
    if lms.is_empty() {
        return Ok(chain);
    }
    let (field, _) = LandmarkField::fit(&lms, &FitOptions::new(record.stiffness)).map_err(|e| {
        fail(format!(
            "refine: E_REFINE_solve: the landmark system has no finite solution ({e})"
        ))
    })?;
    chain.push(TransformElem::DisplacementField(correction_on(
        &field, grid,
    )?));
    Ok(chain)
}

fn correction_on(field: &LandmarkField, grid: &Grid) -> PipelineResult<DisplacementField> {
    let [nx, ny, nz] = grid.size();
    let plane = nx * ny;
    let slabs = (CORRECTION_CHUNK / plane.max(1)).clamp(1, nz.max(1));
    let mut data = vec![0.0f32; grid.num_voxels() * 3];
    data.par_chunks_mut(3 * plane * slabs)
        .enumerate()
        .try_for_each(|(chunk, out)| {
            let k0 = chunk * slabs;
            let nk = out.len() / (3 * plane);
            let origin = grid.index_to_point([0.0, 0.0, k0 as f64]);
            let part = Grid::new([nx, ny, nk], grid.spacing(), origin, grid.direction())
                .map_err(|e| e.to_string())?;
            let values = field.evaluate_grid(&part).map_err(|e| e.to_string())?;
            for (o, u) in out.as_chunks_mut::<3>().0.iter_mut().zip(values.data()) {
                *o = u.map(|v| v as f32);
            }
            Ok::<(), String>(())
        })
        .map_err(|e| fail(format!("refine: evaluating the correction: {e}")))?;
    DisplacementField::new(*grid, data)
        .map_err(|e| fail(format!("refine: evaluating the correction: {e}")))
}

fn load(path: &Path) -> PipelineResult<Volume<f64>> {
    Volume::<f32>::load_nifti(path)
        .map(|v| v.to_f64())
        .map_err(|e| fail(format!("refine: cannot read {}: {e}", path.display())))
}

pub(crate) struct Prepared {
    pub(crate) fixed: Volume<f64>,
    pub(crate) moving: Volume<f64>,
    pub(crate) affected: Vec<usize>,
}

pub(crate) fn prepare(
    record: &Record,
    mode: SnapMode,
    fixed: &Volume<f64>,
    moving_source: &Volume<f64>,
    automatic: &TransformChain,
    to_world: &TransformChain,
) -> PipelineResult<Prepared> {
    let affected = affected(record, mode);
    let Some(&last) = affected.last() else {
        return Err(fail(
            "refine: Snap needs an included correction; add one with a tool or include one first",
        ));
    };
    let full = *fixed.grid();
    let spacing = hardened_spacing(moving_source.grid(), &full);
    let keeps_spacing = spacing == moving_source.grid().spacing();
    let folded = if keeps_spacing && is_affine(automatic) && correction_is_zero(record)? {
        folded_grid(moving_source.grid(), to_world)
    } else {
        None
    };
    let hardened = match folded {
        Some(g) => g,
        None => resampled_grid(moving_source.grid(), to_world, spacing)?,
    };
    let (fixed, grid, start) = match mode {
        SnapMode::AllCorrections => (fixed.clone(), hardened, [0; 3]),
        SnapMode::LastCorrection => {
            let c = &record.corrections[last];
            let margin = c.radius_mm.max(SNAP_MARGIN_MIN_MM);
            let outside = || {
                fail(format!(
                    "refine: Snap: the correction {} lies outside the image",
                    c.name
                ))
            };
            let (fs, fc) = crop_box(&full, &c.target, margin).ok_or_else(outside)?;
            let (ms, mc) = crop_box(&hardened, &c.target, margin).ok_or_else(outside)?;
            let fgrid = sub_grid(&full, fs, fc)?;
            (
                crop_volume(fixed, fs, fgrid)?,
                sub_grid(&hardened, ms, mc)?,
                ms,
            )
        }
    };
    let moving = if folded.is_some() {
        crop_volume(moving_source, start, grid)?
    } else {
        let chain = moving_chain(record, automatic, &grid)?;
        apply_chain(moving_source, &grid, &chain, Interpolation::Linear, 0.0)
            .map_err(|e| fail(format!("refine: resampling the Snap image: {e}")))?
    };
    Ok(Prepared {
        fixed,
        moving,
        affected,
    })
}

pub(crate) fn moved_targets(
    record: &Record,
    affected: &[usize],
    inverse: &TransformChain,
) -> PipelineResult<Vec<SnapMoved>> {
    affected
        .iter()
        .map(|&i| {
            let c = &record.corrections[i];
            let target = c
                .target
                .iter()
                .map(|t| {
                    let p = lps_to_ras(inverse.apply(ras_to_lps(*t)));
                    if p.iter().all(|v| v.is_finite()) {
                        Ok(p)
                    } else {
                        Err(fail(format!(
                            "refine: E_REG_BACKEND: Snap moved a target of {} to a point that is not finite",
                            c.name
                        )))
                    }
                })
                .collect::<PipelineResult<Vec<_>>>()?;
            Ok(SnapMoved {
                index: i,
                name: c.name.clone(),
                previous_target: c.target.clone(),
                target,
            })
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn snap_with(
    sub: &Subject,
    opts: &RunOptions,
    changes: &RecordChanges,
    mode: SnapMode,
    images: SnapImages<'_>,
    cancel: Option<&AtomicBool>,
    register: &Register<'_>,
) -> PipelineResult<SnapOutcome> {
    let started = Instant::now();
    let files = norm_files(sub, opts)?;
    let existing = read_record(&derivatives::refinement_record(sub))?;
    let record = merge_changes(existing.as_ref(), changes, &files.space);
    let (fwd, inv) = if files.refined() {
        (&files.auto_forward, &files.auto_inverse)
    } else {
        (&files.forward, &files.inverse)
    };
    let (fixed_path, moving_path, automatic, to_world) = match record.frame {
        Frame::Template => (
            images.template,
            images.subject,
            read_chain(fwd)?,
            read_chain(inv)?,
        ),
        Frame::Native => (
            images.subject,
            images.template,
            read_chain(inv)?,
            read_chain(fwd)?,
        ),
    };
    let fixed = load(fixed_path)?;
    let moving_source = load(moving_path)?;
    let prepared = prepare(&record, mode, &fixed, &moving_source, &automatic, &to_world)?;
    drop((fixed, moving_source, automatic, to_world));
    let grid = prepared.fixed.grid().size();
    let out = register(&snap_plan(), &prepared.fixed, &prepared.moving, cancel)?;
    let moved = moved_targets(&record, &prepared.affected, &out.pair.inverse)?;
    Ok(SnapOutcome {
        mode,
        moved,
        engine: out.engine,
        grid,
        seconds: started.elapsed().as_secs_f64(),
    })
}

pub fn snap_ants_argv(exe: &Path, fixed: &Path, moving: &Path, prefix: &Path) -> Vec<String> {
    let f = fixed.to_string_lossy().into_owned();
    let m = moving.to_string_lossy().into_owned();
    let (lo, hi) = SNAP_WINSORIZE;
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
        "0".into(),
        "--winsorize-image-intensities".into(),
        format!("[{lo},{hi}]"),
        "--random-seed".into(),
        SNAP_RANDOM_SEED.to_string(),
        "--write-composite-transform".into(),
        "1".into(),
        "--collapse-output-transforms".into(),
        "1".into(),
        "--initial-moving-transform".into(),
        format!("[{f},{m},1]"),
    ];
    a.extend(quicksyn_syn_stage().to_ants_args(&[(&f, &m)]));
    a
}

fn save_f32(vol: &Volume<f64>, path: &Path) -> PipelineResult<()> {
    let data: Vec<f32> = vol.data().iter().map(|v| *v as f32).collect();
    Volume::from_vec(*vol.grid(), data)
        .and_then(|v| v.save_nifti(path))
        .map_err(|e| fail(format!("refine: cannot write {}: {e}", path.display())))
}

fn register_ants(
    sub: &Subject,
    opts: &RunOptions,
    fixed: &Volume<f64>,
    moving: &Volume<f64>,
    cancel: Option<&AtomicBool>,
) -> PipelineResult<Registered> {
    let exe = crate::stage_impl::require_binary("antsRegistration", "refine")?;
    let dir = derivatives::refinement_record(sub)
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(std::env::temp_dir);
    let work: PathBuf = dir.join(format!(
        "{}snap-{}",
        crate::outputs::PARTIAL_PREFIX,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work)?;
    let run = || -> PipelineResult<Registered> {
        let f = work.join("fixed.nii.gz");
        let m = work.join("moving.nii.gz");
        save_f32(fixed, &f)?;
        save_f32(moving, &m)?;
        let prefix = work.join("snap_");
        let argv = snap_ants_argv(&exe, &f, &m, &prefix);
        let mut cmd = crate::stage_impl::command_from(&argv, opts);
        crate::stage_impl::spawn_logged(&mut cmd, "refine", cancel, None).map_err(|e| match e {
            PipelineError::ToolFailed { code, .. } => fail(format!(
                "refine: E_REG_BACKEND: Snap: antsRegistration failed with {code}"
            )),
            other => other,
        })?;
        Ok(Registered {
            pair: CompositePair {
                forward: read_chain(&with_suffix(&prefix, COMPOSITE_SUFFIX))?,
                inverse: read_chain(&with_suffix(&prefix, INVERSE_COMPOSITE_SUFFIX))?,
            },
            engine: "ants".to_owned(),
        })
    };
    let out = run();
    let _ = std::fs::remove_dir_all(&work);
    out
}

pub(crate) fn snap_capacity_gate(
    requested: crate::reg_backend::RegBackend,
    fixed_dims: [usize; 3],
    moving_dims: [usize; 3],
    caps: Option<&fastwarp_gpu::CapacityCaps>,
) -> Result<bool, String> {
    let Some(caps) = caps else {
        return Ok(false);
    };
    match fastwarp_gpu::plan_capacity_pair(fixed_dims, moving_dims, 1, caps) {
        Ok(_) => Ok(false),
        Err(_) if requested == crate::reg_backend::RegBackend::Auto => Ok(true),
        Err(e) => Err(format!(
            "the GPU cannot hold the Snap images (fixed {fixed_dims:?}, moving {moving_dims:?} voxels): {e}; \
             use the mode Last correction, which registers a region around the last correction, \
             or set the normalization backend to auto or ants so that Snap runs on antsRegistration"
        )),
    }
}

pub fn snap_changes(
    sub: &Subject,
    opts: &RunOptions,
    changes: &RecordChanges,
    mode: SnapMode,
    images: SnapImages<'_>,
    cancel: Option<&AtomicBool>,
) -> PipelineResult<SnapOutcome> {
    let choice = crate::reg_backend::choose_for_run(opts.backend_for(Stage::Normalize))
        .map_err(|e| fail(format!("refine: {e}")))?;
    let register = |plan: &StagePlan,
                    fixed: &Volume<f64>,
                    moving: &Volume<f64>,
                    cancel: Option<&AtomicBool>|
     -> PipelineResult<Registered> {
        let Some(engine) = choice.engine.as_deref() else {
            return register_ants(sub, opts, fixed, moving, cancel);
        };
        let caps = engine.capacity_caps();
        match snap_capacity_gate(
            choice.requested,
            fixed.grid().size(),
            moving.grid().size(),
            caps.as_ref(),
        ) {
            Ok(true) => return register_ants(sub, opts, fixed, moving, cancel),
            Ok(false) => {}
            Err(e) => return Err(fail(format!("refine: E_REG_BACKEND: Snap: {e}"))),
        }
        let out = crate::reg_backend::with_worker_threads(opts.ants_max_threads, || {
            engine.register_stages_cancellable(
                plan,
                std::slice::from_ref(fixed),
                std::slice::from_ref(moving),
                None,
                cancel,
            )
        })
        .map_err(|e| fail(format!("refine: E_REG_BACKEND: {e}")))?
        .map_err(|e| {
            crate::reg_backend::cancelled_or(e, |e| {
                fail(format!(
                    "refine: E_REG_BACKEND: Snap on {} failed: {e}",
                    engine.label()
                ))
            })
        })?;
        Ok(Registered {
            pair: out.pair,
            engine: engine.label(),
        })
    };
    let out = snap_with(sub, opts, changes, mode, images, cancel, &register);
    if choice.engine.is_some() {
        crate::reg_backend::release_idle_gpu_memory();
    }
    out
}

#[cfg(test)]
#[path = "norm_snap_tests.rs"]
mod tests;

// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use fastwarp_reg::apply::{apply_chain, Interpolation};
use fastwarp_reg::dense_field::{invert_field, jacobian_stats, InversionOptions};
use fastwarp_reg::landmark::{FitOptions, Landmark, LandmarkField, SolverPath};
use fastwarp_reg::transform::{
    read_transform_file, write_transform_file, AffineTransform, TransformChain, TransformElem,
};
use fastwarp_reg::{lps_to_ras, ras_to_lps, Grid, MaskVolume, Volume};

use crate::bids::Subject;
use crate::derivatives;
use crate::error::{PipelineError, PipelineResult};
use crate::invalidate::{invalidate_dependents_as, invalidate_from, Invalidation};
use crate::locks::{stage_approval_path, write_approval};
use crate::options::RunOptions;
use crate::outputs::Staged;
use crate::protocol::StageOutcome;
use crate::stages::Stage;

pub const RECORD_VERSION: u64 = 1;
pub const RADIUS_MIN_MM: f64 = 1.0;
pub const RADIUS_MAX_MM: f64 = 50.0;
pub const STIFFNESS_DEFAULT: f64 = 0.1;
pub const STIFFNESS_MAX: f64 = 20.0;
pub const FIELD_SPACING_DEFAULT_MM: f64 = 2.0;
pub const FIELD_SPACING_RANGE_MM: (f64, f64) = (0.5, 10.0);
pub const STORED_GRID_MIN_MM: f64 = 1.0;
pub const KINDS: [&str; 7] = [
    "smudge", "draw", "point", "shrink", "expand", "fixed", "imported",
];

pub const OFF_REASON: &str =
    "Refine normalization is off (name refine in --stages or set refine_normalization)";
pub const OFF_RESULT: &str = "skip:refine: off";
pub const NEEDS_APP_REASON: &str =
    "Refine normalization is interactive and runs in the application (specs/19 §7.1)";
pub const NEEDS_APP_RESULT: &str =
    "skip:refine: needs the application (apply a saved refinement with dbsloc norm refine)";

pub fn off_outcome() -> StageOutcome {
    StageOutcome::skipped_as(OFF_REASON, OFF_RESULT)
}

pub fn stage_outcome(opts: &RunOptions) -> StageOutcome {
    if opts.refine_normalization {
        StageOutcome::skipped_as(NEEDS_APP_REASON, NEEDS_APP_RESULT)
    } else {
        off_outcome()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateRequest {
    pub bids_dir: PathBuf,
    pub output_dir: Option<PathBuf>,
    pub subj_id: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum GateOutcome {
    Saved { corrections: usize, frame: Frame },
    NoChange,
    Deferred,
    Cancelled,
    Failed(String),
}

pub type RefineHook =
    dyn Fn(&GateRequest, Option<&std::sync::atomic::AtomicBool>) -> GateOutcome + Send + Sync;

pub const NO_CHANGE_RESULT: &str = "skip:refine: no change";
pub const DEFERRED_RESULT: &str =
    "skip:refine: review after all subjects (open Refine normalization for this subject when the run has finished)";

pub fn saved_result(corrections: usize, frame: Frame) -> String {
    format!("ok:refine:{corrections}:{}", frame.as_str())
}

pub fn run_stage(
    sub: &Subject,
    opts: &RunOptions,
    hook: Option<&RefineHook>,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> PipelineResult<StageOutcome> {
    if !opts.refine_normalization {
        return Ok(off_outcome());
    }
    let Some(hook) = hook else {
        return Ok(stage_outcome(opts));
    };
    norm_files(sub, opts)?;
    let request = GateRequest {
        bids_dir: opts.bids_dir.clone(),
        output_dir: opts.output_dir.clone(),
        subj_id: sub.subj_id.clone(),
    };
    match hook(&request, cancel) {
        GateOutcome::Saved { corrections, frame } => {
            Ok(StageOutcome::done(saved_result(corrections, frame)))
        }
        GateOutcome::NoChange => Ok(StageOutcome::skipped_as(
            "Refine normalization was closed without changes",
            NO_CHANGE_RESULT,
        )),
        GateOutcome::Deferred => Ok(StageOutcome::skipped_as(
            "Refine normalization waits until the run of several subjects has finished",
            DEFERRED_RESULT,
        )),
        GateOutcome::Cancelled => Err(PipelineError::Cancelled),
        GateOutcome::Failed(msg) => Err(fail(format!("refine: {msg}"))),
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ViewImage {
    pub key: String,
    pub label: String,
    pub path: PathBuf,
}

#[derive(Debug, Clone, Serialize)]
pub struct ViewRequest {
    pub subj_id: String,
    pub dataset_root: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_dir: Option<PathBuf>,
    pub space: String,
    pub frame: Frame,
    pub forward_xfm: PathBuf,
    pub inverse_xfm: PathBuf,
    pub template_nii: PathBuf,
    pub anchor_nii: Option<PathBuf>,
    pub record: Option<Record>,
    pub subject_images: Vec<ViewImage>,
    pub template_images: Vec<ViewImage>,
    pub atlas_sets: Vec<Value>,
}

fn view_image(key: &str, label: String, path: &Path) -> Option<ViewImage> {
    path.is_file().then(|| ViewImage {
        key: key.to_owned(),
        label,
        path: path.to_path_buf(),
    })
}

pub fn view_request(sub: &Subject, opts: &RunOptions) -> PipelineResult<ViewRequest> {
    let files = norm_files(sub, opts)?;
    let record = read_record(&derivatives::refinement_record(sub))?;
    let (forward_xfm, inverse_xfm) = if files.refined() {
        (files.auto_forward.clone(), files.auto_inverse.clone())
    } else {
        (files.forward.clone(), files.inverse.clone())
    };
    let anchor = sub.anchor_in_use().filter(|p| p.is_file());
    let mut subject_images = Vec::new();
    if let Some(a) = anchor.as_deref() {
        subject_images.extend(view_image(
            &sub.anchor_modality,
            format!("{} (pre-op)", sub.anchor_modality),
            a,
        ));
    }
    for (key, path) in sub.coreg.anat_preop.iter() {
        if key != &sub.anchor_modality {
            subject_images.extend(view_image(key, format!("{key} (pre-op)"), path));
        }
    }
    for (key, path) in sub.coreg.anat_postop.iter() {
        subject_images.extend(view_image(key, format!("{key} (post-op)"), path));
    }
    if subject_images.is_empty() {
        return Err(fail(
            "refine: E_REFINE_norm: the subject has no pre-op anchor image to show".to_owned(),
        ));
    }
    let mut template_images = vec![ViewImage {
        key: "T1w".to_owned(),
        label: "Template T1w".to_owned(),
        path: files.template.clone(),
    }];
    let t2 = crate::stage_impl::read_norm_channels(sub)
        .and_then(|rec| crate::stage_impl::recorded_template(&rec, 1))
        .filter(|p| p.is_file() && p != &files.template)
        .or_else(|| {
            files
                .template
                .parent()
                .map(|d| d.join("t2.nii.gz"))
                .filter(|p| p.is_file())
        });
    if let Some(t2) = t2 {
        template_images.push(ViewImage {
            key: "T2w".to_owned(),
            label: "Template T2w".to_owned(),
            path: t2,
        });
    }
    let atlas_sets =
        crate::atlas_catalog::atlas_lead_sets_json(&crate::atlas_catalog::discover_atlas_sets(
            opts.leaddbs_atlases_dir.as_deref(),
            &mut |_| {},
        ));
    Ok(ViewRequest {
        subj_id: sub.subj_id.clone(),
        dataset_root: opts.bids_dir.clone(),
        output_dir: opts.output_dir.clone(),
        space: files.space.clone(),
        frame: record.as_ref().map_or(Frame::Template, |r| r.frame),
        forward_xfm,
        inverse_xfm,
        template_nii: files.template.clone(),
        anchor_nii: anchor,
        record,
        subject_images,
        template_images,
        atlas_sets,
    })
}

pub fn convert_changes(
    sub: &Subject,
    opts: &RunOptions,
    changes: &RecordChanges,
    to: Frame,
) -> PipelineResult<RecordChanges> {
    let files = norm_files(sub, opts)?;
    let (forward, inverse) = if files.refined() {
        (&files.auto_forward, &files.auto_inverse)
    } else {
        (&files.forward, &files.inverse)
    };
    let record = merge_changes(None, changes, &files.space);
    let converted = convert_frame(&record, to, &read_chain(forward)?, &read_chain(inverse)?)?;
    Ok(RecordChanges {
        frame: converted.frame,
        stiffness: converted.stiffness,
        field_spacing_mm: converted.field_spacing_mm,
        corrections: converted.corrections,
        converted_from: (changes.frame != to).then_some(changes.frame),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefineState {
    Applied,
    Reverted,
    ReapplyFailed,
}

impl RefineState {
    pub fn as_str(self) -> &'static str {
        match self {
            RefineState::Applied => "applied",
            RefineState::Reverted => "reverted",
            RefineState::ReapplyFailed => "reapply_failed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Frame {
    #[default]
    Template,
    Native,
}

impl Frame {
    pub fn as_str(self) -> &'static str {
        match self {
            Frame::Template => "template",
            Frame::Native => "native",
        }
    }
}

fn included() -> bool {
    true
}

fn default_stiffness() -> f64 {
    STIFFNESS_DEFAULT
}

fn default_spacing() -> f64 {
    FIELD_SPACING_DEFAULT_MM
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Correction {
    pub name: String,
    pub kind: String,
    pub radius_mm: f64,
    #[serde(default = "included")]
    pub include: bool,
    pub source: Vec<[f64; 3]>,
    pub target: Vec<[f64; 3]>,
    #[serde(default)]
    pub snap: Option<Value>,
    #[serde(default)]
    pub created: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub version: u64,
    #[serde(default)]
    pub state: Option<RefineState>,
    #[serde(default)]
    pub frame: Frame,
    #[serde(default)]
    pub space: Option<String>,
    #[serde(default = "default_stiffness")]
    pub stiffness: f64,
    #[serde(default = "default_spacing")]
    pub field_spacing_mm: f64,
    pub corrections: Vec<Correction>,
    #[serde(default)]
    pub base: Option<Value>,
    #[serde(default)]
    pub applied: Option<Value>,
    #[serde(default)]
    pub reapplied: Option<Value>,
    #[serde(default)]
    pub imported_from: Option<Value>,
    #[serde(default)]
    pub exported: Option<Value>,
    #[serde(default)]
    pub software: Option<Value>,
}

impl Record {
    pub fn included(&self) -> impl Iterator<Item = &Correction> {
        self.corrections.iter().filter(|c| c.include)
    }

    pub fn landmark_count(&self) -> usize {
        self.included().map(|c| c.target.len()).sum()
    }

    pub fn snapped(&self) -> usize {
        self.included()
            .filter(|c| c.snap.as_ref().is_some_and(|s| !s.is_null()))
            .count()
    }
}

pub(crate) fn fail(message: impl Into<String>) -> PipelineError {
    PipelineError::Message(message.into())
}

fn record_error(path: &Path, reason: impl std::fmt::Display) -> PipelineError {
    fail(format!(
        "refine: E_REFINE_record: cannot read {}: {reason}",
        path.display()
    ))
}

fn solve_error(detail: impl std::fmt::Display) -> PipelineError {
    fail(format!(
        "refine: E_REFINE_solve: the landmark system has no finite solution ({detail})"
    ))
}

fn no_norm(space: &str) -> PipelineError {
    fail(format!(
        "refine: E_REFINE_norm: no normalization of this subject for template {space} (run normalize first)"
    ))
}

fn method_error() -> PipelineError {
    fail("refine: E_REFINE_method: the normalization has no deformable part; refinement needs one")
}

pub fn read_record(path: &Path) -> PipelineResult<Option<Record>> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(record_error(path, e)),
    };
    let record: Record = serde_json::from_slice(&bytes).map_err(|e| record_error(path, e))?;
    if record.version != RECORD_VERSION {
        return Err(record_error(
            path,
            format!(
                "version {} is not supported (expected {RECORD_VERSION})",
                record.version
            ),
        ));
    }
    Ok(Some(record))
}

pub(crate) fn record_bytes(record: &Record) -> PipelineResult<Vec<u8>> {
    let text = serde_json::to_string_pretty(record)?;
    Ok((text + "\n").into_bytes())
}

pub fn landmarks(record: &Record) -> PipelineResult<Vec<Landmark>> {
    if !(0.0..=STIFFNESS_MAX).contains(&record.stiffness) {
        return Err(fail(format!(
            "refine: E_REFINE_record: stiffness {} outside 0–{STIFFNESS_MAX}",
            record.stiffness
        )));
    }
    let (lo, hi) = FIELD_SPACING_RANGE_MM;
    if !(lo..=hi).contains(&record.field_spacing_mm) {
        return Err(fail(format!(
            "refine: E_REFINE_record: field spacing {} mm outside {lo}–{hi} mm",
            record.field_spacing_mm
        )));
    }
    let mut out = Vec::new();
    for c in &record.corrections {
        if !KINDS.contains(&c.kind.as_str()) {
            return Err(fail(format!(
                "refine: E_REFINE_record: correction {}: unknown kind {:?} (one of {})",
                c.name,
                c.kind,
                KINDS.join(", ")
            )));
        }
        if c.source.len() != c.target.len() {
            return Err(fail(format!(
                "refine: E_REFINE_landmarks: correction {} has {} source and {} target points",
                c.name,
                c.source.len(),
                c.target.len()
            )));
        }
        if !(RADIUS_MIN_MM..=RADIUS_MAX_MM).contains(&c.radius_mm) {
            return Err(fail(format!(
                "refine: E_REFINE_landmarks: correction {}: radius {} mm outside 1–50 mm",
                c.name, c.radius_mm
            )));
        }
        if !c.include {
            continue;
        }
        out.extend(c.source.iter().zip(&c.target).map(|(s, t)| Landmark {
            target: ras_to_lps(*t),
            source: ras_to_lps(*s),
            radius: c.radius_mm,
        }));
    }
    Ok(out)
}

pub fn stored_grid(template: &Grid) -> PipelineResult<Grid> {
    let spacing = template.spacing();
    let voxel = spacing
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .max(STORED_GRID_MIN_MM);
    let (size, _) = crate::resample::resampled_grid(template.size(), spacing, voxel);
    Grid::new(size, [voxel; 3], template.origin(), template.direction())
        .map_err(|e| fail(format!("refine: the stored grid: {e}")))
}

fn has_field(chain: &TransformChain) -> bool {
    chain
        .queue()
        .iter()
        .any(|e| matches!(e, TransformElem::DisplacementField(_)))
}

fn finite3(v: &[f64; 3]) -> bool {
    v.iter().all(|x| x.is_finite())
}

pub struct CorrectionFit {
    pub forward: TransformChain,
    pub inverse: TransformChain,
    pub report: Map<String, Value>,
    pub folded_mm3: f64,
    pub jacobian_min: f64,
    pub not_inverted_voxels: usize,
    pub max_residual_mm: f64,
}

impl CorrectionFit {
    pub fn warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.folded_mm3 > 0.0 || self.jacobian_min <= 0.0 {
            out.push(format!(
                "dbsloc: warning: refine: the correction folds the image in {:.1} mm³ (minimum Jacobian {:.3}); check it in Refine normalization",
                self.folded_mm3, self.jacobian_min
            ));
        }
        if self.not_inverted_voxels > 0 {
            out.push(format!(
                "dbsloc: warning: refine: the inverse of the correction misses by up to {:.2} mm at {} voxels; points there map less precisely",
                self.max_residual_mm, self.not_inverted_voxels
            ));
        }
        out
    }
}

fn round6(v: f64) -> Value {
    if v.is_finite() {
        json!((v * 1e6).round() / 1e6)
    } else {
        Value::Null
    }
}

pub fn fit_correction(
    auto_forward: &TransformChain,
    auto_inverse: &TransformChain,
    record: &Record,
    frame_grid: &Grid,
    mask: Option<&MaskVolume>,
) -> PipelineResult<CorrectionFit> {
    if !has_field(auto_forward) || !has_field(auto_inverse) {
        return Err(method_error());
    }
    let landmarks = landmarks(record)?;
    let started = Instant::now();
    let (field, report) =
        LandmarkField::fit(&landmarks, &FitOptions::new(record.stiffness)).map_err(solve_error)?;
    if !field.coefficients().iter().all(finite3) {
        return Err(solve_error("coefficients that are not finite"));
    }
    let fit_s = started.elapsed().as_secs_f64();
    let t = Instant::now();
    let grid = stored_grid(frame_grid)?;
    let u = field
        .evaluate_grid(&grid)
        .map_err(|e| fail(format!("refine: evaluating the correction: {e}")))?;
    if !u.data().iter().all(finite3) {
        return Err(solve_error("a field that is not finite"));
    }
    let evaluate_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let jac = jacobian_stats(&u, mask)
        .map_err(|e| fail(format!("refine: the Jacobian of the correction: {e}")))?;
    let jacobian_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let (v, inversion) = invert_field(&u, None, &InversionOptions::default()).map_err(|e| {
        fail(format!(
            "refine: E_REG_BACKEND: inverting the correction: {e}"
        ))
    })?;
    let inverse_s = t.elapsed().as_secs_f64();
    let c = u
        .to_displacement_field()
        .map_err(|e| fail(format!("refine: the correction field: {e}")))?;
    let ci = v
        .to_displacement_field()
        .map_err(|e| fail(format!("refine: the inverse correction field: {e}")))?;
    drop((u, v));
    let mut forward = auto_forward.clone();
    let mut inverse = auto_inverse.clone();
    match record.frame {
        Frame::Template => {
            forward.push(TransformElem::DisplacementField(c));
            inverse.prepend(TransformElem::DisplacementField(ci));
        }
        Frame::Native => {
            forward.prepend(TransformElem::DisplacementField(ci));
            inverse.push(TransformElem::DisplacementField(c));
        }
    }
    let path = match report.path {
        SolverPath::Empty => "empty",
        SolverPath::Cholesky => "cholesky",
        SolverPath::PseudoInverse => "pseudo_inverse",
    };
    let mut out = Map::new();
    out.insert(
        "stored_grid".into(),
        json!({
            "frame": record.frame.as_str(),
            "dims": grid.size(),
            "voxel_mm": grid.spacing()[0],
            "origin_ras": lps_to_ras(grid.origin()),
        }),
    );
    out.insert(
        "solver".into(),
        json!({
            "landmarks": report.landmarks,
            "rank": report.rank,
            "dropped": report.dropped_singular_values,
            "condition": round6(report.condition),
            "path": path,
        }),
    );
    out.insert(
        "jacobian".into(),
        json!({
            "min": round6(jac.min),
            "folded_voxels": jac.folded_voxels,
            "folded_mm3": round6(jac.folded_volume_mm3),
            "compressed_voxels": jac.compressed_voxels,
            "voxels": jac.voxels,
        }),
    );
    out.insert(
        "inverse_residual_mm".into(),
        json!({
            "mean": round6(inversion.mean_residual_mm),
            "max": round6(inversion.max_residual_mm),
            "not_inverted_voxels": inversion.failed_voxels,
        }),
    );
    out.insert(
        "timings".into(),
        json!({
            "fit_s": fit_s,
            "evaluate_s": evaluate_s,
            "jacobian_s": jacobian_s,
            "inverse_s": inverse_s,
        }),
    );
    Ok(CorrectionFit {
        forward,
        inverse,
        report: out,
        folded_mm3: jac.folded_volume_mm3,
        jacobian_min: if jac.voxels == 0 { 1.0 } else { jac.min },
        not_inverted_voxels: inversion.failed_voxels,
        max_residual_mm: inversion.max_residual_mm,
    })
}

pub fn automatic_composites(sub: &Subject) -> Option<(PathBuf, PathBuf)> {
    let space = sub.norm.template_space.as_deref()?;
    let forward = derivatives::norm_forward_automatic(sub, space);
    let inverse = derivatives::norm_inverse_automatic(sub, space);
    (forward.is_file() && inverse.is_file()).then_some((forward, inverse))
}

pub fn automatic_or_plain(sub: &Subject) -> (Option<PathBuf>, Option<PathBuf>) {
    match automatic_composites(sub) {
        Some((f, i)) => (Some(f), Some(i)),
        None => (
            sub.norm.transform_forward.clone(),
            sub.norm.transform_inverse.clone(),
        ),
    }
}

pub fn lock_inputs(sub: &Subject) -> Vec<PathBuf> {
    let (f, i) = automatic_or_plain(sub);
    let mut out: Vec<PathBuf> = f.into_iter().chain(i).collect();
    let record = derivatives::refinement_record(sub);
    if record.is_file() {
        out.push(record);
    }
    out
}

pub(crate) struct NormFiles {
    pub(crate) space: String,
    pub(crate) template: PathBuf,
    pub(crate) forward: PathBuf,
    pub(crate) inverse: PathBuf,
    pub(crate) auto_forward: PathBuf,
    pub(crate) auto_inverse: PathBuf,
    pub(crate) method_log: PathBuf,
}

impl NormFiles {
    pub(crate) fn refined(&self) -> bool {
        self.auto_forward.is_file() && self.auto_inverse.is_file()
    }

    fn automatic(&self) -> (&Path, &Path) {
        if self.refined() {
            (&self.auto_forward, &self.auto_inverse)
        } else {
            (&self.forward, &self.inverse)
        }
    }
}

pub(crate) fn norm_files(sub: &Subject, opts: &RunOptions) -> PipelineResult<NormFiles> {
    let wanted = opts
        .normalization_template
        .as_deref()
        .map_or_else(|| "(none)".to_owned(), crate::template_catalog::infer_space);
    let space = sub
        .norm
        .template_space
        .clone()
        .ok_or_else(|| no_norm(&wanted))?;
    let forward = derivatives::norm_forward(sub, &space);
    let inverse = derivatives::norm_inverse(sub, &space);
    if !forward.is_file() || !inverse.is_file() {
        return Err(no_norm(&space));
    }
    let recorded = crate::stage_impl::read_norm_channels(sub)
        .and_then(|rec| crate::stage_impl::recorded_template(&rec, 0))
        .filter(|p| p.is_file());
    let template = recorded
        .or_else(|| {
            opts.normalization_template
                .clone()
                .filter(|t| t.is_file() && crate::template_catalog::infer_space(t) == space)
        })
        .ok_or_else(|| no_norm(&space))?;
    Ok(NormFiles {
        auto_forward: derivatives::norm_forward_automatic(sub, &space),
        auto_inverse: derivatives::norm_inverse_automatic(sub, &space),
        method_log: derivatives::norm_method_log(sub),
        space,
        template,
        forward,
        inverse,
    })
}

pub(crate) fn read_chain(path: &Path) -> PipelineResult<TransformChain> {
    read_transform_file(path).map_err(|e| {
        fail(format!(
            "refine: cannot read the composite {}: {e}",
            path.display()
        ))
    })
}

fn write_chain(path: &Path, chain: &TransformChain) -> PipelineResult<()> {
    write_transform_file(path, chain)
        .map_err(|e| fail(format!("refine: cannot write {}: {e}", path.display())))
}

pub(crate) fn file_sha(path: &Path) -> PipelineResult<String> {
    crate::sha256::file_sha256_hex(path)
        .map_err(|e| fail(format!("refine: cannot hash {}: {e}", path.display())))
}

pub(crate) fn template_grid(template: &Path) -> PipelineResult<Grid> {
    fastwarp_reg::nifti_io::read_grid(template)
        .map_err(|e| fail(format!("refine: the template {}: {e}", template.display())))
}

fn brain_mask(template: &Path) -> (Option<MaskVolume>, Option<PathBuf>) {
    let Some(path) = template
        .parent()
        .map(|d| d.join(crate::ct_recon::BRAIN_MASK_NAME))
        .filter(|p| p.is_file())
    else {
        return (None, None);
    };
    match crate::subcortical_mask::load_mask(&path) {
        Ok(m) if m.has_inside() => (Some(m), Some(path)),
        _ => (None, None),
    }
}

pub(crate) struct FrameInputs {
    pub(crate) grid: Grid,
    pub(crate) mask: Option<MaskVolume>,
    pub(crate) mask_path: Option<PathBuf>,
}

pub(crate) fn frame_inputs(
    record: &Record,
    template: &Path,
    anchor: Option<&Path>,
    auto_inverse: &TransformChain,
) -> PipelineResult<FrameInputs> {
    let (mask, mask_path) = brain_mask(template);
    if record.frame == Frame::Template {
        return Ok(FrameInputs {
            grid: template_grid(template)?,
            mask,
            mask_path,
        });
    }
    let anchor = anchor.filter(|p| p.is_file()).ok_or_else(|| {
        fail("refine: E_REFINE_norm: the native frame needs the anchor image the normalization started from, which is missing")
    })?;
    let grid = fastwarp_reg::nifti_io::read_grid(anchor).map_err(|e| {
        fail(format!(
            "refine: E_REFINE_norm: the anchor image {}: {e}",
            anchor.display()
        ))
    })?;
    let native_mask = match mask {
        Some(m) => native_brain_mask(&m, &stored_grid(&grid)?, auto_inverse)?,
        None => None,
    };
    let mask_path = native_mask.as_ref().and(mask_path);
    Ok(FrameInputs {
        grid,
        mask: native_mask,
        mask_path,
    })
}

fn native_brain_mask(
    template_mask: &MaskVolume,
    grid: &Grid,
    auto_inverse: &TransformChain,
) -> PipelineResult<Option<MaskVolume>> {
    use rayon::prelude::*;
    let data: Vec<f64> = (0..grid.num_voxels())
        .into_par_iter()
        .map(|idx| {
            let [i, j, k] = grid.ijk(idx);
            let x = grid.index_to_point([i as f64, j as f64, k as f64]);
            f64::from(u8::from(template_mask.is_inside(auto_inverse.apply(x))))
        })
        .collect();
    let mask = MaskVolume::new(*grid, data)
        .map_err(|e| fail(format!("refine: the native brain mask: {e}")))?;
    Ok(mask.has_inside().then_some(mask))
}

const NEWTON_TOLERANCE_MM: f64 = 1e-6;
const NEWTON_ACCEPT_MM: f64 = 1e-3;
const NEWTON_STEP_MM: f64 = 0.05;
const NEWTON_ITERATIONS: usize = 50;

fn invert_point(chain: &TransformChain, guess: [f64; 3], p: [f64; 3]) -> Option<[f64; 3]> {
    use fastwarp_reg::linalg::{mat3_inverse, mat3_mul_vec, vec3_norm, vec3_sub};
    let mut x = guess;
    for _ in 0..NEWTON_ITERATIONS {
        let r = vec3_sub(chain.apply(x), p);
        if !finite3(&r) {
            return None;
        }
        if vec3_norm(r) < NEWTON_TOLERANCE_MM {
            return Some(x);
        }
        let mut jac = [[0.0; 3]; 3];
        for k in 0..3 {
            let mut a = x;
            let mut b = x;
            a[k] += NEWTON_STEP_MM;
            b[k] -= NEWTON_STEP_MM;
            let d = vec3_sub(chain.apply(a), chain.apply(b));
            for (row, dv) in jac.iter_mut().zip(d) {
                row[k] = dv / (2.0 * NEWTON_STEP_MM);
            }
        }
        let step = mat3_mul_vec(&mat3_inverse(&jac)?, r);
        x = vec3_sub(x, step);
    }
    let r = vec3_sub(chain.apply(x), p);
    (vec3_norm(r) < NEWTON_ACCEPT_MM).then_some(x)
}

pub fn convert_frame(
    record: &Record,
    to: Frame,
    auto_forward: &TransformChain,
    auto_inverse: &TransformChain,
) -> PipelineResult<Record> {
    let mut out = record.clone();
    if record.frame == to {
        return Ok(out);
    }
    let (chain, guess) = match to {
        Frame::Native => (auto_inverse, auto_forward),
        Frame::Template => (auto_forward, auto_inverse),
    };
    let map = |name: &str, p: &[f64; 3]| -> PipelineResult<[f64; 3]> {
        let q = ras_to_lps(*p);
        invert_point(chain, guess.apply(q), q)
            .map(lps_to_ras)
            .ok_or_else(|| {
                fail(format!(
                    "refine: E_REFINE_landmarks: correction {name}: the landmark {p:?} cannot be carried to the {} frame through the automatic normalization",
                    to.as_str()
                ))
            })
    };
    for c in &mut out.corrections {
        let source = c
            .source
            .iter()
            .map(|p| map(&c.name, p))
            .collect::<PipelineResult<Vec<_>>>()?;
        let target = c
            .target
            .iter()
            .map(|p| map(&c.name, p))
            .collect::<PipelineResult<Vec<_>>>()?;
        c.source = target;
        c.target = source;
        c.snap = None;
    }
    out.frame = to;
    out.applied = None;
    out.reapplied = None;
    Ok(out)
}

struct ImageJob {
    src: PathBuf,
    reference: PathBuf,
    target: PathBuf,
    before: Option<AffineTransform>,
}

fn image_jobs(sub: &Subject, space: &str, template: &Path) -> PipelineResult<Vec<ImageJob>> {
    let mut jobs = Vec::new();
    let anchor_out = derivatives::norm_anchor_image(sub, space);
    if let Some(src) = sub.anchor_in_use().filter(|p| p.is_file()) {
        if anchor_out.is_file() {
            jobs.push(ImageJob {
                src,
                reference: anchor_out.clone(),
                target: anchor_out,
                before: None,
            });
        }
    }
    for item in crate::stage_impl::norm_apply_items(sub, space)? {
        jobs.push(ImageJob {
            src: item.src,
            reference: template.to_path_buf(),
            target: item.out,
            before: None,
        });
    }
    let instore = derivatives::brainshift_transform(sub, "instore");
    let corrected: Vec<(PathBuf, PathBuf)> = sub
        .coreg
        .anat_postop
        .iter()
        .filter(|(_, src)| src.is_file())
        .map(|(key, src)| {
            (
                src.clone(),
                derivatives::norm_brainshift_image(sub, key, space),
            )
        })
        .filter(|(_, target)| target.is_file())
        .collect();
    if !corrected.is_empty() && instore.is_file() {
        let stored = match read_chain(&instore)?.queue() {
            [TransformElem::Affine(a)] => *a,
            _ => {
                return Err(fail(format!(
                    "refine: {}: expected one affine transform",
                    instore.display()
                )))
            }
        };
        for (src, target) in corrected {
            jobs.push(ImageJob {
                src,
                reference: template.to_path_buf(),
                target,
                before: Some(stored),
            });
        }
    }
    Ok(jobs)
}

fn apply_image(src: &Path, grid: &Grid, chain: &TransformChain, out: &Path) -> PipelineResult<()> {
    let image = Volume::<f32>::load_nifti(src)
        .map_err(|e| fail(format!("refine: cannot read {}: {e}", src.display())))?
        .to_f64();
    let resampled = apply_chain(&image, grid, chain, Interpolation::Linear, 0.0)
        .map_err(|e| fail(format!("refine: resampling {}: {e}", src.display())))?;
    drop(image);
    let data: Vec<f32> = resampled.data().iter().map(|v| *v as f32).collect();
    Volume::from_vec(*grid, data)
        .and_then(|v| v.save_nifti(out))
        .map_err(|e| fail(format!("refine: cannot write {}: {e}", out.display())))
}

fn apply_images(
    jobs: &[ImageJob],
    forward: &TransformChain,
    staged: &Staged,
) -> PipelineResult<usize> {
    let mut with_before: Option<(AffineTransform, TransformChain)> = None;
    for job in jobs {
        let grid = template_grid(&job.reference)?;
        let tmp = staged.tmp(&job.target);
        match job.before {
            None => apply_image(&job.src, &grid, forward, &tmp)?,
            Some(stored) => {
                let reuse = with_before
                    .as_ref()
                    .is_some_and(|(a, _)| a.parameters() == stored.parameters());
                if !reuse {
                    let mut queue = vec![TransformElem::Affine(stored)];
                    queue.extend(forward.queue().iter().cloned());
                    with_before = Some((stored, TransformChain::from_queue(queue)));
                }
                if let Some((_, chain)) = &with_before {
                    apply_image(&job.src, &grid, chain, &tmp)?;
                }
            }
        }
    }
    Ok(jobs.len())
}

fn refinement_block(record: &Record, record_path: &Path, record_sha: &str) -> Value {
    json!({
        "state": record.state.map(RefineState::as_str),
        "frame": record.frame.as_str(),
        "corrections": record.included().count(),
        "landmarks": record.landmark_count(),
        "stiffness": record.stiffness,
        "jacobian_min": record
            .applied
            .as_ref()
            .and_then(|a| a.pointer("/jacobian/min"))
            .cloned()
            .unwrap_or(Value::Null),
        "record": record_path.to_string_lossy(),
        "record_sha256": record_sha,
        "applied_at": record
            .applied
            .as_ref()
            .and_then(|a| a.get("at"))
            .cloned()
            .unwrap_or(Value::Null),
    })
}

pub fn review_note(method_log: &Path) -> Option<String> {
    let text = std::fs::read_to_string(method_log).ok()?;
    let log: Value = serde_json::from_str(&text).ok()?;
    let block = log.get("refinement")?;
    if block.get("state").and_then(Value::as_str) != Some(RefineState::Applied.as_str()) {
        return None;
    }
    let n = block.get("corrections").and_then(Value::as_u64)?;
    let date = block
        .get("applied_at")
        .and_then(Value::as_str)
        .map(|s| s.chars().take(10).collect::<String>())
        .unwrap_or_else(|| "an unknown date".to_owned());
    Some(format!(
        "includes {n} correction{} of the refinement of {date}; review them in Refine normalization",
        if n == 1 { "" } else { "s" }
    ))
}

fn write_method_log_block(
    current: &Path,
    out: &Path,
    record: &Record,
    record_path: &Path,
    record_sha: &str,
) -> PipelineResult<()> {
    let text = std::fs::read_to_string(current).map_err(|e| {
        fail(format!(
            "refine: cannot read the normalization method log {}: {e}",
            current.display()
        ))
    })?;
    let mut root: Value = serde_json::from_str(&text)?;
    let Some(obj) = root.as_object_mut() else {
        return Err(fail(format!(
            "refine: {}: the method log is not a JSON object",
            current.display()
        )));
    };
    obj.insert(
        "refinement".into(),
        refinement_block(record, record_path, record_sha),
    );
    std::fs::write(out, serde_json::to_string_pretty(&root)? + "\n")?;
    Ok(())
}

pub(crate) fn now() -> String {
    crate::version::utc_now_rfc3339()
}

#[derive(Debug, Clone, Serialize)]
pub struct RefineReport {
    pub action: &'static str,
    pub record: PathBuf,
    pub state: Option<&'static str>,
    pub corrections: usize,
    pub landmarks: usize,
    pub applied: Option<Value>,
    pub images: usize,
    pub warnings: Vec<String>,
    pub invalidation: Option<String>,
    pub reconstruction: Option<&'static str>,
}

fn after_change(
    sub: &Subject,
    opts: &RunOptions,
    files: &NormFiles,
    before: Result<Option<crate::reco_remap::RemapBefore>, String>,
    log: &mut dyn FnMut(String),
) -> (Option<String>, Option<&'static str>) {
    let mut inv = invalidate_dependents_as(sub, Stage::Refine, Stage::Refine.cli_name());
    let failure = match before {
        Ok(None) => Some(None),
        Ok(Some(b)) => {
            let mut ropts = opts.clone();
            ropts.normalization_template = Some(files.template.clone());
            match crate::reco_remap::remap(sub, &ropts, &b, &files.inverse, log) {
                Ok(r) => {
                    log(format!(
                        "dbsloc: note: refine: the reconstruction was remapped to the new normalization ({} path, side {})",
                        r.frame,
                        r.sides.join(", ")
                    ));
                    None
                }
                Err(why) => Some(Some(why)),
            }
        }
        Err(why) => Some(Some(why)),
    };
    let reconstruction = match &failure {
        None => Some("remapped"),
        Some(None) => None,
        Some(Some(_)) => Some("invalidated"),
    };
    if let Some(why) = failure {
        if let Some(why) = why {
            log(format!(
                "dbsloc: warning: refine: the reconstruction could not be remapped ({why}); run reconstruct again"
            ));
        }
        let more = invalidate_from(sub, &[Stage::Reconstruct], Stage::Refine.cli_name());
        merge(&mut inv, more);
    }
    for w in &inv.warnings {
        log(w.clone());
    }
    let line = inv.summary("refine changed the normalization");
    if let Some(l) = &line {
        log(l.clone());
    }
    (line, reconstruction)
}

fn merge(into: &mut Invalidation, more: Invalidation) {
    for s in more.changed {
        if !into.changed.contains(&s) {
            into.changed.push(s);
        }
    }
    for s in more.reviews_reset {
        if !into.reviews_reset.contains(&s) {
            into.reviews_reset.push(s);
        }
    }
    into.warnings.extend(more.warnings);
    into.changed.sort_by_key(|s| stage_index(*s));
    into.reviews_reset.sort_by_key(|s| stage_index(*s));
}

fn stage_index(s: Stage) -> usize {
    Stage::default_sequence()
        .iter()
        .position(|x| *x == s)
        .unwrap_or(usize::MAX)
}

fn write_lock(sub: &Subject, opts: &RunOptions) -> PipelineResult<()> {
    let lock = stage_approval_path(&sub.locks_dir(), Stage::Refine.cli_name());
    let inputs = if opts.fingerprint_locks {
        lock_inputs(sub)
    } else {
        Vec::new()
    };
    write_approval(&lock, false, Some("refine"), &inputs, None)
        .map_err(|e| fail(format!("refine: cannot write {}: {e}", lock.display())))
}

fn record_methods(
    sub: &Subject,
    record: &Record,
    event: crate::methods_text::RefineEvent,
    log: &mut dyn FnMut(String),
) {
    let value = serde_json::to_value(record).unwrap_or(Value::Null);
    if let Err(e) = crate::methods_text::record_refinement(sub, &value, event) {
        log(format!("dbsloc: warning: methods text: {e}"));
    }
}

pub fn save(
    sub: &Subject,
    opts: &RunOptions,
    log: &mut dyn FnMut(String),
) -> PipelineResult<RefineReport> {
    let started = Instant::now();
    let files = norm_files(sub, opts)?;
    let record_path = derivatives::refinement_record(sub);
    let mut record = match read_record(&record_path)? {
        Some(r) => r,
        None => match crate::norm_export::import_leaddbs(sub, &files.space, log)? {
            crate::norm_export::Imported::Record(r) => *r,
            crate::norm_export::Imported::Hardened => {
                return Ok(RefineReport {
                    action: "none",
                    record: record_path,
                    state: None,
                    corrections: 0,
                    landmarks: 0,
                    applied: None,
                    images: 0,
                    warnings: Vec::new(),
                    invalidation: None,
                    reconstruction: None,
                })
            }
            crate::norm_export::Imported::Nothing => {
                return Err(record_error(&record_path, "no such file"));
            }
        },
    };
    if let Some(space) = record.space.as_deref().filter(|s| *s != files.space) {
        return Err(no_norm(space));
    }
    let (auto_fwd_path, auto_inv_path) = files.automatic();
    let auto_forward = read_chain(auto_fwd_path)?;
    let auto_inverse = read_chain(auto_inv_path)?;
    let base = json!({
        "forward_sha256": file_sha(auto_fwd_path)?,
        "inverse_sha256": file_sha(auto_inv_path)?,
    });
    let frame = frame_inputs(
        &record,
        &files.template,
        sub.anchor_in_use().as_deref(),
        &auto_inverse,
    )?;
    let mask_path = frame.mask_path.clone();
    let fit = fit_correction(
        &auto_forward,
        &auto_inverse,
        &record,
        &frame.grid,
        frame.mask.as_ref(),
    )?;
    drop(frame);
    drop((auto_forward, auto_inverse));
    let jobs = image_jobs(sub, &files.space, &files.template)?;

    let refined_before = files.refined();
    let mut targets = Vec::new();
    if !refined_before {
        targets.push(files.auto_forward.clone());
        targets.push(files.auto_inverse.clone());
    }
    targets.push(files.forward.clone());
    targets.push(files.inverse.clone());
    targets.extend(jobs.iter().map(|j| j.target.clone()));
    targets.push(record_path.clone());
    let log_exists = files.method_log.is_file();
    if log_exists {
        targets.push(files.method_log.clone());
    }
    for t in &targets {
        if let Some(parent) = t.parent() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let staged = Staged::new(targets)?;
    let mut body = || -> PipelineResult<usize> {
        if !refined_before {
            std::fs::copy(&files.forward, staged.tmp(&files.auto_forward))?;
            std::fs::copy(&files.inverse, staged.tmp(&files.auto_inverse))?;
        }
        let t = Instant::now();
        write_chain(&staged.tmp(&files.forward), &fit.forward)?;
        write_chain(&staged.tmp(&files.inverse), &fit.inverse)?;
        let write_s = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let images = apply_images(&jobs, &fit.forward, &staged)?;
        let images_s = t.elapsed().as_secs_f64();
        let mut applied = fit.report.clone();
        applied.insert(
            "forward_sha256".into(),
            json!(file_sha(&staged.tmp(&files.forward))?),
        );
        applied.insert(
            "inverse_sha256".into(),
            json!(file_sha(&staged.tmp(&files.inverse))?),
        );
        if let Some(Value::Object(j)) = applied.get_mut("jacobian") {
            j.insert(
                "mask".into(),
                json!(mask_path.as_ref().map(|p| p.to_string_lossy().into_owned())),
            );
        }
        applied.insert("at".into(), json!(now()));
        if let Some(Value::Object(tm)) = applied.get_mut("timings") {
            tm.insert("write_s".into(), json!(write_s));
            tm.insert("images_s".into(), json!(images_s));
            tm.insert("total_s".into(), json!(started.elapsed().as_secs_f64()));
        }
        record.state = Some(RefineState::Applied);
        record.space = Some(files.space.clone());
        record.base = Some(base.clone());
        record.applied = Some(Value::Object(applied));
        record.reapplied = None;
        record.software = Some(crate::version::software_stamp());
        let bytes = record_bytes(&record)?;
        std::fs::write(staged.tmp(&record_path), &bytes)?;
        if log_exists {
            let sha = crate::sha256::sha256_hex(&bytes);
            write_method_log_block(
                &files.method_log,
                &staged.tmp(&files.method_log),
                &record,
                &record_path,
                &sha,
            )?;
        }
        Ok(images)
    };
    let remap_before = crate::reco_remap::capture(sub, &files.forward);
    let lock = stage_approval_path(&sub.locks_dir(), Stage::Refine.cli_name());
    let images = staged.finish(body(), Some(&lock))?;
    let locked = write_lock(sub, opts);
    let warnings = fit.warnings();
    for w in &warnings {
        log(w.clone());
    }
    let (invalidation, reconstruction) = after_change(sub, opts, &files, remap_before, log);
    locked?;
    if let Some(note) = crate::norm_export::export_stale_note(&record) {
        log(note);
    }
    record_methods(sub, &record, crate::methods_text::RefineEvent::Saved, log);
    Ok(RefineReport {
        action: "applied",
        record: record_path,
        state: Some(RefineState::Applied.as_str()),
        corrections: record.included().count(),
        landmarks: record.landmark_count(),
        applied: record.applied.clone(),
        images,
        warnings,
        invalidation,
        reconstruction,
    })
}

pub fn revert(
    sub: &Subject,
    opts: &RunOptions,
    log: &mut dyn FnMut(String),
) -> PipelineResult<RefineReport> {
    let files = norm_files(sub, opts)?;
    let record_path = derivatives::refinement_record(sub);
    let mut record = read_record(&record_path)?;
    if !files.refined() {
        log("dbsloc: note: refine: no refinement is applied; nothing to revert".to_owned());
        return Ok(RefineReport {
            action: "none",
            record: record_path,
            state: record
                .as_ref()
                .and_then(|r| r.state.map(RefineState::as_str)),
            corrections: record.as_ref().map_or(0, |r| r.included().count()),
            landmarks: record.as_ref().map_or(0, Record::landmark_count),
            applied: None,
            images: 0,
            warnings: Vec::new(),
            invalidation: None,
            reconstruction: None,
        });
    }
    let auto_forward = read_chain(&files.auto_forward)?;
    let jobs = image_jobs(sub, &files.space, &files.template)?;
    let mut targets = vec![
        files.forward.clone(),
        files.inverse.clone(),
        files.auto_forward.clone(),
        files.auto_inverse.clone(),
    ];
    targets.extend(jobs.iter().map(|j| j.target.clone()));
    if record.is_some() {
        targets.push(record_path.clone());
    }
    let log_exists = files.method_log.is_file();
    if log_exists {
        targets.push(files.method_log.clone());
    }
    let staged = Staged::new(targets)?;
    let mut body = || -> PipelineResult<usize> {
        std::fs::copy(&files.auto_forward, staged.tmp(&files.forward))?;
        std::fs::copy(&files.auto_inverse, staged.tmp(&files.inverse))?;
        let images = apply_images(&jobs, &auto_forward, &staged)?;
        if let Some(rec) = record.as_mut() {
            rec.state = Some(RefineState::Reverted);
            rec.applied = None;
            rec.software = Some(crate::version::software_stamp());
            std::fs::write(staged.tmp(&record_path), record_bytes(rec)?)?;
        }
        if log_exists {
            let text = std::fs::read_to_string(&files.method_log)?;
            let mut root: Value = serde_json::from_str(&text)?;
            if let Some(obj) = root.as_object_mut() {
                obj.remove("refinement");
            }
            std::fs::write(
                staged.tmp(&files.method_log),
                serde_json::to_string_pretty(&root)? + "\n",
            )?;
        }
        Ok(images)
    };
    let remap_before = crate::reco_remap::capture(sub, &files.forward);
    let lock = stage_approval_path(&sub.locks_dir(), Stage::Refine.cli_name());
    let images = staged.finish(body(), Some(&lock))?;
    let locked = write_lock(sub, opts);
    let (invalidation, reconstruction) = after_change(sub, opts, &files, remap_before, log);
    locked?;
    if let Some(note) = record
        .as_ref()
        .and_then(crate::norm_export::export_stale_note)
    {
        log(note);
    }
    if let Some(rec) = &record {
        record_methods(sub, rec, crate::methods_text::RefineEvent::Reverted, log);
    }
    Ok(RefineReport {
        action: "reverted",
        record: record_path,
        state: Some(RefineState::Reverted.as_str()),
        corrections: record.as_ref().map_or(0, |r| r.included().count()),
        landmarks: record.as_ref().map_or(0, Record::landmark_count),
        applied: None,
        images,
        warnings: Vec::new(),
        invalidation,
        reconstruction,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecordChanges {
    pub frame: Frame,
    pub stiffness: f64,
    pub field_spacing_mm: f64,
    pub corrections: Vec<Correction>,
    pub converted_from: Option<Frame>,
}

pub fn merge_changes(existing: Option<&Record>, changes: &RecordChanges, space: &str) -> Record {
    let stamp = now();
    let mut record = existing.cloned().unwrap_or_else(|| Record {
        version: RECORD_VERSION,
        state: None,
        frame: changes.frame,
        space: Some(space.to_owned()),
        stiffness: changes.stiffness,
        field_spacing_mm: changes.field_spacing_mm,
        corrections: Vec::new(),
        base: None,
        applied: None,
        reapplied: None,
        imported_from: None,
        exported: None,
        software: None,
    });
    let before = std::mem::take(&mut record.corrections);
    record.frame = changes.frame;
    record.stiffness = changes.stiffness;
    record.field_spacing_mm = changes.field_spacing_mm;
    if record.space.is_none() {
        record.space = Some(space.to_owned());
    }
    record.corrections = changes
        .corrections
        .iter()
        .map(|c| {
            let old = before.iter().find(|o| o.name == c.name);
            let same_points = old.is_some_and(|o| o.source == c.source && o.target == c.target);
            Correction {
                name: c.name.clone(),
                kind: c.kind.clone(),
                radius_mm: c.radius_mm,
                include: c.include,
                source: c.source.clone(),
                target: c.target.clone(),
                snap: if same_points {
                    c.snap.clone().or_else(|| old.and_then(|o| o.snap.clone()))
                } else if c.snap.is_some() && c.snap != old.and_then(|o| o.snap.clone()) {
                    c.snap.clone()
                } else {
                    None
                },
                created: old
                    .and_then(|o| o.created.clone())
                    .or_else(|| Some(stamp.clone())),
            }
        })
        .collect();
    record
}

fn restore_record(path: &Path, old: Option<&[u8]>) -> std::io::Result<()> {
    match old {
        Some(bytes) => crate::outputs::write_replacing(path, bytes),
        None => match std::fs::remove_file(path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        },
    }
}

#[derive(Debug)]
pub struct SaveOutcome {
    pub report: RefineReport,
    pub approval_error: Option<String>,
}

pub fn save_changes(
    sub: &Subject,
    opts: &RunOptions,
    changes: &RecordChanges,
    approve: bool,
    log: &mut dyn FnMut(String),
) -> PipelineResult<SaveOutcome> {
    let files = norm_files(sub, opts)?;
    let record_path = derivatives::refinement_record(sub);
    let existing = read_record(&record_path)?;
    if let Some(r) = existing.as_ref().filter(|r| {
        r.frame != changes.frame
            && !r.corrections.is_empty()
            && changes.converted_from != Some(r.frame)
    }) {
        return Err(fail(format!(
            "refine: E_REFINE_record: the record holds corrections in the {} frame but the view saved the {} frame; switch the frame first",
            r.frame.as_str(),
            changes.frame.as_str()
        )));
    }
    let record = merge_changes(existing.as_ref(), changes, &files.space);
    landmarks(&record)?;
    if approve && unchanged(existing.as_ref(), &record, files.refined()) {
        approve_refine(sub)?;
        return Ok(SaveOutcome {
            report: RefineReport {
                action: "approved",
                record: record_path,
                state: record.state.map(RefineState::as_str),
                corrections: record.included().count(),
                landmarks: record.landmark_count(),
                applied: record.applied.clone(),
                images: 0,
                warnings: Vec::new(),
                invalidation: None,
                reconstruction: None,
            },
            approval_error: None,
        });
    }
    let old = match std::fs::read(&record_path) {
        Ok(b) => Some(b),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(record_error(&record_path, e)),
    };
    let written = record_bytes(&record)?;
    crate::outputs::write_replacing(&record_path, &written).map_err(|e| {
        fail(format!(
            "refine: cannot write {}: {e}",
            record_path.display()
        ))
    })?;
    let report = match save(sub, opts, log) {
        Ok(r) => r,
        Err(e) => {
            let untouched = std::fs::read(&record_path).is_ok_and(|now| now == written);
            if untouched {
                if let Err(re) = restore_record(&record_path, old.as_deref()) {
                    log(format!(
                        "dbsloc: warning: refine: the previous record could not be restored ({re})"
                    ));
                }
            }
            return Err(e);
        }
    };
    let approval_error = if approve {
        approve_refine(sub).err().map(|e| e.to_string())
    } else {
        None
    };
    Ok(SaveOutcome {
        report,
        approval_error,
    })
}

fn unchanged(existing: Option<&Record>, merged: &Record, refined: bool) -> bool {
    match existing {
        Some(old) => {
            refined
                && old.state == Some(RefineState::Applied)
                && old.frame == merged.frame
                && old.stiffness == merged.stiffness
                && old.field_spacing_mm == merged.field_spacing_mm
                && old.corrections == merged.corrections
        }
        None => merged.corrections.is_empty() && !refined,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoldCheck {
    pub folded_voxels: u64,
    pub folded_mm3: f64,
    pub jacobian_min: f64,
}

impl FoldCheck {
    pub fn folds(&self) -> bool {
        self.folded_mm3 > 0.0 || self.jacobian_min <= 0.0
    }
}

pub fn check_changes(
    sub: &Subject,
    opts: &RunOptions,
    changes: &RecordChanges,
) -> PipelineResult<FoldCheck> {
    let files = norm_files(sub, opts)?;
    let existing = read_record(&derivatives::refinement_record(sub))?;
    let record = merge_changes(existing.as_ref(), changes, &files.space);
    let (fwd, inv) = files.automatic();
    let auto_forward = read_chain(fwd)?;
    let auto_inverse = read_chain(inv)?;
    let frame = frame_inputs(
        &record,
        &files.template,
        sub.anchor_in_use().as_deref(),
        &auto_inverse,
    )?;
    let fit = fit_correction(
        &auto_forward,
        &auto_inverse,
        &record,
        &frame.grid,
        frame.mask.as_ref(),
    )?;
    let folded_voxels = fit
        .report
        .get("jacobian")
        .and_then(|j| j.get("folded_voxels"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    Ok(FoldCheck {
        folded_voxels,
        folded_mm3: fit.folded_mm3,
        jacobian_min: fit.jacobian_min,
    })
}

pub fn approve_normalization(sub: &Subject) -> PipelineResult<()> {
    let log = crate::checkreg::default_norm_method_log_path(sub);
    if log.is_file() {
        crate::checkreg::apply_approval(&log, "norm", None, true)
            .map_err(|e| fail(format!("{}: {e}", log.display())))?;
    }
    let lock = stage_approval_path(&sub.locks_dir(), Stage::Normalize.cli_name());
    let io = |e: &dyn std::fmt::Display| fail(format!("{}: {e}", lock.display()));
    match crate::locks::read_approval(&lock).map_err(|e| io(&e))? {
        Some(Value::Object(mut obj)) => {
            let mut set = false;
            for key in ["approval", "approved"] {
                if let Some(v) = obj.get_mut(key) {
                    *v = json!(true);
                    set = true;
                }
            }
            if !set {
                obj.insert("approval".into(), json!(true));
            }
            obj.remove("invalidated_by");
            obj.remove("invalidated_at");
            let text = serde_json::to_string_pretty(&Value::Object(obj)).map_err(|e| io(&e))?;
            crate::outputs::write_replacing(&lock, (text + "\n").as_bytes()).map_err(|e| io(&e))
        }
        _ => write_approval(&lock, true, None, &[], None).map_err(|e| io(&e)),
    }
}

pub fn approve_refine(sub: &Subject) -> PipelineResult<PathBuf> {
    let lock = stage_approval_path(&sub.locks_dir(), Stage::Refine.cli_name());
    write_approval(&lock, true, None, &[], None)
        .map_err(|e| fail(format!("{}: {e}", lock.display())))?;
    approve_normalization(sub)?;
    Ok(lock)
}

fn wants_reapply(record: &Record) -> bool {
    matches!(
        record.state,
        Some(RefineState::Applied | RefineState::ReapplyFailed)
    )
}

pub(crate) fn normalize_targets(sub: &Subject, space: &str) -> Vec<PathBuf> {
    let mut out = vec![
        derivatives::norm_forward_automatic(sub, space),
        derivatives::norm_inverse_automatic(sub, space),
    ];
    let record = derivatives::refinement_record(sub);
    match read_record(&record) {
        Ok(Some(r)) if wants_reapply(&r) => out.push(record),
        Ok(_) => {}
        Err(_) if record.is_file() => out.push(record),
        Err(_) => {}
    }
    out
}

pub(crate) struct NormalizeReapply<'a> {
    pub sub: &'a Subject,
    pub space: &'a str,
    pub template: &'a Path,
    pub forward: &'a Path,
    pub inverse: &'a Path,
    pub method_log: &'a Path,
    pub anchor_src: &'a Path,
    pub anchor_out: &'a Path,
    pub postop: Vec<(PathBuf, PathBuf)>,
}

#[derive(Debug)]
pub(crate) enum Reapplied {
    Applied {
        corrections: usize,
        warnings: Vec<String>,
        record: Box<Record>,
        remap: Box<Result<Option<crate::reco_remap::RemapBefore>, String>>,
    },
    Failed(String),
}

impl Reapplied {
    pub fn log_lines(&self) -> Vec<String> {
        match self {
            Reapplied::Applied {
                corrections,
                warnings,
                record,
                ..
            } => {
                let mut out = vec![format!(
                    "dbsloc: note: normalize: the refinement ({corrections} corrections) was applied again on the new normalization; its approval is withdrawn for review in Refine normalization"
                )];
                out.extend(warnings.iter().cloned());
                out.extend(crate::norm_export::export_stale_note(record));
                out
            }
            Reapplied::Failed(reason) => vec![format!(
                "dbsloc: warning: normalize: the refinement could not be applied again ({reason}); the automatic normalization is in use"
            )],
        }
    }

    pub fn remap_after_normalize(
        &self,
        sub: &Subject,
        opts: &RunOptions,
        template: &Path,
        inverse: &Path,
        log: &mut dyn FnMut(String),
    ) {
        let Reapplied::Applied { remap, .. } = self else {
            return;
        };
        let why = match remap.as_ref() {
            Ok(None) => return,
            Ok(Some(before)) => {
                let mut ropts = opts.clone();
                ropts.normalization_template = Some(template.to_path_buf());
                match crate::reco_remap::remap(sub, &ropts, before, inverse, log) {
                    Ok(r) => {
                        log(format!(
                            "dbsloc: note: normalize: the reconstruction was remapped through the refinement applied again ({} path); reconstruct still runs again after the new normalization",
                            r.frame
                        ));
                        return;
                    }
                    Err(why) => why,
                }
            }
            Err(why) => why.clone(),
        };
        log(format!(
            "dbsloc: warning: normalize: the reconstruction could not be remapped ({why}); run reconstruct again"
        ));
        let inv = invalidate_from(sub, &[Stage::Reconstruct], Stage::Normalize.cli_name());
        for w in inv.warnings {
            log(w);
        }
    }

    pub fn record_methods(&self, sub: &Subject, log: &mut dyn FnMut(String)) {
        if let Reapplied::Applied { record, .. } = self {
            record_methods(
                sub,
                record,
                crate::methods_text::RefineEvent::Reapplied,
                log,
            );
        }
    }
}

fn side_path(p: &Path) -> PathBuf {
    let mut name = std::ffi::OsString::from(".partial-refined-");
    name.push(p.file_name().unwrap_or_default());
    p.with_file_name(name)
}

struct ReapplyOutputs {
    fit: CorrectionFit,
    base: Value,
    applied: serde_json::Map<String, Value>,
    sides: Vec<(PathBuf, PathBuf)>,
}

fn reapply_compute(
    job: &NormalizeReapply<'_>,
    record: &Record,
    staged: &Staged,
    sides: &mut Vec<(PathBuf, PathBuf)>,
) -> PipelineResult<ReapplyOutputs> {
    let started = Instant::now();
    if let Some(space) = record.space.as_deref().filter(|s| *s != job.space) {
        return Err(fail(format!(
            "refine: E_REFINE_norm: the refinement record is for template {space}, the new normalization for {}",
            job.space
        )));
    }
    let fwd_tmp = staged.tmp(job.forward);
    let inv_tmp = staged.tmp(job.inverse);
    let forward = read_chain(&fwd_tmp)?;
    let inverse = read_chain(&inv_tmp)?;
    let grid = template_grid(job.template)?;
    let frame = frame_inputs(record, job.template, Some(job.anchor_src), &inverse)?;
    let mask_path = frame.mask_path.clone();
    let fit = fit_correction(&forward, &inverse, record, &frame.grid, frame.mask.as_ref())?;
    drop(frame);
    drop((forward, inverse));
    let base = json!({
        "forward_sha256": file_sha(&fwd_tmp)?,
        "inverse_sha256": file_sha(&inv_tmp)?,
    });
    let t = Instant::now();
    for (tmp, chain) in [(&fwd_tmp, &fit.forward), (&inv_tmp, &fit.inverse)] {
        let side = side_path(tmp);
        sides.push((side.clone(), tmp.clone()));
        write_chain(&side, chain)?;
    }
    let write_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let anchor_tmp = staged.tmp(job.anchor_out);
    if anchor_tmp.is_file() {
        let agrid = template_grid(&anchor_tmp)?;
        let side = side_path(&anchor_tmp);
        sides.push((side.clone(), anchor_tmp.clone()));
        apply_image(job.anchor_src, &agrid, &fit.forward, &side)?;
    }
    for (src, out) in &job.postop {
        let tmp = staged.tmp(out);
        let side = side_path(&tmp);
        sides.push((side.clone(), tmp));
        apply_image(src, &grid, &fit.forward, &side)?;
    }
    let images_s = t.elapsed().as_secs_f64();
    let mut applied = fit.report.clone();
    applied.insert("forward_sha256".into(), json!(file_sha(&sides[0].0)?));
    applied.insert("inverse_sha256".into(), json!(file_sha(&sides[1].0)?));
    if let Some(Value::Object(j)) = applied.get_mut("jacobian") {
        j.insert(
            "mask".into(),
            json!(mask_path.as_ref().map(|p| p.to_string_lossy().into_owned())),
        );
    }
    applied.insert("at".into(), json!(now()));
    if let Some(Value::Object(tm)) = applied.get_mut("timings") {
        tm.insert("write_s".into(), json!(write_s));
        tm.insert("images_s".into(), json!(images_s));
        tm.insert("total_s".into(), json!(started.elapsed().as_secs_f64()));
    }
    Ok(ReapplyOutputs {
        fit,
        base,
        applied,
        sides: std::mem::take(sides),
    })
}

pub(crate) fn reapply_in_normalize(
    job: &NormalizeReapply<'_>,
    staged: &Staged,
) -> PipelineResult<Option<Reapplied>> {
    let record_path = derivatives::refinement_record(job.sub);
    let mut record = match read_record(&record_path) {
        Ok(Some(r)) if wants_reapply(&r) => r,
        Ok(_) => return Ok(None),
        Err(e) => {
            if record_path.is_file() {
                std::fs::copy(&record_path, staged.tmp(&record_path))?;
            }
            return Ok(Some(Reapplied::Failed(e.to_string())));
        }
    };
    let previous_base = record.base.clone();
    let remap = crate::reco_remap::capture(job.sub, job.forward);
    let mut sides = Vec::new();
    let computed = reapply_compute(job, &record, staged, &mut sides);
    let out = match computed {
        Ok(out) => out,
        Err(e) => {
            for (side, _) in &sides {
                let _ = std::fs::remove_file(side);
            }
            if matches!(e, PipelineError::Cancelled) {
                return Err(e);
            }
            let reason = e.to_string();
            record.state = Some(RefineState::ReapplyFailed);
            record.applied = None;
            record.reapplied = Some(json!({
                "after": "normalize",
                "at": now(),
                "previous_base": previous_base,
                "error": reason,
            }));
            std::fs::write(staged.tmp(&record_path), record_bytes(&record)?)?;
            return Ok(Some(Reapplied::Failed(reason)));
        }
    };
    let auto_fwd = derivatives::norm_forward_automatic(job.sub, job.space);
    let auto_inv = derivatives::norm_inverse_automatic(job.sub, job.space);
    let commit = || -> PipelineResult<()> {
        std::fs::copy(staged.tmp(job.forward), staged.tmp(&auto_fwd))?;
        std::fs::copy(staged.tmp(job.inverse), staged.tmp(&auto_inv))?;
        for (side, tmp) in &out.sides {
            std::fs::rename(side, tmp)?;
        }
        Ok(())
    };
    if let Err(e) = commit() {
        for (side, _) in &out.sides {
            let _ = std::fs::remove_file(side);
        }
        return Err(e);
    }
    record.state = Some(RefineState::Applied);
    record.space = Some(job.space.to_owned());
    record.base = Some(out.base);
    record.applied = Some(Value::Object(out.applied));
    record.reapplied = Some(json!({
        "after": "normalize",
        "at": now(),
        "previous_base": previous_base,
    }));
    record.software = Some(crate::version::software_stamp());
    let bytes = record_bytes(&record)?;
    std::fs::write(staged.tmp(&record_path), &bytes)?;
    let sha = crate::sha256::sha256_hex(&bytes);
    let log_tmp = staged.tmp(job.method_log);
    if log_tmp.is_file() {
        write_method_log_block(&log_tmp, &log_tmp, &record, &record_path, &sha)?;
    }
    Ok(Some(Reapplied::Applied {
        corrections: record.included().count(),
        warnings: out.fit.warnings(),
        record: Box::new(record),
        remap: Box::new(remap),
    }))
}

#[cfg(test)]
#[path = "norm_refine_tests.rs"]
mod tests;

// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

//! The rigid registration of the T2w and of every post-op MR to the anchor image, on either
//! engine. With a precoreg rotation the full registration runs from two starts and the better
//! final metric wins (`specs/04` §5.2 step 2, `specs/03` §4 steps 2 and 3).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;

use serde_json::{json, Map, Value};

use fastwarp_reg::init::{initial_transform, InitFeature};
use fastwarp_reg::linear::{LinearRecipe, RigidRegistrationResult};
use fastwarp_reg::transform::itk_mat::write_mat_file;
use fastwarp_reg::transform::{AffineTransform, TransformElem};
use fastwarp_reg::{Mat3, RegError, Volume};

use crate::ants_argv::{build_ants_mr_coreg_argv, diagnostic_extra};
use crate::coreg_multistart::start_score;
use crate::derivatives::{suffixed, ANTS_AFFINE_SUFFIX, ANTS_WARPED_SUFFIX};
use crate::error::{PipelineError, PipelineResult};
use crate::outputs::unlink_outputs;
use crate::precoreg::rotation_angle_deg;
use crate::protocol::RunEvent;
use crate::reg_backend::{cancelled_or, RegEngine};
use crate::stage_impl::{load_reg_volume_pair, log, oom_hint, short_reason, ToolExec};

/// A smaller precoreg rotation counts as none: both starts would be the same.
pub(crate) const MIN_START_ROTATION_DEG: f64 = 0.1;

/// The result of one start and its final metric; `Err` = only this start is lost.
type StartResult<T> = Result<(T, Option<f64>), PipelineError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RigidStart {
    PrecoregRotation,
    CentreOfMass,
}

impl RigidStart {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            RigidStart::PrecoregRotation => "precoreg_rotation",
            RigidStart::CentreOfMass => "centre_of_mass",
        }
    }

    fn label(self) -> &'static str {
        match self {
            RigidStart::PrecoregRotation => "precoreg rotation",
            RigidStart::CentreOfMass => "centre of mass",
        }
    }
}

pub(crate) struct RigidJob<'a> {
    pub stage: &'a str,
    pub log_tag: &'a str,
    pub image: &'a str,
    /// `None` = one run from the centres of mass.
    pub rotation: Option<&'a Mat3>,
    pub cancel: Option<&'a AtomicBool>,
    pub tx: Option<&'a mpsc::Sender<RunEvent>>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StartsRecord {
    pub rotation_deg: Option<f64>,
    pub scores: Vec<(RigidStart, Option<f64>)>,
    pub chosen: RigidStart,
}

/// Writes the keys `<prefix>start_rotation_deg`, `<prefix>starts` and `<prefix>start`, all
/// `null` without a record.
pub(crate) fn insert_starts(
    map: &mut Map<String, Value>,
    prefix: &str,
    record: Option<&StartsRecord>,
) {
    map.insert(
        format!("{prefix}start_rotation_deg"),
        json!(record.and_then(|r| r.rotation_deg)),
    );
    map.insert(
        format!("{prefix}starts"),
        json!(record.map(|r| {
            r.scores
                .iter()
                .map(|(start, metric)| json!({"start": start.as_str(), "metric": metric}))
                .collect::<Vec<_>>()
        })),
    );
    map.insert(
        format!("{prefix}start"),
        json!(record.map(|r| r.chosen.as_str())),
    );
}

fn failure_text(e: &PipelineError) -> String {
    match e {
        PipelineError::ToolFailed { stderr_tail, .. } if !stderr_tail.trim().is_empty() => {
            format!("{e}: {}", short_reason(stderr_tail))
        }
        _ => e.to_string(),
    }
}

fn was_killed(e: &PipelineError) -> bool {
    matches!(e, PipelineError::ToolFailed { code: -9, .. })
}

/// An outer error of `run` ends the registration at once; an inner one loses that start.
fn run_starts<T>(
    job: &RigidJob<'_>,
    run: &mut dyn FnMut(RigidStart) -> PipelineResult<StartResult<T>>,
) -> PipelineResult<(T, StartsRecord)> {
    let Some(rotation) = job.rotation else {
        let (out, metric) = run(RigidStart::CentreOfMass)??;
        let record = StartsRecord {
            rotation_deg: None,
            scores: vec![(RigidStart::CentreOfMass, metric.filter(|m| m.is_finite()))],
            chosen: RigidStart::CentreOfMass,
        };
        return Ok((out, record));
    };
    let (tag, image) = (job.log_tag, job.image);
    let angle = rotation_angle_deg(rotation);
    log(
        job.tx,
        format!(
            "{tag} {image} registration runs from two starts: the precoreg rotation \
             ({angle:.1} degrees) and the centres of mass"
        ),
    );
    let cancelled = || job.cancel.is_some_and(|c| c.load(Ordering::SeqCst));
    let mut scores = Vec::with_capacity(2);
    let mut best: Option<(RigidStart, Option<f64>, T)> = None;
    let mut failure: Option<PipelineError> = None;
    for start in [RigidStart::PrecoregRotation, RigidStart::CentreOfMass] {
        if cancelled() {
            return Err(PipelineError::Cancelled);
        }
        let label = start.label();
        match run(start)? {
            Ok((out, metric)) => {
                let metric = metric.filter(|m| m.is_finite());
                log(
                    job.tx,
                    match metric {
                        Some(m) => format!("{tag} {image} start {label}: metric {m:.4}"),
                        None => format!("{tag} {image} start {label}: no metric reported"),
                    },
                );
                scores.push((start, metric));
                let better = match &best {
                    Some((_, so_far, _)) => start_score(metric) < start_score(*so_far),
                    None => true,
                };
                if better {
                    best = Some((start, metric, out));
                }
            }
            Err(PipelineError::Cancelled) => return Err(PipelineError::Cancelled),
            Err(e) => {
                if cancelled() {
                    return Err(PipelineError::Cancelled);
                }
                log(
                    job.tx,
                    format!("{tag} {image} start {label}: failed: {}", failure_text(&e)),
                );
                scores.push((start, None));
                failure = match failure {
                    Some(first) if was_killed(&first) && !was_killed(&e) => Some(first),
                    _ => Some(e),
                };
            }
        }
    }
    let Some((chosen, _, out)) = best else {
        return Err(failure.unwrap_or_else(|| {
            PipelineError::Message(format!("{}: no {image} registration ran", job.stage))
        }));
    };
    if scores.iter().any(|(_, m)| m.is_none()) {
        let hint = match &failure {
            Some(PipelineError::ToolFailed { tool, code: -9, .. }) => {
                format!(". {}", oom_hint(tool))
            }
            _ => String::new(),
        };
        log(
            job.tx,
            format!(
                "dbsloc: note: {}: the two starts of the {image} registration could not be \
                 compared, because at least one gave no metric; check the pair in the \
                 registration review{hint}",
                job.stage
            ),
        );
    }
    log(
        job.tx,
        format!(
            "{tag} {image} registration uses the {} start",
            chosen.label()
        ),
    );
    let record = StartsRecord {
        rotation_deg: Some(angle),
        scores,
        chosen,
    };
    Ok((out, record))
}

/// `rotation` about the centre of mass of `fixed`, which maps to the centre of mass of `moving`.
fn rotation_start(
    job: &RigidJob<'_>,
    fixed: &Volume<f64>,
    moving: &Volume<f64>,
    rotation: &Mat3,
) -> PipelineResult<AffineTransform> {
    let com = initial_transform(fixed, moving, InitFeature::CentreOfMass).map_err(|e| {
        PipelineError::Message(format!(
            "{}: start of the {} registration: {e}",
            job.stage, job.image
        ))
    })?;
    Ok(AffineTransform::new(*rotation, com.translation, com.center))
}

pub(crate) fn rigid_native(
    job: &RigidJob<'_>,
    engine: &dyn RegEngine,
    fixed: &Volume<f64>,
    moving: &Volume<f64>,
    failed: &dyn Fn(&RegError) -> PipelineError,
) -> PipelineResult<(RigidRegistrationResult, StartsRecord)> {
    let recipe = LinearRecipe::cohort_rigid();
    run_starts(job, &mut |start| {
        let out = match (start, job.rotation) {
            (RigidStart::PrecoregRotation, Some(rotation)) => engine.rigid_from_cancellable(
                &recipe,
                fixed,
                moving,
                rotation_start(job, fixed, moving, rotation)?,
                job.cancel,
            ),
            _ => engine.rigid_cancellable(&recipe, fixed, moving, job.cancel),
        }
        .map_err(|e| cancelled_or(e, failed))?;
        let metric = out.final_metric();
        Ok(Ok((out, metric)))
    })
}

pub(crate) struct AntsRigid<'a> {
    pub ants: &'a Path,
    pub moving: &'a Path,
    pub fixed: &'a Path,
    pub out_prefix: &'a Path,
    pub extra: &'a [String],
    /// Refuses a warped image that is not usable; a missing file is not its concern.
    pub check_warped: &'a dyn Fn(&Path) -> PipelineResult<()>,
}

fn rigid_outputs(prefix: &Path) -> [PathBuf; 2] {
    [ANTS_AFFINE_SUFFIX, ANTS_WARPED_SUFFIX].map(|s| suffixed(prefix, s))
}

/// The work files of the two starts, removed when dropped.
struct StartFiles {
    rotation: PathBuf,
    centre: PathBuf,
    transform: PathBuf,
}

impl StartFiles {
    fn new(out_prefix: &Path) -> PipelineResult<StartFiles> {
        let files = StartFiles {
            rotation: suffixed(out_prefix, "r"),
            centre: suffixed(out_prefix, "c"),
            transform: suffixed(out_prefix, "s.mat"),
        };
        unlink_outputs(&files.all())?;
        Ok(files)
    }

    fn prefix(&self, start: RigidStart) -> &Path {
        match start {
            RigidStart::PrecoregRotation => &self.rotation,
            RigidStart::CentreOfMass => &self.centre,
        }
    }

    fn all(&self) -> Vec<PathBuf> {
        let mut all = vec![self.transform.clone()];
        all.extend(rigid_outputs(&self.rotation));
        all.extend(rigid_outputs(&self.centre));
        all
    }
}

impl Drop for StartFiles {
    fn drop(&mut self) {
        for p in self.all() {
            let _ = std::fs::remove_file(p);
        }
    }
}

pub(crate) fn rigid_ants(
    job: &RigidJob<'_>,
    ants: &AntsRigid<'_>,
    exec: &mut ToolExec<'_>,
) -> PipelineResult<StartsRecord> {
    let argv = |prefix: &Path, init: Option<&Path>, extra: &[String]| {
        build_ants_mr_coreg_argv(ants.ants, ants.moving, ants.fixed, prefix, init, extra)
    };
    let Some(rotation) = job.rotation else {
        let ((), record) = run_starts(job, &mut |_| {
            let metric = exec(&argv(ants.out_prefix, None, ants.extra))?;
            (ants.check_warped)(&suffixed(ants.out_prefix, ANTS_WARPED_SUFFIX))?;
            Ok(Ok(((), metric)))
        })?;
        return Ok(record);
    };
    let files = StartFiles::new(ants.out_prefix)?;
    let extra = diagnostic_extra(ants.extra);
    let mut run = |start: RigidStart| -> StartResult<()> {
        let init = match start {
            RigidStart::PrecoregRotation => {
                let (fixed, moving) = load_reg_volume_pair(
                    (ants.fixed, "anchor image"),
                    (ants.moving, job.image),
                    job.stage,
                )?;
                let start = rotation_start(job, &fixed, &moving, rotation)?;
                write_mat_file(&files.transform, &[TransformElem::Affine(start)])
                    .map_err(|e| PipelineError::Message(format!("{}: {e}", job.stage)))?;
                Some(files.transform.as_path())
            }
            RigidStart::CentreOfMass => None,
        };
        let prefix = files.prefix(start);
        let metric = exec(&argv(prefix, init, &extra))?;
        let [affine, warped] = rigid_outputs(prefix);
        for (path, what) in [(&affine, "transform"), (&warped, "warped image")] {
            if !path.is_file() {
                return Err(PipelineError::Message(format!(
                    "{}: antsRegistration wrote no {what} for the {}",
                    job.stage, job.image
                )));
            }
        }
        (ants.check_warped)(&warped)?;
        Ok(((), metric))
    };
    let ((), record) = run_starts(job, &mut |start| Ok(run(start)))?;
    let from = rigid_outputs(files.prefix(record.chosen));
    for (from, to) in from.iter().zip(rigid_outputs(ants.out_prefix)) {
        std::fs::rename(from, to)?;
    }
    Ok(record)
}

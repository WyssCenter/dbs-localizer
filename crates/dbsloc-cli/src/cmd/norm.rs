// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::path::PathBuf;

use clap::{Args, Subcommand};
use dbsloc_pipeline::error::PipelineError;
use dbsloc_pipeline::norm_export;
use dbsloc_pipeline::norm_refine::{self, RefineReport};
use dbsloc_pipeline::options::RunOptions;
use dbsloc_pipeline::paths;
use serde_json::Value;

use super::bids_fail;
use crate::fail::{err_line, out_json, CmdResult, Fail};
use crate::run::ants_args::AntsParsed;
use crate::run::options::{build, resolve_choices, RunInputs, StepBackendFlags};

#[derive(Subcommand)]
pub enum NormCmd {
    /// apply the saved refinement of the normalization (warpdrive/sub-<id>_desc-refinement.json) as the Save button of Refine normalization does, or go back to the automatic normalization with --revert; when the subject has no refinement record yet, it imports the corrections of a Lead-DBS WarpDrive session (warpdrive/source.json and target.json) and applies them
    Refine(RefineArgs),
    /// write the normalization as the dense warp pair Lead-DBS reads (normalization/transformations/sub-<id>_from-anchorNative_to-<space>_desc-ants.nii.gz and its inverse), with the refinement's landmarks for WarpDrive, copies of the coregistered pre-op images under the names Lead-DBS hands WarpDrive (coregistration/anat/sub-<id>_ses-preop_space-anchorNative_desc-preproc_acq-<acq>_<suffix>.nii), and label the normalization log so Lead-DBS offers WarpDrive
    ExportLeaddbs(ExportArgs),
}

#[derive(Args)]
pub struct ExportArgs {
    pub dataset_root: PathBuf,
    pub subj_id: String,
    /// output folder of the pipeline that holds sub-<id>/ with the locks and every derived file (default: <dataset_root>/derivatives/leaddbs); a relative path is taken from the current directory. Environment variable: DBSLOC_OUTPUT_DIR
    #[arg(long, value_name = "DIR")]
    pub output_dir: Option<PathBuf>,
}

#[derive(Args)]
pub struct RefineArgs {
    pub dataset_root: PathBuf,
    pub subj_id: String,
    /// restore the automatic normalization (the refinement record is kept)
    #[arg(long)]
    pub revert: bool,
    /// output folder of the pipeline that holds sub-<id>/ with the locks and every derived file (default: <dataset_root>/derivatives/leaddbs); a relative path is taken from the current directory. Environment variable: DBSLOC_OUTPUT_DIR
    #[arg(long, value_name = "DIR")]
    pub output_dir: Option<PathBuf>,
}

pub fn run(cmd: NormCmd) -> CmdResult {
    match cmd {
        NormCmd::Refine(a) => refine(&a),
        NormCmd::ExportLeaddbs(a) => export(&a),
    }
}

fn pipeline_fail(e: &PipelineError) -> Fail {
    match e {
        PipelineError::Cancelled => Fail::new(130, "dbsloc: cancelled"),
        other => Fail::new(1, format!("dbsloc: error: {other}")),
    }
}

fn options_for(
    output_dir: Option<&std::path::Path>,
    subj_id: &str,
    root: &std::path::Path,
) -> Result<RunOptions, Fail> {
    let choices = resolve_choices(None, None, None, StepBackendFlags::default(), None)?;
    build(
        &RunInputs {
            dataset_root: root,
            output_dir,
            leaddbs_atlases_dir: None,
            postop_modality: None,
            vat_backend: None,
            vat_labels: &[],
            vat_stats_atlas: None,
            subj_id,
            stages: Vec::new(),
            template: None,
            template_t2: None,
            no_norm_multispectral: false,
            recon_method: "auto",
            recon_bright_metal: false,
            el_model: None,
            headless: true,
            no_checkreg: true,
            no_scene3d: true,
            plan: false,
            overwrite_approved: false,
            fingerprint_locks: false,
            no_index: false,
        },
        &choices,
        &AntsParsed::default(),
    )
}

fn summary_line(r: &RefineReport) -> Option<String> {
    let applied = r.applied.as_ref()?;
    let num = |p: &str| applied.pointer(p).and_then(Value::as_f64);
    let int = |p: &str| applied.pointer(p).and_then(Value::as_u64).unwrap_or(0);
    let solver = applied
        .pointer("/solver/path")
        .and_then(Value::as_str)
        .unwrap_or("?");
    let condition =
        num("/solver/condition").map_or_else(|| "infinite".to_owned(), |c| format!("{c:.3e}"));
    Some(format!(
        "dbsloc: refine: {} corrections, {} landmark pairs; solver {solver}, rank {}, condition {condition}; minimum Jacobian {:.3}, {} folded voxels; inverse residual {:.4} mm mean, {:.4} mm max",
        r.corrections,
        r.landmarks,
        int("/solver/rank"),
        num("/jacobian/min").unwrap_or(f64::NAN),
        int("/jacobian/folded_voxels"),
        num("/inverse_residual_mm/mean").unwrap_or(f64::NAN),
        num("/inverse_residual_mm/max").unwrap_or(f64::NAN),
    ))
}

fn refine(a: &RefineArgs) -> CmdResult {
    let root = paths::absolute(&a.dataset_root);
    let opts = options_for(a.output_dir.as_deref(), &a.subj_id, &root)?;
    let sub = opts.resolve_subject().map_err(|e| bids_fail(&e))?;
    let mut log = |line: String| err_line(&line);
    let report = if a.revert {
        norm_refine::revert(&sub, &opts, &mut log)
    } else {
        norm_refine::save(&sub, &opts, &mut log)
    }
    .map_err(|e| pipeline_fail(&e))?;
    if let Some(line) = summary_line(&report) {
        err_line(&line);
    }
    out_json(
        &serde_json::to_value(&report).map_err(|e| Fail::new(1, format!("dbsloc: error: {e}")))?,
    );
    Ok(0)
}

fn export(a: &ExportArgs) -> CmdResult {
    let root = paths::absolute(&a.dataset_root);
    let opts = options_for(a.output_dir.as_deref(), &a.subj_id, &root)?;
    let sub = opts.resolve_subject().map_err(|e| bids_fail(&e))?;
    let mut log = |line: String| err_line(&line);
    let report =
        norm_export::export_leaddbs(&sub, &opts, &mut log).map_err(|e| pipeline_fail(&e))?;
    out_json(
        &serde_json::to_value(&report).map_err(|e| Fail::new(1, format!("dbsloc: error: {e}")))?,
    );
    Ok(0)
}

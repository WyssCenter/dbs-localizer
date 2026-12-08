// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use dbsloc_pipeline::bids::Subject;
use dbsloc_pipeline::norm_refine::{self, Correction, Frame, RecordChanges, RefineReport};
use dbsloc_pipeline::norm_snap::{self, SnapImages, SnapOutcome};
use dbsloc_pipeline::options::RunOptions;
use dbsloc_viz::warp_refine_app::{
    CorrectionEdit, FoldWarning, RecordEdit, RefineFrame, SnapAnswer, SnapMode, SnapMoved,
    SnapRequest, WarpRefineHost, WarpRefineRequest,
};

pub struct PipelineHost {
    root: PathBuf,
    output_dir: Option<PathBuf>,
    subj_id: String,
    converted_from: Option<Frame>,
}

pub fn host_converted(
    req: &WarpRefineRequest,
    converted_from: Option<Frame>,
) -> Option<Arc<dyn WarpRefineHost>> {
    let root = req.dataset_root.as_deref()?;
    Some(Arc::new(PipelineHost {
        root: dbsloc_pipeline::paths::absolute(root),
        output_dir: req
            .output_dir
            .as_deref()
            .map(dbsloc_pipeline::paths::absolute),
        subj_id: req.subj_id.clone(),
        converted_from,
    }))
}

pub fn frame_of(frame: RefineFrame) -> Frame {
    match frame {
        RefineFrame::Template => Frame::Template,
        RefineFrame::Native => Frame::Native,
    }
}

pub fn edit_of(changes: &RecordChanges) -> RecordEdit {
    RecordEdit {
        frame: match changes.frame {
            Frame::Template => RefineFrame::Template,
            Frame::Native => RefineFrame::Native,
        },
        stiffness: changes.stiffness,
        field_spacing_mm: changes.field_spacing_mm,
        corrections: changes
            .corrections
            .iter()
            .map(|c| CorrectionEdit {
                name: c.name.clone(),
                kind: c.kind.clone(),
                radius_mm: c.radius_mm,
                include: c.include,
                source: c.source.clone(),
                target: c.target.clone(),
                snap: c
                    .snap
                    .as_ref()
                    .and_then(|v| serde_json::from_value(v.clone()).ok()),
            })
            .collect(),
    }
}

pub fn changes(record: &RecordEdit) -> RecordChanges {
    RecordChanges {
        frame: frame_of(record.frame),
        stiffness: record.stiffness,
        field_spacing_mm: record.field_spacing_mm,
        corrections: record
            .corrections
            .iter()
            .map(|c| Correction {
                name: c.name.clone(),
                kind: c.kind.clone(),
                radius_mm: c.radius_mm,
                include: c.include,
                source: c.source.clone(),
                target: c.target.clone(),
                snap: c.snap.as_ref().and_then(|m| serde_json::to_value(m).ok()),
                created: None,
            })
            .collect(),
        converted_from: None,
    }
}

fn summary(report: &RefineReport, approved: bool, approval_error: Option<&str>) -> String {
    let mut parts = vec![match report.action {
        "applied" => format!(
            "Saved {} {} ({} landmark pairs)",
            report.corrections,
            if report.corrections == 1 {
                "correction"
            } else {
                "corrections"
            },
            report.landmarks
        ),
        "reverted" => "The automatic normalization was restored".to_owned(),
        "approved" => "The saved corrections are unchanged".to_owned(),
        _ => "Nothing to change".to_owned(),
    }];
    if let Some(e) = approval_error {
        parts.push(format!("the approval could not be written ({e})"));
    } else if approved {
        parts.push("normalization approved".into());
    }
    if !report.warnings.is_empty() {
        parts.push(format!("{} warnings in the log", report.warnings.len()));
    }
    if report.reconstruction == Some("invalidated") {
        parts.push("run reconstruct again".into());
    }
    parts.join("; ") + "."
}

impl PipelineHost {
    fn changes(&self, record: &RecordEdit) -> RecordChanges {
        let mut c = changes(record);
        c.converted_from = self.converted_from.filter(|f| *f != c.frame);
        c
    }

    fn subject(&self) -> Result<(Subject, RunOptions), String> {
        let mut opts = RunOptions::new(&self.root, &self.subj_id);
        opts.output_dir = self.output_dir.clone();
        let sub = opts
            .resolve_subject()
            .map_err(|e| format!("subject {}: {e}", self.subj_id))?;
        Ok((sub, opts))
    }
}

impl WarpRefineHost for PipelineHost {
    fn check(&self, record: &RecordEdit) -> Result<Option<FoldWarning>, String> {
        let (sub, opts) = self.subject()?;
        let check = norm_refine::check_changes(&sub, &opts, &self.changes(record))
            .map_err(|e| e.to_string())?;
        Ok(check.folds().then_some(FoldWarning {
            places: check.folded_voxels,
            volume_mm3: check.folded_mm3,
            jacobian_min: check.jacobian_min,
        }))
    }

    fn save(&self, record: &RecordEdit, approve: bool) -> Result<String, String> {
        let (sub, opts) = self.subject()?;
        let mut log = |line: String| eprintln!("{line}");
        let out = norm_refine::save_changes(&sub, &opts, &self.changes(record), approve, &mut log)
            .map_err(|e| e.to_string())?;
        Ok(summary(&out.report, approve, out.approval_error.as_deref()))
    }

    fn revert(&self) -> Result<String, String> {
        let (sub, opts) = self.subject()?;
        let mut log = |line: String| eprintln!("{line}");
        let report = norm_refine::revert(&sub, &opts, &mut log).map_err(|e| e.to_string())?;
        Ok(summary(&report, false, None))
    }

    fn snap(&self, request: &SnapRequest, cancel: &AtomicBool) -> Result<SnapAnswer, String> {
        let (sub, opts) = self.subject()?;
        let mode = match request.mode {
            SnapMode::LastCorrection => norm_snap::SnapMode::LastCorrection,
            SnapMode::AllCorrections => norm_snap::SnapMode::AllCorrections,
        };
        let images = SnapImages {
            subject: &request.subject_image,
            template: &request.template_image,
        };
        let out = norm_snap::snap_changes(
            &sub,
            &opts,
            &self.changes(&request.record),
            mode,
            images,
            Some(cancel),
        )
        .map_err(|e| e.to_string())?;
        Ok(snap_answer(&out))
    }
}

pub fn snap_answer(out: &SnapOutcome) -> SnapAnswer {
    let n = out.landmarks();
    let corrections = out.moved.len();
    SnapAnswer {
        moved: out
            .moved
            .iter()
            .map(|m| SnapMoved {
                index: m.index,
                name: m.name.clone(),
                previous_target: m.previous_target.clone(),
                target: m.target.clone(),
            })
            .collect(),
        message: format!(
            "Snap moved {n} {} of {corrections} {} ({}, {:.1} s).",
            if n == 1 { "target" } else { "targets" },
            if corrections == 1 {
                "correction"
            } else {
                "corrections"
            },
            out.engine,
            out.seconds
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_edits_become_record_changes_without_pipeline_stamps() {
        let record = RecordEdit {
            frame: RefineFrame::Native,
            stiffness: 1.5,
            field_spacing_mm: 3.0,
            corrections: vec![CorrectionEdit {
                name: "smudge_1".into(),
                kind: "smudge".into(),
                radius_mm: 12.5,
                include: false,
                source: vec![[1.0, 2.0, 3.0]],
                target: vec![[4.0, 5.0, 6.0]],
                snap: None,
            }],
        };
        let c = changes(&record);
        assert_eq!(c.frame, Frame::Native);
        assert_eq!((c.stiffness, c.field_spacing_mm), (1.5, 3.0));
        let k = &c.corrections[0];
        assert_eq!(
            (k.name.as_str(), k.kind.as_str(), k.radius_mm, k.include),
            ("smudge_1", "smudge", 12.5, false)
        );
        assert_eq!(
            (k.source.clone(), k.target.clone()),
            (vec![[1.0, 2.0, 3.0]], vec![[4.0, 5.0, 6.0]])
        );
        assert!(k.snap.is_none() && k.created.is_none());
        let mut req: WarpRefineRequest = serde_json::from_str(
            r#"{"subj_id":"01","space":"S","forward_xfm":"f.h5","inverse_xfm":"i.h5","template_nii":"t.nii.gz","subject_images":[]}"#,
        )
        .unwrap();
        assert!(host_converted(&req, None).is_none());
        req.dataset_root = Some(PathBuf::from("data"));
        assert!(host_converted(&req, None).is_some());
    }

    #[test]
    fn a_snap_mark_crosses_between_the_view_and_the_record() {
        let mark = dbsloc_viz::warp_refine_app::SnapMark {
            mode: SnapMode::AllCorrections,
            previous_target: vec![[1.0, 2.0, 3.0]],
        };
        let record = RecordEdit {
            frame: RefineFrame::Template,
            stiffness: 0.1,
            field_spacing_mm: 2.0,
            corrections: vec![CorrectionEdit {
                name: "point_1".into(),
                kind: "point".into(),
                radius_mm: 10.0,
                include: true,
                source: vec![[0.0; 3]],
                target: vec![[4.0, 5.0, 6.0]],
                snap: Some(mark.clone()),
            }],
        };
        let c = changes(&record);
        assert_eq!(
            c.corrections[0].snap,
            Some(norm_snap::snap_mark(
                norm_snap::SnapMode::AllCorrections,
                &[[1.0, 2.0, 3.0]]
            ))
        );
        assert_eq!(edit_of(&c), record);
        let out = SnapOutcome {
            mode: norm_snap::SnapMode::LastCorrection,
            moved: vec![norm_snap::SnapMoved {
                index: 0,
                name: "point_1".into(),
                previous_target: vec![[4.0, 5.0, 6.0]],
                target: vec![[4.5, 5.0, 6.0]],
            }],
            engine: "wgpu".into(),
            grid: [60, 60, 60],
            seconds: 1.25,
        };
        let answer = snap_answer(&out);
        assert_eq!(
            answer.message,
            "Snap moved 1 target of 1 correction (wgpu, 1.2 s)."
        );
        assert_eq!(answer.moved[0].target, vec![[4.5, 5.0, 6.0]]);
    }

    #[test]
    fn the_summary_names_an_unchanged_save_and_a_failed_approval() {
        let report = RefineReport {
            action: "approved",
            record: PathBuf::from("record.json"),
            state: Some("applied"),
            corrections: 1,
            landmarks: 1,
            applied: None,
            images: 0,
            warnings: Vec::new(),
            invalidation: None,
            reconstruction: None,
        };
        assert_eq!(
            summary(&report, true, None),
            "The saved corrections are unchanged; normalization approved."
        );
        assert_eq!(
            summary(&report, true, Some("disk full")),
            "The saved corrections are unchanged; the approval could not be written (disk full)."
        );
    }
}

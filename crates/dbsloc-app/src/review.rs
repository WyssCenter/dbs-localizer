// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

use dbsloc_pipeline::stages::Stage;
use dbsloc_pipeline::{
    apply_decisions, slide_approved, slide_rejected, PngWriter, ReviewHook, ReviewOutcome,
    ReviewRequest,
};
use dbsloc_ui::{
    BrainshiftMaskChoice, BRAINSHIFT_FINE_UNAVAILABLE, BRAINSHIFT_MASKS_SOURCE_HOVER,
    BRAINSHIFT_MASK_HOVER, BRAINSHIFT_MASK_LABEL,
};
use dbsloc_viz::checkreg_app::{CheckregReviewPanel, ReviewMode};
use dbsloc_viz::checkreg_view::ReviewDecision;
use eframe::egui;

use crate::panels::{callout, em, palette, popout_window, PopoutBar, STAGE_META};

pub const REVIEW_CLOSED: &str = "the review window closed";

pub const REVIEW_RUN_ENDED: &str =
    "The run no longer waits for this review, so the correction was not computed again.";

const VERDICT_POLL: Duration = Duration::from_millis(100);

const POPOUT_SALT: &str = "dbsloc_review_popout";
const POPOUT_TITLE: &str = "Registration review - Wyss DBS Localizer";
const POPOUT_NAME: &str = "the registration review";

pub struct BridgeMsg {
    pub request: ReviewRequest,
    pub verdict: mpsc::Sender<ReviewOutcome>,
}

pub fn await_verdict(
    request: &ReviewRequest,
    cancel: Option<&AtomicBool>,
    to_ui: &mpsc::Sender<BridgeMsg>,
    notify: &dyn Fn(),
) -> ReviewOutcome {
    let (verdict_tx, verdict_rx) = mpsc::channel();
    let msg = BridgeMsg {
        request: request.clone(),
        verdict: verdict_tx,
    };
    if to_ui.send(msg).is_err() {
        return ReviewOutcome::Failed(REVIEW_CLOSED.to_owned());
    }
    notify();
    loop {
        match verdict_rx.recv_timeout(VERDICT_POLL) {
            Ok(outcome) => return outcome,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
                    return ReviewOutcome::Cancelled;
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return ReviewOutcome::Failed(REVIEW_CLOSED.to_owned());
            }
        }
    }
}

pub fn make_hook(to_ui: mpsc::Sender<BridgeMsg>, ctx: egui::Context) -> Arc<ReviewHook> {
    Arc::new(move |request, cancel| {
        await_verdict(request, cancel, &to_ui, &|| ctx.request_repaint())
    })
}

/// The gate of a deferred review: it returns at once, so the method log (not yet approved)
/// stops the subject at this registration; the slides are written for the later review.
pub fn defer_setup() -> dbsloc_pipeline::ReviewSetup {
    dbsloc_pipeline::ReviewSetup {
        hook: Arc::new(|_request, _cancel| ReviewOutcome::Decided),
        png: PngWriter::default(),
        refine: Some(Arc::new(|_request, _cancel| {
            dbsloc_pipeline::norm_refine::GateOutcome::Deferred
        })),
    }
}

pub const REVIEW_REFINE_LABEL: &str = "Refine…";
pub const REVIEW_REFINE_HOVER: &str = "Open Refine normalization for this subject to correct the normalization by hand. The review stays open; after a save, review the normalization again";
pub const REVIEW_REFINE_DURING_RUN: &str = "Available when the run has finished. Tick Refine by hand after Normalize to correct the normalization during a run";

pub const BRAINSHIFT_REJECT_TEXT: &str =
    "The correction is not applied. Approve a recomputed result, or run without the brain-shift step.";
pub const BRAINSHIFT_SHIFT_HOVER: &str = "How far the correction moves the points inside the subcortical mask: the mean and the largest distance, in millimetres. A large shift deserves a close look at the slides";
pub const BRAINSHIFT_RECOMPUTE_LABEL: &str = "Compute again with this mask";
pub const BRAINSHIFT_RECOMPUTE_HOVER: &str = "Compute the brain-shift correction again with the chosen mask. The new result replaces the slides and the run waits for your decision again";
pub const BRAINSHIFT_RECOMPUTE_AFTER_RUN: &str = "Available while a run waits at this review. To compute again now, choose the mask beside the Brain-shift correction step in the Pipeline tab and run that step again";
pub const BRAINSHIFT_REJECT_HOVER: &str = "What Reject does for the brain-shift correction";
pub const BRAINSHIFT_KEEP_FINE_LABEL: &str = "Use the fine result";
pub const BRAINSHIFT_KEEP_FINE_HOVER: &str = "Compute the correction again and keep the fine step's result although the check rejected it. The method log and the methods text record the override; the run waits for your decision again";
pub const BRAINSHIFT_STABLE_FINE_USED: &str =
    "Fine step computed with the more stable schedule, which differs from Lead-DBS's.";
pub const BRAINSHIFT_STABLE_FINE_LABEL: &str = "More stable fine step (differs from Lead-DBS)";
pub const BRAINSHIFT_STABLE_FINE_HOVER: &str = "Runs the fine step with a shorter schedule that gave more repeatable results in our tests. The result differs from Lead-DBS's and has not been compared with expert localizations. Off by default";
pub const BRAINSHIFT_STABLE_FINE_UNAVAILABLE: &str =
    "Available only with the mask Coarse, then fine subcortical masks";
pub const BRAINSHIFT_STABLE_FINE_TITLE: &str = "Turn on the more stable fine step?";
pub const BRAINSHIFT_STABLE_FINE_TEXT: [&str; 4] = [
    "What changes: the last registration step of the brain-shift correction, the one inside the fine subcortical mask, runs a shorter schedule than Lead-DBS uses. It skips the coarsest image levels that Lead-DBS starts with and runs fewer iterations. The earlier steps stay as they are.",
    "Why: at those coarsest levels the fine mask holds only a few hundred sample points, so the optimizer can jump to a wrong result. We tested on 11 post-op CT scans from the publicly available open-DBS dataset. The differences between repeated runs (95th percentile) fell from 1.6 mm to 0.6 mm with ANTs and from 1.4 mm to 0.7 mm with the GPU engine, and runs that went far off fell from 12 of 154 to none of 66.",
    "What you give up: the result is no longer identical to Lead-DBS's, and it has not been checked against expert localizations. The default copies Lead-DBS exactly.",
    "The method log and the methods text record that this schedule was used.",
];
pub const BRAINSHIFT_STABLE_FINE_ON: &str = "Turn on";
pub const BRAINSHIFT_CHECKS_HOVER: &str = "The fine step is rejected when it moves the fine mask by more than 2.5 mm on average or changes a scale by more than 12 % compared with the coarse result; on a post-op CT the correction stops when more than 5 % of the CT voxels inside the coarse mask hold no signal";

pub fn brainshift_checks_lines(
    summary: Option<&dbsloc_pipeline::brainshift::ReviewSummary>,
) -> Vec<String> {
    let Some(s) = summary else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if let Some(g) = s.fine_guard.filter(|g| g.rejected()) {
        let mut parts = Vec::new();
        if g.displacement_over() {
            parts.push(format!(
                "moved the fine mask by {:.2} mm on average (limit {} mm)",
                g.mean_displacement_mm,
                dbsloc_pipeline::brainshift::FINE_DISPLACEMENT_LIMIT_MM
            ));
        }
        if g.scale_over() {
            parts.push(format!(
                "changed a scale by {:.1} % (limit {:.0} %)",
                g.max_scale_change * 100.0,
                dbsloc_pipeline::brainshift::FINE_SCALE_CHANGE_LIMIT * 100.0
            ));
        }
        let measures = format!("it {}", parts.join(" and "));
        out.push(if g.overridden {
            format!("Fine step kept on request although {measures}.")
        } else {
            format!("Fine step rejected: {measures}. The slides show the coarse result.")
        });
    }
    if s.stable_fine {
        out.push(BRAINSHIFT_STABLE_FINE_USED.to_owned());
    }
    if let Some(why) = &s.fine_dropped {
        out.push(format!(
            "Fine step not used: {why}. The slides show the coarse result."
        ));
    }
    if let Some(c) = s.ct_check.filter(|c| c.overridden) {
        out.push(format!(
            "CT signal check overridden: {:.1} % of the CT voxels inside the coarse mask hold no signal (limit {:.0} %).",
            c.zero_fraction * 100.0,
            dbsloc_pipeline::brainshift::CT_ZERO_FRACTION_LIMIT * 100.0
        ));
    }
    out
}

fn fine_rejected(summary: Option<&dbsloc_pipeline::brainshift::ReviewSummary>) -> bool {
    summary
        .and_then(|s| s.fine_guard)
        .is_some_and(|g| g.rejected() && !g.overridden)
}

pub fn brainshift_shift_text(
    summary: Option<&dbsloc_pipeline::brainshift::ReviewSummary>,
) -> String {
    match summary.and_then(|s| s.shift_mean_mm.zip(s.shift_max_mm)) {
        Some((mean, max)) => format!("Computed shift: mean {mean:.2} mm, largest {max:.2} mm"),
        None => "Computed shift: not recorded".to_owned(),
    }
}

pub fn brainshift_masks_line(
    summary: Option<&dbsloc_pipeline::brainshift::ReviewSummary>,
) -> Option<String> {
    let s = summary?;
    if s.mask == Some(dbsloc_pipeline::options::BrainshiftMask::None) {
        return None;
    }
    let source = s.mask_source?;
    Some(crate::panels::brainshift_masks_source_text(
        source == dbsloc_pipeline::subcortical_mask::MaskSource::Dbsloc,
        s.mask_dir.as_deref(),
    ))
}

pub fn review_header(stage: Stage, subj_id: &str) -> String {
    let title = STAGE_META
        .iter()
        .find(|m| m.stage == stage)
        .map_or(stage.label(), |m| m.title);
    let subject = if subj_id.starts_with("sub-") {
        subj_id.to_owned()
    } else {
        format!("sub-{subj_id}")
    };
    format!("Registration review · {title} · {subject}")
}

pub fn request_from_manifest(path: &std::path::Path) -> Result<ReviewRequest, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read manifest {}: {e}", path.display()))?;
    let manifest: dbsloc_viz::checkreg_app::CheckregManifest =
        serde_json::from_str(&text).map_err(|e| format!("bad manifest {}: {e}", path.display()))?;
    let first = manifest
        .slides
        .first()
        .ok_or_else(|| format!("manifest {} has no slides", path.display()))?;
    let (stage, branch) = match first.branch.as_str() {
        "coreg" => (Stage::Coregister, "coreg"),
        "brainshift" => (Stage::Brainshift, "brainshift"),
        _ => (Stage::Normalize, "norm"),
    };
    let method_log = first
        .method_log
        .clone()
        .unwrap_or_else(|| path.with_file_name("method_log.json"));
    let slides = manifest
        .slides
        .iter()
        .map(|s| dbsloc_pipeline::checkreg::SlideSpec {
            moving: s.moving.clone(),
            fixed: s.fixed.clone(),
            branch,
            modality: s.modality.clone().unwrap_or_default(),
            method_log: s.method_log.clone().unwrap_or_else(|| method_log.clone()),
            preproc: false,
        })
        .collect();
    Ok(ReviewRequest {
        stage,
        branch: branch.to_owned(),
        manifest: path.to_path_buf(),
        slides,
        subj_id: manifest.subj_id.clone(),
        method_log,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReviewOwner {
    pub bids_dir: PathBuf,
    pub subject: String,
}

#[derive(Default)]
pub struct ReviewOutput {
    pub errors: Vec<String>,
    pub answered: Option<(Stage, bool)>,
    pub reviewed: Option<(Stage, bool)>,
    pub reviewed_owner: Option<ReviewOwner>,
    pub decided: bool,
    pub refine: Option<ReviewOwner>,
    pub recompute: Option<BrainshiftMaskChoice>,
    pub keep_fine: bool,
}

impl ReviewOutput {
    pub fn merge(&mut self, other: ReviewOutput) {
        self.errors.extend(other.errors);
        if other.answered.is_some() {
            self.answered = other.answered;
        }
        if other.reviewed.is_some() {
            self.reviewed = other.reviewed;
            self.reviewed_owner = other.reviewed_owner;
        }
        self.decided |= other.decided;
        if other.refine.is_some() {
            self.refine = other.refine;
        }
        if other.recompute.is_some() {
            self.recompute = other.recompute;
            self.keep_fine = other.keep_fine;
        }
    }
}

pub fn initial_slide_states(slides: &[(PathBuf, String, Option<String>)]) -> Vec<Option<bool>> {
    slides
        .iter()
        .map(|(log, branch, modality)| {
            if slide_approved(log, branch, modality.as_deref()) {
                Some(true)
            } else if !is_scalar_branch(branch) && slide_rejected(log, branch, modality.as_deref())
            {
                Some(false)
            } else {
                None
            }
        })
        .collect()
}

fn is_scalar_branch(branch: &str) -> bool {
    matches!(
        branch.to_lowercase().as_str(),
        "norm" | "normalization" | "brainshift"
    )
}

struct Session {
    inner: CheckregReviewPanel,
    request: ReviewRequest,
    verdict: Option<mpsc::Sender<ReviewOutcome>>,
    decisions: Vec<Option<bool>>,
    initial: Vec<Option<bool>>,
    error: Option<String>,
    after_run: bool,
    owner: ReviewOwner,
    brainshift: Option<BrainshiftReview>,
}

struct BrainshiftReview {
    mask: BrainshiftMaskChoice,
    summary: Option<dbsloc_pipeline::brainshift::ReviewSummary>,
}

impl BrainshiftReview {
    fn read(method_log: &std::path::Path) -> BrainshiftReview {
        let summary = dbsloc_pipeline::brainshift::review_summary(method_log);
        let mask = summary
            .as_ref()
            .and_then(|s| s.mask)
            .and_then(|m| BrainshiftMaskChoice::from_value(m.as_str()))
            .unwrap_or_default();
        BrainshiftReview { mask, summary }
    }

    fn offer_masks(&mut self, own: bool) {
        if own && self.mask == BrainshiftMaskChoice::CoarseFine {
            self.mask = BrainshiftMaskChoice::Coarse;
        }
    }
}

impl Session {
    fn slide_log(&self, slide: usize) -> Option<(PathBuf, String, Option<String>)> {
        let s = self.inner.manifest().slides.get(slide)?;
        let of_request = s.branch.eq_ignore_ascii_case(&self.request.branch);
        let log = if of_request && !self.request.method_log.as_os_str().is_empty() {
            self.request.method_log.clone()
        } else {
            s.method_log
                .clone()
                .unwrap_or_else(|| self.request.method_log.clone())
        };
        Some((log, s.branch.clone(), s.modality.clone()))
    }

    fn effective(&self) -> Vec<Option<bool>> {
        self.decisions
            .iter()
            .zip(&self.initial)
            .map(|(d, i)| d.or(*i))
            .collect()
    }

    fn refresh_states(&mut self) {
        let states = self.effective();
        self.inner.set_slide_states(states);
    }

    fn apply(&mut self, decision: ReviewDecision) -> Result<(), String> {
        let (log, branch, modality) = self
            .slide_log(decision.slide)
            .ok_or_else(|| format!("slide {} does not exist", decision.slide + 1))?;
        let Some(slot) = self.decisions.get_mut(decision.slide) else {
            return Err(format!("slide {} does not exist", decision.slide + 1));
        };
        let previous = *slot;
        *slot = Some(decision.approved());
        let to_write: Vec<(Option<String>, bool)> = if is_scalar_branch(&branch) {
            let siblings: Vec<(Option<String>, Option<bool>)> = (0..self.decisions.len())
                .filter_map(|i| {
                    let (l, b, m) = self.slide_log(i)?;
                    if l != log || !is_scalar_branch(&b) {
                        return None;
                    }
                    Some((m, self.decisions[i].or(self.initial[i])))
                })
                .collect();
            if siblings.iter().any(|(_, s)| *s == Some(false)) {
                vec![(None, false)]
            } else if siblings.iter().all(|(_, s)| *s == Some(true)) {
                vec![(None, true)]
            } else {
                Vec::new()
            }
        } else {
            vec![(modality, decision.approved())]
        };
        if let Err(e) = apply_decisions(&log, &branch, &to_write) {
            self.decisions[decision.slide] = previous;
            return Err(format!("could not record the decision in {e}"));
        }
        self.refresh_states();
        Ok(())
    }

    fn refresh_initial_states(&mut self) {
        let slides: Vec<_> = (0..self.decisions.len())
            .filter_map(|i| self.slide_log(i))
            .collect();
        self.initial = initial_slide_states(&slides);
        self.refresh_states();
    }

    fn complete(&self) -> bool {
        if self.decisions.is_empty() {
            return false;
        }
        if self.after_run {
            self.decisions.iter().any(Option::is_some)
                && self.effective().iter().all(Option::is_some)
        } else {
            self.decisions.iter().all(Option::is_some)
        }
    }

    fn all_approved(&self) -> bool {
        self.effective().iter().all(|s| *s == Some(true))
    }
}

#[derive(Default)]
pub struct ReviewPanel {
    session: Option<Session>,
    last_result: Option<String>,
    notice_error: Option<String>,
    popped_out: bool,
    keep_popout: bool,
    refine_block: Option<&'static str>,
    own_masks_now: bool,
}

impl ReviewPanel {
    pub fn set_refine_block(&mut self, why: Option<&'static str>) {
        self.refine_block = why;
    }

    pub fn set_own_masks_now(&mut self, own: bool) {
        self.own_masks_now = own;
    }

    pub fn begin(&mut self, msg: BridgeMsg, owner: ReviewOwner) -> Result<(), String> {
        let BridgeMsg { request, verdict } = msg;
        let inner = match CheckregReviewPanel::from_manifest_path(&request.manifest) {
            Ok(panel) => panel,
            Err(e) => {
                let _ = verdict.send(ReviewOutcome::Failed(e.clone()));
                return Err(e);
            }
        };
        self.install(request, inner, Some(verdict), ReviewMode::DuringRun, owner);
        Ok(())
    }

    pub fn begin_after_run(
        &mut self,
        request: ReviewRequest,
        owner: ReviewOwner,
    ) -> Result<(), String> {
        let inner = CheckregReviewPanel::from_manifest_path(&request.manifest)?;
        self.install(request, inner, None, ReviewMode::AfterRun, owner);
        if let Some(session) = self.session.as_mut() {
            session.refresh_initial_states();
        }
        Ok(())
    }

    fn install(
        &mut self,
        request: ReviewRequest,
        mut inner: CheckregReviewPanel,
        verdict: Option<mpsc::Sender<ReviewOutcome>>,
        mode: ReviewMode,
        owner: ReviewOwner,
    ) {
        inner.set_mode(mode);
        let n = inner.slide_count();
        inner.set_slide_states(vec![None; n]);
        let brainshift = (request.stage == Stage::Brainshift)
            .then(|| BrainshiftReview::read(&request.method_log));
        self.session = Some(Session {
            inner,
            request,
            verdict,
            decisions: vec![None; n],
            initial: vec![None; n],
            error: None,
            after_run: mode == ReviewMode::AfterRun,
            owner,
            brainshift,
        });
        self.last_result = None;
        self.notice_error = None;
        self.keep_popout = false;
    }

    pub fn volumes_ready(&self) -> bool {
        self.session
            .as_ref()
            .is_some_and(|s| s.inner.has_volumes() || s.inner.load_error().is_some())
    }

    pub fn session_stage(&self) -> Option<Stage> {
        self.session.as_ref().map(|s| s.request.stage)
    }

    pub fn set_notice_error(&mut self, message: Option<String>) {
        self.notice_error = message;
    }

    pub fn end_run(&mut self) {
        self.session = None;
        self.popped_out = false;
        self.keep_popout = false;
    }

    pub fn pop_out(&mut self) {
        self.popped_out = self.session.is_some();
    }

    pub fn show(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) -> ReviewOutput {
        let mut out = ReviewOutput::default();
        if self.session.is_none() {
            if !self.keep_popout {
                self.popped_out = false;
            }
            self.placeholder(ui);
            return out;
        }
        if !self.popped_out
            && ui.input_mut(|i| {
                i.consume_shortcut(&egui::KeyboardShortcut::new(
                    egui::Modifiers::NONE,
                    egui::Key::F11,
                ))
            })
        {
            self.popped_out = true;
            ctx.request_repaint();
        }
        if self.popped_out {
            self.popped_notice(ui);
            return out;
        }
        self.session_ui(ui, None, &mut out);
        self.finish(&mut out);
        out
    }

    pub fn show_popout(&mut self, ctx: &egui::Context) -> ReviewOutput {
        let mut out = ReviewOutput::default();
        if !self.popped_out {
            return out;
        }
        if self.session.is_none() {
            if !self.keep_popout {
                self.popped_out = false;
                ctx.request_repaint();
                return out;
            }
            let bring_back = popout_window(
                ctx,
                POPOUT_SALT,
                POPOUT_TITLE,
                POPOUT_NAME,
                true,
                |ui, _bar| self.placeholder(ui),
            );
            if bring_back {
                self.popped_out = false;
                self.keep_popout = false;
                ctx.request_repaint();
            }
            return out;
        }
        let bring_back = popout_window(
            ctx,
            POPOUT_SALT,
            POPOUT_TITLE,
            POPOUT_NAME,
            true,
            |ui, bar| {
                self.session_ui(ui, Some(bar), &mut out);
                self.finish(&mut out);
            },
        );
        if bring_back {
            self.popped_out = false;
            ctx.request_repaint();
        }
        out
    }

    fn placeholder(&self, ui: &mut egui::Ui) {
        let pal = palette(ui);
        let unit = em(ui);
        ui.vertical_centered(|ui| {
            ui.add_space(unit * 2.0);
            ui.add(
                egui::Label::new(
                    egui::RichText::new("No registration is waiting for review.")
                        .color(pal.text_muted),
                )
                .selectable(false),
            );
            if let Some(error) = &self.notice_error {
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(format!("⚠ {error}"))
                            .small()
                            .color(pal.warn),
                    )
                    .wrap()
                    .selectable(false),
                );
            }
            if let Some(result) = &self.last_result {
                ui.add(
                    egui::Label::new(egui::RichText::new(result).small().color(pal.text_muted))
                        .selectable(false),
                );
            }
            ui.add_space(unit * 0.4);
            ui.add(
                egui::Label::new(
                    egui::RichText::new(
                        "A finished step can be reviewed from its step card in the Pipeline tab.",
                    )
                    .small()
                    .color(pal.text_muted),
                )
                .wrap()
                .selectable(false),
            );
        });
    }

    fn popped_notice(&mut self, ui: &mut egui::Ui) {
        let pal = palette(ui);
        let unit = em(ui);
        ui.vertical_centered(|ui| {
            ui.add_space(unit * 2.0);
            ui.add(
                egui::Label::new(
                    egui::RichText::new("The registration review is open in a separate window.")
                        .color(pal.text_muted),
                )
                .selectable(false),
            );
            ui.add_space(unit * 0.5);
            if ui
                .button("Dock to main window")
                .on_hover_text(
                    "Close the separate window and show the registration review in the main window again",
                )
                .clicked()
            {
                self.popped_out = false;
                ui.ctx().request_repaint();
            }
        });
    }

    fn session_ui(
        &mut self,
        ui: &mut egui::Ui,
        mut bar: Option<&mut PopoutBar>,
        out: &mut ReviewOutput,
    ) {
        let pal = palette(ui);
        let mut pop = false;
        let mut refine = false;
        let refine_block = self.refine_block;
        let own_masks = self.own_masks_now;
        let Some(session) = self.session.as_mut() else {
            return;
        };
        ui.horizontal_wrapped(|ui| {
            ui.add(
                egui::Label::new(
                    egui::RichText::new(review_header(
                        session.request.stage,
                        &session.request.subj_id,
                    ))
                    .strong(),
                )
                .selectable(false),
            );
            ui.add(
                egui::Label::new(
                    egui::RichText::new(if session.after_run {
                        "Decisions are saved as you make them."
                    } else {
                        "The run waits for your decision."
                    })
                    .small()
                    .color(pal.text_muted),
                )
                .selectable(false),
            );
            if session.request.stage == Stage::Normalize
                && ui
                    .add_enabled(
                        session.after_run && refine_block.is_none(),
                        egui::Button::new(REVIEW_REFINE_LABEL),
                    )
                    .on_hover_text(REVIEW_REFINE_HOVER)
                    .on_disabled_hover_text(
                        refine_block
                            .filter(|_| session.after_run)
                            .unwrap_or(REVIEW_REFINE_DURING_RUN),
                    )
                    .clicked()
            {
                refine = true;
            }
            if let Some(bar) = bar.as_deref_mut() {
                bar.show(ui);
            }
            if bar.is_none()
                && ui
                    .button("Open review in separate window")
                    .on_hover_text(
                        "Show the registration review in a separate window that can be maximised or set to full screen (F11)",
                    )
                    .clicked()
            {
                pop = true;
            }
        });
        let mut action = BrainshiftAction::None;
        if let Some(bs) = session.brainshift.as_mut() {
            let waiting = session.verdict.is_some();
            action = brainshift_controls(ui, bs, waiting, own_masks, &pal);
        }
        if let Some(err) = session.error.clone() {
            callout(ui, pal.err, "Decision not recorded", |ui| {
                ui.add(egui::Label::new(egui::RichText::new(err).monospace().small()).wrap());
            });
        }
        if refine {
            out.refine = Some(session.owner.clone());
        }
        let decisions = session.inner.show(ui);
        for decision in decisions {
            match session.apply(decision) {
                Ok(()) => {
                    session.error = None;
                    out.decided = true;
                }
                Err(e) => {
                    session.error = Some(e);
                }
            }
        }
        match action {
            BrainshiftAction::Recompute(mask) => self.recompute(mask, out),
            BrainshiftAction::KeepFine => self.keep_fine(out),
            BrainshiftAction::None => {}
        }
        if pop {
            self.popped_out = true;
            ui.ctx().request_repaint();
        }
    }

    pub fn recompute_now(&mut self, mask: BrainshiftMaskChoice) -> ReviewOutput {
        let mut out = ReviewOutput::default();
        self.recompute(mask, &mut out);
        out
    }

    #[cfg(test)]
    pub fn keep_fine_now(&mut self) -> ReviewOutput {
        let mut out = ReviewOutput::default();
        self.keep_fine(&mut out);
        out
    }

    fn keep_fine(&mut self, out: &mut ReviewOutput) {
        let Some(session) = self.session.take() else {
            return;
        };
        let Some(verdict) = &session.verdict else {
            self.session = Some(session);
            return;
        };
        if verdict.send(ReviewOutcome::KeepFine).is_err() {
            self.notice_error = Some(REVIEW_RUN_ENDED.to_owned());
            return;
        }
        self.keep_popout = self.popped_out;
        self.last_result = Some(
            "brainshift: computing the correction again and keeping the fine step's result."
                .to_owned(),
        );
        out.recompute = Some(BrainshiftMaskChoice::CoarseFine);
        out.keep_fine = true;
    }

    fn recompute(&mut self, mask: BrainshiftMaskChoice, out: &mut ReviewOutput) {
        let Some(session) = self.session.take() else {
            return;
        };
        let Some(verdict) = &session.verdict else {
            self.session = Some(session);
            return;
        };
        let value =
            dbsloc_pipeline::options::BrainshiftMask::parse(mask.value()).unwrap_or_default();
        if verdict.send(ReviewOutcome::Recompute(value)).is_err() {
            self.notice_error = Some(REVIEW_RUN_ENDED.to_owned());
            return;
        }
        self.keep_popout = self.popped_out;
        self.last_result = Some(format!(
            "brainshift: computing the correction again with the mask: {}.",
            mask.label()
        ));
        out.recompute = Some(mask);
    }

    fn finish(&mut self, out: &mut ReviewOutput) {
        let Some(session) = self.session.as_ref() else {
            return;
        };
        if !session.complete() {
            return;
        }
        let approved = session.all_approved();
        let stage = session.request.stage;
        let after_run = session.after_run;
        let owner = session.owner.clone();
        if let Some(verdict) = &session.verdict {
            let _ = verdict.send(ReviewOutcome::Decided);
        }
        let mut result = format!(
            "{}: registration {}.",
            stage.label(),
            if approved { "approved" } else { "rejected" }
        );
        if stage == Stage::Brainshift && !approved {
            result = format!("{result} {BRAINSHIFT_REJECT_TEXT}");
        }
        self.last_result = Some(result);
        self.session = None;
        if after_run {
            out.reviewed = Some((stage, approved));
            out.reviewed_owner = Some(owner);
        } else {
            out.answered = Some((stage, approved));
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BrainshiftAction {
    None,
    Recompute(BrainshiftMaskChoice),
    KeepFine,
}

fn brainshift_controls(
    ui: &mut egui::Ui,
    bs: &mut BrainshiftReview,
    waiting: bool,
    own: bool,
    pal: &crate::app::tokens::Palette,
) -> BrainshiftAction {
    bs.offer_masks(own);
    let mut clicked = false;
    let mut keep_fine = false;
    ui.horizontal_wrapped(|ui| {
        ui.add(egui::Label::new(brainshift_shift_text(bs.summary.as_ref())).selectable(false))
            .on_hover_text(BRAINSHIFT_SHIFT_HOVER);
        ui.separator();
        ui.add(egui::Label::new(format!("{BRAINSHIFT_MASK_LABEL}:")).selectable(false))
            .on_hover_text(BRAINSHIFT_MASK_HOVER);
        ui.add_enabled_ui(waiting, |ui| {
            egui::ComboBox::from_id_salt("review_brainshift_mask")
                .selected_text(bs.mask.label())
                .show_ui(ui, |ui| {
                    for choice in BrainshiftMaskChoice::ALL {
                        let offered = !(own && choice == BrainshiftMaskChoice::CoarseFine);
                        ui.add_enabled_ui(offered, |ui| {
                            ui.selectable_value(&mut bs.mask, choice, choice.label())
                                .on_hover_text(choice.hover())
                                .on_disabled_hover_text(BRAINSHIFT_FINE_UNAVAILABLE);
                        });
                    }
                })
                .response
                .on_hover_text(BRAINSHIFT_MASK_HOVER)
                .on_disabled_hover_text(BRAINSHIFT_RECOMPUTE_AFTER_RUN);
        });
        clicked = ui
            .add_enabled(waiting, egui::Button::new(BRAINSHIFT_RECOMPUTE_LABEL))
            .on_hover_text(BRAINSHIFT_RECOMPUTE_HOVER)
            .on_disabled_hover_text(BRAINSHIFT_RECOMPUTE_AFTER_RUN)
            .clicked();
    });
    if let Some(text) = brainshift_masks_line(bs.summary.as_ref()) {
        ui.add(
            egui::Label::new(egui::RichText::new(text).small().color(pal.text_muted))
                .wrap()
                .selectable(false),
        )
        .on_hover_text(BRAINSHIFT_MASKS_SOURCE_HOVER);
    }
    let checks = brainshift_checks_lines(bs.summary.as_ref());
    if !checks.is_empty() {
        ui.horizontal_wrapped(|ui| {
            for line in &checks {
                ui.add(
                    egui::Label::new(egui::RichText::new(line).color(pal.warn))
                        .wrap()
                        .selectable(false),
                )
                .on_hover_text(BRAINSHIFT_CHECKS_HOVER);
            }
            if fine_rejected(bs.summary.as_ref()) {
                keep_fine = ui
                    .add_enabled(waiting, egui::Button::new(BRAINSHIFT_KEEP_FINE_LABEL))
                    .on_hover_text(BRAINSHIFT_KEEP_FINE_HOVER)
                    .on_disabled_hover_text(BRAINSHIFT_RECOMPUTE_AFTER_RUN)
                    .clicked();
            }
        });
    }
    ui.add(
        egui::Label::new(
            egui::RichText::new(format!("Reject: {BRAINSHIFT_REJECT_TEXT}"))
                .small()
                .color(pal.text_muted),
        )
        .wrap()
        .selectable(false),
    )
    .on_hover_text(BRAINSHIFT_REJECT_HOVER);
    if keep_fine {
        BrainshiftAction::KeepFine
    } else if clicked {
        BrainshiftAction::Recompute(bs.mask)
    } else {
        BrainshiftAction::None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dbsloc_pipeline::apply_approval;
    use dbsloc_pipeline::checkreg::SlideSpec;
    use dbsloc_viz::checkreg_app::{CheckregManifest, CheckregSlide};
    use dbsloc_viz::checkreg_view::ReviewAction;
    use std::thread;
    use std::time::Instant;

    fn request(stage: Stage) -> ReviewRequest {
        ReviewRequest {
            stage,
            branch: "coreg".to_owned(),
            manifest: PathBuf::from("manifest.json"),
            slides: Vec::<SlideSpec>::new(),
            subj_id: "01".to_owned(),
            method_log: PathBuf::from("log.json"),
        }
    }

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("dbsloc_review_{}_{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        dir
    }

    fn session(log: &std::path::Path, branch: &str, modalities: &[&str]) -> Session {
        let slides = modalities
            .iter()
            .map(|m| CheckregSlide {
                checkreg_png: PathBuf::from("a.png"),
                moving: PathBuf::from("m.nii"),
                fixed: PathBuf::from("f.nii"),
                branch: branch.to_owned(),
                modality: Some((*m).to_owned()),
                method_log: Some(log.to_path_buf()),
                note: None,
            })
            .collect();
        let manifest = CheckregManifest {
            manifest_version: 1,
            subj_id: "01".to_owned(),
            active: 0,
            slides,
            subj_dir: None,
        };
        let mut panel = ReviewPanel::default();
        let mut req = request(Stage::Coregister);
        req.branch = branch.to_owned();
        req.method_log = log.to_path_buf();
        panel.install(
            req,
            CheckregReviewPanel::from_manifest(manifest),
            None,
            ReviewMode::DuringRun,
            owner(),
        );
        panel.session.take().expect("session")
    }

    fn owner() -> ReviewOwner {
        ReviewOwner {
            bids_dir: PathBuf::from("bids"),
            subject: "01".to_owned(),
        }
    }

    fn decision(slide: usize, action: ReviewAction) -> ReviewDecision {
        ReviewDecision { slide, action }
    }

    #[test]
    fn a_manifest_becomes_a_request() {
        let dir = scratch("manifest");
        let path = dir.join("checkreg_manifest.json");
        let text = r#"{"manifest_version":1,"subj_id":"07","active":0,"slides":[{"checkreg_png":"a.png","moving":"m.nii","fixed":"f.nii","branch":"norm","modality":"T1w","method_log":"log.json"}]}"#;
        std::fs::write(&path, text).expect("write");
        let r = request_from_manifest(&path).expect("request");
        assert_eq!(r.stage, Stage::Normalize);
        assert_eq!(r.subj_id, "07");
        assert_eq!(r.slides.len(), 1);
        assert_eq!(r.method_log, PathBuf::from("log.json"));
        assert!(request_from_manifest(&dir.join("missing.json")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_verdict_from_the_ui_answers_the_hook() {
        let (tx, rx) = mpsc::channel::<BridgeMsg>();
        let ui = thread::spawn(move || {
            let msg = rx.recv().expect("request reaches the ui");
            assert_eq!(msg.request.subj_id, "01");
            msg.verdict.send(ReviewOutcome::Decided).expect("verdict");
        });
        let outcome = await_verdict(&request(Stage::Coregister), None, &tx, &|| {});
        assert_eq!(outcome, ReviewOutcome::Decided);
        ui.join().expect("ui thread");
    }

    #[test]
    fn the_hook_notifies_the_ui_that_a_request_is_waiting() {
        let (tx, rx) = mpsc::channel::<BridgeMsg>();
        let notified = Arc::new(AtomicBool::new(false));
        let seen = Arc::clone(&notified);
        let ui = thread::spawn(move || {
            let msg = rx.recv().expect("request");
            msg.verdict.send(ReviewOutcome::Decided).expect("verdict");
        });
        let _ = await_verdict(&request(Stage::Normalize), None, &tx, &move || {
            seen.store(true, Ordering::SeqCst);
        });
        ui.join().expect("ui thread");
        assert!(notified.load(Ordering::SeqCst));
    }

    #[test]
    fn a_cancel_flag_ends_the_wait_quickly() {
        let (tx, rx) = mpsc::channel::<BridgeMsg>();
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cancel);
        let setter = thread::spawn(move || {
            let msg = rx.recv().expect("request");
            thread::sleep(Duration::from_millis(30));
            flag.store(true, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(500));
            drop(msg);
        });
        let start = Instant::now();
        let outcome = await_verdict(&request(Stage::Coregister), Some(&cancel), &tx, &|| {});
        let waited = start.elapsed();
        assert_eq!(outcome, ReviewOutcome::Cancelled);
        assert!(waited < Duration::from_secs(2), "waited {waited:?}");
        setter.join().expect("setter thread");
    }

    #[test]
    fn a_dropped_receiver_fails_the_gate() {
        let (tx, rx) = mpsc::channel::<BridgeMsg>();
        drop(rx);
        let outcome = await_verdict(&request(Stage::Coregister), None, &tx, &|| {});
        assert_eq!(outcome, ReviewOutcome::Failed(REVIEW_CLOSED.to_owned()));
    }

    #[test]
    fn a_dropped_verdict_sender_fails_the_gate() {
        let (tx, rx) = mpsc::channel::<BridgeMsg>();
        let ui = thread::spawn(move || {
            let msg = rx.recv().expect("request");
            drop(msg);
        });
        let outcome = await_verdict(&request(Stage::Coregister), None, &tx, &|| {});
        assert_eq!(outcome, ReviewOutcome::Failed(REVIEW_CLOSED.to_owned()));
        ui.join().expect("ui thread");
    }

    #[test]
    fn coreg_decisions_are_written_per_modality() {
        let dir = scratch("coreg");
        let log = dir.join("coreg.json");
        let mut s = session(&log, "coreg", &["CT", "T2w"]);
        assert!(!s.complete());
        s.apply(decision(0, ReviewAction::Approve))
            .expect("approve");
        assert!(!s.complete());
        assert!(slide_approved(&log, "coreg", Some("CT")));
        assert!(!slide_approved(&log, "coreg", Some("T2w")));
        assert_eq!(s.inner.slide_states(), &[Some(true), None]);
        s.apply(decision(1, ReviewAction::Reject)).expect("reject");
        assert!(s.complete());
        assert!(!s.all_approved());
        assert_eq!(s.inner.slide_states(), &[Some(true), Some(false)]);
        assert!(!dbsloc_pipeline::checkreg::method_log_allows_continue(&log));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn approving_every_slide_lets_the_gate_continue() {
        let dir = scratch("all");
        let log = dir.join("coreg.json");
        let mut s = session(&log, "coreg", &["CT", "T2w"]);
        s.apply(decision(0, ReviewAction::Approve))
            .expect("approve");
        s.apply(decision(1, ReviewAction::Approve))
            .expect("approve");
        assert!(s.complete());
        assert!(s.all_approved());
        assert!(dbsloc_pipeline::checkreg::method_log_allows_continue(&log));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_norm_decision_writes_the_scalar_approval() {
        let dir = scratch("norm");
        let log = dir.join("norm.json");
        let mut s = session(&log, "norm", &["T1w"]);
        s.apply(decision(0, ReviewAction::Reject)).expect("reject");
        assert!(!slide_approved(&log, "norm", None));
        s.apply(decision(0, ReviewAction::Approve))
            .expect("approve");
        assert!(slide_approved(&log, "norm", None));
        assert!(s.complete());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mixed_norm_decisions_reject_and_stop_the_gate() {
        let dir = scratch("norm_mixed");
        let log = dir.join("norm.json");
        let mut s = session(&log, "norm", &["T1w", "T2w", "CT"]);
        s.apply(decision(0, ReviewAction::Reject)).expect("reject");
        s.apply(decision(1, ReviewAction::Approve))
            .expect("approve");
        s.apply(decision(2, ReviewAction::Approve))
            .expect("approve");
        assert!(s.complete());
        assert!(!s.all_approved());
        assert!(!dbsloc_pipeline::checkreg::method_log_allows_continue(&log));
        assert_eq!(
            s.inner.slide_states(),
            &[Some(false), Some(true), Some(true)]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn approving_every_norm_slide_writes_one() {
        let dir = scratch("norm_all");
        let log = dir.join("norm.json");
        let mut s = session(&log, "norm", &["T1w", "T2w"]);
        s.apply(decision(0, ReviewAction::Approve))
            .expect("approve");
        assert!(!s.complete());
        s.apply(decision(1, ReviewAction::Approve))
            .expect("approve");
        assert!(s.complete());
        assert!(s.all_approved());
        assert!(dbsloc_pipeline::checkreg::method_log_allows_continue(&log));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_after_run_decision_keeps_the_other_slides_marks() {
        let dir = scratch("after_marks");
        let log = dir.join("coreg.json");
        apply_approval(&log, "coreg", Some("CT"), true).expect("approve");
        apply_approval(&log, "coreg", Some("T2w"), false).expect("reject");
        let mut s = session(&log, "coreg", &["CT", "T2w"]);
        s.after_run = true;
        s.refresh_initial_states();
        assert_eq!(s.inner.slide_states(), &[Some(true), Some(false)]);
        assert!(!s.complete());
        s.apply(decision(1, ReviewAction::Reject)).expect("reject");
        assert_eq!(s.inner.slide_states(), &[Some(true), Some(false)]);
        assert!(s.complete());
        assert!(!s.all_approved());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn slides_of_the_requested_stage_use_the_request_method_log() {
        let dir = scratch("request_log");
        let log = dir.join("coreg.json");
        let mut s = session(&dir.join("other.json"), "coreg", &["CT"]);
        s.request.method_log = log.clone();
        assert_eq!(s.slide_log(0).expect("slide").0, log);
        s.request.method_log = PathBuf::new();
        assert_eq!(s.slide_log(0).expect("slide").0, dir.join("other.json"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_header_names_the_step_and_the_subject() {
        assert_eq!(
            review_header(Stage::Coregister, "fixture"),
            "Registration review · Coregister post-operative image · sub-fixture"
        );
        assert_eq!(
            review_header(Stage::Normalize, "sub-07"),
            "Registration review · Normalize to template · sub-07"
        );
    }

    #[test]
    fn a_decision_for_a_missing_slide_is_refused() {
        let dir = scratch("missing");
        let mut s = session(&dir.join("coreg.json"), "coreg", &["CT"]);
        assert!(s.apply(decision(4, ReviewAction::Approve)).is_err());
        assert!(!s.complete());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn finishing_answers_the_hook_and_clears_the_session() {
        let dir = scratch("finish");
        let log = dir.join("coreg.json");
        let (vtx, vrx) = mpsc::channel();
        let mut panel = ReviewPanel::default();
        let s = session(&log, "coreg", &["CT"]);
        panel.session = Some(Session {
            verdict: Some(vtx),
            ..s
        });
        let mut out = ReviewOutput::default();
        panel.finish(&mut out);
        assert!(out.answered.is_none(), "nothing decided yet");
        if let Some(s) = panel.session.as_mut() {
            s.apply(decision(0, ReviewAction::Approve))
                .expect("approve");
        }
        panel.finish(&mut out);
        assert_eq!(out.answered, Some((Stage::Coregister, true)));
        assert_eq!(vrx.recv().expect("verdict"), ReviewOutcome::Decided);
        assert!(panel.session.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ending_the_run_drops_the_pending_review() {
        let (vtx, vrx) = mpsc::channel();
        let mut panel = ReviewPanel::default();
        let s = session(&scratch("end").join("coreg.json"), "coreg", &["CT"]);
        panel.session = Some(Session {
            verdict: Some(vtx),
            ..s
        });
        panel.end_run();
        assert!(panel.session.is_none());
        assert!(vrx.recv().is_err());
    }

    #[test]
    fn a_stage_written_norm_log_starts_undecided_and_needs_every_slide() {
        let dir = scratch("stage_written");
        let log = dir.join("norm.json");
        std::fs::write(&log, r#"{"approval": 0}"#).expect("write");
        let mut s = session(&log, "norm", &["T1w", "T2w", "CT"]);
        s.after_run = true;
        s.refresh_initial_states();
        assert_eq!(s.inner.slide_states(), &[None, None, None]);
        s.apply(decision(0, ReviewAction::Approve))
            .expect("approve");
        assert!(!s.complete());
        s.apply(decision(1, ReviewAction::Approve))
            .expect("approve");
        assert!(!s.complete());
        assert!(!dbsloc_pipeline::checkreg::method_log_allows_continue(&log));
        s.apply(decision(2, ReviewAction::Approve))
            .expect("approve");
        assert!(s.complete());
        assert!(s.all_approved());
        let written: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&log).expect("read")).expect("json");
        assert_eq!(written["approval"], serde_json::json!(1));
        assert_eq!(written["reviewed"], serde_json::json!(true));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_cancelled_coreg_review_leaves_the_unseen_slide_undecided() {
        let dir = scratch("coreg_cancel");
        let log = dir.join("coreg.json");
        std::fs::write(
            &log,
            r#"{"approval": {"CT": 1, "T2w": 0}, "reviewed": ["CT"]}"#,
        )
        .expect("write");
        assert!(!slide_rejected(&log, "coreg", Some("T2w")));
        let mut s = session(&log, "coreg", &["CT", "T2w"]);
        s.after_run = true;
        s.refresh_initial_states();
        assert_eq!(s.inner.slide_states(), &[Some(true), None]);
        assert!(!s.complete());
        s.apply(decision(0, ReviewAction::Approve))
            .expect("approve");
        assert!(!s.complete());
        s.apply(decision(1, ReviewAction::Reject)).expect("reject");
        assert!(s.complete());
        assert!(slide_rejected(&log, "coreg", Some("T2w")));
        assert_eq!(
            dbsloc_pipeline::checkreg::review_state(&log),
            dbsloc_pipeline::checkreg::ReviewState::Rejected
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_legacy_coreg_marker_counts_every_modality_as_reviewed() {
        let dir = scratch("coreg_legacy");
        let log = dir.join("coreg.json");
        std::fs::write(
            &log,
            r#"{"approval": {"CT": 1, "T2w": 0}, "reviewed": true}"#,
        )
        .expect("write");
        let slides: Vec<_> = ["CT", "T2w"]
            .iter()
            .map(|m| (log.clone(), "coreg".to_owned(), Some((*m).to_owned())))
            .collect();
        assert_eq!(initial_slide_states(&slides), vec![Some(true), Some(false)]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_rejected_norm_log_starts_every_slide_undecided_after_the_run() {
        let dir = scratch("norm_rejected");
        let log = dir.join("norm.json");
        std::fs::write(&log, r#"{"approval": 0, "reviewed": true}"#).expect("write");
        let mut s = session(&log, "norm", &["T1w", "T2w"]);
        s.after_run = true;
        s.refresh_initial_states();
        assert_eq!(s.inner.slide_states(), &[None, None]);
        s.apply(decision(0, ReviewAction::Approve))
            .expect("approve");
        assert!(!s.complete());
        let written: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&log).expect("read")).expect("json");
        assert_eq!(written["approval"], serde_json::json!(0));
        s.apply(decision(1, ReviewAction::Approve))
            .expect("approve");
        assert!(s.complete());
        let written: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&log).expect("read")).expect("json");
        assert_eq!(written["approval"], serde_json::json!(1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_approved_norm_log_starts_every_slide_approved() {
        let dir = scratch("norm_approved");
        let log = dir.join("norm.json");
        std::fs::write(&log, r#"{"approval": 1, "reviewed": true}"#).expect("write");
        let mut s = session(&log, "norm", &["T1w", "T2w"]);
        s.after_run = true;
        s.refresh_initial_states();
        assert_eq!(s.inner.slide_states(), &[Some(true), Some(true)]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_stage_written_coreg_log_starts_undecided() {
        let dir = scratch("stage_written_coreg");
        let log = dir.join("coreg.json");
        std::fs::write(&log, r#"{"approval": {"CT": 0, "T2w": 0}}"#).expect("write");
        let slides: Vec<_> = ["CT", "T2w"]
            .iter()
            .map(|m| (log.clone(), "coreg".to_owned(), Some((*m).to_owned())))
            .collect();
        assert_eq!(initial_slide_states(&slides), vec![None, None]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn initial_states_follow_the_method_log() {
        let dir = scratch("initial");
        let log = dir.join("coreg.json");
        let slides = |m: &[&str]| -> Vec<(PathBuf, String, Option<String>)> {
            m.iter()
                .map(|m| (log.clone(), "coreg".to_owned(), Some((*m).to_owned())))
                .collect()
        };
        assert_eq!(
            initial_slide_states(&slides(&["CT", "T2w"])),
            vec![None, None]
        );
        apply_approval(&log, "coreg", Some("CT"), true).expect("approve");
        apply_approval(&log, "coreg", Some("T2w"), false).expect("reject");
        assert_eq!(
            initial_slide_states(&slides(&["CT", "T2w"])),
            vec![Some(true), Some(false)]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_after_the_fact_review_reports_through_reviewed_not_answered() {
        let dir = scratch("after");
        let log = dir.join("norm.json");
        let mut panel = ReviewPanel::default();
        let mut s = session(&log, "norm", &["T1w"]);
        s.after_run = true;
        panel.session = Some(s);
        assert!(panel.session_stage().is_some());
        assert_eq!(panel.session_stage(), Some(Stage::Coregister));
        if let Some(s) = panel.session.as_mut() {
            s.apply(decision(0, ReviewAction::Reject)).expect("reject");
        }
        let mut out = ReviewOutput::default();
        panel.finish(&mut out);
        assert!(out.answered.is_none());
        assert_eq!(out.reviewed, Some((Stage::Coregister, false)));
        assert!(panel.session_stage().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn merging_outputs_keeps_the_latest_answers_and_every_error() {
        let mut a = ReviewOutput {
            errors: vec!["one".to_owned()],
            answered: Some((Stage::Coregister, true)),
            reviewed: None,
            reviewed_owner: None,
            decided: false,
            refine: None,
            recompute: None,
            keep_fine: false,
        };
        a.merge(ReviewOutput {
            errors: vec!["two".to_owned()],
            answered: None,
            reviewed: Some((Stage::Normalize, false)),
            reviewed_owner: None,
            decided: true,
            refine: Some(owner()),
            recompute: Some(BrainshiftMaskChoice::None),
            keep_fine: false,
        });
        assert_eq!(a.recompute, Some(BrainshiftMaskChoice::None));
        assert_eq!(a.refine, Some(owner()));
        assert!(a.decided);
        assert_eq!(a.errors, vec!["one".to_owned(), "two".to_owned()]);
        assert_eq!(a.answered, Some((Stage::Coregister, true)));
        assert_eq!(a.reviewed, Some((Stage::Normalize, false)));
    }

    fn brainshift_panel(
        log: &std::path::Path,
        verdict: Option<mpsc::Sender<ReviewOutcome>>,
    ) -> ReviewPanel {
        let manifest = CheckregManifest {
            manifest_version: 1,
            subj_id: "01".to_owned(),
            active: 0,
            slides: ["pre", "post"]
                .iter()
                .map(|m| CheckregSlide {
                    checkreg_png: PathBuf::from("a.png"),
                    moving: PathBuf::from("m.nii"),
                    fixed: PathBuf::from("f.nii"),
                    branch: "brainshift".to_owned(),
                    modality: Some((*m).to_owned()),
                    method_log: Some(log.to_path_buf()),
                    note: None,
                })
                .collect(),
            subj_dir: None,
        };
        let mut req = request(Stage::Brainshift);
        req.branch = "brainshift".to_owned();
        req.method_log = log.to_path_buf();
        let mode = if verdict.is_some() {
            ReviewMode::DuringRun
        } else {
            ReviewMode::AfterRun
        };
        let mut panel = ReviewPanel::default();
        panel.install(
            req,
            CheckregReviewPanel::from_manifest(manifest),
            verdict,
            mode,
            owner(),
        );
        panel
    }

    #[test]
    fn the_brainshift_review_reports_the_checks_and_offers_the_fine_result() {
        use dbsloc_pipeline::brainshift::{CtCheck, FineGuard, ReviewSummary};
        let guard = FineGuard {
            mean_displacement_mm: 3.0,
            max_scale_change: 0.02,
            overridden: false,
        };
        let base = ReviewSummary {
            mask: Some(dbsloc_pipeline::options::BrainshiftMask::CoarseFine),
            shift_mean_mm: None,
            shift_max_mm: None,
            mask_source: None,
            mask_dir: None,
            fine_guard: Some(guard),
            fine_dropped: None,
            ct_check: Some(CtCheck {
                zero_fraction: 0.004,
                overridden: false,
            }),
            stable_fine: false,
        };
        let lines = brainshift_checks_lines(Some(&base));
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].starts_with("Fine step rejected: it moved the fine mask by 3.00 mm"));
        assert!(fine_rejected(Some(&base)));
        let kept = ReviewSummary {
            fine_guard: Some(FineGuard {
                overridden: true,
                ..guard
            }),
            ct_check: Some(CtCheck {
                zero_fraction: 0.61,
                overridden: true,
            }),
            ..base.clone()
        };
        let lines = brainshift_checks_lines(Some(&kept));
        assert!(
            lines[0].starts_with("Fine step kept on request"),
            "{lines:?}"
        );
        assert!(
            lines[1].starts_with("CT signal check overridden: 61.0 %"),
            "{lines:?}"
        );
        assert!(!fine_rejected(Some(&kept)));
        let fine = ReviewSummary {
            fine_guard: Some(FineGuard {
                mean_displacement_mm: 0.6,
                ..guard
            }),
            ..base
        };
        assert!(brainshift_checks_lines(Some(&fine)).is_empty());
        let dropped = ReviewSummary {
            fine_dropped: Some("fine stage dropped: level 1 of 3: no usable sample".to_owned()),
            ..fine.clone()
        };
        let lines = brainshift_checks_lines(Some(&dropped));
        assert_eq!(
            lines,
            vec![
                "Fine step not used: fine stage dropped: level 1 of 3: no usable sample. The slides show the coarse result."
            ]
        );
        assert!(brainshift_checks_lines(None).is_empty());
    }

    #[test]
    fn keeping_the_fine_result_answers_the_waiting_run() {
        let dir = scratch("keep_fine");
        let log = dir.join("brainshift.json");
        let (tx, rx) = mpsc::channel();
        let mut panel = brainshift_panel(&log, Some(tx));
        let out = panel.keep_fine_now();
        assert_eq!(rx.try_recv(), Ok(ReviewOutcome::KeepFine));
        assert!(out.keep_fine);
        assert_eq!(out.recompute, Some(BrainshiftMaskChoice::CoarseFine));
        let mut after = brainshift_panel(&log, None);
        let out = after.keep_fine_now();
        assert!(!out.keep_fine);
        assert_eq!(after.session_stage(), Some(Stage::Brainshift));
    }

    #[test]
    fn the_brainshift_review_says_when_the_stable_fine_step_was_used() {
        use dbsloc_pipeline::brainshift::ReviewSummary;
        let s = ReviewSummary {
            mask: Some(dbsloc_pipeline::options::BrainshiftMask::CoarseFine),
            shift_mean_mm: None,
            shift_max_mm: None,
            mask_source: None,
            mask_dir: None,
            fine_guard: None,
            fine_dropped: None,
            ct_check: None,
            stable_fine: true,
        };
        assert_eq!(
            brainshift_checks_lines(Some(&s)),
            vec![BRAINSHIFT_STABLE_FINE_USED.to_owned()]
        );
        let off = ReviewSummary {
            stable_fine: false,
            ..s
        };
        assert!(brainshift_checks_lines(Some(&off)).is_empty());
    }

    #[test]
    fn the_brainshift_review_names_the_masks_and_offers_the_fine_step_by_the_masks_found_now() {
        use dbsloc_pipeline::brainshift::ReviewSummary;
        use dbsloc_pipeline::options::BrainshiftMask;
        use dbsloc_pipeline::subcortical_mask::MaskSource;
        let own = ReviewSummary {
            mask: Some(BrainshiftMask::Coarse),
            shift_mean_mm: None,
            shift_max_mm: None,
            mask_source: Some(MaskSource::Dbsloc),
            mask_dir: Some(PathBuf::from("resources")),
            fine_guard: None,
            fine_dropped: None,
            ct_check: None,
            stable_fine: false,
        };
        let line = brainshift_masks_line(Some(&own)).expect("line");
        assert!(line.starts_with("Program's own masks, built from the AHEAD and MASSP 2.0 atlases"));
        let lead = ReviewSummary {
            mask_source: Some(MaskSource::LeadDbs),
            mask_dir: Some(PathBuf::from("lead").join("subcortical")),
            ..own.clone()
        };
        let line = brainshift_masks_line(Some(&lead)).expect("line");
        assert!(line.starts_with("Lead-DBS's masks (from lead"), "{line}");
        let none = ReviewSummary {
            mask: Some(BrainshiftMask::None),
            ..own.clone()
        };
        assert_eq!(brainshift_masks_line(Some(&none)), None);
        let old = ReviewSummary {
            mask_source: None,
            ..own
        };
        assert_eq!(brainshift_masks_line(Some(&old)), None);
        let unnamed = ReviewSummary {
            mask_source: Some(MaskSource::LeadDbs),
            mask_dir: None,
            ..old
        };
        assert_eq!(
            brainshift_masks_line(Some(&unnamed)).as_deref(),
            Some("Lead-DBS's masks")
        );
        let mut bs = BrainshiftReview {
            mask: BrainshiftMaskChoice::CoarseFine,
            summary: Some(lead),
        };
        bs.offer_masks(false);
        assert_eq!(bs.mask, BrainshiftMaskChoice::CoarseFine);
        bs.offer_masks(true);
        assert_eq!(bs.mask, BrainshiftMaskChoice::Coarse);
        bs.mask = BrainshiftMaskChoice::None;
        bs.offer_masks(true);
        assert_eq!(bs.mask, BrainshiftMaskChoice::None);
    }

    #[test]
    fn a_brainshift_manifest_becomes_a_brainshift_request() {
        let dir = scratch("bs_manifest");
        let path = dir.join("checkreg_manifest.json");
        let text = r#"{"manifest_version":1,"subj_id":"07","active":0,"slides":[{"checkreg_png":"a.png","moving":"m.nii","fixed":"f.nii","branch":"brainshift","modality":"pre_scrf","method_log":"log.json"}]}"#;
        std::fs::write(&path, text).expect("write");
        let r = request_from_manifest(&path).expect("request");
        assert_eq!(r.stage, Stage::Brainshift);
        assert_eq!(r.branch, "brainshift");
        assert_eq!(r.slides[0].branch, "brainshift");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_brainshift_review_starts_with_the_recorded_mask_and_shift() {
        let dir = scratch("bs_summary");
        let log = dir.join("brainshift.json");
        std::fs::write(
            &log,
            r#"{"mask":"coarse_fine","shift_mm":{"mean":1.25,"max":2.5}}"#,
        )
        .expect("write");
        let panel = brainshift_panel(&log, None);
        let bs = panel
            .session
            .as_ref()
            .and_then(|s| s.brainshift.as_ref())
            .expect("brainshift controls");
        assert_eq!(bs.mask, BrainshiftMaskChoice::CoarseFine);
        assert_eq!(
            brainshift_shift_text(bs.summary.as_ref()),
            "Computed shift: mean 1.25 mm, largest 2.50 mm"
        );
        assert_eq!(brainshift_shift_text(None), "Computed shift: not recorded");
        let other = brainshift_panel(&dir.join("missing.json"), None);
        assert_eq!(
            other
                .session
                .as_ref()
                .and_then(|s| s.brainshift.as_ref())
                .map(|b| b.mask),
            Some(BrainshiftMaskChoice::Coarse)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn compute_again_answers_the_gate_and_ends_the_session() {
        let dir = scratch("bs_recompute");
        let log = dir.join("brainshift.json");
        let (tx, rx) = mpsc::channel();
        let mut panel = brainshift_panel(&log, Some(tx));
        let mut out = ReviewOutput::default();
        panel.recompute(BrainshiftMaskChoice::None, &mut out);
        assert_eq!(
            rx.try_recv().expect("verdict"),
            ReviewOutcome::Recompute(dbsloc_pipeline::options::BrainshiftMask::None)
        );
        assert_eq!(out.recompute, Some(BrainshiftMaskChoice::None));
        assert!(out.answered.is_none());
        assert!(panel.session_stage().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn compute_again_does_nothing_after_the_run() {
        let dir = scratch("bs_after");
        let log = dir.join("brainshift.json");
        let mut panel = brainshift_panel(&log, None);
        let mut out = ReviewOutput::default();
        panel.recompute(BrainshiftMaskChoice::None, &mut out);
        assert!(out.recompute.is_none());
        assert_eq!(panel.session_stage(), Some(Stage::Brainshift));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_brainshift_rejection_explains_what_happens() {
        let dir = scratch("bs_reject");
        let log = dir.join("brainshift.json");
        let (tx, _rx) = mpsc::channel();
        let mut panel = brainshift_panel(&log, Some(tx));
        let session = panel.session.as_mut().expect("session");
        session.decisions = vec![Some(false), Some(true)];
        let mut out = ReviewOutput::default();
        panel.finish(&mut out);
        assert_eq!(out.answered, Some((Stage::Brainshift, false)));
        assert!(panel
            .last_result
            .as_deref()
            .is_some_and(|r| r.ends_with(BRAINSHIFT_REJECT_TEXT)));
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    fn compute_again_keeps_the_separate_window_for_the_next_review() {
        let dir = scratch("bs_popout");
        let log = dir.join("brainshift.json");
        let (tx, rx) = mpsc::channel();
        let mut panel = brainshift_panel(&log, Some(tx));
        panel.pop_out();
        let _ = panel.recompute_now(BrainshiftMaskChoice::CoarseFine);
        assert!(rx.try_recv().is_ok());
        assert!(panel.keep_popout && panel.popped_out);
        let (tx2, _rx2) = mpsc::channel();
        let next = brainshift_panel(&log, Some(tx2))
            .session
            .take()
            .expect("session");
        panel.session = Some(next);
        panel.keep_popout = false;
        assert!(panel.popped_out);
        panel.end_run();
        assert!(!panel.popped_out && !panel.keep_popout);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn compute_again_after_the_run_ended_changes_nothing() {
        let dir = scratch("bs_ended");
        let log = dir.join("brainshift.json");
        let (tx, rx) = mpsc::channel();
        drop(rx);
        let mut panel = brainshift_panel(&log, Some(tx));
        let out = panel.recompute_now(BrainshiftMaskChoice::None);
        assert!(out.recompute.is_none());
        assert_eq!(panel.notice_error.as_deref(), Some(REVIEW_RUN_ENDED));
        assert!(panel.session_stage().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

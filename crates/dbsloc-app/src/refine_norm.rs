// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

use dbsloc_pipeline::norm_refine::{self, GateOutcome, GateRequest, RefineHook};
use dbsloc_pipeline::options::RunOptions;
use dbsloc_viz::warp_refine_app::{
    HostApplied, RecordEdit, RefineFrame, WarpRefinePanel, WarpRefineRequest,
};
use eframe::egui;

use crate::follow::{self, Choice, Follow, Prompt, TabState, Target};
use crate::panels::{em, palette, popout_window, PopoutBar};
use crate::refine::RefineOwner;

pub const NORM_PLACEHOLDER: &str =
    "Open a subject with a normalization and choose Refine normalization on the Normalize step.";

pub const NORM_NO_SUBJECT: &str =
    "No subject is selected. Select a subject in the subject list to refine its normalization.";

pub const GATE_CLOSED: &str = "Refine normalization closed without an answer";

pub const RUN_LOCKED: &str =
    "A run is in progress. The corrections can be changed and saved when it has finished.";

pub const GATE_GONE: &str = "The run no longer waits for Refine normalization. Open it from the Normalize step when you need it.";

pub const WORDING: follow::Wording = follow::Wording {
    tab: "Refine normalization",
    unsaved: "unsaved corrections",
    hides_discarded: true,
};

const POPOUT_SALT: &str = "dbsloc_refine_normalization_popout";
const POPOUT_TITLE: &str = "Refine normalization - Wyss DBS Localizer";
const POPOUT_NAME: &str = "Refine normalization";
const GATE_POLL: Duration = Duration::from_millis(100);

pub fn empty_state_text(target: Option<&Target>, notice: Option<&str>) -> (String, Option<String>) {
    match target {
        Some(Target {
            subject: Some(id), ..
        }) => (
            format!(
                "Refine normalization · sub-{id}: the normalization cannot be shown for this subject."
            ),
            Some(
                notice
                    .unwrap_or("The subject could not be opened.")
                    .to_owned(),
            ),
        ),
        Some(Target { subject: None, .. }) => (NORM_NO_SUBJECT.to_owned(), None),
        None => (NORM_PLACEHOLDER.to_owned(), notice.map(str::to_owned)),
    }
}

pub struct GateMsg {
    pub request: GateRequest,
    pub reply: mpsc::Sender<GateOutcome>,
}

pub fn await_answer(
    request: &GateRequest,
    cancel: Option<&AtomicBool>,
    to_ui: &mpsc::Sender<GateMsg>,
    notify: &dyn Fn(),
) -> GateOutcome {
    let (tx, rx) = mpsc::channel();
    let msg = GateMsg {
        request: request.clone(),
        reply: tx,
    };
    if to_ui.send(msg).is_err() {
        return GateOutcome::Failed(GATE_CLOSED.to_owned());
    }
    notify();
    loop {
        match rx.recv_timeout(GATE_POLL) {
            Ok(outcome) => return outcome,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
                    return GateOutcome::Cancelled;
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return GateOutcome::Failed(GATE_CLOSED.to_owned());
            }
        }
    }
}

pub fn make_hook(to_ui: mpsc::Sender<GateMsg>, ctx: egui::Context) -> Arc<RefineHook> {
    Arc::new(move |request, cancel| {
        await_answer(request, cancel, &to_ui, &|| ctx.request_repaint())
    })
}

pub fn owner_of(request: &GateRequest) -> RefineOwner {
    RefineOwner {
        bids_dir: request.bids_dir.clone(),
        subject: request
            .subj_id
            .strip_prefix("sub-")
            .unwrap_or(&request.subj_id)
            .to_owned(),
    }
}

pub type Prepared = Result<(WarpRefinePanel, RefineOwner, RunOptions), String>;

fn resolve(opts: &RunOptions) -> Result<dbsloc_pipeline::bids::Subject, String> {
    opts.resolve_subject().map_err(|e| e.to_string())
}

pub fn request_for(opts: &RunOptions) -> Result<WarpRefineRequest, String> {
    let sub = resolve(opts)?;
    let view = norm_refine::view_request(&sub, opts).map_err(|e| e.to_string())?;
    let value = serde_json::to_value(&view).map_err(|e| e.to_string())?;
    serde_json::from_value(value).map_err(|e| e.to_string())
}

fn panel_for(
    req: WarpRefineRequest,
    converted_from: Option<norm_refine::Frame>,
) -> Result<WarpRefinePanel, String> {
    let host = crate::refine_view_host::host_converted(&req, converted_from);
    let mut panel = WarpRefinePanel::new(req).map_err(|e| e.to_string())?;
    panel.set_host(host);
    panel.set_frame_switch(true);
    Ok(panel)
}

pub fn prepare_job(opts: RunOptions) -> Prepared {
    let req = request_for(&opts)?;
    let panel = panel_for(req, None)?;
    let owner = RefineOwner {
        bids_dir: opts.bids_dir.clone(),
        subject: opts.subject.clone(),
    };
    Ok((panel, owner, opts))
}

pub fn switch_job(
    opts: &RunOptions,
    request: WarpRefineRequest,
    to: RefineFrame,
    record: &RecordEdit,
) -> Result<WarpRefinePanel, String> {
    let sub = resolve(opts)?;
    let from = crate::refine_view_host::frame_of(record.frame);
    let converted = norm_refine::convert_changes(
        &sub,
        opts,
        &crate::refine_view_host::changes(record),
        crate::refine_view_host::frame_of(to),
    )
    .map_err(|e| e.to_string())?;
    let mut req = request;
    req.frame = to;
    req.record = Some(crate::refine_view_host::edit_of(&converted));
    let mut panel = panel_for(req, Some(from))?;
    panel.mark_unsaved();
    Ok(panel)
}

struct Gate {
    owner: RefineOwner,
    reply: mpsc::Sender<GateOutcome>,
}

#[derive(Default)]
pub struct NormRefineOutput {
    pub errors: Vec<String>,
    pub focus: bool,
    pub applied: Option<(RefineOwner, HostApplied)>,
    pub closed: bool,
    pub stop_run: bool,
    pub answered: Option<&'static str>,
}

impl NormRefineOutput {
    pub fn merge(&mut self, other: NormRefineOutput) {
        self.errors.extend(other.errors);
        self.focus |= other.focus;
        if other.applied.is_some() {
            self.applied = other.applied;
        }
        self.closed |= other.closed;
        self.stop_run |= other.stop_run;
        if other.answered.is_some() {
            self.answered = other.answered;
        }
    }
}

#[derive(Default)]
pub struct NormRefineTab {
    panel: Option<WarpRefinePanel>,
    owner: Option<RefineOwner>,
    opts: Option<RunOptions>,
    popped_out: bool,
    notice: Option<String>,
    target: Option<Target>,
    opening: bool,
    prompt: Option<Prompt>,
    stay_on: Option<Target>,
    discarded: bool,
    stale: bool,
    gate: Option<Gate>,
    confirm_close: bool,
    switching: Option<mpsc::Receiver<Result<WarpRefinePanel, String>>>,
}

impl NormRefineTab {
    pub fn begin(&mut self, panel: WarpRefinePanel, owner: RefineOwner, opts: RunOptions) {
        let gate = self.gate.take().filter(|g| g.owner == owner);
        self.end();
        self.gate = gate;
        self.target = Some(Target::new(owner.bids_dir.clone(), Some(&owner.subject)));
        self.panel = Some(panel);
        self.owner = Some(owner);
        self.opts = Some(opts);
    }

    pub fn end(&mut self) {
        self.panel = None;
        self.owner = None;
        self.opts = None;
        self.popped_out = false;
        self.target = None;
        self.opening = false;
        self.prompt = None;
        self.stay_on = None;
        self.discarded = false;
        self.stale = false;
        self.confirm_close = false;
        self.switching = None;
        self.answer_gate(GateOutcome::NoChange);
    }

    pub fn awaits(&self, owner: &RefineOwner) -> bool {
        self.opening
            && self.target.as_ref()
                == Some(&Target::new(owner.bids_dir.clone(), Some(&owner.subject)))
    }

    pub fn set_locked(&mut self, reason: Option<String>) {
        if let Some(p) = self.panel.as_mut() {
            if p.locked() != reason.as_deref() {
                p.set_locked(reason);
            }
        }
    }

    pub fn shows(&self, owner: &RefineOwner) -> bool {
        self.panel.is_some() && self.owner.as_ref() == Some(owner)
    }

    pub fn stayed_on(&self, selected: &Target) -> bool {
        self.stay_on.as_ref() == Some(selected)
    }

    pub fn set_prompt(&mut self, prompt: Option<Prompt>) {
        if prompt.is_none() {
            self.stay_on = None;
            self.discarded = false;
        }
        self.prompt = prompt;
    }

    pub fn show_opening(&mut self, target: Target) {
        let gate = self.gate.take();
        self.end();
        self.gate = gate;
        self.notice = None;
        self.target = Some(target);
        self.opening = true;
    }

    pub fn show_empty(&mut self, target: Target, notice: Option<String>) {
        self.end();
        self.notice = notice;
        self.target = Some(target);
    }

    pub fn show_retry(&mut self, target: Target, notice: Option<String>) {
        self.show_empty(target, notice);
        self.stale = true;
    }

    pub fn mark_stale(&mut self) {
        if self.panel.is_none() && !self.opening {
            self.stale = true;
        }
    }

    pub fn forget_target(&mut self) {
        if self.panel.is_none() && self.gate.is_none() {
            self.target = None;
            self.notice = None;
            self.prompt = None;
            self.stay_on = None;
            self.opening = false;
            self.stale = false;
        }
    }

    pub fn close_with_notice(&mut self, notice: &str) {
        self.end();
        self.notice = Some(notice.to_owned());
    }

    pub fn has_session(&self) -> bool {
        self.panel.is_some()
    }

    pub fn is_dirty(&self) -> bool {
        !self.discarded && self.panel.as_ref().is_some_and(WarpRefinePanel::is_dirty)
    }

    pub fn is_saving(&self) -> bool {
        self.panel.as_ref().is_some_and(WarpRefinePanel::is_saving)
    }

    pub fn is_switching(&self) -> bool {
        self.switching.is_some()
    }

    pub fn timing_text(&self) -> Option<String> {
        self.panel.as_ref().map(WarpRefinePanel::timing_text)
    }

    pub fn is_settled(&self) -> bool {
        self.switching.is_none() && self.panel.as_ref().is_some_and(WarpRefinePanel::is_settled)
    }

    pub fn begin_gate(&mut self, owner: RefineOwner, reply: mpsc::Sender<GateOutcome>) {
        self.answer_gate(GateOutcome::NoChange);
        self.gate = Some(Gate { owner, reply });
    }

    pub fn gate_owner(&self) -> Option<&RefineOwner> {
        self.gate.as_ref().map(|g| &g.owner)
    }

    pub fn answer_gate(&mut self, outcome: GateOutcome) -> bool {
        match self.gate.take() {
            Some(g) => {
                let _ = g.reply.send(outcome);
                true
            }
            None => false,
        }
    }

    pub fn drop_gate(&mut self) {
        self.gate = None;
    }

    pub fn follow_selection(&mut self, selected: &Target, busy: bool, ready: bool) -> Follow {
        let decision = follow::decide(
            self.target.as_ref(),
            selected,
            TabState {
                dirty: self.is_dirty(),
                busy: busy || self.is_saving() || self.is_switching() || self.gate.is_some(),
                ready,
                stayed: self.stayed_on(selected),
                stale: self.stale,
            },
        );
        match decision {
            Follow::Idle => self.set_prompt(None),
            Follow::Load => {}
            Follow::Clear => self.show_empty(selected.clone(), None),
            other => self.set_prompt(Some(Prompt {
                follow: other,
                selected: selected.clone(),
            })),
        }
        decision
    }

    pub fn apply_choice(&mut self, choice: Choice) {
        match choice {
            Choice::SaveAndSwitch => {
                self.stay_on = None;
                if let Some(panel) = self.panel.as_mut() {
                    panel.request_save(false);
                }
            }
            Choice::DiscardAndSwitch => {
                self.stay_on = None;
                self.discarded = true;
            }
            Choice::Stay => {
                self.stay_on = self.prompt.as_ref().map(|p| p.selected.clone());
            }
            Choice::Switch => self.stay_on = None,
        }
    }

    pub fn poll(&mut self, out: &mut NormRefineOutput) {
        let Some(rx) = &self.switching else {
            return;
        };
        let res = match rx.try_recv() {
            Ok(r) => r,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(mpsc::TryRecvError::Disconnected) => {
                Err("the frame switch stopped unexpectedly".to_owned())
            }
        };
        self.switching = None;
        match res {
            Ok(panel) => self.panel = Some(panel),
            Err(e) => out.errors.push(format!(
                "the corrections could not be carried to the other frame: {e}"
            )),
        }
    }

    fn start_switch(&mut self, to: RefineFrame, record: RecordEdit, ctx: &egui::Context) {
        let (Some(opts), Some(panel)) = (self.opts.clone(), self.panel.as_ref()) else {
            return;
        };
        let request = panel.request().clone();
        let (tx, rx) = mpsc::channel();
        self.switching = Some(rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(switch_job(&opts, request, to, &record));
            ctx.request_repaint();
        });
    }

    pub fn show(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) -> NormRefineOutput {
        let mut out = NormRefineOutput::default();
        self.poll(&mut out);
        if self.panel.is_none() {
            self.popped_out = false;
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
        out
    }

    pub fn show_popout(&mut self, ctx: &egui::Context) -> NormRefineOutput {
        let mut out = NormRefineOutput::default();
        if !self.popped_out {
            return out;
        }
        if self.panel.is_none() {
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
            |ui, bar| {
                self.session_ui(ui, Some(bar), &mut out);
            },
        );
        if bring_back {
            self.popped_out = false;
            out.focus = true;
            ctx.request_repaint();
        }
        out
    }

    fn placeholder(&self, ui: &mut egui::Ui) {
        let pal = palette(ui);
        let unit = em(ui);
        ui.vertical_centered(|ui| {
            ui.add_space(unit * 2.0);
            if self.opening {
                ui.add(egui::Spinner::new().size(unit * 1.5));
                let text = match self.target.as_ref().and_then(Target::name) {
                    Some(name) => format!("Opening the normalization of {name}…"),
                    None => "Opening the normalization…".to_owned(),
                };
                ui.add(
                    egui::Label::new(egui::RichText::new(text).color(pal.text_muted))
                        .selectable(false),
                );
                return;
            }
            let (text, notice) = empty_state_text(self.target.as_ref(), self.notice.as_deref());
            ui.add(
                egui::Label::new(egui::RichText::new(text).color(pal.text_muted))
                    .wrap()
                    .selectable(false),
            );
            for line in notice.iter().chain(
                self.prompt
                    .as_ref()
                    .and_then(|p| follow::placeholder_note(&WORDING, p))
                    .iter(),
            ) {
                ui.add_space(unit * 0.4);
                ui.add(
                    egui::Label::new(egui::RichText::new(line).small().color(pal.text_muted))
                        .wrap()
                        .selectable(false),
                );
            }
        });
    }

    fn popped_notice(&mut self, ui: &mut egui::Ui) {
        let pal = palette(ui);
        let unit = em(ui);
        ui.vertical_centered(|ui| {
            ui.add_space(unit * 2.0);
            ui.add(
                egui::Label::new(
                    egui::RichText::new("Refine normalization is open in a separate window.")
                        .color(pal.text_muted),
                )
                .selectable(false),
            );
            ui.add_space(unit * 0.5);
            if ui
                .button("Dock to main window")
                .on_hover_text(
                    "Close the separate window and show Refine normalization in the main window again",
                )
                .clicked()
            {
                self.popped_out = false;
                ui.ctx().request_repaint();
            }
        });
    }

    fn gate_banner(&mut self, ui: &mut egui::Ui, subject: &str, out: &mut NormRefineOutput) {
        if !self
            .gate
            .as_ref()
            .is_some_and(|g| Some(&g.owner) == self.owner.as_ref())
        {
            return;
        }
        let pal = palette(ui);
        ui.add(
            egui::Label::new(
                egui::RichText::new(format!(
                    "The run waits for Refine normalization of sub-{subject}. Save the corrections, or close without changes to let the run go on."
                ))
                .color(pal.info),
            )
            .wrap(),
        );
        let saving = self.is_saving() || self.is_switching();
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(!saving, egui::Button::new("Close without changes"))
                .on_hover_text("Leave the normalization as it is and let the run go on")
                .on_disabled_hover_text("Wait until the save has finished.")
                .clicked()
            {
                if self.is_dirty() {
                    self.confirm_close = true;
                } else {
                    self.close_without_changes(out);
                }
            }
            if ui
                .button("Stop the run")
                .on_hover_text("Stop the run here; nothing more is changed")
                .clicked()
            {
                if self.answer_gate(GateOutcome::Cancelled) {
                    out.answered = Some("stopped");
                }
                out.stop_run = true;
            }
        });
    }

    fn close_without_changes(&mut self, out: &mut NormRefineOutput) {
        if self.answer_gate(GateOutcome::NoChange) {
            out.answered = Some("no change");
        }
        self.end();
        out.closed = true;
    }

    fn session_ui(
        &mut self,
        ui: &mut egui::Ui,
        mut bar: Option<&mut PopoutBar>,
        out: &mut NormRefineOutput,
    ) {
        let pal = palette(ui);
        let unit = em(ui);
        let subject = self
            .owner
            .as_ref()
            .map(|o| o.subject.clone())
            .unwrap_or_default();
        let mut pop = false;
        ui.horizontal_wrapped(|ui| {
            ui.add(
                egui::Label::new(
                    egui::RichText::new(format!("Refine normalization · sub-{subject}")).strong(),
                )
                .selectable(false),
            );
            ui.add(
                egui::Label::new(
                    egui::RichText::new(
                        "Corrections are added to the normalization as one more transform; the automatic normalization is kept.",
                    )
                    .small()
                    .color(pal.text_muted),
                )
                .selectable(false),
            );
            if let Some(bar) = bar.as_deref_mut() {
                bar.show(ui);
            }
            if bar.is_none()
                && ui
                    .button("Open Refine normalization in separate window")
                    .on_hover_text(
                        "Show Refine normalization in a separate window that can be maximised or set to full screen (F11)",
                    )
                    .clicked()
            {
                pop = true;
            }
        });
        if let Some(notice) = &self.notice {
            ui.add(
                egui::Label::new(egui::RichText::new(notice).small().color(pal.ok))
                    .wrap()
                    .selectable(false),
            );
        }
        self.gate_banner(ui, &subject, out);
        let mut choice = None;
        if let Some(prompt) = self.prompt.clone() {
            choice = follow::banner(ui, &WORDING, &subject, &prompt, self.is_dirty(), None);
        }
        if self.switching.is_some() {
            ui.vertical_centered(|ui| {
                ui.add_space(unit * 3.0);
                ui.add(egui::Spinner::new().size(unit * 1.5));
                ui.add(
                    egui::Label::new(
                        egui::RichText::new("Carrying the corrections to the other frame…")
                            .color(pal.text_muted),
                    )
                    .selectable(false),
                );
            });
        } else if self.discarded {
            ui.vertical_centered(|ui| {
                ui.add_space(unit * 3.0);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(follow::discarded_text(&WORDING, &subject))
                            .color(pal.text_muted),
                    )
                    .wrap()
                    .selectable(false),
                );
            });
        } else if let Some(panel) = self.panel.as_mut() {
            let result = panel.show(ui);
            if let Some(applied) = result.applied {
                if let Some(owner) = self.owner.clone() {
                    if let HostApplied::Saved {
                        corrections, frame, ..
                    } = applied
                    {
                        if self.gate.as_ref().is_some_and(|g| g.owner == owner)
                            && self.answer_gate(GateOutcome::Saved {
                                corrections,
                                frame: crate::refine_view_host::frame_of(frame),
                            })
                        {
                            out.answered = Some("saved");
                        }
                    }
                    out.applied = Some((owner, applied));
                }
            }
            if result.cancelled
                && self
                    .gate
                    .as_ref()
                    .is_some_and(|g| Some(&g.owner) == self.owner.as_ref())
                && self.answer_gate(GateOutcome::NoChange)
            {
                out.answered = Some("no change");
            }
            if let Some((to, record)) = result.switch_frame {
                self.start_switch(to, record, ui.ctx());
            }
        }
        if pop {
            self.popped_out = true;
            ui.ctx().request_repaint();
        }
        if let Some(c) = choice {
            self.apply_choice(c);
            ui.ctx().request_repaint();
        }
        self.confirm_ui(ui.ctx(), out);
    }

    fn confirm_ui(&mut self, ctx: &egui::Context, out: &mut NormRefineOutput) {
        if !self.confirm_close {
            return;
        }
        let mut close = false;
        let mut keep = false;
        egui::Window::new("Discard the corrections?")
            .id(egui::Id::new("refine_normalization_close"))
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .show(ctx, |ui| {
                ui.label("The corrections you made have not been saved.");
                ui.add_space(em(ui) * 0.5);
                ui.horizontal(|ui| {
                    if ui
                        .button("Discard and close")
                        .on_hover_text("Lose the unsaved corrections and let the run go on")
                        .clicked()
                    {
                        close = true;
                    }
                    if ui
                        .button("Keep editing")
                        .on_hover_text("Go back to the corrections")
                        .clicked()
                    {
                        keep = true;
                    }
                });
            });
        if close {
            self.confirm_close = false;
            self.close_without_changes(out);
        } else if keep {
            self.confirm_close = false;
        }
    }
}

pub fn applied_line(owner: &RefineOwner, applied: HostApplied) -> String {
    match applied {
        HostApplied::Saved {
            corrections,
            frame,
            approved,
        } => format!(
            "✔ Refine normalization: sub-{}: {corrections} {} saved in {}{}",
            owner.subject,
            if corrections == 1 {
                "correction"
            } else {
                "corrections"
            },
            frame.label().to_lowercase(),
            if approved {
                "; normalization approved"
            } else {
                ""
            }
        ),
        HostApplied::Reverted => format!(
            "✔ Refine normalization: sub-{}: the automatic normalization was restored",
            owner.subject
        ),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use dbsloc_pipeline::derivatives;
    use dbsloc_pipeline::norm_refine::Frame;
    use dbsloc_viz::warp_refine_app::CorrectionEdit;
    use dbsloc_viz::warp_refine_fixture::{write_fixture, FixtureOptions, BUMP_CENTRE_RAS};
    use std::path::{Path, PathBuf};

    const SPACE: &str = "MNI152NLin2009bAsym";

    fn write_dataset(root: &Path, template: Option<PathBuf>) -> RunOptions {
        let fx = write_fixture(
            &root.join("fixture"),
            &FixtureOptions {
                template,
                template_t2: None,
                atlas_dir: None,
            },
        )
        .unwrap();
        let raw = root.join("rawdata/sub-1/ses-preop/anat/sub-1_ses-preop_T1w.nii.gz");
        std::fs::create_dir_all(raw.parent().unwrap()).unwrap();
        std::fs::copy(&fx.request.subject_images[0].path, &raw).unwrap();
        let sub = dbsloc_pipeline::bids::resolve_subject_with(root, "1", false).unwrap();
        let log = derivatives::norm_method_log(&sub);
        std::fs::create_dir_all(log.parent().unwrap()).unwrap();
        std::fs::write(
            &log,
            serde_json::to_string_pretty(&serde_json::json!({
                "method": "ants_syn",
                "template_space": SPACE,
                "template": [fx.request.template_nii.to_string_lossy()],
                "approval": 0,
            }))
            .unwrap(),
        )
        .unwrap();
        let forward = derivatives::norm_forward(&sub, SPACE);
        std::fs::create_dir_all(forward.parent().unwrap()).unwrap();
        std::fs::copy(&fx.request.forward_xfm, &forward).unwrap();
        std::fs::copy(
            &fx.request.inverse_xfm,
            derivatives::norm_inverse(&sub, SPACE),
        )
        .unwrap();
        let anchor = derivatives::norm_anchor_image(&sub, SPACE);
        std::fs::create_dir_all(anchor.parent().unwrap()).unwrap();
        std::fs::copy(&fx.request.template_nii, &anchor).unwrap();
        RunOptions::new(root, "1")
    }

    fn owner(subject: &str) -> RefineOwner {
        RefineOwner {
            bids_dir: PathBuf::from("data"),
            subject: subject.to_owned(),
        }
    }

    fn request() -> GateRequest {
        GateRequest {
            bids_dir: PathBuf::from("data"),
            output_dir: None,
            subj_id: "sub-7".to_owned(),
        }
    }

    #[test]
    fn the_tab_opens_a_normalization_and_carries_corrections_to_the_native_frame() {
        let dir = tempfile::tempdir().unwrap();
        let opts = write_dataset(dir.path(), None);
        let (panel, owner, _) = prepare_job(opts.clone()).unwrap();
        assert_eq!(owner.subject, "1");
        assert!(panel.has_host());
        assert_eq!(panel.frame(), RefineFrame::Template);
        assert!(!panel.request().subject_images.is_empty());
        assert!(!panel.is_dirty());
        let mut record = panel.record().clone();
        let target = BUMP_CENTRE_RAS;
        record.corrections = vec![CorrectionEdit {
            name: "point_1".into(),
            kind: "point".into(),
            radius_mm: 10.0,
            include: true,
            source: vec![[target[0] - 3.0, target[1], target[2] - 2.0]],
            target: vec![target],
            snap: None,
        }];
        let switched =
            switch_job(&opts, panel.request().clone(), RefineFrame::Native, &record).unwrap();
        assert_eq!(switched.frame(), RefineFrame::Native);
        assert_eq!(switched.record().frame, RefineFrame::Native);
        assert_eq!(switched.record().corrections.len(), 1);
        assert_ne!(switched.record().corrections[0].target, vec![target]);
        assert!(switched.is_dirty());
        let mut tab = NormRefineTab::default();
        tab.begin(switched, owner, opts.clone());
        tab.set_locked(Some(RUN_LOCKED.to_owned()));
        assert_eq!(
            tab.panel.as_ref().and_then(|p| p.locked()),
            Some(RUN_LOCKED)
        );
        tab.set_locked(None);
        assert!(tab.panel.as_ref().is_some_and(|p| p.locked().is_none()));
        let mut missing = opts.clone();
        missing.subject = "2".into();
        assert!(prepare_job(missing).is_err());
    }

    #[test]
    #[ignore = "writes the synthetic dataset for the screenshot to DBSLOC_REFINE_NORMALIZATION_DATASET"]
    fn write_screenshot_dataset() {
        let root = PathBuf::from(std::env::var_os("DBSLOC_REFINE_NORMALIZATION_DATASET").unwrap());
        let template = std::env::var_os("DBSLOC_REFINE_NORMALIZATION_TEMPLATE").map(PathBuf::from);
        let _ = std::fs::remove_dir_all(&root);
        let opts = write_dataset(&root, template);
        prepare_job(opts).unwrap();
    }

    #[test]
    fn the_hook_waits_for_the_answer_and_honours_the_stop_flag() {
        let (to_ui, from_pipeline) = mpsc::channel::<GateMsg>();
        let worker = std::thread::spawn(move || await_answer(&request(), None, &to_ui, &|| {}));
        let msg = from_pipeline.recv().unwrap();
        assert_eq!(owner_of(&msg.request).subject, "7");
        let saved = GateOutcome::Saved {
            corrections: 2,
            frame: Frame::Native,
        };
        msg.reply.send(saved.clone()).unwrap();
        assert_eq!(worker.join().unwrap(), saved);

        let (to_ui, _from_pipeline) = mpsc::channel::<GateMsg>();
        let stop = AtomicBool::new(true);
        assert_eq!(
            await_answer(&request(), Some(&stop), &to_ui, &|| {}),
            GateOutcome::Cancelled
        );

        let (to_ui, from_pipeline) = mpsc::channel::<GateMsg>();
        let worker = std::thread::spawn(move || await_answer(&request(), None, &to_ui, &|| {}));
        drop(from_pipeline.recv().unwrap());
        assert_eq!(
            worker.join().unwrap(),
            GateOutcome::Failed(GATE_CLOSED.to_owned())
        );

        let (to_ui, from_pipeline) = mpsc::channel::<GateMsg>();
        drop(from_pipeline);
        assert_eq!(
            await_answer(&request(), None, &to_ui, &|| {}),
            GateOutcome::Failed(GATE_CLOSED.to_owned())
        );
    }

    #[test]
    fn the_gate_survives_opening_holds_the_tab_and_is_answered_once() {
        let mut tab = NormRefineTab::default();
        let (reply, answers) = mpsc::channel();
        tab.begin_gate(owner("1"), reply);
        assert_eq!(tab.gate_owner(), Some(&owner("1")));
        tab.show_opening(Target::new("data", Some("1")));
        assert!(tab.awaits(&owner("1")));
        assert_eq!(tab.gate_owner(), Some(&owner("1")));
        assert!(answers.try_recv().is_err());
        assert_eq!(
            tab.follow_selection(&Target::new("data", Some("2")), false, true),
            Follow::Wait
        );
        tab.forget_target();
        assert!(tab.awaits(&owner("1")));
        tab.end();
        assert_eq!(answers.try_recv().unwrap(), GateOutcome::NoChange);
        assert!(tab.gate_owner().is_none());
        assert!(!tab.answer_gate(GateOutcome::NoChange));

        let (reply, answers) = mpsc::channel();
        tab.begin_gate(owner("3"), reply);
        let (next, next_answers) = mpsc::channel();
        tab.begin_gate(owner("4"), next);
        assert_eq!(answers.try_recv().unwrap(), GateOutcome::NoChange);
        assert!(tab.answer_gate(GateOutcome::Cancelled));
        assert_eq!(next_answers.try_recv().unwrap(), GateOutcome::Cancelled);
        let (reply, answers) = mpsc::channel();
        tab.begin_gate(owner("5"), reply);
        tab.drop_gate();
        assert!(answers.try_recv().is_err());
        assert!(tab.gate_owner().is_none());
    }

    #[test]
    fn the_texts_name_the_subject_and_the_result() {
        let (text, notice) = empty_state_text(None, None);
        assert_eq!((text.as_str(), notice), (NORM_PLACEHOLDER, None));
        let (text, notice) = empty_state_text(Some(&Target::new("data", None)), None);
        assert_eq!((text.as_str(), notice), (NORM_NO_SUBJECT, None));
        let (text, notice) =
            empty_state_text(Some(&Target::new("data", Some("4"))), Some("no transform"));
        assert!(text.starts_with("Refine normalization · sub-4:"), "{text}");
        assert_eq!(notice.as_deref(), Some("no transform"));
        assert_eq!(
            applied_line(
                &owner("1"),
                HostApplied::Saved {
                    corrections: 1,
                    frame: RefineFrame::Native,
                    approved: true
                }
            ),
            "✔ Refine normalization: sub-1: 1 correction saved in native space; normalization approved"
        );
        assert_eq!(
            applied_line(
                &owner("1"),
                HostApplied::Saved {
                    corrections: 3,
                    frame: RefineFrame::Template,
                    approved: false
                }
            ),
            "✔ Refine normalization: sub-1: 3 corrections saved in template space"
        );
        assert_eq!(
            applied_line(&owner("2"), HostApplied::Reverted),
            "✔ Refine normalization: sub-2: the automatic normalization was restored"
        );
    }
}

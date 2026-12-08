// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use eframe::egui;
use fastwarp_reg::dense_field::jacobian_stats;
use fastwarp_reg::landmark::{interaction_grid, FitOptions, Landmark, LandmarkField};
use fastwarp_reg::transform::read_transform_file;
use fastwarp_reg::Grid;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::atlas_sets::{build_lead_set, default_set_index};
use crate::error::{VizError, VizResult};
use crate::gesture_zoom::{
    adjust_zoom, adjust_zoom_pinch, adjust_zoom_right_drag, wheel_delta_points,
    SliceScrollAccumulator, ZOOM_MAX, ZOOM_MIN,
};
use crate::pane_view::{fit_zoom_and_pan, paint_frame_labels, PaneGeo};
use crate::refine_app::take_key;
use crate::refine_volume::{RefinePlane, RefineVolume, VolumeGeometry};
use crate::scene_manifest::AtlasLeadSetV1;
use crate::slice_ui::{consume_plain_key, SLICE_TEX_UV_FLIPPED_Y};
use crate::ui_tokens::{self, Palette};
use crate::warp_refine_render::{
    display_grid, first_field_grid, fixed_points, flip_xy, full_step_mm, mapped_points,
    points_bounds, structure_contours, AtlasMask, DenseMap, GridField, LayerRef, LayerSpace,
    Mapping, PaneGrid, PaneInputs, PaneRender, PaneUpdate, PreviewScheduler, Segment, Window, P3,
};
use crate::warp_refine_tools::{
    centroid, curve_points, draw_add, invert_point, prepare, resample_count, resample_curve, ring,
    smudge_step, snap_to_structure, CommitContext, CorrectionName, CorrectionsEditor, DrawMode,
    NewCorrection, Pending, RingMode, Tool, RING_AMOUNT_DEFAULT_PCT, RING_AMOUNT_RANGE_PCT,
    SAMPLE_STEP_MM,
};

pub const RADIUS_MIN_MM: f64 = 1.0;
pub const TOOL_RADIUS_MIN_MM: f64 = 5.0;
pub const RADIUS_MAX_MM: f64 = 50.0;
pub const RADIUS_DEFAULT_MM: f64 = 15.0;
pub const STIFFNESS_DEFAULT: f64 = 0.1;
pub const STIFFNESS_MAX: f64 = 20.0;
pub const FIELD_SPACING_DEFAULT_MM: f64 = 2.0;
pub const FIELD_SPACING_RANGE_MM: (f64, f64) = (0.5, 10.0);
pub const INITIAL_CENTRE_RAS: [f64; 3] = [0.0, -12.0, -8.4];
pub const INITIAL_FIT_MM: f64 = 80.0;
const DEFAULT_EM: f32 = 14.0;
const PANE_GAP_EM: f32 = 0.3;
const PAN_DRAG_GAIN: f32 = 1.35;
const FRAME_BUDGET_MS: f64 = 20.0;
const SETTLE_S: f64 = 0.15;
const TEMPLATE_OPACITY_ON: f32 = 0.5;
const STROKE_THIN_EM: f32 = 0.07;
const STROKE_OUTLINE_EM: f32 = 0.11;
const RADIUS_STEP_UP: f64 = 1.2;
const RADIUS_STEP_DOWN: f64 = 0.8;
const POLL_MS: u64 = 100;
const MARKER_EM: f32 = 0.28;
const NEAR_SLICE_VOXELS: f64 = 1.0;

const SHORTCUT_ROWS: &[(&str, &str)] = &[
    ("1 / 2 / 3", "Single pane: axial / coronal / sagittal"),
    ("0", "Show all three planes"),
    ("R", "Reset zoom and pan"),
    ("Hold S", "Hide the atlas outlines (pointer over a pane)"),
    ("Hold T", "Hide the subject image (pointer over a pane)"),
    (
        "Hold O",
        "Show the automatic normalization without the corrections (pointer over a pane)",
    ),
    (
        "+ or = / -",
        "Radius of the next correction larger / smaller",
    ),
    ("Mouse wheel", "Step the hovered pane's slice"),
    (
        "Left click or drag",
        "Use the chosen tool (no tool: move the crosshair)",
    ),
    ("Esc or right click", "Cancel the action in progress"),
    ("Ctrl + Z", "Undo the last change of the corrections"),
    ("Ctrl + Y or Ctrl + Shift + Z", "Redo"),
    ("Ctrl + Enter", "Save the corrections"),
    ("Shift + left drag", "Window and level of the subject image"),
    ("Right drag, pinch, Ctrl + wheel", "Zoom"),
    ("Middle drag, Alt + left drag", "Pan a zoomed pane"),
];

pub fn shortcut_rows() -> &'static [(&'static str, &'static str)] {
    SHORTCUT_ROWS
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefineFrame {
    #[default]
    Template,
    Native,
}

impl RefineFrame {
    pub fn label(self) -> &'static str {
        match self {
            RefineFrame::Template => "Template space",
            RefineFrame::Native => "Native space",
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

fn default_radius() -> f64 {
    RADIUS_DEFAULT_MM
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CorrectionEdit {
    pub name: String,
    #[serde(default)]
    pub kind: String,
    pub radius_mm: f64,
    #[serde(default = "included")]
    pub include: bool,
    pub source: Vec<[f64; 3]>,
    pub target: Vec<[f64; 3]>,
    #[serde(
        default,
        deserialize_with = "lenient_snap",
        skip_serializing_if = "Option::is_none"
    )]
    pub snap: Option<SnapMark>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SnapMode {
    #[default]
    LastCorrection,
    AllCorrections,
}

impl SnapMode {
    pub const ALL: [SnapMode; 2] = [SnapMode::LastCorrection, SnapMode::AllCorrections];

    pub fn label(self) -> &'static str {
        match self {
            SnapMode::LastCorrection => "Last correction",
            SnapMode::AllCorrections => "All corrections",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            SnapMode::LastCorrection => "Only the targets of the last correction move; the registration runs in a box around them, at least 30 mm beyond its points.",
            SnapMode::AllCorrections => "The targets of every correction move; the registration runs on the whole image and takes longer.",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SnapMark {
    pub mode: SnapMode,
    pub previous_target: Vec<[f64; 3]>,
}

fn lenient_snap<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<SnapMark>, D::Error> {
    let v = Option::<serde_json::Value>::deserialize(d)?;
    Ok(v.and_then(|v| serde_json::from_value(v).ok()))
}

#[derive(Clone, Debug, PartialEq)]
pub struct SnapRequest {
    pub record: RecordEdit,
    pub mode: SnapMode,
    pub subject_image: PathBuf,
    pub template_image: PathBuf,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SnapMoved {
    pub index: usize,
    pub name: String,
    pub previous_target: Vec<[f64; 3]>,
    pub target: Vec<[f64; 3]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SnapAnswer {
    pub moved: Vec<SnapMoved>,
    pub message: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RecordEdit {
    #[serde(default)]
    pub frame: RefineFrame,
    #[serde(default = "default_stiffness")]
    pub stiffness: f64,
    #[serde(default = "default_spacing")]
    pub field_spacing_mm: f64,
    #[serde(default)]
    pub corrections: Vec<CorrectionEdit>,
}

impl RecordEdit {
    pub fn empty(frame: RefineFrame) -> Self {
        Self {
            frame,
            stiffness: STIFFNESS_DEFAULT,
            field_spacing_mm: FIELD_SPACING_DEFAULT_MM,
            corrections: Vec::new(),
        }
    }

    pub fn landmark_count(&self) -> usize {
        self.corrections
            .iter()
            .filter(|c| c.include)
            .map(|c| c.target.len())
            .sum()
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImageChoice {
    pub key: String,
    pub label: String,
    pub path: PathBuf,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WarpRefineParams {
    #[serde(default = "default_radius")]
    pub radius_mm: f64,
}

impl Default for WarpRefineParams {
    fn default() -> Self {
        Self {
            radius_mm: RADIUS_DEFAULT_MM,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WarpRefineRequest {
    pub subj_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_root: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_dir: Option<PathBuf>,
    pub space: String,
    #[serde(default)]
    pub frame: RefineFrame,
    pub forward_xfm: PathBuf,
    pub inverse_xfm: PathBuf,
    pub template_nii: PathBuf,
    #[serde(default)]
    pub anchor_nii: Option<PathBuf>,
    #[serde(default)]
    pub record: Option<RecordEdit>,
    pub subject_images: Vec<ImageChoice>,
    #[serde(default)]
    pub template_images: Vec<ImageChoice>,
    #[serde(default)]
    pub atlas_sets: Vec<AtlasLeadSetV1>,
    #[serde(default)]
    pub atlas_set: Option<String>,
    #[serde(default)]
    pub params: WarpRefineParams,
}

impl WarpRefineRequest {
    pub fn from_path(path: &Path) -> VizResult<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| VizError::Refine(format!("{}: {e}", path.display())))?;
        serde_json::from_str(&text)
            .map_err(|e| VizError::Refine(format!("{}: {e}", path.display())))
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct WarpRefineOutput {
    pub save: Option<RecordEdit>,
    pub approve: bool,
    pub revert: bool,
    pub cancelled: bool,
    pub switch_frame: Option<(RefineFrame, RecordEdit)>,
    pub applied: Option<HostApplied>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostApplied {
    Saved {
        corrections: usize,
        frame: RefineFrame,
        approved: bool,
    },
    Reverted,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoldWarning {
    pub places: u64,
    pub volume_mm3: f64,
    pub jacobian_min: f64,
}

pub trait WarpRefineHost: Send + Sync {
    fn check(&self, record: &RecordEdit) -> Result<Option<FoldWarning>, String>;
    fn save(&self, record: &RecordEdit, approve: bool) -> Result<String, String>;
    fn revert(&self) -> Result<String, String>;
    fn snap(&self, _request: &SnapRequest, _cancel: &AtomicBool) -> Result<SnapAnswer, String> {
        Err("Snap needs the application".into())
    }
}

enum HostJob {
    Check(RecordEdit, bool),
    Save(RecordEdit, bool),
    Revert,
    Snap(SnapRequest, Arc<AtomicBool>),
}

enum HostDone {
    Checked(RecordEdit, bool, Option<FoldWarning>),
    Saved(RecordEdit, bool, String),
    Reverted(String),
    Snapped(Box<RecordEdit>, SnapMode, Result<SnapAnswer, String>, bool),
    Failed(&'static str, String),
}

fn run_host_job(host: &dyn WarpRefineHost, job: HostJob) -> HostDone {
    match job {
        HostJob::Check(record, approve) => match host.check(&record) {
            Ok(fold) => HostDone::Checked(record, approve, fold),
            Err(e) => HostDone::Failed("The corrections could not be checked", e),
        },
        HostJob::Save(record, approve) => match host.save(&record, approve) {
            Ok(msg) => HostDone::Saved(record, approve, msg),
            Err(e) => HostDone::Failed("The corrections could not be saved", e),
        },
        HostJob::Revert => match host.revert() {
            Ok(msg) => HostDone::Reverted(msg),
            Err(e) => HostDone::Failed("The automatic normalization could not be restored", e),
        },
        HostJob::Snap(request, cancel) => {
            let answer = host.snap(&request, &cancel);
            let cancelled = cancel.load(Ordering::Relaxed);
            HostDone::Snapped(Box::new(request.record), request.mode, answer, cancelled)
        }
    }
}

pub fn apply_snap(
    record: &RecordEdit,
    sent: &RecordEdit,
    mode: SnapMode,
    moved: &[SnapMoved],
) -> (RecordEdit, usize) {
    let mut next = record.clone();
    if record.frame != sent.frame
        || record.stiffness != sent.stiffness
        || record.corrections != sent.corrections
    {
        return (next, 0);
    }
    let mut applied = 0;
    for m in moved {
        let Some(c) = next.corrections.get_mut(m.index) else {
            continue;
        };
        if c.name != m.name || c.target != m.previous_target || m.target.len() != c.target.len() {
            continue;
        }
        c.target.clone_from(&m.target);
        c.snap = Some(SnapMark {
            mode,
            previous_target: m.previous_target.clone(),
        });
        applied += 1;
    }
    (next, applied)
}

pub fn fold_question(f: &FoldWarning) -> String {
    format!(
        "The correction folds the image at {} {} ({:.1} mm³); save anyway?",
        f.places,
        if f.places == 1 { "place" } else { "places" },
        f.volume_mm3
    )
}

pub fn record_landmarks(record: &RecordEdit) -> VizResult<Vec<Landmark>> {
    let bad = |m: String| VizError::Refine(format!("refinement record: {m}"));
    if !(0.0..=STIFFNESS_MAX).contains(&record.stiffness) {
        return Err(bad(format!(
            "stiffness {} outside 0–{STIFFNESS_MAX}",
            record.stiffness
        )));
    }
    let (lo, hi) = FIELD_SPACING_RANGE_MM;
    if !(lo..=hi).contains(&record.field_spacing_mm) {
        return Err(bad(format!(
            "field spacing {} mm outside {lo}–{hi} mm",
            record.field_spacing_mm
        )));
    }
    let mut out = Vec::new();
    for c in &record.corrections {
        if c.source.len() != c.target.len() {
            return Err(bad(format!(
                "correction {} has {} source and {} target points",
                c.name,
                c.source.len(),
                c.target.len()
            )));
        }
        if !(RADIUS_MIN_MM..=RADIUS_MAX_MM).contains(&c.radius_mm) {
            return Err(bad(format!(
                "correction {}: radius {} mm outside 1–50 mm",
                c.name, c.radius_mm
            )));
        }
        if !c.include {
            continue;
        }
        out.extend(c.source.iter().zip(&c.target).map(|(s, t)| Landmark {
            target: flip_xy(*t),
            source: flip_xy(*s),
            radius: c.radius_mm,
        }));
    }
    Ok(out)
}

#[derive(Default)]
pub struct LoadProgress {
    done: AtomicUsize,
    total: AtomicUsize,
    item: Mutex<String>,
}

impl LoadProgress {
    pub fn snapshot(&self) -> (usize, usize, String) {
        let item = self.item.lock().map(|s| s.clone()).unwrap_or_default();
        (
            self.done.load(Ordering::Relaxed),
            self.total.load(Ordering::Relaxed).max(1),
            item,
        )
    }

    fn add_total(&self, n: usize) {
        self.total.fetch_add(n, Ordering::Relaxed);
    }

    fn start(&self, item: &str) {
        if let Ok(mut s) = self.item.lock() {
            *s = item.to_owned();
        }
    }

    fn finish(&self) {
        self.done.fetch_add(1, Ordering::Relaxed);
    }
}

fn file_label(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string())
}

fn reg_err(what: &str, path: &Path, e: impl std::fmt::Display) -> VizError {
    VizError::NiftiLoad(format!("{what} {}: {e}", path.display()))
}

struct LoadedImage {
    vol: Arc<RefineVolume>,
    window: Window,
}

fn load_image(path: &Path) -> VizResult<LoadedImage> {
    let vol = RefineVolume::load(path)?;
    let (center, width) = vol.default_window();
    Ok(LoadedImage {
        vol: Arc::new(vol),
        window: Window { center, width },
    })
}

struct ImageSlot {
    choice: ImageChoice,
    id: u64,
    image: Option<LoadedImage>,
    window: Option<Window>,
    loading: Option<Receiver<VizResult<LoadedImage>>>,
    error: Option<String>,
}

impl ImageSlot {
    fn new(choice: ImageChoice, id: u64) -> Self {
        Self {
            choice,
            id,
            image: None,
            window: None,
            loading: None,
            error: None,
        }
    }

    fn set(&mut self, img: LoadedImage) {
        self.window = Some(img.window);
        self.image = Some(img);
        self.error = None;
    }

    fn request(&mut self, ctx: &egui::Context) {
        if self.image.is_some() || self.loading.is_some() {
            return;
        }
        let (tx, rx) = channel();
        let path = self.choice.path.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(load_image(&path));
            ctx.request_repaint();
        });
        self.loading = Some(rx);
        self.error = None;
    }

    fn poll(&mut self) -> bool {
        let Some(rx) = &self.loading else {
            return false;
        };
        match rx.try_recv() {
            Ok(Ok(img)) => {
                self.set(img);
                self.loading = None;
                true
            }
            Ok(Err(e)) => {
                self.error = Some(e.to_string());
                self.loading = None;
                true
            }
            Err(TryRecvError::Empty) => false,
            Err(TryRecvError::Disconnected) => {
                self.error = Some("the image could not be read".into());
                self.loading = None;
                true
            }
        }
    }
}

struct LoadedAtlas {
    names: Vec<String>,
    colors: Vec<[f32; 4]>,
    initial: Vec<bool>,
    masks: Vec<Option<Arc<AtlasMask>>>,
}

#[derive(Clone)]
struct CancelToken {
    current: Arc<AtomicU64>,
    mine: u64,
}

impl CancelToken {
    fn cancelled(&self) -> bool {
        self.current.load(Ordering::Acquire) != self.mine
    }
}

fn atlas_cancelled() -> VizError {
    VizError::Refine("loading the atlas set was cancelled".into())
}

fn load_atlas_set(
    set: &AtlasLeadSetV1,
    progress: Option<&LoadProgress>,
    cancel: Option<&CancelToken>,
) -> VizResult<LoadedAtlas> {
    let stop = || cancel.is_some_and(CancelToken::cancelled);
    if stop() {
        return Err(atlas_cancelled());
    }
    let built = build_lead_set(set, &None)?;
    if let Some(p) = progress {
        p.add_total(built.meshes.len());
    }
    let masks: Vec<Option<Arc<AtlasMask>>> = built
        .meshes
        .par_iter()
        .map(|m| {
            if stop() {
                return None;
            }
            if let Some(p) = progress {
                p.start(&m.name);
            }
            let mask = m
                .source
                .as_ref()
                .and_then(|src| match AtlasMask::load(src) {
                    Ok(mask) => mask.map(Arc::new),
                    Err(e) => {
                        crate::viz_eprintln!("[warp-refine] atlas {}: {e}", m.name);
                        None
                    }
                });
            if let Some(p) = progress {
                p.finish();
            }
            mask
        })
        .collect();
    if stop() {
        return Err(atlas_cancelled());
    }
    Ok(LoadedAtlas {
        names: built.meshes.iter().map(|m| m.name.clone()).collect(),
        colors: built.meshes.iter().map(|m| m.color).collect(),
        initial: built.initial,
        masks,
    })
}

#[derive(Default)]
struct AtlasState {
    sets: Vec<AtlasLeadSetV1>,
    sel: usize,
    loaded: Option<LoadedAtlas>,
    visible: Vec<bool>,
    rev: u64,
    loading: Option<Receiver<VizResult<LoadedAtlas>>>,
    error: Option<String>,
    shown: Vec<(usize, Arc<AtlasMask>)>,
    shown_rev: Option<u64>,
    token: Arc<AtomicU64>,
}

impl Drop for AtlasState {
    fn drop(&mut self) {
        self.token.fetch_add(1, Ordering::AcqRel);
    }
}

impl AtlasState {
    fn next_token(&self) -> CancelToken {
        CancelToken {
            mine: self.token.fetch_add(1, Ordering::AcqRel) + 1,
            current: Arc::clone(&self.token),
        }
    }

    fn install(&mut self, loaded: LoadedAtlas) {
        self.visible = loaded.initial.clone();
        self.visible.resize(loaded.masks.len(), true);
        self.loaded = Some(loaded);
        self.error = None;
        self.rev += 1;
    }

    fn choose(&mut self, idx: usize, ctx: &egui::Context) {
        if idx == self.sel && (self.loaded.is_some() || self.loading.is_some()) {
            return;
        }
        let Some(set) = self.sets.get(idx).cloned() else {
            return;
        };
        self.sel = idx;
        self.loaded = None;
        self.visible.clear();
        self.rev += 1;
        let (tx, rx) = channel();
        let ctx = ctx.clone();
        let token = self.next_token();
        std::thread::spawn(move || {
            let loaded = load_atlas_set(&set, None, Some(&token));
            if !token.cancelled() {
                let _ = tx.send(loaded);
                ctx.request_repaint();
            }
        });
        self.loading = Some(rx);
    }

    fn poll(&mut self) -> bool {
        let Some(rx) = &self.loading else {
            return false;
        };
        match rx.try_recv() {
            Ok(Ok(loaded)) => {
                self.loading = None;
                self.install(loaded);
                true
            }
            Ok(Err(e)) => {
                self.loading = None;
                self.error = Some(e.to_string());
                self.rev += 1;
                true
            }
            Err(TryRecvError::Empty) => false,
            Err(TryRecvError::Disconnected) => {
                self.loading = None;
                self.error = Some("the atlas set could not be read".into());
                true
            }
        }
    }

    fn refresh_shown(&mut self) {
        if self.shown_rev == Some(self.rev) {
            return;
        }
        self.shown.clear();
        if let Some(loaded) = &self.loaded {
            for (i, m) in loaded.masks.iter().enumerate() {
                if let (true, Some(m)) = (self.visible.get(i).copied().unwrap_or(false), m) {
                    self.shown.push((i, Arc::clone(m)));
                }
            }
        }
        self.shown_rev = Some(self.rev);
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitSummary {
    pub corrections: usize,
    pub landmarks: usize,
    pub seconds: f64,
    pub jacobian_min: Option<f64>,
}

struct FitResult {
    generation: u64,
    field: VizResult<Option<GridField>>,
    summary: FitSummary,
}

fn superseded(latest: Option<&AtomicU64>, generation: u64) -> bool {
    latest.is_some_and(|l| l.load(Ordering::Acquire) != generation)
}

fn run_fit(
    record: &RecordEdit,
    igrid: &Grid,
    generation: u64,
    latest: Option<&AtomicU64>,
) -> FitResult {
    let started = Instant::now();
    let corrections = record.corrections.iter().filter(|c| c.include).count();
    let mut summary = FitSummary {
        corrections,
        landmarks: 0,
        seconds: 0.0,
        jacobian_min: None,
    };
    let field = (|| -> VizResult<Option<GridField>> {
        let landmarks = record_landmarks(record)?;
        summary.landmarks = landmarks.len();
        if landmarks.is_empty() || superseded(latest, generation) {
            return Ok(None);
        }
        let (field, _) = LandmarkField::fit(&landmarks, &FitOptions::new(record.stiffness))
            .map_err(|e| VizError::Refine(format!("the landmark system has no solution: {e}")))?;
        if superseded(latest, generation) {
            return Ok(None);
        }
        let values = field
            .evaluate_grid(igrid)
            .map_err(|e| VizError::Refine(format!("evaluating the correction: {e}")))?;
        summary.jacobian_min = jacobian_stats(&values, None).ok().map(|j| j.min);
        Ok(Some(GridField::from_vector_field(&values)))
    })();
    summary.seconds = started.elapsed().as_secs_f64();
    FitResult {
        generation,
        field,
        summary,
    }
}

struct FitJob {
    record: RecordEdit,
    igrid: Grid,
    generation: u64,
}

struct FitSlot {
    job: Mutex<(Option<FitJob>, bool)>,
    wake: Condvar,
}

struct FitWorker {
    slot: Arc<FitSlot>,
    rx: Receiver<FitResult>,
    latest: Arc<AtomicU64>,
    submitted: u64,
    received: u64,
}

fn fit_loop(slot: Arc<FitSlot>, tx: Sender<FitResult>, latest: Arc<AtomicU64>) {
    loop {
        let job = {
            let mut guard = match slot.job.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            loop {
                if guard.1 {
                    return;
                }
                if let Some(job) = guard.0.take() {
                    break job;
                }
                guard = match slot.wake.wait(guard) {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
            }
        };
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_fit(&job.record, &job.igrid, job.generation, Some(&latest))
        }))
        .unwrap_or_else(|_| FitResult {
            generation: job.generation,
            field: Err(VizError::Refine("the fit stopped unexpectedly".into())),
            summary: FitSummary {
                corrections: 0,
                landmarks: 0,
                seconds: 0.0,
                jacobian_min: None,
            },
        });
        if tx.send(res).is_err() {
            return;
        }
    }
}

impl FitWorker {
    fn new() -> Self {
        let slot = Arc::new(FitSlot {
            job: Mutex::new((None, false)),
            wake: Condvar::new(),
        });
        let latest = Arc::new(AtomicU64::new(0));
        let (tx, rx) = channel();
        let (s, l) = (Arc::clone(&slot), Arc::clone(&latest));
        std::thread::spawn(move || fit_loop(s, tx, l));
        Self {
            slot,
            rx,
            latest,
            submitted: 0,
            received: 0,
        }
    }

    fn submit(&mut self, record: RecordEdit, igrid: Grid) -> u64 {
        self.submitted += 1;
        let generation = self.submitted;
        self.latest.store(generation, Ordering::Release);
        let mut guard = match self.slot.job.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.0 = Some(FitJob {
            record,
            igrid,
            generation,
        });
        drop(guard);
        self.slot.wake.notify_one();
        generation
    }

    fn busy(&self) -> bool {
        self.received < self.submitted
    }

    fn poll(&mut self) -> Result<Option<FitResult>, ()> {
        let mut out = None;
        loop {
            match self.rx.try_recv() {
                Ok(res) => {
                    self.received = self.received.max(res.generation);
                    if res.generation == self.submitted {
                        out = Some(res);
                    }
                }
                Err(TryRecvError::Empty) => return Ok(out),
                Err(TryRecvError::Disconnected) => {
                    self.received = self.submitted;
                    return if out.is_some() { Ok(out) } else { Err(()) };
                }
            }
        }
    }
}

impl Drop for FitWorker {
    fn drop(&mut self) {
        self.latest.store(u64::MAX, Ordering::Release);
        let mut guard = match self.slot.job.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.1 = true;
        guard.0 = None;
        drop(guard);
        self.slot.wake.notify_all();
    }
}

fn template_for(subject_key: &str, templates: &[ImageChoice]) -> usize {
    let want = if subject_key.to_ascii_uppercase().contains("T2") {
        "T2"
    } else {
        "T1"
    };
    templates
        .iter()
        .position(|t| t.key.to_ascii_uppercase().contains(want))
        .unwrap_or(0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    Triple,
    Single(RefinePlane),
}

pub struct WarpRefinePanel {
    req: WarpRefineRequest,
    frame: RefineFrame,
    fixed: VolumeGeometry,
    mapping: Mapping,
    map_rev: u64,
    field_grid: Grid,
    igrid: Grid,
    editor: CorrectionsEditor,
    fitted_rev: Option<u64>,
    radius_mm: f64,
    subjects: Vec<ImageSlot>,
    subj_sel: usize,
    templates: Vec<ImageSlot>,
    tmpl_sel: usize,
    tmpl_opacity: f32,
    tmpl_last: f32,
    atlas: AtlasState,
    show_outlines: bool,
    worker: FitWorker,
    dismissed_errors: Vec<String>,
    fit: Option<FitSummary>,
    fit_error: Option<String>,
    cross: P3,
    layout: Layout,
    zoom: [f32; 3],
    pan: [egui::Vec2; 3],
    fit_pending: [bool; 3],
    panes: [PaneRender; 3],
    tex: [Option<egui::TextureHandle>; 3],
    tex_ver: [u64; 3],
    sched: PreviewScheduler,
    step_full: f64,
    hover: Option<RefinePlane>,
    pointer: Option<egui::Pos2>,
    hold_outlines: bool,
    hold_subject: bool,
    hold_automatic: bool,
    scroll: SliceScrollAccumulator,
    frame_ms: Option<f64>,
    frame_factor: u32,
    last_full_ms: Option<f64>,
    last_preview_ms: Option<f64>,
    em: f32,
    out: WarpRefineOutput,
    geos: [Option<PaneGeo>; 3],
    tool: Tool,
    draw_mode: DrawMode,
    ring_mode: RingMode,
    ring_amount_pct: f64,
    pending: Pending,
    drag_plane: Option<RefinePlane>,
    smudge_spare: Option<GridField>,
    queued: VecDeque<(NewCorrection, f64)>,
    auto_update: bool,
    modifiable: bool,
    selected: Option<usize>,
    show_sources: bool,
    show_targets: bool,
    name_edit: Option<(usize, String)>,
    table_note: Option<String>,
    tool_note: Option<String>,
    host: Option<Arc<dyn WarpRefineHost>>,
    frame_switch: bool,
    locked: Option<String>,
    job: Option<Receiver<HostDone>>,
    job_label: &'static str,
    job_title: &'static str,
    fold_ask: Option<(FoldWarning, RecordEdit, bool)>,
    revert_ask: bool,
    host_note: Option<String>,
    host_error: Option<(&'static str, String)>,
    snap_mode: SnapMode,
    snap_auto: bool,
    snap_cancel: Option<Arc<AtomicBool>>,
    snap_again: bool,
}

impl Drop for WarpRefinePanel {
    fn drop(&mut self) {
        self.cancel_snap();
    }
}

impl WarpRefinePanel {
    pub fn new(req: WarpRefineRequest) -> VizResult<Self> {
        Self::load(req, &LoadProgress::default())
    }

    pub fn from_request_path(path: &Path) -> VizResult<Self> {
        Self::new(WarpRefineRequest::from_path(path)?)
    }

    pub fn load(req: WarpRefineRequest, progress: &LoadProgress) -> VizResult<Self> {
        if req.subject_images.is_empty() {
            return Err(VizError::Refine(
                "the request lists no subject image".into(),
            ));
        }
        let frame = req.frame;
        let record = req
            .record
            .clone()
            .unwrap_or_else(|| RecordEdit::empty(frame));
        if record.frame != frame {
            return Err(VizError::Refine(format!(
                "the refinement record is in the {} frame, the request in the {} frame",
                record.frame.label().to_lowercase(),
                frame.label().to_lowercase()
            )));
        }
        record_landmarks(&record)?;
        let fixed_path = match frame {
            RefineFrame::Template => req.template_nii.clone(),
            RefineFrame::Native => req.anchor_nii.clone().ok_or_else(|| {
                VizError::Refine("the native frame needs the anchor image (anchor_nii)".into())
            })?,
        };
        progress.add_total(5 + usize::from(!req.template_images.is_empty()));
        progress.start(&file_label(&fixed_path));
        let fixed_image = load_image(&fixed_path)?;
        let fixed = fixed_image.vol.geometry().clone();
        let fixed_grid = fastwarp_reg::nifti_io::read_grid(&fixed_path)
            .map_err(|e| reg_err("the image", &fixed_path, e))?;
        progress.finish();
        progress.start("normalization");
        let forward = read_transform_file(&req.forward_xfm)
            .map_err(|e| reg_err("the normalization", &req.forward_xfm, e))?;
        let (chain, cross) = match frame {
            RefineFrame::Template => (forward, INITIAL_CENTRE_RAS),
            RefineFrame::Native => {
                let cross = flip_xy(forward.apply(flip_xy(INITIAL_CENTRE_RAS)));
                drop(forward);
                let inverse = read_transform_file(&req.inverse_xfm)
                    .map_err(|e| reg_err("the normalization", &req.inverse_xfm, e))?;
                (inverse, cross)
            }
        };
        progress.finish();
        let field_grid = match frame {
            RefineFrame::Template => first_field_grid(&chain).unwrap_or(fixed_grid),
            RefineFrame::Native => fixed_grid,
        };
        let igrid = interaction_grid(&field_grid, record.field_spacing_mm)
            .map_err(|e| VizError::Refine(format!("the interaction grid: {e}")))?;
        progress.start("dense normalization field");
        let dense = DenseMap::new(chain, &display_grid(&fixed_grid)?)?;
        progress.finish();
        let mut subjects: Vec<ImageSlot> = req
            .subject_images
            .iter()
            .enumerate()
            .map(|(i, c)| ImageSlot::new(c.clone(), 1 + i as u64))
            .collect();
        let mut templates: Vec<ImageSlot> = req
            .template_images
            .iter()
            .enumerate()
            .map(|(i, c)| ImageSlot::new(c.clone(), 1001 + i as u64))
            .collect();
        let tmpl_sel = template_for(&req.subject_images[0].key, &req.template_images);
        let mut fixed_image = Some(fixed_image);
        let mut fill = |slot: &mut ImageSlot| -> VizResult<()> {
            progress.start(&slot.choice.label);
            if slot.choice.path == fixed_path {
                if let Some(img) = fixed_image.take() {
                    slot.set(img);
                } else {
                    slot.set(load_image(&slot.choice.path)?);
                }
            } else {
                slot.set(load_image(&slot.choice.path)?);
            }
            progress.finish();
            Ok(())
        };
        fill(&mut subjects[0])?;
        if let Some(slot) = templates.get_mut(tmpl_sel) {
            fill(slot)?;
        }
        let mut atlas = AtlasState::default();
        atlas.sets = req.atlas_sets.clone();
        if !atlas.sets.is_empty() {
            let wanted = req.atlas_set.as_deref();
            atlas.sel = wanted
                .and_then(|w| atlas.sets.iter().position(|s| s.set_id() == w))
                .unwrap_or_else(|| default_set_index(atlas.sets.iter().map(|s| s.name.as_str())));
            match load_atlas_set(&atlas.sets[atlas.sel], Some(progress), None) {
                Ok(loaded) => atlas.install(loaded),
                Err(e) => atlas.error = Some(e.to_string()),
            }
        }
        progress.start("correction");
        let fitted = run_fit(&record, &igrid, 0, None);
        progress.finish();
        let correction = fitted.field?;
        let step_full = full_step_mm(&fixed);
        let radius_mm = req
            .params
            .radius_mm
            .clamp(TOOL_RADIUS_MIN_MM, RADIUS_MAX_MM);
        Ok(Self {
            frame,
            fixed,
            mapping: Mapping {
                dense,
                correction,
                temporary: None,
            },
            map_rev: 1,
            field_grid,
            igrid,
            editor: CorrectionsEditor::new(record),
            fitted_rev: Some(0),
            radius_mm,
            subjects,
            subj_sel: 0,
            templates,
            tmpl_sel,
            tmpl_opacity: 0.0,
            tmpl_last: TEMPLATE_OPACITY_ON,
            atlas,
            show_outlines: true,
            worker: FitWorker::new(),
            dismissed_errors: Vec::new(),
            fit: Some(fitted.summary),
            fit_error: None,
            cross,
            layout: Layout::Triple,
            zoom: [1.0; 3],
            pan: [egui::Vec2::ZERO; 3],
            fit_pending: [true; 3],
            panes: Default::default(),
            tex: Default::default(),
            tex_ver: [0; 3],
            sched: PreviewScheduler::new(FRAME_BUDGET_MS, SETTLE_S),
            step_full,
            hover: None,
            pointer: None,
            hold_outlines: false,
            hold_subject: false,
            hold_automatic: false,
            scroll: SliceScrollAccumulator::default(),
            frame_ms: None,
            frame_factor: 1,
            last_full_ms: None,
            last_preview_ms: None,
            em: DEFAULT_EM,
            out: WarpRefineOutput::default(),
            geos: [None; 3],
            tool: Tool::Crosshair,
            draw_mode: DrawMode::ToNearest,
            ring_mode: RingMode::Shrink,
            ring_amount_pct: RING_AMOUNT_DEFAULT_PCT,
            pending: Pending::Idle,
            drag_plane: None,
            smudge_spare: None,
            queued: VecDeque::new(),
            auto_update: true,
            modifiable: false,
            selected: None,
            show_sources: false,
            show_targets: true,
            name_edit: None,
            table_note: None,
            tool_note: None,
            host: None,
            frame_switch: false,
            locked: None,
            job: None,
            job_label: "",
            job_title: "",
            fold_ask: None,
            revert_ask: false,
            host_note: None,
            host_error: None,
            snap_mode: SnapMode::default(),
            snap_auto: false,
            snap_cancel: None,
            snap_again: false,
            req,
        })
    }

    pub fn set_host(&mut self, host: Option<Arc<dyn WarpRefineHost>>) {
        self.host = host;
    }

    pub fn has_host(&self) -> bool {
        self.host.is_some()
    }

    pub fn set_frame_switch(&mut self, on: bool) {
        self.frame_switch = on;
    }

    pub fn set_locked(&mut self, reason: Option<String>) {
        if reason.is_some() && self.locked.is_none() {
            self.cancel_pending();
            self.cancel_snap();
            self.tool = Tool::Crosshair;
        }
        self.locked = reason;
    }

    pub fn locked(&self) -> Option<&str> {
        self.locked.as_deref()
    }

    pub fn can_switch_frame(&self) -> bool {
        self.frame_switch
            && self.locked.is_none()
            && self.host.is_some()
            && self.job.is_none()
            && !self.worker.busy()
            && self.queued.is_empty()
    }

    pub fn request_frame_switch(&mut self, to: RefineFrame) -> bool {
        if to == self.frame || !self.can_switch_frame() {
            return false;
        }
        self.cancel_pending();
        self.out.switch_frame = Some((to, self.editor.record().clone()));
        true
    }

    pub fn mark_unsaved(&mut self) {
        self.editor.mark_unsaved();
    }

    pub fn tool(&self) -> Tool {
        self.tool
    }

    pub fn set_tool(&mut self, tool: Tool) {
        if tool != self.tool {
            self.cancel_pending();
            self.tool = tool;
        }
    }

    pub fn set_draw_mode(&mut self, mode: DrawMode) {
        if mode != self.draw_mode {
            self.cancel_pending();
            self.draw_mode = mode;
        }
    }

    pub fn set_ring(&mut self, mode: RingMode, amount_pct: f64) {
        self.ring_mode = mode;
        self.ring_amount_pct = amount_pct.clamp(RING_AMOUNT_RANGE_PCT.0, RING_AMOUNT_RANGE_PCT.1);
    }

    pub fn set_auto_update(&mut self, on: bool) {
        self.auto_update = on;
        if on && self.stale() {
            self.start_fit();
        }
    }

    pub fn set_modifiable(&mut self, on: bool) {
        self.modifiable = on;
    }

    pub fn is_dirty(&self) -> bool {
        self.editor.dirty()
    }

    pub fn stale(&self) -> bool {
        self.fitted_rev != Some(self.editor.rev())
    }

    pub fn is_busy(&self) -> bool {
        self.worker.busy() || self.job.is_some() || !self.queued.is_empty()
    }

    pub fn request(&self) -> &WarpRefineRequest {
        &self.req
    }

    pub fn frame(&self) -> RefineFrame {
        self.frame
    }

    pub fn record(&self) -> &RecordEdit {
        self.editor.record()
    }

    pub fn radius_mm(&self) -> f64 {
        self.radius_mm
    }

    pub fn crosshair(&self) -> [f64; 3] {
        self.cross
    }

    pub fn fit_summary(&self) -> Option<FitSummary> {
        self.fit
    }

    pub fn frame_time_ms(&self) -> Option<(f64, u32)> {
        self.frame_ms.map(|ms| (ms, self.frame_factor))
    }

    pub fn shown_point(&self, fixed_ras: [f64; 3]) -> [f64; 3] {
        self.mapping.map_ras(fixed_ras, false)
    }

    pub fn automatic_point(&self, fixed_ras: [f64; 3]) -> [f64; 3] {
        self.mapping.map_ras(fixed_ras, true)
    }

    pub fn correction_at(&self, fixed_ras: [f64; 3]) -> [f64; 3] {
        let y = flip_xy(fixed_ras);
        flip_xy(
            self.mapping
                .correction
                .as_ref()
                .map_or([0.0; 3], |u| u.cubic(y)),
        )
    }

    pub fn is_settled(&self) -> bool {
        !self.worker.busy()
            && self.job.is_none()
            && self.queued.is_empty()
            && self.atlas.loading.is_none()
            && self.subjects.iter().all(|s| s.loading.is_none())
            && self.templates.iter().all(|s| s.loading.is_none())
            && self.frame_factor == 1
            && self.frame_ms.is_some()
    }

    pub fn set_record(&mut self, record: RecordEdit) -> VizResult<()> {
        if record.frame != self.frame {
            return Err(VizError::Refine(
                "the refinement record is in the other frame".into(),
            ));
        }
        record_landmarks(&record)?;
        self.cancel_pending();
        self.queued.clear();
        if self.editor.replace(record) {
            self.after_edit();
        }
        Ok(())
    }

    pub fn set_template_opacity(&mut self, opacity: f32) {
        self.tmpl_opacity = opacity.clamp(0.0, 1.0);
        if self.tmpl_opacity > 0.0 {
            self.tmpl_last = self.tmpl_opacity;
        }
    }

    pub fn template_opacity(&self) -> f32 {
        self.tmpl_opacity
    }

    pub fn set_crosshair(&mut self, ras: [f64; 3]) {
        self.cross = ras;
        self.fit_pending = [true; 3];
    }

    fn after_edit(&mut self) {
        if let Some(s) = self.selected {
            if s >= self.editor.record().corrections.len() {
                self.selected = None;
            }
        }
        if self.auto_update {
            self.start_fit();
        }
    }

    pub fn calculate(&mut self) {
        self.start_fit();
    }

    fn start_fit(&mut self) {
        let record = self.editor.record().clone();
        let rev = self.editor.rev();
        let spacing = record.field_spacing_mm;
        let igrid = if (self.igrid.spacing()[0] - spacing).abs() < 1e-9 {
            self.igrid
        } else {
            match interaction_grid(&self.field_grid, spacing) {
                Ok(g) => g,
                Err(e) => {
                    self.fit_error = Some(format!("the interaction grid: {e}"));
                    return;
                }
            }
        };
        if igrid != self.igrid {
            self.cancel_pending();
            self.smudge_spare = None;
        }
        self.igrid = igrid;
        self.fitted_rev = Some(rev);
        self.worker.submit(record, igrid);
    }

    fn poll_jobs(&mut self, ctx: &egui::Context, now_s: f64) {
        match self.worker.poll() {
            Ok(Some(res)) => match res.field {
                Ok(field) => {
                    self.mapping.correction = field;
                    self.map_rev += 1;
                    self.fit = Some(res.summary);
                    self.fit_error = None;
                    self.sched.note_change(now_s);
                }
                Err(e) => self.fit_error = Some(e.to_string()),
            },
            Ok(None) => {}
            Err(()) => self.fit_error = Some("the correction could not be computed".into()),
        }
        self.commit_queued();
        self.poll_host();
        for slot in self.subjects.iter_mut().chain(self.templates.iter_mut()) {
            slot.poll();
        }
        self.atlas.poll();
        let busy = self.worker.busy()
            || self.job.is_some()
            || !self.queued.is_empty()
            || self.atlas.loading.is_some()
            || self
                .subjects
                .iter()
                .chain(self.templates.iter())
                .any(|s| s.loading.is_some());
        if busy {
            ctx.request_repaint_after(Duration::from_millis(POLL_MS));
        }
    }

    fn cancel_pending(&mut self) {
        if matches!(self.pending, Pending::Smudge { .. }) {
            self.drop_temporary();
        }
        self.pending = Pending::Idle;
        self.drag_plane = None;
    }

    fn drop_temporary(&mut self) {
        if let Some(mut w) = self.mapping.temporary.take() {
            w.clear();
            self.smudge_spare = Some(w);
            self.map_rev += 1;
        }
    }

    fn queue(&mut self, new: NewCorrection) {
        self.queued.push_back((new, self.radius_mm));
        self.commit_queued();
    }

    fn commit_queued(&mut self) {
        while !self.worker.busy() {
            let Some((new, radius)) = self.queued.pop_front() else {
                return;
            };
            let igrid = self.igrid;
            let cx = CommitContext {
                radius_mm: radius,
                current: self.mapping.correction.as_ref(),
                modifiable: self.modifiable.then_some(&igrid),
            };
            match prepare(self.editor.record(), new, &cx) {
                Ok(next) => {
                    let name = next.corrections.last().map(|c| c.name.clone());
                    if self.editor.replace(next) {
                        self.tool_note = name.map(|n| format!("Added {n}."));
                        self.after_edit();
                        self.auto_snap();
                    }
                }
                Err(e) => self.tool_note = Some(e.to_string()),
            }
        }
    }

    pub fn undo(&mut self) -> bool {
        if self.locked.is_some() {
            return false;
        }
        self.cancel_pending();
        if self.queued.pop_back().is_some() {
            return true;
        }
        let done = self.editor.undo();
        if done {
            self.after_edit();
        }
        done
    }

    pub fn redo(&mut self) -> bool {
        if self.locked.is_some() {
            return false;
        }
        self.cancel_pending();
        let done = self.editor.redo();
        if done {
            self.after_edit();
        }
        done
    }

    pub fn can_undo(&self) -> bool {
        !self.queued.is_empty() || self.editor.can_undo()
    }

    pub fn is_saving(&self) -> bool {
        self.job.is_some()
    }

    pub fn can_redo(&self) -> bool {
        self.editor.can_redo()
    }

    pub fn select(&mut self, idx: Option<usize>) {
        self.selected = idx.filter(|i| *i < self.editor.record().corrections.len());
        if let Some(c) = self
            .selected
            .and_then(|i| self.editor.record().corrections.get(i))
        {
            if let Some(m) = centroid(&c.target) {
                self.set_crosshair(m);
            }
        }
    }

    pub fn selected(&self) -> Option<usize> {
        self.selected
    }

    fn edited(&mut self, changed: bool) {
        if changed {
            self.after_edit();
        }
    }

    pub fn request_save(&mut self, approve: bool) {
        if self.locked.is_some() || self.job.is_some() || (!approve && !self.editor.dirty()) {
            return;
        }
        self.cancel_pending();
        let record = self.editor.record().clone();
        if self.host.is_some() {
            self.spawn_job(HostJob::Check(record, approve), "Checking the corrections…");
        } else {
            self.out.save = Some(record);
            self.out.approve = approve;
            self.editor.mark_saved();
        }
    }

    pub fn confirm_fold(&mut self, save: bool) {
        if self.locked.is_some() {
            self.fold_ask = None;
            return;
        }
        if let Some((_, record, approve)) = self.fold_ask.take() {
            if save {
                self.spawn_job(HostJob::Save(record, approve), "Saving the corrections…");
            }
        }
    }

    pub fn fold_pending(&self) -> Option<FoldWarning> {
        self.fold_ask.as_ref().map(|f| f.0)
    }

    pub fn request_revert(&mut self) {
        if self.job.is_none() && self.locked.is_none() {
            self.revert_ask = true;
        }
    }

    pub fn confirm_revert(&mut self, revert: bool) {
        if !std::mem::take(&mut self.revert_ask) || !revert || self.locked.is_some() {
            return;
        }
        if self.host.is_some() {
            self.spawn_job(HostJob::Revert, "Restoring the automatic normalization…");
        } else {
            self.out.revert = true;
        }
    }

    pub fn discard(&mut self) {
        self.cancel_pending();
        self.queued.clear();
        let changed = self.editor.discard();
        self.edited(changed);
        self.out.cancelled = true;
    }

    pub fn host_note(&self) -> Option<&str> {
        self.host_note.as_deref()
    }

    pub fn host_error(&self) -> Option<&str> {
        self.host_error.as_ref().map(|e| e.1.as_str())
    }

    pub fn snap_mode(&self) -> SnapMode {
        self.snap_mode
    }

    pub fn set_snap_mode(&mut self, mode: SnapMode) {
        self.snap_mode = mode;
    }

    pub fn snap_auto(&self) -> bool {
        self.snap_auto
    }

    pub fn set_snap_auto(&mut self, on: bool) {
        self.snap_auto = on;
    }

    pub fn is_snapping(&self) -> bool {
        self.snap_cancel.is_some()
    }

    fn snap_images(&self) -> Option<(PathBuf, PathBuf)> {
        let subject = &self.subjects.get(self.subj_sel)?.choice;
        let choices: Vec<ImageChoice> = self.templates.iter().map(|s| s.choice.clone()).collect();
        let template = choices.get(template_for(&subject.key, &choices))?;
        Some((subject.path.clone(), template.path.clone()))
    }

    pub fn snap_blocked(&self) -> Option<String> {
        if let Some(why) = &self.locked {
            return Some(why.clone());
        }
        let why = if self.host.is_none() {
            "Snap needs the application."
        } else if self.job.is_some() {
            "Wait until the current check, save or Snap has finished."
        } else if self
            .editor
            .record()
            .corrections
            .iter()
            .all(|c| !c.include || c.target.is_empty())
        {
            "Add or include a correction first."
        } else if self.snap_images().is_none() {
            "Snap needs a subject image and a template image."
        } else {
            return None;
        };
        Some(why.to_owned())
    }

    pub fn request_snap(&mut self) -> bool {
        if self.snap_blocked().is_some() {
            return false;
        }
        let Some((subject_image, template_image)) = self.snap_images() else {
            return false;
        };
        self.cancel_pending();
        let cancel = Arc::new(AtomicBool::new(false));
        self.snap_cancel = Some(cancel.clone());
        self.snap_again = false;
        let request = SnapRequest {
            record: self.editor.record().clone(),
            mode: self.snap_mode,
            subject_image,
            template_image,
        };
        self.spawn_job(HostJob::Snap(request, cancel), "Snapping…");
        true
    }

    pub fn cancel_snap(&mut self) {
        self.snap_again = false;
        if let Some(c) = &self.snap_cancel {
            c.store(true, Ordering::Relaxed);
        }
    }

    fn auto_snap(&mut self) {
        if !self.snap_auto || self.locked.is_some() || self.host.is_none() {
            return;
        }
        if self.job.is_some() {
            self.snap_again = true;
        } else {
            self.request_snap();
        }
    }

    fn snapped(&mut self, sent: &RecordEdit, mode: SnapMode, answer: SnapAnswer) {
        if self.locked.is_some() {
            self.host_note =
                Some("Snap ended while the view was locked; the targets are unchanged.".into());
            return;
        }
        let (next, applied) = apply_snap(self.editor.record(), sent, mode, &answer.moved);
        if applied < answer.moved.len() {
            self.host_note = Some(
                "The corrections changed while Snap ran, so its result was dropped and the targets are unchanged; run Snap again."
                    .into(),
            );
            return;
        }
        if applied > 0 && self.editor.replace(next) {
            self.after_edit();
        }
        self.host_note = Some(answer.message);
    }

    fn spawn_job(&mut self, job: HostJob, label: &'static str) {
        let Some(host) = self.host.clone() else {
            return;
        };
        self.job_title = match job {
            HostJob::Check(..) => "The corrections could not be checked",
            HostJob::Save(..) => "The corrections could not be saved",
            HostJob::Revert => "The automatic normalization could not be restored",
            HostJob::Snap(..) => "Snap failed; the targets are unchanged",
        };
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let _ = tx.send(run_host_job(host.as_ref(), job));
        });
        self.job = Some(rx);
        self.job_label = label;
        self.host_error = None;
    }

    fn poll_host(&mut self) {
        let Some(rx) = &self.job else {
            return;
        };
        let done = match rx.try_recv() {
            Ok(d) => d,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => {
                self.snap_again = false;
                HostDone::Failed(self.job_title, "the work stopped unexpectedly".into())
            }
        };
        self.job = None;
        let cancel_pressed = self
            .snap_cancel
            .take()
            .is_some_and(|c| c.load(Ordering::Relaxed));
        match done {
            HostDone::Checked(record, approve, Some(fold)) => {
                self.fold_ask = Some((fold, record, approve));
            }
            HostDone::Checked(record, approve, None) => {
                self.spawn_job(HostJob::Save(record, approve), "Saving the corrections…");
            }
            HostDone::Saved(record, approved, msg) => {
                self.editor.mark_saved_as(&record);
                self.host_note = Some(msg);
                self.out.applied = Some(HostApplied::Saved {
                    corrections: record.corrections.iter().filter(|c| c.include).count(),
                    frame: record.frame,
                    approved,
                });
            }
            HostDone::Reverted(msg) => {
                self.out.applied = Some(HostApplied::Reverted);
                self.editor.mark_unsaved();
                self.host_note = Some(format!(
                    "{msg} The view still shows the corrections; Save applies them again."
                ));
            }
            HostDone::Snapped(sent, mode, result, cancelled) => {
                let cancelled = cancelled || cancel_pressed;
                if cancelled {
                    self.snap_again = false;
                }
                match result {
                    _ if cancelled => {
                        self.host_note =
                            Some("Snap was cancelled; the targets are unchanged.".into());
                    }
                    Ok(answer) => self.snapped(&sent, mode, answer),
                    Err(e) => self.host_error = Some(("Snap failed; the targets are unchanged", e)),
                }
            }
            HostDone::Failed(title, msg) => self.host_error = Some((title, msg)),
        }
        if self.snap_again && self.job.is_none() {
            self.snap_again = false;
            self.auto_snap();
        }
    }

    fn world_at(&self, plane: RefinePlane, geo: PaneGeo, p: egui::Pos2) -> P3 {
        let (u, v) = geo.uv_of(p);
        self.fixed
            .world_for_plane_uv(plane, u, v, self.slice_of(plane) as f64)
    }

    fn screen_of(&self, plane: RefinePlane, geo: PaneGeo, w: P3) -> egui::Pos2 {
        let (u, v, _) = self
            .fixed
            .plane_uv_for_world(plane, w, self.slice_of(plane));
        geo.screen_pos(u, v)
    }

    fn near_slice(&self, plane: RefinePlane, w: P3) -> bool {
        let ta = plane.axes().2;
        (self.fixed.world_to_voxel(w)[ta] - self.slice_of(plane) as f64).abs() <= NEAR_SLICE_VOXELS
    }

    fn tool_input(
        &mut self,
        ctx: &egui::Context,
        resp: &egui::Response,
        plane: RefinePlane,
        geo: PaneGeo,
        now_s: f64,
    ) {
        let (pressed, released, down, secondary, mods, moves, origin, latest) = ctx.input(|i| {
            let moves: Vec<egui::Pos2> = i
                .events
                .iter()
                .filter_map(|e| match e {
                    egui::Event::PointerMoved(p) => Some(*p),
                    _ => None,
                })
                .collect();
            (
                i.pointer.primary_pressed(),
                i.pointer.primary_released(),
                i.pointer.primary_down(),
                i.pointer.secondary_pressed(),
                i.modifiers,
                moves,
                i.pointer.press_origin(),
                i.pointer.latest_pos(),
            )
        });
        let mine = self.drag_plane == Some(plane);
        if secondary && !self.pending.is_idle() && (resp.hovered() || mine) {
            self.cancel_pending();
            return;
        }
        let plain = !mods.shift && !mods.alt && !mods.ctrl && !mods.command;
        if pressed && plain && resp.hovered() && self.drag_plane.is_none() {
            if let Some(p) = origin.or(latest) {
                self.drag_plane = Some(plane);
                let w = self.world_at(plane, geo, p);
                self.tool_press(w);
            }
        }
        if self.drag_plane == Some(plane) {
            if down || released {
                for p in &moves {
                    let w = self.world_at(plane, geo, *p);
                    self.tool_drag(w, now_s);
                    if self.drag_plane.is_none() {
                        return;
                    }
                }
            }
            if released {
                self.drag_plane = None;
                if let Some(p) = latest {
                    let w = self.world_at(plane, geo, p);
                    self.tool_release(plane, geo, p, w);
                }
            }
        } else if resp.hovered() {
            if let Some(p) = latest {
                let w = self.world_at(plane, geo, p);
                if let Pending::PointSource { preview, .. } = &mut self.pending {
                    *preview = Some(w);
                }
            }
        }
    }

    fn tool_press(&mut self, w: P3) {
        match self.tool {
            Tool::Smudge => {
                let igrid = self.igrid;
                let field = match self.smudge_spare.take() {
                    Some(f) if *f.grid() == igrid => f,
                    _ => GridField::zeros(igrid),
                };
                self.mapping.temporary = Some(field);
                self.pending = Pending::Smudge {
                    path: vec![w],
                    prev: w,
                };
                self.tool_note = None;
            }
            Tool::Draw => {
                let first = match std::mem::replace(&mut self.pending, Pending::Idle) {
                    Pending::DrawWaiting { first } => Some(first),
                    _ => None,
                };
                self.pending = Pending::Draw {
                    line: vec![w],
                    first,
                };
            }
            Tool::ShrinkExpand => self.pending = Pending::Ring { centre: w },
            Tool::Crosshair | Tool::PointToPoint | Tool::FixedPoint => {}
        }
    }

    fn tool_drag(&mut self, w: P3, now_s: f64) {
        let radius = self.radius_mm;
        match &mut self.pending {
            Pending::Smudge { path, prev } => {
                let Some(field) = self.mapping.temporary.as_mut() else {
                    return;
                };
                if smudge_step(field, *prev, w, radius) {
                    path.push(w);
                    *prev = w;
                    self.map_rev += 1;
                    self.sched.note_change(now_s);
                } else {
                    self.cancel_pending();
                    self.tool_note = Some(
                        "The smudge reached the edge of the correction grid and was cancelled."
                            .into(),
                    );
                }
            }
            Pending::Draw { line, .. } => draw_add(line, w),
            Pending::Ring { centre } => *centre = w,
            _ => {}
        }
    }

    fn pane_axes(&self, plane: RefinePlane, geo: PaneGeo, p: egui::Pos2) -> (P3, P3) {
        let o = self.world_at(plane, geo, p);
        let r = self.world_at(plane, geo, p + egui::vec2(1.0, 0.0));
        let u = self.world_at(plane, geo, p - egui::vec2(0.0, 1.0));
        (
            [r[0] - o[0], r[1] - o[1], r[2] - o[2]],
            [u[0] - o[0], u[1] - o[1], u[2] - o[2]],
        )
    }

    fn tool_release(&mut self, plane: RefinePlane, geo: PaneGeo, p: egui::Pos2, w: P3) {
        let pending = std::mem::replace(&mut self.pending, Pending::Idle);
        match (self.tool, pending) {
            (Tool::Smudge, Pending::Smudge { path, .. }) => {
                let source = resample_curve(&path, SAMPLE_STEP_MM);
                let target = match &self.mapping.temporary {
                    Some(f) => source.iter().map(|s| invert_point(f, *s)).collect(),
                    None => source.clone(),
                };
                self.drop_temporary();
                self.queue(NewCorrection {
                    kind: "smudge",
                    name: CorrectionName::Numbered("smudge"),
                    source,
                    target,
                    undo_current: true,
                });
            }
            (Tool::Draw, Pending::Draw { line, first }) => self.finish_draw(plane, line, first),
            (Tool::PointToPoint, Pending::PointSource { source, .. }) => {
                self.queue(NewCorrection {
                    kind: "point",
                    name: CorrectionName::Numbered("point"),
                    source: vec![source],
                    target: vec![w],
                    undo_current: true,
                });
            }
            (Tool::PointToPoint, _) => {
                self.pending = Pending::PointSource {
                    source: w,
                    preview: None,
                };
            }
            (Tool::ShrinkExpand, Pending::Ring { .. }) => {
                let (right, up) = self.pane_axes(plane, geo, p);
                let (source, target) = ring(
                    w,
                    right,
                    up,
                    self.radius_mm,
                    self.ring_mode,
                    self.ring_amount_pct,
                );
                let base = match self.ring_mode {
                    RingMode::Shrink => "Shrink",
                    RingMode::Expand => "Expand",
                };
                self.queue(NewCorrection {
                    kind: self.ring_mode.kind(),
                    name: CorrectionName::Numbered(base),
                    source,
                    target,
                    undo_current: true,
                });
            }
            (Tool::FixedPoint, _) => {
                self.queue(NewCorrection {
                    kind: "fixed",
                    name: CorrectionName::Numbered("fixed point"),
                    source: vec![w],
                    target: vec![w],
                    undo_current: false,
                });
            }
            (_, other) => self.pending = other,
        }
    }

    fn finish_draw(&mut self, plane: RefinePlane, line: Vec<P3>, first: Option<Vec<P3>>) {
        let line = resample_curve(&line, SAMPLE_STEP_MM);
        if line.len() < 2 {
            self.tool_note = Some("The line is too short; draw at least 1 mm.".into());
            if let Some(first) = first {
                self.pending = Pending::DrawWaiting { first };
            }
            return;
        }
        match self.draw_mode {
            DrawMode::ToFollowingLine => match first {
                Some(first) => {
                    let target = resample_count(&curve_points(&line), first.len());
                    self.queue(NewCorrection {
                        kind: "draw",
                        name: CorrectionName::Numbered("drawing"),
                        source: first,
                        target,
                        undo_current: true,
                    });
                }
                None => {
                    self.pending = Pending::DrawWaiting { first: line };
                    self.tool_note = Some("Now draw the line it belongs on.".into());
                }
            },
            DrawMode::ToNearest | DrawMode::FromNearest => {
                let (grid, contours) = self.structure_contours_at(plane);
                let Some(snap) = snap_to_structure(&line, &grid, &contours) else {
                    self.tool_note = Some(
                        "No shown atlas structure is cut by this slice; nothing was stored.".into(),
                    );
                    return;
                };
                let structure = self
                    .atlas
                    .loaded
                    .as_ref()
                    .and_then(|l| l.names.get(snap.structure).cloned())
                    .unwrap_or_else(|| format!("structure {}", snap.structure));
                let set = self
                    .atlas
                    .sets
                    .get(self.atlas.sel)
                    .map_or_else(|| "atlas".to_owned(), |s| s.name.clone());
                let (source, target) = match self.draw_mode {
                    DrawMode::FromNearest => (snap.points, line),
                    _ => (line, snap.points),
                };
                self.queue(NewCorrection {
                    kind: "draw",
                    name: CorrectionName::Plain(format!("{set}_{structure}")),
                    source,
                    target,
                    undo_current: true,
                });
            }
        }
    }

    fn structure_contours_at(&self, plane: RefinePlane) -> (PaneGrid, Vec<(usize, Vec<Segment>)>) {
        let grid = PaneGrid::new(&self.fixed, plane, self.slice_of(plane), self.step_full);
        let mut out = Vec::new();
        if !self.show_outlines {
            return (grid, out);
        }
        let mut pts = Vec::new();
        match self.frame {
            RefineFrame::Template => fixed_points(&grid, &mut pts),
            RefineFrame::Native => mapped_points(&grid, &self.mapping, false, &mut pts),
        }
        let bounds = points_bounds(&pts);
        let mut scratch = Vec::new();
        let mut segs = Vec::new();
        for (id, mask) in &self.atlas.shown {
            structure_contours(
                mask,
                &pts,
                grid.nu,
                grid.nv,
                &bounds,
                &mut scratch,
                &mut segs,
            );
            if !segs.is_empty() {
                out.push((*id, segs.clone()));
            }
        }
        (grid, out)
    }

    fn slice_of(&self, plane: RefinePlane) -> usize {
        let ijk = self.fixed.world_to_voxel(self.cross);
        self.fixed.clamp_index(ijk)[plane.axes().2]
    }

    fn reset_view(&mut self) {
        self.fit_pending = [false; 3];
        self.zoom = [1.0; 3];
        self.pan = [egui::Vec2::ZERO; 3];
    }

    fn step_radius(&mut self, factor: f64) {
        self.radius_mm = (self.radius_mm * factor).clamp(TOOL_RADIUS_MIN_MM, RADIUS_MAX_MM);
    }

    pub(crate) fn handle_keys(&mut self, ctx: &egui::Context) {
        if ctx.text_edit_focused() {
            self.hold_outlines = false;
            self.hold_subject = false;
            self.hold_automatic = false;
            return;
        }
        let mut layout = None;
        let mut reset = false;
        let mut radius = 1.0;
        let pending = !self.pending.is_idle();
        let (mut undo, mut redo, mut save, mut cancel) = (false, false, false, false);
        ctx.input_mut(|i| {
            undo = take_key(i, egui::Key::Z, false, false, true);
            redo = take_key(i, egui::Key::Y, false, false, true)
                || take_key(i, egui::Key::Z, false, true, true);
            save = take_key(i, egui::Key::Enter, false, false, true);
            cancel = pending && take_key(i, egui::Key::Escape, false, false, false);
            for (key, plane) in [
                (egui::Key::Num1, RefinePlane::Axial),
                (egui::Key::Num2, RefinePlane::Coronal),
                (egui::Key::Num3, RefinePlane::Sagittal),
            ] {
                if consume_plain_key(i, key) {
                    layout = Some(Layout::Single(plane));
                }
            }
            if consume_plain_key(i, egui::Key::Num0) {
                layout = Some(Layout::Triple);
            }
            if consume_plain_key(i, egui::Key::R) {
                reset = true;
            }
            i.events.retain(|ev| {
                let step = match ev {
                    egui::Event::Key {
                        key: egui::Key::Plus | egui::Key::Equals,
                        pressed: true,
                        modifiers,
                        ..
                    } if !modifiers.ctrl && !modifiers.alt && !modifiers.command => RADIUS_STEP_UP,
                    egui::Event::Key {
                        key: egui::Key::Minus,
                        pressed: true,
                        modifiers,
                        ..
                    } if !modifiers.ctrl && !modifiers.alt && !modifiers.command => {
                        RADIUS_STEP_DOWN
                    }
                    _ => return true,
                };
                radius *= step;
                false
            });
        });
        if cancel {
            self.cancel_pending();
        }
        if undo {
            self.undo();
        }
        if redo {
            self.redo();
        }
        if save {
            self.request_save(false);
        }
        if let Some(l) = layout {
            if l != self.layout {
                self.cancel_pending();
            }
            self.layout = l;
        }
        if reset {
            self.reset_view();
        }
        if radius != 1.0 {
            self.step_radius(radius);
        }
        let over = self.hover.is_some();
        let (s, t, o) = ctx.input(|i| {
            (
                i.key_down(egui::Key::S),
                i.key_down(egui::Key::T),
                i.key_down(egui::Key::O),
            )
        });
        self.hold_outlines = over && s;
        self.hold_subject = over && t;
        self.hold_automatic = over && o;
    }

    fn plane_rects(&self, rect: egui::Rect) -> ([(RefinePlane, egui::Rect); 3], usize) {
        match self.layout {
            Layout::Single(p) => ([(p, rect); 3], 1),
            Layout::Triple => {
                let gap = PANE_GAP_EM * self.em;
                let half_w = (rect.width() - gap) * 0.5;
                let half_h = (rect.height() - gap) * 0.5;
                let left = egui::Rect::from_min_size(rect.min, egui::vec2(half_w, rect.height()));
                let right_x = rect.min.x + half_w + gap;
                let top = egui::Rect::from_min_size(
                    egui::pos2(right_x, rect.min.y),
                    egui::vec2(half_w, half_h),
                );
                let bottom = egui::Rect::from_min_size(
                    egui::pos2(right_x, rect.min.y + half_h + gap),
                    egui::vec2(half_w, half_h),
                );
                (
                    [
                        (RefinePlane::Axial, left),
                        (RefinePlane::Coronal, top),
                        (RefinePlane::Sagittal, bottom),
                    ],
                    3,
                )
            }
        }
    }

    fn central(&mut self, ui: &mut egui::Ui, now_s: f64) {
        let rect = ui.available_rect_before_wrap();
        ui.allocate_rect(rect, egui::Sense::hover());
        self.atlas.refresh_shown();
        let (rects, count) = self.plane_rects(rect);
        let panes = &rects[..count];
        let full_samples: usize = panes
            .iter()
            .map(|(p, _)| PaneGrid::new(&self.fixed, *p, self.slice_of(*p), self.step_full).len())
            .sum();
        let factor = self.sched.factor(now_s, full_samples);
        let step = self.step_full * f64::from(factor);
        let mut hover = None;
        let mut work_s = 0.0;
        let mut mapped_samples = 0usize;
        let mut mapped_s = 0.0;
        for &(plane, r) in panes {
            let (up, hovered) = self.pane(ui, r, plane, step, now_s);
            work_s += up.seconds;
            if up.mapped {
                mapped_samples += up.samples;
                mapped_s += up.seconds;
            }
            if hovered {
                hover = Some(plane);
            }
        }
        self.hover = hover;
        if mapped_samples > 0 {
            self.sched.record(mapped_samples, mapped_s);
            let ms = work_s * 1000.0;
            self.frame_ms = Some(ms);
            if factor == 1 {
                self.last_full_ms = Some(ms);
            } else {
                self.last_preview_ms = Some(ms);
            }
        }
        self.frame_factor = factor;
        if let Some(wait) = self.sched.settles_in(now_s) {
            ui.ctx()
                .request_repaint_after(Duration::from_secs_f64(wait + 0.01));
        }
    }

    fn outline_masks(&self) -> &[(usize, Arc<AtlasMask>)] {
        if self.show_outlines && !self.hold_outlines {
            &self.atlas.shown
        } else {
            &[]
        }
    }

    fn pane_inputs<'a>(&'a self, atlas: &'a [(usize, Arc<AtlasMask>)]) -> PaneInputs<'a> {
        let subject = self.subjects.get(self.subj_sel).and_then(|s| {
            s.image.as_ref().map(|img| LayerRef {
                vol: &img.vol,
                id: s.id,
                window: s.window.unwrap_or(img.window),
            })
        });
        let template = self.templates.get(self.tmpl_sel).and_then(|s| {
            s.image.as_ref().map(|img| {
                (
                    LayerRef {
                        vol: &img.vol,
                        id: s.id,
                        window: s.window.unwrap_or(img.window),
                    },
                    self.tmpl_opacity,
                )
            })
        });
        PaneInputs {
            fixed_space: match self.frame {
                RefineFrame::Template => LayerSpace::Template,
                RefineFrame::Native => LayerSpace::Native,
            },
            mapping: &self.mapping,
            map_rev: self.map_rev,
            automatic: self.hold_automatic,
            subject,
            template,
            atlas,
            atlas_rev: self.atlas.rev * 2 + u64::from(self.show_outlines && !self.hold_outlines),
            hide_subject: self.hold_subject,
        }
    }

    fn render_pane(&mut self, plane: RefinePlane, grid: PaneGrid) -> PaneUpdate {
        let pi = plane.index();
        let mut panes = std::mem::take(&mut self.panes);
        let up = {
            let atlas = self.outline_masks();
            let inputs = self.pane_inputs(atlas);
            panes[pi].update(grid, &inputs)
        };
        self.panes = panes;
        up
    }

    fn upload(&mut self, ctx: &egui::Context, plane: RefinePlane) {
        let pi = plane.index();
        let pane = &self.panes[pi];
        let Some(grid) = pane.grid() else {
            return;
        };
        if self.tex[pi].is_some() && self.tex_ver[pi] == pane.image_version() {
            return;
        }
        let image = egui::ColorImage::from_rgba_unmultiplied([grid.nu, grid.nv], pane.rgba());
        match &mut self.tex[pi] {
            Some(handle) => handle.set(image, egui::TextureOptions::LINEAR),
            slot => {
                *slot = Some(ctx.load_texture(
                    format!("warp_refine_pane_{pi}"),
                    image,
                    egui::TextureOptions::LINEAR,
                ))
            }
        }
        self.tex_ver[pi] = pane.image_version();
    }

    fn pane(
        &mut self,
        ui: &mut egui::Ui,
        rect: egui::Rect,
        plane: RefinePlane,
        step: f64,
        now_s: f64,
    ) -> (PaneUpdate, bool) {
        let ctx = ui.ctx().clone();
        let pi = plane.index();
        let pal = ui_tokens::palette_for(ui);
        let id = ui.id().with(("warp_refine_pane", pi));
        let resp = ui.interact(rect, id, egui::Sense::click_and_drag());
        let extent = self.fixed.plane_extent_mm(plane);
        let virt = egui::vec2(extent.0 as f32, extent.1 as f32);
        let (ua, va, ta) = plane.axes();
        if self.fit_pending[pi] {
            self.fit_pending[pi] = false;
            let slice = self.slice_of(plane);
            let (cu, cv, _) = self.fixed.plane_uv_for_world(plane, self.cross, slice);
            let (zoom, pan) = fit_zoom_and_pan(rect, virt, extent, (cu, cv), INITIAL_FIT_MM);
            self.zoom[pi] = zoom;
            self.pan[pi] = pan;
        }
        let geo0 = PaneGeo::new(rect, virt, self.zoom[pi], self.pan[pi], extent);
        self.pane_input(&ctx, &resp, rect, plane, geo0, now_s);
        if self.tool != Tool::Crosshair {
            self.tool_input(&ctx, &resp, plane, geo0, now_s);
        }
        let slice = self.slice_of(plane);
        let grid = PaneGrid::new(&self.fixed, plane, slice, step);
        let up = self.render_pane(plane, grid);
        self.upload(&ctx, plane);
        let geo = PaneGeo::new(rect, virt, self.zoom[pi], self.pan[pi], extent);
        self.geos[pi] = Some(geo);
        let painter = ui.painter().with_clip_rect(rect.intersect(ui.clip_rect()));
        painter.rect_filled(rect, 0.0, pal.canvas);
        if let Some(tex) = &self.tex[pi] {
            painter.image(
                tex.id(),
                geo.img,
                SLICE_TEX_UV_FLIPPED_Y,
                egui::Color32::WHITE,
            );
        }
        self.paint_outlines(&painter, plane, geo);
        self.paint_crosshair(&painter, &pal, plane, geo, rect);
        self.paint_marks(&painter, &pal, plane, geo);
        let hovered = resp.hovered();
        if hovered {
            if let Some(p) = resp.hover_pos() {
                self.pointer = Some(p);
                let r = self.radius_mm as f32 * geo.pts_per_mm;
                painter.circle_stroke(
                    p,
                    r,
                    egui::Stroke::new(STROKE_THIN_EM * self.em * 1.5, pal.accent),
                );
            }
        }
        let title = format!(
            "{} ({}) {} / {}",
            plane.label(),
            ["i", "j", "k"][ta],
            slice + 1,
            self.fixed.dims()[ta]
        );
        paint_frame_labels(
            &painter,
            ui,
            &pal,
            self.em,
            rect,
            geo.img,
            title,
            self.fixed.axis_direction(ua),
            Some(self.fixed.axis_direction(va)),
        );
        (up, hovered)
    }

    fn paint_outlines(&self, painter: &egui::Painter, plane: RefinePlane, geo: PaneGeo) {
        if !self.show_outlines || self.hold_outlines {
            return;
        }
        let Some(loaded) = &self.atlas.loaded else {
            return;
        };
        let pane = &self.panes[plane.index()];
        let Some(grid) = pane.grid() else {
            return;
        };
        let width = STROKE_OUTLINE_EM * self.em;
        for (id, segs) in pane.contours() {
            let c = loaded
                .colors
                .get(*id)
                .copied()
                .unwrap_or([1.0, 1.0, 1.0, 1.0]);
            let colour = egui::Color32::from_rgb(
                (c[0].clamp(0.0, 1.0) * 255.0) as u8,
                (c[1].clamp(0.0, 1.0) * 255.0) as u8,
                (c[2].clamp(0.0, 1.0) * 255.0) as u8,
            );
            let stroke = egui::Stroke::new(width, colour);
            for s in segs {
                let (u0, v0) = grid.uv(s[0][0], s[0][1]);
                let (u1, v1) = grid.uv(s[1][0], s[1][1]);
                painter.line_segment([geo.screen_pos(u0, v0), geo.screen_pos(u1, v1)], stroke);
            }
        }
    }

    fn paint_crosshair(
        &self,
        painter: &egui::Painter,
        pal: &Palette,
        plane: RefinePlane,
        geo: PaneGeo,
        rect: egui::Rect,
    ) {
        let slice = self.slice_of(plane);
        let (u, v, _) = self.fixed.plane_uv_for_world(plane, self.cross, slice);
        let c = geo.screen_pos(u, v);
        let stroke = egui::Stroke::new(STROKE_THIN_EM * self.em, pal.accent.gamma_multiply(0.7));
        let gap = 0.6 * self.em;
        painter.line_segment(
            [egui::pos2(rect.min.x, c.y), egui::pos2(c.x - gap, c.y)],
            stroke,
        );
        painter.line_segment(
            [egui::pos2(c.x + gap, c.y), egui::pos2(rect.max.x, c.y)],
            stroke,
        );
        painter.line_segment(
            [egui::pos2(c.x, rect.min.y), egui::pos2(c.x, c.y - gap)],
            stroke,
        );
        painter.line_segment(
            [egui::pos2(c.x, c.y + gap), egui::pos2(c.x, rect.max.y)],
            stroke,
        );
    }

    fn paint_line(
        &self,
        painter: &egui::Painter,
        plane: RefinePlane,
        geo: PaneGeo,
        pts: &[P3],
        stroke: egui::Stroke,
    ) {
        if pts.len() < 2 {
            return;
        }
        let line: Vec<egui::Pos2> = pts.iter().map(|p| self.screen_of(plane, geo, *p)).collect();
        painter.add(egui::Shape::line(line, stroke));
    }

    fn paint_marks(
        &self,
        painter: &egui::Painter,
        pal: &Palette,
        plane: RefinePlane,
        geo: PaneGeo,
    ) {
        let em = self.em;
        let r = MARKER_EM * em;
        let thin = egui::Stroke::new(STROKE_THIN_EM * em * 1.5, pal.accent);
        let src_stroke = egui::Stroke::new(STROKE_THIN_EM * em * 1.5, pal.warn);
        for (ci, c) in self.editor.record().corrections.iter().enumerate() {
            let colour = if c.include {
                pal.accent
            } else {
                pal.text_muted
            };
            if self.show_targets {
                for t in c.target.iter().filter(|t| self.near_slice(plane, **t)) {
                    painter.circle_filled(self.screen_of(plane, geo, *t), r, colour);
                }
            }
            if self.show_sources {
                for s in c.source.iter().filter(|s| self.near_slice(plane, **s)) {
                    painter.circle_stroke(self.screen_of(plane, geo, *s), r, src_stroke);
                }
            }
            if self.selected == Some(ci) {
                let arrow = egui::Stroke::new(STROKE_THIN_EM * em * 2.0, pal.warn);
                for (s, t) in c.source.iter().zip(&c.target) {
                    let a = self.screen_of(plane, geo, *s);
                    let b = self.screen_of(plane, geo, *t);
                    painter.arrow(a, b - a, arrow);
                }
            }
        }
        match &self.pending {
            Pending::Smudge { path, .. } if self.drag_plane == Some(plane) => {
                self.paint_line(painter, plane, geo, path, thin);
            }
            Pending::Draw { line, first } => {
                if self.drag_plane == Some(plane) {
                    self.paint_line(painter, plane, geo, line, thin);
                }
                if let Some(f) = first
                    .as_ref()
                    .filter(|f| f.iter().all(|p| self.near_slice(plane, *p)))
                {
                    self.paint_line(painter, plane, geo, f, src_stroke);
                }
            }
            Pending::DrawWaiting { first } if first.iter().all(|p| self.near_slice(plane, *p)) => {
                self.paint_line(painter, plane, geo, first, src_stroke);
            }
            Pending::PointSource { source, preview } => {
                if self.near_slice(plane, *source) {
                    let a = self.screen_of(plane, geo, *source);
                    painter.circle_stroke(a, r, src_stroke);
                    if let Some(t) = preview.filter(|t| self.near_slice(plane, *t)) {
                        let b = self.screen_of(plane, geo, t);
                        painter.arrow(a, b - a, thin);
                    }
                }
            }
            Pending::Ring { centre } if self.drag_plane == Some(plane) => {
                let c = self.screen_of(plane, geo, *centre);
                let (right, up) = self.pane_axes(plane, geo, c);
                let (source, target) = ring(
                    *centre,
                    right,
                    up,
                    self.radius_mm,
                    self.ring_mode,
                    self.ring_amount_pct,
                );
                for (s, t) in source.iter().zip(&target) {
                    let a = self.screen_of(plane, geo, *s);
                    let b = self.screen_of(plane, geo, *t);
                    painter.arrow(a, b - a, thin);
                }
            }
            _ => {}
        }
    }

    fn set_cross_from_screen(&mut self, plane: RefinePlane, geo: PaneGeo, p: egui::Pos2) {
        let (u, v) = geo.uv_of(p);
        let slice = self.slice_of(plane);
        let u = u.clamp(0.0, 1.0);
        let v = v.clamp(0.0, 1.0);
        let through = self.fixed.world_to_voxel(self.cross)[plane.axes().2];
        let w = self.fixed.world_for_plane_uv(plane, u, v, slice as f64);
        let mut ijk = self.fixed.world_to_voxel(w);
        ijk[plane.axes().2] = through;
        self.cross = self.fixed.voxel_to_world(ijk);
    }

    fn step_slice(&mut self, plane: RefinePlane, steps: i64) {
        let ta = plane.axes().2;
        let mut ijk = self.fixed.world_to_voxel(self.cross);
        let top = (self.fixed.dims()[ta] - 1) as f64;
        ijk[ta] = (ijk[ta].round() + steps as f64).clamp(0.0, top);
        self.cross = self.fixed.voxel_to_world(ijk);
    }

    fn pane_input(
        &mut self,
        ctx: &egui::Context,
        resp: &egui::Response,
        rect: egui::Rect,
        plane: RefinePlane,
        geo: PaneGeo,
        now_s: f64,
    ) {
        let pi = plane.index();
        let modifiers = ctx.input(|i| i.modifiers);
        let plain = !modifiers.shift && !modifiers.alt;
        if modifiers.shift && !modifiers.alt && resp.dragged_by(egui::PointerButton::Primary) {
            let d = resp.drag_delta();
            if let Some(slot) = self.subjects.get_mut(self.subj_sel) {
                if let Some(w) = slot.window.as_mut() {
                    w.center += d.y * w.width * 0.002;
                    w.width = (w.width + d.x * w.width * 0.004).max(1e-3);
                }
            }
        }
        if self.zoom[pi] > 1.01 {
            let mid = resp.dragged_by(egui::PointerButton::Middle);
            let alt_primary = resp.dragged_by(egui::PointerButton::Primary) && modifiers.alt;
            if mid || alt_primary {
                self.pan[pi] += resp.drag_delta() * PAN_DRAG_GAIN;
            }
        }
        if resp.dragged_by(egui::PointerButton::Secondary) {
            adjust_zoom_right_drag(&mut self.zoom[pi], resp.drag_delta().y);
        }
        let primary_plain = plain
            && self.tool == Tool::Crosshair
            && (resp.clicked_by(egui::PointerButton::Primary)
                || resp.dragged_by(egui::PointerButton::Primary));
        if primary_plain {
            if let Some(p) = resp.interact_pointer_pos() {
                self.set_cross_from_screen(plane, geo, p);
                self.sched.note_change(now_s);
            }
        }
        if resp.hovered() {
            let (sc, pinch) = ctx.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
            let pinch_active = (pinch - 1.0).abs() > 1e-4;
            if pinch_active || (modifiers.ctrl && sc != 0.0) {
                if pinch_active {
                    adjust_zoom_pinch(&mut self.zoom[pi], pinch);
                } else {
                    adjust_zoom(&mut self.zoom[pi], sc);
                }
            } else {
                let mut steps: i64 = 0;
                let mut pan = egui::Vec2::ZERO;
                let pan_wheel = modifiers.alt && self.zoom[pi] > 1.01;
                let scroll = &mut self.scroll;
                ctx.input(|i| {
                    for ev in &i.events {
                        let egui::Event::MouseWheel {
                            unit,
                            delta,
                            modifiers: m,
                            ..
                        } = ev
                        else {
                            continue;
                        };
                        if m.ctrl || m.command || m.mac_cmd {
                            continue;
                        }
                        if pan_wheel {
                            pan += wheel_delta_points(*unit, *delta, rect.height());
                        } else {
                            steps += i64::from(scroll.feed(*unit, *delta));
                        }
                    }
                });
                if pan != egui::Vec2::ZERO {
                    self.pan[pi] += pan;
                }
                if steps != 0 {
                    self.step_slice(plane, steps);
                    self.sched.note_change(now_s);
                }
            }
        }
        self.zoom[pi] = self.zoom[pi].clamp(ZOOM_MIN, ZOOM_MAX);
    }

    pub(crate) fn status_text(&self) -> String {
        let mut parts = vec![self.frame.label().to_owned()];
        let (n, l) = self.fit.map_or_else(
            || {
                (
                    self.editor
                        .record()
                        .corrections
                        .iter()
                        .filter(|c| c.include)
                        .count(),
                    self.editor.record().landmark_count(),
                )
            },
            |f| (f.corrections, f.landmarks),
        );
        parts.push(format!(
            "{n} {} · {l} {} shown",
            if n == 1 { "correction" } else { "corrections" },
            if l == 1 { "landmark" } else { "landmarks" },
        ));
        if self.fit_error.is_some() {
            parts.push(
                "the latest change could not be computed; the panes show the previous correction"
                    .into(),
            );
        }
        if self.hold_automatic {
            parts.push("showing the automatic normalization".into());
        }
        if self.stale() && !self.auto_update {
            parts.push("press Calculate to update the panes".into());
        }
        if self.editor.dirty() {
            parts.push("unsaved changes".into());
        }
        parts.join(" · ")
    }

    pub fn timing_text(&self) -> String {
        let mut parts = Vec::new();
        if let Some(f) = self.fit {
            parts.push(format!("last fit {:.0} ms", f.seconds * 1000.0));
        }
        if let Some(ms) = self.last_full_ms {
            parts.push(format!("frame {ms:.0} ms"));
        }
        if let Some(ms) = self.last_preview_ms {
            parts.push(format!("preview frame {ms:.0} ms"));
        }
        if parts.is_empty() {
            "No timings yet.".into()
        } else {
            parts.join(" · ")
        }
    }

    fn error_window(&mut self, ctx: &egui::Context) {
        let mut dismissed = std::mem::take(&mut self.dismissed_errors);
        dismissed.retain(|d| {
            self.fit_error.as_ref() == Some(d)
                || self.atlas.error.as_ref() == Some(d)
                || self.host_error.as_ref().map(|h| &h.1) == Some(d)
                || self
                    .subjects
                    .iter()
                    .chain(self.templates.iter())
                    .any(|s| s.error.as_ref() == Some(d))
        });
        self.dismissed_errors = dismissed;
        let pending = self
            .host_error
            .iter()
            .map(|(t, e)| (*t, e))
            .chain(
                self.fit_error
                    .iter()
                    .map(|e| ("The correction could not be computed", e)),
            )
            .chain(
                self.subjects
                    .get(self.subj_sel)
                    .and_then(|s| s.error.as_ref())
                    .map(|e| ("The subject image could not be loaded", e)),
            )
            .chain(
                self.templates
                    .get(self.tmpl_sel)
                    .and_then(|s| s.error.as_ref())
                    .map(|e| ("The template image could not be loaded", e)),
            )
            .chain(
                self.atlas
                    .error
                    .iter()
                    .map(|e| ("The atlas set could not be loaded", e)),
            )
            .find(|(_, e)| !self.dismissed_errors.contains(e));
        let Some((title, msg)) = pending else {
            return;
        };
        let msg = msg.clone();
        let mut close = false;
        egui::Window::new(title)
            .id(egui::Id::new("warp_refine_error"))
            .collapsible(false)
            .resizable(false)
            .min_width(28.0 * self.em)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .show(ctx, |ui| {
                let pal = ui_tokens::palette_for(ui);
                ui.colored_label(pal.err, &msg);
                ui.horizontal(|ui| {
                    if ui
                        .button("Copy")
                        .on_hover_text("Copy the message to the clipboard.")
                        .clicked()
                    {
                        ctx.copy_text(msg.clone());
                    }
                    if ui.button("Close").clicked() {
                        close = true;
                    }
                });
            });
        if close {
            self.dismissed_errors.push(msg);
        }
    }

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        let pal = ui_tokens::palette_for(ui);
        ui.horizontal_wrapped(|ui| {
            ui.label(self.status_text())
                .on_hover_text(self.timing_text());
            if let Some(j) = self.fit.and_then(|f| f.jacobian_min) {
                let colour = if j <= 0.0 {
                    pal.err
                } else if j < 0.2 {
                    pal.warn
                } else {
                    pal.text_muted
                };
                ui.colored_label(colour, format!("minimum Jacobian {j:.2}"))
                    .on_hover_text("Smallest volume change of the correction on the interaction grid: below 0.2 the image is strongly compressed, at 0 or below it folds.");
            }
            if self.worker.busy() {
                ui.spinner();
                ui.label("Computing the correction…");
            }
            if self.job.is_some() {
                ui.spinner();
                ui.label(self.job_label);
            }
            if let Some(n) = self.tool_note.as_ref().or(self.host_note.as_ref()) {
                ui.label(egui::RichText::new(n).color(pal.text_muted));
            }
            if let Some(e) = &self.fit_error {
                ui.colored_label(pal.err, format!("Correction: {e}"));
            }
        });
    }

    fn image_combo(
        ui: &mut egui::Ui,
        id: &str,
        slots: &[ImageSlot],
        sel: &mut usize,
        hover: &str,
    ) -> bool {
        let before = *sel;
        let text = slots
            .get(*sel)
            .map(|s| s.choice.label.clone())
            .unwrap_or_default();
        egui::ComboBox::from_id_salt(id)
            .selected_text(text)
            .width(ui.available_width())
            .show_ui(ui, |ui| {
                for (i, s) in slots.iter().enumerate() {
                    ui.selectable_value(sel, i, &s.choice.label)
                        .on_hover_text(s.choice.path.display().to_string());
                }
            })
            .response
            .on_hover_text(hover);
        *sel != before
    }

    fn slot_note(ui: &mut egui::Ui, pal: &Palette, slot: Option<&ImageSlot>) {
        let Some(slot) = slot else {
            return;
        };
        if slot.loading.is_some() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(format!("Loading {}…", slot.choice.label));
            });
        }
        if let Some(e) = &slot.error {
            ui.colored_label(pal.err, e);
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let pal = ui_tokens::palette_for(ui);
        ui.horizontal(|ui| {
            ui.label("Frame");
            let hover = match self.frame {
                RefineFrame::Template => "The panes show the template grid; the subject image is pulled through the corrected normalization.",
                RefineFrame::Native => "The panes show the subject's anchor image; the template and the atlas are pulled through the corrected inverse normalization.",
            };
            if self.frame_switch && self.host.is_some() {
                let idle = self.can_switch_frame();
                let mut chosen = self.frame;
                ui.add_enabled_ui(idle, |ui| {
                    egui::ComboBox::from_id_salt("warp_refine_frame")
                        .selected_text(self.frame.label())
                        .show_ui(ui, |ui| {
                            for f in [RefineFrame::Template, RefineFrame::Native] {
                                ui.selectable_value(&mut chosen, f, f.label());
                            }
                        })
                        .response
                        .on_hover_text(hover)
                        .on_disabled_hover_text("Wait until the current fit or save has finished.");
                });
                if chosen != self.frame {
                    self.request_frame_switch(chosen);
                }
            } else {
                ui.label(egui::RichText::new(self.frame.label()).strong())
                    .on_hover_text(hover);
            }
        });
        ui.separator();
        if let Some(why) = self.locked.clone() {
            ui.add(egui::Label::new(egui::RichText::new(why).color(pal.warn)).wrap());
        }
        let unlocked = self.locked.is_none();
        ui.add_enabled_ui(unlocked, |ui| self.tools_ui(ui));
        ui.separator();
        ui.add_enabled_ui(unlocked, |ui| self.corrections_ui(ui, &pal));
        ui.separator();
        self.snap_ui(ui);
        ui.separator();
        ui.label(egui::RichText::new("Subject image").strong());
        let mut sel = self.subj_sel;
        if Self::image_combo(
            ui,
            "warp_refine_subject",
            &self.subjects,
            &mut sel,
            "Image of the subject shown in the panes.",
        ) {
            self.subj_sel = sel;
            if let Some(slot) = self.subjects.get_mut(sel) {
                slot.request(&ctx);
            }
        }
        Self::slot_note(ui, &pal, self.subjects.get(self.subj_sel));
        if ui
            .button("Reset window / level")
            .on_hover_text("Restore the default window and level of the subject image (Shift + left drag changes them).")
            .clicked()
        {
            if let Some(slot) = self.subjects.get_mut(self.subj_sel) {
                slot.window = slot.image.as_ref().map(|i| i.window);
            }
        }
        ui.separator();
        ui.horizontal(|ui| {
            let mut on = self.tmpl_opacity > 0.0;
            if ui
                .add_enabled(
                    !self.templates.is_empty(),
                    egui::Checkbox::new(&mut on, egui::RichText::new("Template").strong()),
                )
                .on_hover_text("Show the template image over the subject image.")
                .changed()
            {
                if on {
                    self.tmpl_opacity = self.tmpl_last.max(0.05);
                } else {
                    self.tmpl_last = self.tmpl_opacity.max(0.05);
                    self.tmpl_opacity = 0.0;
                }
            }
        });
        if !self.templates.is_empty() {
            let mut pct = self.tmpl_opacity * 100.0;
            if ui
                .add(
                    egui::Slider::new(&mut pct, 0.0..=100.0)
                        .suffix(" %")
                        .fixed_decimals(0)
                        .text("Opacity"),
                )
                .on_hover_text("Opacity of the template image over the subject image.")
                .changed()
            {
                self.set_template_opacity(pct / 100.0);
            }
            let mut sel = self.tmpl_sel;
            if Self::image_combo(
                ui,
                "warp_refine_template",
                &self.templates,
                &mut sel,
                "Template image or backdrop shown over the subject image.",
            ) {
                self.tmpl_sel = sel;
            }
            if self.tmpl_opacity > 0.0 {
                if let Some(slot) = self.templates.get_mut(self.tmpl_sel) {
                    slot.request(&ctx);
                }
            }
            Self::slot_note(ui, &pal, self.templates.get(self.tmpl_sel));
        } else {
            ui.label(egui::RichText::new("No template image listed.").weak());
        }
        ui.separator();
        ui.checkbox(
            &mut self.show_outlines,
            egui::RichText::new("Atlas outlines").strong(),
        )
        .on_hover_text(
            "Draw the outlines of the visible atlas structures in each pane (hold S to hide them).",
        );
        if self.atlas.sets.is_empty() {
            ui.label(egui::RichText::new("No atlas set listed.").weak());
        } else {
            let mut sel = self.atlas.sel;
            let text = self.atlas.sets[sel].name.clone();
            egui::ComboBox::from_id_salt("warp_refine_atlas")
                .selected_text(text)
                .width(ui.available_width())
                .show_ui(ui, |ui| {
                    for (i, s) in self.atlas.sets.iter().enumerate() {
                        ui.selectable_value(&mut sel, i, &s.name);
                    }
                })
                .response
                .on_hover_text("Atlas set whose structures are outlined.");
            if sel != self.atlas.sel {
                self.atlas.choose(sel, &ctx);
            }
            if self.atlas.loading.is_some() {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Loading the atlas set…");
                });
            }
            if let Some(e) = &self.atlas.error {
                ui.colored_label(pal.err, e);
            }
            let mut changed = false;
            if let Some(loaded) = &self.atlas.loaded {
                ui.horizontal(|ui| {
                    if ui
                        .button("Show all")
                        .on_hover_text("Outline every structure of the set.")
                        .clicked()
                    {
                        self.atlas.visible.iter_mut().for_each(|v| *v = true);
                        changed = true;
                    }
                    if ui
                        .button("Hide all")
                        .on_hover_text("Outline no structure.")
                        .clicked()
                    {
                        self.atlas.visible.iter_mut().for_each(|v| *v = false);
                        changed = true;
                    }
                    let shown = self.atlas.visible.iter().filter(|v| **v).count();
                    ui.label(
                        egui::RichText::new(format!("{shown}/{} shown", loaded.names.len())).weak(),
                    );
                });
                let row_h = ui.text_style_height(&egui::TextStyle::Body) * 1.4;
                egui::ScrollArea::vertical()
                    .id_salt("warp_refine_structures")
                    .max_height(row_h * 10.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        for (i, name) in loaded.names.iter().enumerate() {
                            let c = loaded.colors[i];
                            ui.horizontal(|ui| {
                                let (r, _) = ui.allocate_exact_size(
                                    egui::vec2(self.em * 0.8, self.em * 0.8),
                                    egui::Sense::hover(),
                                );
                                ui.painter().rect_filled(
                                    r,
                                    2.0,
                                    egui::Color32::from_rgb(
                                        (c[0].clamp(0.0, 1.0) * 255.0) as u8,
                                        (c[1].clamp(0.0, 1.0) * 255.0) as u8,
                                        (c[2].clamp(0.0, 1.0) * 255.0) as u8,
                                    ),
                                );
                                let mut v = self.atlas.visible.get(i).copied().unwrap_or(false);
                                let label = if loaded.masks[i].is_some() {
                                    name.clone()
                                } else {
                                    format!("{name} (empty)")
                                };
                                if ui
                                    .checkbox(&mut v, label)
                                    .on_hover_text("Outline this structure.")
                                    .changed()
                                {
                                    if let Some(slot) = self.atlas.visible.get_mut(i) {
                                        *slot = v;
                                    }
                                    changed = true;
                                }
                            });
                        }
                    });
            }
            if changed {
                self.atlas.rev += 1;
            }
        }
        ui.separator();
        ui.add_enabled_ui(self.locked.is_none(), |ui| self.advanced_ui(ui));
        ui.separator();
        egui::CollapsingHeader::new("Keys and mouse")
            .default_open(false)
            .show(ui, |ui| {
                egui::Grid::new("warp_refine_keys")
                    .num_columns(2)
                    .striped(true)
                    .show(ui, |ui| {
                        for (k, what) in SHORTCUT_ROWS {
                            ui.label(egui::RichText::new(*k).strong());
                            ui.label(*what);
                            ui.end_row();
                        }
                    });
            });
    }

    fn snap_ui(&mut self, ui: &mut egui::Ui) {
        ui.label(egui::RichText::new("Snap").strong());
        let blocked = self.snap_blocked();
        let what = match self.frame {
            RefineFrame::Template => "Register the subject image, as the corrections show it, to the template with a local SyN registration and move the correction targets with it. Undo takes it back.",
            RefineFrame::Native => "Register the template, as the corrections pull it into native space, to the subject image with a local SyN registration and move the correction targets with it. Undo takes it back.",
        };
        ui.horizontal(|ui| {
            if self.is_snapping() {
                ui.spinner();
                if ui
                    .button("Cancel Snap")
                    .on_hover_text("Stop the registration; the targets stay as they are.")
                    .clicked()
                {
                    self.cancel_snap();
                }
            } else if ui
                .add_enabled(blocked.is_none(), egui::Button::new("Snap"))
                .on_hover_text(what)
                .on_disabled_hover_text(blocked.as_deref().unwrap_or(what))
                .clicked()
            {
                self.request_snap();
            }
            let mut mode = self.snap_mode;
            ui.add_enabled_ui(!self.is_snapping(), |ui| {
                egui::ComboBox::from_id_salt("warp_refine_snap_mode")
                    .selected_text(mode.label())
                    .show_ui(ui, |ui| {
                        for m in SnapMode::ALL {
                            ui.selectable_value(&mut mode, m, m.label())
                                .on_hover_text(m.tooltip());
                        }
                    })
                    .response
                    .on_hover_text(self.snap_mode.tooltip());
            });
            self.snap_mode = mode;
        });
        ui.add_enabled_ui(self.locked.is_none(), |ui| {
            ui.checkbox(&mut self.snap_auto, "Auto apply")
                .on_hover_text("Run Snap after every new correction.");
        });
    }

    fn tools_ui(&mut self, ui: &mut egui::Ui) {
        ui.label(egui::RichText::new("Tool").strong());
        let mut chosen = self.tool;
        ui.horizontal_wrapped(|ui| {
            for t in Tool::ALL {
                ui.selectable_value(&mut chosen, t, t.label())
                    .on_hover_text(t.tooltip());
            }
        });
        self.set_tool(chosen);
        match self.tool {
            Tool::Draw => {
                let mut mode = self.draw_mode;
                egui::ComboBox::from_id_salt("warp_refine_draw_mode")
                    .selected_text(mode.label())
                    .width(ui.available_width())
                    .show_ui(ui, |ui| {
                        for m in DrawMode::ALL {
                            ui.selectable_value(&mut mode, m, m.label())
                                .on_hover_text(m.tooltip());
                        }
                    })
                    .response
                    .on_hover_text(self.draw_mode.tooltip());
                self.set_draw_mode(mode);
            }
            Tool::ShrinkExpand => {
                ui.horizontal(|ui| {
                    for m in [RingMode::Shrink, RingMode::Expand] {
                        ui.selectable_value(&mut self.ring_mode, m, m.label())
                            .on_hover_text(match m {
                                RingMode::Shrink => "The ring points move towards the centre.",
                                RingMode::Expand => "The ring points move away from the centre.",
                            });
                    }
                });
                let (lo, hi) = RING_AMOUNT_RANGE_PCT;
                ui.add(
                    egui::Slider::new(&mut self.ring_amount_pct, lo..=hi)
                        .suffix(" %")
                        .fixed_decimals(0)
                        .text("Amount"),
                )
                .on_hover_text("How far the ring points move, as a share of the radius.");
            }
            _ => {}
        }
        ui.horizontal(|ui| {
            ui.label("Radius");
            let mut r = self.radius_mm;
            if ui
                .add(
                    egui::Slider::new(&mut r, TOOL_RADIUS_MIN_MM..=RADIUS_MAX_MM)
                        .suffix(" mm")
                        .fixed_decimals(1),
                )
                .on_hover_text(
                    "Radius of the next correction, drawn as a ring at the pointer (keys + and -).",
                )
                .changed()
            {
                self.radius_mm = r.clamp(TOOL_RADIUS_MIN_MM, RADIUS_MAX_MM);
            }
        });
    }

    fn corrections_ui(&mut self, ui: &mut egui::Ui, pal: &Palette) {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Corrections").strong());
            if ui
                .add_enabled(self.can_undo(), egui::Button::new("Undo"))
                .on_hover_text("Undo the last change of the corrections (Ctrl + Z).")
                .clicked()
            {
                self.undo();
            }
            if ui
                .add_enabled(self.can_redo(), egui::Button::new("Redo"))
                .on_hover_text("Redo the change undone last (Ctrl + Y).")
                .clicked()
            {
                self.redo();
            }
        });
        let count = self.editor.record().corrections.len();
        if count == 0 {
            ui.label(egui::RichText::new("No corrections yet.").weak());
        }
        let row_h = ui.text_style_height(&egui::TextStyle::Body) * 1.6;
        let mut action: Option<(usize, &'static str)> = None;
        let mut include_to = None;
        let mut radius_to = None;
        let mut rename = None;
        egui::ScrollArea::vertical()
            .id_salt("warp_refine_corrections")
            .max_height(row_h * 8.0)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                egui::Grid::new("warp_refine_corrections_grid")
                    .num_columns(5)
                    .striped(true)
                    .show(ui, |ui| {
                        for (i, c) in self.editor.record().corrections.iter().enumerate() {
                            let mut inc = c.include;
                            if ui
                                .checkbox(&mut inc, "")
                                .on_hover_text("Include this correction in the fit.")
                                .changed()
                            {
                                include_to = Some((i, inc));
                            }
                            let mut text = match &self.name_edit {
                                Some((k, s)) if *k == i => s.clone(),
                                _ => c.name.clone(),
                            };
                            let h = ui.spacing().interact_size.y;
                            let resp = ui
                                .add_sized(
                                    [self.em * 9.0, h],
                                    egui::TextEdit::singleline(&mut text),
                                )
                            .on_hover_text("Name of the correction; it must be unique.");
                            if resp.changed() || resp.gained_focus() {
                                self.name_edit = Some((i, text.clone()));
                            }
                            if resp.lost_focus() {
                                rename = Some((i, text));
                            }
                            let mut r = c.radius_mm;
                            let dv = ui
                                .add(
                                    egui::DragValue::new(&mut r)
                                        .range(RADIUS_MIN_MM..=RADIUS_MAX_MM)
                                        .speed(0.2)
                                        .fixed_decimals(1)
                                        .suffix(" mm"),
                                )
                                .on_hover_text("Radius of every point of this correction.");
                            if dv.changed() {
                                radius_to = Some((i, r, dv.dragged()));
                            }
                            if dv.drag_stopped() || dv.lost_focus() {
                                action = Some((i, "seal"));
                            }
                            let label = format!(
                                "{} {}",
                                c.target.len(),
                                if c.target.len() == 1 { "point" } else { "points" }
                            );
                            let shown = self.selected == Some(i);
                            if ui
                                .selectable_label(shown, label)
                                .on_hover_text(format!(
                                    "{} correction. Click to centre the panes on it and draw its arrows from the source to the target points.",
                                    c.kind
                                ))
                                .clicked()
                            {
                                action = Some((i, if shown { "unselect" } else { "select" }));
                            }
                            if ui
                                .button("×")
                                .on_hover_text("Delete this correction.")
                                .clicked()
                            {
                                action = Some((i, "delete"));
                            }
                            ui.end_row();
                        }
                    });
            });
        if let Some((i, inc)) = include_to {
            let changed = self.editor.set_include(i, inc);
            self.edited(changed);
        }
        if let Some((i, r, dragging)) = radius_to {
            let changed = self.editor.set_radius(i, r, dragging);
            self.edited(changed);
        }
        if let Some((i, name)) = rename {
            self.name_edit = None;
            match self.editor.rename(i, &name) {
                Ok(changed) => {
                    self.table_note = None;
                    self.edited(changed);
                }
                Err(e) => self.table_note = Some(e),
            }
        }
        match action {
            Some((_, "seal")) => self.editor.end_gesture(),
            Some((i, "select")) => self.select(Some(i)),
            Some((_, "unselect")) => self.selected = None,
            Some((i, "delete")) => {
                let changed = self.editor.delete(i);
                self.edited(changed);
            }
            _ => {}
        }
        if let Some(n) = &self.table_note {
            ui.colored_label(pal.err, n);
        }
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.show_sources, "Sources")
                .on_hover_text("Mark the source points near each pane's slice (rings).");
            ui.checkbox(&mut self.show_targets, "Targets")
                .on_hover_text("Mark the target points near each pane's slice (dots).");
        });
    }

    fn advanced_ui(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Advanced")
            .default_open(false)
            .show(ui, |ui| {
                let mut s = self.editor.record().stiffness;
                let resp = ui
                    .add(
                        egui::Slider::new(&mut s, 0.0..=STIFFNESS_MAX)
                            .step_by(0.1)
                            .fixed_decimals(1)
                            .text("Stiffness"),
                    )
                    .on_hover_text("Regularisation of the fit: 0 moves every source exactly onto its target, larger values give a smoother correction.");
                if resp.changed() {
                    let changed = self.editor.set_stiffness(s, resp.dragged());
                    self.edited(changed);
                }
                if resp.drag_stopped() {
                    self.editor.end_gesture();
                }
                let (lo, hi) = FIELD_SPACING_RANGE_MM;
                let mut sp = self.editor.record().field_spacing_mm;
                let resp = ui
                    .add(
                        egui::Slider::new(&mut sp, lo..=hi)
                            .step_by(0.1)
                            .fixed_decimals(1)
                            .suffix(" mm")
                            .text("Field spacing"),
                    )
                    .on_hover_text("Spacing of the grid on which the view evaluates the correction.");
                if resp.changed() {
                    let changed = self.editor.set_field_spacing(sp, resp.dragged());
                    self.edited(changed);
                }
                if resp.drag_stopped() {
                    self.editor.end_gesture();
                }
                let mut auto = self.auto_update;
                if ui
                    .checkbox(&mut auto, "Auto update")
                    .on_hover_text("Refit the correction after every change; off: only on Calculate.")
                    .changed()
                {
                    self.set_auto_update(auto);
                }
                ui.checkbox(&mut self.modifiable, "Modifiable corrections")
                    .on_hover_text("A new correction also moves the target points of the earlier ones, so they follow it.");
                if ui
                    .add_enabled(!self.auto_update && self.stale(), egui::Button::new("Calculate"))
                    .on_hover_text("Fit the correction to the current corrections now.")
                    .clicked()
                {
                    self.calculate();
                }
            });
    }

    fn save_row(&mut self, ui: &mut egui::Ui) {
        let pal = ui_tokens::palette_for(ui);
        let idle = self.job.is_none() && self.locked.is_none();
        let dirty = self.editor.dirty();
        let busy_why = self
            .locked
            .clone()
            .unwrap_or_else(|| "Wait until the current check or save has finished.".to_owned());
        let clean_why = if idle {
            "There are no unsaved changes.".to_owned()
        } else {
            busy_why.clone()
        };
        let h = ui.text_style_height(&egui::TextStyle::Button) * 1.8;
        let gap = ui.spacing().item_spacing.x;
        let w = ui.available_width();
        ui.horizontal(|ui| {
            let save = egui::Button::new(
                egui::RichText::new("Save")
                    .strong()
                    .color(egui::Color32::WHITE),
            )
            .fill(pal.accent_fill)
            .min_size(egui::vec2((w - gap) * 0.5, h));
            if ui
                .add_enabled(idle && dirty, save)
                .on_hover_text(
                    "Save the corrections and apply them to the normalization (Ctrl + Enter).",
                )
                .on_disabled_hover_text(&clean_why)
                .clicked()
            {
                self.request_save(false);
            }
            if ui
                .add_enabled(
                    idle,
                    egui::Button::new("Save and approve").min_size(egui::vec2((w - gap) * 0.5, h)),
                )
                .on_hover_text("Save the corrections and approve the normalization.")
                .on_disabled_hover_text(&busy_why)
                .clicked()
            {
                self.request_save(true);
            }
        });
        ui.horizontal(|ui| {
            if ui
                .add_enabled(idle && dirty, egui::Button::new("Discard"))
                .on_hover_text("Drop the changes since the last save.")
                .on_disabled_hover_text(&clean_why)
                .clicked()
            {
                self.discard();
            }
            if ui
                .add_enabled(idle, egui::Button::new("Revert to automatic normalization"))
                .on_hover_text("Remove the saved correction from the normalization; asks first.")
                .on_disabled_hover_text(&busy_why)
                .clicked()
            {
                self.request_revert();
            }
        });
    }

    fn dialogs(&mut self, ctx: &egui::Context) {
        if let Some((fold, _, _)) = &self.fold_ask {
            let text = fold_question(fold);
            let mut choice = None;
            egui::Window::new("Save a folding correction?")
                .id(egui::Id::new("warp_refine_fold"))
                .collapsible(false)
                .resizable(false)
                .min_width(28.0 * self.em)
                .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.label(text);
                    ui.horizontal(|ui| {
                        if ui.button("Save anyway").clicked() {
                            choice = Some(true);
                        }
                        if ui.button("Cancel").clicked() {
                            choice = Some(false);
                        }
                    });
                });
            if let Some(c) = choice {
                self.confirm_fold(c);
            }
        }
        if self.revert_ask {
            let mut choice = None;
            egui::Window::new("Revert to the automatic normalization?")
                .id(egui::Id::new("warp_refine_revert"))
                .collapsible(false)
                .resizable(false)
                .min_width(28.0 * self.em)
                .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.label("The saved correction is removed from the normalization and the normalized images. The corrections stay in the record and in this view.");
                    ui.horizontal(|ui| {
                        if ui.button("Revert").clicked() {
                            choice = Some(true);
                        }
                        if ui.button("Cancel").clicked() {
                            choice = Some(false);
                        }
                    });
                });
            if let Some(c) = choice {
                self.confirm_revert(c);
            }
        }
    }

    pub fn show(&mut self, ui: &mut egui::Ui) -> WarpRefineOutput {
        let ctx = ui.ctx().clone();
        let now_s = ctx.input(|i| i.time);
        self.poll_jobs(&ctx, now_s);
        self.handle_keys(&ctx);
        self.em = ui.text_style_height(&egui::TextStyle::Body);
        let base = ui.id().with("warp_refine_panel");
        egui::Panel::right(base.with("controls"))
            .resizable(true)
            .default_size(self.em * 22.0)
            .show(ui, |ui| {
                egui::Panel::bottom(base.with("save"))
                    .show_separator_line(false)
                    .show(ui, |ui| self.save_row(ui));
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| self.controls(ui));
            });
        egui::Panel::bottom(base.with("status")).show(ui, |ui| self.status_bar(ui));
        egui::CentralPanel::default().show(ui, |ui| self.central(ui, now_s));
        if self.drag_plane.is_some() && !ctx.input(|i| i.pointer.primary_down()) {
            if matches!(self.pending, Pending::Smudge { .. } | Pending::Draw { .. }) {
                self.cancel_pending();
            } else {
                self.drag_plane = None;
            }
        }
        self.dialogs(&ctx);
        self.error_window(&ctx);
        std::mem::take(&mut self.out)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::warp_refine_fixture::{write_fixture, Fixture, FixtureOptions, BUMP_CENTRE_RAS};

    fn fixture() -> (tempfile::TempDir, Fixture) {
        let dir = tempfile::tempdir().unwrap();
        let fx = write_fixture(
            dir.path(),
            &FixtureOptions {
                template: None,
                template_t2: None,
                atlas_dir: None,
            },
        )
        .unwrap();
        (dir, fx)
    }

    fn raw(frame: u32, size: egui::Vec2, events: Vec<egui::Event>) -> egui::RawInput {
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), size)),
            time: Some(f64::from(frame) * 0.05),
            events,
            ..Default::default()
        }
    }

    fn run(p: &mut WarpRefinePanel, ctx: &egui::Context, frame: u32, events: Vec<egui::Event>) {
        ctx.run_ui(raw(frame, egui::vec2(1400.0, 800.0), events), |ui| {
            let out = p.show(ui);
            assert_eq!(out, WarpRefineOutput::default());
        })
        .textures_delta
        .clear();
    }

    fn key(k: egui::Key, shift: bool) -> egui::Event {
        egui::Event::Key {
            key: k,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers {
                shift,
                ..Default::default()
            },
        }
    }

    fn close(a: [f64; 3], b: [f64; 3], tol: f64) -> bool {
        (0..3).all(|k| (a[k] - b[k]).abs() <= tol)
    }

    fn button(pos: egui::Pos2, pressed: bool) -> egui::Event {
        egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::default(),
        }
    }

    fn ctrl_key(k: egui::Key, shift: bool) -> egui::Event {
        egui::Event::Key {
            key: k,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers {
                ctrl: true,
                command: true,
                shift,
                ..Default::default()
            },
        }
    }

    fn run_out(
        p: &mut WarpRefinePanel,
        ctx: &egui::Context,
        frame: u32,
        events: Vec<egui::Event>,
    ) -> WarpRefineOutput {
        let mut out = WarpRefineOutput::default();
        ctx.run_ui(raw(frame, egui::vec2(1400.0, 800.0), events), |ui| {
            out = p.show(ui);
        })
        .textures_delta
        .clear();
        out
    }

    struct Session {
        _dir: tempfile::TempDir,
        p: WarpRefinePanel,
        ctx: egui::Context,
        frame: u32,
        applied: Vec<HostApplied>,
    }

    impl Session {
        fn new() -> Self {
            let (dir, fx) = fixture();
            let mut p = WarpRefinePanel::new(fx.request).unwrap();
            p.set_crosshair([0.0, -12.0, -8.0]);
            let mut s = Self {
                _dir: dir,
                p,
                ctx: egui::Context::default(),
                frame: 0,
                applied: Vec::new(),
            };
            s.settle();
            s
        }

        fn step(&mut self, events: Vec<egui::Event>) -> WarpRefineOutput {
            let out = run_out(&mut self.p, &self.ctx, self.frame, events);
            self.frame += 1;
            out
        }

        fn settle(&mut self) {
            for _ in 0..800 {
                let mut out = self.step(Vec::new());
                self.applied.extend(out.applied.take());
                assert_eq!(out, WarpRefineOutput::default());
                if !self.p.is_busy() && self.frame > 2 {
                    return;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            panic!("the panel did not settle");
        }

        fn at(&self, x: f64, y: f64) -> egui::Pos2 {
            let ax = RefinePlane::Axial;
            let z = self.p.crosshair()[2];
            self.p
                .screen_of(ax, self.p.geos[ax.index()].unwrap(), [x, y, z])
        }

        fn click(&mut self, pos: egui::Pos2) {
            self.step(vec![egui::Event::PointerMoved(pos), button(pos, true)]);
            self.step(vec![button(pos, false)]);
        }

        fn drag(&mut self, from: egui::Pos2, to: egui::Pos2, steps: u32) {
            self.step(vec![egui::Event::PointerMoved(from), button(from, true)]);
            for k in 1..=steps {
                let q = from + (to - from) * (k as f32 / steps as f32);
                self.step(vec![egui::Event::PointerMoved(q)]);
            }
            self.step(vec![button(to, false)]);
        }

        fn last(&self) -> &CorrectionEdit {
            self.p.record().corrections.last().unwrap()
        }
    }

    #[test]
    fn a_smudge_drag_pulls_the_image_live_and_stores_its_path() {
        let mut s = Session::new();
        s.p.set_tool(Tool::Smudge);
        let z = s.p.crosshair()[2];
        let (a, b) = (s.at(-20.0, -13.0), s.at(-14.0, -13.0));
        let probe = [-14.0, -13.0, z];
        let before = s.p.shown_point(probe);
        s.step(vec![egui::Event::PointerMoved(a), button(a, true)]);
        for k in 1..=6 {
            s.step(vec![egui::Event::PointerMoved(
                a + (b - a) * (k as f32 / 6.0),
            )]);
        }
        assert!(s.p.mapping.temporary.as_ref().is_some_and(|w| !w.is_zero()));
        assert!(!close(s.p.shown_point(probe), before, 0.5));
        s.step(vec![button(b, false)]);
        assert!(s.p.mapping.temporary.is_none());
        s.settle();
        assert_eq!(s.p.record().corrections.len(), 2);
        let c = s.last().clone();
        assert_eq!((c.name.as_str(), c.kind.as_str()), ("smudge_1", "smudge"));
        assert_eq!(c.source.len(), 7);
        assert_eq!(c.radius_mm, RADIUS_DEFAULT_MM);
        assert!(!close(c.target[6], [-14.0, -13.0, z], 0.2));
        assert!(c.target.iter().all(|t| (t[2] - z).abs() < 1e-6));
        assert!(s.p.is_dirty());
        s.p.set_tool(Tool::Smudge);
        s.step(vec![egui::Event::PointerMoved(a), button(a, true)]);
        s.step(vec![egui::Event::PointerMoved(b)]);
        s.step(vec![key(egui::Key::Escape, false)]);
        assert!(s.p.mapping.temporary.is_none());
        s.step(vec![button(b, false)]);
        s.settle();
        assert_eq!(s.p.record().corrections.len(), 2);
    }

    #[test]
    fn point_fixed_and_ring_tools_follow_their_rules() {
        let mut s = Session::new();
        let z = s.p.crosshair()[2];
        let current = s.p.mapping.correction.clone();
        s.p.set_tool(Tool::PointToPoint);
        s.click(s.at(-10.0, -15.0));
        assert!(matches!(s.p.pending, Pending::PointSource { .. }));
        s.click(s.at(-6.0, -15.0));
        s.settle();
        let c = s.last().clone();
        assert_eq!((c.name.as_str(), c.kind.as_str()), ("point_2", "point"));
        assert!(close(c.target[0], [-6.0, -15.0, z], 0.05));
        let want = crate::warp_refine_tools::through(current.as_ref(), [-10.0, -15.0, z]);
        assert!(close(c.source[0], want, 0.05), "{:?} {want:?}", c.source[0]);
        assert!(!close(c.source[0], [-10.0, -15.0, z], 0.05));
        s.p.set_tool(Tool::FixedPoint);
        s.click(s.at(5.0, -20.0));
        s.settle();
        let c = s.last().clone();
        assert_eq!(
            (c.name.as_str(), c.kind.as_str()),
            ("fixed point_1", "fixed")
        );
        assert_eq!(c.source, c.target);
        s.p.set_tool(Tool::ShrinkExpand);
        s.p.set_ring(RingMode::Expand, 40.0);
        s.click(s.at(10.0, -10.0));
        s.settle();
        let c = s.last().clone();
        assert_eq!((c.name.as_str(), c.kind.as_str()), ("Expand_1", "expand"));
        assert_eq!(c.target.len(), 12);
        for t in &c.target {
            let d = ((t[0] - 10.0).powi(2) + (t[1] + 10.0).powi(2)).sqrt();
            assert!((d - RADIUS_DEFAULT_MM * 1.4).abs() < 0.1, "{d}");
        }
        s.p.set_tool(Tool::PointToPoint);
        s.click(s.at(0.0, 0.0));
        let right = s.at(0.0, 0.0);
        s.step(vec![egui::Event::PointerButton {
            pos: right,
            button: egui::PointerButton::Secondary,
            pressed: true,
            modifiers: egui::Modifiers::default(),
        }]);
        assert!(s.p.pending.is_idle());
        assert_eq!(s.p.record().corrections.len(), 4);
    }

    #[test]
    fn drawing_moves_a_line_onto_the_nearest_structure_or_a_second_line() {
        let mut s = Session::new();
        s.p.set_tool(Tool::Draw);
        s.drag(s.at(-20.0, -16.0), s.at(-20.0, -10.0), 12);
        s.settle();
        let c = s.last().clone();
        assert_eq!(c.kind, "draw");
        assert!(c.name.starts_with("Synthetic nuclei_"), "{}", c.name);
        assert!(c.source.len() >= 5);
        assert_eq!(c.source.len(), c.target.len());
        for t in &c.target {
            let d = ((t[0] + 12.0).powi(2) + (t[1] + 13.0).powi(2)).sqrt();
            assert!((d - 6.0).abs() < 1.5, "{t:?} {d}");
        }
        s.p.set_draw_mode(DrawMode::FromNearest);
        s.drag(s.at(-20.0, -16.0), s.at(-20.0, -10.0), 12);
        s.settle();
        let d = s.last().clone();
        assert_eq!(d.name, format!("{}_2", c.name));
        assert!(
            close(d.target[0], [-20.0, -16.0, -8.0], 0.05),
            "{:?}",
            d.target[0]
        );
        s.p.set_draw_mode(DrawMode::ToFollowingLine);
        s.drag(s.at(10.0, -20.0), s.at(10.0, -12.0), 10);
        assert!(matches!(s.p.pending, Pending::DrawWaiting { .. }));
        s.drag(s.at(14.0, -21.0), s.at(14.0, -9.0), 10);
        s.settle();
        let e = s.last().clone();
        assert_eq!(e.name, "drawing_1");
        assert_eq!(e.source.len(), e.target.len());
        assert!(
            close(e.target[0], [14.0, -21.0, -8.0], 0.3),
            "{:?}",
            e.target[0]
        );
        let n = s.p.record().corrections.len();
        s.p.set_draw_mode(DrawMode::ToNearest);
        s.p.show_outlines = false;
        s.drag(s.at(-20.0, -16.0), s.at(-20.0, -10.0), 12);
        s.settle();
        assert_eq!(s.p.record().corrections.len(), n);
        assert!(s
            .p
            .tool_note
            .as_deref()
            .unwrap()
            .contains("nothing was stored"));
    }

    #[test]
    fn keys_undo_and_redo_and_table_edits_refit() {
        let mut s = Session::new();
        s.p.set_tool(Tool::FixedPoint);
        s.click(s.at(5.0, -20.0));
        s.settle();
        assert_eq!(s.p.record().corrections.len(), 2);
        s.step(vec![ctrl_key(egui::Key::Z, false)]);
        s.settle();
        assert_eq!(s.p.record().corrections.len(), 1);
        assert!(!s.p.is_dirty());
        s.step(vec![ctrl_key(egui::Key::Y, false)]);
        s.settle();
        assert_eq!(s.p.record().corrections.len(), 2);
        s.step(vec![ctrl_key(egui::Key::Z, false)]);
        s.step(vec![ctrl_key(egui::Key::Z, true)]);
        s.settle();
        assert_eq!(s.p.record().corrections.len(), 2);
        let bump = s.p.correction_at(BUMP_CENTRE_RAS);
        assert!(bump[0].abs() > 0.5);
        s.p.set_auto_update(false);
        let changed = s.p.editor.set_include(0, false);
        s.p.edited(changed);
        s.settle();
        assert!(s.p.stale());
        assert!(s.p.status_text().contains("Calculate"));
        assert!(close(s.p.correction_at(BUMP_CENTRE_RAS), bump, 1e-9));
        s.p.calculate();
        s.settle();
        assert!(!s.p.stale());
        assert!(s.p.correction_at(BUMP_CENTRE_RAS)[0].abs() < 0.05);
        let changed = s.p.editor.set_radius(1, 30.0, false);
        s.p.edited(changed);
        assert!(s.p.editor.rename(1, "pin").unwrap());
        s.p.set_auto_update(true);
        s.settle();
        assert!(!s.p.stale());
        assert_eq!(s.p.record().corrections[1].name, "pin");
        s.p.select(Some(1));
        let pin = s.p.record().corrections[1].target[0];
        assert!(close(s.p.crosshair(), pin, 1e-9));
        s.p.discard();
        assert!(!s.p.is_dirty());
        assert_eq!(s.p.record().corrections.len(), 1);
    }

    struct Mock {
        fold: bool,
        calls: Mutex<Vec<String>>,
    }

    impl WarpRefineHost for Mock {
        fn check(&self, record: &RecordEdit) -> Result<Option<FoldWarning>, String> {
            self.calls
                .lock()
                .unwrap()
                .push(format!("check {}", record.corrections.len()));
            Ok(self.fold.then_some(FoldWarning {
                places: 3,
                volume_mm3: 1.5,
                jacobian_min: -0.2,
            }))
        }

        fn save(&self, record: &RecordEdit, approve: bool) -> Result<String, String> {
            self.calls
                .lock()
                .unwrap()
                .push(format!("save {} {approve}", record.corrections.len()));
            Ok("Saved 2 corrections.".into())
        }

        fn revert(&self) -> Result<String, String> {
            self.calls.lock().unwrap().push("revert".into());
            if self.fold {
                Err("no refinement".into())
            } else {
                Ok("The automatic normalization was restored.".into())
            }
        }
    }

    struct SnapHost {
        fail: bool,
        wait_for_cancel: bool,
        calls: Mutex<Vec<SnapRequest>>,
        saw_cancel: AtomicBool,
    }

    impl SnapHost {
        fn new(fail: bool, wait_for_cancel: bool) -> Arc<Self> {
            Arc::new(Self {
                fail,
                wait_for_cancel,
                calls: Mutex::new(Vec::new()),
                saw_cancel: AtomicBool::new(false),
            })
        }
    }

    impl WarpRefineHost for SnapHost {
        fn check(&self, _record: &RecordEdit) -> Result<Option<FoldWarning>, String> {
            Ok(None)
        }

        fn save(&self, _record: &RecordEdit, _approve: bool) -> Result<String, String> {
            Ok("Saved.".into())
        }

        fn revert(&self) -> Result<String, String> {
            Ok("Reverted.".into())
        }

        fn snap(&self, request: &SnapRequest, cancel: &AtomicBool) -> Result<SnapAnswer, String> {
            self.calls.lock().unwrap().push(request.clone());
            if self.wait_for_cancel {
                let end = Instant::now() + Duration::from_secs(10);
                while !cancel.load(Ordering::Relaxed) && Instant::now() < end {
                    std::thread::sleep(Duration::from_millis(2));
                }
                self.saw_cancel
                    .store(cancel.load(Ordering::Relaxed), Ordering::Relaxed);
                return Err("cancelled by user".into());
            }
            if self.fail {
                return Err("refine: E_REG_BACKEND: no device".into());
            }
            let i = request.record.corrections.len() - 1;
            let c = &request.record.corrections[i];
            Ok(SnapAnswer {
                moved: vec![SnapMoved {
                    index: i,
                    name: c.name.clone(),
                    previous_target: c.target.clone(),
                    target: c.target.iter().map(|t| [t[0] + 1.0, t[1], t[2]]).collect(),
                }],
                message: "Snap moved 1 target.".into(),
            })
        }
    }

    #[test]
    fn snap_moves_the_last_targets_through_the_host_and_undo_restores_them() {
        let mut s = Session::new();
        assert_eq!(
            s.p.snap_blocked().as_deref(),
            Some("Snap needs the application.")
        );
        assert!(!s.p.request_snap());
        let host = SnapHost::new(false, false);
        s.p.set_host(Some(host.clone()));
        assert_eq!(s.p.snap_blocked(), None);
        let before = s.p.record().corrections.last().unwrap().target.clone();
        assert!(s.p.request_snap());
        assert!(s.p.is_snapping());
        assert!(s.p.snap_blocked().is_some());
        s.settle();
        assert!(!s.p.is_snapping());
        let c = s.p.record().corrections.last().unwrap().clone();
        assert!((c.target[0][0] - before[0][0] - 1.0).abs() < 1e-12);
        assert_eq!(
            c.snap,
            Some(SnapMark {
                mode: SnapMode::LastCorrection,
                previous_target: before.clone()
            })
        );
        assert_eq!(s.p.host_note(), Some("Snap moved 1 target."));
        assert!(s.p.is_dirty());
        {
            let calls = host.calls.lock().unwrap();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].mode, SnapMode::LastCorrection);
            assert_eq!(calls[0].subject_image, s.p.request().subject_images[0].path);
            assert_eq!(
                calls[0].template_image,
                s.p.request().template_images[0].path
            );
            assert_eq!(calls[0].record.corrections.last().unwrap().target, before);
        }
        assert!(s.p.undo());
        s.settle();
        let c = s.p.record().corrections.last().unwrap();
        assert_eq!((c.target.clone(), c.snap.clone()), (before, None));
        s.p.set_snap_mode(SnapMode::AllCorrections);
        s.p.set_snap_auto(true);
        s.p.set_tool(Tool::FixedPoint);
        s.click(s.at(5.0, -20.0));
        s.settle();
        let calls = host.calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1].mode, SnapMode::AllCorrections);
        let last = s.p.record().corrections.last().unwrap();
        assert_eq!(last.kind, "fixed");
        assert_eq!(
            last.snap.as_ref().map(|m| m.mode),
            Some(SnapMode::AllCorrections)
        );
        assert!((last.target[0][0] - last.source[0][0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_failed_or_cancelled_snap_keeps_the_targets() {
        let mut s = Session::new();
        s.p.set_host(Some(SnapHost::new(true, false)));
        let before = s.p.record().clone();
        assert!(s.p.request_snap());
        s.settle();
        assert_eq!(s.p.record(), &before);
        assert_eq!(s.p.host_error(), Some("refine: E_REG_BACKEND: no device"));
        s.p.set_host(Some(SnapHost::new(false, true)));
        assert!(s.p.request_snap());
        s.step(Vec::new());
        s.p.cancel_snap();
        s.settle();
        assert_eq!(s.p.record(), &before);
        assert_eq!(
            s.p.host_note(),
            Some("Snap was cancelled; the targets are unchanged.")
        );
        s.p.set_locked(Some("A run is in progress.".into()));
        assert_eq!(s.p.snap_blocked().as_deref(), Some("A run is in progress."));
        assert!(!s.p.request_snap());
    }

    struct PanicHost;

    impl WarpRefineHost for PanicHost {
        fn check(&self, _record: &RecordEdit) -> Result<Option<FoldWarning>, String> {
            Ok(None)
        }

        fn save(&self, _record: &RecordEdit, _approve: bool) -> Result<String, String> {
            Ok("Saved.".into())
        }

        fn revert(&self) -> Result<String, String> {
            Ok("Reverted.".into())
        }

        fn snap(&self, _request: &SnapRequest, _cancel: &AtomicBool) -> Result<SnapAnswer, String> {
            panic!("the snap worker stopped");
        }
    }

    #[test]
    fn a_snap_worker_that_stops_ends_the_snap() {
        let mut s = Session::new();
        s.p.set_host(Some(Arc::new(PanicHost)));
        let before = s.p.record().clone();
        assert!(s.p.request_snap());
        s.settle();
        assert!(!s.p.is_snapping());
        assert_eq!(s.p.record(), &before);
        assert_eq!(s.p.host_error(), Some("the work stopped unexpectedly"));
        assert_eq!(s.p.snap_blocked(), None);
    }

    #[test]
    fn locking_or_closing_the_view_cancels_a_running_snap() {
        let mut s = Session::new();
        let host = SnapHost::new(false, true);
        s.p.set_host(Some(host.clone()));
        let before = s.p.record().clone();
        assert!(s.p.request_snap());
        s.step(Vec::new());
        s.p.set_locked(Some("A run is in progress.".into()));
        s.settle();
        assert!(!s.p.is_snapping());
        assert!(host.saw_cancel.load(Ordering::Relaxed));
        assert_eq!(s.p.record(), &before);
        s.p.set_locked(None);
        let host = SnapHost::new(false, true);
        s.p.set_host(Some(host.clone()));
        assert!(s.p.request_snap());
        s.step(Vec::new());
        drop(s);
        let end = Instant::now() + Duration::from_secs(10);
        while !host.saw_cancel.load(Ordering::Relaxed) && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(host.saw_cancel.load(Ordering::Relaxed));
    }

    #[test]
    fn cancel_with_auto_apply_does_not_start_another_snap() {
        let mut s = Session::new();
        let host = SnapHost::new(false, true);
        s.p.set_host(Some(host.clone()));
        s.p.set_snap_auto(true);
        assert!(s.p.request_snap());
        s.step(Vec::new());
        let before = s.p.record().corrections.len();
        s.p.set_tool(Tool::FixedPoint);
        s.click(s.at(5.0, -20.0));
        s.step(Vec::new());
        assert_eq!(s.p.record().corrections.len(), before + 1);
        assert!(s.p.is_snapping() && s.p.snap_again);
        s.p.cancel_snap();
        assert!(!s.p.snap_again);
        s.settle();
        assert!(!s.p.is_snapping());
        assert_eq!(host.calls.lock().unwrap().len(), 1);
    }

    #[test]
    fn a_snap_result_is_dropped_when_any_correction_changed_meanwhile() {
        let rec = RecordEdit {
            frame: RefineFrame::Template,
            stiffness: 0.1,
            field_spacing_mm: 2.0,
            corrections: vec![
                CorrectionEdit {
                    name: "a".into(),
                    kind: "point".into(),
                    radius_mm: 12.0,
                    include: true,
                    source: vec![[0.0; 3]],
                    target: vec![[1.0, 0.0, 0.0]],
                    snap: None,
                },
                CorrectionEdit {
                    name: "b".into(),
                    kind: "point".into(),
                    radius_mm: 12.0,
                    include: true,
                    source: vec![[0.0; 3]],
                    target: vec![[2.0, 0.0, 0.0]],
                    snap: None,
                },
            ],
        };
        let moved = vec![
            SnapMoved {
                index: 0,
                name: "a".into(),
                previous_target: vec![[1.0, 0.0, 0.0]],
                target: vec![[1.5, 0.0, 0.0]],
            },
            SnapMoved {
                index: 1,
                name: "b".into(),
                previous_target: vec![[9.0, 0.0, 0.0]],
                target: vec![[3.0, 0.0, 0.0]],
            },
        ];
        let mut changed = rec.clone();
        changed.corrections[1].target = vec![[9.0, 0.0, 0.0]];
        let (kept, none) = apply_snap(&changed, &rec, SnapMode::AllCorrections, &moved[..1]);
        assert_eq!((none, &kept), (0, &changed));
        let mut excluded = rec.clone();
        excluded.corrections[1].include = false;
        assert_eq!(
            apply_snap(&excluded, &rec, SnapMode::AllCorrections, &moved[..1]).1,
            0
        );
        let (next, applied) = apply_snap(&rec, &rec, SnapMode::AllCorrections, &moved);
        assert_eq!(applied, 1);
        assert_eq!(next.corrections[0].target, vec![[1.5, 0.0, 0.0]]);
        assert_eq!(next.corrections[1], rec.corrections[1]);
        let text = serde_json::to_string(&next).unwrap();
        assert!(
            text.contains(r#""snap":{"mode":"all_corrections","previous_target":[[1.0,0.0,0.0]]}"#)
        );
        let back: RecordEdit = serde_json::from_str(&text).unwrap();
        assert_eq!(back, next);
        let odd = text.replace(r#""mode":"all_corrections""#, r#""mode":"sideways""#);
        let lenient: RecordEdit = serde_json::from_str(&odd).unwrap();
        assert_eq!(lenient.corrections[0].snap, None);
    }

    #[test]
    fn save_asks_about_a_fold_and_goes_through_the_host() {
        let mut s = Session::new();
        let host = Arc::new(Mock {
            fold: true,
            calls: Mutex::new(Vec::new()),
        });
        s.p.set_host(Some(host.clone()));
        s.p.set_tool(Tool::FixedPoint);
        s.click(s.at(5.0, -20.0));
        s.settle();
        s.step(vec![ctrl_key(egui::Key::Enter, false)]);
        s.settle();
        let fold = s.p.fold_pending().unwrap();
        assert_eq!(
            fold_question(&fold),
            "The correction folds the image at 3 places (1.5 mm³); save anyway?"
        );
        assert!(s.p.is_dirty());
        s.p.confirm_fold(true);
        s.settle();
        assert_eq!(*host.calls.lock().unwrap(), vec!["check 2", "save 2 false"]);
        assert!(!s.p.is_dirty());
        assert_eq!(s.p.host_note(), Some("Saved 2 corrections."));
        assert_eq!(
            s.applied,
            vec![HostApplied::Saved {
                corrections: 2,
                frame: RefineFrame::Template,
                approved: false
            }]
        );
        s.p.request_save(true);
        s.settle();
        s.p.confirm_fold(false);
        assert_eq!(host.calls.lock().unwrap().len(), 3);
        s.p.request_revert();
        s.p.confirm_revert(true);
        s.settle();
        assert_eq!(host.calls.lock().unwrap().last().unwrap(), "revert");
        assert_eq!(s.p.host_error(), Some("no refinement"));
    }

    #[test]
    fn a_queued_correction_is_undone_first_and_a_revert_leaves_the_view_unsaved() {
        let mut s = Session::new();
        let host = Arc::new(Mock {
            fold: false,
            calls: Mutex::new(Vec::new()),
        });
        s.p.set_host(Some(host.clone()));
        let n = s.p.record().corrections.len();
        let z = s.p.crosshair()[2];
        s.p.queued.push_back((
            NewCorrection {
                kind: "fixed",
                name: CorrectionName::Numbered("fixed point"),
                source: vec![[5.0, -20.0, z]],
                target: vec![[5.0, -20.0, z]],
                undo_current: false,
            },
            RADIUS_DEFAULT_MM,
        ));
        assert!(s.p.can_undo());
        assert!(s.p.undo());
        s.settle();
        assert_eq!(s.p.record().corrections.len(), n);
        s.p.set_tool(Tool::FixedPoint);
        s.click(s.at(5.0, -20.0));
        s.settle();
        s.p.request_save(false);
        s.settle();
        assert!(!s.p.is_dirty());
        s.p.request_revert();
        s.p.confirm_revert(true);
        s.settle();
        assert!(s.p.is_dirty());
        assert_eq!(s.applied.last(), Some(&HostApplied::Reverted));
        assert!(s
            .p
            .host_note()
            .unwrap()
            .ends_with("Save applies them again."));
        s.p.request_save(false);
        s.settle();
        assert_eq!(
            *host.calls.lock().unwrap(),
            vec![
                "check 2",
                "save 2 false",
                "revert",
                "check 2",
                "save 2 false"
            ]
        );
        assert!(!s.p.is_dirty());
    }

    #[test]
    fn the_frame_switch_hands_the_record_to_the_application() {
        let mut s = Session::new();
        assert!(!s.p.request_frame_switch(RefineFrame::Native));
        s.p.set_host(Some(Arc::new(Mock {
            fold: false,
            calls: Mutex::new(Vec::new()),
        })));
        assert!(!s.p.request_frame_switch(RefineFrame::Native));
        s.p.set_frame_switch(true);
        assert!(s.p.can_switch_frame());
        assert!(!s.p.request_frame_switch(RefineFrame::Template));
        let record = s.p.record().clone();
        assert!(s.p.request_frame_switch(RefineFrame::Native));
        let out = s.step(Vec::new());
        assert_eq!(out.switch_frame, Some((RefineFrame::Native, record)));
        s.settle();
        assert!(!s.p.is_dirty());
        s.p.mark_unsaved();
        assert!(s.p.is_dirty());
    }

    #[test]
    fn a_locked_view_changes_and_saves_nothing() {
        let mut s = Session::new();
        s.p.set_tool(Tool::FixedPoint);
        s.click(s.at(5.0, -20.0));
        s.settle();
        let before = s.p.record().clone();
        s.p.set_locked(Some("A run is in progress.".into()));
        assert_eq!(s.p.locked(), Some("A run is in progress."));
        assert_eq!(s.p.tool(), Tool::Crosshair);
        s.p.set_frame_switch(true);
        assert!(!s.p.can_switch_frame());
        assert!(!s.p.undo());
        s.click(s.at(10.0, -20.0));
        s.settle();
        s.p.request_save(true);
        s.p.request_revert();
        s.p.confirm_revert(true);
        let out = s.step(Vec::new());
        assert!(out.save.is_none() && !out.revert);
        assert_eq!(s.p.record(), &before);
        s.p.set_locked(None);
        assert!(s.p.undo());
    }

    #[test]
    fn without_a_host_save_and_revert_are_handed_to_the_caller() {
        let mut s = Session::new();
        s.p.set_tool(Tool::FixedPoint);
        s.click(s.at(5.0, -20.0));
        s.settle();
        s.p.request_save(true);
        let out = s.step(Vec::new());
        assert_eq!(out.save.map(|r| r.corrections.len()), Some(2));
        assert!(out.approve);
        assert!(!s.p.is_dirty());
        s.p.request_revert();
        s.p.confirm_revert(true);
        assert!(s.step(Vec::new()).revert);
    }

    #[test]
    fn the_fit_worker_keeps_only_the_latest_job() {
        let (_d, fx) = fixture();
        let p = WarpRefinePanel::new(fx.request.clone()).unwrap();
        let mut w = FitWorker::new();
        let rec = p.record().clone();
        for _ in 0..5 {
            w.submit(rec.clone(), p.igrid);
        }
        let mut last = None;
        for _ in 0..2000 {
            if let Ok(Some(r)) = w.poll() {
                last = Some(r.generation);
            }
            if !w.busy() {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(!w.busy());
        assert_eq!(last, Some(5));
    }

    #[test]
    fn a_superseded_atlas_load_stops() {
        let (_d, fx) = fixture();
        let set = &fx.request.atlas_sets[0];
        let current = Arc::new(AtomicU64::new(3));
        let token = CancelToken {
            current: Arc::clone(&current),
            mine: 2,
        };
        let err = load_atlas_set(set, None, Some(&token)).err().unwrap();
        assert!(err.to_string().contains("cancelled"), "{err}");
        let live = CancelToken { current, mine: 3 };
        assert!(load_atlas_set(set, None, Some(&live)).is_ok());
        let state = AtlasState::default();
        let t1 = state.next_token();
        let t2 = state.next_token();
        assert!(t1.cancelled() && !t2.cancelled());
        drop(state);
        assert!(t2.cancelled());
    }

    #[test]
    fn request_json_uses_the_spec_field_names() {
        let (_d, fx) = fixture();
        let v = serde_json::to_value(&fx.request).unwrap();
        for k in [
            "subj_id",
            "space",
            "frame",
            "forward_xfm",
            "inverse_xfm",
            "template_nii",
            "anchor_nii",
            "record",
            "subject_images",
            "template_images",
            "atlas_sets",
            "params",
        ] {
            assert!(v.get(k).is_some(), "{k}");
        }
        assert_eq!(v["frame"], "template");
        let back = WarpRefineRequest::from_path(&fx.request_path).unwrap();
        assert_eq!(back.record, fx.request.record);
        let minimal: WarpRefineRequest = serde_json::from_str(
            r#"{"subj_id":"01","space":"MNI152NLin2009bAsym","forward_xfm":"f.h5","inverse_xfm":"i.h5","template_nii":"t1.nii.gz","subject_images":[{"key":"T1w","label":"T1w","path":"a.nii.gz"}],"record":{"version":1,"state":"applied","corrections":[{"name":"p","kind":"point","radius_mm":15,"source":[[1,2,3]],"target":[[1,2,4]],"created":"x"}]}}"#,
        )
        .unwrap();
        assert_eq!(minimal.frame, RefineFrame::Template);
        assert_eq!(minimal.params.radius_mm, RADIUS_DEFAULT_MM);
        let rec = minimal.record.unwrap();
        assert_eq!((rec.stiffness, rec.field_spacing_mm), (0.1, 2.0));
        assert!(rec.corrections[0].include);
    }

    #[test]
    fn landmarks_are_lps_and_only_included_ones() {
        let mut rec = RecordEdit::empty(RefineFrame::Template);
        rec.corrections.push(CorrectionEdit {
            name: "a".into(),
            kind: "point".into(),
            radius_mm: 12.0,
            include: true,
            source: vec![[1.0, 2.0, 3.0]],
            target: vec![[4.0, 5.0, 6.0]],
            snap: None,
        });
        rec.corrections.push(CorrectionEdit {
            name: "b".into(),
            kind: "point".into(),
            radius_mm: 12.0,
            include: false,
            source: vec![[0.0; 3]],
            target: vec![[0.0; 3]],
            snap: None,
        });
        let lm = record_landmarks(&rec).unwrap();
        assert_eq!(lm.len(), 1);
        assert_eq!(lm[0].source, [-1.0, -2.0, 3.0]);
        assert_eq!(lm[0].target, [-4.0, -5.0, 6.0]);
        assert_eq!(rec.landmark_count(), 1);
        rec.corrections[1].radius_mm = 60.0;
        assert!(record_landmarks(&rec).is_err());
        rec.corrections[1].radius_mm = 0.9;
        assert!(record_landmarks(&rec).is_err());
        rec.corrections[1].radius_mm = 1.0;
        assert!(record_landmarks(&rec).is_ok());
        rec.corrections[1].radius_mm = 50.0;
        assert!(record_landmarks(&rec).is_ok());
        rec.corrections[1].radius_mm = 12.0;
        rec.corrections[0].target.push([0.0; 3]);
        assert!(record_landmarks(&rec).is_err());
        rec.corrections[0].target.pop();
        rec.stiffness = 25.0;
        assert!(record_landmarks(&rec).is_err());
    }

    #[test]
    fn template_follows_the_subject_contrast() {
        let t = |k: &str| ImageChoice {
            key: k.into(),
            label: k.into(),
            path: PathBuf::from(k),
        };
        let list = [t("T1w"), t("T2w"), t("PDw")];
        assert_eq!(template_for("T2w", &list), 1);
        assert_eq!(template_for("T1w", &list), 0);
        assert_eq!(template_for("CT", &list), 0);
        assert_eq!(template_for("t2_flair", &list), 1);
    }

    #[test]
    fn inconsistent_requests_are_refused() {
        let (_d, fx) = fixture();
        let mut req = fx.request.clone();
        req.frame = RefineFrame::Native;
        assert!(WarpRefinePanel::new(req).is_err());
        let mut req = fx.request.clone();
        req.frame = RefineFrame::Native;
        req.record = None;
        req.anchor_nii = None;
        assert!(WarpRefinePanel::new(req).is_err());
        let mut req = fx.request.clone();
        req.subject_images.clear();
        assert!(WarpRefinePanel::new(req).is_err());
    }

    #[test]
    fn the_view_shows_the_corrected_warp() {
        let (_d, fx) = fixture();
        let p = WarpRefinePanel::new(fx.request.clone()).unwrap();
        assert_eq!(p.frame(), RefineFrame::Template);
        assert_eq!(p.crosshair(), INITIAL_CENTRE_RAS);
        let summary = p.fit_summary().unwrap();
        assert_eq!((summary.corrections, summary.landmarks), (1, 1));
        let landmarks = record_landmarks(p.record()).unwrap();
        let (field, _) = LandmarkField::fit(&landmarks, &FitOptions::new(0.1)).unwrap();
        for y in [
            BUMP_CENTRE_RAS,
            [-15.3, -10.2, -6.1],
            [-8.0, -17.5, -11.0],
            [10.0, 5.0, 0.0],
        ] {
            let exact = flip_xy(field.evaluate(flip_xy(y)));
            let shown = p.correction_at(y);
            assert!(close(shown, exact, 0.02), "{shown:?} {exact:?}");
            let y_lps = flip_xy(y);
            let u = field.evaluate(y_lps);
            let want =
                flip_xy(
                    fx.forward
                        .apply([y_lps[0] + u[0], y_lps[1] + u[1], y_lps[2] + u[2]]),
                );
            assert!(
                close(p.shown_point(y), want, 0.02),
                "{:?} {want:?}",
                p.shown_point(y)
            );
            let auto = flip_xy(fx.forward.apply(y_lps));
            assert!(close(p.automatic_point(y), auto, 1e-3));
        }
        let at = p.correction_at(BUMP_CENTRE_RAS);
        assert!(at[0] < -1.0 && at[2] < -0.5, "{at:?}");
    }

    #[test]
    fn frames_render_and_keys_drive_the_layout_and_radius() {
        let (_d, fx) = fixture();
        let mut p = WarpRefinePanel::new(fx.request.clone()).unwrap();
        let ctx = egui::Context::default();
        for f in 0..3 {
            run(&mut p, &ctx, f, Vec::new());
        }
        assert!(p.tex.iter().all(Option::is_some));
        assert!(!p.panes[RefinePlane::Axial.index()].contours().is_empty());
        assert!(p.zoom.iter().all(|z| *z > 1.0));
        run(&mut p, &ctx, 3, vec![key(egui::Key::Num1, false)]);
        assert_eq!(p.layout, Layout::Single(RefinePlane::Axial));
        run(&mut p, &ctx, 4, vec![key(egui::Key::Num0, false)]);
        assert_eq!(p.layout, Layout::Triple);
        run(&mut p, &ctx, 5, vec![key(egui::Key::Plus, true)]);
        assert!((p.radius_mm() - 18.0).abs() < 1e-9);
        run(&mut p, &ctx, 6, vec![key(egui::Key::Minus, false)]);
        assert!((p.radius_mm() - 18.0 * 0.8).abs() < 1e-9);
        for _ in 0..20 {
            run(&mut p, &ctx, 7, vec![key(egui::Key::Minus, false)]);
        }
        assert_eq!(p.radius_mm(), TOOL_RADIUS_MIN_MM);
        run(&mut p, &ctx, 8, vec![key(egui::Key::R, false)]);
        assert_eq!(p.zoom, [1.0; 3]);
        assert_eq!(shortcut_rows().len(), SHORTCUT_ROWS.len());
    }

    #[test]
    fn a_new_record_is_fitted_in_the_background() {
        let (_d, fx) = fixture();
        let mut p = WarpRefinePanel::new(fx.request.clone()).unwrap();
        let ctx = egui::Context::default();
        run(&mut p, &ctx, 0, Vec::new());
        let before = p.correction_at(BUMP_CENTRE_RAS);
        assert!(before[0].abs() > 0.5);
        p.set_record(RecordEdit::empty(RefineFrame::Template))
            .unwrap();
        let mut frame = 1;
        while p.worker.busy() && frame < 400 {
            std::thread::sleep(Duration::from_millis(10));
            run(&mut p, &ctx, frame, Vec::new());
            frame += 1;
        }
        assert_eq!(p.correction_at(BUMP_CENTRE_RAS), [0.0; 3]);
        assert_eq!(p.fit_summary().map(|f| f.landmarks), Some(0));
        assert!(p
            .set_record(RecordEdit::empty(RefineFrame::Native))
            .is_err());
        for f in frame..frame + 10 {
            run(&mut p, &ctx, f, Vec::new());
        }
        assert!(p.is_settled());
        assert!(p.status_text().contains("0 corrections"));
    }

    #[test]
    fn the_native_frame_pulls_the_template_through_the_inverse() {
        let (_d, fx) = fixture();
        let mut req = fx.request.clone();
        req.frame = RefineFrame::Native;
        req.record = None;
        let mut p = WarpRefinePanel::new(req).unwrap();
        let want = flip_xy(fx.forward.apply(flip_xy(INITIAL_CENTRE_RAS)));
        assert!(close(p.crosshair(), want, 1e-9));
        let x = p.crosshair();
        let shown = p.shown_point(x);
        let back = flip_xy(fx.inverse.apply(flip_xy(x)));
        assert!(close(shown, back, 0.02), "{shown:?} {back:?}");
        assert!(close(shown, INITIAL_CENTRE_RAS, 0.05), "{shown:?}");
        p.set_template_opacity(0.4);
        let ctx = egui::Context::default();
        for f in 0..3 {
            run(&mut p, &ctx, f, Vec::new());
        }
        assert!(p.tex.iter().all(Option::is_some));
        assert!(!p.panes[RefinePlane::Axial.index()].contours().is_empty());
    }

    fn fixture_dir() -> Option<PathBuf> {
        std::env::var_os("DBSLOC_WARP_REFINE_FIXTURE_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    }

    #[test]
    #[ignore = "writes the screenshot fixture into DBSLOC_WARP_REFINE_FIXTURE_DIR"]
    fn write_screenshot_fixture() {
        let dir = fixture_dir().expect("set DBSLOC_WARP_REFINE_FIXTURE_DIR");
        let resources = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../resources");
        let tdir = resources.join("templates/space/MNI152NLin2009bAsym/res-1mm");
        let fx = write_fixture(
            &dir,
            &FixtureOptions {
                template: Some(tdir.join("t1.nii.gz")),
                template_t2: Some(tdir.join("t2.nii.gz")),
                atlas_dir: Some(resources.join("atlases/leaddbs/DISTAL Minimal (Ewert 2017)")),
            },
        )
        .unwrap();
        let mut auto = fx.request.clone();
        auto.record = None;
        std::fs::write(
            dir.join("request_automatic.json"),
            serde_json::to_string_pretty(&auto).unwrap(),
        )
        .unwrap();
        let mut native = auto.clone();
        native.frame = RefineFrame::Native;
        std::fs::write(
            dir.join("request_native.json"),
            serde_json::to_string_pretty(&native).unwrap(),
        )
        .unwrap();
        eprintln!("fixture written to {}", dir.display());
    }

    fn median(v: &mut [f64]) -> f64 {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    }

    #[test]
    #[ignore = "timing on the screenshot fixture; run in a release-dev build"]
    fn frame_times_during_a_smudge() {
        let dir = fixture_dir().expect("set DBSLOC_WARP_REFINE_FIXTURE_DIR");
        let t0 = Instant::now();
        let mut p = WarpRefinePanel::from_request_path(&dir.join("request.json")).unwrap();
        eprintln!("load {:.2} s", t0.elapsed().as_secs_f64());
        let ctx = egui::Context::default();
        let size = egui::vec2(1280.0, 720.0);
        let mut t = 0.0f64;
        let frame = |p: &mut WarpRefinePanel, t: f64| -> f64 {
            let raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), size)),
                time: Some(t),
                ..Default::default()
            };
            let w = Instant::now();
            ctx.run_ui(raw, |ui| {
                let _ = p.show(ui);
            })
            .textures_delta
            .clear();
            w.elapsed().as_secs_f64() * 1000.0
        };
        for _ in 0..3 {
            frame(&mut p, t);
            t += 1.0;
        }
        let mut full = Vec::new();
        for _ in 0..5 {
            p.map_rev += 1;
            let wall = frame(&mut p, t);
            full.push((p.frame_time_ms().unwrap().0, wall));
            t += 1.0;
        }
        p.set_tool(Tool::Smudge);
        let ax = RefinePlane::Axial;
        let geo = p.geos[ax.index()].unwrap();
        let z = p.crosshair()[2];
        let start = p.screen_of(ax, geo, [BUMP_CENTRE_RAS[0], BUMP_CENTRE_RAS[1], z]);
        let step = p.screen_of(
            ax,
            geo,
            [BUMP_CENTRE_RAS[0] + 0.4, BUMP_CENTRE_RAS[1] + 0.2, z],
        ) - start;
        let mut panes_ms = Vec::new();
        let mut wall_ms = Vec::new();
        let mut factors = Vec::new();
        let mut pos = start;
        let mut events = vec![egui::Event::PointerMoved(pos), button(pos, true)];
        for _ in 0..90 {
            let raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), size)),
                time: Some(t),
                events: std::mem::take(&mut events),
                ..Default::default()
            };
            let w = Instant::now();
            ctx.run_ui(raw, |ui| {
                let _ = p.show(ui);
            })
            .textures_delta
            .clear();
            let wall = w.elapsed().as_secs_f64() * 1000.0;
            if let Some((ms, f)) = p.frame_time_ms() {
                panes_ms.push(ms);
                factors.push(f);
            }
            wall_ms.push(wall);
            t += 1.0 / 60.0;
            pos += step;
            events.push(egui::Event::PointerMoved(pos));
        }
        events.push(button(pos, false));
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), size)),
            time: Some(t),
            events,
            ..Default::default()
        };
        ctx.run_ui(raw, |ui| {
            let _ = p.show(ui);
        })
        .textures_delta
        .clear();
        while p.is_busy() {
            std::thread::sleep(Duration::from_millis(5));
            t += 0.005;
            frame(&mut p, t);
        }
        let smudge = p.record().corrections.last().unwrap();
        eprintln!(
            "smudge stored: {} with {} landmark pairs; refit {:.0} ms",
            smudge.name,
            smudge.source.len(),
            p.fit_summary().map_or(f64::NAN, |s| s.seconds * 1000.0)
        );
        t += 1.0;
        frame(&mut p, t);
        let after = p.frame_time_ms();
        let fmax = factors.iter().copied().max().unwrap_or(0);
        let fmin = factors.iter().copied().min().unwrap_or(0);
        let pmax = panes_ms.iter().copied().fold(0.0, f64::max);
        let wmax = wall_ms.iter().copied().fold(0.0, f64::max);
        eprintln!(
            "full frames (panes ms, wall ms): {full:?}\nsmudge: {} frames, preview factor {fmin}..{fmax}, panes median {:.1} ms max {:.1} ms, wall median {:.1} ms max {:.1} ms\nafter settling: {after:?}",
            panes_ms.len(),
            median(&mut panes_ms.clone()),
            pmax,
            median(&mut wall_ms.clone()),
            wmax
        );
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f64 / (1u64 << 31) as f64) * 2.0 - 1.0
        };
        for (m, radius) in [(100usize, 15.0), (500, 15.0), (500, 50.0)] {
            let mut rec = RecordEdit::empty(RefineFrame::Template);
            for i in 0..m {
                let tgt = [30.0 * rnd(), -12.0 + 30.0 * rnd(), -8.0 + 25.0 * rnd()];
                let src = [tgt[0] + rnd(), tgt[1] + rnd(), tgt[2] + rnd()];
                rec.corrections.push(CorrectionEdit {
                    name: format!("point_{i}"),
                    kind: "point".into(),
                    radius_mm: radius,
                    include: true,
                    source: vec![src],
                    target: vec![tgt],
                    snap: None,
                });
            }
            p.set_record(rec).unwrap();
            while p.worker.busy() {
                std::thread::sleep(Duration::from_millis(5));
                t += 0.005;
                frame(&mut p, t);
            }
            let s = p.fit_summary().unwrap();
            eprintln!(
                "refit M = {m}, radius {radius} mm: fit + interaction grid {:.0} ms, minimum Jacobian {:?}",
                s.seconds * 1000.0,
                s.jacobian_min
            );
        }
        assert!(pmax > 0.0);
    }
}

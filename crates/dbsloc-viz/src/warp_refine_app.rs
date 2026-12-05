// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::{Arc, Mutex};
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
use crate::refine_volume::{RefinePlane, RefineVolume, VolumeGeometry};
use crate::scene_manifest::AtlasLeadSetV1;
use crate::slice_ui::{consume_plain_key, SLICE_TEX_UV_FLIPPED_Y};
use crate::ui_tokens::{self, Palette};
use crate::warp_refine_render::{
    display_grid, first_field_grid, flip_xy, full_step_mm, AtlasMask, DenseMap, GridField,
    LayerRef, LayerSpace, Mapping, PaneGrid, PaneInputs, PaneRender, PaneUpdate, PreviewScheduler,
    Window, P3,
};
use crate::widgets;

pub const RADIUS_MIN_MM: f64 = 5.0;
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
    ("Left click or drag", "Move the crosshair"),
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
                "correction {}: radius {} mm outside 5–50 mm",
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

fn load_atlas_set(set: &AtlasLeadSetV1, progress: Option<&LoadProgress>) -> VizResult<LoadedAtlas> {
    let built = build_lead_set(set, &None)?;
    if let Some(p) = progress {
        p.add_total(built.meshes.len());
    }
    let masks = built
        .meshes
        .par_iter()
        .map(|m| {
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
}

impl AtlasState {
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
        std::thread::spawn(move || {
            let _ = tx.send(load_atlas_set(&set, None));
            ctx.request_repaint();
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
    record: RecordEdit,
    radius_mm: f64,
    subjects: Vec<ImageSlot>,
    subj_sel: usize,
    templates: Vec<ImageSlot>,
    tmpl_sel: usize,
    tmpl_opacity: f32,
    tmpl_last: f32,
    atlas: AtlasState,
    show_outlines: bool,
    fit_rx: Option<Receiver<FitResult>>,
    fit_latest: Arc<AtomicU64>,
    dismissed_errors: Vec<String>,
    fit_gen: u64,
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
        let mut atlas = AtlasState {
            sets: req.atlas_sets.clone(),
            ..Default::default()
        };
        if !atlas.sets.is_empty() {
            let wanted = req.atlas_set.as_deref();
            atlas.sel = wanted
                .and_then(|w| atlas.sets.iter().position(|s| s.set_id() == w))
                .unwrap_or_else(|| default_set_index(atlas.sets.iter().map(|s| s.name.as_str())));
            match load_atlas_set(&atlas.sets[atlas.sel], Some(progress)) {
                Ok(loaded) => atlas.install(loaded),
                Err(e) => atlas.error = Some(e.to_string()),
            }
        }
        progress.start("correction");
        let fitted = run_fit(&record, &igrid, 0, None);
        progress.finish();
        let correction = fitted.field?;
        let step_full = full_step_mm(&fixed);
        let radius_mm = req.params.radius_mm.clamp(RADIUS_MIN_MM, RADIUS_MAX_MM);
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
            record,
            radius_mm,
            subjects,
            subj_sel: 0,
            templates,
            tmpl_sel,
            tmpl_opacity: 0.0,
            tmpl_last: TEMPLATE_OPACITY_ON,
            atlas,
            show_outlines: true,
            fit_rx: None,
            fit_latest: Arc::new(AtomicU64::new(0)),
            dismissed_errors: Vec::new(),
            fit_gen: 0,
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
            req,
        })
    }

    pub fn request(&self) -> &WarpRefineRequest {
        &self.req
    }

    pub fn frame(&self) -> RefineFrame {
        self.frame
    }

    pub fn record(&self) -> &RecordEdit {
        &self.record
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
        self.fit_rx.is_none()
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
        self.record = record;
        self.start_fit();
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

    fn start_fit(&mut self) {
        let record = self.record.clone();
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
        self.igrid = igrid;
        self.fit_gen += 1;
        let generation = self.fit_gen;
        self.fit_latest.store(generation, Ordering::Release);
        let (tx, rx) = channel();
        let latest = Arc::clone(&self.fit_latest);
        std::thread::spawn(move || {
            let _ = tx.send(run_fit(&record, &igrid, generation, Some(&latest)));
        });
        self.fit_rx = Some(rx);
    }

    #[cfg(test)]
    pub(crate) fn edit_temporary(&mut self, now_s: f64, edit: impl FnOnce(&mut GridField)) {
        let igrid = self.igrid;
        let field = self
            .mapping
            .temporary
            .get_or_insert_with(|| GridField::zeros(igrid));
        edit(field);
        field.refresh_active();
        self.map_rev += 1;
        self.sched.note_change(now_s);
    }

    fn poll_jobs(&mut self, ctx: &egui::Context, now_s: f64) {
        if let Some(rx) = &self.fit_rx {
            match rx.try_recv() {
                Ok(res) => {
                    self.fit_rx = None;
                    if res.generation == self.fit_gen {
                        match res.field {
                            Ok(field) => {
                                self.mapping.correction = field;
                                self.map_rev += 1;
                                self.fit = Some(res.summary);
                                self.fit_error = None;
                                self.sched.note_change(now_s);
                            }
                            Err(e) => self.fit_error = Some(e.to_string()),
                        }
                    }
                }
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => {
                    self.fit_rx = None;
                    self.fit_error = Some("the correction could not be computed".into());
                }
            }
        }
        for slot in self.subjects.iter_mut().chain(self.templates.iter_mut()) {
            slot.poll();
        }
        self.atlas.poll();
        let busy = self.fit_rx.is_some()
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
        self.radius_mm = (self.radius_mm * factor).clamp(RADIUS_MIN_MM, RADIUS_MAX_MM);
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
        ctx.input_mut(|i| {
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
        if let Some(l) = layout {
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
        let slice = self.slice_of(plane);
        let grid = PaneGrid::new(&self.fixed, plane, slice, step);
        let up = self.render_pane(plane, grid);
        self.upload(&ctx, plane);
        let geo = PaneGeo::new(rect, virt, self.zoom[pi], self.pan[pi], extent);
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
                    self.record.corrections.iter().filter(|c| c.include).count(),
                    self.record.landmark_count(),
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
                || self
                    .subjects
                    .iter()
                    .chain(self.templates.iter())
                    .any(|s| s.error.as_ref() == Some(d))
        });
        self.dismissed_errors = dismissed;
        let pending = self
            .fit_error
            .iter()
            .map(|e| ("The correction could not be computed", e))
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
            if self.fit_rx.is_some() {
                ui.spinner();
                ui.label("Computing the correction…");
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
            ui.label(egui::RichText::new(self.frame.label()).strong())
                .on_hover_text(hover);
        });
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
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Radius").strong());
            let mut r = self.radius_mm;
            if ui
                .add(
                    egui::Slider::new(&mut r, RADIUS_MIN_MM..=RADIUS_MAX_MM)
                        .suffix(" mm")
                        .fixed_decimals(1),
                )
                .on_hover_text(
                    "Radius of the next correction, drawn as a ring at the pointer (keys + and -).",
                )
                .changed()
            {
                self.radius_mm = r.clamp(RADIUS_MIN_MM, RADIUS_MAX_MM);
            }
        });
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
        widgets::info_icon(
            ui,
            "The correction tools, the corrections table, saving and the native-frame switch are not part of this view yet.",
        );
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
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| self.controls(ui));
            });
        egui::Panel::bottom(base.with("status")).show(ui, |ui| self.status_bar(ui));
        egui::CentralPanel::default().show(ui, |ui| self.central(ui, now_s));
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
        });
        rec.corrections.push(CorrectionEdit {
            name: "b".into(),
            kind: "point".into(),
            radius_mm: 12.0,
            include: false,
            source: vec![[0.0; 3]],
            target: vec![[0.0; 3]],
        });
        let lm = record_landmarks(&rec).unwrap();
        assert_eq!(lm.len(), 1);
        assert_eq!(lm[0].source, [-1.0, -2.0, 3.0]);
        assert_eq!(lm[0].target, [-4.0, -5.0, 6.0]);
        assert_eq!(rec.landmark_count(), 1);
        rec.corrections[1].radius_mm = 60.0;
        assert!(record_landmarks(&rec).is_err());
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
        assert_eq!(p.radius_mm(), RADIUS_MIN_MM);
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
        while p.fit_rx.is_some() && frame < 400 {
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
        let ig = p.igrid;
        let r = (p.radius_mm() / ig.spacing()[0]).round() as i64;
        let sigma2 = 2.0 * (r as f64 / 2.0).powi(2);
        let mut centre = flip_xy(BUMP_CENTRE_RAS);
        let mut panes_ms = Vec::new();
        let mut wall_ms = Vec::new();
        let mut factors = Vec::new();
        for _ in 0..90 {
            let step = [0.4, 0.2, 0.0];
            let c_idx = ig.point_to_index(centre).map(|v| v.round() as i64);
            p.edit_temporary(t, |w| {
                let size = ig.size();
                for dk in -r..=r {
                    for dj in -r..=r {
                        for di in -r..=r {
                            let (i, j, k) = (c_idx[0] + di, c_idx[1] + dj, c_idx[2] + dk);
                            if i < 0
                                || j < 0
                                || k < 0
                                || i >= size[0] as i64
                                || j >= size[1] as i64
                                || k >= size[2] as i64
                            {
                                continue;
                            }
                            let g = (-((di * di + dj * dj + dk * dk) as f64) / sigma2).exp();
                            let v = &mut w.data_mut()
                                [ig.linear_index(i as usize, j as usize, k as usize)];
                            for a in 0..3 {
                                v[a] -= (step[a] * g) as f32;
                            }
                        }
                    }
                }
            });
            centre = [centre[0] + step[0], centre[1] + step[1], centre[2]];
            let wall = frame(&mut p, t);
            if let Some((ms, f)) = p.frame_time_ms() {
                panes_ms.push(ms);
                factors.push(f);
            }
            wall_ms.push(wall);
            t += 1.0 / 60.0;
        }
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
                });
            }
            p.set_record(rec).unwrap();
            while p.fit_rx.is_some() {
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

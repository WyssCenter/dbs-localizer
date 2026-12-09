// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::collections::{BinaryHeap, HashMap};

use fastwarp_reg::landmark::{FitOptions, Landmark, LandmarkField};
use fastwarp_reg::Grid;

use crate::error::{VizError, VizResult};
use crate::warp_refine_app::{
    CorrectionEdit, RecordEdit, FIELD_SPACING_RANGE_MM, RADIUS_MAX_MM, RADIUS_MIN_MM, STIFFNESS_MAX,
};
use crate::warp_refine_render::{flip_xy, GridField, PaneGrid, Segment, P3};

pub const SAMPLE_STEP_MM: f64 = 1.0;
pub const RING_POINTS: usize = 12;
pub const RING_AMOUNT_DEFAULT_PCT: f64 = 25.0;
pub const RING_AMOUNT_RANGE_PCT: (f64, f64) = (5.0, 95.0);
pub const UNDO_DEPTH: usize = 200;
const CURVE_SUBDIVISIONS: usize = 16;
const INVERT_ITERATIONS: usize = 100;
const INVERT_TOLERANCE_MM: f64 = 1e-6;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tool {
    #[default]
    Crosshair,
    Smudge,
    Draw,
    PointToPoint,
    ShrinkExpand,
    FixedPoint,
}

impl Tool {
    pub const ALL: [Tool; 6] = [
        Tool::Crosshair,
        Tool::Smudge,
        Tool::Draw,
        Tool::PointToPoint,
        Tool::ShrinkExpand,
        Tool::FixedPoint,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Tool::Crosshair => "Crosshair",
            Tool::Smudge => "Smudge",
            Tool::Draw => "Draw",
            Tool::PointToPoint => "Point to point",
            Tool::ShrinkExpand => "Shrink / expand",
            Tool::FixedPoint => "Fixed point",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Tool::Crosshair => "No tool: the left button moves the crosshair.",
            Tool::Smudge => "Left drag pushes the subject image along the pointer within the radius; the release stores the path as one correction.",
            Tool::Draw => "Left drag draws a line in the pane; the release moves it onto the nearest atlas structure, or the other way round, or onto a second line, as chosen below.",
            Tool::PointToPoint => "Click a point of the subject image, then the place where it belongs; the pair is one correction.",
            Tool::ShrinkExpand => "Click a centre: twelve points on the radius ring move inwards (shrink) or outwards (expand) by the chosen amount.",
            Tool::FixedPoint => "Click a point that must stay where the automatic normalization puts it.",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DrawMode {
    #[default]
    ToNearest,
    FromNearest,
    ToFollowingLine,
}

impl DrawMode {
    pub const ALL: [DrawMode; 3] = [
        DrawMode::ToNearest,
        DrawMode::FromNearest,
        DrawMode::ToFollowingLine,
    ];

    pub fn label(self) -> &'static str {
        match self {
            DrawMode::ToNearest => "To nearest structure",
            DrawMode::FromNearest => "From nearest structure",
            DrawMode::ToFollowingLine => "To following line",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            DrawMode::ToNearest => {
                "The drawn line is moved onto the outline of the nearest visible atlas structure."
            }
            DrawMode::FromNearest => {
                "The outline of the nearest visible atlas structure is moved onto the drawn line."
            }
            DrawMode::ToFollowingLine => "Draw two lines: the first is moved onto the second.",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RingMode {
    #[default]
    Shrink,
    Expand,
}

impl RingMode {
    pub fn label(self) -> &'static str {
        match self {
            RingMode::Shrink => "Shrink",
            RingMode::Expand => "Expand",
        }
    }

    pub fn kind(self) -> &'static str {
        match self {
            RingMode::Shrink => "shrink",
            RingMode::Expand => "expand",
        }
    }
}

fn add(a: P3, b: P3) -> P3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: P3, b: P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: P3, s: f64) -> P3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: P3, b: P3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn dist(a: P3, b: P3) -> f64 {
    dot(sub(a, b), sub(a, b)).sqrt()
}

pub(crate) fn normalize(a: P3) -> P3 {
    let n = dot(a, a).sqrt();
    if n > 0.0 {
        scale(a, 1.0 / n)
    } else {
        a
    }
}

pub(crate) fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 {
        2.0 * (x / 2.0).round()
    } else {
        r
    }
}

pub(crate) fn round_to(x: f64, decimals: i32) -> f64 {
    let f = 10f64.powi(decimals);
    (x * f).round() / f
}

pub(crate) fn polyline_length(p: &[P3]) -> f64 {
    p.windows(2).map(|w| dist(w[0], w[1])).sum()
}

pub(crate) fn curve_points(ctrl: &[P3]) -> Vec<P3> {
    if ctrl.len() < 3 {
        return ctrl.to_vec();
    }
    let n = ctrl.len();
    let at = |i: isize| ctrl[i.clamp(0, n as isize - 1) as usize];
    let mut out = Vec::with_capacity((n - 1) * CURVE_SUBDIVISIONS + 1);
    for i in 0..n - 1 {
        let (p0, p1, p2, p3) = (
            at(i as isize - 1),
            at(i as isize),
            at(i as isize + 1),
            at(i as isize + 2),
        );
        for s in 0..CURVE_SUBDIVISIONS {
            let t = s as f64 / CURVE_SUBDIVISIONS as f64;
            let t2 = t * t;
            let t3 = t2 * t;
            let w = [
                0.5 * (-t3 + 2.0 * t2 - t),
                0.5 * (3.0 * t3 - 5.0 * t2 + 2.0),
                0.5 * (-3.0 * t3 + 4.0 * t2 + t),
                0.5 * (t3 - t2),
            ];
            out.push(add(
                add(scale(p0, w[0]), scale(p1, w[1])),
                add(scale(p2, w[2]), scale(p3, w[3])),
            ));
        }
    }
    out.push(ctrl[n - 1]);
    out
}

pub(crate) fn resample_polyline(p: &[P3], step: f64) -> Vec<P3> {
    let Some(&last) = p.last() else {
        return Vec::new();
    };
    let total = polyline_length(p);
    if total < step || step <= 0.0 {
        return vec![last];
    }
    let full = (total / step).floor();
    let rest = total - full * step;
    let mut along: Vec<f64> = (0..full as usize).map(|k| k as f64 * step).collect();
    if rest > 0.5 * step {
        along.push((full - 1.0) * step + 0.5 * (step + rest));
    }
    let mut out = Vec::with_capacity(along.len() + 1);
    let mut seg = 0usize;
    let mut seg_start = 0.0;
    for s in along {
        while seg + 2 < p.len() && seg_start + dist(p[seg], p[seg + 1]) < s {
            seg_start += dist(p[seg], p[seg + 1]);
            seg += 1;
        }
        let len = dist(p[seg], p[seg + 1]);
        let t = if len > 0.0 {
            ((s - seg_start) / len).clamp(0.0, 1.0)
        } else {
            0.0
        };
        out.push(add(p[seg], scale(sub(p[seg + 1], p[seg]), t)));
    }
    out.push(last);
    out
}

pub(crate) fn resample_curve(ctrl: &[P3], step: f64) -> Vec<P3> {
    resample_polyline(&curve_points(ctrl), step)
}

pub(crate) fn resample_count(p: &[P3], n: usize) -> Vec<P3> {
    if p.is_empty() || n == 0 {
        return Vec::new();
    }
    let total = polyline_length(p);
    if n == 1 || total <= 0.0 {
        return vec![p[0]; n];
    }
    let step = total / (n - 1) as f64;
    let mut out = Vec::with_capacity(n);
    let mut seg = 0usize;
    let mut seg_start = 0.0;
    for k in 0..n {
        let want = if k == n - 1 { total } else { step * k as f64 };
        while seg + 1 < p.len() - 1 && seg_start + dist(p[seg], p[seg + 1]) < want {
            seg_start += dist(p[seg], p[seg + 1]);
            seg += 1;
        }
        let len = dist(p[seg], p[seg + 1]);
        let t = if len > 0.0 {
            ((want - seg_start) / len).clamp(0.0, 1.0)
        } else {
            0.0
        };
        out.push(add(p[seg], scale(sub(p[seg + 1], p[seg]), t)));
    }
    out
}

pub(crate) fn smudge_radius_voxels(radius_mm: f64, grid: &Grid) -> i64 {
    round_half_even(radius_mm / grid.spacing()[0]).max(0.0) as i64
}

pub(crate) fn smudge_step(w: &mut GridField, prev_ras: P3, cur_ras: P3, radius_mm: f64) -> bool {
    let grid = *w.grid();
    let r = smudge_radius_voxels(radius_mm, &grid);
    let c = grid.point_to_index(flip_xy(cur_ras));
    let size = grid.size();
    let mut centre = [0i64; 3];
    for a in 0..3 {
        if !c[a].is_finite() {
            return false;
        }
        centre[a] = round_half_even(c[a]) as i64;
        if centre[a] - r < 0 || centre[a] + r >= size[a] as i64 {
            return false;
        }
    }
    let d = flip_xy(sub(prev_ras, cur_ras));
    let sd = 0.5 * r as f64;
    let data = w.data_mut();
    for dk in -r..=r {
        for dj in -r..=r {
            for di in -r..=r {
                let g = if r == 0 {
                    1.0
                } else {
                    (-0.5 * ((di * di + dj * dj + dk * dk) as f64) / (sd * sd)).exp()
                };
                let idx = grid.linear_index(
                    (centre[0] + di) as usize,
                    (centre[1] + dj) as usize,
                    (centre[2] + dk) as usize,
                );
                let v = &mut data[idx];
                for a in 0..3 {
                    v[a] += (d[a] * g) as f32;
                }
            }
        }
    }
    w.include_box(
        [centre[0] - r, centre[1] - r, centre[2] - r],
        [centre[0] + r, centre[1] + r, centre[2] + r],
    );
    true
}

pub(crate) fn through(field: Option<&GridField>, p_ras: P3) -> P3 {
    match field {
        Some(u) => flip_xy(add(flip_xy(p_ras), u.cubic(flip_xy(p_ras)))),
        None => p_ras,
    }
}

pub(crate) fn invert_point(field: &GridField, p_ras: P3) -> P3 {
    let p = flip_xy(p_ras);
    let mut t = p;
    for _ in 0..INVERT_ITERATIONS {
        let next = sub(p, field.cubic(t));
        let moved = dist(next, t);
        t = next;
        if moved < INVERT_TOLERANCE_MM {
            break;
        }
    }
    flip_xy(t)
}

pub(crate) fn ring(
    centre: P3,
    right: P3,
    up: P3,
    radius_mm: f64,
    mode: RingMode,
    amount_pct: f64,
) -> (Vec<P3>, Vec<P3>) {
    let a = amount_pct.clamp(RING_AMOUNT_RANGE_PCT.0, RING_AMOUNT_RANGE_PCT.1) / 100.0;
    let factor = match mode {
        RingMode::Shrink => 1.0 - a,
        RingMode::Expand => 1.0 + a,
    };
    let (u, v) = (normalize(right), normalize(up));
    let mut src = Vec::with_capacity(RING_POINTS);
    let mut tgt = Vec::with_capacity(RING_POINTS);
    for k in 0..RING_POINTS {
        let th = (k as f64 * 360.0 / RING_POINTS as f64).to_radians();
        let dir = add(scale(u, th.cos()), scale(v, th.sin()));
        src.push(add(centre, scale(dir, radius_mm)));
        tgt.push(add(centre, scale(dir, radius_mm * factor)));
    }
    (src, tgt)
}

fn name_number(name: &str, base: &str) -> Option<u64> {
    name.strip_prefix(base)?.strip_prefix('_')?.parse().ok()
}

pub(crate) fn next_name(record: &RecordEdit, base: &str) -> String {
    let n = record
        .corrections
        .iter()
        .filter_map(|c| name_number(&c.name, base))
        .max()
        .unwrap_or(0);
    format!("{base}_{}", n + 1)
}

pub(crate) fn unique_name(record: &RecordEdit, wanted: &str) -> String {
    let taken = |n: &str| record.corrections.iter().any(|c| c.name == n);
    if !taken(wanted) {
        return wanted.to_owned();
    }
    (2u64..)
        .map(|k| format!("{wanted}_{k}"))
        .find(|n| !taken(n))
        .unwrap_or_else(|| wanted.to_owned())
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum CorrectionName {
    Numbered(&'static str),
    Plain(String),
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct NewCorrection {
    pub(crate) kind: &'static str,
    pub(crate) name: CorrectionName,
    pub(crate) source: Vec<P3>,
    pub(crate) target: Vec<P3>,
    pub(crate) undo_current: bool,
}

pub(crate) struct CommitContext<'a> {
    pub(crate) radius_mm: f64,
    pub(crate) current: Option<&'a GridField>,
    pub(crate) modifiable: Option<&'a Grid>,
}

fn fit_alone(
    source: &[P3],
    target: &[P3],
    radius_mm: f64,
    stiffness: f64,
    igrid: &Grid,
) -> VizResult<GridField> {
    let landmarks: Vec<Landmark> = source
        .iter()
        .zip(target)
        .map(|(s, t)| Landmark {
            target: flip_xy(*t),
            source: flip_xy(*s),
            radius: radius_mm,
        })
        .collect();
    let (field, _) = LandmarkField::fit(&landmarks, &FitOptions::new(stiffness))
        .map_err(|e| VizError::Refine(format!("the landmark system has no solution: {e}")))?;
    let values = field
        .evaluate_grid(igrid)
        .map_err(|e| VizError::Refine(format!("evaluating the correction: {e}")))?;
    Ok(GridField::from_vector_field(&values))
}

pub(crate) fn prepare(
    record: &RecordEdit,
    new: NewCorrection,
    cx: &CommitContext<'_>,
) -> VizResult<RecordEdit> {
    if new.source.is_empty() || new.source.len() != new.target.len() {
        return Err(VizError::Refine(format!(
            "the new correction has {} source and {} target points",
            new.source.len(),
            new.target.len()
        )));
    }
    let radius = round_to(cx.radius_mm, 1).clamp(RADIUS_MIN_MM, RADIUS_MAX_MM);
    let mut out = record.clone();
    if let Some(igrid) = cx.modifiable {
        if !out.corrections.is_empty() {
            let alone = fit_alone(&new.source, &new.target, radius, out.stiffness, igrid)?;
            for c in &mut out.corrections {
                for t in &mut c.target {
                    *t = invert_point(&alone, *t);
                }
                c.snap = None;
            }
        }
    }
    let source = if new.undo_current {
        new.source.iter().map(|s| through(cx.current, *s)).collect()
    } else {
        new.source
    };
    let name = match &new.name {
        CorrectionName::Numbered(base) => next_name(&out, base),
        CorrectionName::Plain(n) => unique_name(&out, n),
    };
    out.corrections.push(CorrectionEdit {
        name,
        kind: new.kind.to_owned(),
        radius_mm: radius,
        include: true,
        source,
        target: new.target,
        snap: None,
    });
    Ok(out)
}

pub(crate) struct CorrectionsEditor {
    record: RecordEdit,
    saved: RecordEdit,
    undo: Vec<RecordEdit>,
    redo: Vec<RecordEdit>,
    gesture: Option<String>,
    rev: u64,
    unsaved: bool,
}

impl CorrectionsEditor {
    pub(crate) fn new(record: RecordEdit) -> Self {
        Self {
            saved: record.clone(),
            record,
            undo: Vec::new(),
            redo: Vec::new(),
            gesture: None,
            rev: 0,
            unsaved: false,
        }
    }

    pub(crate) fn record(&self) -> &RecordEdit {
        &self.record
    }

    pub(crate) fn rev(&self) -> u64 {
        self.rev
    }

    pub(crate) fn dirty(&self) -> bool {
        self.unsaved || self.record != self.saved
    }

    pub(crate) fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub(crate) fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    pub(crate) fn end_gesture(&mut self) {
        self.gesture = None;
    }

    fn commit(&mut self, next: RecordEdit, gesture: Option<String>) -> bool {
        if next == self.record {
            return false;
        }
        let joins = gesture.is_some() && gesture == self.gesture;
        if !joins {
            self.undo.push(std::mem::replace(&mut self.record, next));
            if self.undo.len() > UNDO_DEPTH {
                self.undo.remove(0);
            }
        } else {
            self.record = next;
        }
        self.gesture = gesture;
        self.redo.clear();
        self.rev += 1;
        true
    }

    fn edit(&mut self, gesture: Option<String>, f: impl FnOnce(&mut RecordEdit)) -> bool {
        let mut next = self.record.clone();
        f(&mut next);
        self.commit(next, gesture)
    }

    pub(crate) fn replace(&mut self, next: RecordEdit) -> bool {
        self.commit(next, None)
    }

    pub(crate) fn delete(&mut self, i: usize) -> bool {
        if i >= self.record.corrections.len() {
            return false;
        }
        self.edit(None, |r| {
            r.corrections.remove(i);
        })
    }

    pub(crate) fn rename(&mut self, i: usize, name: &str) -> Result<bool, String> {
        let name = name.trim();
        if name.is_empty() {
            return Err("A correction needs a name.".into());
        }
        if self
            .record
            .corrections
            .iter()
            .enumerate()
            .any(|(k, c)| k != i && c.name == name)
        {
            return Err(format!("Another correction is already called {name}."));
        }
        if i >= self.record.corrections.len() {
            return Ok(false);
        }
        Ok(self.edit(None, |r| r.corrections[i].name = name.to_owned()))
    }

    pub(crate) fn set_radius(&mut self, i: usize, radius_mm: f64, dragging: bool) -> bool {
        if i >= self.record.corrections.len() {
            return false;
        }
        let r = round_to(radius_mm, 1).clamp(RADIUS_MIN_MM, RADIUS_MAX_MM);
        let key = dragging.then(|| format!("radius:{i}"));
        self.edit(key, |rec| rec.corrections[i].radius_mm = r)
    }

    pub(crate) fn set_include(&mut self, i: usize, include: bool) -> bool {
        if i >= self.record.corrections.len() {
            return false;
        }
        self.edit(None, |r| r.corrections[i].include = include)
    }

    pub(crate) fn set_stiffness(&mut self, v: f64, dragging: bool) -> bool {
        let v = round_to(v, 1).clamp(0.0, STIFFNESS_MAX);
        self.edit(dragging.then(|| "stiffness".to_owned()), |r| {
            r.stiffness = v
        })
    }

    pub(crate) fn set_field_spacing(&mut self, v: f64, dragging: bool) -> bool {
        let (lo, hi) = FIELD_SPACING_RANGE_MM;
        let v = round_to(v, 1).clamp(lo, hi);
        self.edit(dragging.then(|| "spacing".to_owned()), |r| {
            r.field_spacing_mm = v
        })
    }

    pub(crate) fn undo(&mut self) -> bool {
        let Some(prev) = self.undo.pop() else {
            return false;
        };
        self.redo.push(std::mem::replace(&mut self.record, prev));
        self.gesture = None;
        self.rev += 1;
        true
    }

    pub(crate) fn redo(&mut self) -> bool {
        let Some(next) = self.redo.pop() else {
            return false;
        };
        self.undo.push(std::mem::replace(&mut self.record, next));
        self.gesture = None;
        self.rev += 1;
        true
    }

    pub(crate) fn mark_saved(&mut self) {
        self.saved = self.record.clone();
        self.unsaved = false;
    }

    pub(crate) fn mark_saved_as(&mut self, record: &RecordEdit) {
        self.saved = record.clone();
        self.unsaved = false;
    }

    pub(crate) fn mark_unsaved(&mut self) {
        self.unsaved = true;
    }

    pub(crate) fn discard(&mut self) -> bool {
        let saved = self.saved.clone();
        self.commit(saved, None)
    }
}

pub(crate) fn centroid(points: &[P3]) -> Option<P3> {
    if points.is_empty() {
        return None;
    }
    let s = points.iter().fold([0.0; 3], |a, p| add(a, *p));
    Some(scale(s, 1.0 / points.len() as f64))
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Pending {
    Idle,
    Smudge {
        path: Vec<P3>,
        prev: P3,
    },
    Draw {
        line: Vec<P3>,
        first: Option<Vec<P3>>,
    },
    DrawWaiting {
        first: Vec<P3>,
    },
    PointSource {
        source: P3,
        preview: Option<P3>,
    },
    Ring {
        centre: P3,
    },
}

impl Pending {
    pub(crate) fn is_idle(&self) -> bool {
        matches!(self, Pending::Idle)
    }
}

pub(crate) fn draw_add(line: &mut Vec<P3>, p: P3) {
    if line.last().is_some_and(|l| dist(*l, p) <= 0.0) {
        return;
    }
    line.push(p);
    if polyline_length(line) > SAMPLE_STEP_MM {
        *line = resample_curve(line, SAMPLE_STEP_MM);
    }
}

fn key2(p: [f64; 2]) -> (i64, i64) {
    (
        (p[0] * 1000.0).round() as i64,
        (p[1] * 1000.0).round() as i64,
    )
}

pub(crate) fn chain_segments(segs: &[Segment]) -> Vec<Vec<[f64; 2]>> {
    let pt = |s: &Segment, e: usize| [f64::from(s[e][0]), f64::from(s[e][1])];
    let mut ends: HashMap<(i64, i64), Vec<(usize, usize)>> = HashMap::new();
    for (i, s) in segs.iter().enumerate() {
        for e in 0..2 {
            ends.entry(key2(pt(s, e))).or_default().push((i, e));
        }
    }
    let mut used = vec![false; segs.len()];
    let mut out = Vec::new();
    for start in 0..segs.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let mut chain = vec![pt(&segs[start], 0), pt(&segs[start], 1)];
        for dir in 0..2 {
            loop {
                let tip = if dir == 0 {
                    chain[chain.len() - 1]
                } else {
                    chain[0]
                };
                let next = ends
                    .get(&key2(tip))
                    .and_then(|v| v.iter().find(|(i, _)| !used[*i]).copied());
                let Some((i, e)) = next else {
                    break;
                };
                used[i] = true;
                let other = pt(&segs[i], 1 - e);
                if dir == 0 {
                    chain.push(other);
                } else {
                    chain.insert(0, other);
                }
            }
        }
        if chain.len() > 2 && key2(chain[0]) == key2(chain[chain.len() - 1]) {
            chain.pop();
        }
        if chain.len() >= 3 {
            out.push(chain);
        }
    }
    out
}

fn cross2(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

fn inside_triangle(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let d1 = cross2(a, b, p);
    let d2 = cross2(b, c, p);
    let d3 = cross2(c, a, p);
    d1 >= 0.0 && d2 >= 0.0 && d3 >= 0.0
}

pub(crate) fn triangulate(poly: &[[f64; 2]]) -> Vec<[usize; 3]> {
    let n = poly.len();
    if n < 3 {
        return Vec::new();
    }
    let area: f64 = (0..n)
        .map(|i| {
            let (a, b) = (poly[i], poly[(i + 1) % n]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum();
    let mut idx: Vec<usize> = (0..n).collect();
    if area < 0.0 {
        idx.reverse();
    }
    let mut out = Vec::with_capacity(n - 2);
    let mut guard = 0usize;
    while idx.len() > 3 && guard < n * n {
        guard += 1;
        let m = idx.len();
        let mut clipped = false;
        for k in 0..m {
            let (ia, ib, ic) = (idx[(k + m - 1) % m], idx[k], idx[(k + 1) % m]);
            let (a, b, c) = (poly[ia], poly[ib], poly[ic]);
            if cross2(a, b, c) <= 0.0 {
                continue;
            }
            let blocked = idx
                .iter()
                .any(|&j| j != ia && j != ib && j != ic && inside_triangle(poly[j], a, b, c));
            if blocked {
                continue;
            }
            out.push([ia, ib, ic]);
            idx.remove(k);
            clipped = true;
            break;
        }
        if !clipped {
            let m = idx.len();
            for k in 1..m - 1 {
                out.push([idx[0], idx[k], idx[k + 1]]);
            }
            return out;
        }
    }
    if idx.len() == 3 {
        out.push([idx[0], idx[1], idx[2]]);
    }
    out
}

#[derive(Clone, Copy, PartialEq)]
struct Visit(f64, usize);

impl Eq for Visit {}

impl Ord for Visit {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other.0.total_cmp(&self.0).then(self.1.cmp(&other.1))
    }
}

impl PartialOrd for Visit {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn shortest_path(adj: &[Vec<(usize, f64)>], from: usize, to: usize) -> Option<Vec<usize>> {
    if from == to {
        return Some(vec![from]);
    }
    let mut best = vec![f64::INFINITY; adj.len()];
    let mut prev = vec![usize::MAX; adj.len()];
    let mut heap = BinaryHeap::new();
    best[from] = 0.0;
    heap.push(Visit(0.0, from));
    while let Some(Visit(d, v)) = heap.pop() {
        if v == to {
            break;
        }
        if d > best[v] {
            continue;
        }
        for &(w, len) in &adj[v] {
            let nd = d + len;
            if nd < best[w] {
                best[w] = nd;
                prev[w] = v;
                heap.push(Visit(nd, w));
            }
        }
    }
    if !best[to].is_finite() {
        return None;
    }
    let mut path = vec![to];
    let mut v = to;
    while v != from {
        v = prev[v];
        path.push(v);
    }
    path.reverse();
    Some(path)
}

pub(crate) struct StructureSnap {
    pub(crate) structure: usize,
    pub(crate) points: Vec<P3>,
}

pub(crate) fn snap_to_structure(
    line: &[P3],
    grid: &PaneGrid,
    contours: &[(usize, Vec<Segment>)],
) -> Option<StructureSnap> {
    let first = *line.first()?;
    if line.len() < 2 {
        return None;
    }
    let world = |p: [f64; 2]| grid.point(p[0], p[1]);
    let (_, best) = contours
        .iter()
        .enumerate()
        .flat_map(|(ci, (_, segs))| {
            segs.iter().flat_map(move |s| {
                s.iter()
                    .map(move |e| (ci, [f64::from(e[0]), f64::from(e[1])]))
            })
        })
        .map(|(ci, p)| (dist(world(p), first), ci))
        .min_by(|a, b| a.0.total_cmp(&b.0))?;
    let (structure, segs) = &contours[best];
    let loops = chain_segments(segs);
    let mut verts: Vec<P3> = Vec::new();
    let mut adj: Vec<Vec<(usize, f64)>> = Vec::new();
    for poly in &loops {
        let base = verts.len();
        verts.extend(poly.iter().map(|p| world(*p)));
        adj.resize(verts.len(), Vec::new());
        let mut link = |a: usize, b: usize| {
            let len = dist(verts[base + a], verts[base + b]);
            if !adj[base + a].iter().any(|(w, _)| *w == base + b) {
                adj[base + a].push((base + b, len));
                adj[base + b].push((base + a, len));
            }
        };
        for i in 0..poly.len() {
            link(i, (i + 1) % poly.len());
        }
        for t in triangulate(poly) {
            link(t[0], t[1]);
            link(t[1], t[2]);
            link(t[2], t[0]);
        }
    }
    Some(StructureSnap {
        structure: *structure,
        points: snap_on_graph(line, &verts, &adj)?,
    })
}

pub(crate) fn snap_on_graph(
    line: &[P3],
    verts: &[P3],
    adj: &[Vec<(usize, f64)>],
) -> Option<Vec<P3>> {
    if verts.is_empty() || line.is_empty() {
        return None;
    }
    let nearest = |p: P3| {
        verts
            .iter()
            .enumerate()
            .map(|(i, v)| (dist(*v, p), i))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or(0, |(_, i)| i)
    };
    let snapped: Vec<usize> = line.iter().map(|p| nearest(*p)).collect();
    let mut path: Vec<usize> = vec![snapped[0]];
    for w in snapped.windows(2) {
        let leg = shortest_path(adj, w[0], w[1]).unwrap_or_else(|| vec![w[0], w[1]]);
        path.extend(leg.into_iter().skip(1));
    }
    let poly: Vec<P3> = path.iter().map(|&i| verts[i]).collect();
    Some(resample_count(&poly, line.len()))
}

#[cfg(test)]
#[path = "warp_refine_tools_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "warpdrive_parity_tests.rs"]
mod warpdrive_parity_tests;

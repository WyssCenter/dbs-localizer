// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::case::{simulate_case, CaseOutput, CaseSpec, Envelope, LeadTruth, VERSION};
use crate::error::{Result, SimError};
use crate::geometry::{GeometryOverrides, LeadModel, Perturbation, PieceShape};
use crate::nifti::{self, NiftiI16};
use crate::vec3::{add, cross, dot, scale, unit, wrap_deg, V3};

pub struct Options {
    pub set: String,
    pub out: PathBuf,
    pub dbsloc: PathBuf,
    pub limit: Option<usize>,
    pub stride: usize,
    /// Runs the S6 variants for every n-th case of the run (0 = none).
    pub invariance_every: usize,
    /// Bench JSON of another method on the same set, for S8.
    pub reference: Option<PathBuf>,
}

/// How the CT of a case is presented to the detector (S6 of specs/20 §16.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Variant {
    Original,
    /// Up to 6 voxels removed at the low end of i and 5 at the high end of j, keeping a margin
    /// around every lead (`safe_crop`).
    Crop,
    /// Storage order of i reversed (RAS ↔ LAS), the affine changed to match.
    Las,
    /// CT affine, reconstruction and truth rotated by `ROTATE_DEG` about S.
    Rotate10,
    /// Re-simulated noise-free and without perturbation, the left lead mirroring the right
    /// one (specs/06 §10.7);
    /// the left roll is compared with minus the right roll of the same case.
    Mirror,
}

pub const S6_VARIANTS: [Variant; 4] = [
    Variant::Crop,
    Variant::Las,
    Variant::Rotate10,
    Variant::Mirror,
];
pub const ROTATE_DEG: f64 = 10.0;

impl Variant {
    pub fn name(self) -> &'static str {
        match self {
            Variant::Original => "original",
            Variant::Crop => "crop",
            Variant::Las => "las",
            Variant::Rotate10 => "rotate10",
            Variant::Mirror => "mirror",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LeadResult {
    pub case: String,
    pub variant: Variant,
    pub key: String,
    pub side: String,
    pub model: String,
    pub family: String,
    pub reco_model: String,
    pub factor: String,
    pub envelope: Envelope,
    pub polar_deg: f64,
    /// `None` when the case could not be simulated.
    pub true_roll_deg: Option<f64>,
    pub status: String,
    pub method: Option<String>,
    pub roll_deg: Option<f64>,
    pub error_deg: Option<f64>,
    pub in_interval68: Option<bool>,
    pub in_interval95: Option<bool>,
    pub in_any_candidate95: Option<bool>,
    pub detector_seconds: f64,
    pub perturbation: Option<Perturbation>,
    pub geometry: GeometryOverrides,
}

#[derive(Clone, Debug, Serialize)]
pub struct Verdict {
    pub check: String,
    pub scope: String,
    pub n: usize,
    pub value: String,
    pub pass: Option<bool>,
}

/// Arc from `lo` increasing to `hi` (degrees, may pass ±180°).
pub fn in_arc(x: f64, lo: f64, hi: f64) -> bool {
    (x - lo).rem_euclid(360.0) <= (hi - lo).rem_euclid(360.0)
}

fn pair(v: &Value) -> Option<(f64, f64)> {
    Some((v.get(0)?.as_f64()?, v.get(1)?.as_f64()?))
}

pub struct Score {
    pub status: String,
    pub method: Option<String>,
    pub roll: Option<f64>,
    pub error: Option<f64>,
    pub cover: [Option<bool>; 3],
}

/// 95th-percentile limit of S1 (specs/20 §16.4); also the SenSight mirror check of S6.
pub const S1_P95_LIMIT_DEG: f64 = 8.0;

/// Error recorded for a `resolved` or `ambiguous` side that has no `roll_deg`.
pub const MISSING_ROLL_ERROR_DEG: f64 = 180.0;

/// Reads one side of `meta.orientation` (specs/20 §11) and scores it against the truth.
pub fn score(entry: Option<&Value>, true_roll: f64) -> Score {
    let Some(e) = entry else {
        return Score {
            status: "missing".into(),
            method: None,
            roll: None,
            error: None,
            cover: [None; 3],
        };
    };
    let status = e
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("missing")
        .to_owned();
    let method = e.get("method").and_then(Value::as_str).map(str::to_owned);
    let roll = e.get("roll_deg").and_then(Value::as_f64);
    let error = match roll {
        Some(r) => Some(wrap_deg(r - true_roll)),
        None if status == "resolved" || status == "ambiguous" => Some(MISSING_ROLL_ERROR_DEG),
        None => None,
    };
    let i68 = e
        .get("interval68_deg")
        .and_then(pair)
        .map(|(a, b)| in_arc(true_roll, a, b));
    let i95 = e
        .get("interval95_deg")
        .and_then(pair)
        .map(|(a, b)| in_arc(true_roll, a, b));
    let any = match (e.get("candidates_deg"), e.get("candidate_width95_deg")) {
        (Some(Value::Array(c)), Some(Value::Array(w))) => Some(c.iter().zip(w.iter()).any(
            |(c, w)| match (c.as_f64(), w.as_f64()) {
                (Some(c), Some(w)) => wrap_deg(true_roll - c).abs() <= 0.5 * w,
                _ => false,
            },
        )),
        _ => None,
    };
    Score {
        status,
        method,
        roll,
        error,
        cover: [i68, i95, any],
    }
}

fn run_detector(dbsloc: &Path, dataset: &Path, subject: &str) -> std::result::Result<(), String> {
    let out = Command::new(dbsloc)
        .arg("run")
        .arg(dataset)
        .arg(subject)
        .args([
            "--stages",
            "orientation",
            "--headless",
            "--no-checkreg",
            "--no-scene3d",
            "--log",
            "quiet",
        ])
        .output()
        .map_err(|e| e.to_string())?;
    if out.status.success() {
        return Ok(());
    }
    let text = String::from_utf8_lossy(&out.stderr);
    let tail: String = text.lines().rev().take(5).collect::<Vec<_>>().join(" | ");
    Err(format!("exit {:?}: {tail}", out.status.code()))
}

fn lead_result(spec: &CaseSpec, variant: Variant, key: &str, side: &str) -> LeadResult {
    let model = spec.model;
    LeadResult {
        case: spec.id.clone(),
        variant,
        key: key.to_owned(),
        side: side.to_owned(),
        model: model.catalogue_name().to_owned(),
        family: model.family().to_owned(),
        reco_model: spec.reco_model.unwrap_or(model).catalogue_name().to_owned(),
        factor: spec.factor.clone(),
        envelope: spec.envelope(),
        polar_deg: spec.polar_deg,
        true_roll_deg: None,
        status: String::new(),
        method: None,
        roll_deg: None,
        error_deg: None,
        in_interval68: None,
        in_interval95: None,
        in_any_candidate95: None,
        detector_seconds: 0.0,
        perturbation: None,
        geometry: spec.geometry,
    }
}

/// Both sides of a case that could not be simulated or prepared, as failed results.
pub fn failed(spec: &CaseSpec, variant: Variant, why: &str) -> Vec<LeadResult> {
    [("1", "right"), ("2", "left")]
        .into_iter()
        .map(|(key, side)| LeadResult {
            status: format!("simulation_error: {why}"),
            ..lead_result(spec, variant, key, side)
        })
        .collect()
}

/// Runs the detector on a prepared case and scores both sides.
pub fn evaluate(
    spec: &CaseSpec,
    variant: Variant,
    case: &CaseOutput,
    dbsloc: &Path,
) -> Vec<LeadResult> {
    let t = std::time::Instant::now();
    let ran = run_detector(dbsloc, &case.dataset, &case.subject);
    let secs = t.elapsed().as_secs_f64();
    let reco: Option<Value> = std::fs::read_to_string(&case.reconstruction)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());
    let orientation = reco
        .as_ref()
        .and_then(|r| r.pointer("/meta/orientation").cloned());
    case.truth
        .leads
        .iter()
        .map(|l| {
            let s = match &ran {
                Ok(()) => score(orientation.as_ref().and_then(|o| o.get(&l.key)), l.roll_deg),
                Err(why) => Score {
                    status: format!("detector_error: {why}"),
                    method: None,
                    roll: None,
                    error: None,
                    cover: [None; 3],
                },
            };
            LeadResult {
                model: l.model.clone(),
                family: LeadModel::from_name(&l.model)
                    .map(LeadModel::family)
                    .unwrap_or("unknown")
                    .to_owned(),
                reco_model: l.reco_model.clone(),
                true_roll_deg: Some(l.roll_deg),
                status: s.status,
                method: s.method,
                roll_deg: s.roll,
                error_deg: s.error,
                in_interval68: s.cover[0],
                in_interval95: s.cover[1],
                in_any_candidate95: s.cover[2],
                detector_seconds: secs,
                perturbation: Some(l.perturbation.clone()),
                ..lead_result(spec, variant, &l.key, &l.side)
            }
        })
        .collect()
}

fn copy_dir(src: &Path, dst: &Path) -> Result<()> {
    let read = |path: &Path, source| SimError::Read {
        path: path.to_owned(),
        source,
    };
    let _ = std::fs::remove_dir_all(dst);
    std::fs::create_dir_all(dst).map_err(|source| SimError::Write {
        path: dst.to_owned(),
        source,
    })?;
    for entry in std::fs::read_dir(src).map_err(|e| read(src, e))? {
        let entry = entry.map_err(|e| read(src, e))?;
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if entry.file_type().map_err(|e| read(&from, e))?.is_dir() {
            copy_dir(&from, &to)?;
        } else {
            std::fs::copy(&from, &to).map_err(|source| SimError::Write {
                path: to.clone(),
                source,
            })?;
        }
    }
    Ok(())
}

fn voxel_to_world(a: &[[f64; 4]; 3], v: [f64; 3]) -> V3 {
    [0, 1, 2].map(|r| a[r][0] * v[0] + a[r][1] * v[1] + a[r][2] * v[2] + a[r][3])
}

/// The same image with `lo` voxels removed at the low end of i and `hi` at the high end of j.
pub fn crop(n: &NiftiI16, lo: usize, hi: usize) -> NiftiI16 {
    let [nx, ny, nz] = n.dims;
    let (mx, my) = (nx.saturating_sub(lo), ny.saturating_sub(hi));
    let mut data = Vec::with_capacity(mx * my * nz);
    for k in 0..nz {
        for j in 0..my {
            let row = (k * ny + j) * nx + lo;
            data.extend_from_slice(&n.data[row..row + mx]);
        }
    }
    let mut affine = n.affine;
    let o = voxel_to_world(&n.affine, [lo as f64, 0.0, 0.0]);
    for (r, v) in o.iter().enumerate() {
        affine[r][3] = *v;
    }
    NiftiI16 {
        dims: [mx, my, nz],
        affine,
        data,
    }
}

fn invert_affine(a: &[[f64; 4]; 3]) -> [[f64; 4]; 3] {
    let m = |r: usize, c: usize| a[r][c];
    let det = m(0, 0) * (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1))
        - m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0))
        + m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0));
    let mut inv = [[0.0; 4]; 3];
    for (r, row) in inv.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().take(3).enumerate() {
            let (r1, r2) = ((c + 1) % 3, (c + 2) % 3);
            let (c1, c2) = ((r + 1) % 3, (r + 2) % 3);
            *v = (m(r1, c1) * m(r2, c2) - m(r1, c2) * m(r2, c1)) / det;
        }
        row[3] = -(0..3).map(|c| row[c] * a[c][3]).sum::<f64>();
    }
    inv
}

/// Margin kept around a lead (mm in the slice plane): 6 mm widened by the lead's tilt
/// against the slices.
pub const CROP_KEEP_MM: f64 = 6.0;

/// The S6 crop: up to 6 voxels removed at the low end of i and 5 at the high end of j, but
/// every lead keeps `CROP_KEEP_MM / cos α` plus one voxel around its axis from the tip to
/// the top of its marker (α = tilt of the lead against the slice normal), so no lead's metal
/// is cut away.
pub fn safe_crop(n: &NiftiI16, leads: &[LeadTruth]) -> NiftiI16 {
    let a = &n.affine;
    let col = |c: usize| [a[0][c], a[1][c], a[2][c]];
    let spacing = [0, 1].map(|c| dot(col(c), col(c)).sqrt());
    let normal = unit(cross(col(0), col(1)));
    let inv = invert_affine(a);
    let (mut i_min, mut j_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for l in leads {
        let margin = CROP_KEEP_MM / dot(l.axis, normal).abs().max(0.1);
        for s in 0..=40 {
            let f = f64::from(s) / 40.0;
            let p = add(scale(l.apex, 1.0 - f), scale(l.top, f));
            let v = voxel_to_world(&inv, p);
            i_min = i_min.min(v[0] - margin / spacing[0] - 1.0);
            j_max = j_max.max(v[1] + margin / spacing[1] + 1.0);
        }
    }
    let ny = n.dims[1] as f64;
    let lo = if i_min.is_finite() {
        (i_min + 1e-9).floor().clamp(0.0, 6.0)
    } else {
        0.0
    };
    let hi = if j_max.is_finite() {
        (ny - 1.0 - (j_max - 1e-9).ceil()).clamp(0.0, 5.0)
    } else {
        0.0
    };
    crop(n, lo as usize, hi as usize)
}

/// The same image with the storage order of i reversed.
pub fn flip_i(n: &NiftiI16) -> NiftiI16 {
    let [nx, ny, nz] = n.dims;
    let mut data = Vec::with_capacity(n.data.len());
    for row in 0..ny * nz {
        data.extend(n.data[row * nx..(row + 1) * nx].iter().rev());
    }
    let mut affine = n.affine;
    let o = voxel_to_world(&n.affine, [(nx - 1) as f64, 0.0, 0.0]);
    for r in 0..3 {
        affine[r][0] = -n.affine[r][0];
        affine[r][3] = o[r];
    }
    NiftiI16 {
        dims: n.dims,
        affine,
        data,
    }
}

fn rotate_s(p: V3, deg: f64) -> V3 {
    let (s, c) = deg.to_radians().sin_cos();
    [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]]
}

/// World rotated by `deg` about S (counter-clockwise seen from above): the roll grows by `deg`.
pub fn rotate_affine(a: &[[f64; 4]; 3], deg: f64) -> [[f64; 4]; 3] {
    let mut out = *a;
    for c in 0..4 {
        let col = rotate_s([a[0][c], a[1][c], a[2][c]], deg);
        for r in 0..3 {
            out[r][c] = col[r];
        }
    }
    out
}

fn rotate_triplets(v: &mut Value, deg: f64) {
    match v {
        Value::Array(items) if items.len() == 3 && items.iter().all(Value::is_number) => {
            let p = [0, 1, 2].map(|i| items[i].as_f64().unwrap_or(0.0));
            *v = json!(rotate_s(p, deg));
        }
        Value::Array(items) => items.iter_mut().for_each(|x| rotate_triplets(x, deg)),
        Value::Object(map) => map.values_mut().for_each(|x| rotate_triplets(x, deg)),
        _ => {}
    }
}

fn read_json(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path).map_err(|source| SimError::Read {
        path: path.to_owned(),
        source,
    })?;
    serde_json::from_str(&text).map_err(|source| SimError::Json {
        path: path.to_owned(),
        source,
    })
}

fn write_json(path: &Path, v: &Value) -> Result<()> {
    let text = serde_json::to_string_pretty(v).map_err(|source| SimError::Json {
        path: path.to_owned(),
        source,
    })?;
    std::fs::write(path, text).map_err(|source| SimError::Write {
        path: path.to_owned(),
        source,
    })
}

/// Prepares an S6 variant of a simulated case (before the detector has run on it).
pub fn make_variant(
    spec: &CaseSpec,
    variant: Variant,
    original: &CaseOutput,
    out: &Path,
) -> Result<CaseOutput> {
    if variant == Variant::Mirror {
        let mirrored = CaseSpec {
            id: format!("{}-mirror", spec.id),
            mirror_pair: true,
            perturbation: crate::geometry::PerturbScale::None,
            protocol: crate::scanner::Protocol {
                i0: None,
                ..spec.protocol.clone()
            },
            ..spec.clone()
        };
        return simulate_case(&mirrored, out);
    }
    let dataset = original
        .dataset
        .with_file_name(format!("{}-{}", spec.id, variant.name()));
    copy_dir(&original.dataset, &dataset)?;
    let moved = |p: &Path| {
        p.strip_prefix(&original.dataset)
            .map_or_else(|_| p.to_owned(), |r| dataset.join(r))
    };
    let ct = moved(&original.ct);
    let reconstruction = moved(&original.reconstruction);
    let bytes = std::fs::read(&ct).map_err(|source| SimError::Read {
        path: ct.clone(),
        source,
    })?;
    let image = nifti::decode_i16(&bytes).ok_or_else(|| SimError::InvalidCase {
        case: spec.id.clone(),
        why: format!("cannot decode {}", ct.display()),
    })?;
    let mut truth = original.truth.clone();
    let image = match variant {
        Variant::Crop => safe_crop(&image, &truth.leads),
        Variant::Las => flip_i(&image),
        _ => {
            let mut reco = read_json(&reconstruction)?;
            if let Some(native) = reco.get_mut("native") {
                rotate_triplets(native, ROTATE_DEG);
            }
            write_json(&reconstruction, &reco)?;
            for l in &mut truth.leads {
                for p in [
                    &mut l.head,
                    &mut l.tail,
                    &mut l.apex,
                    &mut l.top,
                    &mut l.axis,
                    &mut l.segment_a_direction,
                    &mut l.reco_head,
                    &mut l.reco_tail,
                ] {
                    *p = rotate_s(*p, ROTATE_DEG);
                }
                l.roll_deg = wrap_deg(l.roll_deg + ROTATE_DEG);
                l.azimuth_deg = wrap_deg(l.azimuth_deg + ROTATE_DEG);
            }
            NiftiI16 {
                affine: rotate_affine(&image.affine, ROTATE_DEG),
                ..image
            }
        }
    };
    nifti::write_i16(
        &ct,
        image.dims,
        &image.affine,
        &image.data,
        "dbsloc-ctsim synthetic CT",
    )?;
    truth.affine = image.affine;
    let tj = serde_json::to_value(&truth).map_err(|source| SimError::Json {
        path: dataset.join("truth.json"),
        source,
    })?;
    write_json(&dataset.join("truth.json"), &tj)?;
    Ok(CaseOutput {
        dataset,
        subject: original.subject.clone(),
        ct,
        reconstruction,
        truth,
    })
}

fn frac(n: usize, d: usize) -> f64 {
    if d == 0 {
        f64::NAN
    } else {
        n as f64 / d as f64
    }
}

fn percentile(mut v: Vec<f64>, q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    let pos = q * (v.len() - 1) as f64;
    let i = pos.floor() as usize;
    let j = (i + 1).min(v.len() - 1);
    v[i] + (pos - i as f64) * (v[j] - v[i])
}

fn verdict(check: &str, scope: &str, n: usize, value: String, pass: bool) -> Verdict {
    Verdict {
        check: check.into(),
        scope: scope.into(),
        n,
        value: if n > 0 { value } else { "–".into() },
        pass: (n > 0).then_some(pass),
    }
}

fn estimated(r: &LeadResult) -> bool {
    r.status == "resolved" || r.status == "ambiguous"
}

fn report(check: &str, scope: &str, n: usize, value: String) -> Verdict {
    Verdict {
        check: check.into(),
        scope: scope.into(),
        n,
        value: if n > 0 { value } else { "–".into() },
        pass: None,
    }
}

fn pearson(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    if xs.len() < 3 {
        return f64::NAN;
    }
    let (mx, my) = (xs.iter().sum::<f64>() / n, ys.iter().sum::<f64>() / n);
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (x, y) in xs.iter().zip(ys) {
        sxy += (x - mx) * (y - my);
        sxx += (x - mx).powi(2);
        syy += (y - my).powi(2);
    }
    sxy / (sxx * syy).sqrt()
}

fn slope(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    if xs.len() < 3 {
        return f64::NAN;
    }
    let (mx, my) = (xs.iter().sum::<f64>() / n, ys.iter().sum::<f64>() / n);
    let sxy: f64 = xs.iter().zip(ys).map(|(x, y)| (x - mx) * (y - my)).sum();
    let sxx: f64 = xs.iter().map(|x| (x - mx).powi(2)).sum();
    sxy / sxx
}

/// S6: the roll of each variant against the unmodified case (the rotated case against
/// roll + 10°). Mirror: the left roll against minus the right roll of the same case; for the
/// chiral SenSight leads both errors within the S1 95th-percentile limit instead.
fn invariance(all: &[LeadResult]) -> Vec<Verdict> {
    let originals: HashMap<(&str, &str), &LeadResult> = all
        .iter()
        .filter(|r| r.variant == Variant::Original && r.family != "ring")
        .map(|r| ((r.case.as_str(), r.key.as_str()), r))
        .collect();
    let mirror_right: HashMap<&str, &LeadResult> = all
        .iter()
        .filter(|r| r.variant == Variant::Mirror && r.key == "1" && r.family != "ring")
        .map(|r| (r.case.as_str(), r))
        .collect();
    let mut out = Vec::new();
    for v in S6_VARIANTS {
        let (mut n, mut ok, mut worst) = (0usize, 0usize, 0.0f64);
        let mut worst_accuracy = f64::NAN;
        for r in all.iter().filter(|r| r.variant == v) {
            if v == Variant::Mirror && r.key == "2" && r.family == "sensight" {
                let Some(right) = mirror_right.get(r.case.as_str()) else {
                    continue;
                };
                let error = |x: &LeadResult| Some(wrap_deg(x.roll_deg? - x.true_roll_deg?));
                n += 1;
                let d = match (error(r), error(right)) {
                    (Some(el), Some(er)) => el.abs().max(er.abs()),
                    _ => 180.0,
                };
                worst_accuracy = worst_accuracy.max(d);
                if d <= S1_P95_LIMIT_DEG {
                    ok += 1;
                }
                continue;
            }
            let reference = match (v, r.key.as_str()) {
                (Variant::Mirror, "2") => mirror_right
                    .get(r.case.as_str())
                    .map(|o| o.roll_deg.map_or(f64::NAN, |x| -x)),
                (Variant::Mirror, _) => None,
                _ => originals
                    .get(&(r.case.as_str(), r.key.as_str()))
                    .and_then(|o| o.roll_deg),
            };
            let Some(reference) = reference else {
                continue;
            };
            let expected = if v == Variant::Rotate10 {
                reference + ROTATE_DEG
            } else {
                reference
            };
            n += 1;
            let d = match r.roll_deg {
                Some(x) if expected.is_finite() => wrap_deg(x - expected).abs(),
                _ => 180.0,
            };
            worst = worst.max(d);
            if d <= 1.0 {
                ok += 1;
            }
        }
        let scope = if v == Variant::Mirror {
            format!("mirror (noise-free): left roll within 1° of minus the right roll; SenSight: both errors within {S1_P95_LIMIT_DEG}°")
        } else {
            format!("{}: roll within 1° of the unmodified case", v.name())
        };
        out.push(verdict(
            "S6",
            &scope,
            n,
            if worst_accuracy.is_nan() {
                format!("{ok}/{n}, worst {worst:.2}°")
            } else {
                format!("{ok}/{n}, worst {worst:.2}°, SenSight worst error {worst_accuracy:.2}°")
            },
            ok == n,
        ));
    }
    out
}

type Getter = fn(&Perturbation) -> f64;

/// S7: sensitivity of the error to each perturbation and to each geometry factor.
fn sensitivity(directional: &[&LeadResult]) -> Vec<Verdict> {
    let est: Vec<(&LeadResult, f64, &Perturbation)> = directional
        .iter()
        .filter(|r| estimated(r))
        .filter_map(|r| Some((*r, r.error_deg?, r.perturbation.as_ref()?)))
        .collect();
    let mut out = Vec::new();
    let scalars: [(&str, Getter); 5] = [
        ("diameter_mm", |p| p.diameter_mm),
        ("marker_arc_deg", |p| p.marker_arc_deg),
        ("marker_axial_mm", |p| p.marker_axial_mm),
        ("marker_align_deg", |p| p.marker_align_deg),
        ("marker_length_mm", |p| p.marker_length_mm),
    ];
    for (name, get) in scalars {
        let xs: Vec<f64> = est.iter().map(|e| get(e.2)).collect();
        let signed: Vec<f64> = est.iter().map(|e| e.1).collect();
        let unsigned: Vec<f64> = est.iter().map(|e| e.1.abs()).collect();
        let ax: Vec<f64> = xs.iter().map(|x| x.abs()).collect();
        out.push(report(
            "S7",
            &format!("perturbation {name}: slope of the error, r(|error|, |value|)"),
            xs.len(),
            format!(
                "{:.3} °/unit, r = {:.3}",
                slope(&xs, &signed),
                pearson(&ax, &unsigned)
            ),
        ));
    }
    let mut factors: Vec<&str> = directional.iter().map(|r| r.factor.as_str()).collect();
    factors.sort_unstable();
    factors.dedup();
    for f in factors {
        let errs: Vec<f64> = est
            .iter()
            .filter(|e| e.0.factor == f)
            .map(|e| e.1.abs())
            .collect();
        let m = errs.iter().sum::<f64>() / errs.len().max(1) as f64;
        out.push(report(
            "S7",
            &format!("factor {f}: mean error"),
            errs.len(),
            format!("{m:.2}°"),
        ));
    }
    out
}

/// S8: this run against a reference run of another method, on the leads both have.
fn comparison(directional: &[&LeadResult], reference: &[LeadResult]) -> Vec<Verdict> {
    let by_key: HashMap<(&str, &str), &LeadResult> = reference
        .iter()
        .filter(|r| r.variant == Variant::Original)
        .map(|r| ((r.case.as_str(), r.key.as_str()), r))
        .collect();
    let pairs: Vec<(&LeadResult, &LeadResult)> = directional
        .iter()
        .filter_map(|r| Some((*r, *by_key.get(&(r.case.as_str(), r.key.as_str()))?)))
        .collect();
    let method = |rs: &mut dyn Iterator<Item = &LeadResult>| {
        let mut m: Vec<String> = rs.filter_map(|r| r.method.clone()).collect();
        m.sort_unstable();
        m.dedup();
        if m.is_empty() {
            "unknown".to_owned()
        } else {
            m.join("+")
        }
    };
    let this = method(&mut pairs.iter().map(|p| p.0));
    let other = method(&mut pairs.iter().map(|p| p.1));
    let resolved_this = frac(
        pairs.iter().filter(|p| p.0.status == "resolved").count(),
        pairs.len(),
    );
    let resolved_other = frac(
        pairs.iter().filter(|p| p.1.status == "resolved").count(),
        pairs.len(),
    );
    let both: Vec<(f64, f64)> = pairs
        .iter()
        .filter(|p| estimated(p.0) && estimated(p.1))
        .filter_map(|p| Some((p.0.error_deg?.abs(), p.1.error_deg?.abs())))
        .collect();
    let mean =
        |f: fn(&(f64, f64)) -> f64| both.iter().map(f).sum::<f64>() / both.len().max(1) as f64;
    vec![
        report(
            "S8",
            &format!("resolved fraction, {this} / {other}"),
            pairs.len(),
            format!("{resolved_this:.3} / {resolved_other:.3}"),
        ),
        report(
            "S8",
            &format!("mean error where both estimate, {this} / {other}"),
            both.len(),
            format!("{:.2}° / {:.2}°", mean(|e| e.0), mean(|e| e.1)),
        ),
    ]
}

fn curved_pieces(r: &LeadResult) -> bool {
    r.geometry.sensight_pieces == Some(PieceShape::Curved90)
}

/// The SenSight piece-shape variants side by side: the curved 90° pieces of the real-CT
/// evidence are kept out of S1-S8 and reported here only, against the manual-derived pieces
/// at the same polar angles.
fn piece_shapes(original: &[&LeadResult]) -> Vec<Verdict> {
    let polars: Vec<f64> = original
        .iter()
        .filter(|r| curved_pieces(r))
        .map(|r| r.polar_deg)
        .collect();
    let mut out = Vec::new();
    for (name, curved) in [("manual", false), ("curved 90", true)] {
        let leads: Vec<&LeadResult> = original
            .iter()
            .copied()
            .filter(|r| r.family == "sensight" && curved_pieces(r) == curved)
            .filter(|r| polars.iter().any(|p| (p - r.polar_deg).abs() < 1e-9))
            .collect();
        if leads.is_empty() {
            continue;
        }
        let resolved = leads.iter().filter(|r| r.status == "resolved").count();
        let errs: Vec<f64> = leads
            .iter()
            .filter(|r| estimated(r))
            .filter_map(|r| r.error_deg.map(f64::abs))
            .collect();
        let m = errs.iter().sum::<f64>() / errs.len().max(1) as f64;
        out.push(report(
            "pieces",
            &format!("SenSight pieces {name}: resolved fraction, mean error"),
            leads.len(),
            format!(
                "{:.3}, {m:.2}° (n = {})",
                frac(resolved, leads.len()),
                errs.len()
            ),
        ));
    }
    out
}

/// Acceptance verdicts of specs/20 §16.4 (S1–S8) over the leads scored.
pub fn verdicts(all: &[LeadResult], reference: Option<&[LeadResult]>) -> Vec<Verdict> {
    let original: Vec<&LeadResult> = all
        .iter()
        .filter(|r| r.variant == Variant::Original)
        .collect();
    let results: Vec<&LeadResult> = original
        .iter()
        .copied()
        .filter(|r| !curved_pieces(r))
        .collect();
    let directional: Vec<&LeadResult> = results
        .iter()
        .copied()
        .filter(|r| r.family != "ring")
        .collect();
    let mut out = Vec::new();
    let core: Vec<&LeadResult> = directional
        .iter()
        .copied()
        .filter(|r| r.envelope == Envelope::Core)
        .collect();
    let resolved = core.iter().filter(|r| r.status == "resolved").count();
    out.push(verdict(
        "S1",
        "core: resolved fraction",
        core.len(),
        format!("{:.3}", frac(resolved, core.len())),
        frac(resolved, core.len()) >= 0.90,
    ));
    for (fam, lim) in [("boston", 3.0), ("abbott", 3.0), ("sensight", 4.0)] {
        let errs: Vec<f64> = core
            .iter()
            .filter(|r| r.family == fam && estimated(r))
            .filter_map(|r| r.error_deg.map(f64::abs))
            .collect();
        let m = errs.iter().sum::<f64>() / errs.len().max(1) as f64;
        out.push(verdict(
            "S1",
            &format!("core {fam}: mean error"),
            errs.len(),
            format!("{m:.2}°"),
            m <= lim,
        ));
    }
    let errs: Vec<f64> = core
        .iter()
        .filter(|r| estimated(r))
        .filter_map(|r| r.error_deg.map(f64::abs))
        .collect();
    let p95 = percentile(errs.clone(), 0.95);
    out.push(verdict(
        "S1",
        "core: 95th percentile",
        errs.len(),
        format!("{p95:.2}°"),
        p95 <= S1_P95_LIMIT_DEG,
    ));
    let big = errs.iter().filter(|e| **e > 45.0).count();
    out.push(verdict(
        "S1",
        "core: errors > 45°",
        errs.len(),
        format!("{:.4}", frac(big, errs.len())),
        frac(big, errs.len()) <= 0.005,
    ));
    let ext: Vec<f64> = directional
        .iter()
        .filter(|r| r.envelope == Envelope::Extended && estimated(r))
        .filter_map(|r| r.error_deg.map(f64::abs))
        .collect();
    let m = ext.iter().sum::<f64>() / ext.len().max(1) as f64;
    out.push(verdict(
        "S2",
        "extended: mean error",
        ext.len(),
        format!("{m:.2}°"),
        m <= 6.0,
    ));
    let big = ext.iter().filter(|e| **e > 45.0).count();
    out.push(verdict(
        "S2",
        "extended: errors > 45°",
        ext.len(),
        format!("{:.4}", frac(big, ext.len())),
        frac(big, ext.len()) <= 0.02,
    ));
    let outside: Vec<&LeadResult> = directional
        .iter()
        .copied()
        .filter(|r| r.envelope == Envelope::Outside)
        .collect();
    let wrong = outside
        .iter()
        .filter(|r| r.status == "resolved" && r.error_deg.is_some_and(|e| e.abs() > 30.0))
        .count();
    out.push(verdict(
        "S3",
        "outside: resolved with error > 30°",
        outside.len(),
        format!("{:.4}", frac(wrong, outside.len())),
        frac(wrong, outside.len()) <= 0.01,
    ));
    for env in [Envelope::Core, Envelope::Extended] {
        for fam in ["boston", "abbott", "sensight"] {
            let set: Vec<&LeadResult> = directional
                .iter()
                .copied()
                .filter(|r| r.envelope == env && r.family == fam && estimated(r))
                .collect();
            let c95: Vec<bool> = set.iter().filter_map(|r| r.in_interval95).collect();
            let c68: Vec<bool> = set.iter().filter_map(|r| r.in_interval68).collect();
            let f95 = frac(c95.iter().filter(|b| **b).count(), c95.len());
            let f68 = frac(c68.iter().filter(|b| **b).count(), c68.len());
            out.push(verdict(
                "S4",
                &format!("{env:?} {fam}: coverage 95 % / 68 %").to_lowercase(),
                c95.len().min(c68.len()),
                format!("{f95:.3} / {f68:.3}"),
                (0.90..=0.98).contains(&f95) && (0.60..=0.76).contains(&f68),
            ));
        }
    }
    let amb: Vec<bool> = directional
        .iter()
        .filter(|r| r.status == "ambiguous")
        .filter_map(|r| r.in_any_candidate95)
        .collect();
    let fa = frac(amb.iter().filter(|b| **b).count(), amb.len());
    out.push(verdict(
        "S4",
        "ambiguous: truth in some candidate's 95 % interval",
        amb.len(),
        format!("{fa:.3}"),
        fa >= 0.95,
    ));
    let null: Vec<&LeadResult> = results
        .iter()
        .copied()
        .filter(|r| r.reco_model != r.model)
        .collect();
    let low = null.iter().filter(|r| r.status == "low_signal").count();
    out.push(verdict(
        "S5",
        "null (forced model): low_signal",
        null.len(),
        format!("{:.3}", frac(low, null.len())),
        frac(low, null.len()) >= 0.99,
    ));
    let kept: Vec<LeadResult> = all.iter().filter(|r| !curved_pieces(r)).cloned().collect();
    out.extend(invariance(&kept));
    out.extend(sensitivity(&directional));
    if let Some(reference) = reference {
        out.extend(comparison(&directional, reference));
    }
    out.extend(piece_shapes(&original));
    out
}

pub fn markdown(set: &str, results: &[LeadResult], verdicts: &[Verdict]) -> String {
    let mut s = format!("# dbsloc-ctsim bench: set `{set}`\n\n## Verdicts (specs/20 §16.4)\n\n| Check | Scope | n | Value | Result |\n|---|---|---|---|---|\n");
    for v in verdicts {
        let r = match v.pass {
            Some(true) => "pass",
            Some(false) => "FAIL",
            None => "no data",
        };
        s.push_str(&format!(
            "| {} | {} | {} | {} | {} |\n",
            v.check, v.scope, v.n, v.value, r
        ));
    }
    s.push_str(&format!("\nA `resolved` or `ambiguous` side without `roll_deg` counts as an error of {MISSING_ROLL_ERROR_DEG}°.\n"));
    s.push_str("\n## Leads\n\n| Case | Variant | Side | Model | Factor | Envelope | Polar | True roll | Status | Method | Roll | Error |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n");
    let f = |x: Option<f64>| x.map_or("–".to_owned(), |v| format!("{v:.1}"));
    for r in results {
        s.push_str(&format!(
            "| {} | {} | {} | {} | {} | {:?} | {:.0} | {} | {} | {} | {} | {} |\n",
            r.case,
            r.variant.name(),
            r.side,
            r.model,
            r.factor,
            r.envelope,
            r.polar_deg,
            f(r.true_roll_deg),
            r.status,
            r.method.as_deref().unwrap_or("–"),
            f(r.roll_deg),
            f(r.error_deg)
        ));
    }
    s
}

pub fn run(opts: &Options) -> Result<(Vec<LeadResult>, Vec<Verdict>)> {
    let cases = crate::sets::by_name(&opts.set)?;
    let stride = opts.stride.max(1);
    let chosen: Vec<CaseSpec> = cases
        .into_iter()
        .step_by(stride)
        .take(opts.limit.unwrap_or(usize::MAX))
        .collect();
    let reference: Option<Vec<LeadResult>> = match &opts.reference {
        Some(path) => {
            let v = read_json(path)?;
            for (key, want) in [("set", opts.set.as_str()), ("version", VERSION)] {
                let got = v.get(key).and_then(Value::as_str).unwrap_or("none");
                if got != want {
                    return Err(SimError::Reference {
                        path: path.clone(),
                        why: format!("{key} {got}, this run {want}"),
                    });
                }
            }
            let leads = v.get("leads").cloned().unwrap_or(Value::Null);
            Some(
                serde_json::from_value(leads).map_err(|source| SimError::Json {
                    path: path.clone(),
                    source,
                })?,
            )
        }
        None => None,
    };
    let mut results = Vec::new();
    for (i, spec) in chosen.iter().enumerate() {
        let case = match simulate_case(spec, &opts.out) {
            Ok(c) => c,
            Err(e) => {
                results.extend(failed(spec, Variant::Original, &e.to_string()));
                continue;
            }
        };
        let mut variants = Vec::new();
        if opts.invariance_every > 0 && i % opts.invariance_every == 0 {
            for v in S6_VARIANTS {
                variants.push((v, make_variant(spec, v, &case, &opts.out)));
            }
        }
        results.extend(evaluate(spec, Variant::Original, &case, &opts.dbsloc));
        for (v, prepared) in variants {
            match prepared {
                Ok(c) => results.extend(evaluate(spec, v, &c, &opts.dbsloc)),
                Err(e) => results.extend(failed(spec, v, &e.to_string())),
            }
        }
    }
    let v = verdicts(&results, reference.as_deref());
    let json_path = opts.out.join(format!("bench-{}.json", opts.set));
    let text = serde_json::to_string_pretty(
        &json!({"set": opts.set, "version": VERSION, "verdicts": v, "leads": results}),
    )
    .map_err(|source| SimError::Json {
        path: json_path.clone(),
        source,
    })?;
    std::fs::write(&json_path, text).map_err(|source| SimError::Write {
        path: json_path.clone(),
        source,
    })?;
    let md_path = opts.out.join(format!("bench-{}.md", opts.set));
    std::fs::write(&md_path, markdown(&opts.set, &results, &v)).map_err(|source| {
        SimError::Write {
            path: md_path.clone(),
            source,
        }
    })?;
    Ok((results, v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arcs_and_scores() {
        assert!(in_arc(175.0, 170.0, -170.0));
        assert!(!in_arc(0.0, 170.0, -170.0));
        let e = json!({"status": "resolved", "roll_deg": 178.0, "interval95_deg": [170.0, -170.0],
            "candidates_deg": [178.0, -2.0], "candidate_width95_deg": [20.0, 20.0]});
        let s = score(Some(&e), -179.0);
        assert_eq!(s.status, "resolved");
        assert_eq!(s.roll, Some(178.0));
        assert!((s.error.unwrap_or(0.0) + 3.0).abs() < 1e-9);
        assert_eq!(s.cover[1], Some(true));
        assert_eq!(s.cover[2], Some(true));
        let bare = score(Some(&json!({"status": "ambiguous"})), 10.0);
        assert_eq!(bare.error, Some(MISSING_ROLL_ERROR_DEG));
        let low = score(Some(&json!({"status": "low_signal"})), 10.0);
        assert_eq!(low.error, None);
    }

    fn image() -> NiftiI16 {
        NiftiI16 {
            dims: [7, 5, 3],
            affine: [
                [-0.5, 0.0, 0.0, 10.0],
                [0.0, 0.4, 0.1, -3.0],
                [0.0, 0.0, 1.0, 2.0],
            ],
            data: (0..105).map(|v| v as i16).collect(),
        }
    }

    fn value_at(n: &NiftiI16, p: V3) -> Option<i16> {
        let [nx, ny, nz] = n.dims;
        (0..n.data.len()).find_map(|idx| {
            let v = [
                (idx % nx) as f64,
                ((idx / nx) % ny) as f64,
                (idx / (nx * ny)) as f64,
            ];
            let w = voxel_to_world(&n.affine, v);
            ((w[0] - p[0]).abs() + (w[1] - p[1]).abs() + (w[2] - p[2]).abs() < 1e-9
                && idx < nx * ny * nz)
                .then(|| n.data[idx])
        })
    }

    fn vertical_lead(x: f64, y: f64) -> LeadTruth {
        let p = [x, y, 0.0];
        LeadTruth {
            key: "1".into(),
            side: "right".into(),
            model: String::new(),
            reco_model: String::new(),
            theta_deg: 0.0,
            roll_deg: 0.0,
            polar_deg: 0.0,
            azimuth_deg: 0.0,
            head: p,
            tail: p,
            apex: p,
            top: [x, y, 2.0],
            axis: [0.0, 0.0, 1.0],
            segment_a_direction: [0.0, 1.0, 0.0],
            reco_head: p,
            reco_tail: p,
            perturbation: Perturbation::default(),
        }
    }

    #[test]
    fn safe_crop_keeps_a_margin_around_every_lead() {
        let n = NiftiI16 {
            dims: [30, 30, 3],
            affine: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            data: vec![0; 2700],
        };
        let near = safe_crop(&n, &[vertical_lead(8.0, 21.0), vertical_lead(15.0, 15.0)]);
        assert_eq!(
            near.dims,
            [29, 29, 3],
            "7 voxels kept below i = 8 and above j = 21"
        );
        let far = safe_crop(&n, &[vertical_lead(15.0, 15.0)]);
        assert_eq!(far.dims, [24, 25, 3]);
        let mut tilted = vertical_lead(10.0, 15.0);
        tilted.axis = [0.6, 0.0, 0.8];
        assert_eq!(
            safe_crop(&n, &[tilted]).dims[0],
            29,
            "6 / 0.8 + 1 = 8.5 voxels kept"
        );
    }

    #[test]
    fn crop_and_flip_keep_every_voxel_in_place() {
        let n = image();
        for m in [crop(&n, 2, 1), flip_i(&n)] {
            for (idx, v) in m.data.iter().enumerate() {
                let [nx, ny, _] = m.dims;
                let p = voxel_to_world(
                    &m.affine,
                    [
                        (idx % nx) as f64,
                        ((idx / nx) % ny) as f64,
                        (idx / (nx * ny)) as f64,
                    ],
                );
                assert_eq!(value_at(&n, p), Some(*v));
            }
        }
        assert!(flip_i(&n).affine[0][0] > 0.0);
        let r = rotate_affine(&n.affine, 90.0);
        assert!((r[1][0] + 0.5).abs() < 1e-12 && (r[0][3] - 3.0).abs() < 1e-12);
    }

    fn lead(case: &str, variant: Variant, key: &str, roll: Option<f64>) -> LeadResult {
        let spec = crate::sets::quick().remove(0);
        LeadResult {
            case: case.into(),
            status: "resolved".into(),
            roll_deg: roll,
            error_deg: Some(0.0),
            true_roll_deg: Some(0.0),
            ..lead_result(&spec, variant, key, "right")
        }
    }

    #[test]
    fn invariance_compares_each_variant_with_its_expected_roll() {
        let all = vec![
            lead("a", Variant::Original, "1", Some(40.0)),
            lead("a", Variant::Original, "2", Some(-120.0)),
            lead("a", Variant::Crop, "1", Some(40.5)),
            lead("a", Variant::Crop, "2", Some(-121.5)),
            lead("a", Variant::Rotate10, "1", Some(50.2)),
            lead("a", Variant::Rotate10, "2", Some(-110.0)),
            lead("a", Variant::Mirror, "1", Some(39.6)),
            lead("a", Variant::Mirror, "2", Some(-40.3)),
            lead("a", Variant::Las, "1", None),
            lead("b", Variant::Original, "1", Some(10.0)),
            lead("b", Variant::Mirror, "1", None),
            lead("b", Variant::Mirror, "2", Some(-10.0)),
        ];
        let v = invariance(&all);
        let get = |name: &str| v.iter().find(|x| x.scope.starts_with(name)).unwrap();
        assert_eq!(get("crop").pass, Some(false));
        assert_eq!(get("rotate10").pass, Some(true));
        assert_eq!(get("mirror").n, 2);
        assert_eq!(
            get("mirror").pass,
            Some(false),
            "a mirror case without the right roll fails"
        );
        assert_eq!(
            get("las").pass,
            Some(false),
            "a variant without a roll fails"
        );
        let sensight = |key: &str, roll: f64, truth: f64| LeadResult {
            family: "sensight".into(),
            true_roll_deg: Some(truth),
            ..lead("s", Variant::Mirror, key, Some(roll))
        };
        let chiral = vec![sensight("1", 33.0, 30.0), sensight("2", -27.5, -30.0)];
        let v = invariance(&chiral);
        let m = v.iter().find(|x| x.scope.starts_with("mirror")).unwrap();
        assert_eq!((m.n, m.pass), (1, Some(true)), "errors 3.0 and 2.5");
        let off = vec![sensight("1", 39.0, 30.0), sensight("2", -30.0, -30.0)];
        let v = invariance(&off);
        let m = v.iter().find(|x| x.scope.starts_with("mirror")).unwrap();
        assert_eq!(m.pass, Some(false), "right error 9° above the limit");
    }
}

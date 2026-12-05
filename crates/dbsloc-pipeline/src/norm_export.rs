// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;
use serde::Serialize;
use serde_json::{json, Map, Value};

use fastwarp_reg::dense_field::compose_field;
use fastwarp_reg::grid::Grid;
use fastwarp_reg::transform::field_nifti::write_field_nifti;
use fastwarp_reg::transform::DisplacementField;
use fastwarp_reg::{lps_to_ras, ras_to_lps};

use crate::bids::Subject;
use crate::derivatives;
use crate::error::{PipelineError, PipelineResult};
use crate::norm_refine::{
    fail, file_sha, norm_files, now, read_chain, read_record, record_bytes, template_grid,
    Correction, Frame, Record, RefineState, FIELD_SPACING_DEFAULT_MM, RECORD_VERSION,
    STIFFNESS_DEFAULT,
};
use crate::options::RunOptions;
use crate::outputs::Staged;

pub const LEADDBS_ANTS_METHOD: &str = "ANTs (Avants 2008)";
pub const DBSLOC_METHOD_KEY: &str = "dbsloc_method";
pub const DBSLOC_NORM_METHOD: &str = "ants_syn";
pub const LEADDBS_DEFAULT_RADIUS_MM: f64 = 15.0;
pub const PAIR_FAILED_MM: f64 = 0.1;
const HARDENED_MM: f64 = 1e-6;
const FIXED_POINT_LABEL: &str = "fixed point";
const MARKUPS_SCHEMA: &str = "https://raw.githubusercontent.com/slicer/slicer/master/Modules/Loadable/Markups/Resources/Schema/markups-schema-v1.0.3.json#";
const SOURCE: &str = "source.json";
const TARGET: &str = "target.json";
const INFO: &str = "info.json";

pub fn recorded_norm_method(rec: &Value) -> Option<&str> {
    rec.get(DBSLOC_METHOD_KEY)
        .and_then(Value::as_str)
        .or_else(|| rec.get("method").and_then(Value::as_str))
}

#[derive(Debug, Clone, Serialize)]
pub struct ExportReport {
    pub forward: PathBuf,
    pub inverse: PathBuf,
    pub template_reference: PathBuf,
    pub anchor_reference: PathBuf,
    pub refined: bool,
    pub corrections: usize,
    pub warpdrive_files: Vec<PathBuf>,
    pub removed: Vec<PathBuf>,
    pub method_log: PathBuf,
    pub method: &'static str,
    pub approved: bool,
    pub pair_residual_mm: Value,
    pub timings: Value,
}

pub fn pair_residual(forward: &DisplacementField, inverse: &DisplacementField) -> Value {
    let grid = *inverse.grid();
    let data = inverse.data();
    let residuals: Vec<Option<f64>> = (0..grid.num_voxels())
        .into_par_iter()
        .map(|idx| {
            let [i, j, k] = grid.ijk(idx);
            let x = grid.index_to_point([i as f64, j as f64, k as f64]);
            let v = [
                f64::from(data[idx * 3]),
                f64::from(data[idx * 3 + 1]),
                f64::from(data[idx * 3 + 2]),
            ];
            let y = [x[0] + v[0], x[1] + v[1], x[2] + v[2]];
            forward.displacement_at(y).map(|u| {
                ((v[0] + u[0]).powi(2) + (v[1] + u[1]).powi(2) + (v[2] + u[2]).powi(2)).sqrt()
            })
        })
        .collect();
    let (mut sum, mut max, mut inside, mut failed) = (0.0f64, 0.0f64, 0usize, 0usize);
    for r in residuals.into_iter().flatten() {
        sum += r;
        max = max.max(r);
        inside += 1;
        failed += usize::from(r > PAIR_FAILED_MM);
    }
    json!({
        "mean": if inside > 0 { sum / inside as f64 } else { 0.0 },
        "max": max,
        "voxels": inside,
        "outside_voxels": grid.num_voxels() - inside,
        "not_inverted_voxels": failed,
        "threshold_mm": PAIR_FAILED_MM,
    })
}

fn import_error(path: &Path, reason: impl std::fmt::Display) -> PipelineError {
    fail(format!(
        "refine: E_REFINE_import: {}: {reason}",
        path.display()
    ))
}

fn export_error(reason: impl std::fmt::Display) -> PipelineError {
    fail(format!("refine: E_REFINE_export: {reason}"))
}

fn read_json(path: &Path, error: fn(&Path, String) -> PipelineError) -> PipelineResult<Value> {
    let bytes = std::fs::read(path).map_err(|e| error(path, e.to_string()))?;
    serde_json::from_slice(&bytes).map_err(|e| error(path, e.to_string()))
}

fn import_err(path: &Path, reason: String) -> PipelineError {
    import_error(path, reason)
}

fn log_err(path: &Path, reason: String) -> PipelineError {
    export_error(format!("cannot read {}: {reason}", path.display()))
}

fn guard_dense_pair(
    outputs: [(&Path, &str); 2],
    export_log: &Path,
    record: Option<&Record>,
) -> PipelineResult<()> {
    if outputs.iter().all(|(p, _)| !p.is_file()) {
        return Ok(());
    }
    let sidecar = export_log
        .is_file()
        .then(|| read_json(export_log, log_err).ok())
        .flatten();
    let exported = record.and_then(|r| r.exported.as_ref());
    for (p, key) in outputs {
        if !p.is_file() {
            continue;
        }
        let sha = file_sha(p)?;
        let known = [
            sidecar
                .as_ref()
                .and_then(|v| v.get(format!("{key}_sha256"))),
            exported.and_then(|v| v.get(format!("dense_{key}_sha256"))),
        ]
        .into_iter()
        .flatten()
        .any(|v| v.as_str() == Some(sha.as_str()));
        if !known {
            return Err(export_error(format!(
                "{} was not written by dbsloc norm export-leaddbs or has changed since (Lead-DBS may have normalized again); it is left as it is, move it away to export again",
                p.display()
            )));
        }
    }
    Ok(())
}

fn approval_number(v: Option<&Value>) -> i64 {
    match v {
        Some(Value::Bool(b)) => i64::from(*b),
        Some(Value::Number(n)) => i64::from(n.as_f64() == Some(1.0)),
        _ => 0,
    }
}

struct MethodLog {
    value: Value,
    approved: bool,
}

fn leaddbs_method_log(existing: &Path) -> PipelineResult<MethodLog> {
    let mut log = if existing.is_file() {
        match read_json(existing, log_err)? {
            Value::Object(m) => m,
            _ => {
                return Err(export_error(format!(
                    "{} is not a JSON object",
                    existing.display()
                )))
            }
        }
    } else {
        Map::new()
    };
    let recorded = log.get("method").and_then(Value::as_str).map(str::to_owned);
    let ours = log
        .get(DBSLOC_METHOD_KEY)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| recorded.clone().filter(|m| m != LEADDBS_ANTS_METHOD))
        .or_else(|| recorded.is_none().then(|| DBSLOC_NORM_METHOD.to_owned()));
    if let Some(ours) = ours {
        log.insert(DBSLOC_METHOD_KEY.into(), json!(ours));
    }
    log.insert("method".into(), json!(LEADDBS_ANTS_METHOD));
    let approval = approval_number(log.get("approval"));
    log.insert("approval".into(), json!(approval));
    Ok(MethodLog {
        value: Value::Object(log),
        approved: approval == 1,
    })
}

fn markups(points: &[(String, f64, bool, [f64; 3])]) -> Value {
    let control: Vec<Value> = points
        .iter()
        .enumerate()
        .map(|(i, (label, radius, selected, ras))| {
            json!({
                "id": (i + 1).to_string(),
                "label": label,
                "description": format!("{radius:.1}"),
                "associatedNodeID": "",
                "position": ras_to_lps(*ras),
                "orientation": [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
                "selected": selected,
                "locked": false,
                "visibility": true,
                "positionStatus": "defined",
            })
        })
        .collect();
    json!({
        "@schema": MARKUPS_SCHEMA,
        "markups": [{
            "type": "Fiducial",
            "coordinateSystem": "LPS",
            "coordinateUnits": "mm",
            "locked": false,
            "fixedNumberOfControlPoints": false,
            "labelFormat": "%N-%d",
            "lastUsedControlPointNumber": points.len(),
            "controlPoints": control,
            "measurements": [],
        }],
    })
}

fn hardened_points(record: &Record) -> Vec<(String, f64, bool, [f64; 3])> {
    record
        .corrections
        .iter()
        .flat_map(|c| {
            c.target
                .iter()
                .map(move |t| (c.name.clone(), c.radius_mm, c.include, *t))
        })
        .collect()
}

struct MarkupPoint {
    label: String,
    description: String,
    selected: bool,
    ras: [f64; 3],
}

fn read_markups(path: &Path) -> PipelineResult<Vec<MarkupPoint>> {
    let v = read_json(path, import_err)?;
    let Some(node) = v
        .get("markups")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
    else {
        return Err(import_error(path, "no markups list"));
    };
    let lps = match node
        .get("coordinateSystem")
        .and_then(Value::as_str)
        .unwrap_or("LPS")
    {
        "LPS" => true,
        "RAS" => false,
        other => {
            return Err(import_error(
                path,
                format!("unknown coordinate system {other}"),
            ))
        }
    };
    let points = node
        .get("controlPoints")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    points
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let pos = p
                .get("position")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 3)
                .and_then(|a| Some([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?]))
                .filter(|q| q.iter().all(|x| x.is_finite()))
                .ok_or_else(|| {
                    import_error(path, format!("control point {} has no position", i + 1))
                })?;
            Ok(MarkupPoint {
                label: p
                    .get("label")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                description: p
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                selected: p.get("selected").and_then(Value::as_bool).unwrap_or(true),
                ras: if lps { lps_to_ras(pos) } else { pos },
            })
        })
        .collect()
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn pairs_hardened(source: &[MarkupPoint], target: &[MarkupPoint]) -> bool {
    source
        .iter()
        .zip(target)
        .all(|(s, t)| dist(s.ras, t.ras) < HARDENED_MM)
}

pub enum Imported {
    Record(Box<Record>),
    Hardened,
    Nothing,
}

fn sha_or_null(path: &Path) -> PipelineResult<Value> {
    if path.is_file() {
        Ok(json!(file_sha(path)?))
    } else {
        Ok(Value::Null)
    }
}

pub fn import_leaddbs(
    sub: &Subject,
    space: &str,
    log: &mut dyn FnMut(String),
) -> PipelineResult<Imported> {
    let dir = derivatives::warpdrive_dir(sub);
    let (source_path, target_path, info_path) =
        (dir.join(SOURCE), dir.join(TARGET), dir.join(INFO));
    if !source_path.is_file() || !target_path.is_file() {
        return Ok(Imported::Nothing);
    }
    let source = read_markups(&source_path)?;
    let target = read_markups(&target_path)?;
    if source.len() != target.len() {
        return Err(import_error(
            &target_path,
            format!("{} points, but {SOURCE} has {}", target.len(), source.len()),
        ));
    }
    if let Some((i, (s, t))) = source
        .iter()
        .zip(&target)
        .enumerate()
        .find(|(_, (s, t))| s.label != t.label)
    {
        return Err(import_error(
            &target_path,
            format!(
                "point {} is labelled {:?}, but {:?} in {SOURCE}",
                i + 1,
                t.label,
                s.label
            ),
        ));
    }
    if source.is_empty() {
        log(format!(
            "dbsloc: note: refine: the Lead-DBS refinement in {} holds no landmarks; nothing is imported",
            dir.display()
        ));
        return Ok(Imported::Hardened);
    }
    if pairs_hardened(&source, &target) {
        log(format!(
            "dbsloc: note: refine: the Lead-DBS refinement in {} was hardened into Lead-DBS's warp files; its landmarks hold no corrections and are not imported",
            dir.display()
        ));
        return Ok(Imported::Hardened);
    }
    if info_path.is_file() {
        let info = read_json(&info_path, import_err)?;
        if info.get("inverseApplied").and_then(Value::as_bool) == Some(true) {
            return Err(import_error(
                &info_path,
                "the session was made in native space (inverseApplied); importing it needs the native frame of Refine normalization, which is not implemented yet",
            ));
        }
    }
    let created = now();
    let mut corrections: Vec<Correction> = Vec::new();
    let mut merged: Vec<String> = Vec::new();
    let mut pairs = 0usize;
    for (s, t) in source.iter().zip(&target) {
        if dist(s.ras, t.ras) < HARDENED_MM && !t.label.starts_with(FIXED_POINT_LABEL) {
            let label = if t.label.is_empty() {
                "imported".to_owned()
            } else {
                t.label.clone()
            };
            if !merged.contains(&label) {
                merged.push(label);
            }
            continue;
        }
        pairs += 1;
        let name = if t.label.is_empty() {
            "imported".to_owned()
        } else {
            t.label.clone()
        };
        match corrections.iter_mut().find(|c| c.name == name) {
            Some(c) => {
                c.source.push(s.ras);
                c.target.push(t.ras);
            }
            None => corrections.push(Correction {
                name,
                kind: "imported".to_owned(),
                radius_mm: t
                    .description
                    .trim()
                    .parse::<f64>()
                    .ok()
                    .filter(|r| r.is_finite())
                    .unwrap_or(LEADDBS_DEFAULT_RADIUS_MM),
                include: t.selected,
                source: vec![s.ras],
                target: vec![t.ras],
                snap: None,
                created: Some(created.clone()),
            }),
        }
    }
    let record = Record {
        version: RECORD_VERSION,
        state: None,
        frame: Frame::Template,
        space: Some(space.to_owned()),
        stiffness: STIFFNESS_DEFAULT,
        field_spacing_mm: FIELD_SPACING_DEFAULT_MM,
        corrections,
        base: None,
        applied: None,
        reapplied: None,
        imported_from: Some(json!({
            "directory": dir.to_string_lossy(),
            "source_sha256": file_sha(&source_path)?,
            "target_sha256": file_sha(&target_path)?,
            "info_sha256": sha_or_null(&info_path)?,
            "merged_labels": merged,
            "at": created,
        })),
        exported: None,
        software: Some(crate::version::software_stamp()),
    };
    log(format!(
        "dbsloc: note: refine: imported {} corrections ({pairs} landmark pairs) from the Lead-DBS refinement in {}; they were made on Lead-DBS's normalization and are fitted again on this one; review them in Refine normalization",
        record.corrections.len(),
        dir.display()
    ));
    if !merged.is_empty() {
        log(format!(
            "dbsloc: warning: refine: the corrections {} of the Lead-DBS session were already merged into Lead-DBS's warp files and are not imported; redo them in Refine normalization",
            merged.join(", ")
        ));
    }
    Ok(Imported::Record(Box::new(record)))
}

fn guard_lead_session(dir: &Path, record: Option<&Record>) -> PipelineResult<()> {
    let (source_path, target_path) = (dir.join(SOURCE), dir.join(TARGET));
    if !source_path.is_file() || !target_path.is_file() {
        return Ok(());
    }
    let imported = record
        .and_then(|r| r.imported_from.as_ref())
        .is_some_and(|i| {
            i.get("source_sha256").and_then(Value::as_str) == file_sha(&source_path).ok().as_deref()
                && i.get("target_sha256").and_then(Value::as_str)
                    == file_sha(&target_path).ok().as_deref()
        });
    if imported {
        return Ok(());
    }
    let (Ok(source), Ok(target)) = (read_markups(&source_path), read_markups(&target_path)) else {
        return Err(export_error(format!(
            "{} holds WarpDrive files that cannot be read and would be replaced; move source.json and target.json away first",
            dir.display()
        )));
    };
    if source.len() == target.len() && pairs_hardened(&source, &target) {
        return Ok(());
    }
    Err(export_error(format!(
        "{} holds a Lead-DBS WarpDrive session with corrections that are not in the refinement record; move source.json and target.json away first, or the export would replace them",
        dir.display()
    )))
}

fn anchor_grid(sub: &Subject) -> PipelineResult<(PathBuf, Grid)> {
    let anchor = sub.anchor_in_use().filter(|p| p.is_file()).ok_or_else(|| {
        export_error("the anchor image the normalization started from is missing")
    })?;
    let grid = fastwarp_reg::nifti_io::read_grid(&anchor)
        .map_err(|e| export_error(format!("the anchor image {}: {e}", anchor.display())))?;
    Ok((anchor, grid))
}

fn write_json(path: &Path, value: &Value) -> PipelineResult<()> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|e| export_error(format!("cannot write {}: {e}", path.display())))?;
    std::fs::write(path, text + "\n")?;
    Ok(())
}

fn earlier_warpdrive_files(dir: &Path, record: Option<&Record>) -> Vec<PathBuf> {
    let Some(shas) = record
        .and_then(|r| r.exported.as_ref())
        .and_then(|e| e.get("warpdrive_sha256"))
        .and_then(Value::as_object)
    else {
        return Vec::new();
    };
    [SOURCE, TARGET, INFO]
        .iter()
        .map(|n| dir.join(n))
        .filter(|p| {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            shas.get(name).and_then(Value::as_str) == file_sha(p).ok().as_deref()
        })
        .collect()
}

pub fn export_leaddbs(
    sub: &Subject,
    opts: &RunOptions,
    log: &mut dyn FnMut(String),
) -> PipelineResult<ExportReport> {
    let started = Instant::now();
    let files = norm_files(sub, opts)?;
    let record_path = derivatives::refinement_record(sub);
    let mut record = read_record(&record_path)?;
    let refined = files.refined();
    if refined
        && !record
            .as_ref()
            .is_some_and(|r| r.state == Some(RefineState::Applied))
    {
        return Err(export_error(
            "the normalization is refined, but the refinement record is missing or not applied; run dbsloc norm refine (or --revert) first",
        ));
    }
    let wd = derivatives::warpdrive_dir(sub);
    let stale_wd = if refined {
        guard_lead_session(&wd, record.as_ref())?;
        Vec::new()
    } else {
        earlier_warpdrive_files(&wd, record.as_ref())
    };
    let fwd_out = derivatives::norm_forward_leaddbs(sub, &files.space);
    let inv_out = derivatives::norm_inverse_leaddbs(sub, &files.space);
    let export_log = derivatives::norm_leaddbs_export_log(sub);
    guard_dense_pair(
        [(&fwd_out, "forward"), (&inv_out, "inverse")],
        &export_log,
        record.as_ref(),
    )?;
    let (anchor_path, anchor) = anchor_grid(sub)?;
    let template = template_grid(&files.template)?;
    let forward = read_chain(&files.forward)?;
    let inverse = read_chain(&files.inverse)?;
    let t = Instant::now();
    let fwd_field = compose_field(&forward, &template)
        .map_err(|e| export_error(format!("sampling the forward warp: {e}")))?;
    let inv_field = compose_field(&inverse, &anchor)
        .map_err(|e| export_error(format!("sampling the inverse warp: {e}")))?;
    let compose_s = t.elapsed().as_secs_f64();
    drop((forward, inverse));
    let t = Instant::now();
    let residual = pair_residual(&fwd_field, &inv_field);
    let residual_s = t.elapsed().as_secs_f64();

    let wd_files: Vec<PathBuf> = if refined {
        vec![wd.join(SOURCE), wd.join(TARGET), wd.join(INFO)]
    } else {
        Vec::new()
    };
    let mut targets = vec![
        fwd_out.clone(),
        inv_out.clone(),
        files.method_log.clone(),
        export_log.clone(),
    ];
    targets.extend(wd_files.iter().cloned());
    targets.extend(stale_wd.iter().cloned());
    if record.is_some() {
        targets.push(record_path.clone());
    }
    for p in &targets {
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let method_log = leaddbs_method_log(&files.method_log)?;
    let staged = Staged::new(targets)?;
    let mut write_s = 0.0;
    let mut body = || -> PipelineResult<()> {
        let t = Instant::now();
        write_field_nifti(&staged.tmp(&fwd_out), &fwd_field)
            .map_err(|e| export_error(format!("cannot write {}: {e}", fwd_out.display())))?;
        write_field_nifti(&staged.tmp(&inv_out), &inv_field)
            .map_err(|e| export_error(format!("cannot write {}: {e}", inv_out.display())))?;
        write_s = t.elapsed().as_secs_f64();
        write_json(&staged.tmp(&files.method_log), &method_log.value)?;
        write_json(
            &staged.tmp(&export_log),
            &json!({
                "at": now(),
                "forward": fwd_out.to_string_lossy(),
                "inverse": inv_out.to_string_lossy(),
                "forward_sha256": file_sha(&staged.tmp(&fwd_out))?,
                "inverse_sha256": file_sha(&staged.tmp(&inv_out))?,
            }),
        )?;
        let mut wd_shas = Map::new();
        if let (true, Some(r)) = (refined, record.as_ref()) {
            let points = markups(&hardened_points(r));
            let info = json!({
                "atlasNames": [crate::atlas_catalog::DEFAULT_ATLAS_NAME],
                "inverseApplied": r.frame == Frame::Native,
            });
            for (name, value) in [(SOURCE, &points), (TARGET, &points), (INFO, &info)] {
                let tmp = staged.tmp(&wd.join(name));
                write_json(&tmp, value)?;
                wd_shas.insert(name.to_owned(), json!(file_sha(&tmp)?));
            }
        }
        if let Some(r) = record.as_mut() {
            r.exported = Some(json!({
                "at": now(),
                "refined": refined,
                "forward": fwd_out.to_string_lossy(),
                "inverse": inv_out.to_string_lossy(),
                "forward_sha256": file_sha(&files.forward)?,
                "inverse_sha256": file_sha(&files.inverse)?,
                "dense_forward_sha256": file_sha(&staged.tmp(&fwd_out))?,
                "dense_inverse_sha256": file_sha(&staged.tmp(&inv_out))?,
                "pair_residual_mm": residual,
                "method": LEADDBS_ANTS_METHOD,
                "warpdrive_sha256": wd_shas,
            }));
            std::fs::write(staged.tmp(&record_path), record_bytes(r)?)?;
        }
        Ok(())
    };
    staged.finish(body(), None)?;
    let num = |k: &str| residual.get(k).and_then(Value::as_f64).unwrap_or(f64::NAN);
    log(format!(
        "dbsloc: note: refine: wrote the Lead-DBS warp pair {} and {} from the {} normalization; inverse pair residual {:.4} mm mean, {:.4} mm max",
        fwd_out.display(),
        inv_out.display(),
        if refined { "refined" } else { "automatic" },
        num("mean"),
        num("max"),
    ));
    let failed = residual
        .get("not_inverted_voxels")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if failed > 0 {
        log(format!(
            "dbsloc: note: refine: the exported inverse misses the forward warp by more than {PAIR_FAILED_MM} mm at {failed} voxels (pair_residual_mm in the record)"
        ));
    }
    if method_log.approved {
        log("dbsloc: note: refine: the normalization is approved, so Lead-DBS does not open WarpDrive for this subject unless Overwrite approved is ticked there".to_owned());
    }
    Ok(ExportReport {
        forward: fwd_out,
        inverse: inv_out,
        template_reference: files.template.clone(),
        anchor_reference: anchor_path,
        refined,
        corrections: record
            .as_ref()
            .filter(|_| refined)
            .map_or(0, |r| r.included().count()),
        warpdrive_files: wd_files,
        removed: stale_wd,
        method_log: files.method_log.clone(),
        method: LEADDBS_ANTS_METHOD,
        approved: method_log.approved,
        pair_residual_mm: residual,
        timings: json!({
            "compose_s": compose_s,
            "residual_s": residual_s,
            "write_s": write_s,
            "total_s": started.elapsed().as_secs_f64(),
        }),
    })
}

pub fn export_stale_note(record: &Record) -> Option<String> {
    record.exported.as_ref().map(|e| {
        format!(
            "dbsloc: note: refine: the Lead-DBS warp files exported {} no longer match the normalization; run dbsloc norm export-leaddbs again before using them in Lead-DBS",
            e.get("at").and_then(Value::as_str).unwrap_or("earlier")
        )
    })
}

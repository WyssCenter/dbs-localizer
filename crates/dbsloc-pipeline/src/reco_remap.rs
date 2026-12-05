// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::path::{Path, PathBuf};
use std::sync::mpsc;

use serde_json::{json, Map, Value};

use dbsloc_reconstruct::orientation::FLAG_VERTICAL_MARKER;
use dbsloc_reconstruct::{add3, norm3, scale3, sub3, unit3};
use fastwarp_reg::transform::{read_transform_file, TransformChain};
use fastwarp_reg::{lps_to_ras, ras_to_lps};

use crate::bids::Subject;
use crate::ct_recon::SIDE_KEYS;
use crate::locks::{approval_flag, read_approval, snap_input_paths, stage_approval_path, HashMemo};
use crate::manual_correction::{
    correction_input_paths, drain_logs, inputs_match, previous_roll, review_current, roll_frame,
};
use crate::options::RunOptions;
use crate::outputs::write_replacing;
use crate::stages::Stage;
use crate::template_contacts::{recompute_template_contacts, WarpedContacts};

pub const META_KEY: &str = "normalization_refinement";

pub(crate) struct RemapBefore {
    old_forward: TransformChain,
    reconstruct_current: bool,
    reviews_current: Vec<&'static str>,
    locks_current: Vec<Stage>,
}

const REFRESHED_LOCKS: [Stage; 2] = [Stage::Reconstruct, Stage::Orientation];

impl std::fmt::Debug for RemapBefore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemapBefore")
            .field("reconstruct_current", &self.reconstruct_current)
            .field("reviews_current", &self.reviews_current)
            .field("locks_current", &self.locks_current)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Remapped {
    pub frame: &'static str,
    pub sides: Vec<String>,
}

fn read_reco(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let reco: Value =
        serde_json::from_str(&text).map_err(|e| format!("cannot parse {}: {e}", path.display()))?;
    if reco.get("version").and_then(Value::as_i64) != Some(2) {
        return Err(format!("{} is not a Reco v2 file", path.display()));
    }
    Ok(reco)
}

fn lock_inputs_current(sub: &Subject, stage: Stage, memo: &mut HashMemo) -> bool {
    let lock = stage_approval_path(&sub.locks_dir(), stage.cli_name());
    let Some(l) = read_approval(&lock).ok().flatten() else {
        return false;
    };
    let paths = recorded_paths(&l);
    approval_flag(&l)
        && !paths.is_empty()
        && crate::locks::approval_inputs_still_valid_with(&l, &paths, memo)
}

fn recorded_paths(lock: &Value) -> Vec<PathBuf> {
    lock.get("inputs")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|e| e.get("path").and_then(Value::as_str))
                .map(PathBuf::from)
                .collect()
        })
        .unwrap_or_default()
}

pub(crate) fn capture(sub: &Subject, forward: &Path) -> Result<Option<RemapBefore>, String> {
    let path = sub.reconstruction_json();
    if !path.is_file() {
        return Ok(None);
    }
    let reco = read_reco(&path)?;
    let template_path = reco
        .get("native")
        .and_then(Value::as_object)
        .is_none_or(Map::is_empty);
    let old_forward = read_transform_file(forward)
        .map_err(|e| format!("cannot read {}: {e}", forward.display()))?;
    let paths = correction_input_paths(sub);
    let mut memo = HashMemo::default();
    let (reconstruct_current, reviews_current) = current_inputs(&reco, &paths, &mut memo);
    let inputs_current = reconstruct_current || !reviews_current.is_empty();
    if template_path && !(inputs_current && state_matches(sub, &reco, inputs_current)) {
        return Err(
            "the reconstruction was not made with the normalization in use before the change"
                .to_owned(),
        );
    }
    let locks_current = REFRESHED_LOCKS
        .into_iter()
        .filter(|s| lock_inputs_current(sub, *s, &mut memo))
        .collect();
    Ok(Some(RemapBefore {
        old_forward,
        reconstruct_current,
        reviews_current,
        locks_current,
    }))
}

pub fn current_state(sub: &Subject) -> Option<Value> {
    let record = crate::derivatives::refinement_record(sub);
    let bytes = std::fs::read(&record).ok()?;
    let parsed: Value = serde_json::from_slice(&bytes).ok()?;
    if parsed.get("state").and_then(Value::as_str) != Some("applied") {
        return None;
    }
    Some(json!({
        "record_sha256": crate::sha256::sha256_hex(&bytes),
        "forward_sha256": parsed.pointer("/applied/forward_sha256").cloned().unwrap_or(Value::Null),
    }))
}

pub(crate) fn stamp_state(sub: &Subject, reco: &mut Value) {
    let state = current_state(sub);
    let Some(meta) = reco
        .as_object_mut()
        .map(|o| o.entry("meta").or_insert_with(|| Value::Object(Map::new())))
        .and_then(Value::as_object_mut)
    else {
        return;
    };
    match state {
        Some(s) => {
            meta.insert(META_KEY.into(), s);
        }
        None => {
            meta.remove(META_KEY);
        }
    }
}

fn state_matches(sub: &Subject, reco: &Value, inputs_current: bool) -> bool {
    let recorded = reco
        .get("meta")
        .and_then(|m| m.get(META_KEY))
        .filter(|v| !v.is_null());
    match (recorded, current_state(sub)) {
        (None, None) => true,
        (Some(a), Some(b)) => ["record_sha256", "forward_sha256"]
            .iter()
            .all(|k| a.get(*k) == b.get(*k)),
        (None, Some(_)) => inputs_current,
        (Some(_), None) => false,
    }
}

fn current_inputs(
    reco: &Value,
    paths: &[PathBuf],
    memo: &mut HashMemo,
) -> (bool, Vec<&'static str>) {
    let reconstruct_current = reco["meta"]["reconstruct"]
        .get("inputs")
        .is_some_and(|fp| inputs_match(fp, paths, memo));
    let reviews_current = SIDE_KEYS
        .iter()
        .copied()
        .filter(|k| review_current(reco, k, paths, memo))
        .collect();
    (reconstruct_current, reviews_current)
}

fn any_inputs_current(sub: &Subject, reco: &Value) -> bool {
    let (reconstruct_current, reviews_current) =
        current_inputs(reco, &correction_input_paths(sub), &mut HashMemo::default());
    reconstruct_current || !reviews_current.is_empty()
}

pub fn stale_state_warning(sub: &Subject, reco: &Value, reader: &str) -> Option<String> {
    let unstamped = reco
        .get("meta")
        .and_then(|m| m.get(META_KEY))
        .is_none_or(Value::is_null);
    let inputs_current = unstamped && current_state(sub).is_some() && any_inputs_current(sub, reco);
    (!state_matches(sub, reco, inputs_current)).then(|| {
        format!(
            "dbsloc: warning: {reader}: the reconstruction was made with another refinement of the normalization than the subject has now; run reconstruct again"
        )
    })
}

fn as_xyz(v: &Value) -> Option<[f64; 3]> {
    let a = v.as_array()?;
    if a.len() < 3 {
        return None;
    }
    Some([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?])
}

fn finite(p: [f64; 3]) -> bool {
    p.iter().all(|v| v.is_finite())
}

fn remap_native(
    sub: &Subject,
    opts: &RunOptions,
    reco: &mut Value,
    native: &Map<String, Value>,
    log: &mut dyn FnMut(String),
) -> Result<(Vec<String>, Vec<&'static str>), String> {
    let warper =
        crate::stage_impl::subject_point_warper(sub, opts, None, log).map_err(|e| e.to_string())?;
    let (mni, vertical) = crate::ct_recon::warp_sides_reporting(native, warper.as_ref())
        .map_err(|e| format!("native to template: {e}"))?;
    let Some(obj) = reco.as_object_mut() else {
        return Err("the reconstruction file is not a JSON object".to_owned());
    };
    let block = obj.entry("mni").or_insert_with(|| json!({}));
    let Some(block) = block.as_object_mut() else {
        return Err("the mni block is not an object".to_owned());
    };
    let mut sides = Vec::new();
    for (key, side) in mni {
        match block.get_mut(&key).and_then(Value::as_object_mut) {
            Some(old) => {
                for field in ["coords_mm", "trajectory", "markers", "trajvector"] {
                    if let Some(v) = side.get(field) {
                        old.insert(field.to_owned(), v.clone());
                    }
                }
                old.remove("coords_mm_warped");
            }
            None => {
                block.insert(key.clone(), side);
            }
        }
        sides.push(key);
    }
    recompute_template_contacts(
        reco,
        "mni",
        opts.el_model.as_deref(),
        &|_| WarpedContacts::Capture,
        log,
    );
    Ok((sides, vertical))
}

fn remap_template(
    opts: &RunOptions,
    reco: &mut Value,
    old_forward: &TransformChain,
    new_inverse: &TransformChain,
    log: &mut dyn FnMut(String),
) -> Result<Vec<String>, String> {
    let map = |p: [f64; 3]| -> Result<[f64; 3], String> {
        let q = lps_to_ras(new_inverse.apply(old_forward.apply(ras_to_lps(p))));
        if finite(q) {
            Ok(q)
        } else {
            Err(format!(
                "the point {p:?} has no finite position through the new normalization"
            ))
        }
    };
    let mut sides = Vec::new();
    let Some(mni) = reco.get_mut("mni").and_then(Value::as_object_mut) else {
        return Err("the reconstruction file has no mni block".to_owned());
    };
    for key in SIDE_KEYS {
        let Some(side) = mni.get_mut(key).and_then(Value::as_object_mut) else {
            continue;
        };
        side.remove("coords_mm_warped");
        for field in ["coords_mm", "trajectory"] {
            if let Some(rows) = side.get_mut(field).and_then(Value::as_array_mut) {
                for row in rows.iter_mut() {
                    let p = as_xyz(row).ok_or_else(|| {
                        format!("side {key} {field} has a row that is not x, y, z")
                    })?;
                    *row = json!(map(p)?);
                }
            }
        }
        let Some(markers) = side.get_mut("markers").and_then(Value::as_object_mut) else {
            return Err(format!("side {key} has no markers"));
        };
        let old_head = markers.get("head").and_then(as_xyz);
        let old_tail = markers.get("tail").and_then(as_xyz);
        let (Some(old_head), Some(old_tail)) = (old_head, old_tail) else {
            return Err(format!("side {key} has no head / tail markers"));
        };
        let head = map(old_head)?;
        let tail = map(old_tail)?;
        markers.insert("head".into(), json!(head));
        markers.insert("tail".into(), json!(tail));
        if let Some(old_y) = markers.get("y").and_then(as_xyz) {
            let radius = norm3(sub3(old_y, old_head));
            let y_moved = map(old_y)?;
            let moved = json!({"head": head, "y": y_moved});
            if let Some(theta) = previous_roll(&moved).filter(|_| radius > 1e-9) {
                let (x_dir, y_dir) = roll_frame(head, tail, theta);
                markers.insert("x".into(), json!(add3(head, scale3(x_dir, radius))));
                markers.insert("y".into(), json!(add3(head, scale3(y_dir, radius))));
            } else {
                markers.insert("y".into(), json!(y_moved));
                if let Some(x) = markers.get("x").and_then(as_xyz) {
                    markers.insert("x".into(), json!(map(x)?));
                }
            }
        } else if let Some(x) = markers.get("x").and_then(as_xyz) {
            markers.insert("x".into(), json!(map(x)?));
        }
        let shaft = sub3(tail, head);
        if norm3(shaft) > 1e-9 {
            side.insert("trajvector".into(), json!(unit3(shaft)));
        }
        sides.push(key.to_owned());
    }
    recompute_template_contacts(
        reco,
        "mni",
        opts.el_model.as_deref(),
        &|_| WarpedContacts::Omit,
        log,
    );
    Ok(sides)
}

fn set_vertical_flags(reco: &mut Value, sides: &[String], vertical: &[&'static str]) {
    let Some(flags) = reco
        .pointer_mut("/meta/reconstruct/flags")
        .and_then(Value::as_object_mut)
    else {
        return;
    };
    for key in sides {
        let Some(list) = flags.get_mut(key).and_then(Value::as_array_mut) else {
            continue;
        };
        list.retain(|f| f.as_str() != Some(FLAG_VERTICAL_MARKER));
        if vertical.contains(&key.as_str()) {
            list.push(json!(FLAG_VERTICAL_MARKER));
        }
    }
}

fn refresh_fingerprints(
    sub: &Subject,
    reco: &mut Value,
    before: &RemapBefore,
    log: &mut dyn FnMut(String),
) {
    if before.reconstruct_current {
        crate::manual_correction::record_reconstruct_inputs(sub, reco, log);
    }
    if before.reviews_current.is_empty() {
        return;
    }
    let inputs = match snap_input_paths(&correction_input_paths(sub)) {
        Ok(v) => Value::Array(v),
        Err(e) => {
            log(format!(
                "dbsloc: warning: refine: the review fingerprints could not be refreshed ({e}); a later reconstruct run drops those reviews"
            ));
            return;
        }
    };
    let Some(records) = reco
        .pointer_mut("/meta/manual_correction")
        .and_then(Value::as_object_mut)
    else {
        return;
    };
    for key in &before.reviews_current {
        if let Some(rec) = records.get_mut(*key).and_then(Value::as_object_mut) {
            rec.insert("inputs".into(), inputs.clone());
        }
    }
}

fn refresh_lock(sub: &Subject, stage: Stage, log: &mut dyn FnMut(String)) {
    let lock = stage_approval_path(&sub.locks_dir(), stage.cli_name());
    let Some(mut l) = read_approval(&lock).ok().flatten() else {
        return;
    };
    let paths = recorded_paths(&l);
    let result = snap_input_paths(&paths).and_then(|inputs| {
        l["inputs"] = Value::Array(inputs);
        let text = serde_json::to_string_pretty(&l).map_err(|e| e.to_string())? + "\n";
        write_replacing(&lock, text.as_bytes()).map_err(|e| e.to_string())
    });
    if let Err(e) = result {
        log(format!(
            "dbsloc: warning: refine: the {} lock inputs could not be refreshed ({e})",
            stage.cli_name()
        ));
    }
}

pub(crate) fn remap(
    sub: &Subject,
    opts: &RunOptions,
    before: &RemapBefore,
    new_inverse: &Path,
    log: &mut dyn FnMut(String),
) -> Result<Remapped, String> {
    let path = sub.reconstruction_json();
    let mut reco = read_reco(&path)?;
    for c in
        dbsloc_reconstruct::tail_fiducial::convert_legacy_tail(&mut reco, opts.el_model.as_deref())
    {
        log(c.warning);
    }
    let native = reco
        .get("native")
        .and_then(Value::as_object)
        .filter(|m| !m.is_empty())
        .cloned();
    let (frame, sides, vertical) = match native {
        Some(native) => {
            let (sides, vertical) = remap_native(sub, opts, &mut reco, &native, log)?;
            ("native", sides, vertical)
        }
        None => {
            let inverse = read_transform_file(new_inverse)
                .map_err(|e| format!("cannot read {}: {e}", new_inverse.display()))?;
            let sides = remap_template(opts, &mut reco, &before.old_forward, &inverse, log)?;
            ("template", sides, Vec::new())
        }
    };
    if reco.get("reference").is_some_and(Value::is_object) {
        if let Some(obj) = reco.as_object_mut() {
            obj.remove("reference");
        }
        let (tx, rx) = mpsc::channel();
        let rebuilt = crate::stage_impl::with_space_and_reference(&reco, opts, None, Some(&tx));
        let mut warnings = Vec::new();
        drain_logs(&rx, log, &mut warnings);
        reco = rebuilt.map_err(|e| e.to_string())?;
    }
    if frame == "native" {
        set_vertical_flags(&mut reco, &sides, &vertical);
    }
    stamp_state(sub, &mut reco);
    refresh_fingerprints(sub, &mut reco, before, log);
    dbsloc_reconstruct::tail_fiducial::mark_tail_fiducial(&mut reco);
    let text = serde_json::to_string_pretty(&reco).map_err(|e| e.to_string())? + "\n";
    write_replacing(&path, text.as_bytes()).map_err(|e| e.to_string())?;
    if let Some(w) = crate::brainshift::stale_state_warning(sub, &reco, ".mat export") {
        log(w);
    }
    crate::reco_mat::export_beside_json(&path, &reco, log);
    for stage in &before.locks_current {
        refresh_lock(sub, *stage, log);
    }
    Ok(Remapped { frame, sides })
}

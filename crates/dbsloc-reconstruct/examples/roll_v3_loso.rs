// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use dbsloc_reconstruct::roll::v3::{self, Calibration, RawLead};
use dbsloc_reconstruct::roll::{RollFamily, METHOD_VERSION_V3};
use serde_json::{json, Value};

const USAGE: &str = "usage: roll_v3_loso <out-dir> <sub-ID_desc-orientationmethod.json>...";

fn subject_of(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let rest = name.strip_prefix("sub-")?;
    Some(rest.split('_').next()?.to_owned())
}

fn reconstruction_props(log_path: &Path, subject: &str) -> Result<Value, String> {
    let Some(dir) = log_path.parent().and_then(Path::parent) else {
        return Err(format!(
            "{}: not inside a reconstruction folder",
            log_path.display()
        ));
    };
    let path = dir.join(format!("sub-{subject}_desc-reconstruction.json"));
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let record: Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(record.get("props").cloned().unwrap_or(Value::Null))
}

fn read_leads(paths: &[PathBuf]) -> Result<(Vec<RawLead>, Vec<String>), String> {
    let mut leads: Vec<RawLead> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    for path in paths {
        let subject = subject_of(path)
            .ok_or_else(|| format!("{}: no subject in the name", path.display()))?;
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let log: Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let sides = log
            .get("sides")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("{}: no sides", path.display()))?;
        let props = reconstruction_props(path, &subject)?;
        for (side, entry) in sides {
            let at = format!("{} side {side}", path.display());
            let ours =
                entry.get("method_version").and_then(Value::as_str) == Some(METHOD_VERSION_V3);
            let corrected = props
                .get(side.as_str())
                .map(|p| p["manually_corrected"].as_bool());
            let reason = match (ours, corrected) {
                (false, _) => Some(format!("not a {METHOD_VERSION_V3} result")),
                (true, None) => Some("no reconstruction entry for this side".to_owned()),
                (true, Some(None)) => Some("no manual-correction state recorded".to_owned()),
                (true, Some(Some(true))) => Some("the lead axis was corrected by hand".to_owned()),
                (true, Some(Some(false))) => None,
            };
            if let Some(reason) = reason {
                eprintln!("{at}: skipped, {reason}");
                skipped.push(format!("{at}: {reason}"));
                continue;
            }
            if leads
                .iter()
                .any(|l| l.subject == subject && l.side == *side)
            {
                return Err(format!("{at}: subject and side given twice"));
            }
            match v3::raw_from_log(&subject, side, entry) {
                Some(lead) => leads.push(lead),
                None => {
                    eprintln!("{at}: skipped, no complete v3_raw record");
                    skipped.push(format!("{at}: no complete v3_raw record"));
                }
            }
        }
    }
    Ok((leads, skipped))
}

fn null_check(leads: &[RawLead], subject: &str, c: &Calibration) -> Value {
    let mut out = serde_json::Map::new();
    for family in [RollFamily::SenSight, RollFamily::Window] {
        let gate = c.family(family).marker_gate;
        let fused_gate = c.family(family).fused_gate;
        let mine: Vec<&RawLead> = leads
            .iter()
            .filter(|l| l.subject == subject && l.family == family)
            .collect();
        if mine.is_empty() {
            continue;
        }
        let placebo: Vec<f64> = mine
            .iter()
            .flat_map(|l| l.placebo.iter().copied())
            .collect();
        let above = placebo.iter().filter(|s| **s >= gate).count();
        let fused: Vec<f64> = mine
            .iter()
            .flat_map(|l| l.placebo_fused.iter().copied())
            .collect();
        let fused_above = fused.iter().filter(|s| **s >= fused_gate).count();
        out.insert(
            match family {
                RollFamily::SenSight => "sensight".to_owned(),
                RollFamily::Window => "window_marker".to_owned(),
            },
            json!({
                "gate": gate,
                "placebo": placebo.len(),
                "placebo_at_or_above_gate": above,
                "fused_gate": fused_gate,
                "placebo_fused": fused.len(),
                "placebo_fused_at_or_above_gate": fused_above,
                "leads": mine.iter().map(|l| json!({
                    "side": l.side,
                    "marker_evidence": l.marker_evidence,
                    "above_gate": l.marker_evidence >= gate,
                    "fused_evidence": l.fused_evidence,
                    "above_fused_gate": l.fused_evidence >= fused_gate,
                })).collect::<Vec<_>>(),
            }),
        );
    }
    Value::Object(out)
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (out, logs) = args.split_first().ok_or(USAGE)?;
    if logs.is_empty() {
        return Err(USAGE.to_owned());
    }
    let out = PathBuf::from(out);
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let paths: Vec<PathBuf> = logs.iter().map(PathBuf::from).collect();
    let (leads, skipped) = read_leads(&paths)?;
    let all = v3::fit(&leads);
    let loso = v3::leave_one_subject_out(&leads);
    let write = |name: &str, value: &Value| -> Result<(), String> {
        let path = out.join(name);
        let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
        std::fs::write(&path, text + "\n").map_err(|e| format!("{}: {e}", path.display()))
    };
    write("calibration_all.json", &all.to_json())?;
    let mut report = Vec::new();
    for (subject, c) in &loso {
        write(&format!("calibration_without_{subject}.json"), &c.to_json())?;
        report.push(json!({
            "subject": subject,
            "calibration": c.to_json(),
            "null_check": null_check(&leads, subject, c),
        }));
    }
    let summary = json!({
        "leads": leads.len(),
        "skipped": skipped,
        "all": all.to_json(),
        "leave_one_subject_out": report,
    });
    write("loso.json", &summary)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

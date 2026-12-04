// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::path::PathBuf;
use std::process::ExitCode;

use dbsloc_ctsim::{bench, sets, simulate_case, validate, Protocol};

const USAGE: &str = "usage:
  dbsloc_ctsim list <quick|full|null|helical|azimuth>
  dbsloc_ctsim simulate <set> <out-dir> [--case ID] [--limit N] [--stride K]
  dbsloc_ctsim render <cases.json> <out-dir>
  dbsloc_ctsim validate [--out FILE.json]
  dbsloc_ctsim bench <set> <out-dir> --dbsloc PATH [--limit N] [--stride K]
                     [--invariance N] [--reference BENCH.json]
    --invariance N  S6 variants (crop, LAS storage, affine rotated 10 degrees about S,
                    mirror pair) for every N-th case run; default 10, 0 = none
    --reference F   bench JSON of another detector method on the same set (S8)";

struct Args {
    positional: Vec<String>,
    case: Option<String>,
    limit: Option<usize>,
    stride: usize,
    out: Option<PathBuf>,
    dbsloc: Option<PathBuf>,
    invariance: usize,
    reference: Option<PathBuf>,
}

fn parse(raw: Vec<String>) -> Result<Args, String> {
    let mut a = Args {
        positional: Vec::new(),
        case: None,
        limit: None,
        stride: 1,
        out: None,
        dbsloc: None,
        invariance: 10,
        reference: None,
    };
    let mut it = raw.into_iter();
    while let Some(x) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{x} needs a value"));
        match x.as_str() {
            "--case" => a.case = Some(value()?),
            "--limit" => a.limit = Some(value()?.parse().map_err(|e| format!("--limit: {e}"))?),
            "--stride" => a.stride = value()?.parse().map_err(|e| format!("--stride: {e}"))?,
            "--out" => a.out = Some(PathBuf::from(value()?)),
            "--dbsloc" => a.dbsloc = Some(PathBuf::from(value()?)),
            "--invariance" => {
                a.invariance = value()?.parse().map_err(|e| format!("--invariance: {e}"))?
            }
            "--reference" => a.reference = Some(PathBuf::from(value()?)),
            s if s.starts_with("--") => return Err(format!("unknown option {s}")),
            _ => a.positional.push(x),
        }
    }
    Ok(a)
}

fn run() -> Result<(), String> {
    let a = parse(std::env::args().skip(1).collect())?;
    let pos = |i: usize| a.positional.get(i).cloned().ok_or_else(|| USAGE.to_owned());
    match pos(0)?.as_str() {
        "list" => {
            for c in sets::by_name(&pos(1)?).map_err(|e| e.to_string())? {
                println!(
                    "{}\t{}\t{}\t{:.0}\t{:?}",
                    c.id,
                    c.model.catalogue_name(),
                    c.factor,
                    c.polar_deg,
                    c.envelope()
                );
            }
            Ok(())
        }
        "simulate" => {
            let cases = sets::by_name(&pos(1)?).map_err(|e| e.to_string())?;
            let out = PathBuf::from(pos(2)?);
            let chosen = cases
                .into_iter()
                .filter(|c| a.case.as_ref().is_none_or(|id| &c.id == id))
                .step_by(a.stride.max(1))
                .take(a.limit.unwrap_or(usize::MAX));
            for c in chosen {
                let t = std::time::Instant::now();
                let r = simulate_case(&c, &out).map_err(|e| e.to_string())?;
                println!(
                    "{}\t{}\t{:.1} s",
                    c.id,
                    r.ct.display(),
                    t.elapsed().as_secs_f64()
                );
            }
            Ok(())
        }
        "render" => {
            let path = PathBuf::from(pos(1)?);
            let text =
                std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let cases: Vec<dbsloc_ctsim::CaseSpec> =
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            let out = PathBuf::from(pos(2)?);
            for c in cases {
                let t = std::time::Instant::now();
                let r = simulate_case(&c, &out).map_err(|e| e.to_string())?;
                println!(
                    "{}\t{}\t{:.1} s",
                    c.id,
                    r.ct.display(),
                    t.elapsed().as_secs_f64()
                );
            }
            Ok(())
        }
        "validate" => {
            let r = validate::run(&Protocol::default()).map_err(|e| e.to_string())?;
            print!("{}", r.markdown());
            if let Some(path) = &a.out {
                let text = serde_json::to_string_pretty(&r).map_err(|e| e.to_string())?;
                std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))?;
            }
            if r.passed() {
                Ok(())
            } else {
                Err("self-validation failed".into())
            }
        }
        "bench" => {
            let opts = bench::Options {
                set: pos(1)?,
                out: PathBuf::from(pos(2)?),
                dbsloc: a.dbsloc.clone().ok_or("bench needs --dbsloc PATH")?,
                limit: a.limit,
                stride: a.stride,
                invariance_every: a.invariance,
                reference: a.reference.clone(),
            };
            let (_, verdicts) = bench::run(&opts).map_err(|e| e.to_string())?;
            for v in verdicts {
                println!(
                    "{}\t{}\tn={}\t{}\t{:?}",
                    v.check, v.scope, v.n, v.value, v.pass
                );
            }
            Ok(())
        }
        _ => Err(USAGE.to_owned()),
    }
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

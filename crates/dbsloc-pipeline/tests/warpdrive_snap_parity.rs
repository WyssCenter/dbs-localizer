#![allow(clippy::unwrap_used, clippy::expect_used)]
// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::path::{Path, PathBuf};

use dbsloc_pipeline::bids::resolve_subject_with;
use dbsloc_pipeline::derivatives;
use dbsloc_pipeline::norm_refine::{Correction, Frame, RecordChanges};
use dbsloc_pipeline::norm_snap::{snap_changes, SnapImages, SnapMode};
use dbsloc_pipeline::options::RunOptions;
use dbsloc_pipeline::reg_backend::{probe_gpu, RegBackend};
use dbsloc_pipeline::sha256::file_sha256_hex;
use fastwarp_reg::transform::{write_transform_file, AffineTransform, DisplacementField};
use fastwarp_reg::{lps_to_ras, ras_to_lps, Grid, TransformChain, TransformElem, Vec3};
use serde_json::{json, Value};

const SPACE: &str = "MNI152NLin2009bAsym";
const ANTS_THREADS: u32 = 4;

type Mat3 = [[f64; 3]; 3];

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture() -> Value {
    let path = repo().join("tests/fixtures/warpdrive/snap/result.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn v3(v: &Value) -> Vec3 {
    let a = v.as_array().unwrap();
    [
        a[0].as_f64().unwrap(),
        a[1].as_f64().unwrap(),
        a[2].as_f64().unwrap(),
    ]
}

fn points(v: &Value) -> Vec<Vec3> {
    v.as_array().unwrap().iter().map(v3).collect()
}

fn dist(a: Vec3, b: Vec3) -> f64 {
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt()
}

fn mat(v: &Value) -> Mat3 {
    let rows = points(v);
    [rows[0], rows[1], rows[2]]
}

fn apply(m: &Mat3, b: Vec3, x: Vec3) -> Vec3 {
    let mut y = b;
    for (r, row) in m.iter().enumerate() {
        y[r] += row[0] * x[0] + row[1] * x[1] + row[2] * x[2];
    }
    y
}

fn inverse(m: &Mat3) -> Mat3 {
    let c = |r: usize, k: usize| {
        let (r1, r2) = ((r + 1) % 3, (r + 2) % 3);
        let (k1, k2) = ((k + 1) % 3, (k + 2) % 3);
        m[r1][k1] * m[r2][k2] - m[r1][k2] * m[r2][k1]
    };
    let det = m[0][0] * c(0, 0) + m[0][1] * c(0, 1) + m[0][2] * c(0, 2);
    let mut out = [[0.0; 3]; 3];
    for (r, row) in out.iter_mut().enumerate() {
        for (k, v) in row.iter_mut().enumerate() {
            *v = c(k, r) / det;
        }
    }
    out
}

struct Automatic {
    matrix: Mat3,
    offset: Vec3,
}

impl Automatic {
    fn read(r: &Value) -> Self {
        let a = &r["definition"]["automatic_forward_lps"];
        Self {
            matrix: mat(&a["matrix"]),
            offset: v3(&a["offset"]),
        }
    }

    fn forward_ras(&self, p: Vec3, warp: Option<&Warp>) -> Vec3 {
        let q = match warp {
            Some(w) => {
                let d = w.d_ras(p);
                [p[0] + d[0], p[1] + d[1], p[2] + d[2]]
            }
            None => p,
        };
        lps_to_ras(apply(&self.matrix, self.offset, ras_to_lps(q)))
    }

    fn chains(&self, warp: Option<&Warp>) -> (TransformChain, TransformChain) {
        let inv = inverse(&self.matrix);
        let back = apply(&inv, [0.0; 3], self.offset).map(|v| -v);
        let fwd = TransformElem::Affine(AffineTransform::new(self.matrix, self.offset, [0.0; 3]));
        let bwd = TransformElem::Affine(AffineTransform::new(inv, back, [0.0; 3]));
        match warp {
            None => (
                TransformChain::from_queue(vec![fwd]),
                TransformChain::from_queue(vec![bwd]),
            ),
            Some(w) => (
                TransformChain::from_queue(vec![
                    fwd,
                    TransformElem::DisplacementField(w.forward_field()),
                ]),
                TransformChain::from_queue(vec![
                    TransformElem::DisplacementField(w.inverse_field()),
                    bwd,
                ]),
            ),
        }
    }
}

struct Warp {
    origin_ras: Vec3,
    spacing: f64,
    size: [usize; 3],
    terms: Vec<(usize, usize, f64, f64, f64)>,
}

impl Warp {
    fn read(w: &Value) -> Self {
        let g = &w["grid"];
        let size = g["size"].as_array().unwrap();
        Self {
            origin_ras: v3(&g["origin_ras"]),
            spacing: g["spacing"].as_f64().unwrap(),
            size: std::array::from_fn(|a| size[a].as_u64().unwrap() as usize),
            terms: w["terms"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| {
                    (
                        t["component"].as_u64().unwrap() as usize,
                        t["axis"].as_u64().unwrap() as usize,
                        t["amplitude"].as_f64().unwrap(),
                        t["wavelength"].as_f64().unwrap(),
                        t["phase"].as_f64().unwrap(),
                    )
                })
                .collect(),
        }
    }

    fn d_ras(&self, p: Vec3) -> Vec3 {
        let mut d = [0.0; 3];
        for &(c, a, amp, wave, phase) in &self.terms {
            d[c] += amp * (2.0 * std::f64::consts::PI * p[a] / wave + phase).sin();
        }
        d
    }

    fn d_lps(&self, q: Vec3) -> Vec3 {
        ras_to_lps(self.d_ras(lps_to_ras(q)))
    }

    fn grid(&self) -> Grid {
        let flip = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]];
        Grid::new(
            self.size,
            [self.spacing; 3],
            ras_to_lps(self.origin_ras),
            flip,
        )
        .unwrap()
    }

    fn forward_field(&self) -> DisplacementField {
        DisplacementField::from_fn(self.grid(), |q| self.d_lps(q))
    }

    fn inverse_field(&self) -> DisplacementField {
        DisplacementField::from_fn(self.grid(), |y| {
            let mut x = y;
            for _ in 0..100 {
                let d = self.d_lps(x);
                x = [y[0] - d[0], y[1] - d[1], y[2] - d[2]];
            }
            [x[0] - y[0], x[1] - y[1], x[2] - y[2]]
        })
    }
}

struct Dataset {
    root: PathBuf,
    template: PathBuf,
    subject: PathBuf,
}

impl Drop for Dataset {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn template_of(r: &Value) -> PathBuf {
    let template = repo().join(r["definition"]["template"].as_str().unwrap());
    assert!(template.exists(), "{} is missing", template.display());
    let have = file_sha256_hex(&template).unwrap();
    let want = r["template_sha256"].as_str().unwrap();
    assert_eq!(
        have,
        want,
        "{} differs from the template the WarpDrive runs used",
        template.display()
    );
    template
}

fn dataset(r: &Value, tag: &str, warp: Option<&Warp>) -> Dataset {
    let template = template_of(r);
    let root =
        std::env::temp_dir().join(format!("dbsloc_snap_parity_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let subject = root.join("rawdata/sub-1/ses-preop/anat/sub-1_ses-preop_T1w.nii.gz");
    std::fs::create_dir_all(subject.parent().unwrap()).unwrap();
    if std::fs::hard_link(&template, &subject).is_err() {
        std::fs::copy(&template, &subject).unwrap();
    }
    let sub = resolve_subject_with(&root, "1", false).unwrap();
    let log = derivatives::norm_method_log(&sub);
    std::fs::create_dir_all(log.parent().unwrap()).unwrap();
    let method = json!({
        "method": "ants_syn",
        "template_space": SPACE,
        "template": [template.to_string_lossy()],
        "approval": 0,
    });
    std::fs::write(&log, serde_json::to_string_pretty(&method).unwrap()).unwrap();
    let (forward, inverse) = Automatic::read(r).chains(warp);
    let fwd = derivatives::norm_forward(&sub, SPACE);
    std::fs::create_dir_all(fwd.parent().unwrap()).unwrap();
    write_transform_file(&fwd, &forward).unwrap();
    write_transform_file(&derivatives::norm_inverse(&sub, SPACE), &inverse).unwrap();
    Dataset {
        root,
        template,
        subject,
    }
}

fn changes(r: &Value) -> RecordChanges {
    let d = &r["definition"];
    let corrections = d["corrections"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let t = points(&c["targets_ras"]);
            Correction {
                name: c["name"].as_str().unwrap().to_owned(),
                kind: "point".to_owned(),
                radius_mm: c["radius_text"].as_str().unwrap().parse().unwrap(),
                include: true,
                source: t.clone(),
                target: t,
                snap: None,
                created: None,
            }
        })
        .collect();
    RecordChanges {
        frame: Frame::Template,
        stiffness: d["stiffness"].as_f64().unwrap(),
        field_spacing_mm: 2.0,
        corrections,
        converted_from: None,
    }
}

fn mode_of(name: &str) -> SnapMode {
    match name {
        "Last correction" => SnapMode::LastCorrection,
        "All corrections" => SnapMode::AllCorrections,
        other => panic!("unknown Snap mode {other}"),
    }
}

fn reference_runs(case: &Value, mode: &str) -> Vec<Vec<Vec3>> {
    case["runs"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|run| run["mode"] == mode)
        .map(|run| points(&run["targets_ras"]))
        .collect()
}

fn against(ours: &[Vec3], reference: &[Vec3], moved: &[bool]) -> (f64, f64) {
    let d: Vec<f64> = ours
        .iter()
        .zip(reference)
        .zip(moved)
        .filter(|(_, m)| **m)
        .map(|((a, b), _)| dist(*a, *b))
        .collect();
    assert!(!d.is_empty(), "no moved target");
    let mean = d.iter().sum::<f64>() / d.len() as f64;
    (mean, d.iter().copied().fold(0.0, f64::max))
}

fn spread(runs: &[Vec<Vec3>], moved: &[bool]) -> (f64, f64) {
    let mut worst = (0.0f64, 0.0f64);
    for a in runs {
        for b in runs {
            let (m, x) = against(a, b, moved);
            worst = (worst.0.max(m), worst.1.max(x));
        }
    }
    worst
}

fn snap(
    r: &Value,
    data: &Dataset,
    mode: SnapMode,
    backend: RegBackend,
) -> (Vec<Vec3>, String, f64) {
    let ch = changes(r);
    let mut opts = RunOptions::new(&data.root, "1");
    opts.reg_backend = backend;
    opts.ants_max_threads = Some(ANTS_THREADS);
    let sub = resolve_subject_with(&data.root, "1", false).unwrap();
    let images = SnapImages {
        subject: &data.subject,
        template: &data.template,
    };
    let out = snap_changes(&sub, &opts, &ch, mode, images, None).unwrap();
    let mut targets: Vec<Vec<Vec3>> = ch.corrections.iter().map(|c| c.target.clone()).collect();
    for m in &out.moved {
        targets[m.index].clone_from(&m.target);
    }
    (targets.concat(), out.engine, out.seconds)
}

fn repeats() -> usize {
    std::env::var("DBSLOC_SNAP_PARITY_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
        .max(1)
}

fn exact(
    automatic: &Automatic,
    warp: Option<&Warp>,
    initial: &[Vec3],
    moved: &[Vec3],
) -> Vec<Vec3> {
    initial
        .iter()
        .zip(moved)
        .map(|(p, t)| {
            if t == p {
                *p
            } else {
                automatic.forward_ras(*p, warp)
            }
        })
        .collect()
}

const R8_FLOOR_MM: f64 = 0.20;

fn sub_cases(r: &Value) -> Vec<(&'static str, &Value, Option<Warp>)> {
    vec![
        ("affine", r, None),
        (
            "warped",
            &r["warped"],
            Some(Warp::read(&r["warped"]["automatic_warp_ras"])),
        ),
    ]
}

fn check_engine(backend: RegBackend, tag: &str) {
    let r = fixture();
    let automatic = Automatic::read(&r);
    let initial = points(&r["initial_targets_ras"]);
    let mut failures = Vec::new();
    for (case_name, case, warp) in sub_cases(&r) {
        let data = dataset(&r, &format!("{tag}_{case_name}"), warp.as_ref());
        for mode in ["Last correction", "All corrections"] {
            let reference = reference_runs(case, mode);
            let moved: Vec<bool> = initial
                .iter()
                .zip(&reference[0])
                .map(|(p, t)| p != t)
                .collect();
            let (spread_mean, spread_max) = spread(&reference, &moved);
            let truth = exact(&automatic, warp.as_ref(), &initial, &reference[0]);
            let (rm, rx) = against(&reference[0], &truth, &moved);
            let tol_mean = rm.max(R8_FLOOR_MM);
            let tol_max = rx.max(R8_FLOOR_MM);
            let mut ours = Vec::new();
            for _ in 0..repeats() {
                let (targets, engine, seconds) = snap(&r, &data, mode_of(mode), backend);
                let (mean, max) = against(&targets, &reference[0], &moved);
                let (em, ex) = against(&targets, &truth, &moved);
                println!(
                    "R8 {tag} {case_name} {mode}: {engine} {seconds:.2} s; ours vs WarpDrive mean {mean:.4} max {max:.4} mm \
                     (tolerance {tol_mean:.3} / {tol_max:.3}); WarpDrive spread {spread_mean:.4} / {spread_max:.4} mm; \
                     vs exact ours {em:.4} / {ex:.4}, WarpDrive {rm:.4} / {rx:.4} mm"
                );
                if mean > tol_mean || max > tol_max {
                    failures.push(format!(
                        "{case_name} {mode}: mean {mean:.4} max {max:.4} mm"
                    ));
                }
                ours.push(targets);
            }
            if ours.len() > 1 {
                let (m, x) = spread(&ours, &moved);
                println!(
                    "R8 {tag} {case_name} {mode}: our spread over {} runs {m:.4} / {x:.4} mm",
                    ours.len()
                );
            }
        }
    }
    assert!(failures.is_empty(), "R8 {tag}: {failures:?}");
}

#[test]
fn snap_fixture_holds_warpdrive_runs_of_both_modes() {
    let r = fixture();
    let automatic = Automatic::read(&r);
    template_of(&r);
    let initial = points(&r["initial_targets_ras"]);
    let corrections = r["definition"]["corrections"].as_array().unwrap();
    let last = corrections.last().unwrap();
    let last_name = last["name"].as_str().unwrap();
    let last_radius: f64 = last["radius_text"].as_str().unwrap().parse().unwrap();
    assert!(
        last_radius > 30.0,
        "the last correction exercises a radius above the 30 mm margin"
    );
    let labels: Vec<&str> = corrections
        .iter()
        .flat_map(|c| {
            let n = c["targets_ras"].as_array().unwrap().len();
            std::iter::repeat_n(c["name"].as_str().unwrap(), n)
        })
        .collect();
    assert_eq!(labels.len(), initial.len());
    for (case_name, case, warp) in sub_cases(&r) {
        for mode in ["Last correction", "All corrections"] {
            let runs = reference_runs(case, mode);
            assert_eq!(runs.len(), 3, "{case_name} {mode}");
            for run in &runs {
                assert_eq!(run.len(), initial.len());
                for (i, (t, p)) in run.iter().zip(&initial).enumerate() {
                    let untouched = mode == "Last correction" && labels[i] != last_name;
                    if untouched {
                        assert_eq!(
                            t, p,
                            "{case_name} {mode}: point {i} is not in the last correction"
                        );
                    } else {
                        let e = automatic.forward_ras(*p, warp.as_ref());
                        assert!(
                            dist(*t, e) < if warp.is_some() { 1.0 } else { 0.5 },
                            "{case_name} {mode}: point {i} {t:?} far from {e:?}"
                        );
                    }
                }
            }
        }
    }
    let warp = Warp::read(&r["warped"]["automatic_warp_ras"]);
    let shift = warp.d_ras([10.0, 14.0, 6.0]);
    assert!(
        dist(shift, [0.0; 3]) > 0.5,
        "the warped case moves the last correction's target by the field ({shift:?})"
    );
}

fn require_adapter() -> bool {
    std::env::var("DBSLOC_GPU_REQUIRE_ADAPTER")
        .map(|v| matches!(v.trim(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

#[test]
#[ignore = "full.yml: slow, about 245 s on a software adapter"]
fn snap_on_wgpu_matches_warpdrive_snap() {
    let probe = probe_gpu();
    if !probe.available {
        assert!(
            !require_adapter(),
            "no GPU adapter with DBSLOC_GPU_REQUIRE_ADAPTER set ({})",
            probe.verdict
        );
        eprintln!("skipped: no GPU ({})", probe.verdict);
        return;
    }
    check_engine(RegBackend::Wgpu, "wgpu");
}

#[test]
#[ignore = "full.yml: slow, about 105 s"]
fn snap_with_ants_matches_warpdrive_snap() {
    check_engine(RegBackend::Ants, "ants");
}

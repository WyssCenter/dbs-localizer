// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};

use fastwarp_reg::landmark::{interaction_grid, FitOptions, Landmark, LandmarkField};
use fastwarp_reg::transform::field_nifti::read_field_nifti;
use serde_json::Value;

use super::*;
use crate::warp_refine_app::{CorrectionEdit, RecordEdit, RefineFrame};

fn dir(case: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/warpdrive")
        .join(case)
}

fn load(case: &str) -> Value {
    let text = std::fs::read_to_string(dir(case).join("result.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn p3(v: &Value) -> P3 {
    let a = v.as_array().unwrap();
    [
        a[0].as_f64().unwrap(),
        a[1].as_f64().unwrap(),
        a[2].as_f64().unwrap(),
    ]
}

fn pts(v: &Value) -> Vec<P3> {
    v.as_array().unwrap().iter().map(p3).collect()
}

fn grid_field(case: &str, name: &str) -> GridField {
    let f = read_field_nifti(&dir(case).join(name)).unwrap();
    let g = *f.grid();
    let mut out = GridField::zeros(g);
    for n in 0..g.num_voxels() {
        let [i, j, k] = g.ijk(n);
        let v = f.get(i, j, k).unwrap();
        out.data_mut()[n] = [v[0] as f32, v[1] as f32, v[2] as f32];
    }
    out.refresh_active();
    out
}

fn to_polyline(p: P3, line: &[P3]) -> f64 {
    if line.len() < 2 {
        return line.first().map_or(f64::INFINITY, |q| dist(p, *q));
    }
    line.windows(2)
        .map(|w| {
            let d = sub(w[1], w[0]);
            let len2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let t = if len2 > 0.0 {
                let v = sub(p, w[0]);
                ((v[0] * d[0] + v[1] * d[1] + v[2] * d[2]) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            dist(p, add(w[0], scale(d, t)))
        })
        .fold(f64::INFINITY, f64::min)
}

fn curve_distance(a: &[P3], b: &[P3]) -> f64 {
    let ab = a.iter().map(|p| to_polyline(*p, b)).fold(0.0, f64::max);
    let ba = b.iter().map(|p| to_polyline(*p, a)).fold(0.0, f64::max);
    ab.max(ba)
}

fn worst(a: &[P3], b: &[P3]) -> f64 {
    assert_eq!(a.len(), b.len(), "point counts differ");
    a.iter()
        .zip(b)
        .map(|(p, q)| dist(*p, *q))
        .fold(0.0, f64::max)
}

fn sampled(case: &str) {
    let r = load(case);
    let field = grid_field(case, r["field"].as_str().unwrap());
    let points = pts(&r["points_ras"]);
    let forward: Vec<P3> = points.iter().map(|p| through(Some(&field), *p)).collect();
    let inverse: Vec<P3> = points.iter().map(|p| invert_point(&field, *p)).collect();
    let df = worst(&forward, &pts(&r["from_parent_ras"]));
    let di = worst(&inverse, &pts(&r["to_parent_ras"]));
    eprintln!(
        "{case}: grid interpolation {}, transform-from-parent max {df:.2e} mm, transform-to-parent (inverse) max {di:.2e} mm over {} points",
        r["grid"]["interpolation_mode"],
        points.len()
    );
    assert_eq!(r["grid"]["interpolation_mode"], "cubic");
    assert!(df <= 1e-4, "{case}: forward {df}");
    assert!(di <= 0.01, "{case}: inverse {di}");
}

#[test]
fn smudge_grid_interpolation_and_inverse_match_vtk() {
    sampled("grid");
}

#[test]
fn correction_grid_interpolation_and_inverse_match_vtk() {
    sampled("rbf_node");
}

#[test]
fn smudge_weights_match_create_sphere() {
    let r = load("grid");
    let g = Grid::new(
        [41, 41, 41],
        [1.0; 3],
        [-20.0; 3],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    .unwrap();
    for (key, sphere) in r["spheres"].as_object().unwrap() {
        let rv: i64 = key.parse().unwrap();
        let values: Vec<Option<f64>> = sphere
            .as_array()
            .unwrap()
            .iter()
            .map(Value::as_f64)
            .collect();
        if rv == 0 {
            assert!(
                values.iter().all(Option::is_none),
                "WarpDrive's sphere of radius 0 is NaN"
            );
            continue;
        }
        let mut w = GridField::zeros(g);
        let cur = [0.0, 0.0, 0.0];
        let prev = [-1.0, 0.0, 0.0];
        assert!(smudge_step(&mut w, prev, cur, rv as f64));
        let side = (2 * rv + 1) as usize;
        let mut worst_w = 0.0f64;
        for (n, want) in values.iter().enumerate() {
            let (dk, dj, di) = (n / (side * side), (n / side) % side, n % side);
            let node = g.index_to_point([
                (20 - rv + di as i64) as f64,
                (20 - rv + dj as i64) as f64,
                (20 - rv + dk as i64) as f64,
            ]);
            let got = w.cubic(node)[0];
            worst_w = worst_w.max((got - want.unwrap()).abs());
        }
        eprintln!("smudge weights r={rv}: max difference {worst_w:.2e}");
        assert!(worst_w <= 1e-6, "radius {rv} voxels: {worst_w}");
    }
}

#[test]
fn line_resampling_matches_markups_curve() {
    let r = load("curve");
    eprintln!("curve defaults: {}", r["defaults"]);
    for c in r["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let input = pts(&c["input_ras"]);
        let smudged = resample_curve(&input, SAMPLE_STEP_MM);
        let mut line = Vec::new();
        for p in &input {
            draw_add(&mut line, *p);
        }
        let report = |what: &str, ours: &[P3], theirs: &Value| -> (f64, usize) {
            let theirs = pts(theirs);
            if ours.len() != theirs.len() {
                let d = curve_distance(ours, &theirs);
                eprintln!(
                    "curve {name} {what}: {} points here, {} in WarpDrive, curve distance {d:.3e} mm",
                    ours.len(),
                    theirs.len()
                );
                return (d, ours.len().abs_diff(theirs.len()));
            }
            let d = worst(ours, &theirs);
            eprintln!("curve {name} {what}: {} points, max {d:.3e} mm", ours.len());
            (d, 0)
        };
        let mut results = vec![
            report("smudge path", &smudged, &c["smudge_resampled"]),
            report("drawn line", &line, &c["drawn_line"]),
        ];
        let sources = resample_curve(&line, SAMPLE_STEP_MM);
        if c["draw_sources"].is_null() {
            eprintln!(
                "curve {name} draw sources: none in WarpDrive, {} here",
                sources.len()
            );
            assert!(sources.len() < 2, "{name}: WarpDrive stores no drawn line");
        } else {
            results.push(report("draw sources", &sources, &c["draw_sources"]));
        }
        for (k, v) in c["following"].as_object().unwrap() {
            if v.is_null() || sources.len() < 2 {
                assert_eq!(v.is_null(), sources.len() < 2, "{name} following line {k}");
                continue;
            }
            let n: usize = k.parse().unwrap();
            let ours = resample_count(&curve_points(&sources), n);
            results.push(report(&format!("following line n={n}"), &ours, v));
        }
        if matches!(name, "straight" | "pair" | "short" | "arc") {
            assert!(results.iter().all(|(d, n)| *n == 0 && *d <= 0.02), "{name}");
        } else {
            assert!(
                results.iter().all(|(d, n)| *n <= 2 && *d <= 0.35),
                "{name}: the curve type differs (D14) more than recorded"
            );
        }
    }
    for (length, want) in r["straight_lengths"].as_object().unwrap() {
        let l: f64 = length.parse().unwrap();
        let ours = resample_curve(&[[0.0; 3], [l, 0.0, 0.0]], SAMPLE_STEP_MM);
        let xs: Vec<f64> = ours.iter().map(|p| p[0]).collect();
        let want: Vec<f64> = want
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(xs.len(), want.len(), "length {l}: {xs:?} {want:?}");
        assert!(
            xs.iter().zip(&want).all(|(a, b)| (a - b).abs() <= 1e-6),
            "length {l}: {xs:?} {want:?}"
        );
    }
}

fn record_from(steps: &Value, upto: usize) -> RecordEdit {
    let s = &steps[upto];
    let labels: Vec<&str> = s["labels"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    let radii: Vec<f64> = s["radii_text"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().parse().unwrap())
        .collect();
    let src = pts(&s["sources_ras"]);
    let tgt = pts(&s["targets_ras"]);
    let mut out = RecordEdit::empty(RefineFrame::Template);
    out.stiffness = 0.1;
    out.field_spacing_mm = 2.0;
    for i in 0..labels.len() {
        match out.corrections.last_mut() {
            Some(c) if c.name == labels[i] => {
                c.source.push(src[i]);
                c.target.push(tgt[i]);
            }
            _ => out.corrections.push(CorrectionEdit {
                name: labels[i].to_owned(),
                kind: "point".to_owned(),
                radius_mm: radii[i],
                include: true,
                source: vec![src[i]],
                target: vec![tgt[i]],
                snap: None,
            }),
        }
    }
    out
}

fn fit_field(record: &RecordEdit, igrid: &Grid) -> (GridField, f64) {
    let landmarks: Vec<Landmark> = record
        .corrections
        .iter()
        .flat_map(|c| {
            c.source.iter().zip(&c.target).map(|(s, t)| Landmark {
                target: flip_xy(*t),
                source: flip_xy(*s),
                radius: c.radius_mm,
            })
        })
        .collect();
    let (f, report) = LandmarkField::fit(&landmarks, &FitOptions::new(record.stiffness)).unwrap();
    (
        GridField::from_vector_field(&f.evaluate_grid(igrid).unwrap()),
        report.condition,
    )
}

fn residual(u: &GridField, src: &[P3], tgt: &[P3]) -> f64 {
    src.iter()
        .zip(tgt)
        .map(|(s, t)| {
            let (sl, tl) = (flip_xy(*s), flip_xy(*t));
            dist(u.cubic(tl), sub(sl, tl))
        })
        .fold(0.0, f64::max)
}

fn r2_bound(cond: f64, umax: f64) -> f64 {
    f64::max(1e-3, (cond * 1e-7).min(2e-2) * umax)
}

fn has_duplicate(p: &[P3]) -> bool {
    p.iter()
        .enumerate()
        .any(|(i, a)| p[i + 1..].iter().any(|b| dist(*a, *b) < 1e-6))
}

#[test]
fn undo_current_and_modifiable_corrections_match_apply_correction() {
    let r = load("session");
    let g = &r["grid"];
    let field_grid = Grid::new(
        [20, 20, 20],
        [2.0; 3],
        p3(&g["origin_lps"]),
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    .unwrap();
    let igrid = interaction_grid(&field_grid, 2.0).unwrap();
    let steps = r["steps"].as_array().unwrap();
    let mut ours = RecordEdit::empty(RefineFrame::Template);
    ours.stiffness = 0.1;
    ours.field_spacing_mm = 2.0;
    let mut current: Option<GridField> = None;
    let mut exempt: Vec<String> = Vec::new();
    for (n, s) in steps.iter().enumerate() {
        let name = s["name"].as_str().unwrap();
        let radius: f64 = s["radius_text"].as_str().unwrap().parse().unwrap();
        let modifiable = s["modifiable"].as_bool().unwrap();
        let new = NewCorrection {
            kind: "point",
            name: CorrectionName::Plain(name.to_owned()),
            source: pts(&s["new_sources_ras"]),
            target: pts(&s["new_targets_ras"]),
            undo_current: true,
        };
        let cx = CommitContext {
            radius_mm: radius,
            current: current.as_ref(),
            modifiable: modifiable.then_some(&igrid),
        };
        ours = prepare(&ours, new, &cx).unwrap();
        let src: Vec<P3> = ours
            .corrections
            .iter()
            .flat_map(|c| c.source.clone())
            .collect();
        let tgt: Vec<P3> = ours
            .corrections
            .iter()
            .flat_map(|c| c.target.clone())
            .collect();
        let ds = worst(&src, &pts(&s["sources_ras"]));
        let dt = worst(&tgt, &pts(&s["targets_ras"]));
        let wd_field = grid_field("session", s["field_after"].as_str().unwrap());
        let (ours_field, cond) = fit_field(&ours, &igrid);
        let wd_record = record_from(&r["steps"], n);
        let (wd_fit, cond_wd) = fit_field(&wd_record, &igrid);
        let mut df = 0.0f64;
        let mut dw = 0.0f64;
        let mut umax = 0.0f64;
        for k in 0..igrid.num_voxels() {
            let [i, j, kk] = igrid.ijk(k);
            let node = igrid.index_to_point([i as f64, j as f64, kk as f64]);
            df = df.max(dist(wd_field.cubic(node), ours_field.cubic(node)));
            dw = dw.max(dist(wd_field.cubic(node), wd_fit.cubic(node)));
            umax = umax.max(dist(wd_field.cubic(node), [0.0; 3]));
        }
        eprintln!(
            "session {name} (modifiable {modifiable}): sources max {ds:.3e} mm, targets max {dt:.3e} mm, field after the step max {df:.3e} mm (WarpDrive's own landmarks {dw:.3e} mm, condition {cond:.1e}, field max {umax:.2} mm)"
        );
        assert!(ds <= 0.01 && dt <= 0.01, "R7 {name}: {ds} {dt}");
        let wd_src: Vec<P3> = wd_record
            .corrections
            .iter()
            .flat_map(|c| c.source.clone())
            .collect();
        let wd_tgt: Vec<P3> = wd_record
            .corrections
            .iter()
            .flat_map(|c| c.target.clone())
            .collect();
        let checks = [
            (
                "R2",
                dw,
                r2_bound(cond_wd, umax),
                cond_wd,
                &wd_fit,
                &wd_src,
                &wd_tgt,
            ),
            (
                "R7 field",
                df,
                r2_bound(cond, umax).max(0.01),
                cond,
                &ours_field,
                &src,
                &tgt,
            ),
        ];
        for (what, d, bound, k, field, s_pts, t_pts) in checks {
            if d <= bound {
                continue;
            }
            let (ro, rw) = (
                residual(field, s_pts, t_pts),
                residual(&wd_field, s_pts, t_pts),
            );
            eprintln!(
                "  {what} bound {bound:.3e} mm exceeded: reported only (κ > 1e7, no duplicate); landmark residual ours {ro:.3e} mm, WarpDrive {rw:.3e} mm"
            );
            assert!(
                k > 1e7 && !has_duplicate(t_pts) && ro <= rw + 1e-3,
                "{what} {name}: {d} > {bound}"
            );
            exempt.push(format!("{name} {what}"));
        }
        assert_eq!(wd_record.corrections.len(), ours.corrections.len());
        current = Some(ours_field);
    }
    assert_eq!(
        exempt,
        ["smudge_1 R2", "smudge_1 R7 field"],
        "the steps reported only under R2"
    );
}

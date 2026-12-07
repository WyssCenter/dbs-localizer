#![allow(clippy::unwrap_used, clippy::expect_used)]
// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::path::{Path, PathBuf};

use dbsloc_pipeline::norm_refine::{self, Correction, Frame, Record};
use fastwarp_reg::dense_field::compose_field;
use fastwarp_reg::landmark::{FitOptions, Landmark, LandmarkField, Solver};
use fastwarp_reg::transform::field_nifti::read_field_nifti;
use fastwarp_reg::{
    lps_to_ras, ras_to_lps, DisplacementField, Grid, TransformChain, TransformElem, Vec3,
};
use serde_json::Value;

fn dir(case: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/warpdrive")
        .join(case)
}

fn load(case: &str) -> Value {
    let text = std::fs::read_to_string(dir(case).join("result.json")).unwrap();
    serde_json::from_str(&text).unwrap()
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

fn norm(a: Vec3) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn field(case: &str, name: &str) -> DisplacementField {
    read_field_nifti(&dir(case).join(name)).unwrap()
}

fn voxels(grid: &Grid) -> impl Iterator<Item = [usize; 3]> + '_ {
    (0..grid.num_voxels()).map(|n| grid.ijk(n))
}

fn point(grid: &Grid, ijk: [usize; 3]) -> Vec3 {
    grid.index_to_point([ijk[0] as f64, ijk[1] as f64, ijk[2] as f64])
}

struct Stats {
    max: f64,
    rms: f64,
    p99: f64,
    n: usize,
}

fn stats(mut d: Vec<f64>) -> Stats {
    d.sort_by(f64::total_cmp);
    let n = d.len();
    if n == 0 {
        return Stats {
            max: 0.0,
            rms: 0.0,
            p99: 0.0,
            n,
        };
    }
    let rms = (d.iter().map(|x| x * x).sum::<f64>() / n as f64).sqrt();
    let p99 = d[((n as f64 * 0.99).ceil() as usize).clamp(1, n) - 1];
    Stats {
        max: d[n - 1],
        rms,
        p99,
        n,
    }
}

fn fit_on(landmarks: &[Landmark], options: &FitOptions, grid: &Grid) -> (Vec<Vec3>, usize, f64) {
    let (f, report) = LandmarkField::fit(landmarks, options).unwrap();
    let values = f.evaluate_grid(grid).unwrap();
    let data = voxels(grid)
        .map(|ijk| values.data()[grid.linear_index(ijk[0], ijk[1], ijk[2])])
        .collect();
    (data, report.rank, report.condition)
}

fn diffs(ours: &[Vec3], reference: &DisplacementField) -> Stats {
    let grid = *reference.grid();
    stats(
        voxels(&grid)
            .zip(ours)
            .map(|(ijk, u)| norm(sub(*u, reference.get(ijk[0], ijk[1], ijk[2]).unwrap())))
            .collect(),
    )
}

fn r2_bound(cond: f64, umax: f64) -> f64 {
    (1e-3f64).max((cond * 1e-7).min(2e-2) * umax)
}

fn has_duplicate(landmarks: &[Landmark]) -> bool {
    landmarks.iter().enumerate().any(|(i, a)| {
        landmarks[i + 1..]
            .iter()
            .any(|b| norm(sub(a.target, b.target)) < 1e-6)
    })
}

fn residual(field: &DisplacementField, landmarks: &[Landmark]) -> f64 {
    landmarks
        .iter()
        .map(|l| {
            let u = field.displacement_at(l.target).unwrap_or([0.0; 3]);
            norm(sub(u, sub(l.source, l.target)))
        })
        .fold(0.0, f64::max)
}

#[test]
fn field_matches_fiducial_registration_variable_rbf() {
    let r = load("rbf");
    let mut svd_checked = 0;
    let mut exempt: Vec<String> = Vec::new();
    for c in r["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let fixed = points(&c["fixed"]);
        let moving = points(&c["moving"]);
        let radii: Vec<f64> = c["radii"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let stiffness = c["stiffness"].as_f64().unwrap();
        let landmarks: Vec<Landmark> = fixed
            .iter()
            .zip(&moving)
            .zip(&radii)
            .map(|((t, s), r)| Landmark {
                target: *t,
                source: *s,
                radius: *r,
            })
            .collect();
        let reference = field("rbf", c["field"].as_str().unwrap());
        let grid = *reference.grid();
        let (ours, rank, cond) = fit_on(&landmarks, &FitOptions::new(stiffness), &grid);
        let (_, largest) = {
            let (_, rep) = LandmarkField::fit(
                &landmarks,
                &FitOptions {
                    solver: Solver::PseudoInverse,
                    ..FitOptions::new(stiffness)
                },
            )
            .unwrap();
            (rep.rank, rep.largest_singular_value)
        };
        let relative = FitOptions {
            stiffness,
            singular_value_cutoff: 1e-6 * largest,
            solver: Solver::PseudoInverse,
        };
        let (ours_rel, rank_rel, _) = fit_on(&landmarks, &relative, &grid);
        let s = diffs(&ours, &reference);
        let s_rel = diffs(&ours_rel, &reference);
        let umax = voxels(&grid)
            .map(|ijk| norm(reference.get(ijk[0], ijk[1], ijk[2]).unwrap()))
            .fold(0.0, f64::max);
        eprintln!(
            "rbf {name:16} M={:3} cond={cond:9.3e} rank={rank} max={:.2e} rms={:.2e} | relative cutoff rank={rank_rel} max={:.2e}",
            landmarks.len(),
            s.max,
            s.rms,
            s_rel.max
        );
        let bound = r2_bound(cond, umax);
        eprintln!("    reference field max {umax:.2} mm, R2 bound {bound:.2e} mm");
        if cond <= 1e4 {
            assert!(
                s.max <= 1e-3 && s.rms <= 1e-4,
                "{name}: R1 max {} rms {}",
                s.max,
                s.rms
            );
        } else if s.max > bound {
            let data = ours.iter().flat_map(|u| u.map(|x| x as f32)).collect();
            let ours_field = DisplacementField::new(grid, data).unwrap();
            let (ro, rr) = (
                residual(&ours_field, &landmarks),
                residual(&reference, &landmarks),
            );
            eprintln!(
                "    R2 bound exceeded: reported only (κ > 1e7, no duplicate); landmark residual ours {ro:.3e} mm, reference {rr:.3e} mm"
            );
            assert!(
                cond > 1e7 && !has_duplicate(&landmarks) && ro <= rr + 1e-3,
                "{name}: R2 max {} > {bound}",
                s.max
            );
            exempt.push(name.to_owned());
        }
        if name.starts_with("dup_") || name.starts_with("neardup_") {
            assert_eq!(
                rank,
                landmarks.len() - 1,
                "{name}: the duplicate is dropped"
            );
        }
        if name.starts_with("svd_window") {
            assert_eq!(rank, 2, "{name}: the absolute cutoff keeps both directions");
            assert_eq!(rank_rel, 1, "{name}: a relative cutoff drops one");
            assert!(
                s.max * 20.0 < s_rel.max,
                "{name}: the reference follows the absolute cutoff ({} vs {})",
                s.max,
                s_rel.max
            );
            svd_checked += 1;
        }
        if name == "svd_below" {
            assert_eq!(rank, 1, "{name}: both cutoffs drop the small direction");
            assert!(s.max <= 1e-3, "{name}: max {}", s.max);
        }
    }
    assert_eq!(svd_checked, 1);
    assert_eq!(exempt, ["mixed20_l0"], "the sets reported only under R2");
}

#[test]
fn field_through_slicer_markups_matches() {
    let r = load("rbf_node");
    let selected: Vec<bool> = r["selected"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_bool().unwrap())
        .collect();
    let radii: Vec<f64> = r["radii_text"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().parse().unwrap())
        .collect();
    let targets = points(&r["targets_ras"]);
    let sources = points(&r["sources_ras"]);
    let landmarks: Vec<Landmark> = (0..targets.len())
        .filter(|i| selected[*i])
        .map(|i| Landmark {
            target: ras_to_lps(targets[i]),
            source: ras_to_lps(sources[i]),
            radius: radii[i],
        })
        .collect();
    let reference = field("rbf_node", "field.nii.gz");
    let grid = *reference.grid();
    let stiffness = r["stiffness"].as_f64().unwrap();
    let (ours, _, cond) = fit_on(&landmarks, &FitOptions::new(stiffness), &grid);
    let s = diffs(&ours, &reference);
    eprintln!(
        "rbf_node: cond={cond:.3e} max={:.2e} rms={:.2e} (unselected point left out)",
        s.max, s.rms
    );
    assert!(cond <= 1e4);
    assert!(
        s.max <= 1e-3 && s.rms <= 1e-4,
        "max {} rms {}",
        s.max,
        s.rms
    );
}

fn base_displacement(r: &Value, y: Vec3) -> Vec3 {
    let a = &r["base"]["affine"];
    let o = v3(&r["base"]["offset"]);
    let row = |i: usize| v3(&a[i]);
    let dot = |u: Vec3, v: Vec3| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let tau = std::f64::consts::TAU;
    [
        dot(row(0), y) + o[0] + 2.0 * (tau * y[1] / 50.0).sin(),
        dot(row(1), y) + o[1] + 1.5 * (tau * y[2] / 45.0 + 0.3).sin(),
        dot(row(2), y) + o[2] + (tau * y[0] / 55.0 + 0.7).sin(),
    ]
}

fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn chain(f: DisplacementField) -> TransformChain {
    let mut c = TransformChain::new();
    c.push(TransformElem::DisplacementField(f));
    c
}

fn session_record(r: &Value) -> Record {
    let names: Vec<&str> = r["names"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    let radii: Vec<f64> = r["radii_text"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().parse().unwrap())
        .collect();
    let src = points(&r["sources_ras"]);
    let tgt = points(&r["targets_ras"]);
    let mut corrections: Vec<Correction> = Vec::new();
    for i in 0..names.len() {
        let kind = if names[i].starts_with("fixed") {
            "fixed"
        } else if names[i].starts_with("Shrink") {
            "shrink"
        } else {
            "point"
        };
        match corrections.last_mut() {
            Some(c) if c.name == names[i] => {
                c.source.push(src[i]);
                c.target.push(tgt[i]);
            }
            _ => corrections.push(Correction {
                name: names[i].to_owned(),
                kind: kind.to_owned(),
                radius_mm: radii[i],
                include: true,
                source: vec![src[i]],
                target: vec![tgt[i]],
                snap: None,
                created: None,
            }),
        }
    }
    Record {
        version: 1,
        state: None,
        frame: Frame::Template,
        space: None,
        stiffness: r["stiffness"].as_f64().unwrap_or(0.1),
        field_spacing_mm: 2.0,
        corrections,
        base: None,
        applied: None,
        reapplied: None,
        imported_from: None,
        exported: None,
        software: None,
    }
}

fn inside(grid: &Grid, p: Vec3) -> bool {
    let c = grid.point_to_index(p);
    let n = grid.size();
    (0..3).all(|a| c[a] >= 0.0 && c[a] <= (n[a] - 1) as f64)
}

fn near_targets(p: Vec3, targets: &[(Vec3, f64)], radii: f64) -> bool {
    targets.iter().any(|(t, r)| norm(sub(p, *t)) <= radii * r)
}

#[test]
fn bake_matches_composite_to_grid_transform() {
    let r = load("bake");
    let fwd = field("bake", "base_forward.nii.gz");
    let inv = field("bake", "base_inverse.nii.gz");
    let template = *fwd.grid();
    let native = *inv.grid();
    let auto_forward = chain(fwd);
    let auto_inverse = chain(inv);
    let record = session_record(&r);
    let fit = norm_refine::fit_correction(&auto_forward, &auto_inverse, &record, &template, None)
        .unwrap();
    let support: Vec<(Vec3, f64)> = record
        .corrections
        .iter()
        .flat_map(|c| c.target.iter().map(move |t| (ras_to_lps(*t), c.radius_mm)))
        .collect();
    let ours = compose_field(&fit.forward, &template).unwrap();
    let baked = field("bake", "baked_forward.nii.gz");
    let auto = compose_field(&auto_forward, &template).unwrap();
    let landmarks = norm_refine::landmarks(&record).unwrap();
    let (exact, _) = LandmarkField::fit(&landmarks, &FitOptions::new(record.stiffness)).unwrap();
    let correction = field("bake", "correction.nii.gz");
    let cgrid = *correction.grid();
    let fit_level = stats(
        voxels(&cgrid)
            .map(|ijk| {
                let x = point(&cgrid, ijk);
                norm(sub(
                    exact.evaluate_exact(x),
                    correction.get(ijk[0], ijk[1], ijk[2]).unwrap(),
                ))
            })
            .collect(),
    );
    let mut d = Vec::new();
    let mut strip = Vec::new();
    let mut d_ref_truth = Vec::new();
    let mut d_ours_truth = Vec::new();
    let mut moved = 0.0f64;
    for ijk in voxels(&template) {
        let y = point(&template, ijk);
        if !near_targets(y, &support, 3.0) {
            continue;
        }
        let a = ours.get(ijk[0], ijk[1], ijk[2]).unwrap();
        let b = baked.get(ijk[0], ijk[1], ijk[2]).unwrap();
        if !inside(&cgrid, y) {
            strip.push(norm(sub(a, b)));
            continue;
        }
        let c = auto.get(ijk[0], ijk[1], ijk[2]).unwrap();
        let yu = add(y, exact.evaluate_exact(y));
        let truth = sub(add(yu, base_displacement(&r, yu)), y);
        moved = moved.max(norm(sub(b, c)));
        d.push(norm(sub(a, b)));
        d_ref_truth.push(norm(sub(b, truth)));
        d_ours_truth.push(norm(sub(a, truth)));
    }
    let s = stats(d);
    let rt = stats(d_ref_truth);
    let ot = stats(d_ours_truth);
    eprintln!(
        "bake: correction on the interaction grid vs our exact fit max={:.3e} rms={:.3e}",
        fit_level.max, fit_level.rms
    );
    eprintln!(
        "bake forward: {} voxels in the support, p99={:.3e} max={:.3e} rms={:.3e} (correction moves up to {moved:.2} mm; minimum Jacobian {:.3})",
        s.n, s.p99, s.max, s.rms, fit.jacobian_min
    );
    eprintln!(
        "bake forward vs the exact composition: WarpDrive p99={:.3e} max={:.3e}; ours p99={:.3e} max={:.3e}",
        rt.p99, rt.max, ot.p99, ot.max
    );
    let st = stats(strip);
    eprintln!(
        "bake forward outside the interaction grid (D15): {} voxels in the support, p99={:.3e} max={:.3e} rms={:.3e}",
        st.n, st.p99, st.max, st.rms
    );
    assert!(st.n > 0 && st.max <= 0.1, "D15 forward: {}", st.max);
    assert!(moved > 1.0, "the bake holds the correction");
    assert!(fit.jacobian_min >= 0.2);
    assert!(
        s.p99 <= 0.05 && s.max <= 0.25,
        "R3: p99 {} max {}",
        s.p99,
        s.max
    );

    let ours = compose_field(&fit.inverse, &native).unwrap();
    let baked = field("bake", "baked_inverse.nii.gz");
    let mut d = Vec::new();
    let mut strip = Vec::new();
    for ijk in voxels(&native) {
        let x = point(&native, ijk);
        let y = auto_inverse.apply(x);
        if !near_targets(y, &support, 3.0) {
            continue;
        }
        let a = ours.get(ijk[0], ijk[1], ijk[2]).unwrap();
        let b = baked.get(ijk[0], ijk[1], ijk[2]).unwrap();
        if inside(&cgrid, y) {
            d.push(norm(sub(a, b)));
        } else {
            strip.push(norm(sub(a, b)));
        }
    }
    let st = stats(strip);
    eprintln!(
        "bake inverse outside the interaction grid (D15): {} voxels in the support, p99={:.3e} max={:.3e} rms={:.3e}",
        st.n, st.p99, st.max, st.rms
    );
    assert!(st.n > 0 && st.max <= 1.5, "D15 inverse: {}", st.max);
    let s = stats(d);
    eprintln!(
        "bake inverse: {} voxels in the support, p99={:.3e} max={:.3e} rms={:.3e}",
        s.n, s.p99, s.max, s.rms
    );
    assert!(
        s.p99 <= 0.1 && s.max <= 0.5,
        "R4: p99 {} max {}",
        s.p99,
        s.max
    );
}

#[test]
fn frame_switch_matches_invert_source_target_nodes() {
    let r = load("frame");
    let mut template = r.clone();
    template["sources_ras"] = r["template"]["sources_ras"].clone();
    template["targets_ras"] = r["template"]["targets_ras"].clone();
    template["stiffness"] = Value::from(0.1);
    let record = session_record(&template);
    let auto_forward = chain(field("bake", "base_forward.nii.gz"));
    let auto_inverse = chain(field("bake", "base_inverse.nii.gz"));
    let native =
        norm_refine::convert_frame(&record, Frame::Native, &auto_forward, &auto_inverse).unwrap();
    let back =
        norm_refine::convert_frame(&native, Frame::Template, &auto_forward, &auto_inverse).unwrap();
    let flat = |rec: &Record| -> (Vec<Vec3>, Vec<Vec3>) {
        (
            rec.corrections
                .iter()
                .flat_map(|c| c.source.clone())
                .collect(),
            rec.corrections
                .iter()
                .flat_map(|c| c.target.clone())
                .collect(),
        )
    };
    let compare = |ours: &[Vec3], theirs: &[Vec3]| -> f64 {
        assert_eq!(ours.len(), theirs.len());
        ours.iter()
            .zip(theirs)
            .map(|(a, b)| norm(sub(*a, *b)))
            .fold(0.0, f64::max)
    };
    let (ns, nt) = flat(&native);
    let ds = compare(&ns, &points(&r["native"]["sources_ras"]));
    let dt = compare(&nt, &points(&r["native"]["targets_ras"]));
    let (bs, bt) = flat(&back);
    let (os, ot) = flat(&record);
    let ours_round = compare(&bs, &os).max(compare(&bt, &ot));
    let theirs_round = compare(&points(&r["back"]["sources_ras"]), &os)
        .max(compare(&points(&r["back"]["targets_ras"]), &ot));
    let db = compare(&bs, &points(&r["back"]["sources_ras"]))
        .max(compare(&bt, &points(&r["back"]["targets_ras"])));
    let exact_native = |p: &Vec3| -> Vec3 {
        let y = ras_to_lps(*p);
        lps_to_ras(add(y, base_displacement(&r, y)))
    };
    let ens: Vec<Vec3> = ot.iter().map(exact_native).collect();
    let ent: Vec<Vec3> = os.iter().map(exact_native).collect();
    let ours_exact = compare(&ns, &ens).max(compare(&nt, &ent));
    let theirs_exact = compare(&points(&r["native"]["sources_ras"]), &ens)
        .max(compare(&points(&r["native"]["targets_ras"]), &ent));
    let pair = os
        .iter()
        .chain(&ot)
        .map(|p| {
            let y = ras_to_lps(*p);
            norm(sub(auto_inverse.apply(auto_forward.apply(y)), y))
        })
        .fold(0.0, f64::max);
    eprintln!(
        "frame: to native vs WarpDrive max {:.3e} mm (sources) {:.3e} mm (targets); vs the exact map ours {ours_exact:.3e} mm, WarpDrive {theirs_exact:.3e} mm",
        ds, dt
    );
    eprintln!(
        "frame: back to template vs WarpDrive {db:.3e} mm; round trip ours {ours_round:.3e} mm (automatic pair consistency {pair:.3e} mm), WarpDrive {theirs_round:.3e} mm"
    );
    assert!(ds.max(dt) <= 0.05, "R6 landmarks {ds} {dt}");
    assert!(ours_exact <= 0.05, "R6 exact map {ours_exact}");
    assert!(
        ours_round <= pair + 1e-3,
        "R6 round trip {ours_round} > {pair} + 1e-3"
    );
}

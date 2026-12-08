// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::needless_range_loop)]

use std::path::PathBuf;

use dbsloc_ctsim::case::border_margin_mm;
use dbsloc_ctsim::geometry::{GeometryOverrides, LeadGeometry, PerturbScale, Perturbation};
use dbsloc_ctsim::nifti::{decode_i16, NiftiI16};
use dbsloc_ctsim::vec3::{axpy, wrap_deg};
use dbsloc_ctsim::{sets, simulate_case, validate, CaseSpec, LeadModel, Protocol, Truth};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dbsloc-ctsim-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
#[ignore = "full.yml: slow, about 15 s"]
fn self_validation_passes_on_the_default_protocol() {
    let t = std::time::Instant::now();
    let r = validate::run(&Protocol::default()).unwrap();
    eprintln!(
        "{}self-validation: {:.1} s",
        r.markdown(),
        t.elapsed().as_secs_f64()
    );
    assert!(r.passed(), "{}", r.markdown());
}

#[test]
#[ignore = "full.yml: slow, about 36 s"]
fn helical_protocols_pass_water_and_slice_profile() {
    use dbsloc_ctsim::{Helical, HelicalInterpolation};
    for h in [
        Helical::new(16, 0.75, 1.0, HelicalInterpolation::Li180, 1.0),
        Helical::new(64, 0.625, 1.5, HelicalInterpolation::Li180, 1.0),
        Helical::new(16, 0.75, 0.5, HelicalInterpolation::Li360, 1.0),
    ] {
        let p = Protocol {
            helical: Some(h),
            ..Protocol::default()
        };
        let t = std::time::Instant::now();
        let r = validate::run_helical(&p).unwrap();
        eprintln!("{}{:.1} s", r.markdown(), t.elapsed().as_secs_f64());
        assert!(r.passed(), "{}", r.markdown());
    }
}

#[test]
#[ignore = "full.yml: slow, about 127 s"]
fn helical_case_is_deterministic_and_axial_stays_axial() {
    let cases = sets::helical();
    let pick: Vec<CaseSpec> = cases
        .iter()
        .filter(|c| c.factor == "helical 16x0.75 p1 180li" && c.polar_deg == 30.0)
        .take(1)
        .cloned()
        .collect();
    assert_eq!(pick.len(), 1);
    simulate_and_check("helical-sample", &pick);
    let dir = scratch("helical-sidecar");
    let out = simulate_case(&pick[0], &dir).unwrap();
    let side: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out.ct.with_extension("json")).unwrap())
            .unwrap();
    assert_eq!(side["ScanOptions"], "HELICAL MODE");
    assert_eq!(side["TableFeedPerRotation"], 12.0);
    let _ = std::fs::remove_dir_all(&dir);
    let text = serde_json::to_string(&sets::quick()[0]).unwrap();
    assert!(!text.contains("helical"), "axial cases keep their JSON");
    assert!(
        !text.contains("tilt_azimuth"),
        "default-azimuth cases keep their JSON"
    );
}

#[test]
#[ignore = "full.yml: slow, about 39 s"]
fn tilt_azimuth_sets_the_axis_and_default_draw_is_unchanged() {
    let dir = scratch("azimuth");
    let mut spec = sets::quick().remove(0);
    spec.polar_deg = 40.0;
    let default = simulate_case(&spec, &dir).unwrap();
    let again = simulate_case(&spec, &dir).unwrap();
    assert_eq!(
        default.truth.leads[0].azimuth_deg,
        again.truth.leads[0].azimuth_deg
    );
    assert!((default.truth.leads[0].azimuth_deg - 90.0).abs() <= 15.0);
    spec.tilt_azimuth_deg = Some(200.0);
    let custom = simulate_case(&spec, &dir).unwrap();
    let near = |a: f64, b: f64| {
        let d = (a - b).rem_euclid(360.0);
        d.min(360.0 - d) < 1e-9
    };
    assert!(near(custom.truth.leads[0].azimuth_deg, 200.0));
    assert!(near(custom.truth.leads[1].azimuth_deg, 340.0));
    assert!(custom.truth.leads[0].axis[0] < 0.0 && custom.truth.leads[0].axis[1] < 0.0);
    let _ = std::fs::remove_dir_all(&dir);
}

fn simulate_and_check(name: &str, cases: &[CaseSpec]) {
    let dir = scratch(name);
    let t = std::time::Instant::now();
    for spec in cases {
        let out = simulate_case(spec, &dir).unwrap();
        let ct = decode_i16(&std::fs::read(&out.ct).unwrap()).unwrap();
        check_leads(&spec.id, &ct, &out.truth);
        for f in [
            out.reconstruction.clone(),
            out.dataset.join("truth.json"),
            out.ct.with_extension("json"),
        ] {
            let v: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
            assert!(v.is_object(), "{}", f.display());
        }
    }
    eprintln!(
        "{name}: {} cases in {:.1} s",
        cases.len(),
        t.elapsed().as_secs_f64()
    );
    let again = scratch(&format!("{name}-again"));
    let spec = &cases[cases.len() / 2];
    let a = std::fs::read(simulate_case(spec, &again).unwrap().ct).unwrap();
    let b = std::fs::read(
        dir.join(&spec.id)
            .join("rawdata")
            .join(format!("sub-{}", spec.subject()))
            .join("ses-postop")
            .join("anat")
            .join(format!("sub-{}_ses-postop_CT.nii", spec.subject())),
    )
    .unwrap();
    assert_eq!(a, b, "deterministic for a seed");
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&again);
}

#[test]
#[ignore = "full.yml: slow, about 77 s"]
fn quick_set_one_case_per_model() {
    let cases: Vec<CaseSpec> = sets::quick().into_iter().step_by(6).collect();
    let mut models: Vec<&str> = cases.iter().map(|c| c.model.catalogue_name()).collect();
    models.dedup();
    assert_eq!(models.len(), 4);
    simulate_and_check("quick-sample", &cases);
}

#[test]
#[ignore = "full.yml: all 24 quick cases take about 60 s on 4 threads"]
fn quick_set_simulates_every_case() {
    simulate_and_check("quick", &sets::quick());
}

#[test]
#[ignore = "full.yml: slow, about 24 s"]
fn marker_direction_in_the_ct_matches_the_true_roll() {
    let dir = scratch("roll-sense");
    let spec = CaseSpec {
        id: "roll-sense".into(),
        set: "test".into(),
        seed: 5,
        model: LeadModel::BostonCartesiaX,
        reco_model: None,
        theta_deg: [60.0, 150.0],
        polar_deg: 0.0,
        inter_lead_mm: 24.0,
        perturbation: PerturbScale::None,
        reco_error_scale: 0.0,
        protocol: Protocol {
            i0: None,
            ..Protocol::quick()
        },
        factor: "test".into(),
        geometry: GeometryOverrides::default(),
        mirror_pair: false,
        tilt_azimuth_deg: None,
    };
    let out = simulate_case(&spec, &dir).unwrap();
    let ct = decode_i16(&std::fs::read(&out.ct).unwrap()).unwrap();
    let inv = invert(&ct.affine);
    let geom = LeadGeometry::build(
        spec.model,
        &Perturbation::default(),
        &GeometryOverrides::default(),
    );
    let strip = geom
        .parts
        .iter()
        .find(|p| p.label == "marker strip")
        .unwrap();
    let zm = 0.5 * (strip.z0 + strip.z1);
    for (k, lead) in out.truth.leads.iter().enumerate() {
        assert!(
            wrap_deg(lead.roll_deg - spec.theta_deg[k]).abs() < 1e-9,
            "{}: roll of a vertical lead equals its theta",
            lead.side
        );
        let c = axpy(lead.apex, zm, lead.axis);
        let k = apply(&inv, c)[2].round() as usize;
        let (mut sx, mut sy, mut sw) = (0.0, 0.0, 0.0);
        for j in 0..ct.dims[1] {
            for i in 0..ct.dims[0] {
                let p = apply(&ct.affine, [i as f64, j as f64, k as f64]);
                let (dx, dy) = (p[0] - c[0], p[1] - c[1]);
                if dx.hypot(dy) > 2.5 {
                    continue;
                }
                let h = f64::from(ct.data[(k * ct.dims[1] + j) * ct.dims[0] + i]);
                let w = (h - 2000.0).max(0.0);
                sx += w * dx;
                sy += w * dy;
                sw += w;
            }
        }
        assert!(sw > 0.0, "{}: no marker metal in slice {k}", lead.side);
        let roll = f64::atan2(-sx / sw, sy / sw).to_degrees();
        let err = wrap_deg(roll - lead.roll_deg);
        assert!(
            err.abs() < 15.0,
            "{}: marker points to roll {roll:.1}, truth {:.1}",
            lead.side,
            lead.roll_deg
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "full.yml: default protocol, strided sample of the full and null sets"]
fn full_and_null_sets_sample() {
    let dir = scratch("full");
    let full = sets::full();
    let edges = [
        full.iter().find(|c| c.polar_deg > 65.0),
        full.iter()
            .find(|c| c.factor == "sensight pieces curved 90" && c.polar_deg >= 50.0),
        full.iter()
            .find(|c| c.factor == "defaults 0.2" && c.model == LeadModel::MedtronicB33005),
    ];
    let edges: Vec<CaseSpec> = edges.into_iter().map(|c| c.unwrap().clone()).collect();
    for spec in full
        .iter()
        .step_by(360)
        .cloned()
        .chain(edges)
        .chain(sets::null().into_iter().step_by(14))
    {
        let t = std::time::Instant::now();
        let out = simulate_case(&spec, &dir).unwrap();
        let ct = decode_i16(&std::fs::read(&out.ct).unwrap()).unwrap();
        check_leads(&spec.id, &ct, &out.truth);
        eprintln!(
            "{} ({}, {}): {:.1} s",
            spec.id,
            spec.factor,
            spec.model.catalogue_name(),
            t.elapsed().as_secs_f64()
        );
        let _ = std::fs::remove_dir_all(&out.dataset);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn check_leads(id: &str, ct: &NiftiI16, truth: &Truth) {
    let inv = invert(&ct.affine);
    for lead in &truth.leads {
        assert!(lead.roll_deg > -180.0 && lead.roll_deg <= 180.0);
        for (name, p) in [("head", lead.head), ("tail", lead.tail)] {
            let v = apply(&inv, p);
            assert!(v.iter().all(|x| *x > -0.5), "{id}: {name} outside the CT");
            let (i, j, k) = (
                v[0].round() as usize,
                v[1].round() as usize,
                v[2].round() as usize,
            );
            assert!(
                i < ct.dims[0] && j < ct.dims[1] && k < ct.dims[2],
                "{id}: {name} outside the CT"
            );
            let h = ct.data[(k * ct.dims[1] + j) * ct.dims[0] + i];
            assert!(
                h > 1500,
                "{id}: {h} HU at the {name} of the {} lead",
                lead.side
            );
        }
        let normal = slice_normal(&ct.affine);
        let need = border_margin_mm(lead.axis, normal);
        let spacing = [0, 1].map(|c| {
            (ct.affine[0][c].powi(2) + ct.affine[1][c].powi(2) + ct.affine[2][c].powi(2)).sqrt()
        });
        for f in 0..=20 {
            let s = f64::from(f) / 20.0;
            let p = [0, 1, 2].map(|r| lead.apex[r] * (1.0 - s) + lead.top[r] * s);
            let v = apply(&inv, p);
            for a in 0..2 {
                let room = v[a].min(ct.dims[a] as f64 - 1.0 - v[a]) * spacing[a];
                assert!(
                    room >= need - 1e-6,
                    "{id}: {} lead {room:.1} mm from the border, needs {need:.1} mm",
                    lead.side
                );
            }
        }
        let v = apply(&inv, lead.top);
        assert!(
            v.iter().all(|x| *x > -0.5)
                && v[0] < ct.dims[0] as f64 - 0.5
                && v[1] < ct.dims[1] as f64 - 0.5
                && v[2] < ct.dims[2] as f64 - 0.5,
            "{id}: top of the {} marker outside the CT",
            lead.side
        );
    }
}

fn slice_normal(a: &[[f64; 4]; 3]) -> [f64; 3] {
    let (c0, c1) = ([a[0][0], a[1][0], a[2][0]], [a[0][1], a[1][1], a[2][1]]);
    let n = [
        c0[1] * c1[2] - c0[2] * c1[1],
        c0[2] * c1[0] - c0[0] * c1[2],
        c0[0] * c1[1] - c0[1] * c1[0],
    ];
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    n.map(|x| x / l)
}

fn invert(a: &[[f64; 4]; 3]) -> [[f64; 4]; 3] {
    let m = [
        [a[0][0], a[0][1], a[0][2]],
        [a[1][0], a[1][1], a[1][2]],
        [a[2][0], a[2][1], a[2][2]],
    ];
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let mut inv = [[0.0; 4]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let (r1, r2) = ((c + 1) % 3, (c + 2) % 3);
            let (c1, c2) = ((r + 1) % 3, (r + 2) % 3);
            inv[r][c] = (m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]) / det;
        }
    }
    for r in 0..3 {
        inv[r][3] = -(0..3).map(|c| inv[r][c] * a[c][3]).sum::<f64>();
    }
    inv
}

fn apply(a: &[[f64; 4]; 3], p: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|r| a[r][0] * p[0] + a[r][1] * p[1] + a[r][2] * p[2] + a[r][3])
}

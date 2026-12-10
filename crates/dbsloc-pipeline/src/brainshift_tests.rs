// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

#![allow(clippy::unwrap_used)]

use super::*;

const I3: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn grid(size: [usize; 3], spacing: f64, origin_lps: [f64; 3]) -> Grid {
    Grid::new(size, [spacing; 3], origin_lps, I3).unwrap()
}

fn blob(g: &Grid, centre_lps: [f64; 3], sigma: f64) -> Volume<f64> {
    let gauss = |p: Vec3, c: [f64; 3], s: f64| {
        let d2: f64 = (0..3).map(|a| (p[a] - c[a]).powi(2)).sum();
        (-d2 / (2.0 * s * s)).exp()
    };
    let second = [
        centre_lps[0] + 6.0,
        centre_lps[1] - 4.0,
        centre_lps[2] + 3.0,
    ];
    let data = (0..g.num_voxels())
        .map(|lin| {
            let p = g.index_to_point(g.ijk(lin).map(|v| v as f64));
            100.0 * gauss(p, centre_lps, sigma) + 60.0 * gauss(p, second, 0.6 * sigma)
        })
        .collect();
    Volume::from_vec(*g, data).unwrap()
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

#[test]
fn tone_map_follows_the_heuristic_saw_tooth() {
    let cases = [
        (-1.0, 0.0),
        (0.0, 0.0),
        (40.0, 0.5),
        (79.9, 79.9 / 80.0),
        (80.0, 0.0),
        (690.0, 0.5),
        (1299.9, 1219.9 / 1220.0),
        (1300.0, 1.0),
        (3000.0, 1.0),
    ];
    for (hu, want) in cases {
        assert!(
            close(tone_map_ct(hu), want, 1e-12),
            "{hu}: {}",
            tone_map_ct(hu)
        );
    }
    assert_eq!(tone_map_ct(f64::NAN), 0.0);
}

#[test]
fn the_schedule_switches_above_256_voxels() {
    let small = Schedule::for_box([256, 100, 256]);
    assert_eq!(small.shrink_factors, vec![8, 4, 2, 2, 1]);
    assert_eq!(small.smoothing_sigmas, vec![3.0, 2.0, 1.0, 0.0, 0.0]);
    let large = Schedule::for_box([100, 257, 10]);
    assert_eq!(large.shrink_factors, vec![12, 8, 4, 2, 1]);
    assert_eq!(large.smoothing_sigmas, vec![4.0, 3.0, 2.0, 1.0, 1.0]);
    assert_eq!(large.iterations, vec![1000, 500, 250, 100, 0]);
    assert_eq!(
        large.json(),
        json!({
            "convergence": "[1000x500x250x100x0,1e-6,10]",
            "shrink_factors": "12x8x4x2x1",
            "smoothing_sigmas": "4x3x2x1x1vox",
            "fine_schedule": "lead_dbs",
        })
    );
}

#[test]
fn bb_uses_the_half_voxel_rule() {
    assert!(bb_contains_ras([-53.0 - 0.109, -63.0, -25.0]));
    assert!(!bb_contains_ras([-53.0 - 0.111, -63.0, -25.0]));
    let top = -25.0 + 264.5 * 0.22;
    assert!(bb_contains_ras([0.0, 0.0, top - 1e-9]));
    assert!(!bb_contains_ras([0.0, 0.0, top]));
}

#[test]
fn box_from_an_identity_normalization_crops_the_anchor_with_a_rim() {
    let anchor = grid([61, 61, 61], 2.0, [-60.0, -60.0, -60.0]);
    let b = box_from_anchor(&anchor, &|p| p, BOX_VOXEL_MM).unwrap();
    assert_eq!(b.origin_ras, [-54.0, -62.0, -26.0]);
    assert_eq!(b.size, [276, 271, 151]);
    assert_eq!(b.voxel_mm, 0.4);
    let g = b.grid().unwrap();
    let first = lps_to_ras(g.index_to_point([0.0; 3]));
    assert_eq!(first, [-54.0, -62.0, -26.0]);
    let next = lps_to_ras(g.index_to_point([1.0, 1.0, 1.0]));
    assert!(
        close(next[0], -53.6, 1e-12)
            && close(next[1], -61.6, 1e-12)
            && close(next[2], -25.6, 1e-12)
    );
    let a = b.ras_affine();
    assert_eq!(a[0], [0.4, 0.0, 0.0, -54.0]);
    assert!(Schedule::for_box(b.size).shrink_factors[0] == 12);
}

#[test]
fn box_follows_a_shifted_normalization_and_reports_an_empty_overlap() {
    let anchor = grid([61, 61, 61], 2.0, [-60.0, -60.0, -60.0]);
    let shifted = box_from_anchor(&anchor, &|p| [p[0], p[1], p[2] + 10.0], BOX_VOXEL_MM).unwrap();
    assert_eq!(shifted.origin_ras[2], -36.0);
    let e = box_from_anchor(&anchor, &|p| [p[0] + 1000.0, p[1], p[2]], BOX_VOXEL_MM).unwrap_err();
    assert!(e.starts_with("E_SCRF_box:"), "{e}");
}

#[test]
fn the_bspline_interpolates_the_samples_and_keeps_a_constant() {
    let g = grid([7, 6, 5], 1.0, [0.0; 3]);
    let data: Vec<f64> = (0..g.num_voxels())
        .map(|i| ((i * 37 % 11) as f64) - 3.0)
        .collect();
    let vol = Volume::from_vec(g, data.clone()).unwrap();
    let s = BSpline4::new(&vol);
    for lin in [0, 5, 17, 63, g.num_voxels() - 1] {
        let ijk = g.ijk(lin).map(|v| v as f64);
        assert!(close(s.at_index(ijk), data[lin], 1e-9), "{lin}");
    }
    assert_eq!(s.at_index([-0.2, 1.0, 1.0]), 0.0);
    assert_eq!(s.at_index([1.0, 1.0, 4.2]), 0.0);
    assert!(s.at_index([-0.04, 1.0, 1.0]).is_finite());
    let flat = Volume::from_vec(g, vec![2.5; g.num_voxels()]).unwrap();
    let f = BSpline4::new(&flat);
    for c in [[0.3, 2.7, 1.1], [6.0, 0.0, 4.0], [3.5, 3.5, 2.5]] {
        assert!(close(f.at_index(c), 2.5, 1e-9), "{c:?}");
    }
    let target = grid([3, 3, 3], 0.5, [1.0, 1.0, 1.0]);
    let r = f.resample(&target).unwrap();
    assert!(r.data().iter().all(|v| close(*v, 2.5, 1e-9)));
}

#[test]
fn the_mr_mean_skips_missing_voxels() {
    let g = grid([3, 1, 1], 1.0, [0.0; 3]);
    let a = Volume::from_vec(g, vec![2.0, 0.05, 0.0]).unwrap();
    let b = Volume::from_vec(g, vec![4.0, 3.0, -0.05]).unwrap();
    assert_eq!(mean_of_present(&[a, b]), vec![3.0, 3.0, 0.0]);
}

#[test]
fn masks_are_sampled_nearest_neighbour_through_the_mapping() {
    let mg = grid([4, 4, 4], 1.0, [0.0; 3]);
    let mut data = vec![0.0; mg.num_voxels()];
    data[mg.linear_index(2, 2, 2)] = 1.0;
    let mask = MaskVolume::new(mg, data).unwrap();
    let target = grid([4, 4, 4], 1.0, [0.0; 3]);
    let same = sample_mask(&mask, &target, &|p| p);
    assert_eq!(same.iter().sum::<f64>(), 1.0);
    assert_eq!(same[target.linear_index(2, 2, 2)], 1.0);
    let moved = sample_mask(&mask, &target, &|p| [p[0] + 1.0, p[1], p[2]]);
    assert_eq!(moved[target.linear_index(1, 2, 2)], 1.0);
    let near = sample_mask(&mask, &target, &|p| [p[0] + 0.4, p[1], p[2]]);
    assert_eq!(near[target.linear_index(2, 2, 2)], 1.0);
}

#[test]
fn the_itk_affine_converts_to_the_ras_matrix_with_a_centre() {
    let a = AffineTransform::new(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        [0.0; 3],
        [10.0, 0.0, 0.0],
    );
    let m = scrf_matrix(&a).unwrap();
    let want = [
        [0.0, 1.0, 0.0, -10.0],
        [-1.0, 0.0, 0.0, -10.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    for r in 0..4 {
        for c in 0..4 {
            assert!(close(m[r][c], want[r][c], 1e-12), "{m:?}");
        }
    }
    let t = AffineTransform::new(I3, [1.0, 2.0, 3.0], [5.0, -4.0, 2.0]);
    let mt = scrf_matrix(&t).unwrap();
    let p = [7.0, -3.0, 11.0];
    let q = apply_ras(&mt, p);
    assert!(
        close(q[0], 8.0, 1e-12) && close(q[1], -1.0, 1e-12) && close(q[2], 8.0, 1e-12),
        "{q:?}"
    );
    let back = lps_to_ras(t.apply([-q[0], -q[1], q[2]]));
    assert!((0..3).all(|i| close(back[i], p[i], 1e-12)), "{back:?}");
    let singular = AffineTransform::new([[0.0; 3]; 3], [0.0; 3], [0.0; 3]);
    assert!(scrf_matrix(&singular).is_none());
}

#[test]
fn instore_is_a_float_itk_file_and_the_matrix_comes_from_it() {
    let total = AffineTransform::new(
        [[1.01, 0.02, 0.0], [-0.02, 0.99, 0.01], [0.0, 0.0, 1.0]],
        [0.123_456_789, -1.5, 2.25],
        [3.0, 4.0, 5.0],
    );
    let (bytes, stored, m) = instore_and_matrix(&total).unwrap();
    let text = String::from_utf8_lossy(&bytes);
    assert!(text.contains("AffineTransform_float_3_3"), "{text}");
    assert!(text.contains("fixed"), "{text}");
    assert_eq!(scrf_matrix(&stored).unwrap(), m);
    assert!(close(stored.translation[0], 0.123_456_789, 1e-6));
    assert_ne!(stored.translation[0], 0.123_456_789);
}

#[test]
fn the_matrix_file_round_trips_and_rejects_other_files() {
    let dir = tempfile::tempdir().unwrap();
    let m = [
        [1.0, 0.01, 0.0, 0.5],
        [-0.01, 1.0, 0.0, -0.25],
        [0.0, 0.0, 1.0, 1.75],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let p = dir.path().join("x_desc-converted.mat");
    std::fs::write(&p, matrix_mat_bytes(&m).unwrap()).unwrap();
    assert_eq!(read_matrix_file(&p).unwrap(), m);
    let bad = dir.path().join("bad.mat");
    std::fs::write(&bad, b"not a mat file").unwrap();
    let e = read_matrix_file(&bad).unwrap_err();
    assert!(
        e.ends_with("expected a finite, invertible 4 x 4 matrix named mat"),
        "{e}"
    );
    let singular = [[0.0; 4], [0.0; 4], [0.0; 4], [0.0, 0.0, 0.0, 1.0]];
    std::fs::write(&bad, matrix_mat_bytes(&singular).unwrap()).unwrap();
    assert!(read_matrix_file(&bad).is_err());
}

fn switch_case() -> (tempfile::TempDir, PathBuf, PathBuf, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("sub-1").join("brainshift");
    std::fs::create_dir_all(root.join("log")).unwrap();
    std::fs::create_dir_all(root.join("transformations")).unwrap();
    let log = root.join("log").join("sub-1_desc-brainshiftmethod.json");
    let t = |d: &str| {
        root.join("transformations").join(format!(
            "sub-1_from-anchorNative_to-anchorNativeBSC_desc-{d}.mat"
        ))
    };
    (dir, log, t("converted"), t("scrf"))
}

#[test]
fn the_switch_follows_the_approval() {
    let (_dir, log, converted, switch) = switch_case();
    assert!(!sync_switch(&log, true).unwrap());
    std::fs::write(&converted, b"M1").unwrap();
    assert!(sync_switch(&log, true).unwrap());
    assert_eq!(std::fs::read(&switch).unwrap(), b"M1");
    assert!(!sync_switch(&log, true).unwrap());
    std::fs::write(&converted, b"M2").unwrap();
    assert!(sync_switch(&log, true).unwrap());
    assert_eq!(std::fs::read(&switch).unwrap(), b"M2");
    assert!(sync_switch(&log, false).unwrap());
    assert!(!switch.exists());
    assert!(!sync_switch(&log, false).unwrap());
    assert!(!sync_switch(Path::new("other.json"), true).unwrap());
    assert_eq!(
        locks_dir_for_log(&log).unwrap(),
        log.parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("locks")
    );
}

#[test]
fn approval_through_the_checkreg_writer_sets_and_clears_the_switch() {
    let (_dir, log, converted, switch) = switch_case();
    std::fs::write(&log, r#"{"approval": 0}"#).unwrap();
    std::fs::write(&converted, b"M").unwrap();
    crate::checkreg::apply_approval(&log, "brainshift", None, true).unwrap();
    assert_eq!(std::fs::read(&switch).unwrap(), b"M");
    crate::checkreg::apply_approval(&log, "brainshift", None, false).unwrap();
    assert!(!switch.exists());
}

#[test]
fn approving_the_switch_outside_a_run_withdraws_the_reconstruct_approval() {
    let (_dir, log, converted, switch) = switch_case();
    let locks = locks_dir_for_log(&log).unwrap();
    let reco_lock = crate::locks::stage_approval_path(&locks, "reconstruct");
    std::fs::create_dir_all(reco_lock.parent().unwrap()).unwrap();
    crate::locks::write_approval(&reco_lock, true, None, &[], None).unwrap();
    std::fs::write(&log, r#"{"approval": 0}"#).unwrap();
    std::fs::write(&converted, b"M").unwrap();
    crate::checkreg::apply_approval(&log, "brainshift", None, true).unwrap();
    assert_eq!(std::fs::read(&switch).unwrap(), b"M");
    let lock = crate::locks::read_approval(&reco_lock).unwrap().unwrap();
    assert_ne!(lock["approval"], json!(true), "{lock}");
}

#[test]
fn invalidating_brainshift_removes_the_switch() {
    let dir = tempfile::tempdir().unwrap();
    let sub = subject(dir.path());
    let switch = derivatives::brainshift_transform(&sub, "scrf");
    std::fs::create_dir_all(switch.parent().unwrap()).unwrap();
    std::fs::write(&switch, b"M").unwrap();
    crate::invalidate::invalidate_from(&sub, &[Stage::Brainshift], "coreg");
    assert!(!switch.exists());
}

#[test]
fn the_mask_choice_reads_both_record_styles() {
    for m in [
        BrainshiftMask::Coarse,
        BrainshiftMask::CoarseFine,
        BrainshiftMask::None,
    ] {
        assert_eq!(BrainshiftMask::parse(m.as_str()).unwrap(), m);
        assert_eq!(
            BrainshiftMask::from_leaddbs_method(m.leaddbs_method()),
            Some(m)
        );
        assert_eq!(
            recorded_mask(&json!({"method": m.leaddbs_method()})),
            Some(m)
        );
    }
    assert_eq!(
        BrainshiftMask::parse("fine").unwrap_err(),
        "brainshift_mask: expected coarse, coarse_fine or none, got 'fine'"
    );
    assert_eq!(
        recorded_mask(&json!({"mask": "none", "method": "Coarse mask (Schönecker 2008)"})),
        Some(BrainshiftMask::None)
    );
    assert_eq!(recorded_mask(&json!({"method": "scrf"})), None);
}

fn side(head: [f64; 3], tail: [f64; 3]) -> Value {
    json!({
        "coords_mm": [head, [head[0], head[1], head[2] + 2.0]],
        "trajectory": [head, tail],
        "markers": {"head": head, "tail": tail, "x": [head[0] + 1.0, head[1], head[2]], "y": [head[0], head[1] + 1.0, head[2]]},
    })
}

fn translation(t: [f64; 3]) -> Correction {
    Correction {
        path: PathBuf::from("scrf.mat"),
        matrix: [
            [1.0, 0.0, 0.0, t[0]],
            [0.0, 1.0, 0.0, t[1]],
            [0.0, 0.0, 1.0, t[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        sha256: "abc".into(),
    }
}

#[test]
fn the_scrf_block_moves_every_native_point_and_sits_after_native() {
    let mut reco = json!({
        "version": 2,
        "native": {"1": side([10.0, 0.0, 0.0], [10.0, 0.0, 10.0]), "2": side([-10.0, 0.0, 0.0], [-10.0, 0.0, 10.0])},
        "scrf": {"1": "stale"},
        "mni": {"1": side([0.0; 3], [0.0, 0.0, 1.0])},
        "meta": {"elmodel": "x"},
    });
    let c = translation([1.0, -2.0, 0.5]);
    set_scrf_block(&mut reco, Some(&c), Some("coarse_fine"), Some("coarse"));
    let keys: Vec<&str> = reco
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(keys, ["version", "native", "scrf", "mni", "meta"]);
    assert_eq!(
        reco["scrf"]["1"]["markers"]["head"],
        json!([11.0, -2.0, 0.5])
    );
    assert_eq!(reco["scrf"]["2"]["coords_mm"][1], json!([-9.0, -2.0, 2.5]));
    assert_eq!(
        reco["scrf"]["1"]["trajectory"][1],
        json!([11.0, -2.0, 10.5])
    );
    assert_eq!(reco["scrf"]["1"]["trajvector"], json!([0.0, 0.0, 1.0]));
    assert_eq!(
        reco["native"]["1"]["markers"]["head"],
        json!([10.0, 0.0, 0.0])
    );
    assert_eq!(
        reco["meta"]["brainshift"],
        json!({"active": true, "transform_sha256": "abc", "mask": "coarse_fine", "applied_mask": "coarse"})
    );
    set_scrf_block(&mut reco, None, Some("coarse"), Some("coarse"));
    assert!(reco.get("scrf").is_none());
    assert_eq!(
        reco["meta"]["brainshift"],
        json!({"active": false, "transform_sha256": null, "mask": null, "applied_mask": null})
    );
}

#[test]
fn the_point_warp_applies_the_matrix_before_the_inner_warp() {
    struct Shift;
    impl crate::point_warp::PointWarp for Shift {
        fn to_template(
            &self,
            pts: &[[f64; 3]],
        ) -> Result<Vec<[f64; 3]>, crate::point_warp::PointWarpError> {
            Ok(pts.iter().map(|p| [p[0] * 2.0, p[1], p[2]]).collect())
        }
    }
    let w = ScrfPointWarp {
        inner: Box::new(Shift),
        matrix: translation([1.0, 0.0, 0.0]).matrix,
    };
    let out = crate::point_warp::PointWarp::to_template(&w, &[[1.0, 2.0, 3.0]]).unwrap();
    assert_eq!(out, vec![[4.0, 2.0, 3.0]]);
}

#[test]
fn the_ants_call_matches_the_mask_choice() {
    let s = Schedule::for_box([100, 100, 100]);
    let exe = Path::new("antsRegistration");
    let (f, m, pfx) = (
        Path::new("f.nii.gz"),
        Path::new("m.nii.gz"),
        Path::new("bs_"),
    );
    let plain = ants_argv(exe, f, m, pfx, &[], &s);
    let count = |a: &[String], s: &str| a.iter().filter(|x| x.as_str() == s).count();
    assert_eq!(count(&plain, "--initial-moving-transform"), 1);
    assert_eq!(count(&plain, "--masks"), 0);
    assert_eq!(count(&plain, "--transform"), 2);
    for flag in ["--float", "--use-histogram-matching"] {
        let i = plain.iter().position(|x| x == flag).unwrap();
        assert_eq!(plain[i + 1], "1");
    }
    assert!(plain
        .windows(2)
        .any(|w| w[0] == "--winsorize-image-intensities" && w[1] == "[0.005,0.995]"));
    assert!(plain.iter().any(|x| x == "[f.nii.gz,m.nii.gz,1]"));
    let masks = [PathBuf::from("c.nii.gz"), PathBuf::from("f2.nii.gz")];
    let full = ants_argv(exe, f, m, pfx, &masks, &s);
    assert_eq!(count(&full, "--initial-moving-transform"), 2);
    assert_eq!(count(&full, "--transform"), 4);
    assert_eq!(count(&full, "[NULL,NULL]"), 2);
    assert_eq!(count(&full, "[c.nii.gz,c.nii.gz]"), 1);
    assert_eq!(count(&full, "[f2.nii.gz,f2.nii.gz]"), 1);
    let second_init = full
        .iter()
        .enumerate()
        .filter(|(_, x)| x.as_str() == "--initial-moving-transform")
        .nth(1)
        .unwrap()
        .0;
    let last_null = full.iter().rposition(|x| x == "[NULL,NULL]").unwrap();
    assert!(second_init > last_null);
    assert!(full.iter().any(|x| x.contains("8x4x2x2x1")), "{full:?}");
}

#[test]
fn the_stage_plan_doubles_the_centre_of_mass_with_masks() {
    let g = grid([16, 16, 16], 2.0, [-16.0; 3]);
    let fixed = blob(&g, [0.0; 3], 4.0);
    let moving = blob(&g, [2.0, 0.0, -2.0], 4.0);
    let s = Schedule::for_box(g.size());
    let plain = stage_plan(&fixed, &moving, &[], &s).unwrap();
    assert!(matches!(plain.initial, InitialTransform::CentreOfMass));
    assert_eq!(plain.linear.len(), 2);
    assert!(plain.histogram_matching);
    assert_eq!(plain.winsorize, Some((0.005, 0.995)));
    let mask = MaskVolume::new(g, vec![1.0; g.num_voxels()]).unwrap();
    let masked = stage_plan(&fixed, &moving, &[mask.clone(), mask], &s).unwrap();
    assert_eq!(masked.linear.len(), 4);
    let once = initial_transform(&fixed, &moving, InitFeature::CentreOfMass).unwrap();
    match masked.initial {
        InitialTransform::Affine(a) => {
            for i in 0..3 {
                assert!(close(a.translation[i], 2.0 * once.translation[i], 1e-12));
            }
        }
        _ => panic!("expected an affine initialiser"),
    }
}

#[test]
fn the_in_process_registration_recovers_a_shift() {
    let g = grid([24, 24, 24], 2.0, [-24.0; 3]);
    let fixed = blob(&g, [0.0; 3], 5.0);
    let moving = blob(&g, [3.0, -2.0, 1.0], 5.0);
    let box_grid = BoxGrid {
        size: g.size(),
        voxel_mm: 2.0,
        origin_ras: [24.0, 24.0, -24.0],
    };
    let prepared = Prepared {
        box_grid,
        grid: g,
        fixed,
        moving,
        masks: vec![("coarse", vec![1.0; g.num_voxels()])],
        mask_source: None,
        mask_paths: Vec::new(),
        ct_check: None,
    };
    let schedule = Schedule::for_box(g.size());
    let r = register_native(
        &crate::reg_backend::CpuReferenceEngine,
        &prepared,
        &schedule,
        None,
        None,
        None,
    )
    .unwrap();
    let q = r.total.apply([0.0; 3]);
    assert!(
        close(q[0], 3.0, 0.75) && close(q[1], -2.0, 0.75) && close(q[2], 1.0, 0.75),
        "{q:?}"
    );
    assert!(r.extra["reg_levels"].is_array());
    let (_, _, m) = instore_and_matrix(&r.total).unwrap();
    let corrected = apply_ras(&m, lps_to_ras([3.0, -2.0, 1.0]));
    assert!(corrected.iter().all(|v| v.abs() < 0.75), "{corrected:?}");
}

fn subject(root: &Path) -> Subject {
    let anat = root.join("rawdata/sub-1/ses-preop/anat");
    std::fs::create_dir_all(&anat).unwrap();
    std::fs::write(anat.join("sub-1_ses-preop_T1w.nii.gz"), b"x").unwrap();
    crate::bids::resolve_subject_with(root, "1", false).unwrap()
}

#[test]
fn the_active_correction_comes_from_the_switch_file() {
    let dir = tempfile::tempdir().unwrap();
    let sub = subject(dir.path());
    assert_eq!(active(&sub).unwrap(), None);
    let m = translation([0.5, 0.0, 0.0]).matrix;
    let path = derivatives::brainshift_transform(&sub, "scrf");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let bytes = matrix_mat_bytes(&m).unwrap();
    std::fs::write(&path, &bytes).unwrap();
    let c = active(&sub).unwrap().unwrap();
    assert_eq!(c.matrix, m);
    assert_eq!(c.sha256, crate::sha256::sha256_hex(&bytes));
    assert!(unapproved_note(&sub, &c)
        .unwrap()
        .contains("Lead-DBS automatic mode"));
    let log = derivatives::brainshift_method_log(&sub);
    std::fs::create_dir_all(log.parent().unwrap()).unwrap();
    std::fs::write(&log, r#"{"approval": 0, "reg_backend": "wgpu"}"#).unwrap();
    assert!(unapproved_note(&sub, &c)
        .unwrap()
        .contains("computed with the registration review off"));
    std::fs::write(&log, r#"{"approval": 1, "mask": "coarse_fine"}"#).unwrap();
    assert!(unapproved_note(&sub, &c).is_none());
    assert_eq!(subject_mask(&sub).as_deref(), Some("coarse_fine"));
    assert_eq!(subject_applied_mask(&sub), Some(BrainshiftMask::CoarseFine));
    std::fs::write(
        &log,
        r#"{"approval": 1, "mask": "coarse_fine", "applied_mask": "coarse"}"#,
    )
    .unwrap();
    assert_eq!(subject_mask(&sub).as_deref(), Some("coarse_fine"));
    assert_eq!(subject_applied_mask(&sub), Some(BrainshiftMask::Coarse));

    let mut reco = json!({
        "native": {"1": side([1.0; 3], [1.0, 1.0, 5.0])},
        "meta": {"brainshift": {"active": true, "transform_sha256": c.sha256.clone()}}
    });
    sync_scrf_block(&sub, &mut reco, &mut |_| {});
    assert_eq!(reco["scrf"]["1"]["markers"]["head"], json!([1.5, 1.0, 1.0]));
    assert!(stale_state_warning(&sub, &reco, "vat").is_none());
    let old = json!({"meta": {"brainshift": {"active": false}}});
    assert!(stale_state_warning(&sub, &old, "vat")
        .unwrap()
        .contains("vat: the reconstruction was built"));

    let anat = dir.path().join("rawdata/sub-1/ses-postop/anat");
    std::fs::create_dir_all(&anat).unwrap();
    std::fs::write(anat.join("sub-1_ses-postop_CT.nii.gz"), b"x").unwrap();
    let space = "MNI152NLin2009bAsym";
    let norm_log = derivatives::norm_method_log(&sub);
    std::fs::create_dir_all(norm_log.parent().unwrap()).unwrap();
    std::fs::write(&norm_log, format!(r#"{{"template_space": "{space}"}}"#)).unwrap();
    let probe = crate::bids::resolve_subject_with(dir.path(), "1", false).unwrap();
    let plain = derivatives::norm_postop_image(&probe, "CT", space);
    std::fs::create_dir_all(plain.parent().unwrap()).unwrap();
    std::fs::write(&plain, b"x").unwrap();
    let sub = crate::bids::resolve_subject_with(dir.path(), "1", false).unwrap();
    assert_eq!(sub.norm.anat_postop.get("CT"), Some(&plain));
    let mut lines = Vec::new();
    assert_eq!(
        traced_norm_image(&sub, plain.clone(), &mut |l| lines.push(l)),
        plain
    );
    assert!(
        lines[0].contains("has no corrected (rec-brainshift) image"),
        "{lines:?}"
    );
    let corrected = derivatives::norm_brainshift_image(&sub, "CT", space);
    assert!(corrected.to_string_lossy().contains("rec-brainshift"));
    std::fs::write(&corrected, b"x").unwrap();
    assert_eq!(
        traced_norm_image(&sub, plain.clone(), &mut |_| {}),
        corrected
    );
    assert!(reconstruction_matches_switch(&sub).is_ok());
    std::fs::create_dir_all(sub.reconstruction_json().parent().unwrap()).unwrap();
    std::fs::write(sub.reconstruction_json(), reco.to_string()).unwrap();
    assert!(reconstruction_matches_switch(&sub).is_ok());
    std::fs::remove_file(&path).unwrap();
    assert_eq!(traced_norm_image(&sub, plain.clone(), &mut |_| {}), plain);
    assert!(reconstruction_matches_switch(&sub).is_err());
    assert!(reconstruction_state_change(&sub, &reco).is_some());
    assert!(stale_state_warning(&sub, &reco, "vat").is_some());
}

#[test]
fn an_approved_result_with_another_mask_does_not_serve_the_run() {
    let dir = tempfile::tempdir().unwrap();
    let sub = subject(dir.path());
    let mut opts = RunOptions::new(dir.path(), "1");
    assert!(approved_outputs_match(&sub, &opts).is_ok());
    let log = derivatives::brainshift_method_log(&sub);
    std::fs::create_dir_all(log.parent().unwrap()).unwrap();
    std::fs::write(
        &log,
        r#"{"approval": 1, "method": "Coarse + Fine mask (Schönecker 2008)"}"#,
    )
    .unwrap();
    let e = approved_outputs_match(&sub, &opts).unwrap_err();
    assert!(e.contains("coarse_fine mask"), "{e}");
    opts.brainshift_mask = BrainshiftMask::CoarseFine;
    assert!(approved_outputs_match(&sub, &opts).is_ok());
}

#[test]
fn an_approved_result_with_another_fine_guard_override_does_not_serve_the_run() {
    let dir = tempfile::tempdir().unwrap();
    let sub = subject(dir.path());
    let mut opts = RunOptions::new(dir.path(), "1");
    opts.brainshift_mask = BrainshiftMask::CoarseFine;
    let log = derivatives::brainshift_method_log(&sub);
    std::fs::create_dir_all(log.parent().unwrap()).unwrap();
    let write = |guard: Value| {
        std::fs::write(
            &log,
            json!({"approval": 1, "mask": "coarse_fine", "fine_guard": guard}).to_string(),
        )
        .unwrap();
    };
    write(json!({"rejected": false, "overridden": false}));
    assert!(approved_outputs_match(&sub, &opts).is_ok());
    opts.brainshift_override_fine_guard = true;
    assert!(approved_outputs_match(&sub, &opts).is_ok());
    write(json!({"rejected": true, "overridden": true}));
    assert!(approved_outputs_match(&sub, &opts).is_ok());
    opts.brainshift_override_fine_guard = false;
    assert!(approved_outputs_match(&sub, &opts).is_ok());
    write(json!({"rejected": true, "overridden": false}));
    assert!(approved_outputs_match(&sub, &opts).is_ok());
    opts.brainshift_override_fine_guard = true;
    let e = approved_outputs_match(&sub, &opts).unwrap_err();
    assert!(e.contains("asks to keep the fine step"), "{e}");
}

#[test]
fn the_stage_is_off_by_default_and_skips_without_a_post_op_image() {
    assert_eq!(
        off_outcome(),
        StageOutcome::Skipped {
            reason: OFF_REASON.into(),
            result: OFF_RESULT.into()
        }
    );
    let dir = tempfile::tempdir().unwrap();
    let sub = subject(dir.path());
    let opts = RunOptions::new(dir.path(), "1");
    assert!(!opts.brainshift);
    assert!(resolve_inputs(&sub, &opts).unwrap().is_none());
}

fn peak_lps(v: &Volume<f64>) -> [f64; 3] {
    let (lin, _) =
        v.data().iter().enumerate().fold(
            (0, f64::MIN),
            |b, (i, x)| if *x > b.1 { (i, *x) } else { b },
        );
    let [i, j, k] = v.grid().ijk(lin);
    v.grid().index_to_point([i as f64, j as f64, k as f64])
}

#[test]
fn corrected_images_move_the_post_op_content_back_onto_the_anchor_and_template() {
    let g = grid([30, 30, 30], 1.0, [-15.0; 3]);
    let postop = blob(&g, [2.0, -3.0, 1.0], 2.0);
    let stored = AffineTransform::new(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        [2.0, -3.0, 1.0],
        [0.0; 3],
    );
    let anchor = corrected_image(&postop, &g, &stored, None).unwrap();
    let p = peak_lps(&anchor);
    assert!(
        (0..3).all(|a| close(p[a], [0.0, 0.0, 0.0][a], 0.51)),
        "{p:?}"
    );
    let forward = TransformChain::from_queue(vec![TransformElem::Affine(
        AffineTransform::from_translation([-4.0, 0.0, 2.0]),
    )]);
    let template = corrected_image(&postop, &g, &stored, Some(&forward)).unwrap();
    let q = peak_lps(&template);
    assert!(
        (0..3).all(|a| close(q[a], [4.0, 0.0, -2.0][a], 0.51)),
        "{q:?}"
    );
}

#[test]
fn the_box_and_masks_follow_an_inverse_composite_read_from_disk() {
    use fastwarp_reg::transform::{write_composite_pair, CompositePair};
    let dir = tempfile::tempdir().unwrap();
    let to_template = AffineTransform::from_translation([0.0, 0.0, 10.0]);
    let pair = CompositePair {
        forward: TransformChain::from_queue(vec![TransformElem::Affine(
            to_template.inverse().unwrap(),
        )]),
        inverse: TransformChain::from_queue(vec![TransformElem::Affine(to_template)]),
    };
    let prefix = dir.path().join("sub-1_");
    write_composite_pair(&prefix, &pair).unwrap();
    let inverse = std::sync::Arc::new(
        read_chain(&crate::stage_impl::suffixed(&prefix, "InverseComposite.h5")).unwrap(),
    );
    let to_box = to_space(&inverse, None);
    let anchor = grid([61, 61, 61], 2.0, [-60.0, -60.0, -60.0]);
    let b = box_from_anchor(&anchor, to_box.as_ref(), BOX_VOXEL_MM).unwrap();
    assert_eq!(b.origin_ras[2], -36.0);

    let mg = grid([21, 21, 21], 1.0, [-10.0, -10.0, 0.0]);
    let mut data = vec![0.0; mg.num_voxels()];
    data[mg.linear_index(10, 10, 10)] = 1.0;
    let mask = MaskVolume::new(mg, data).unwrap();
    let target = grid([21, 21, 21], 1.0, [-10.0, -10.0, -10.0]);
    let sampled = sample_mask(&mask, &target, to_box.as_ref());
    assert_eq!(sampled.iter().sum::<f64>(), 1.0);
    assert_eq!(sampled[target.linear_index(10, 10, 10)], 1.0);
}

#[test]
fn the_masked_stages_ignore_a_distractor_outside_the_mask() {
    let g = grid([36, 36, 36], 1.5, [-27.0; 3]);
    let gauss = |p: Vec3, c: [f64; 3], s: f64| {
        let d2: f64 = (0..3).map(|a| (p[a] - c[a]).powi(2)).sum();
        (-d2 / (2.0 * s * s)).exp()
    };
    let centre = [-10.0, 0.0, 0.0];
    let cluster = [
        ([0.0, 0.0, 0.0], 1.0),
        ([4.0, 0.0, 0.0], 0.6),
        ([0.0, 4.0, 0.0], 0.8),
        ([0.0, 0.0, 4.0], 0.4),
        ([-3.0, -3.0, 0.0], 0.7),
        ([0.0, -3.0, -3.0], 0.5),
    ];
    let distractors = [
        [12.0, 0.0, 0.0],
        [5.0, 16.0, 0.0],
        [5.0, -16.0, 0.0],
        [5.0, 0.0, 16.0],
        [5.0, 0.0, -16.0],
    ];
    let shift = [3.0, -2.0, 1.0];
    let scene = |t: [f64; 3]| {
        let data = (0..g.num_voxels())
            .map(|lin| {
                let p = g.index_to_point(g.ijk(lin).map(|v| v as f64));
                let inside: f64 = cluster
                    .iter()
                    .map(|(o, w)| {
                        let c = [0, 1, 2].map(|a| centre[a] + o[a] + t[a]);
                        w * gauss(p, c, 2.0)
                    })
                    .sum();
                let outside: f64 = distractors.iter().map(|c| gauss(p, *c, 3.0)).sum();
                100.0 * (inside + outside)
            })
            .collect();
        Volume::from_vec(g, data).unwrap()
    };
    let mask: Vec<f64> = (0..g.num_voxels())
        .map(|lin| {
            let p = g.index_to_point(g.ijk(lin).map(|v| v as f64));
            let d2: f64 = (0..3).map(|a| (p[a] - centre[a]).powi(2)).sum();
            if d2 <= 100.0 {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let prepared = Prepared {
        box_grid: BoxGrid {
            size: g.size(),
            voxel_mm: 1.5,
            origin_ras: [27.0, 27.0, -27.0],
        },
        grid: g,
        fixed: scene([0.0; 3]),
        moving: scene(shift),
        masks: vec![("coarse", mask)],
        mask_source: None,
        mask_paths: Vec::new(),
        ct_check: None,
    };
    let r = register_native(
        &crate::reg_backend::CpuReferenceEngine,
        &prepared,
        &Schedule::for_box(g.size()),
        None,
        None,
        None,
    )
    .unwrap();
    for (o, _) in cluster {
        let c = [0, 1, 2].map(|a| centre[a] + o[a]);
        let q = r.total.apply(c);
        assert!(
            (0..3).all(|a| close(q[a], c[a] + shift[a], 0.75)),
            "{c:?} -> {q:?}"
        );
    }
}

#[test]
fn a_reader_refresh_keeps_the_recorded_state_when_the_switch_changed() {
    let dir = tempfile::tempdir().unwrap();
    let sub = subject(dir.path());
    let path = derivatives::brainshift_transform(&sub, "scrf");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(
        &path,
        matrix_mat_bytes(&translation([1.0, 0.0, 0.0]).matrix).unwrap(),
    )
    .unwrap();
    let mut reco = json!({
        "native": {"1": side([1.0; 3], [1.0, 1.0, 5.0])},
        "meta": {"brainshift": {"active": false}}
    });
    let mut lines = Vec::new();
    sync_scrf_block(&sub, &mut reco, &mut |l| lines.push(l));
    assert_eq!(reco["scrf"]["1"]["markers"]["head"], json!([2.0, 1.0, 1.0]));
    assert_eq!(reco["meta"]["brainshift"], json!({"active": false}));
    assert!(lines[0].contains("run reconstruct again"), "{lines:?}");
    assert!(reconstruction_state_change(&sub, &reco).is_some());

    let sha = active(&sub).unwrap().unwrap().sha256;
    let mut same = json!({
        "native": {"1": side([1.0; 3], [1.0, 1.0, 5.0])},
        "meta": {"brainshift": {"active": true, "transform_sha256": sha}}
    });
    let mut quiet = Vec::new();
    sync_scrf_block(&sub, &mut same, &mut |l| quiet.push(l));
    assert!(quiet.is_empty(), "{quiet:?}");
    assert_eq!(same["meta"]["brainshift"]["transform_sha256"], json!(sha));
    assert!(same.get("scrf").is_some());
}

#[test]
fn the_off_note_names_a_switch_left_from_an_earlier_run() {
    let dir = tempfile::tempdir().unwrap();
    let sub = subject(dir.path());
    assert!(off_but_active_note(&sub).is_none());
    let path = derivatives::brainshift_transform(&sub, "scrf");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, b"M").unwrap();
    assert!(off_but_active_note(&sub)
        .unwrap()
        .contains(&path.display().to_string()));
}

#[test]
fn the_review_finds_the_post_op_images_and_the_recorded_summary() {
    let dir = tempfile::tempdir().unwrap();
    let sub = subject(dir.path());
    assert!(review_paths(&sub).is_none());
    let mri = derivatives::brainshift_moving_mri(&sub);
    std::fs::create_dir_all(mri.parent().unwrap()).unwrap();
    std::fs::write(&mri, b"x").unwrap();
    let p = review_paths(&sub).unwrap();
    assert_eq!(p.anat_moving, mri);
    assert_eq!(p.anat_scrf, Some(derivatives::brainshift_scrf_mri(&sub)));
    let ct = derivatives::brainshift_moving_ct(&sub);
    std::fs::write(&ct, b"x").unwrap();
    let p = review_paths(&sub).unwrap();
    assert_eq!(p.anat_moving, ct);
    assert_eq!(p.anat_scrf, Some(derivatives::brainshift_scrf_ct(&sub)));
    assert_eq!(p.anat_anchor, derivatives::brainshift_anchor_image(&sub));

    let log = derivatives::brainshift_method_log(&sub);
    assert!(review_summary(&log).is_none());
    std::fs::create_dir_all(log.parent().unwrap()).unwrap();
    std::fs::write(
        &log,
        r#"{"mask": "none", "shift_mm": {"mean": 0.25, "max": 0.5}}"#,
    )
    .unwrap();
    assert_eq!(
        review_summary(&log),
        Some(ReviewSummary {
            mask: Some(BrainshiftMask::None),
            shift_mean_mm: Some(0.25),
            shift_max_mm: Some(0.5),
            mask_source: None,
            mask_dir: None,
            fine_guard: None,
            fine_dropped: None,
            ct_check: None,
            stable_fine: false,
        })
    );
    std::fs::write(
        &log,
        r#"{"mask": "coarse", "mask_source": "leaddbs", "mask_files": ["/lead/subcortical/secondstepmask.nii"]}"#,
    )
    .unwrap();
    let lead = review_summary(&log).unwrap();
    assert_eq!(lead.mask_source, Some(MaskSource::LeadDbs));
    assert_eq!(lead.mask_dir, Some(PathBuf::from("/lead/subcortical")));
    std::fs::write(&log, r#"{"approval": 0}"#).unwrap();
    let bare = review_summary(&log).unwrap();
    assert_eq!(bare.shift_max_mm, None);
}

#[test]
fn the_mask_check_names_the_first_missing_mask() {
    let dir = tempfile::tempdir().unwrap();
    let _own = subcortical_mask::test_resources_root(dir.path().join("no_resources"));
    let lead = dir.path().join("leaddbs");
    assert_eq!(missing_mask(Some(&lead), None, BrainshiftMask::None), None);
    assert_eq!(
        missing_mask(Some(&lead), None, BrainshiftMask::Coarse),
        Some("coarse")
    );
    assert_eq!(
        missing_mask(None, None, BrainshiftMask::CoarseFine),
        Some("coarse")
    );
    let masks = lead
        .join("templates")
        .join("space")
        .join(MASK_SPACE)
        .join("subcortical");
    std::fs::create_dir_all(&masks).unwrap();
    std::fs::write(masks.join("secondstepmask.nii.gz"), b"x").unwrap();
    std::fs::write(masks.join("thirdstepmask.nii.gz"), b"x").unwrap();
    assert_eq!(
        missing_mask(Some(&lead), None, BrainshiftMask::CoarseFine),
        None
    );
}

#[test]
fn the_fine_step_needs_leaddbs_masks() {
    let dir = tempfile::tempdir().unwrap();
    let _own = subcortical_mask::test_resources_root(dir.path().join("resources_root"));
    let lead = dir.path().join("leaddbs");
    let mut opts = RunOptions::new(dir.path(), "1");
    opts.brainshift_mask = BrainshiftMask::CoarseFine;
    let own = resolved_masks(None, None);
    assert_eq!(own.source, MaskSource::Dbsloc);
    assert!(fine_needs_leaddbs(&own, BrainshiftMask::CoarseFine));
    assert!(!fine_needs_leaddbs(&own, BrainshiftMask::Coarse));
    assert!(!fine_needs_leaddbs(&own, BrainshiftMask::None));
    let e = check_fine_masks(&opts, MASK_SPACE).unwrap_err().to_string();
    assert!(e.contains("brainshift: E_SCRF_fine:"), "{e}");
    assert!(e.contains("--leaddbs-atlases-dir"), "{e}");
    opts.leaddbs_atlases_dir = Some(lead.clone());
    assert!(check_fine_masks(&opts, MASK_SPACE).is_err());
    let masks = lead
        .join("templates")
        .join("space")
        .join(MASK_SPACE)
        .join("subcortical");
    std::fs::create_dir_all(&masks).unwrap();
    std::fs::write(masks.join("secondstepmask.nii.gz"), b"x").unwrap();
    std::fs::write(masks.join("thirdstepmask.nii.gz"), b"x").unwrap();
    let found = resolved_masks(Some(&lead), None);
    assert_eq!(found.source, MaskSource::LeadDbs);
    assert!(!fine_needs_leaddbs(&found, BrainshiftMask::CoarseFine));
    assert!(check_fine_masks(&opts, MASK_SPACE).is_ok());
    opts.leaddbs_atlases_dir = None;
    opts.brainshift_mask = BrainshiftMask::Coarse;
    assert!(check_fine_masks(&opts, MASK_SPACE).is_ok());
}

#[test]
fn a_result_with_another_mask_gives_the_options_of_that_run() {
    let dir = tempfile::tempdir().unwrap();
    let sub = subject(dir.path());
    let opts = RunOptions::new(dir.path(), "1");
    assert_eq!(opts.brainshift_mask, BrainshiftMask::Coarse);
    let log = derivatives::brainshift_method_log(&sub);
    std::fs::create_dir_all(log.parent().unwrap()).unwrap();
    std::fs::write(&log, r#"{"mask": "none", "applied_mask": "none"}"#).unwrap();
    let again = options_for_result(&sub, &opts, "ok:brainshift:none:1.0").unwrap();
    assert_eq!(again.brainshift_mask, BrainshiftMask::None);
    std::fs::write(&log, r#"{"mask": "coarse_fine", "applied_mask": "coarse"}"#).unwrap();
    let kept = options_for_result(&sub, &opts, "ok:brainshift:coarse:wgpu").unwrap();
    assert_eq!(kept.brainshift_mask, BrainshiftMask::CoarseFine);
    std::fs::write(&log, r#"{"mask": "coarse"}"#).unwrap();
    assert!(options_for_result(&sub, &opts, "ok:brainshift:coarse:1.0").is_none());
    assert!(options_for_result(&sub, &opts, "skipped:brainshift").is_none());
}

#[test]
fn a_coarse_mask_problem_with_the_mask_none_skips_the_ct_check_with_a_warning() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("secondstepmask.nii");
    let (data, warning) = check_only_mask(&missing, || panic!("not sampled"));
    assert!(data.is_none());
    assert!(warning
        .unwrap()
        .contains("is missing, so the CT signal check is skipped"));
    let present = dir.path().join("coarse_mask.nii.gz");
    std::fs::write(&present, b"x").unwrap();
    let (data, warning) = check_only_mask(&present, || {
        Err(fail(
            "E_SCRF_mask_empty: the coarse mask has no voxel inside the registration box; check the normalization",
        ))
    });
    assert!(data.is_none());
    let w = warning.unwrap();
    assert!(
        w.contains("cannot be used for the CT signal check (E_SCRF_mask_empty")
            && w.contains("so the check is skipped"),
        "{w}"
    );
    let (data, warning) = check_only_mask(&present, || Ok(vec![1.0, 0.0]));
    assert_eq!(data, Some(vec![1.0, 0.0]));
    assert!(warning.is_none());
}

#[test]
fn the_ct_check_runs_only_with_a_coarse_mask_and_only_on_a_ct() {
    let moving = [0.0, 5.0, 5.0, 5.0];
    let mask = [1.0, 1.0, 1.0, 1.0];
    assert_eq!(ct_check_for(Postop::Ct, None, &moving, false), Ok(None));
    assert_eq!(
        ct_check_for(Postop::Mri, Some(&mask), &moving, false),
        Ok(None)
    );
    let e = ct_check_for(Postop::Ct, Some(&mask), &moving, false).unwrap_err();
    assert!(e.starts_with("E_SCRF_moving: 25.0 %"), "{e}");
    let forced = ct_check_for(Postop::Ct, Some(&mask), &moving, true)
        .unwrap()
        .unwrap();
    assert!(forced.overridden && !forced.passed());
}

#[test]
fn the_fine_guard_rejects_a_non_finite_step_and_names_only_the_measures_over_their_limit() {
    let (g, mask) = guard_grid();
    let coarse = translation_ras([0.5, -0.3, 0.2]);
    let mut broken = coarse;
    broken[0][0] = f64::NAN;
    let n = fine_guard(&coarse, &broken, &g, &mask, false);
    assert!(n.rejected() && !n.keeps_fine(), "{n:?}");
    let disp_only = FineGuard {
        mean_displacement_mm: 3.0,
        max_scale_change: 0.04,
        overridden: false,
    };
    let r = disp_only.reason();
    assert!(
        r.contains("3.00 mm on average") && !r.contains("scale"),
        "{r}"
    );
    let scale_only = FineGuard {
        mean_displacement_mm: 1.0,
        max_scale_change: 0.2,
        overridden: false,
    };
    let r = scale_only.reason();
    assert!(r.contains("20.0 %") && !r.contains("mm on average"), "{r}");
    let both = FineGuard {
        mean_displacement_mm: 3.0,
        max_scale_change: 0.2,
        overridden: false,
    };
    assert!(both.reason().contains(" and "), "{}", both.reason());
    let nan_scale = FineGuard {
        mean_displacement_mm: 0.5,
        max_scale_change: f64::NAN,
        overridden: false,
    };
    assert!(nan_scale.rejected());
}

fn translation_ras(t: [f64; 3]) -> Mat4 {
    [
        [1.0, 0.0, 0.0, t[0]],
        [0.0, 1.0, 0.0, t[1]],
        [0.0, 0.0, 1.0, t[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn scale_about_ras(s: f64, c: [f64; 3]) -> Mat4 {
    [
        [s, 0.0, 0.0, c[0] - s * c[0]],
        [0.0, s, 0.0, c[1] - s * c[1]],
        [0.0, 0.0, s, c[2] - s * c[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

#[test]
fn the_ct_check_counts_zero_voxels_inside_the_coarse_mask_only() {
    let values = [0.0, 0.5, 0.0, 0.2, 0.0, 0.0];
    let mask = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0];
    assert!(close(zero_fraction(&values, &mask), 0.5, 1e-12));
    assert_eq!(zero_fraction(&values, &[0.0; 6]), 0.0);
    let ok = ct_check(0.05, false).unwrap();
    assert!(ok.passed() && !ok.overridden);
    let e = ct_check(0.0501, false).unwrap_err();
    assert!(
        e.starts_with("E_SCRF_moving: 5.0 % of the tone-mapped CT voxels"),
        "{e}"
    );
    assert!(e.contains("brainshift_override_ct_check"), "{e}");
    let forced = ct_check(0.61, true).unwrap();
    assert!(!forced.passed() && forced.overridden);
    assert!(!ct_check(0.01, true).unwrap().overridden);
}

#[test]
fn singular_values_come_out_largest_first() {
    let id = singular_values(&[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    assert!(id.iter().all(|v| close(*v, 1.0, 1e-12)), "{id:?}");
    let (c, s) = (0.6_f64, 0.8_f64);
    let rot = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
    let d = [1.1, 0.9, 1.0];
    let a: [[f64; 3]; 3] = [0, 1, 2].map(|r| [0, 1, 2].map(|k| rot[r][k] * d[k]));
    let sv = singular_values(&a);
    for (got, want) in sv.iter().zip([1.1, 1.0, 0.9]) {
        assert!(close(*got, want, 1e-9), "{sv:?}");
    }
    let shear = singular_values(&[[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let golden = (1.0 + 5.0_f64.sqrt()) / 2.0;
    assert!(
        close(shear[0], golden, 1e-9)
            && close(shear[1], 1.0, 1e-9)
            && close(shear[2], 1.0 / golden, 1e-9),
        "{shear:?}"
    );
}

fn guard_grid() -> (Grid, Vec<f64>) {
    let g = grid([10, 10, 10], 1.0, [-5.0; 3]);
    let mask = (0..g.num_voxels())
        .map(|lin| {
            let [i, j, k] = g.ijk(lin);
            f64::from(u8::from(
                (2..8).contains(&i) && (2..8).contains(&j) && (2..8).contains(&k),
            ))
        })
        .collect();
    (g, mask)
}

#[test]
fn the_fine_guard_keeps_a_normal_step_and_rejects_scale_and_translation_divergence() {
    let (g, mask) = guard_grid();
    let coarse = translation_ras([0.5, -0.3, 0.2]);
    let normal = mul4(
        &translation_ras([0.6, 0.0, 0.0]),
        &scale_about_ras(1.03, [0.0; 3]),
    );
    let normal = mul4(&normal, &coarse);
    let ok = fine_guard(&coarse, &normal, &g, &mask, false);
    assert!(
        !ok.rejected() && ok.keeps_fine() && !ok.overridden,
        "{ok:?}"
    );
    assert!(close(ok.max_scale_change, 0.03, 1e-9), "{ok:?}");
    assert!(
        ok.mean_displacement_mm > 0.5 && ok.mean_displacement_mm < 1.0,
        "{ok:?}"
    );

    let shifted = mul4(&translation_ras([0.0, 3.0, 0.0]), &coarse);
    let t = fine_guard(&coarse, &shifted, &g, &mask, false);
    assert!(close(t.mean_displacement_mm, 3.0, 1e-9), "{t:?}");
    assert!(close(t.max_scale_change, 0.0, 1e-9), "{t:?}");
    assert!(t.rejected() && !t.keeps_fine(), "{t:?}");

    let centre = [0.0, 0.0, 0.0];
    let scaled = mul4(&scale_about_ras(0.87, centre), &coarse);
    let s = fine_guard(&coarse, &scaled, &g, &mask, false);
    assert!(close(s.max_scale_change, 0.13, 1e-9), "{s:?}");
    assert!(s.mean_displacement_mm < FINE_DISPLACEMENT_LIMIT_MM, "{s:?}");
    assert!(s.rejected() && !s.keeps_fine(), "{s:?}");

    let forced = fine_guard(&coarse, &scaled, &g, &mask, true);
    assert!(forced.rejected() && forced.overridden && forced.keeps_fine());
    assert!(!fine_guard(&coarse, &normal, &g, &mask, true).overridden);
    let j = forced.json();
    assert_eq!(j["rejected"], true);
    assert_eq!(j["overridden"], true);
    assert_eq!(j["applied"], "fine");
    assert_eq!(s.json()["applied"], "coarse");
}

#[test]
fn the_coarse_result_limits_catch_a_large_shift_or_scale() {
    let (g, mask) = guard_grid();
    let ok = CoarseLimits::of(&translation_ras([1.0, 2.0, 0.0]), &g, &mask);
    assert!(ok.error().is_none(), "{ok:?}");
    assert!(close(ok.max_shift_mm, 5.0_f64.sqrt(), 1e-9));
    let far = CoarseLimits::of(&translation_ras([0.0, 0.0, 10.5]), &g, &mask);
    let e = far.error().unwrap();
    assert!(
        e.starts_with(
            "E_SCRF_limits: the coarse-mask result moves the coarse mask by up to 10.5 mm"
        ),
        "{e}"
    );
    let scaled = CoarseLimits::of(&scale_about_ras(1.12, [0.0; 3]), &g, &mask);
    assert!(scaled.max_shift_mm < COARSE_SHIFT_LIMIT_MM);
    assert!(scaled.error().unwrap().starts_with("E_SCRF_limits: "));
    assert!(
        CoarseLimits::of(&scale_about_ras(0.91, [0.0; 3]), &g, &mask)
            .error()
            .is_none()
    );
    assert!(
        CoarseLimits::of(&scale_about_ras(0.89, [0.0; 3]), &g, &mask)
            .error()
            .is_some()
    );
}

fn checked_case(masks: usize) -> Prepared {
    let (g, mask) = guard_grid();
    let n = g.num_voxels();
    let names = ["coarse", "fine"];
    Prepared {
        box_grid: BoxGrid {
            size: g.size(),
            voxel_mm: 1.0,
            origin_ras: [5.0, 5.0, -5.0],
        },
        grid: g,
        fixed: Volume::from_vec(g, vec![0.0; n]).unwrap(),
        moving: Volume::from_vec(g, vec![0.0; n]).unwrap(),
        masks: names[..masks].iter().map(|m| (*m, mask.clone())).collect(),
        mask_source: None,
        mask_paths: Vec::new(),
        ct_check: None,
    }
}

#[test]
fn the_result_check_keeps_the_coarse_result_unless_the_override_asks() {
    let coarse = AffineTransform::from_translation([0.4, 0.0, 0.0]);
    let fine = AffineTransform::from_translation([0.4, 4.0, 0.0]);
    let registered = Registered {
        total: fine,
        coarse: Some(coarse),
        extra: Map::new(),
    };
    let prepared = checked_case(2);
    let kept = check_result(&registered, &prepared, BrainshiftMask::CoarseFine, false).unwrap();
    assert_eq!(kept.applied, coarse);
    let g = kept.guard.unwrap();
    assert!(g.rejected() && !g.overridden);
    assert!(close(g.mean_displacement_mm, 4.0, 1e-9));
    assert!(kept.limits.unwrap().error().is_none());
    assert!(guard_warning(&g)
        .unwrap()
        .contains("the coarse-mask result is kept"));
    let forced = check_result(&registered, &prepared, BrainshiftMask::CoarseFine, true).unwrap();
    assert_eq!(forced.applied, fine);
    assert!(forced.guard.unwrap().overridden);
    assert!(guard_warning(&forced.guard.unwrap())
        .unwrap()
        .contains("as the override asks"));

    let near = Registered {
        total: AffineTransform::from_translation([0.4, 0.5, 0.0]),
        coarse: Some(coarse),
        extra: Map::new(),
    };
    let passed = check_result(&near, &prepared, BrainshiftMask::CoarseFine, false).unwrap();
    assert_eq!(passed.applied, near.total);
    assert!(guard_warning(&passed.guard.unwrap()).is_none());

    let failed = Registered {
        total: fine,
        coarse: Some(AffineTransform::from_translation([0.0, 0.0, 12.0])),
        extra: Map::new(),
    };
    for allow in [false, true] {
        let e = check_result(&failed, &prepared, BrainshiftMask::CoarseFine, allow)
            .err()
            .unwrap()
            .to_string();
        assert!(e.starts_with("brainshift: E_SCRF_limits: "), "{e}");
    }
    let one = checked_case(1);
    let coarse_only = Registered {
        total: coarse,
        coarse: Some(coarse),
        extra: Map::new(),
    };
    let c = check_result(&coarse_only, &one, BrainshiftMask::Coarse, false).unwrap();
    assert!(c.guard.is_none() && c.limits.is_some());
    let none = Registered {
        total: AffineTransform::from_translation([0.0, 0.0, 30.0]),
        coarse: None,
        extra: Map::new(),
    };
    let n = check_result(&none, &checked_case(0), BrainshiftMask::None, false).unwrap();
    assert!(n.limits.is_none() && n.guard.is_none());
}

fn dropped_extra(index: usize) -> Map<String, Value> {
    let mut extra = Map::new();
    extra.insert(
        "reg_dropped".into(),
        json!([{
            "index": index,
            "stage": format!("S{}", index + 1),
            "level": 0,
            "reason": "level 1 of 3 (shrink factors 4x4x4): no usable sample"
        }]),
    );
    extra
}

#[test]
fn a_dropped_fine_stage_keeps_the_coarse_result_and_says_so() {
    let coarse = AffineTransform::from_translation([0.4, 0.0, 0.0]);
    let fine = AffineTransform::from_translation([0.4, 0.5, 0.0]);
    let with = |extra: Map<String, Value>| Registered {
        total: fine,
        coarse: Some(coarse),
        extra,
    };
    let c = check_result(
        &with(dropped_extra(FINE_STAGE_INDEX)),
        &checked_case(2),
        BrainshiftMask::CoarseFine,
        false,
    )
    .unwrap();
    assert_ne!(fine, coarse);
    assert_eq!(c.applied, coarse);
    assert!(!c.guard.unwrap().rejected());
    let why = c.fine_dropped.clone().unwrap();
    assert!(why.contains("no usable sample"), "{why}");
    assert!(fine_dropped_warning(&why).contains("S4 was dropped"));
    assert_eq!(
        applied_mask_of(BrainshiftMask::CoarseFine, &c),
        BrainshiftMask::Coarse
    );
    let rec = fine_guard_record(&c);
    assert_eq!(rec["applied"], json!("coarse"));
    assert!(rec["dropped"]
        .as_str()
        .unwrap()
        .starts_with("fine stage dropped: level 1 of 3"));

    let plain = check_result(
        &with(Map::new()),
        &checked_case(2),
        BrainshiftMask::CoarseFine,
        false,
    )
    .unwrap();
    assert_eq!(plain.applied, fine);
    assert_eq!(
        applied_mask_of(BrainshiftMask::CoarseFine, &plain),
        BrainshiftMask::CoarseFine
    );
    assert_eq!(fine_guard_record(&plain)["applied"], json!("fine"));
    assert!(fine_guard_record(&plain).get("dropped").is_none());

    let s2 = check_result(
        &with(dropped_extra(1)),
        &checked_case(2),
        BrainshiftMask::CoarseFine,
        false,
    )
    .unwrap();
    assert!(s2.fine_dropped.is_none());
    assert_eq!(s2.applied, fine);
}

#[test]
fn a_dropped_coarse_masked_stage_stops_the_step() {
    let coarse = AffineTransform::from_translation([0.4, 0.0, 0.0]);
    for (masks, mask) in [(1, BrainshiftMask::Coarse), (2, BrainshiftMask::CoarseFine)] {
        let registered = Registered {
            total: coarse,
            coarse: Some(coarse),
            extra: dropped_extra(COARSE_STAGE_INDEX),
        };
        let e = check_result(&registered, &checked_case(masks), mask, false)
            .err()
            .unwrap()
            .to_string();
        assert!(e.starts_with("brainshift: E_SCRF_dropped: "), "{e}");
        assert!(e.contains("S3") && e.contains("no usable sample"), "{e}");
    }
    let early = Registered {
        total: coarse,
        coarse: Some(coarse),
        extra: dropped_extra(0),
    };
    let c = check_result(&early, &checked_case(1), BrainshiftMask::Coarse, false).unwrap();
    assert_eq!(c.applied, coarse);
    assert!(c.fine_dropped.is_none());
}

#[test]
fn the_ants_coarse_fine_runs_as_the_coarse_call_then_the_fine_stage() {
    let s = Schedule::for_box([100, 100, 100]);
    let exe = Path::new("antsRegistration");
    let (f, m, work) = (
        Path::new("f.nii.gz"),
        Path::new("m.nii.gz"),
        Path::new("work"),
    );
    let c = PathBuf::from("c.nii.gz");
    let fine = PathBuf::from("f2.nii.gz");
    let count = |a: &[String], s: &str| a.iter().filter(|x| x.as_str() == s).count();

    let none = ants_calls(exe, f, m, work, &[], &s);
    assert_eq!(none.len(), 1);
    assert_eq!(
        none[0].argv,
        ants_argv(exe, f, m, &work.join("bs_"), &[], &s)
    );

    let coarse = ants_calls(exe, f, m, work, std::slice::from_ref(&c), &s);
    assert_eq!(coarse.len(), 1);

    let both = ants_calls(exe, f, m, work, &[c.clone(), fine.clone()], &s);
    assert_eq!(both.len(), 2);
    assert_eq!(both[0], coarse[0]);
    assert_eq!(
        both[0].result,
        derivatives::suffixed(&work.join("bs_"), derivatives::ANTS_AFFINE_SUFFIX)
    );
    let second = &both[1].argv;
    assert_eq!(count(second, "--initial-moving-transform"), 1);
    let init = second
        .iter()
        .position(|x| x == "--initial-moving-transform")
        .unwrap();
    assert_eq!(second[init + 1], both[0].result.to_string_lossy());
    assert_eq!(count(second, "--transform"), 1);
    assert!(
        second.iter().any(|x| x.starts_with("Affine[")),
        "{second:?}"
    );
    assert_eq!(count(second, "--masks"), 1);
    assert_eq!(count(second, "[f2.nii.gz,f2.nii.gz]"), 1);
    assert_eq!(count(second, "[c.nii.gz,c.nii.gz]"), 0);
    assert!(!second.iter().any(|x| x == "[f.nii.gz,m.nii.gz,1]"));
    let out = second.iter().position(|x| x == "--output").unwrap();
    assert_eq!(second[out + 1], work.join("bs_fine_").to_string_lossy());
    for flag in ["--float", "--use-histogram-matching"] {
        let i = second.iter().position(|x| x == flag).unwrap();
        assert_eq!(second[i + 1], "1");
    }
    assert!(second.iter().any(|x| x == "--random-seed"));
    assert!(second.iter().any(|x| x.contains("8x4x2x2x1")), "{second:?}");
    assert_eq!(
        both[1].result,
        derivatives::suffixed(&work.join("bs_fine_"), derivatives::ANTS_AFFINE_SUFFIX)
    );
}

#[test]
fn the_review_reads_the_recorded_checks() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("log.json");
    let guard = FineGuard {
        mean_displacement_mm: 3.2,
        max_scale_change: 0.04,
        overridden: false,
    };
    let ct = CtCheck {
        zero_fraction: 0.08,
        overridden: true,
    };
    let rec = json!({
        "mask": "coarse_fine",
        "applied_mask": "coarse",
        "fine_guard": guard.json(),
        "ct_check": ct.json(),
    });
    std::fs::write(&log, rec.to_string()).unwrap();
    let s = review_summary(&log).unwrap();
    assert_eq!(s.mask, Some(BrainshiftMask::CoarseFine));
    assert_eq!(s.fine_guard, Some(guard));
    assert_eq!(s.ct_check, Some(ct));
    assert!(s.fine_guard.unwrap().rejected());
}

fn stable_opts(mask: BrainshiftMask, stable: bool) -> RunOptions {
    let mut o = RunOptions::new("/data", "1");
    o.brainshift_mask = mask;
    o.brainshift_stable_fine = stable;
    o
}

#[test]
fn the_stable_fine_step_is_off_by_default_and_needs_the_coarse_fine_mask() {
    assert!(!RunOptions::new("/data", "1").brainshift_stable_fine);
    assert!(!stable_fine_applies(&stable_opts(
        BrainshiftMask::CoarseFine,
        false
    )));
    assert!(!stable_fine_applies(&stable_opts(
        BrainshiftMask::Coarse,
        true
    )));
    assert!(!stable_fine_applies(&stable_opts(
        BrainshiftMask::None,
        true
    )));
    assert!(stable_fine_applies(&stable_opts(
        BrainshiftMask::CoarseFine,
        true
    )));
    for size in [[256, 100, 256], [100, 257, 10]] {
        let lead = Schedule::for_options(size, &stable_opts(BrainshiftMask::CoarseFine, false));
        assert_eq!(lead, Schedule::for_box(size));
        assert_eq!(lead.fine_recipe(), lead.recipe(LinearKind::Affine));
        assert_eq!(lead.json()["fine_schedule"], "lead_dbs");
        assert!(lead.json().get("fine_step").is_none());
        let coarse_only = Schedule::for_options(size, &stable_opts(BrainshiftMask::Coarse, true));
        assert!(!coarse_only.stable_fine);
        let stable = Schedule::for_options(size, &stable_opts(BrainshiftMask::CoarseFine, true));
        assert_eq!(stable.iterations, lead.iterations);
        assert_eq!(stable.shrink_factors, lead.shrink_factors);
        assert_eq!(
            stable.recipe(LinearKind::Affine),
            lead.recipe(LinearKind::Affine)
        );
        assert_eq!(
            stable.recipe(LinearKind::Rigid),
            lead.recipe(LinearKind::Rigid)
        );
        let fine = stable.fine_recipe();
        assert_eq!(fine.iterations, vec![250, 100, 0]);
        assert_eq!(fine.shrink_factors, vec![4, 2, 1]);
        assert_eq!(fine.smoothing_sigmas, vec![2.0, 1.0, 1.0]);
        let j = stable.json();
        assert_eq!(j["fine_schedule"], "stable");
        assert_eq!(j["fine_step"]["convergence"], "[250x100x0,1e-6,10]");
        assert_eq!(j["fine_step"]["shrink_factors"], "4x2x1");
        assert_eq!(j["fine_step"]["smoothing_sigmas"], "2x1x1vox");
        assert!(recorded_stable_fine(&json!({"schedule": j})));
        assert!(!recorded_stable_fine(&json!({"schedule": lead.json()})));
        assert!(!recorded_stable_fine(&json!({})));
    }
}

#[test]
fn both_backends_run_the_same_stable_fine_schedule() {
    let stable = Schedule::for_options(
        [100, 100, 100],
        &stable_opts(BrainshiftMask::CoarseFine, true),
    );
    let lead = Schedule::for_box([100, 100, 100]);
    let g = grid([16, 16, 16], 2.0, [-16.0; 3]);
    let fixed = blob(&g, [0.0; 3], 4.0);
    let moving = blob(&g, [2.0, 0.0, -2.0], 4.0);
    let mask = MaskVolume::new(g, vec![1.0; g.num_voxels()]).unwrap();
    let masks = [mask.clone(), mask];
    let plan = stage_plan(&fixed, &moving, &masks, &stable).unwrap();
    assert_eq!(plan.linear.len(), 4);
    assert_ne!(plan.linear[2].iterations, plan.linear[3].iterations);
    assert_eq!(
        plan.linear[2].iterations,
        stable.recipe(LinearKind::Affine).iterations
    );
    assert_eq!(plan.linear[2].iterations, lead.iterations);
    assert_eq!(plan.linear[2].shrink_factors, lead.shrink_factors);
    assert_eq!(plan.linear[3].iterations, vec![250, 100, 0]);
    assert_eq!(plan.linear[3].shrink_factors, vec![4, 2, 1]);
    assert_eq!(plan.linear[3].smoothing_sigmas, vec![2.0, 1.0, 1.0]);
    let lead_plan = stage_plan(&fixed, &moving, &masks, &lead).unwrap();
    assert_eq!(lead_plan.linear[3].iterations, lead.iterations);
    let exe = Path::new("antsRegistration");
    let (f, m) = (Path::new("f.nii.gz"), Path::new("m.nii.gz"));
    let args = ants_fine_argv(
        exe,
        f,
        m,
        Path::new("bs_fine_"),
        Path::new("c.mat"),
        Path::new("f2.nii.gz"),
        &stable,
    );
    let value = |a: &[String], flag: &str| {
        a.iter()
            .position(|x| x == flag)
            .map(|i| a[i + 1].clone())
            .unwrap()
    };
    assert_eq!(value(&args, "--convergence"), "[250x100x0,1e-6,10]");
    assert_eq!(value(&args, "--shrink-factors"), "4x2x1");
    assert_eq!(value(&args, "--smoothing-sigmas"), "2x1x1vox");
    let expected = stable.fine_recipe().to_ants_args("f.nii.gz", "m.nii.gz");
    assert!(args
        .windows(expected.len())
        .any(|w| w == expected.as_slice()));
    let calls = ants_calls(
        exe,
        f,
        m,
        Path::new("work"),
        &[PathBuf::from("c.nii.gz"), PathBuf::from("f2.nii.gz")],
        &stable,
    );
    assert_eq!(calls.len(), 2);
    assert!(calls[0]
        .argv
        .iter()
        .any(|x| x == "[1000x500x250x100x0,1e-6,10]"));
    assert!(calls[1].argv.iter().any(|x| x == "[250x100x0,1e-6,10]"));
    assert!(!calls[1]
        .argv
        .iter()
        .any(|x| x == "[1000x500x250x100x0,1e-6,10]"));
    let lead_calls = ants_calls(
        exe,
        f,
        m,
        Path::new("work"),
        &[PathBuf::from("c.nii.gz"), PathBuf::from("f2.nii.gz")],
        &lead,
    );
    assert!(lead_calls[1]
        .argv
        .iter()
        .any(|x| x == "[1000x500x250x100x0,1e-6,10]"));
}

#[test]
fn an_approved_result_with_another_fine_schedule_does_not_serve_the_run() {
    let dir = tempfile::tempdir().unwrap();
    let sub = subject(dir.path());
    let log = derivatives::brainshift_method_log(&sub);
    std::fs::create_dir_all(log.parent().unwrap()).unwrap();
    let write = |schedule: Value| {
        std::fs::write(
            &log,
            json!({"approval": 1, "mask": "coarse_fine", "schedule": schedule}).to_string(),
        )
        .unwrap();
    };
    let lead = Schedule::for_box([100, 100, 100]).json();
    let stable = Schedule::for_options(
        [100, 100, 100],
        &stable_opts(BrainshiftMask::CoarseFine, true),
    )
    .json();
    let mut opts = RunOptions::new(dir.path(), "1");
    opts.brainshift_mask = BrainshiftMask::CoarseFine;
    write(lead.clone());
    assert!(approved_outputs_match(&sub, &opts).is_ok());
    opts.brainshift_stable_fine = true;
    let e = approved_outputs_match(&sub, &opts).unwrap_err();
    assert!(e.contains("more stable fine step"), "{e}");
    write(stable.clone());
    assert!(approved_outputs_match(&sub, &opts).is_ok());
    opts.brainshift_stable_fine = false;
    assert!(approved_outputs_match(&sub, &opts).is_ok());
    write(json!(null));
    assert!(approved_outputs_match(&sub, &opts).is_ok());
    opts.brainshift_stable_fine = true;
    assert!(approved_outputs_match(&sub, &opts).is_err());
    std::fs::write(
        &log,
        json!({"approval": 1, "mask": "coarse_fine", "applied_mask": "coarse",
               "fine_guard": {"rejected": true, "overridden": false}, "schedule": stable})
        .to_string(),
    )
    .unwrap();
    assert!(approved_outputs_match(&sub, &opts).is_ok());
    opts.brainshift_stable_fine = false;
    assert!(approved_outputs_match(&sub, &opts).is_ok());
}

#[test]
fn a_redo_keeps_the_stable_fine_step_only_as_the_run_asked_for_it() {
    let coarse = stable_opts(BrainshiftMask::Coarse, false);
    let next = redo_options(&coarse, &Redo::Mask(BrainshiftMask::CoarseFine));
    assert_eq!(next.brainshift_mask, BrainshiftMask::CoarseFine);
    assert!(!stable_fine_applies(&next));
    let keep = redo_options(&coarse, &Redo::KeepFine);
    assert!(keep.brainshift_override_fine_guard);
    assert!(!stable_fine_applies(&keep));
    let asked = stable_opts(BrainshiftMask::Coarse, true);
    assert!(!stable_fine_applies(&asked));
    let next = redo_options(&asked, &Redo::Mask(BrainshiftMask::CoarseFine));
    assert!(stable_fine_applies(&next));
    let back = redo_options(&next, &Redo::Mask(BrainshiftMask::Coarse));
    assert!(!stable_fine_applies(&back));
    assert!(stable_fine_applies(&redo_options(&asked, &Redo::KeepFine)));
}

#[test]
fn the_review_summary_reads_the_fine_schedule_from_the_record() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("log.json");
    let stable = Schedule::for_options(
        [100, 100, 100],
        &stable_opts(BrainshiftMask::CoarseFine, true),
    )
    .json();
    std::fs::write(
        &log,
        json!({"mask": "coarse_fine", "schedule": stable}).to_string(),
    )
    .unwrap();
    assert!(review_summary(&log).unwrap().stable_fine);
    std::fs::write(&log, json!({"mask": "coarse_fine"}).to_string()).unwrap();
    assert!(!review_summary(&log).unwrap().stable_fine);
}

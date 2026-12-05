// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

#![allow(clippy::unwrap_used)]

use super::*;
use crate::bids::resolve_subject_with;
use fastwarp_reg::linalg::IDENTITY3;
use fastwarp_reg::transform::DisplacementField;

const SPACE: &str = "TESTSPACE";
const W: [f64; 3] = [0.5, -0.25, 0.3];

struct Case {
    root: PathBuf,
    sub: Subject,
    opts: RunOptions,
}

impl Drop for Case {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn tgrid() -> Grid {
    Grid::new([16, 16, 16], [2.0; 3], [-15.0; 3], IDENTITY3).unwrap()
}

fn field_grid() -> Grid {
    Grid::new([24, 24, 24], [4.0; 3], [-46.0; 3], IDENTITY3).unwrap()
}

fn ramp(g: &Grid, path: &Path) {
    let data: Vec<f32> = (0..g.num_voxels())
        .map(|i| {
            let [a, b, c] = g.ijk(i);
            (a + 2 * b + 3 * c) as f32
        })
        .collect();
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    Volume::from_vec(*g, data)
        .unwrap()
        .save_nifti(path)
        .unwrap();
}

fn rotation(deg: f64, shift: [f64; 3]) -> AffineTransform {
    let (s, c) = deg.to_radians().sin_cos();
    AffineTransform::new(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
        shift,
        [2.0, -1.0, 0.5],
    )
}

fn auto_pair(a: &AffineTransform, w: [f64; 3]) -> (TransformChain, TransformChain) {
    let fg = field_grid();
    let forward = TransformChain::from_queue(vec![
        TransformElem::Affine(*a),
        TransformElem::DisplacementField(DisplacementField::from_fn(fg, |_| w)),
    ]);
    let inverse = TransformChain::from_queue(vec![
        TransformElem::DisplacementField(DisplacementField::from_fn(fg, |_| w.map(|v| -v))),
        TransformElem::Affine(a.inverse().unwrap()),
    ]);
    (forward, inverse)
}

fn case(tag: &str) -> Case {
    let root = std::env::temp_dir().join(format!("dbsloc_refine_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let g = tgrid();
    ramp(
        &g,
        &root.join("rawdata/sub-1/ses-preop/anat/sub-1_ses-preop_T1w.nii.gz"),
    );
    let tpl = root.join("tpl").join("t1.nii.gz");
    ramp(&g, &tpl);
    let sub = resolve_subject_with(&root, "1", false).unwrap();
    let log = derivatives::norm_method_log(&sub);
    std::fs::create_dir_all(log.parent().unwrap()).unwrap();
    std::fs::write(
        &log,
        serde_json::to_string_pretty(&json!({
            "method": "ants_syn",
            "template_space": SPACE,
            "template": [tpl.to_string_lossy()],
            "approval": 0,
        }))
        .unwrap(),
    )
    .unwrap();
    let (f, i) = auto_pair(&rotation(10.0, [1.0, 2.0, 3.0]), W);
    let fwd = derivatives::norm_forward(&sub, SPACE);
    std::fs::create_dir_all(fwd.parent().unwrap()).unwrap();
    write_transform_file(&fwd, &f).unwrap();
    write_transform_file(&derivatives::norm_inverse(&sub, SPACE), &i).unwrap();
    ramp(&g, &derivatives::norm_anchor_image(&sub, SPACE));
    let sub = resolve_subject_with(&root, "1", false).unwrap();
    assert_eq!(sub.norm.template_space.as_deref(), Some(SPACE));
    let opts = RunOptions::new(&root, "1");
    Case { root, sub, opts }
}

fn corr(
    name: &str,
    kind: &str,
    radius: f64,
    source: &[[f64; 3]],
    target: &[[f64; 3]],
) -> Correction {
    Correction {
        name: name.to_owned(),
        kind: kind.to_owned(),
        radius_mm: radius,
        include: true,
        source: source.to_vec(),
        target: target.to_vec(),
        snap: None,
        created: None,
    }
}

fn record(corrections: Vec<Correction>, stiffness: f64) -> Record {
    Record {
        version: RECORD_VERSION,
        state: None,
        frame: Frame::Template,
        space: Some(SPACE.to_owned()),
        stiffness,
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

fn write_record(sub: &Subject, rec: &Record) {
    let p = derivatives::refinement_record(sub);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(&p, record_bytes(rec).unwrap()).unwrap();
}

fn targets() -> Vec<[f64; 3]> {
    vec![[1.0, -1.0, 3.0], [-5.0, 3.0, -1.0], [7.0, 5.0, 1.0]]
}

fn sources() -> Vec<[f64; 3]> {
    vec![[3.0, -2.0, 4.5], [-4.0, 4.5, -2.0], [7.5, 4.0, 2.0]]
}

fn collect(lines: &mut Vec<String>) -> impl FnMut(String) + '_ {
    move |l| lines.push(l)
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt()
}

fn approval(path: &Path) -> Option<bool> {
    crate::locks::read_approval(path)
        .unwrap()
        .and_then(|v| v.get("approval").and_then(Value::as_bool))
}

#[test]
fn the_stored_grid_keeps_the_extent_at_one_millimetre_or_coarser() {
    let fine = Grid::new([9, 9, 5], [0.5; 3], [-2.0, 3.0, 1.0], IDENTITY3).unwrap();
    let g = stored_grid(&fine).unwrap();
    assert_eq!(g.spacing(), [1.0; 3]);
    assert_eq!(g.size(), [5, 5, 3]);
    assert_eq!(g.origin(), fine.origin());
    let coarse = stored_grid(&tgrid()).unwrap();
    assert_eq!(coarse.size(), [16, 16, 16]);
    assert_eq!(coarse.spacing(), [2.0; 3]);
}

#[test]
fn the_refined_chain_moves_each_landmark_exactly_and_its_inverse_undoes_it() {
    let c = case("exact");
    let auto_forward = read_chain(&derivatives::norm_forward(&c.sub, SPACE)).unwrap();
    let rec = record(
        vec![
            corr("point_1", "point", 15.0, &sources()[..1], &targets()[..1]),
            corr("drawing_1", "draw", 15.0, &sources()[1..], &targets()[1..]),
        ],
        0.0,
    );
    write_record(&c.sub, &rec);
    let mut lines = Vec::new();
    let report = save(&c.sub, &c.opts, &mut collect(&mut lines)).unwrap();
    assert_eq!(report.corrections, 2);
    assert_eq!(report.landmarks, 3);
    let fwd = read_chain(&derivatives::norm_forward(&c.sub, SPACE)).unwrap();
    let inv = read_chain(&derivatives::norm_inverse(&c.sub, SPACE)).unwrap();
    assert_eq!(fwd.len(), 3);
    assert_eq!(inv.len(), 3);
    assert!(matches!(
        fwd.queue()[2],
        TransformElem::DisplacementField(_)
    ));
    assert!(matches!(
        inv.queue()[0],
        TransformElem::DisplacementField(_)
    ));
    for (s, t) in sources().into_iter().zip(targets()) {
        let want = auto_forward.apply(ras_to_lps(s));
        let got = fwd.apply(ras_to_lps(t));
        assert!(dist(got, want) < 1e-4, "{t:?}: {got:?} vs {want:?}");
        let back = inv.apply(want);
        assert!(dist(back, ras_to_lps(t)) < 0.1, "{t:?}: {back:?}");
    }
    let far = [40.0, 40.0, 40.0];
    assert!(dist(fwd.apply(far), auto_forward.apply(far)) < 1e-9);
    let rec: Value =
        serde_json::from_slice(&std::fs::read(derivatives::refinement_record(&c.sub)).unwrap())
            .unwrap();
    assert_eq!(rec["state"], "applied");
    assert_eq!(rec["applied"]["solver"]["landmarks"], 3);
    assert_eq!(rec["applied"]["solver"]["rank"], 3);
    assert_eq!(rec["applied"]["stored_grid"]["dims"], json!([16, 16, 16]));
    assert_eq!(
        rec["applied"]["inverse_residual_mm"]["not_inverted_voxels"],
        0
    );
    for key in [
        "fit_s",
        "evaluate_s",
        "jacobian_s",
        "inverse_s",
        "write_s",
        "images_s",
        "total_s",
    ] {
        assert!(rec["applied"]["timings"][key].is_f64(), "{key}");
    }
    assert_eq!(
        rec["base"]["forward_sha256"],
        json!(file_sha(&derivatives::norm_forward_automatic(&c.sub, SPACE)).unwrap())
    );
    assert_eq!(
        rec["applied"]["forward_sha256"],
        json!(file_sha(&derivatives::norm_forward(&c.sub, SPACE)).unwrap())
    );
    let mlog: Value =
        serde_json::from_slice(&std::fs::read(derivatives::norm_method_log(&c.sub)).unwrap())
            .unwrap();
    assert_eq!(mlog["method"], "ants_syn");
    assert_eq!(mlog["refinement"]["state"], "applied");
    assert_eq!(mlog["refinement"]["corrections"], 2);
    assert_eq!(mlog["refinement"]["landmarks"], 3);
    let lock = stage_approval_path(&c.sub.locks_dir(), "refine");
    assert_eq!(approval(&lock), Some(false));
    assert!(!lines.iter().any(|l| l.contains("folds")), "{lines:?}");
    let methods = std::fs::read_to_string(derivatives::methods_log(&c.sub)).unwrap();
    assert!(methods.contains("] refine | "), "{methods}");
    assert!(
        methods.contains("with 2 corrections (3 landmark pairs;"),
        "{methods}"
    );
    assert!(methods.contains("Oxenford"), "{methods}");
}

#[test]
fn the_correction_is_applied_before_the_automatic_chain() {
    let c = case("order");
    let t = [1.0, -1.0, 3.0];
    let s = [3.0, -1.0, 3.0];
    write_record(
        &c.sub,
        &record(vec![corr("p", "point", 15.0, &[s], &[t])], 0.0),
    );
    let auto = read_chain(&derivatives::norm_forward(&c.sub, SPACE)).unwrap();
    save(&c.sub, &c.opts, &mut |_| {}).unwrap();
    let fwd = read_chain(&derivatives::norm_forward(&c.sub, SPACE)).unwrap();
    let got = fwd.apply(ras_to_lps(t));
    let after = auto.apply(ras_to_lps(t));
    let swapped = [after[0] - 2.0, after[1], after[2]];
    assert!(dist(got, auto.apply(ras_to_lps(s))) < 1e-4);
    assert!(dist(got, swapped) > 0.1, "{got:?} {swapped:?}");
}

#[test]
fn revert_restores_the_automatic_composites_byte_for_byte() {
    let c = case("revert");
    let fwd = derivatives::norm_forward(&c.sub, SPACE);
    let inv = derivatives::norm_inverse(&c.sub, SPACE);
    let before = (std::fs::read(&fwd).unwrap(), std::fs::read(&inv).unwrap());
    write_record(
        &c.sub,
        &record(
            vec![corr("p", "point", 15.0, &sources()[..1], &targets()[..1])],
            0.1,
        ),
    );
    save(&c.sub, &c.opts, &mut |_| {}).unwrap();
    assert_ne!(std::fs::read(&fwd).unwrap(), before.0);
    let auto_fwd = derivatives::norm_forward_automatic(&c.sub, SPACE);
    assert_eq!(std::fs::read(&auto_fwd).unwrap(), before.0);
    save(&c.sub, &c.opts, &mut |_| {}).unwrap();
    assert_eq!(std::fs::read(&auto_fwd).unwrap(), before.0);
    let report = revert(&c.sub, &c.opts, &mut |_| {}).unwrap();
    assert_eq!(report.action, "reverted");
    assert_eq!(std::fs::read(&fwd).unwrap(), before.0);
    assert_eq!(std::fs::read(&inv).unwrap(), before.1);
    assert!(!auto_fwd.exists());
    assert!(!derivatives::norm_inverse_automatic(&c.sub, SPACE).exists());
    let rec = read_record(&derivatives::refinement_record(&c.sub))
        .unwrap()
        .unwrap();
    assert_eq!(rec.state, Some(RefineState::Reverted));
    assert_eq!(rec.corrections.len(), 1);
    assert!(rec.applied.is_none());
    let anchor = derivatives::norm_anchor_image(&c.sub, SPACE);
    let fresh = c.root.join("fresh.nii.gz");
    let auto = read_chain(&fwd).unwrap();
    apply_image(
        &c.sub.anchor_in_use().unwrap(),
        &template_grid(&anchor).unwrap(),
        &auto,
        &fresh,
    )
    .unwrap();
    let a = Volume::<f32>::load_nifti(&anchor).unwrap();
    let b = Volume::<f32>::load_nifti(&fresh).unwrap();
    assert_eq!(a.data(), b.data());
    let mut lines = Vec::new();
    let again = revert(&c.sub, &c.opts, &mut collect(&mut lines)).unwrap();
    assert_eq!(again.action, "none");
    assert!(lines[0].contains("nothing to revert"), "{lines:?}");
    let methods = std::fs::read_to_string(derivatives::methods_log(&c.sub)).unwrap();
    assert!(methods.contains("The manual refinement of the normalization was removed."));
    let mlog: Value =
        serde_json::from_slice(&std::fs::read(derivatives::norm_method_log(&c.sub)).unwrap())
            .unwrap();
    assert!(mlog.get("refinement").is_none(), "{mlog}");
}

#[test]
fn a_save_invalidates_reconstruct_and_its_dependents() {
    let c = case("invalidate");
    let locks = c.sub.locks_dir();
    std::fs::create_dir_all(&locks).unwrap();
    for s in ["normalize", "reconstruct", "vat", "visualize"] {
        std::fs::write(locks.join(format!("{s}.json")), r#"{"approval": true}"#).unwrap();
    }
    write_record(
        &c.sub,
        &record(
            vec![corr("p", "point", 15.0, &sources()[..1], &targets()[..1])],
            0.1,
        ),
    );
    let mut lines = Vec::new();
    let report = save(&c.sub, &c.opts, &mut collect(&mut lines)).unwrap();
    for s in ["reconstruct", "vat", "visualize"] {
        let lock = locks.join(format!("{s}.json"));
        assert_eq!(approval(&lock), Some(false), "{s}");
        let v = crate::locks::read_approval(&lock).unwrap().unwrap();
        assert_eq!(v["invalidated_by"], "refine", "{s}");
    }
    assert_eq!(approval(&locks.join("normalize.json")), Some(true));
    assert!(report.invalidation.unwrap().contains("reconstruct"));
    assert!(!lines.iter().any(|l| l.contains("remapped")), "{lines:?}");

    std::fs::write(locks.join("reconstruct.json"), r#"{"approval": true}"#).unwrap();
    let reco = c.sub.reconstruction_json();
    std::fs::create_dir_all(reco.parent().unwrap()).unwrap();
    std::fs::write(&reco, "{}").unwrap();
    let mut lines = Vec::new();
    save(&c.sub, &c.opts, &mut collect(&mut lines)).unwrap();
    assert_eq!(approval(&locks.join("reconstruct.json")), Some(false));
    assert!(
        lines.iter().any(|l| l
            .starts_with("dbsloc: warning: refine: the reconstruction could not be remapped (")
            && l.ends_with("); run reconstruct again")),
        "{lines:?}"
    );
}

fn normalize_again(
    c: &Case,
    a: &AffineTransform,
    auto: Option<(TransformChain, TransformChain)>,
) -> (Option<Reapplied>, Vec<u8>) {
    let fwd = derivatives::norm_forward(&c.sub, SPACE);
    let inv = derivatives::norm_inverse(&c.sub, SPACE);
    let anchor = derivatives::norm_anchor_image(&c.sub, SPACE);
    let mlog = derivatives::norm_method_log(&c.sub);
    let mut t = vec![fwd.clone(), inv.clone(), anchor.clone(), mlog.clone()];
    t.extend(normalize_targets(&c.sub, SPACE));
    let reapplies = t.len() > 6;
    let staged = Staged::new(t).unwrap();
    let (f, i) = auto.unwrap_or_else(|| auto_pair(a, [0.2, 0.1, -0.4]));
    write_transform_file(&staged.tmp(&fwd), &f).unwrap();
    write_transform_file(&staged.tmp(&inv), &i).unwrap();
    let new_auto = std::fs::read(staged.tmp(&fwd)).unwrap();
    std::fs::copy(&anchor, staged.tmp(&anchor)).unwrap();
    let mut log: Value = serde_json::from_slice(&std::fs::read(&mlog).unwrap()).unwrap();
    log.as_object_mut().unwrap().remove("refinement");
    std::fs::write(staged.tmp(&mlog), serde_json::to_string(&log).unwrap()).unwrap();
    let tpl = c.root.join("tpl").join("t1.nii.gz");
    let src = c.sub.anchor_in_use().unwrap();
    let out = if reapplies {
        reapply_in_normalize(
            &NormalizeReapply {
                sub: &c.sub,
                space: SPACE,
                template: &tpl,
                forward: &fwd,
                inverse: &inv,
                method_log: &mlog,
                anchor_src: &src,
                anchor_out: &anchor,
                postop: Vec::new(),
            },
            &staged,
        )
        .unwrap()
    } else {
        None
    };
    staged.commit(None).unwrap();
    (out, new_auto)
}

#[test]
fn a_new_normalization_applies_the_stored_landmarks_again() {
    let c = case("reapply");
    let rec = record(
        vec![corr("p", "point", 15.0, &sources()[..1], &targets()[..1])],
        0.0,
    );
    write_record(&c.sub, &rec);
    save(&c.sub, &c.opts, &mut |_| {}).unwrap();
    let saved = read_record(&derivatives::refinement_record(&c.sub))
        .unwrap()
        .unwrap();
    let a2 = rotation(-6.0, [3.0, -1.0, 0.5]);
    let (out, new_auto) = normalize_again(&c, &a2, None);
    let lines = out.as_ref().unwrap().log_lines();
    assert_eq!(
        lines[0],
        "dbsloc: note: normalize: the refinement (1 corrections) was applied again on the new normalization; its approval is withdrawn for review in Refine normalization"
    );
    let auto_fwd = derivatives::norm_forward_automatic(&c.sub, SPACE);
    assert_eq!(std::fs::read(&auto_fwd).unwrap(), new_auto);
    let fwd = read_chain(&derivatives::norm_forward(&c.sub, SPACE)).unwrap();
    assert_eq!(fwd.len(), 3);
    let auto = read_chain(&auto_fwd).unwrap();
    let got = fwd.apply(ras_to_lps(targets()[0]));
    assert!(dist(got, auto.apply(ras_to_lps(sources()[0]))) < 1e-4);
    let after = read_record(&derivatives::refinement_record(&c.sub))
        .unwrap()
        .unwrap();
    assert_eq!(after.corrections, saved.corrections);
    assert_eq!(
        serde_json::to_string(&after.corrections).unwrap(),
        serde_json::to_string(&saved.corrections).unwrap()
    );
    assert_eq!(after.state, Some(RefineState::Applied));
    let re = after.reapplied.unwrap();
    assert_eq!(re["after"], "normalize");
    assert_eq!(re["previous_base"], saved.base.unwrap());
    assert_eq!(
        after.base.unwrap()["forward_sha256"],
        json!(file_sha(&auto_fwd).unwrap())
    );
    let mlog: Value =
        serde_json::from_slice(&std::fs::read(derivatives::norm_method_log(&c.sub)).unwrap())
            .unwrap();
    assert_eq!(mlog["refinement"]["state"], "applied");
}

#[test]
fn a_failed_reapplication_keeps_the_automatic_normalization() {
    let c = case("reapply_fail");
    write_record(
        &c.sub,
        &record(
            vec![corr("p", "point", 15.0, &sources()[..1], &targets()[..1])],
            0.0,
        ),
    );
    save(&c.sub, &c.opts, &mut |_| {}).unwrap();
    let linear = TransformChain::from_queue(vec![TransformElem::Affine(rotation(3.0, [0.0; 3]))]);
    let linear_inv = linear.inverse().unwrap();
    let (out, new_auto) = normalize_again(&c, &rotation(0.0, [0.0; 3]), Some((linear, linear_inv)));
    let lines = out.unwrap().log_lines();
    assert!(
        lines[0].starts_with("dbsloc: warning: normalize: the refinement could not be applied again (refine: E_REFINE_method: "),
        "{lines:?}"
    );
    assert!(lines[0].ends_with("; the automatic normalization is in use"));
    assert_eq!(
        std::fs::read(derivatives::norm_forward(&c.sub, SPACE)).unwrap(),
        new_auto
    );
    assert!(!derivatives::norm_forward_automatic(&c.sub, SPACE).exists());
    assert!(!derivatives::norm_inverse_automatic(&c.sub, SPACE).exists());
    let rec = read_record(&derivatives::refinement_record(&c.sub))
        .unwrap()
        .unwrap();
    assert_eq!(rec.state, Some(RefineState::ReapplyFailed));
    assert!(rec.reapplied.unwrap()["error"]
        .as_str()
        .unwrap()
        .contains("E_REFINE_method"));
}

#[test]
fn a_reverted_refinement_is_not_applied_again_and_stale_copies_go() {
    let c = case("reverted");
    write_record(
        &c.sub,
        &record(
            vec![corr("p", "point", 15.0, &sources()[..1], &targets()[..1])],
            0.0,
        ),
    );
    save(&c.sub, &c.opts, &mut |_| {}).unwrap();
    revert(&c.sub, &c.opts, &mut |_| {}).unwrap();
    let stale = derivatives::norm_forward_automatic(&c.sub, SPACE);
    std::fs::write(&stale, b"stale").unwrap();
    let (out, new_auto) = normalize_again(&c, &rotation(4.0, [1.0, 0.0, 0.0]), None);
    assert!(out.is_none());
    assert!(!stale.exists());
    assert_eq!(
        std::fs::read(derivatives::norm_forward(&c.sub, SPACE)).unwrap(),
        new_auto
    );
    let rec = read_record(&derivatives::refinement_record(&c.sub))
        .unwrap()
        .unwrap();
    assert_eq!(rec.state, Some(RefineState::Reverted));
}

#[test]
fn a_strong_small_correction_warns_about_the_fold() {
    let c = case("fold");
    write_record(
        &c.sub,
        &record(
            vec![corr(
                "smudge_1",
                "smudge",
                5.0,
                &[[9.0, -1.0, 3.0]],
                &[[1.0, -1.0, 3.0]],
            )],
            0.0,
        ),
    );
    let mut lines = Vec::new();
    let report = save(&c.sub, &c.opts, &mut collect(&mut lines)).unwrap();
    let fold = lines
        .iter()
        .find(|l| l.starts_with("dbsloc: warning: refine: the correction folds the image in "))
        .unwrap_or_else(|| panic!("{lines:?}"));
    assert!(
        fold.ends_with("; check it in Refine normalization"),
        "{fold}"
    );
    let applied = report.applied.unwrap();
    assert!(applied["jacobian"]["min"].as_f64().unwrap() <= 0.0);
    assert!(applied["jacobian"]["folded_voxels"].as_u64().unwrap() > 0);
    assert!(applied["jacobian"]["folded_mm3"].as_f64().unwrap() > 0.0);
    assert_eq!(
        report.warnings.len(),
        lines
            .iter()
            .filter(|l| l.contains("warning: refine: the"))
            .count()
    );
}

#[test]
fn every_error_of_the_record_and_the_normalization_has_its_message() {
    let c = case("errors");
    let e = save(&c.sub, &c.opts, &mut |_| {}).unwrap_err().to_string();
    assert!(
        e.starts_with("refine: E_REFINE_record: cannot read "),
        "{e}"
    );
    assert!(e.ends_with(": no such file"), "{e}");
    let mut bad = record(
        vec![corr("drawing_1", "draw", 15.0, &sources(), &targets()[..2])],
        0.1,
    );
    write_record(&c.sub, &bad);
    let e = save(&c.sub, &c.opts, &mut |_| {}).unwrap_err().to_string();
    assert_eq!(
        e,
        "refine: E_REFINE_landmarks: correction drawing_1 has 3 source and 2 target points"
    );
    bad.corrections = vec![corr(
        "point_2",
        "point",
        60.0,
        &sources()[..1],
        &targets()[..1],
    )];
    write_record(&c.sub, &bad);
    let e = save(&c.sub, &c.opts, &mut |_| {}).unwrap_err().to_string();
    assert_eq!(
        e,
        "refine: E_REFINE_landmarks: correction point_2: radius 60 mm outside 5–50 mm"
    );
    bad.corrections[0].radius_mm = 15.0;
    bad.corrections[0].kind = "nudge".into();
    write_record(&c.sub, &bad);
    let e = save(&c.sub, &c.opts, &mut |_| {}).unwrap_err().to_string();
    assert!(
        e.starts_with("refine: E_REFINE_record: correction point_2: unknown kind \"nudge\""),
        "{e}"
    );
    bad.corrections[0].kind = "point".into();
    bad.frame = Frame::Native;
    write_record(&c.sub, &bad);
    let e = save(&c.sub, &c.opts, &mut |_| {}).unwrap_err().to_string();
    assert!(
        e.starts_with("refine: E_REFINE_record: the native frame"),
        "{e}"
    );
    bad.frame = Frame::Template;
    bad.space = Some("OtherSpace".into());
    write_record(&c.sub, &bad);
    let e = save(&c.sub, &c.opts, &mut |_| {}).unwrap_err().to_string();
    assert_eq!(e, "refine: E_REFINE_norm: no normalization of this subject for template OtherSpace (run normalize first)");
    std::fs::write(
        derivatives::refinement_record(&c.sub),
        "{\"version\": 2, \"corrections\": []}",
    )
    .unwrap();
    let e = save(&c.sub, &c.opts, &mut |_| {}).unwrap_err().to_string();
    assert!(
        e.contains("E_REFINE_record") && e.ends_with("version 2 is not supported (expected 1)"),
        "{e}"
    );

    let (f, i) = auto_pair(&rotation(0.0, [0.0; 3]), W);
    let linear = TransformChain::from_queue(vec![f.queue()[0].clone()]);
    let e = fit_correction(&linear, &i, &record(Vec::new(), 0.1), &tgrid(), None)
        .err()
        .unwrap()
        .to_string();
    assert_eq!(
        e,
        "refine: E_REFINE_method: the normalization has no deformable part; refinement needs one"
    );
    let none = fit_correction(&f, &i, &record(Vec::new(), 0.1), &tgrid(), None).unwrap();
    assert_eq!(none.report["solver"]["path"], "empty");
    assert!(none.warnings().is_empty());

    std::fs::remove_file(derivatives::norm_forward(&c.sub, SPACE)).unwrap();
    let e = save(&c.sub, &c.opts, &mut |_| {}).unwrap_err().to_string();
    assert_eq!(e, format!("refine: E_REFINE_norm: no normalization of this subject for template {SPACE} (run normalize first)"));
}

#[test]
fn stage_tokens_follow_the_option() {
    let mut o = RunOptions::new("/tmp/x", "1");
    assert_eq!(stage_outcome(&o), off_outcome());
    assert_eq!(
        off_outcome(),
        StageOutcome::skipped_as(OFF_REASON, "skip:refine: off")
    );
    o.refine_normalization = true;
    assert_eq!(
        stage_outcome(&o),
        StageOutcome::skipped_as(
            NEEDS_APP_REASON,
            "skip:refine: needs the application (apply a saved refinement with dbsloc norm refine)"
        )
    );
}

#[test]
fn record_keys_follow_the_spec() {
    let rec = record(
        vec![corr("p", "point", 15.0, &sources()[..1], &targets()[..1])],
        0.1,
    );
    let v = serde_json::to_value(&rec).unwrap();
    let keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
    for k in [
        "version",
        "state",
        "frame",
        "space",
        "stiffness",
        "field_spacing_mm",
        "corrections",
        "base",
        "applied",
        "reapplied",
        "imported_from",
        "exported",
        "software",
    ] {
        assert!(keys.contains(&k), "{k}");
    }
    let c = &v["corrections"][0];
    for k in [
        "name",
        "kind",
        "radius_mm",
        "include",
        "source",
        "target",
        "snap",
        "created",
    ] {
        assert!(c.get(k).is_some(), "{k}");
    }
    let minimal: Record = serde_json::from_str(
        r#"{"version": 1, "corrections": [{"name": "a", "kind": "fixed", "radius_mm": 10, "source": [[0,0,0]], "target": [[0,0,0]]}]}"#,
    )
    .unwrap();
    assert_eq!(minimal.stiffness, STIFFNESS_DEFAULT);
    assert_eq!(minimal.field_spacing_mm, FIELD_SPACING_DEFAULT_MM);
    assert_eq!(minimal.frame, Frame::Template);
    assert!(minimal.corrections[0].include);
    let lm = landmarks(&minimal).unwrap();
    assert_eq!(lm.len(), 1);
    let mut off = minimal.clone();
    off.corrections[0].include = false;
    assert!(landmarks(&off).unwrap().is_empty());
    let one = landmarks(&rec).unwrap();
    assert_eq!(one[0].target, ras_to_lps(targets()[0]));
    assert_eq!(one[0].source, ras_to_lps(sources()[0]));
}

fn applied_case(name: &str) -> Case {
    let c = case(name);
    write_record(
        &c.sub,
        &record(
            vec![corr("p", "point", 15.0, &sources()[..1], &targets()[..1])],
            0.0,
        ),
    );
    save(&c.sub, &c.opts, &mut |_| {}).unwrap();
    c
}

fn no_side_files(dir: &std::path::Path) {
    for e in std::fs::read_dir(dir).unwrap() {
        let name = e.unwrap().file_name().to_string_lossy().into_owned();
        assert!(!name.starts_with(".partial-refined-"), "{name}");
    }
}

#[test]
fn an_unreadable_record_fails_the_reapplication_and_is_kept() {
    let c = applied_case("reapply_unreadable");
    let rec_path = derivatives::refinement_record(&c.sub);
    std::fs::write(&rec_path, b"{ not json").unwrap();
    let (out, new_auto) = normalize_again(&c, &rotation(-4.0, [1.0, 0.0, 0.0]), None);
    let lines = out.unwrap().log_lines();
    assert!(
        lines[0].starts_with("dbsloc: warning: normalize: the refinement could not be applied again (refine: E_REFINE_record: "),
        "{lines:?}"
    );
    assert_eq!(std::fs::read(&rec_path).unwrap(), b"{ not json");
    assert_eq!(
        std::fs::read(derivatives::norm_forward(&c.sub, SPACE)).unwrap(),
        new_auto
    );
    assert!(!derivatives::norm_forward_automatic(&c.sub, SPACE).exists());
}

#[test]
fn a_reapplication_that_fails_after_the_fit_keeps_every_automatic_output() {
    let c = applied_case("reapply_late_fail");
    let anchor_src = c.sub.anchor_in_use().unwrap();
    let anchor_out = derivatives::norm_anchor_image(&c.sub, SPACE);
    let anchor_before = std::fs::read(&anchor_out).unwrap();
    std::fs::write(&anchor_src, b"not a nifti").unwrap();
    let (out, new_auto) = normalize_again(&c, &rotation(-4.0, [1.0, 0.0, 0.0]), None);
    let lines = out.unwrap().log_lines();
    assert!(
        lines[0].starts_with("dbsloc: warning: normalize: the refinement could not be applied again (refine: cannot read "),
        "{lines:?}"
    );
    assert_eq!(
        std::fs::read(derivatives::norm_forward(&c.sub, SPACE)).unwrap(),
        new_auto
    );
    assert_eq!(std::fs::read(&anchor_out).unwrap(), anchor_before);
    assert!(!derivatives::norm_forward_automatic(&c.sub, SPACE).exists());
    assert!(!derivatives::norm_inverse_automatic(&c.sub, SPACE).exists());
    let rec = read_record(&derivatives::refinement_record(&c.sub))
        .unwrap()
        .unwrap();
    assert_eq!(rec.state, Some(RefineState::ReapplyFailed));
    no_side_files(derivatives::norm_forward(&c.sub, SPACE).parent().unwrap());
    no_side_files(anchor_out.parent().unwrap());
}

const BOSTON: &str = "Boston Scientific Vercise Directed";

fn to_ras(chain: &TransformChain, p: [f64; 3]) -> [f64; 3] {
    lps_to_ras(chain.apply(ras_to_lps(p)))
}

fn lead_geometry(head: [f64; 3]) -> dbsloc_reconstruct::native_frame::SideGeometry {
    use dbsloc_reconstruct::{add3, cross3, scale3, sub3, unit3};
    let model = dbsloc_reconstruct::electrode_by_name(BOSTON).unwrap();
    let tail = add3(
        head,
        scale3(unit3([0.1, 0.2, 1.0]), model.fiducial_span_mm()),
    );
    let u = unit3(sub3(tail, head));
    let y0 = unit3([0.3, 1.0, 0.1]);
    let y = unit3(sub3(y0, scale3(u, fastwarp_core::dot3(y0, u))));
    let x = cross3(y, u);
    let r = 0.5 * model.lead_diameter_mm;
    dbsloc_reconstruct::native_frame::resolve_fiducials(
        [
            head,
            tail,
            add3(head, scale3(x, r)),
            add3(head, scale3(y, r)),
        ],
        model,
    )
    .unwrap()
}

fn side_value(g: &dbsloc_reconstruct::native_frame::SideGeometry) -> Value {
    crate::ct_recon::side_json(g)
}

fn fresh_inputs(sub: &Subject) -> Value {
    Value::Array(
        crate::locks::snap_input_paths(&crate::manual_correction::correction_input_paths(sub))
            .unwrap(),
    )
}

fn write_reco(c: &Case, native: Option<Value>, mni: Value) -> Value {
    let inputs = fresh_inputs(&c.sub);
    let mut reco = json!({
        "version": 2,
        "subj_id": "1",
        "method": if native.is_some() { "trac_core_rust_native" } else { "trac_core_rust" },
        "mni": {"1": mni},
        "props": {"1": {"elmodel": BOSTON, "manually_corrected": true}},
        "meta": {
            "elmodel": BOSTON,
            "side_keys": "1=right,2=left",
            "tail_fiducial": "fourth_level",
            "orientation": {"1": {"status": "manual", "method": "manual", "roll_deg": 30.0}},
            "manual_correction": {"1": {"review": "corrected", "roll_review": "set",
                "space": if native.is_some() { "native" } else { "mni" }, "inputs": inputs.clone()}},
            "reconstruct": {"status": {"1": "kept"}, "flags": {"1": []}, "inputs": inputs},
        },
    });
    if let Some(n) = native {
        reco["native"] = json!({"1": n});
    }
    let path = c.sub.reconstruction_json();
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_string_pretty(&reco).unwrap() + "\n").unwrap();
    reco
}

fn read_reco_file(c: &Case) -> Value {
    serde_json::from_slice(&std::fs::read(c.sub.reconstruction_json()).unwrap()).unwrap()
}

fn xyz(v: &Value) -> [f64; 3] {
    [
        v[0].as_f64().unwrap(),
        v[1].as_f64().unwrap(),
        v[2].as_f64().unwrap(),
    ]
}

fn approve_locks(c: &Case) {
    let locks = c.sub.locks_dir();
    std::fs::create_dir_all(&locks).unwrap();
    let paths = crate::manual_correction::correction_input_paths(&c.sub);
    crate::locks::write_approval(
        &locks.join("reconstruct.json"),
        true,
        Some("manual_correction"),
        &paths,
        None,
    )
    .unwrap();
    let orient: Vec<PathBuf> = crate::locks::default_lock_input_paths(&c.sub)
        .remove("orientation")
        .unwrap_or_default()
        .into_iter()
        .filter(|p| p.is_file())
        .collect();
    crate::locks::write_approval(
        &locks.join("orientation.json"),
        true,
        Some("orientation"),
        &orient,
        None,
    )
    .unwrap();
    for s in ["vat", "visualize"] {
        std::fs::write(locks.join(format!("{s}.json")), r#"{"approval": true}"#).unwrap();
    }
}

fn lock_inputs_valid(c: &Case, stage: &str) -> bool {
    let lock = crate::locks::read_approval(&c.sub.locks_dir().join(format!("{stage}.json")))
        .unwrap()
        .unwrap();
    let paths: Vec<PathBuf> = lock["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| PathBuf::from(e["path"].as_str().unwrap()))
        .collect();
    !paths.is_empty()
        && crate::locks::approval_inputs_still_valid_with(
            &lock,
            &paths,
            &mut crate::locks::HashMemo::default(),
        )
}

fn shift_record(c: &Case, t: [f64; 3]) {
    let s = [t[0] + 2.0, t[1] - 1.0, t[2] + 1.5];
    write_record(
        &c.sub,
        &record(vec![corr("p", "point", 15.0, &[s], &[t])], 0.0),
    );
}

#[test]
fn a_native_reconstruction_is_remapped_through_the_new_inverse_and_keeps_its_reviews() {
    let c = case("remap_native");
    std::fs::write(
        c.root.join("tpl").join("template.json"),
        format!("{{\"space\": \"{SPACE}\"}}"),
    )
    .unwrap();
    let auto_fwd = read_chain(&derivatives::norm_forward(&c.sub, SPACE)).unwrap();
    let t_head = [1.0, -1.0, -2.0];
    let g = lead_geometry(to_ras(&auto_fwd, t_head));
    let native = side_value(&g);
    write_reco(&c, Some(native.clone()), native.clone());
    approve_locks(&c);
    shift_record(&c, t_head);
    let mut lines = Vec::new();
    let report = save(&c.sub, &c.opts, &mut collect(&mut lines)).unwrap();
    assert_eq!(report.reconstruction, Some("remapped"), "{lines:?}");
    assert!(
        lines.iter().any(|l| l.starts_with("dbsloc: note: refine: the reconstruction was remapped to the new normalization (native path")),
        "{lines:?}"
    );
    let after = read_reco_file(&c);
    assert_eq!(after["native"]["1"], native);
    let inv = read_chain(&derivatives::norm_inverse(&c.sub, SPACE)).unwrap();
    let auto_inv = read_chain(&derivatives::norm_inverse_automatic(&c.sub, SPACE)).unwrap();
    let warped = after["mni"]["1"]["coords_mm_warped"].as_array().unwrap();
    assert_eq!(warped.len(), g.coords_mm.len());
    for (got, p) in warped.iter().zip(&g.coords_mm) {
        let want = to_ras(&inv, *p);
        assert!(dist(xyz(got), want) < 0.3, "{got:?} vs {want:?}");
    }
    {
        let mut ropts = c.opts.clone();
        ropts.normalization_template = Some(c.root.join("tpl").join("t1.nii.gz"));
        let warper =
            crate::stage_impl::subject_point_warper(&c.sub, &ropts, None, &mut |_| {}).unwrap();
        let fresh = warper.to_template(&g.coords_mm).unwrap();
        for (got, want) in warped.iter().zip(fresh) {
            assert!(dist(xyz(got), want) < 1e-6, "{got:?} vs {want:?}");
        }
    }
    let head = xyz(&after["mni"]["1"]["markers"]["head"]);
    assert!(dist(head, to_ras(&inv, g.head)) < 0.3);
    assert!(dist(head, to_ras(&auto_inv, g.head)) > 1.0);
    assert_eq!(after["meta"]["orientation"]["1"]["roll_deg"], 30.0);
    let rec = &after["meta"]["manual_correction"]["1"];
    assert_eq!(rec["review"], "corrected");
    assert_eq!(rec["roll_review"], "set");
    let paths = crate::manual_correction::correction_input_paths(&c.sub);
    let mut memo = crate::locks::HashMemo::default();
    assert!(crate::manual_correction::inputs_match(
        &rec["inputs"],
        &paths,
        &mut memo
    ));
    assert!(crate::manual_correction::inputs_match(
        &after["meta"]["reconstruct"]["inputs"],
        &paths,
        &mut memo
    ));
    let sha =
        crate::sha256::sha256_hex(&std::fs::read(derivatives::refinement_record(&c.sub)).unwrap());
    assert_eq!(
        after["meta"]["normalization_refinement"]["record_sha256"],
        json!(sha)
    );
    let locks = c.sub.locks_dir();
    let lock = crate::locks::read_approval(&locks.join("reconstruct.json"))
        .unwrap()
        .unwrap();
    assert_eq!(lock["approval"], true);
    assert!(crate::locks::approval_inputs_still_valid_with(
        &lock, &paths, &mut memo
    ));
    assert_eq!(approval(&locks.join("orientation.json")), Some(true));
    assert!(lock_inputs_valid(&c, "orientation"));
    assert_eq!(approval(&locks.join("vat.json")), Some(false));
    assert!(c.sub.reconstruction_json().with_extension("mat").is_file());
    assert!(crate::reco_remap::stale_state_warning(&c.sub, &after, "vat").is_none());

    let report = revert(&c.sub, &c.opts, &mut |_| {}).unwrap();
    assert_eq!(report.reconstruction, Some("remapped"));
    let back = read_reco_file(&c);
    let head = xyz(&back["mni"]["1"]["markers"]["head"]);
    assert!(dist(head, to_ras(&auto_inv, g.head)) < 0.3);
    assert!(back["meta"].get("normalization_refinement").is_none());
    assert!(crate::reco_remap::stale_state_warning(&c.sub, &back, "vat").is_none());
    assert!(crate::reco_remap::stale_state_warning(&c.sub, &after, "vat").is_some());
}

#[test]
fn a_template_reconstruction_moves_every_point_and_keeps_its_roll() {
    let c = case("remap_template");
    let f_old = read_chain(&derivatives::norm_forward(&c.sub, SPACE)).unwrap();
    let t_head = [1.0, -1.0, -2.0];
    let g = lead_geometry(t_head);
    let before = side_value(&g);
    write_reco(&c, None, before.clone());
    shift_record(&c, t_head);
    let report = save(&c.sub, &c.opts, &mut |_| {}).unwrap();
    assert_eq!(report.reconstruction, Some("remapped"));
    let i_new = read_chain(&derivatives::norm_inverse(&c.sub, SPACE)).unwrap();
    let moved = |p: [f64; 3]| lps_to_ras(i_new.apply(f_old.apply(ras_to_lps(p))));
    let after = read_reco_file(&c);
    let m = &after["mni"]["1"]["markers"];
    let head = xyz(&m["head"]);
    let tail = xyz(&m["tail"]);
    assert!(dist(head, moved(g.head)) < 1e-6);
    assert!(dist(tail, moved(g.tail)) < 1e-6);
    assert!(dist(head, g.head) > 1.0);
    let r = dist(g.y, g.head);
    assert!((dist(xyz(&m["y"]), head) - r).abs() < 1e-6);
    assert!((dist(xyz(&m["x"]), head) - r).abs() < 1e-6);
    let roll_before =
        dbsloc_reconstruct::orientation::roll_azimuth_deg(dbsloc_reconstruct::sub3(g.y, g.head))
            .unwrap();
    let roll_moved = dbsloc_reconstruct::orientation::roll_azimuth_deg(dbsloc_reconstruct::sub3(
        moved(g.y),
        moved(g.head),
    ))
    .unwrap();
    let roll_after = dbsloc_reconstruct::orientation::roll_azimuth_deg(dbsloc_reconstruct::sub3(
        xyz(&m["y"]),
        head,
    ))
    .unwrap();
    assert!(
        (roll_after - roll_moved).abs() < 1e-6,
        "{roll_after} vs {roll_moved}"
    );
    assert!((roll_after - roll_before).abs() < 10.0);
    assert_eq!(
        after["mni"]["1"]["coords_mm"].as_array().unwrap().len(),
        g.coords_mm.len()
    );
    assert!(after.get("native").is_none());
    assert!(after["mni"]["1"].get("coords_mm_warped").is_none());
    assert_eq!(
        after["meta"]["manual_correction"]["1"]["review"],
        "corrected"
    );
    assert_eq!(after["meta"]["orientation"]["1"]["status"], "manual");
}

#[test]
fn a_reconstruction_that_cannot_be_remapped_is_left_unchanged_and_invalidated() {
    let c = case("remap_fail");
    let t_head = [1.0, -1.0, -2.0];
    let mut side = side_value(&lead_geometry(t_head));
    side["markers"].as_object_mut().unwrap().remove("head");
    let reco = write_reco(&c, None, side);
    approve_locks(&c);
    shift_record(&c, t_head);
    let mut lines = Vec::new();
    let report = save(&c.sub, &c.opts, &mut collect(&mut lines)).unwrap();
    assert_eq!(report.reconstruction, Some("invalidated"));
    assert!(lines.iter().any(|l| l == "dbsloc: warning: refine: the reconstruction could not be remapped (side 1 has no head / tail markers); run reconstruct again"), "{lines:?}");
    assert_eq!(read_reco_file(&c), reco);
    assert_eq!(
        approval(&c.sub.locks_dir().join("reconstruct.json")),
        Some(false)
    );
}

#[test]
fn a_new_normalization_remaps_the_reconstruction_through_the_reapplied_refinement() {
    let c = case("remap_reapply");
    let t_head = [1.0, -1.0, -2.0];
    let g = lead_geometry(t_head);
    write_reco(&c, None, side_value(&g));
    shift_record(&c, t_head);
    save(&c.sub, &c.opts, &mut |_| {}).unwrap();
    let saved = read_reco_file(&c);
    let y_old = xyz(&saved["mni"]["1"]["markers"]["head"]);
    let f_old = read_chain(&derivatives::norm_forward(&c.sub, SPACE)).unwrap();
    let (out, _) = normalize_again(&c, &rotation(-6.0, [3.0, -1.0, 0.5]), None);
    let out = out.unwrap();
    let tpl = c.root.join("tpl").join("t1.nii.gz");
    let inv_path = derivatives::norm_inverse(&c.sub, SPACE);
    let mut lines = Vec::new();
    out.remap_after_normalize(&c.sub, &c.opts, &tpl, &inv_path, &mut collect(&mut lines));
    assert!(
        lines.iter().any(|l| l.starts_with("dbsloc: note: normalize: the reconstruction was remapped through the refinement applied again (template path)")),
        "{lines:?}"
    );
    let i_new = read_chain(&inv_path).unwrap();
    let after = read_reco_file(&c);
    let head = xyz(&after["mni"]["1"]["markers"]["head"]);
    assert!(
        dist(
            head,
            lps_to_ras(i_new.apply(f_old.apply(ras_to_lps(y_old))))
        ) < 1e-6
    );
    let sha =
        crate::sha256::sha256_hex(&std::fs::read(derivatives::refinement_record(&c.sub)).unwrap());
    assert_eq!(
        after["meta"]["normalization_refinement"]["record_sha256"],
        json!(sha)
    );
    assert!(crate::manual_correction::inputs_match(
        &after["meta"]["reconstruct"]["inputs"],
        &crate::manual_correction::correction_input_paths(&c.sub),
        &mut crate::locks::HashMemo::default()
    ));
    assert!(crate::reco_remap::stale_state_warning(&c.sub, &after, "vat").is_none());
}

fn stamp_stale(c: &Case, field: &str) -> Value {
    let t_head = [1.0, -1.0, -2.0];
    write_reco(c, None, side_value(&lead_geometry(t_head)));
    shift_record(c, t_head);
    save(&c.sub, &c.opts, &mut |_| {}).unwrap();
    let mut reco = read_reco_file(c);
    reco["meta"]["normalization_refinement"][field] = json!("0");
    std::fs::write(
        c.sub.reconstruction_json(),
        serde_json::to_string_pretty(&reco).unwrap() + "\n",
    )
    .unwrap();
    reco
}

#[test]
fn a_stamp_with_another_forward_composite_is_stale_and_not_moved() {
    let c = case("remap_stale_fwd");
    let reco = stamp_stale(&c, "forward_sha256");
    assert!(crate::reco_remap::stale_state_warning(&c.sub, &reco, "vat").is_some());
    let report = revert(&c.sub, &c.opts, &mut |_| {}).unwrap();
    assert_eq!(report.reconstruction, Some("invalidated"));
    assert_eq!(read_reco_file(&c), reco);
}

#[test]
fn a_failed_remap_after_normalize_invalidates_reconstruct() {
    let c = case("remap_reapply_stale");
    let reco = stamp_stale(&c, "record_sha256");
    approve_locks(&c);
    let (out, _) = normalize_again(&c, &rotation(-6.0, [3.0, -1.0, 0.5]), None);
    let out = out.unwrap();
    let tpl = c.root.join("tpl").join("t1.nii.gz");
    let inv_path = derivatives::norm_inverse(&c.sub, SPACE);
    let mut lines = Vec::new();
    out.remap_after_normalize(&c.sub, &c.opts, &tpl, &inv_path, &mut collect(&mut lines));
    assert!(lines.iter().any(|l| l == "dbsloc: warning: normalize: the reconstruction could not be remapped (the reconstruction was not made with the normalization in use before the change); run reconstruct again"), "{lines:?}");
    assert_eq!(read_reco_file(&c), reco);
    assert_eq!(
        approval(&c.sub.locks_dir().join("reconstruct.json")),
        Some(false)
    );
}

#[test]
fn a_template_reconstruction_from_another_normalization_is_not_moved() {
    let c = case("remap_stale");
    let t_head = [1.0, -1.0, -2.0];
    write_reco(&c, None, side_value(&lead_geometry(t_head)));
    shift_record(&c, t_head);
    save(&c.sub, &c.opts, &mut |_| {}).unwrap();
    let mut reco = read_reco_file(&c);
    reco["meta"]["normalization_refinement"]["record_sha256"] = json!("0");
    std::fs::write(
        c.sub.reconstruction_json(),
        serde_json::to_string_pretty(&reco).unwrap() + "\n",
    )
    .unwrap();
    assert!(crate::reco_remap::stale_state_warning(&c.sub, &reco, "vat").is_some());
    let mut lines = Vec::new();
    let report = revert(&c.sub, &c.opts, &mut collect(&mut lines)).unwrap();
    assert_eq!(report.reconstruction, Some("invalidated"), "{lines:?}");
    assert!(lines.iter().any(|l| l == "dbsloc: warning: refine: the reconstruction could not be remapped (the reconstruction was not made with the normalization in use before the change); run reconstruct again"), "{lines:?}");
    assert_eq!(read_reco_file(&c), reco);
}

#[test]
fn the_normalize_review_note_names_the_corrections_and_the_date() {
    let c = case("review_note");
    let mlog = derivatives::norm_method_log(&c.sub);
    assert!(review_note(&mlog).is_none());
    shift_record(&c, [1.0, -1.0, -2.0]);
    save(&c.sub, &c.opts, &mut |_| {}).unwrap();
    let note = review_note(&mlog).unwrap();
    let rec: Value =
        serde_json::from_slice(&std::fs::read(derivatives::refinement_record(&c.sub)).unwrap())
            .unwrap();
    let date: String = rec["applied"]["at"]
        .as_str()
        .unwrap()
        .chars()
        .take(10)
        .collect();
    assert_eq!(
        note,
        format!("includes 1 correction of the refinement of {date}; review them in Refine normalization")
    );
    revert(&c.sub, &c.opts, &mut |_| {}).unwrap();
    assert!(review_note(&mlog).is_none());
}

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

const ANCHOR_RAW: &str = "sub-1_ses-preop_T1w.nii.gz";

fn raw_anat(root: &Path, name: &str) -> PathBuf {
    root.join("rawdata/sub-1/ses-preop/anat").join(name)
}

fn case(tag: &str) -> Case {
    case_with(tag, ANCHOR_RAW)
}

fn case_with(tag: &str, anchor_raw: &str) -> Case {
    let root = std::env::temp_dir().join(format!("dbsloc_refine_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let g = tgrid();
    ramp(&g, &raw_anat(&root, anchor_raw));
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
fn the_correction_radius_is_accepted_from_1_to_50_mm() {
    for (r, ok) in [(0.9, false), (1.0, true), (50.0, true), (50.1, false)] {
        let rec = record(
            vec![corr(
                "point_1",
                "point",
                r,
                &sources()[..1],
                &targets()[..1],
            )],
            0.1,
        );
        assert_eq!(landmarks(&rec).is_ok(), ok, "radius {r}");
    }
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
        "refine: E_REFINE_landmarks: correction point_2: radius 60 mm outside 1–50 mm"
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

fn anchor_grid() -> Grid {
    Grid::new(
        [13, 14, 12],
        [2.5, 2.25, 2.375],
        [-14.0, -15.5, -13.0],
        IDENTITY3,
    )
    .unwrap()
}

fn export_case(tag: &str) -> Case {
    export_case_with(tag, ANCHOR_RAW)
}

fn export_case_with(tag: &str, anchor_raw: &str) -> Case {
    let mut c = case_with(tag, anchor_raw);
    ramp(&anchor_grid(), &raw_anat(&c.root, anchor_raw));
    c.opts.normalization_template = Some(c.root.join("tpl").join("t1.nii.gz"));
    c
}

fn interior_points() -> Vec<[f64; 3]> {
    let mut out = Vec::new();
    for a in [-9.3, -2.7, 4.1, 8.6] {
        for b in [-8.1, 0.9, 6.3] {
            for z in [-7.7, 1.3, 7.9] {
                out.push([a, b, z]);
            }
        }
    }
    out
}

fn markup_file(path: &Path, points: &[(&str, &str, bool, [f64; 3])]) {
    let control: Vec<Value> = points
        .iter()
        .map(|(label, desc, sel, ras)| {
            json!({
                "label": label,
                "description": desc,
                "selected": sel,
                "position": fastwarp_reg::ras_to_lps(*ras),
            })
        })
        .collect();
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(
        path,
        json!({"markups": [{"type": "Fiducial", "coordinateSystem": "LPS", "controlPoints": control}]})
            .to_string(),
    )
    .unwrap();
}

#[test]
fn the_export_writes_a_dense_pair_that_reproduces_the_refined_composites() {
    let c = export_case("export_refined");
    shift_record(&c, [1.0, -1.0, -2.0]);
    save(&c.sub, &c.opts, &mut |_| {}).unwrap();
    let before_export = crate::stage_impl::approved_outputs_match(&c.sub, &c.opts);
    let mut lines = Vec::new();
    let report =
        crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut collect(&mut lines)).unwrap();
    assert!(report.refined);
    assert_eq!(report.corrections, 1);
    assert!(
        lines
            .iter()
            .any(|l| l.starts_with("dbsloc: note: refine: wrote the Lead-DBS warp pair")),
        "{lines:?}"
    );
    assert!(report
        .forward
        .to_string_lossy()
        .ends_with("sub-1_from-anchorNative_to-TESTSPACE_desc-ants.nii.gz"));
    assert!(report
        .inverse
        .to_string_lossy()
        .ends_with("sub-1_from-TESTSPACE_to-anchorNative_desc-ants.nii.gz"));
    let forward = read_chain(&derivatives::norm_forward(&c.sub, SPACE)).unwrap();
    let inverse = read_chain(&derivatives::norm_inverse(&c.sub, SPACE)).unwrap();
    let dense_fwd =
        fastwarp_reg::transform::field_nifti::read_field_nifti(&report.forward).unwrap();
    let dense_inv =
        fastwarp_reg::transform::field_nifti::read_field_nifti(&report.inverse).unwrap();
    assert_eq!(dense_fwd.grid(), &tgrid());
    assert_eq!(dense_inv.grid(), &anchor_grid());
    assert_ne!(anchor_grid(), tgrid());
    let ga = anchor_grid();
    for (i, j, k) in [(0, 0, 0), (5, 9, 2), (12, 13, 11)] {
        let x = ga.index_to_point([i as f64, j as f64, k as f64]);
        let v = dense_inv.get(i, j, k).unwrap();
        assert!(dist([x[0] + v[0], x[1] + v[1], x[2] + v[2]], inverse.apply(x)) < 1e-4);
    }
    for (i, j, k) in [(0, 0, 0), (7, 3, 11), (15, 15, 15)] {
        let x = tgrid().index_to_point([i as f64, j as f64, k as f64]);
        let u = dense_fwd.get(i, j, k).unwrap();
        let want = forward.apply(x);
        assert!(dist([x[0] + u[0], x[1] + u[1], x[2] + u[2]], want) < 1e-4);
    }
    let mut worst = 0.0f64;
    for p in interior_points() {
        let u = dense_fwd.displacement_at(p).unwrap();
        worst = worst.max(dist(
            [p[0] + u[0], p[1] + u[1], p[2] + u[2]],
            forward.apply(p),
        ));
        let v = dense_inv.displacement_at(p).unwrap();
        worst = worst.max(dist(
            [p[0] + v[0], p[1] + v[1], p[2] + v[2]],
            inverse.apply(p),
        ));
    }
    assert!(
        worst < 0.05,
        "dense pair differs from the composites by {worst} mm"
    );
    let chain = read_transform_file(&report.forward).unwrap();
    for p in interior_points() {
        assert!(dist(chain.apply(p), forward.apply(p)) < 0.05);
    }

    let log: Value =
        serde_json::from_slice(&std::fs::read(derivatives::norm_method_log(&c.sub)).unwrap())
            .unwrap();
    assert_eq!(log["method"], "ANTs (Avants 2008)");
    assert_eq!(log["dbsloc_method"], "ants_syn");
    assert_eq!(log["approval"], 0);
    assert!(log.get("refinement").is_some());
    assert_eq!(
        crate::norm_export::recorded_norm_method(&log),
        Some("ants_syn")
    );
    assert_eq!(
        crate::stage_impl::approved_outputs_match(&c.sub, &c.opts),
        before_export
    );

    let rec: Value =
        serde_json::from_slice(&std::fs::read(derivatives::refinement_record(&c.sub)).unwrap())
            .unwrap();
    let ex = &rec["exported"];
    assert_eq!(ex["forward_sha256"], rec["applied"]["forward_sha256"]);
    assert_eq!(ex["refined"], true);
    assert_eq!(ex["method"], "ANTs (Avants 2008)");
    assert_eq!(
        ex["pair_residual_mm"],
        crate::norm_export::pair_residual(&dense_fwd, &dense_inv)
    );
    let g = tgrid();
    let (mut chain_max, mut pair_max) = (0.0f64, 0.0f64);
    for idx in 0..ga.num_voxels() {
        let [i, j, k] = ga.ijk(idx);
        let x = ga.index_to_point([i as f64, j as f64, k as f64]);
        let y = inverse.apply(x);
        let c = g.point_to_index(y);
        if c.iter().all(|v| (2.0..=13.0).contains(v)) {
            chain_max = chain_max.max(dist(forward.apply(y), x));
            let v = dense_inv.get(i, j, k).unwrap();
            let yd = [x[0] + v[0], x[1] + v[1], x[2] + v[2]];
            let u = dense_fwd.displacement_at(yd).unwrap();
            pair_max = pair_max.max(dist([yd[0] + u[0], yd[1] + u[1], yd[2] + u[2]], x));
        }
    }
    assert!(
        pair_max < chain_max + 0.02,
        "pair {pair_max} mm, composites {chain_max} mm"
    );
    assert!(ex["pair_residual_mm"]["voxels"].as_u64().unwrap() > 0);

    let wd = derivatives::warpdrive_dir(&c.sub);
    let source: Value =
        serde_json::from_slice(&std::fs::read(wd.join("source.json")).unwrap()).unwrap();
    let target: Value =
        serde_json::from_slice(&std::fs::read(wd.join("target.json")).unwrap()).unwrap();
    assert_eq!(source, target);
    let cp = &target["markups"][0]["controlPoints"][0];
    assert_eq!(target["markups"][0]["coordinateSystem"], "LPS");
    assert_eq!(cp["label"], "p");
    assert_eq!(cp["description"], "15.0");
    assert_eq!(cp["selected"], true);
    let t = [1.0, -1.0, -2.0];
    assert_eq!(cp["position"], json!(fastwarp_reg::ras_to_lps(t)));
    let info: Value =
        serde_json::from_slice(&std::fs::read(wd.join("info.json")).unwrap()).unwrap();
    assert_eq!(info["inverseApplied"], false);
    assert_eq!(
        info["atlasNames"][0],
        crate::atlas_catalog::DEFAULT_ATLAS_NAME
    );

    std::fs::remove_file(derivatives::refinement_record(&c.sub)).unwrap();
    let mut lines = Vec::new();
    let r = save(&c.sub, &c.opts, &mut collect(&mut lines)).unwrap();
    assert_eq!(r.action, "none");
    assert!(
        lines
            .iter()
            .any(|l| l.contains("was hardened into Lead-DBS's warp files")),
        "{lines:?}"
    );
}

#[test]
fn a_save_after_an_export_says_the_lead_dbs_files_are_out_of_date() {
    let c = export_case("export_stale");
    shift_record(&c, [1.0, -1.0, -2.0]);
    save(&c.sub, &c.opts, &mut |_| {}).unwrap();
    crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap();
    let mut lines = Vec::new();
    revert(&c.sub, &c.opts, &mut collect(&mut lines)).unwrap();
    assert!(
        lines
            .iter()
            .any(|l| l.contains("no longer match the normalization")),
        "{lines:?}"
    );
    let rec = read_record(&derivatives::refinement_record(&c.sub))
        .unwrap()
        .unwrap();
    let auto_sha =
        crate::sha256::file_sha256_hex(&derivatives::norm_forward(&c.sub, SPACE)).unwrap();
    assert_ne!(rec.exported.unwrap()["forward_sha256"], json!(auto_sha));
    let wd = derivatives::warpdrive_dir(&c.sub);
    let again = crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap();
    assert!(!again.refined);
    assert_eq!(again.removed.len(), 3);
    for n in ["source.json", "target.json", "info.json"] {
        assert!(!wd.join(n).exists(), "{n}");
    }
}

#[test]
fn the_export_without_a_refinement_writes_the_automatic_pair_only() {
    let c = export_case("export_auto");
    let report = crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap();
    assert!(!report.refined);
    assert!(report.warpdrive_files.is_empty());
    assert!(!derivatives::warpdrive_dir(&c.sub)
        .join("source.json")
        .exists());
    assert!(!derivatives::refinement_record(&c.sub).exists());
    let forward = read_chain(&derivatives::norm_forward(&c.sub, SPACE)).unwrap();
    let dense = fastwarp_reg::transform::field_nifti::read_field_nifti(&report.forward).unwrap();
    for p in interior_points() {
        let u = dense.displacement_at(p).unwrap();
        assert!(dist([p[0] + u[0], p[1] + u[1], p[2] + u[2]], forward.apply(p)) < 1e-3);
    }
}

#[test]
fn a_lead_dbs_refinement_is_imported_and_fitted_on_this_normalization() {
    let c = export_case("import");
    let wd = derivatives::warpdrive_dir(&c.sub);
    let (s, t) = (sources(), targets());
    markup_file(
        &wd.join("source.json"),
        &[
            ("a", "12.0", true, s[0]),
            ("a", "12.0", true, s[1]),
            ("b", "x", false, s[2]),
        ],
    );
    markup_file(
        &wd.join("target.json"),
        &[
            ("a", "12.0", true, t[0]),
            ("a", "12.0", true, t[1]),
            ("b", "x", false, t[2]),
        ],
    );
    std::fs::write(
        wd.join("info.json"),
        r#"{"atlasNames": [], "inverseApplied": false}"#,
    )
    .unwrap();
    let mut lines = Vec::new();
    let report = save(&c.sub, &c.opts, &mut collect(&mut lines)).unwrap();
    assert_eq!(report.action, "applied");
    assert!(
        lines.iter().any(|l| l.starts_with(
            "dbsloc: note: refine: imported 2 corrections (3 landmark pairs, template frame)"
        )),
        "{lines:?}"
    );
    let rec = read_record(&derivatives::refinement_record(&c.sub))
        .unwrap()
        .unwrap();
    assert_eq!(rec.state, Some(RefineState::Applied));
    assert_eq!(rec.corrections.len(), 2);
    let a = &rec.corrections[0];
    assert_eq!(
        (a.name.as_str(), a.kind.as_str(), a.radius_mm, a.include),
        ("a", "imported", 12.0, true)
    );
    assert_eq!(a.source.len(), 2);
    assert!(dist(a.source[1], s[1]) < 1e-9 && dist(a.target[1], t[1]) < 1e-9);
    let b = &rec.corrections[1];
    assert_eq!((b.radius_mm, b.include), (15.0, false));
    let from = rec.imported_from.unwrap();
    assert_eq!(
        from["source_sha256"],
        json!(crate::sha256::file_sha256_hex(&wd.join("source.json")).unwrap())
    );
    assert_eq!(
        approval(&c.sub.locks_dir().join("refine.json")),
        Some(false)
    );
    crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap();
}

#[test]
fn the_export_keeps_lead_dbs_corrections_that_are_not_in_the_record() {
    let c = export_case("export_guard");
    shift_record(&c, [1.0, -1.0, -2.0]);
    save(&c.sub, &c.opts, &mut |_| {}).unwrap();
    let wd = derivatives::warpdrive_dir(&c.sub);
    let (s, t) = (sources(), targets());
    markup_file(&wd.join("source.json"), &[("a", "12.0", true, s[0])]);
    markup_file(&wd.join("target.json"), &[("a", "12.0", true, t[0])]);
    let before = std::fs::read(wd.join("source.json")).unwrap();
    let err = crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap_err();
    assert!(err.to_string().contains("E_REFINE_export"), "{err}");
    assert_eq!(std::fs::read(wd.join("source.json")).unwrap(), before);
    assert!(!derivatives::norm_forward_leaddbs(&c.sub, SPACE).exists());
}

#[test]
fn unequal_lead_dbs_point_lists_are_refused() {
    let c = export_case("import_unequal");
    let wd = derivatives::warpdrive_dir(&c.sub);
    let (s, t) = (sources(), targets());
    markup_file(&wd.join("source.json"), &[("a", "12.0", true, s[0])]);
    markup_file(
        &wd.join("target.json"),
        &[("a", "12.0", true, t[0]), ("a", "12.0", true, t[1])],
    );
    let err = save(&c.sub, &c.opts, &mut |_| {}).unwrap_err();
    assert!(err.to_string().contains("E_REFINE_import"), "{err}");
    assert!(!derivatives::refinement_record(&c.sub).exists());
    markup_file(
        &wd.join("source.json"),
        &[("a", "12.0", true, s[0]), ("b", "12.0", true, s[1])],
    );
    let err = save(&c.sub, &c.opts, &mut |_| {}).unwrap_err();
    assert!(
        err.to_string().contains("labelled \"a\", but \"b\""),
        "{err}"
    );
    markup_file(
        &wd.join("source.json"),
        &[("a", "12.0", true, s[0]), ("a", "12.0", true, s[1])],
    );
}

#[test]
fn merged_lead_dbs_landmarks_are_not_imported_but_fixed_points_are() {
    let c = export_case("import_merged");
    let wd = derivatives::warpdrive_dir(&c.sub);
    let (s, t) = (sources(), targets());
    markup_file(
        &wd.join("source.json"),
        &[
            ("a", "12.0", true, s[0]),
            ("old", "10.0", true, t[1]),
            ("fixed point_1", "15.0", true, t[2]),
        ],
    );
    markup_file(
        &wd.join("target.json"),
        &[
            ("a", "12.0", true, t[0]),
            ("old", "10.0", true, t[1]),
            ("fixed point_1", "15.0", true, t[2]),
        ],
    );
    let mut lines = Vec::new();
    save(&c.sub, &c.opts, &mut collect(&mut lines)).unwrap();
    assert!(lines.iter().any(|l| l == "dbsloc: warning: refine: the corrections old of the Lead-DBS session were already merged into Lead-DBS's warp files and are not imported; redo them in Refine normalization"), "{lines:?}");
    let rec = read_record(&derivatives::refinement_record(&c.sub))
        .unwrap()
        .unwrap();
    let names: Vec<&str> = rec.corrections.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["a", "fixed point_1"]);
    assert_eq!(rec.imported_from.unwrap()["merged_labels"], json!(["old"]));
}

#[test]
fn the_export_labels_a_lead_dbs_log_without_claiming_it() {
    let c = export_case("export_leadlog");
    let log_path = derivatives::norm_method_log(&c.sub);
    let mut log: Value = serde_json::from_slice(&std::fs::read(&log_path).unwrap()).unwrap();
    log["method"] = json!("ANTs (Avants 2008)");
    log["approval"] = json!(1);
    std::fs::write(&log_path, log.to_string()).unwrap();
    let before = crate::stage_impl::approved_outputs_match(&c.sub, &c.opts);
    assert!(before.is_err());
    let mut lines = Vec::new();
    let report =
        crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut collect(&mut lines)).unwrap();
    assert!(report.approved);
    assert!(
        lines.iter().any(|l| l.contains("Overwrite approved")),
        "{lines:?}"
    );
    let after: Value = serde_json::from_slice(&std::fs::read(&log_path).unwrap()).unwrap();
    assert!(after.get("dbsloc_method").is_none(), "{after}");
    assert_eq!(after["approval"], 1);
    assert_eq!(
        crate::stage_impl::approved_outputs_match(&c.sub, &c.opts),
        before
    );
}

#[test]
fn the_export_leaves_lead_dbs_warp_files_it_did_not_write() {
    let c = export_case("export_foreign");
    let fwd = derivatives::norm_forward_leaddbs(&c.sub, SPACE);
    std::fs::create_dir_all(fwd.parent().unwrap()).unwrap();
    std::fs::write(&fwd, b"lead-dbs warp").unwrap();
    let log_before = std::fs::read(derivatives::norm_method_log(&c.sub)).unwrap();
    let err = crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap_err();
    assert!(err.to_string().contains("E_REFINE_export"), "{err}");
    assert_eq!(std::fs::read(&fwd).unwrap(), b"lead-dbs warp");
    assert!(!derivatives::norm_inverse_leaddbs(&c.sub, SPACE).exists());
    assert_eq!(
        std::fs::read(derivatives::norm_method_log(&c.sub)).unwrap(),
        log_before
    );
    std::fs::remove_file(&fwd).unwrap();
    crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap();
    let log: Value = serde_json::from_slice(
        &std::fs::read(derivatives::norm_leaddbs_export_log(&c.sub)).unwrap(),
    )
    .unwrap();
    assert_eq!(
        log["forward_sha256"],
        json!(crate::norm_refine::file_sha(&fwd).unwrap())
    );
    crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap();
    let inv = derivatives::norm_inverse_leaddbs(&c.sub, SPACE);
    std::fs::write(&inv, b"renormalized by lead-dbs").unwrap();
    let err = crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap_err();
    assert!(err.to_string().contains("normalized again"), "{err}");
    assert_eq!(std::fs::read(&inv).unwrap(), b"renormalized by lead-dbs");
}

#[test]
fn a_new_normalization_does_not_block_the_next_export_of_its_own_files() {
    let c = export_case("export_renorm");
    let record = derivatives::refinement_record(&c.sub);
    let _ = std::fs::remove_file(&record);
    let log_path = derivatives::norm_method_log(&c.sub);
    let fresh = std::fs::read(&log_path).unwrap();
    crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap();
    std::fs::write(&log_path, &fresh).unwrap();
    let inv = derivatives::norm_inverse_leaddbs(&c.sub, SPACE);
    let fwd = derivatives::norm_forward_leaddbs(&c.sub, SPACE);
    crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap();
    let fwd_bytes = std::fs::read(&fwd).unwrap();
    std::fs::copy(&fwd, &inv).unwrap();
    let err = crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap_err();
    assert!(err.to_string().contains("normalized again"), "{err}");
    assert_eq!(std::fs::read(&inv).unwrap(), fwd_bytes);
}

#[test]
fn an_approval_written_as_a_float_stays_approved() {
    let c = export_case("export_approval_float");
    let log_path = derivatives::norm_method_log(&c.sub);
    let mut log: Value = serde_json::from_slice(&std::fs::read(&log_path).unwrap()).unwrap();
    log["approval"] = json!(1.0);
    std::fs::write(&log_path, log.to_string()).unwrap();
    let report = crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap();
    assert!(report.approved);
    let after: Value = serde_json::from_slice(&std::fs::read(&log_path).unwrap()).unwrap();
    assert_eq!(after["approval"], 1);
}

#[test]
fn the_export_refuses_refined_composites_without_an_applied_record() {
    let c = export_case("export_norecord");
    shift_record(&c, [1.0, -1.0, -2.0]);
    save(&c.sub, &c.opts, &mut |_| {}).unwrap();
    std::fs::remove_file(derivatives::refinement_record(&c.sub)).unwrap();
    let err = crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap_err();
    assert!(err.to_string().contains("E_REFINE_export"), "{err}");
    assert!(!derivatives::norm_forward_leaddbs(&c.sub, SPACE).exists());
}

fn anat_export_case(tag: &str) -> Case {
    let mut c = export_case_with(tag, "sub-1_ses-preop_acq-iso_T1w.nii.gz");
    ramp(
        &anchor_grid(),
        &raw_anat(&c.root, "sub-1_ses-preop_acq-ax_T2w.nii.gz"),
    );
    c.sub = resolve_subject_with(&c.root, "1", false).unwrap();
    ramp(&anchor_grid(), &derivatives::precoreg_image(&c.sub));
    ramp_scaled(&anchor_grid(), &derivatives::coreg_t2_image(&c.sub), 2.0);
    c.sub = resolve_subject_with(&c.root, "1", false).unwrap();
    set_channels(&c, &["T1w", "T2w"]);
    c
}

fn set_channels(c: &Case, channels: &[&str]) {
    let log_path = derivatives::norm_method_log(&c.sub);
    let mut log: Value = serde_json::from_slice(&std::fs::read(&log_path).unwrap()).unwrap();
    log["channels"] = json!(channels);
    std::fs::write(&log_path, log.to_string()).unwrap();
}

fn ramp_scaled(g: &Grid, path: &Path, scale: f32) {
    let data: Vec<f32> = (0..g.num_voxels())
        .map(|i| {
            let [a, b, c] = g.ijk(i);
            scale * (a + 2 * b + 3 * c) as f32
        })
        .collect();
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    Volume::from_vec(*g, data)
        .unwrap()
        .save_nifti(path)
        .unwrap();
}

fn gunzip(path: &Path) -> Vec<u8> {
    let mut out = Vec::new();
    std::io::Read::read_to_end(
        &mut flate2::read::MultiGzDecoder::new(std::fs::File::open(path).unwrap()),
        &mut out,
    )
    .unwrap();
    out
}

#[test]
fn the_export_copies_the_preop_images_under_lead_dbs_names() {
    let c = anat_export_case("export_anat");
    let mut lines = Vec::new();
    let report =
        crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut collect(&mut lines)).unwrap();
    let t1 = c
        .sub
        .coreg_dir
        .join("sub-1_ses-preop_space-anchorNative_desc-preproc_acq-iso_T1w.nii");
    let t2 = c
        .sub
        .coreg_dir
        .join("sub-1_ses-preop_space-anchorNative_desc-preproc_acq-ax_T2w.nii");
    assert_eq!(report.leaddbs_images, vec![t1.clone(), t2.clone()]);
    assert!(
        lines.iter().any(|l| l
            .starts_with("dbsloc: note: refine: wrote the pre-op images Lead-DBS hands WarpDrive")),
        "{lines:?}"
    );
    for (copy, source) in [
        (&t1, derivatives::precoreg_image(&c.sub)),
        (&t2, derivatives::coreg_t2_image(&c.sub)),
    ] {
        let bytes = std::fs::read(copy).unwrap();
        assert_eq!(&bytes[..4], &348i32.to_le_bytes());
        assert_eq!(bytes, gunzip(&source));
        let a = fastwarp_reg::nifti_io::read_grid(copy).unwrap();
        let b = fastwarp_reg::nifti_io::read_grid(&source).unwrap();
        assert_eq!(a.size(), b.size());
        assert_eq!(
            a.index_to_point([1.0, 2.0, 3.0]),
            b.index_to_point([1.0, 2.0, 3.0])
        );
        let inv = fastwarp_reg::transform::field_nifti::read_field_nifti(&report.inverse).unwrap();
        let warp = *inv.grid();
        assert_eq!(a.size(), warp.size());
        for p in [[0.0, 0.0, 0.0], [4.0, 5.0, 6.0]] {
            let (x, y) = (a.index_to_point(p), warp.index_to_point(p));
            assert!(dist(x, y) < 1e-6, "{x:?} {y:?}");
        }
    }
    let log: Value = serde_json::from_slice(
        &std::fs::read(derivatives::norm_leaddbs_export_log(&c.sub)).unwrap(),
    )
    .unwrap();
    for p in [&t1, &t2] {
        let name = p.file_name().unwrap().to_string_lossy().into_owned();
        assert_eq!(
            log["anat_sha256"][&name],
            json!(crate::norm_refine::file_sha(p).unwrap())
        );
    }
}

#[test]
fn the_export_replaces_its_own_copies_but_not_foreign_ones() {
    let c = anat_export_case("export_anat_overwrite");
    crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap();
    let t2 = c
        .sub
        .coreg_dir
        .join("sub-1_ses-preop_space-anchorNative_desc-preproc_acq-ax_T2w.nii");
    ramp_scaled(&anchor_grid(), &derivatives::coreg_t2_image(&c.sub), 3.0);
    crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap();
    assert_eq!(
        std::fs::read(&t2).unwrap(),
        gunzip(&derivatives::coreg_t2_image(&c.sub))
    );
    std::fs::write(&t2, b"coregistered by lead-dbs").unwrap();
    let fwd = derivatives::norm_forward_leaddbs(&c.sub, SPACE);
    let fwd_before = std::fs::read(&fwd).unwrap();
    let err = crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap_err();
    assert!(err.to_string().contains("E_REFINE_export"), "{err}");
    assert!(err.to_string().contains("coregistered again"), "{err}");
    assert_eq!(std::fs::read(&t2).unwrap(), b"coregistered by lead-dbs");
    assert_eq!(std::fs::read(&fwd).unwrap(), fwd_before);
}

#[test]
fn the_export_stops_when_the_coregistered_t2w_is_missing() {
    let c = anat_export_case("export_anat_missing");
    std::fs::remove_file(derivatives::coreg_t2_image(&c.sub)).unwrap();
    let err = crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap_err();
    assert!(err.to_string().contains("E_REFINE_export"), "{err}");
    assert!(err.to_string().contains("coregistered T2w image"), "{err}");
    assert!(err.to_string().contains("run normalize again"), "{err}");
    assert!(!c
        .sub
        .coreg_dir
        .join("sub-1_ses-preop_space-anchorNative_desc-preproc_acq-iso_T1w.nii")
        .exists());
    assert!(!derivatives::norm_forward_leaddbs(&c.sub, SPACE).exists());
}

#[test]
fn a_t1_only_normalization_exports_with_a_warning_for_the_t2w() {
    let c = anat_export_case("export_anat_t1only");
    std::fs::remove_file(derivatives::coreg_t2_image(&c.sub)).unwrap();
    set_channels(&c, &["T1w"]);
    ramp(
        &anchor_grid(),
        &raw_anat(&c.root, "sub-1_ses-preop_acq-iso_PDw.nii.gz"),
    );
    let sub = resolve_subject_with(&c.root, "1", false).unwrap();
    let mut lines = Vec::new();
    let report =
        crate::norm_export::export_leaddbs(&sub, &c.opts, &mut collect(&mut lines)).unwrap();
    assert_eq!(
        report.leaddbs_images,
        vec![sub
            .coreg_dir
            .join("sub-1_ses-preop_space-anchorNative_desc-preproc_acq-iso_T1w.nii")]
    );
    for name in [
        "sub-1_ses-preop_space-anchorNative_desc-preproc_acq-ax_T2w.nii",
        "sub-1_ses-preop_space-anchorNative_desc-preproc_acq-iso_PDw.nii",
    ] {
        assert!(
            lines.iter().any(|l| l
                .starts_with("dbsloc: warning: refine: Lead-DBS also hands WarpDrive")
                && l.contains(name)),
            "{name}: {lines:?}"
        );
    }
    assert!(
        lines
            .iter()
            .any(|l| l.contains("acq-ax_T2w.nii") && l.contains("did not use the T2w")),
        "{lines:?}"
    );
    assert!(
        lines
            .iter()
            .any(|l| l.contains("acq-iso_PDw.nii") && l.contains("does not coregister")),
        "{lines:?}"
    );
}

#[test]
fn the_first_export_leaves_a_coregistered_scan_lead_dbs_wrote() {
    let c = anat_export_case("export_anat_foreign");
    let t1 = c
        .sub
        .coreg_dir
        .join("sub-1_ses-preop_space-anchorNative_desc-preproc_acq-iso_T1w.nii");
    std::fs::write(&t1, b"lead-dbs coregistration").unwrap();
    let err = crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap_err();
    assert!(err.to_string().contains("coregistered again"), "{err}");
    assert_eq!(std::fs::read(&t1).unwrap(), b"lead-dbs coregistration");
    assert!(!derivatives::norm_forward_leaddbs(&c.sub, SPACE).exists());
    assert!(!derivatives::norm_leaddbs_export_log(&c.sub).exists());
}

#[test]
fn an_uncompressed_source_is_copied_byte_for_byte() {
    let c = case("export_anat_plain");
    let src = c.root.join("plain.nii");
    ramp(&anchor_grid(), &src);
    assert_eq!(&std::fs::read(&src).unwrap()[..4], &348i32.to_le_bytes());
    let dest = c.root.join("copy.nii");
    let sha = crate::norm_export::write_nii_copy(&src, &dest).unwrap();
    assert_eq!(std::fs::read(&dest).unwrap(), std::fs::read(&src).unwrap());
    assert_eq!(sha, crate::norm_refine::file_sha(&dest).unwrap());
}

#[test]
fn a_copy_the_export_no_longer_writes_is_removed_and_does_not_block_a_later_export() {
    let c = anat_export_case("export_anat_stale");
    let t2 = c
        .sub
        .coreg_dir
        .join("sub-1_ses-preop_space-anchorNative_desc-preproc_acq-ax_T2w.nii");
    crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap();
    assert!(t2.is_file());
    std::fs::remove_file(derivatives::coreg_t2_image(&c.sub)).unwrap();
    set_channels(&c, &["T1w"]);
    let mut lines = Vec::new();
    let t1_only =
        crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut collect(&mut lines)).unwrap();
    assert!(!t2.exists());
    assert!(t1_only.removed.contains(&t2), "{:?}", t1_only.removed);
    assert!(
        lines
            .iter()
            .any(|l| l.contains("removed the copies of an earlier export")),
        "{lines:?}"
    );
    ramp_scaled(&anchor_grid(), &derivatives::coreg_t2_image(&c.sub), 5.0);
    set_channels(&c, &["T1w", "T2w"]);
    let again = crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap();
    assert!(again.leaddbs_images.contains(&t2));
    assert_eq!(
        std::fs::read(&t2).unwrap(),
        gunzip(&derivatives::coreg_t2_image(&c.sub))
    );
}

#[test]
fn a_changed_copy_left_by_an_earlier_export_is_not_removed() {
    let c = anat_export_case("export_anat_stale_foreign");
    let t2 = c
        .sub
        .coreg_dir
        .join("sub-1_ses-preop_space-anchorNative_desc-preproc_acq-ax_T2w.nii");
    crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap();
    std::fs::write(&t2, b"coregistered by lead-dbs").unwrap();
    std::fs::remove_file(derivatives::coreg_t2_image(&c.sub)).unwrap();
    set_channels(&c, &["T1w"]);
    let report = crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap();
    assert!(report.removed.is_empty());
    assert_eq!(std::fs::read(&t2).unwrap(), b"coregistered by lead-dbs");
}

#[test]
fn a_failed_copy_commit_leaves_the_earlier_export_in_place() {
    let c = anat_export_case("export_anat_commit_fail");
    crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap();
    let export_log = derivatives::norm_leaddbs_export_log(&c.sub);
    let fwd = derivatives::norm_forward_leaddbs(&c.sub, SPACE);
    let t2 = c
        .sub
        .coreg_dir
        .join("sub-1_ses-preop_space-anchorNative_desc-preproc_acq-ax_T2w.nii");
    let (log_before, fwd_before, t2_before) = (
        std::fs::read(&export_log).unwrap(),
        std::fs::read(&fwd).unwrap(),
        std::fs::read(&t2).unwrap(),
    );
    let t1 = c
        .sub
        .coreg_dir
        .join("sub-1_ses-preop_space-anchorNative_desc-preproc_acq-iso_T1w.nii");
    std::fs::remove_file(&t1).unwrap();
    std::fs::create_dir_all(t1.join("held")).unwrap();
    ramp_scaled(&anchor_grid(), &derivatives::coreg_t2_image(&c.sub), 7.0);
    let err = crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap_err();
    assert!(err.to_string().contains("cannot replace"), "{err}");
    assert_eq!(std::fs::read(&export_log).unwrap(), log_before);
    assert_eq!(std::fs::read(&fwd).unwrap(), fwd_before);
    assert_eq!(std::fs::read(&t2).unwrap(), t2_before);
    std::fs::remove_dir_all(&t1).unwrap();
    crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap();
    assert_eq!(
        std::fs::read(&t2).unwrap(),
        gunzip(&derivatives::coreg_t2_image(&c.sub))
    );
}

#[test]
fn a_failed_warp_commit_after_the_copies_recovers_on_the_next_export() {
    let c = anat_export_case("export_anat_warp_fail");
    crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap();
    let export_log = derivatives::norm_leaddbs_export_log(&c.sub);
    let log_before = std::fs::read(&export_log).unwrap();
    let fwd = derivatives::norm_forward_leaddbs(&c.sub, SPACE);
    std::fs::remove_file(&fwd).unwrap();
    std::fs::create_dir_all(fwd.join("held")).unwrap();
    ramp_scaled(&anchor_grid(), &derivatives::coreg_t2_image(&c.sub), 9.0);
    let err = crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap_err();
    assert!(err.to_string().contains("cannot replace"), "{err}");
    let t2 = c
        .sub
        .coreg_dir
        .join("sub-1_ses-preop_space-anchorNative_desc-preproc_acq-ax_T2w.nii");
    assert_eq!(
        std::fs::read(&t2).unwrap(),
        gunzip(&derivatives::coreg_t2_image(&c.sub))
    );
    assert_eq!(std::fs::read(&export_log).unwrap(), log_before);
    std::fs::remove_dir_all(&fwd).unwrap();
    let report = crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap();
    assert!(report.leaddbs_images.contains(&t2));
    assert!(fwd.is_file());
    let log: Value = serde_json::from_slice(&std::fs::read(&export_log).unwrap()).unwrap();
    assert_eq!(
        log["anat_sha256"][t2.file_name().unwrap().to_string_lossy().as_ref()],
        json!(crate::norm_refine::file_sha(&t2).unwrap())
    );
}

#[test]
fn a_copy_equal_to_what_the_export_writes_is_not_foreign() {
    let c = anat_export_case("export_anat_same");
    let t1 = c
        .sub
        .coreg_dir
        .join("sub-1_ses-preop_space-anchorNative_desc-preproc_acq-iso_T1w.nii");
    std::fs::write(&t1, gunzip(&derivatives::precoreg_image(&c.sub))).unwrap();
    crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap();
}

#[test]
fn a_raw_name_without_acq_gets_no_lead_dbs_copy() {
    let c = export_case("export_anat_noacq");
    let mut lines = Vec::new();
    let report =
        crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut collect(&mut lines)).unwrap();
    assert!(report.leaddbs_images.is_empty());
    assert!(
        lines.iter().any(|l| l.contains("has no acq entity")),
        "{lines:?}"
    );
}

fn native_record(corrections: Vec<Correction>) -> Record {
    let mut rec = record(corrections, 0.0);
    rec.frame = Frame::Native;
    rec
}

fn write_box_mask(c: &Case, half: f64) -> PathBuf {
    let g = tgrid();
    let data: Vec<f32> = (0..g.num_voxels())
        .map(|i| {
            let [a, b, k] = g.ijk(i);
            let p = g.index_to_point([a as f64, b as f64, k as f64]);
            f32::from(u8::from(p.iter().all(|v| v.abs() < half)))
        })
        .collect();
    let path = c.root.join("tpl").join(crate::ct_recon::BRAIN_MASK_NAME);
    Volume::from_vec(g, data)
        .unwrap()
        .save_nifti(&path)
        .unwrap();
    path
}

#[test]
fn native_frame_landmarks_hit_their_targets_in_native_space_and_the_chain_stays_consistent() {
    let c = export_case("native_fit");
    let mask = write_box_mask(&c, 10.0);
    let fwd_path = derivatives::norm_forward(&c.sub, SPACE);
    let inv_path = derivatives::norm_inverse(&c.sub, SPACE);
    let auto_fwd = read_chain(&fwd_path).unwrap();
    let auto_inv = read_chain(&inv_path).unwrap();
    let before = (
        std::fs::read(&fwd_path).unwrap(),
        std::fs::read(&inv_path).unwrap(),
    );
    let sg = stored_grid(&anchor_grid()).unwrap();
    let node = |i: f64, j: f64, k: f64| lps_to_ras(sg.index_to_point([i, j, k]));
    let offsets: Vec<([f64; 3], [f64; 3])> = sources().into_iter().zip(targets()).collect();
    let targets = vec![
        node(6.0, 7.0, 7.0),
        node(3.0, 9.0, 5.0),
        node(9.0, 8.0, 6.0),
    ];
    let sources: Vec<[f64; 3]> = targets
        .iter()
        .zip(offsets.iter())
        .map(|(t, (s0, t0))| [0, 1, 2].map(|a| t[a] + s0[a] - t0[a]))
        .collect();
    write_record(
        &c.sub,
        &native_record(vec![
            corr("point_1", "point", 15.0, &sources[..1], &targets[..1]),
            corr("drawing_1", "draw", 15.0, &sources[1..], &targets[1..]),
        ]),
    );
    let mut lines = Vec::new();
    let report = save(&c.sub, &c.opts, &mut collect(&mut lines)).unwrap();
    assert_eq!(report.landmarks, 3);
    let fwd = read_chain(&fwd_path).unwrap();
    let inv = read_chain(&inv_path).unwrap();
    assert_eq!((fwd.len(), inv.len()), (3, 3));
    assert!(matches!(
        fwd.queue()[0],
        TransformElem::DisplacementField(_)
    ));
    assert!(matches!(fwd.queue()[1], TransformElem::Affine(_)));
    assert!(matches!(inv.queue()[1], TransformElem::Affine(_)));
    assert!(matches!(
        inv.queue()[2],
        TransformElem::DisplacementField(_)
    ));
    for (s, t) in sources.iter().zip(&targets) {
        let want = auto_inv.apply(ras_to_lps(*s));
        let got = inv.apply(ras_to_lps(*t));
        assert!(dist(got, want) < 1e-4, "{t:?}: {got:?} vs {want:?}");
        let back = fwd.apply(want);
        assert!(dist(back, ras_to_lps(*t)) < 0.1, "{t:?}: {back:?}");
    }
    for p in interior_points() {
        let y = ras_to_lps(p);
        let round = inv.apply(fwd.apply(y));
        assert!(dist(round, y) < 0.1, "{p:?}: {round:?}");
        let round = fwd.apply(inv.apply(y));
        assert!(dist(round, y) < 0.1, "{p:?}: {round:?}");
    }
    let far = [60.0, 60.0, 60.0];
    assert!(dist(inv.apply(far), auto_inv.apply(far)) < 1e-9);
    assert!(dist(fwd.apply(far), auto_fwd.apply(far)) < 1e-9);
    let saved: Value =
        serde_json::from_slice(&std::fs::read(derivatives::refinement_record(&c.sub)).unwrap())
            .unwrap();
    assert_eq!(saved["frame"], "native");
    assert_eq!(saved["applied"]["stored_grid"]["frame"], "native");
    assert_eq!(saved["applied"]["stored_grid"]["dims"], json!(sg.size()));
    assert_eq!(
        saved["applied"]["stored_grid"]["voxel_mm"],
        json!(sg.spacing()[0])
    );
    assert!(saved["applied"]["jacobian"]["mask"]
        .as_str()
        .unwrap()
        .ends_with(mask.file_name().unwrap().to_str().unwrap()));
    let voxels = saved["applied"]["jacobian"]["voxels"].as_u64().unwrap();
    assert!(
        voxels > 0 && (voxels as usize) < sg.num_voxels(),
        "{voxels}"
    );
    let mlog: Value =
        serde_json::from_slice(&std::fs::read(derivatives::norm_method_log(&c.sub)).unwrap())
            .unwrap();
    assert_eq!(mlog["refinement"]["frame"], "native");
    let methods = std::fs::read_to_string(derivatives::methods_log(&c.sub)).unwrap();
    assert!(methods.contains("in native space"), "{methods}");

    let report = revert(&c.sub, &c.opts, &mut |_| {}).unwrap();
    assert_eq!(report.action, "reverted");
    assert_eq!(std::fs::read(&fwd_path).unwrap(), before.0);
    assert_eq!(std::fs::read(&inv_path).unwrap(), before.1);
    assert!(!derivatives::norm_forward_automatic(&c.sub, SPACE).exists());
    let anchor = derivatives::norm_anchor_image(&c.sub, SPACE);
    let fresh = c.root.join("fresh.nii.gz");
    apply_image(
        &c.sub.anchor_in_use().unwrap(),
        &template_grid(&anchor).unwrap(),
        &auto_fwd,
        &fresh,
    )
    .unwrap();
    assert_eq!(
        Volume::<f32>::load_nifti(&anchor).unwrap().data(),
        Volume::<f32>::load_nifti(&fresh).unwrap().data()
    );
}

#[test]
fn the_native_frame_needs_the_anchor_image() {
    let c = case("native_noanchor");
    write_record(
        &c.sub,
        &native_record(vec![corr(
            "p",
            "point",
            15.0,
            &sources()[..1],
            &targets()[..1],
        )]),
    );
    std::fs::remove_file(c.sub.anchor_in_use().unwrap()).unwrap();
    let e = save(&c.sub, &c.opts, &mut |_| {}).unwrap_err().to_string();
    assert!(
        e.starts_with("refine: E_REFINE_norm: the native frame needs the anchor image"),
        "{e}"
    );
    assert!(!derivatives::norm_forward_automatic(&c.sub, SPACE).exists());
}

#[test]
fn a_new_normalization_applies_native_landmarks_again() {
    let c = export_case("native_reapply");
    let sg = stored_grid(&anchor_grid()).unwrap();
    let t = lps_to_ras(sg.index_to_point([6.0, 7.0, 7.0]));
    let s = [t[0] + 2.0, t[1] - 1.0, t[2] + 1.5];
    write_record(
        &c.sub,
        &native_record(vec![corr("p", "point", 15.0, &[s], &[t])]),
    );
    save(&c.sub, &c.opts, &mut |_| {}).unwrap();
    let a2 = rotation(-6.0, [3.0, -1.0, 0.5]);
    let (out, _) = normalize_again(&c, &a2, None);
    assert!(matches!(out, Some(Reapplied::Applied { .. })), "{out:?}");
    let inv = read_chain(&derivatives::norm_inverse(&c.sub, SPACE)).unwrap();
    assert!(matches!(
        inv.queue()[2],
        TransformElem::DisplacementField(_)
    ));
    let auto_inv = read_chain(&derivatives::norm_inverse_automatic(&c.sub, SPACE)).unwrap();
    let got = inv.apply(ras_to_lps(t));
    assert!(dist(got, auto_inv.apply(ras_to_lps(s))) < 1e-4);
    let after = read_record(&derivatives::refinement_record(&c.sub))
        .unwrap()
        .unwrap();
    assert_eq!(after.frame, Frame::Native);
    assert_eq!(after.state, Some(RefineState::Applied));
    let applied = after.applied.unwrap();
    assert_eq!(applied["stored_grid"]["dims"], json!(sg.size()));
    assert_eq!(applied["stored_grid"]["frame"], "native");
    assert_ne!(sg.size(), stored_grid(&tgrid()).unwrap().size());
}

#[test]
fn a_frame_switch_runs_newton_on_a_curved_warp_and_refuses_a_point_without_an_inverse() {
    let fg = field_grid();
    let bend = |p: [f64; 3]| {
        [
            1.5 * (p[1] / 9.0).sin(),
            -1.2 * (p[2] / 11.0).cos(),
            0.8 * (p[0] / 7.0).sin(),
        ]
    };
    let a = rotation(8.0, [1.0, -2.0, 0.5]);
    let f = TransformChain::from_queue(vec![
        TransformElem::Affine(a),
        TransformElem::DisplacementField(DisplacementField::from_fn(fg, bend)),
    ]);
    let i = TransformChain::from_queue(vec![
        TransformElem::DisplacementField(DisplacementField::from_fn(fg, |p| bend(p).map(|v| -v))),
        TransformElem::Affine(a.inverse().unwrap()),
    ]);
    let rec = record(vec![corr("p", "point", 15.0, &sources(), &targets())], 0.0);
    let native = convert_frame(&rec, Frame::Native, &f, &i).unwrap();
    assert!(native.applied.is_none() && native.reapplied.is_none());
    let mut guess_off = 0.0f64;
    for (k, (s, t)) in sources().into_iter().zip(targets()).enumerate() {
        let c0 = &native.corrections[0];
        assert!(dist(to_ras(&i, c0.source[k]), t) < 1e-5, "{k}");
        assert!(dist(to_ras(&i, c0.target[k]), s) < 1e-5, "{k}");
        guess_off = guess_off.max(dist(c0.source[k], to_ras(&f, t)));
    }
    assert!(guess_off > 1e-3, "{guess_off}");
    let back = convert_frame(&native, Frame::Template, &f, &i).unwrap();
    for k in 0..sources().len() {
        let (b, n) = (&back.corrections[0], &native.corrections[0]);
        assert!(dist(to_ras(&f, b.target[k]), n.source[k]) < 1e-5, "{k}");
        assert!(dist(to_ras(&f, b.source[k]), n.target[k]) < 1e-5, "{k}");
    }
    let flat = TransformChain::from_queue(vec![TransformElem::Affine(AffineTransform::new(
        [[0.0; 3]; 3],
        [1.0, 2.0, 3.0],
        [0.0; 3],
    ))]);
    let e = convert_frame(&rec, Frame::Native, &f, &flat)
        .unwrap_err()
        .to_string();
    assert!(
        e.starts_with("refine: E_REFINE_landmarks: correction p: the landmark")
            && e.ends_with(
                "cannot be carried to the native frame through the automatic normalization"
            ),
        "{e}"
    );
}

#[test]
fn a_frame_switch_carries_every_landmark_and_both_frames_agree() {
    let c = case("frame_switch");
    let f = read_chain(&derivatives::norm_forward(&c.sub, SPACE)).unwrap();
    let i = read_chain(&derivatives::norm_inverse(&c.sub, SPACE)).unwrap();
    let fixed = [2.0, 2.0, -3.0];
    let mut rec = record(
        vec![
            corr("p", "point", 15.0, &sources(), &targets()),
            corr("fixed point 1", "fixed", 15.0, &[fixed], &[fixed]),
        ],
        0.0,
    );
    rec.corrections[0].snap = Some(json!({"mode": "last", "previous_target": targets()}));
    assert_eq!(convert_frame(&rec, Frame::Template, &f, &i).unwrap(), rec);
    let native = convert_frame(&rec, Frame::Native, &f, &i).unwrap();
    assert_eq!(native.frame, Frame::Native);
    assert!(native.corrections[0].snap.is_none());
    for (k, (s, t)) in sources().into_iter().zip(targets()).enumerate() {
        let c0 = &native.corrections[0];
        assert!(dist(c0.source[k], to_ras(&f, t)) < 1e-5, "{k}");
        assert!(dist(c0.target[k], to_ras(&f, s)) < 1e-5, "{k}");
    }
    let fx = &native.corrections[1];
    assert!(dist(fx.source[0], fx.target[0]) < 1e-9);
    let back = convert_frame(&native, Frame::Template, &f, &i).unwrap();
    for (a, b) in back.corrections.iter().zip(&rec.corrections) {
        for (p, q) in a
            .source
            .iter()
            .zip(&b.source)
            .chain(a.target.iter().zip(&b.target))
        {
            assert!(dist(*p, *q) < 1e-5, "{p:?} vs {q:?}");
        }
    }
    let fine = Grid::new([32, 32, 32], [1.0; 3], [-15.0; 3], IDENTITY3).unwrap();
    let in_template = fit_correction(&f, &i, &rec, &fine, None).unwrap();
    let in_native = fit_correction(&f, &i, &native, &fine, None).unwrap();
    for (s, t) in sources().into_iter().zip(targets()) {
        let want = f.apply(ras_to_lps(s));
        let y = ras_to_lps(t);
        let checks = [
            in_template.forward.apply(y),
            in_native.forward.apply(y),
            in_native.inverse.apply(want),
            in_template.inverse.apply(want),
        ];
        let errors = [
            dist(checks[0], want),
            dist(checks[1], want),
            dist(checks[2], y),
            dist(checks[3], y),
        ];
        assert!(errors.iter().all(|e| *e < 0.03), "{t:?}: {errors:?}");
    }
}

#[test]
fn a_native_frame_refinement_remaps_a_native_reconstruction() {
    let c = case("native_remap");
    std::fs::write(
        c.root.join("tpl").join("template.json"),
        format!("{{\"space\": \"{SPACE}\"}}"),
    )
    .unwrap();
    let head = [1.0, -1.0, -2.0];
    let g = lead_geometry(head);
    write_reco(&c, Some(side_value(&g)), side_value(&g));
    let s = [head[0] + 2.0, head[1] - 1.0, head[2] + 1.5];
    write_record(
        &c.sub,
        &native_record(vec![corr("p", "point", 15.0, &[s], &[head])]),
    );
    let report = save(&c.sub, &c.opts, &mut |_| {}).unwrap();
    assert_eq!(report.reconstruction, Some("remapped"));
    let after = read_reco_file(&c);
    let inv = read_chain(&derivatives::norm_inverse(&c.sub, SPACE)).unwrap();
    let auto_inv = read_chain(&derivatives::norm_inverse_automatic(&c.sub, SPACE)).unwrap();
    let mut ropts = c.opts.clone();
    ropts.normalization_template = Some(c.root.join("tpl").join("t1.nii.gz"));
    let warper =
        crate::stage_impl::subject_point_warper(&c.sub, &ropts, None, &mut |_| {}).unwrap();
    let fresh = warper.to_template(&g.coords_mm).unwrap();
    let warped = after["mni"]["1"]["coords_mm_warped"].as_array().unwrap();
    for ((got, want), p) in warped.iter().zip(fresh).zip(&g.coords_mm) {
        assert!(dist(xyz(got), want) < 1e-6, "{got:?} vs {want:?}");
        assert!(dist(xyz(got), to_ras(&inv, *p)) < 1e-6);
    }
    let moved = xyz(&after["mni"]["1"]["markers"]["head"]);
    assert!(dist(moved, to_ras(&inv, g.head)) < 1e-6, "{moved:?}");
    assert!(dist(moved, to_ras(&auto_inv, g.head)) > 1.0, "{moved:?}");
    assert!(dist(moved, to_ras(&auto_inv, s)) < 0.1, "{moved:?}");
}

#[test]
fn a_native_lead_dbs_session_is_imported_in_the_native_frame_and_exported_back() {
    let c = export_case("import_native");
    let wd = derivatives::warpdrive_dir(&c.sub);
    let (s, t) = (sources(), targets());
    markup_file(
        &wd.join("source.json"),
        &[("a", "12.0", true, s[0]), ("a", "12.0", true, s[1])],
    );
    markup_file(
        &wd.join("target.json"),
        &[("a", "12.0", true, t[0]), ("a", "12.0", true, t[1])],
    );
    std::fs::write(
        wd.join("info.json"),
        r#"{"atlasNames": [], "inverseApplied": true}"#,
    )
    .unwrap();
    let mut lines = Vec::new();
    save(&c.sub, &c.opts, &mut collect(&mut lines)).unwrap();
    assert!(
        lines.iter().any(|l| l.starts_with(
            "dbsloc: note: refine: imported 1 corrections (2 landmark pairs, native frame)"
        )),
        "{lines:?}"
    );
    let rec = read_record(&derivatives::refinement_record(&c.sub))
        .unwrap()
        .unwrap();
    assert_eq!(rec.frame, Frame::Native);
    assert!(dist(rec.corrections[0].source[1], s[1]) < 1e-9);
    assert!(dist(rec.corrections[0].target[1], t[1]) < 1e-9);
    let inv = read_chain(&derivatives::norm_inverse(&c.sub, SPACE)).unwrap();
    let auto_inv = read_chain(&derivatives::norm_inverse_automatic(&c.sub, SPACE)).unwrap();
    let auto_fwd = read_chain(&derivatives::norm_forward_automatic(&c.sub, SPACE)).unwrap();
    let direct = fit_correction(&auto_fwd, &auto_inv, &rec, &anchor_grid(), None).unwrap();
    for k in 0..2 {
        let p = ras_to_lps(t[k]);
        assert!(dist(inv.apply(p), direct.inverse.apply(p)) < 1e-9, "{k}");
        let want = auto_inv.apply(ras_to_lps(s[k]));
        assert!(
            dist(inv.apply(p), want) < dist(auto_inv.apply(p), want),
            "{k}"
        );
    }
    std::fs::remove_file(wd.join("source.json")).unwrap();
    std::fs::remove_file(wd.join("target.json")).unwrap();
    std::fs::remove_file(wd.join("info.json")).unwrap();
    let report = crate::norm_export::export_leaddbs(&c.sub, &c.opts, &mut |_| {}).unwrap();
    assert!(report.refined);
    let info: Value =
        serde_json::from_slice(&std::fs::read(wd.join("info.json")).unwrap()).unwrap();
    assert_eq!(info["inverseApplied"], true);
    let target: Value =
        serde_json::from_slice(&std::fs::read(wd.join("target.json")).unwrap()).unwrap();
    let first = xyz(&target["markups"][0]["controlPoints"][0]["position"]);
    assert!(dist(first, ras_to_lps(t[0])) < 1e-9, "{first:?}");
    let dense = fastwarp_reg::transform::read_transform_file(&derivatives::norm_inverse_leaddbs(
        &c.sub, SPACE,
    ))
    .unwrap();
    let p = ras_to_lps(t[0]);
    assert!(dist(dense.apply(p), inv.apply(p)) < 0.05);
}

fn changes(corrections: Vec<Correction>, stiffness: f64) -> RecordChanges {
    RecordChanges {
        frame: Frame::Template,
        stiffness,
        field_spacing_mm: 2.0,
        corrections,
        converted_from: None,
    }
}

fn without_times(mut v: Value) -> Value {
    if let Some(o) = v.as_object_mut() {
        o.remove("software");
        if let Some(Value::Object(a)) = o.get_mut("applied") {
            a.remove("at");
            a.remove("timings");
        }
        if let Some(Value::Array(cs)) = o.get_mut("corrections") {
            for c in cs {
                if let Some(c) = c.as_object_mut() {
                    c.remove("created");
                }
            }
        }
    }
    v
}

#[test]
fn a_save_from_the_view_writes_what_the_command_line_save_writes() {
    let cli = case("view_cli");
    let view = case("view_gui");
    let pairs = vec![
        corr("point_1", "point", 15.0, &sources()[..1], &targets()[..1]),
        corr("smudge_1", "smudge", 12.0, &sources()[1..], &targets()[1..]),
    ];
    write_record(&cli.sub, &record(pairs.clone(), 0.1));
    let a = save(&cli.sub, &cli.opts, &mut |_| {}).unwrap();
    let b = save_changes(
        &view.sub,
        &view.opts,
        &changes(pairs, 0.1),
        false,
        &mut |_| {},
    )
    .unwrap()
    .report;
    assert_eq!(a.action, b.action);
    assert_eq!(a.landmarks, b.landmarks);
    let files = |s: &Subject| {
        [
            derivatives::norm_forward(s, SPACE),
            derivatives::norm_inverse(s, SPACE),
            derivatives::norm_forward_automatic(s, SPACE),
        ]
    };
    for (p, q) in files(&cli.sub).iter().zip(files(&view.sub).iter()) {
        assert_eq!(
            std::fs::read(p).unwrap(),
            std::fs::read(q).unwrap(),
            "{}",
            p.display()
        );
    }
    let ra: Value =
        serde_json::from_slice(&std::fs::read(derivatives::refinement_record(&cli.sub)).unwrap())
            .unwrap();
    let rb: Value =
        serde_json::from_slice(&std::fs::read(derivatives::refinement_record(&view.sub)).unwrap())
            .unwrap();
    assert!(rb["corrections"][0]["created"].is_string(), "{rb}");
    assert_eq!(without_times(ra), without_times(rb));
    assert_eq!(
        approval(&stage_approval_path(&view.sub.locks_dir(), "refine")),
        Some(false)
    );
}

#[test]
fn merged_changes_keep_the_creation_time_and_drop_a_snap_whose_points_moved() {
    let mut kept = corr("a", "point", 15.0, &sources()[..1], &targets()[..1]);
    kept.created = Some("2026-01-01T00:00:00Z".into());
    kept.snap = Some(json!({"mode": "last"}));
    let mut moved = corr("b", "point", 15.0, &sources()[1..2], &targets()[1..2]);
    moved.snap = Some(json!({"mode": "last"}));
    moved.created = Some("2026-01-02T00:00:00Z".into());
    let mut old = record(vec![kept.clone(), moved.clone()], 0.1);
    old.state = Some(RefineState::Applied);
    old.imported_from = Some(json!({"leaddbs": true}));
    let mut renamed_radius = kept.clone();
    renamed_radius.radius_mm = 20.0;
    renamed_radius.include = false;
    let mut shifted = moved.clone();
    shifted.target[0][0] += 1.0;
    let fresh = corr("c", "fixed", 15.0, &targets()[2..], &targets()[2..]);
    let mut ch = changes(vec![renamed_radius, shifted, fresh], 2.5);
    ch.field_spacing_mm = 3.0;
    let r = merge_changes(Some(&old), &ch, SPACE);
    assert_eq!(r.stiffness, 2.5);
    assert_eq!(r.field_spacing_mm, 3.0);
    assert_eq!(r.state, Some(RefineState::Applied));
    assert_eq!(r.imported_from, old.imported_from);
    assert_eq!(r.corrections.len(), 3);
    assert_eq!(
        r.corrections[0].created.as_deref(),
        Some("2026-01-01T00:00:00Z")
    );
    assert_eq!(r.corrections[0].snap, kept.snap);
    assert_eq!(r.corrections[0].radius_mm, 20.0);
    assert!(!r.corrections[0].include);
    assert_eq!(r.corrections[1].snap, None);
    assert_eq!(
        r.corrections[1].created.as_deref(),
        Some("2026-01-02T00:00:00Z")
    );
    assert!(r.corrections[2].created.is_some());
    let new = merge_changes(None, &ch, SPACE);
    assert_eq!(new.version, RECORD_VERSION);
    assert_eq!(new.space.as_deref(), Some(SPACE));
    assert_eq!(new.state, None);
}

#[test]
fn a_failed_save_from_the_view_restores_the_previous_record() {
    let c = case("view_fail");
    let first = vec![corr(
        "point_1",
        "point",
        15.0,
        &sources()[..1],
        &targets()[..1],
    )];
    save_changes(&c.sub, &c.opts, &changes(first, 0.1), false, &mut |_| {}).unwrap();
    let path = derivatives::refinement_record(&c.sub);
    let before = std::fs::read(&path).unwrap();
    std::fs::write(
        derivatives::norm_forward_automatic(&c.sub, SPACE),
        b"not a transform",
    )
    .unwrap();
    let second = vec![corr(
        "point_2",
        "point",
        15.0,
        &sources()[1..2],
        &targets()[1..2],
    )];
    let mut lines = Vec::new();
    let err = save_changes(
        &c.sub,
        &c.opts,
        &changes(second, 0.1),
        true,
        &mut collect(&mut lines),
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("cannot read the composite"),
        "{err}"
    );
    assert_eq!(std::fs::read(&path).unwrap(), before);
    assert_eq!(
        approval(&stage_approval_path(&c.sub.locks_dir(), "refine")),
        Some(false)
    );
    let invalid = vec![corr("bad", "point", 1.0, &sources()[..1], &targets()[..1])];
    assert!(save_changes(&c.sub, &c.opts, &changes(invalid, 0.1), false, &mut |_| {}).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

#[test]
fn save_and_approve_from_the_view_approves_refine_and_normalize() {
    let c = case("view_approve");
    let pairs = vec![corr(
        "point_1",
        "point",
        15.0,
        &sources()[..1],
        &targets()[..1],
    )];
    let out = save_changes(&c.sub, &c.opts, &changes(pairs, 0.1), true, &mut |_| {}).unwrap();
    assert_eq!((out.report.action, out.approval_error), ("applied", None));
    let locks = c.sub.locks_dir();
    assert_eq!(approval(&stage_approval_path(&locks, "refine")), Some(true));
    assert_eq!(
        approval(&stage_approval_path(&locks, "normalize")),
        Some(true)
    );
    let mlog: Value =
        serde_json::from_slice(&std::fs::read(derivatives::norm_method_log(&c.sub)).unwrap())
            .unwrap();
    assert!(mlog["refinement"].is_object(), "{mlog}");
}

#[test]
fn the_check_before_a_save_reports_the_fold_without_writing() {
    let c = case("view_check");
    let fold = vec![corr(
        "smudge_1",
        "smudge",
        5.0,
        &[[9.0, -1.0, 3.0]],
        &[[1.0, -1.0, 3.0]],
    )];
    let check = check_changes(&c.sub, &c.opts, &changes(fold, 0.0)).unwrap();
    assert!(check.folds(), "{check:?}");
    assert!(check.folded_voxels > 0);
    assert!(check.folded_mm3 > 0.0);
    assert!(!derivatives::refinement_record(&c.sub).exists());
    let calm = vec![corr(
        "point_1",
        "point",
        15.0,
        &sources()[..1],
        &targets()[..1],
    )];
    let check = check_changes(&c.sub, &c.opts, &changes(calm, 0.1)).unwrap();
    assert!(!check.folds(), "{check:?}");
}

#[test]
fn save_and_approve_of_an_unchanged_applied_record_only_approves() {
    let c = case("view_approve_same");
    let pairs = vec![corr(
        "point_1",
        "point",
        15.0,
        &sources()[..1],
        &targets()[..1],
    )];
    save_changes(
        &c.sub,
        &c.opts,
        &changes(pairs.clone(), 0.1),
        false,
        &mut |_| {},
    )
    .unwrap();
    let path = derivatives::refinement_record(&c.sub);
    let record_before = std::fs::read(&path).unwrap();
    let forward_before = std::fs::read(derivatives::norm_forward(&c.sub, SPACE)).unwrap();
    let out = save_changes(
        &c.sub,
        &c.opts,
        &changes(pairs.clone(), 0.1),
        true,
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(out.report.action, "approved");
    assert_eq!(std::fs::read(&path).unwrap(), record_before);
    assert_eq!(
        std::fs::read(derivatives::norm_forward(&c.sub, SPACE)).unwrap(),
        forward_before
    );
    let locks = c.sub.locks_dir();
    assert_eq!(approval(&stage_approval_path(&locks, "refine")), Some(true));
    assert_eq!(
        approval(&stage_approval_path(&locks, "normalize")),
        Some(true)
    );
    revert(&c.sub, &c.opts, &mut |_| {}).unwrap();
    let out = save_changes(&c.sub, &c.opts, &changes(pairs, 0.1), true, &mut |_| {}).unwrap();
    assert_eq!(out.report.action, "applied");
    let empty = case("view_approve_empty");
    let out = save_changes(
        &empty.sub,
        &empty.opts,
        &changes(Vec::new(), 0.1),
        true,
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(out.report.action, "approved");
    assert!(!derivatives::refinement_record(&empty.sub).exists());
    assert!(!derivatives::norm_forward_automatic(&empty.sub, SPACE).exists());
}

fn gate_answer(
    asked: &std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    outcome: GateOutcome,
) -> impl Fn(&GateRequest, Option<&std::sync::atomic::AtomicBool>) -> GateOutcome + 'static {
    let asked = std::sync::Arc::clone(asked);
    move |req, _| {
        asked.lock().unwrap().push(req.subj_id.clone());
        outcome.clone()
    }
}

#[test]
fn the_stage_pauses_through_the_hook_and_maps_its_answer() {
    let c = case("gate");
    let mut opts = c.opts.clone();
    assert_eq!(run_stage(&c.sub, &opts, None, None).unwrap(), off_outcome());
    opts.refine_normalization = true;
    assert_eq!(
        run_stage(&c.sub, &opts, None, None).unwrap(),
        stage_outcome(&opts)
    );
    let asked = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let answer = |outcome: GateOutcome| gate_answer(&asked, outcome);
    let saved = answer(GateOutcome::Saved {
        corrections: 2,
        frame: Frame::Native,
    });
    assert_eq!(
        run_stage(&c.sub, &opts, Some(&saved), None).unwrap(),
        StageOutcome::done("ok:refine:2:native")
    );
    let same = answer(GateOutcome::NoChange);
    let StageOutcome::Skipped { result, .. } = run_stage(&c.sub, &opts, Some(&same), None).unwrap()
    else {
        panic!("not skipped");
    };
    assert_eq!(result, NO_CHANGE_RESULT);
    let later = answer(GateOutcome::Deferred);
    let StageOutcome::Skipped { result, .. } =
        run_stage(&c.sub, &opts, Some(&later), None).unwrap()
    else {
        panic!("not skipped");
    };
    assert_eq!(result, DEFERRED_RESULT);
    let stop = answer(GateOutcome::Cancelled);
    assert!(matches!(
        run_stage(&c.sub, &opts, Some(&stop), None),
        Err(PipelineError::Cancelled)
    ));
    let broken = answer(GateOutcome::Failed("no image".into()));
    assert!(run_stage(&c.sub, &opts, Some(&broken), None)
        .unwrap_err()
        .to_string()
        .contains("refine: no image"));
    assert_eq!(asked.lock().unwrap().len(), 5);
    std::fs::remove_file(derivatives::norm_forward(&c.sub, SPACE)).unwrap();
    let sub = resolve_subject_with(&c.root, "1", false).unwrap();
    assert!(run_stage(&sub, &opts, Some(&saved), None).is_err());
    assert_eq!(asked.lock().unwrap().len(), 5);
}

#[test]
fn the_view_request_names_the_automatic_pair_and_the_images() {
    let c = case("view_request");
    let req = view_request(&c.sub, &c.opts).unwrap();
    assert_eq!(req.space, SPACE);
    assert_eq!(req.frame, Frame::Template);
    assert!(req.record.is_none());
    assert_eq!(req.forward_xfm, derivatives::norm_forward(&c.sub, SPACE));
    assert_eq!(req.subject_images[0].key, "T1w");
    assert_eq!(req.subject_images[0].label, "T1w (pre-op)");
    assert_eq!(req.template_images[0].label, "Template T1w");
    assert_eq!(req.dataset_root, c.root);
    let pairs = vec![corr(
        "point_1",
        "point",
        15.0,
        &sources()[..1],
        &targets()[..1],
    )];
    save_changes(&c.sub, &c.opts, &changes(pairs, 0.1), false, &mut |_| {}).unwrap();
    let req = view_request(&c.sub, &c.opts).unwrap();
    assert_eq!(
        req.forward_xfm,
        derivatives::norm_forward_automatic(&c.sub, SPACE)
    );
    assert_eq!(
        req.inverse_xfm,
        derivatives::norm_inverse_automatic(&c.sub, SPACE)
    );
    assert_eq!(req.record.unwrap().corrections.len(), 1);
    let value = serde_json::to_value(view_request(&c.sub, &c.opts).unwrap()).unwrap();
    for key in [
        "subj_id",
        "space",
        "frame",
        "forward_xfm",
        "inverse_xfm",
        "template_nii",
        "record",
        "subject_images",
        "template_images",
        "atlas_sets",
        "dataset_root",
    ] {
        assert!(value.get(key).is_some(), "{key}");
    }
}

#[test]
fn a_frame_switch_from_the_view_saves_in_the_new_frame() {
    let c = case("view_switch");
    let pairs = vec![corr(
        "point_1",
        "point",
        15.0,
        &sources()[..1],
        &targets()[..1],
    )];
    save_changes(
        &c.sub,
        &c.opts,
        &changes(pairs.clone(), 0.1),
        false,
        &mut |_| {},
    )
    .unwrap();
    let mut native = changes(pairs.clone(), 0.1);
    native.frame = Frame::Native;
    assert!(save_changes(&c.sub, &c.opts, &native, false, &mut |_| {})
        .unwrap_err()
        .to_string()
        .contains("switch the frame first"));
    let switched = convert_changes(&c.sub, &c.opts, &changes(pairs, 0.1), Frame::Native).unwrap();
    assert_eq!(switched.frame, Frame::Native);
    assert_eq!(switched.converted_from, Some(Frame::Template));
    assert_ne!(switched.corrections[0].source, sources()[0..1].to_vec());
    save_changes(&c.sub, &c.opts, &switched, false, &mut |_| {}).unwrap();
    let rec = read_record(&derivatives::refinement_record(&c.sub))
        .unwrap()
        .unwrap();
    assert_eq!(rec.frame, Frame::Native);
    assert_eq!(rec.state, Some(RefineState::Applied));
    let back = convert_changes(
        &c.sub,
        &c.opts,
        &RecordChanges {
            frame: rec.frame,
            stiffness: rec.stiffness,
            field_spacing_mm: rec.field_spacing_mm,
            corrections: rec.corrections.clone(),
            converted_from: None,
        },
        Frame::Template,
    )
    .unwrap();
    for (a, b) in back.corrections[0].source.iter().zip(&sources()[..1]) {
        assert!((0..3).all(|k| (a[k] - b[k]).abs() < 1e-4), "{a:?} {b:?}");
    }
}

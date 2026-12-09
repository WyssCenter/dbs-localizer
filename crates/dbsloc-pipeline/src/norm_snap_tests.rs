// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

#![allow(clippy::unwrap_used)]

use super::*;
use crate::bids::resolve_subject_with;
use crate::norm_refine::{Correction, RECORD_VERSION};
use fastwarp_reg::linalg::IDENTITY3;
use fastwarp_reg::syn::SynOptions;
use fastwarp_reg::transform::{write_transform_file, AffineTransform, DisplacementField};

const SPACE: &str = "TESTSPACE";

struct Case {
    root: PathBuf,
    sub: Subject,
    opts: RunOptions,
    subject: PathBuf,
    template: PathBuf,
}

impl Drop for Case {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn grid() -> Grid {
    Grid::new([32, 32, 32], [2.0; 3], [-31.0; 3], IDENTITY3).unwrap()
}

fn blob_image(g: &Grid, centre_ras: [f64; 3], path: &Path) {
    let c = ras_to_lps(centre_ras);
    let data: Vec<f32> = (0..g.num_voxels())
        .map(|i| {
            let [a, b, k] = g.ijk(i);
            let p = g.index_to_point([a as f64, b as f64, k as f64]);
            let d2: f64 = (0..3).map(|x| (p[x] - c[x]).powi(2)).sum();
            let ramp = 100.0 + 2.0 * (p[1] + 31.0) + (p[2] + 31.0);
            (ramp + 800.0 * (-d2 / (2.0 * 5.0f64.powi(2))).exp()) as f32
        })
        .collect();
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    Volume::from_vec(*g, data)
        .unwrap()
        .save_nifti(path)
        .unwrap();
}

const SUBJECT_BLOB: [f64; 3] = [2.0, -3.0, 1.0];
const TEMPLATE_BLOB: [f64; 3] = [6.0, -3.0, 1.0];

fn case(tag: &str) -> Case {
    case_with(tag, [0.0; 3])
}

fn case_with(tag: &str, inverse_shift_lps: [f64; 3]) -> Case {
    let root = std::env::temp_dir().join(format!("dbsloc_snap_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let g = grid();
    let subject = root.join("rawdata/sub-1/ses-preop/anat/sub-1_ses-preop_T1w.nii.gz");
    blob_image(&g, SUBJECT_BLOB, &subject);
    let template = root.join("tpl").join("t1.nii.gz");
    blob_image(&g, TEMPLATE_BLOB, &template);
    let sub = resolve_subject_with(&root, "1", false).unwrap();
    let log = derivatives::norm_method_log(&sub);
    std::fs::create_dir_all(log.parent().unwrap()).unwrap();
    std::fs::write(
        &log,
        serde_json::to_string_pretty(&json!({
            "method": "ants_syn",
            "template_space": SPACE,
            "template": [template.to_string_lossy()],
            "approval": 0,
        }))
        .unwrap(),
    )
    .unwrap();
    let fg = Grid::new([8, 8, 8], [10.0; 3], [-35.0; 3], IDENTITY3).unwrap();
    let back = inverse_shift_lps.map(|v| -v);
    let fwd_affine = AffineTransform::new(IDENTITY3, back, [0.0; 3]);
    let inv_affine = AffineTransform::new(IDENTITY3, inverse_shift_lps, [0.0; 3]);
    let zero = || TransformElem::DisplacementField(DisplacementField::from_fn(fg, |_| [0.0; 3]));
    let forward = TransformChain::from_queue(vec![TransformElem::Affine(fwd_affine), zero()]);
    let inverse = TransformChain::from_queue(vec![zero(), TransformElem::Affine(inv_affine)]);
    let fwd = derivatives::norm_forward(&sub, SPACE);
    std::fs::create_dir_all(fwd.parent().unwrap()).unwrap();
    write_transform_file(&fwd, &forward).unwrap();
    write_transform_file(&derivatives::norm_inverse(&sub, SPACE), &inverse).unwrap();
    let sub = resolve_subject_with(&root, "1", false).unwrap();
    assert_eq!(sub.norm.template_space.as_deref(), Some(SPACE));
    let opts = RunOptions::new(&root, "1");
    Case {
        root,
        sub,
        opts,
        subject,
        template,
    }
}

fn corr(name: &str, radius: f64, points: &[[f64; 3]]) -> Correction {
    Correction {
        name: name.to_owned(),
        kind: "point".to_owned(),
        radius_mm: radius,
        include: true,
        source: points.to_vec(),
        target: points.to_vec(),
        snap: None,
        created: None,
    }
}

fn changes(frame: Frame, corrections: Vec<Correction>) -> RecordChanges {
    RecordChanges {
        frame,
        stiffness: 0.1,
        field_spacing_mm: 2.0,
        corrections,
        converted_from: None,
    }
}

fn record(corrections: Vec<Correction>, stiffness: f64) -> Record {
    merge_changes(
        None,
        &RecordChanges {
            stiffness,
            ..changes(Frame::Template, corrections)
        },
        SPACE,
    )
}

fn cpu(
    plan: &StagePlan,
    fixed: &Volume<f64>,
    moving: &Volume<f64>,
    cancel: Option<&AtomicBool>,
) -> PipelineResult<Registered> {
    let out = fastwarp_reg::stages::register_stages(
        &fastwarp_reg::CpuBackend,
        &fastwarp_reg::linear::CpuLinearEngine,
        plan,
        std::slice::from_ref(fixed),
        std::slice::from_ref(moving),
        None,
        &SynOptions { cancel },
    )
    .map_err(|e| crate::reg_backend::cancelled_or(e, |e| fail(e.to_string())))?;
    Ok(Registered {
        pair: out.pair,
        engine: "cpu".to_owned(),
    })
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt()
}

#[test]
fn the_quicksyn_stage_runs_as_these_ants_arguments() {
    let argv = snap_ants_argv(
        Path::new("antsRegistration"),
        Path::new("f.nii.gz"),
        Path::new("m.nii.gz"),
        Path::new("out_"),
    );
    let want = [
        "antsRegistration",
        "--verbose",
        "1",
        "--dimensionality",
        "3",
        "--float",
        "1",
        "--output",
        "out_",
        "--interpolation",
        "Linear",
        "--use-histogram-matching",
        "0",
        "--winsorize-image-intensities",
        "[0.005,0.995]",
        "--random-seed",
        "20260910",
        "--write-composite-transform",
        "1",
        "--collapse-output-transforms",
        "1",
        "--initial-moving-transform",
        "[f.nii.gz,m.nii.gz,1]",
        "--transform",
        "SyN[0.1,3,0]",
        "--metric",
        "MI[f.nii.gz,m.nii.gz,1,32]",
        "--convergence",
        "[100x100x70x50x0,1e-6,10]",
        "--shrink-factors",
        "10x6x4x2x1",
        "--smoothing-sigmas",
        "5x3x2x1x0vox",
    ];
    assert_eq!(argv, want);
    let plan = snap_plan();
    plan.validate().unwrap();
    assert_eq!(plan.initial, InitialTransform::CentreOfMass);
    assert!(plan.linear.is_empty() && plan.syn.len() == 1 && !plan.histogram_matching);
}

fn pure_blob(g: &Grid, centre_lps: [f64; 3]) -> Volume<f64> {
    let data: Vec<f64> = (0..g.num_voxels())
        .map(|i| {
            let [a, b, k] = g.ijk(i);
            let p = g.index_to_point([a as f64, b as f64, k as f64]);
            let d2: f64 = (0..3).map(|x| (p[x] - centre_lps[x]).powi(2)).sum();
            1000.0 * (-d2 / (2.0 * 5.0f64.powi(2))).exp()
        })
        .collect();
    Volume::from_vec(*g, data).unwrap()
}

#[test]
fn snap_starts_from_the_centres_of_mass_and_keeps_that_translation_in_the_composite() {
    let g = grid();
    let fixed_c = [-6.0, 0.0, 0.0];
    let moving_c = [6.0, 0.0, 0.0];
    let out = cpu(
        &snap_plan(),
        &pure_blob(&g, fixed_c),
        &pure_blob(&g, moving_c),
        None,
    )
    .unwrap();
    let fwd = out.pair.forward.apply(fixed_c);
    assert!(dist(fwd, moving_c) < 0.5, "{fwd:?}");
    let inv = out.pair.inverse.apply(moving_c);
    assert!(dist(inv, fixed_c) < 0.5, "{inv:?}");
}

#[test]
fn the_crop_box_holds_the_points_and_the_margin_inside_the_image() {
    let g = Grid::new([10, 10, 10], [1.0; 3], [0.0; 3], IDENTITY3).unwrap();
    assert_eq!(
        crop_box(&g, &[[-2.0, -3.0, 4.0]], 1.0),
        Some(([2, 3, 4], [1, 1, 1]))
    );
    assert_eq!(
        crop_box(&g, &[[-2.0, -3.0, 4.0], [-4.0, -3.5, 4.0]], 1.0),
        Some(([2, 3, 4], [3, 2, 1]))
    );
    assert_eq!(
        crop_box(&g, &[[-1.0, -1.0, 1.0]], 30.0),
        Some(([0, 0, 0], [10, 10, 10]))
    );
    assert_eq!(
        crop_box(&g, &[[-2.3, -3.0, 4.0]], 1.0),
        Some(([2, 3, 4], [1, 1, 1]))
    );
    assert_eq!(crop_box(&g, &[[-2.0, -3.0, 4.0]], 0.2), None);
    assert_eq!(crop_box(&g, &[[50.0, 50.0, 50.0]], 1.0), None);
    assert_eq!(crop_box(&g, &[], 1.0), None);
}

fn rot_z(deg: f64) -> [[f64; 3]; 3] {
    let (s, c) = deg.to_radians().sin_cos();
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}

fn rot_x(deg: f64) -> [[f64; 3]; 3] {
    let (s, c) = deg.to_radians().sin_cos();
    [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
}

const FLIP: [f64; 3] = [-1.0, -1.0, 1.0];

fn slicer_grid(size: [usize; 3], spacing: f64, origin_ras: [f64; 3], rot: [[f64; 3]; 3]) -> Grid {
    let direction = std::array::from_fn(|r| std::array::from_fn(|c| FLIP[r] * rot[r][c]));
    Grid::new(size, [spacing; 3], ras_to_lps(origin_ras), direction).unwrap()
}

fn ras_affine(m: [[f64; 3]; 3], t: [f64; 3]) -> TransformChain {
    let matrix = std::array::from_fn(|r| std::array::from_fn(|c| FLIP[r] * m[r][c] * FLIP[c]));
    let a = AffineTransform::new(matrix, ras_to_lps(t), [0.0; 3]);
    TransformChain::from_queue(vec![TransformElem::Affine(a)])
}

fn ras_affine_inverse(m: [[f64; 3]; 3], t: [f64; 3]) -> TransformChain {
    let mt: [[f64; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|c| m[c][r]));
    let back: [f64; 3] = std::array::from_fn(|r| -(0..3).map(|c| mt[r][c] * t[c]).sum::<f64>());
    ras_affine(mt, back)
}

#[test]
fn the_crop_keeps_the_voxels_that_lie_wholly_inside_the_region_as_slicer_does() {
    let flat = slicer_grid([40; 3], 1.0, [0.0; 3], IDENTITY3);
    let rotated = slicer_grid([40; 3], 1.5, [3.0, -2.0, 1.0], rot_z(10.0));
    let cases = [
        (&flat, 9.9, 25.9, [11; 3], [15; 3]),
        (&flat, 10.5, 26.5, [11; 3], [16; 3]),
        (&flat, 10.6, 26.4, [12; 3], [14; 3]),
        (&rotated, 9.9, 25.9, [7, 6, 7], [11, 12, 10]),
        (&rotated, 10.1, 26.4, [7, 6, 7], [12, 12, 10]),
        (&rotated, 10.5, 25.9, [7, 7, 7], [11, 10, 10]),
        (&rotated, 10.6, 26.6, [7, 7, 7], [12, 11, 10]),
    ];
    for (g, lo, hi, start, count) in cases {
        let centre = [(lo + hi) / 2.0; 3];
        assert_eq!(
            crop_box(g, &[centre], (hi - lo) / 2.0),
            Some((start, count)),
            "region {lo}..{hi}"
        );
    }
}

#[test]
fn a_warped_automatic_resamples_on_the_subject_lattice_over_its_mapped_bounds_as_slicer_does() {
    let subject = slicer_grid([30, 32, 34], 1.5, [3.0, -2.0, 1.0], rot_z(10.0));
    let turned = resampled_grid(
        &subject,
        &ras_affine(rot_x(20.0), [4.0, -3.0, 2.0]),
        subject.spacing(),
    )
    .unwrap();
    assert_eq!(turned.size(), [33, 42, 45]);
    assert_eq!(turned.direction(), subject.direction());
    assert_eq!(turned.spacing(), subject.spacing());
    let want = [6.593077363722426, -22.89852343853118, 2.0037214209596277];
    assert!(
        dist(lps_to_ras(turned.origin()), want) < 1e-6,
        "{:?}",
        turned.origin()
    );
    let squeeze = [
        [1.0 / 1.1, 0.0, 0.0],
        [0.0, 1.0 / 1.05, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let shrunk =
        resampled_grid(&subject, &ras_affine(squeeze, [0.0; 3]), subject.spacing()).unwrap();
    assert_eq!(shrunk.size(), [28, 31, 34]);
    let want = [2.782579454834073, -1.8633911119180442, 1.0];
    assert!(
        dist(lps_to_ras(shrunk.origin()), want) < 1e-4,
        "{:?}",
        shrunk.origin()
    );
}

fn index_coded(g: Grid) -> Volume<f64> {
    let data = (0..g.num_voxels())
        .map(|i| {
            let [a, b, c] = g.ijk(i);
            (a + 100 * b + 10000 * c) as f64
        })
        .collect();
    Volume::from_vec(g, data).unwrap()
}

#[test]
fn a_rigid_automatic_folds_into_the_subject_grid_and_keeps_its_voxels() {
    let subject = slicer_grid([70, 72, 74], 1.5, [3.0, -2.0, 1.0], rot_z(10.0));
    let (m, t) = (rot_x(20.0), [4.0, -3.0, 2.0]);
    let to_world = ras_affine(m, t);
    let automatic = ras_affine_inverse(m, t);
    let folded = folded_grid(&subject, &to_world).unwrap();
    assert_eq!(folded.size(), subject.size());
    for idx in [[0.0; 3], [3.0, 7.0, 11.0], [69.0, 71.0, 73.0]] {
        let a = folded.index_to_point(idx);
        let b = to_world.apply(subject.index_to_point(idx));
        assert!(dist(a, b) < 1e-9, "{idx:?}: {a:?} vs {b:?}");
    }
    let shear = [[1.0, 0.3, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    assert!(folded_grid(&subject, &ras_affine(shear, [0.0; 3])).is_none());
    let source = index_coded(subject);
    let fixed = Volume::zeros(Grid::new([140; 3], [1.0; 3], [-70.0; 3], IDENTITY3).unwrap());
    let centre = lps_to_ras(to_world.apply(subject.index_to_point([35.0, 36.0, 37.0])));
    let r = record(vec![corr("p", 4.0, &[centre])], 0.1);
    let p = prepare(
        &r,
        SnapMode::LastCorrection,
        &fixed,
        &source,
        &automatic,
        &to_world,
    )
    .unwrap();
    let (_, count) = crop_box(fixed.grid(), &[centre], SNAP_MARGIN_MIN_MM).unwrap();
    assert_eq!(p.fixed.grid().size(), count);
    let mg = *p.moving.grid();
    assert_eq!(mg.spacing(), folded.spacing());
    assert!(mg.size().iter().zip(subject.size()).all(|(a, b)| *a < b));
    for i in [0, mg.num_voxels() / 3, mg.num_voxels() - 1] {
        let w = mg.index_to_point(mg.ijk(i).map(|v| v as f64));
        let q = subject.point_to_index(automatic.apply(w));
        let k = q.map(|v| v.round());
        assert!((0..3).all(|a| (q[a] - k[a]).abs() < 1e-6), "{q:?}");
        let want = source.data()[subject.linear_index(k[0] as usize, k[1] as usize, k[2] as usize)];
        assert_eq!(p.moving.data()[i], want);
    }
}

#[test]
fn a_warped_automatic_crops_the_resampled_subject_in_its_own_lattice() {
    let subject = slicer_grid([20, 22, 24], 1.5, [3.0, -2.0, 1.0], rot_z(10.0));
    let fg = Grid::new([12; 3], [10.0; 3], [-60.0; 3], IDENTITY3).unwrap();
    let field = |d: f64| {
        TransformChain::from_queue(vec![TransformElem::DisplacementField(
            DisplacementField::from_fn(fg, move |_| [d, 0.0, 0.0]),
        )])
    };
    let (automatic, to_world) = (field(0.75), field(-0.75));
    let source = index_coded(subject);
    let fixed = Volume::zeros(Grid::new([80; 3], [1.0; 3], [-40.0; 3], IDENTITY3).unwrap());
    let centre = lps_to_ras(to_world.apply(subject.index_to_point([10.0, 11.0, 12.0])));
    let r = record(vec![corr("p", 4.0, &[centre])], 0.1);
    let p = prepare(
        &r,
        SnapMode::LastCorrection,
        &fixed,
        &source,
        &automatic,
        &to_world,
    )
    .unwrap();
    let hardened = resampled_grid(&subject, &to_world, subject.spacing()).unwrap();
    let (start, count) = crop_box(&hardened, &[centre], SNAP_MARGIN_MIN_MM).unwrap();
    let mg = *p.moving.grid();
    assert_eq!(mg.size(), count);
    assert_eq!(mg.direction(), subject.direction());
    assert_eq!(mg.spacing(), subject.spacing());
    assert!(
        dist(
            mg.origin(),
            hardened.index_to_point(start.map(|v| v as f64))
        ) < 1e-9
    );
    let all = prepare(
        &r,
        SnapMode::AllCorrections,
        &fixed,
        &source,
        &automatic,
        &to_world,
    )
    .unwrap();
    assert_eq!(all.moving.grid().size(), hardened.size());
    assert_eq!(all.fixed.grid().size(), [80; 3]);
}

#[test]
fn last_correction_is_the_last_one_with_points_and_all_takes_every_one() {
    let mut r = record(
        vec![
            corr("a", 15.0, &[[0.0; 3]]),
            corr("b", 15.0, &[[1.0, 0.0, 0.0]]),
            corr("c", 15.0, &[]),
            Correction {
                include: false,
                ..corr("d", 15.0, &[[2.0, 0.0, 0.0]])
            },
        ],
        0.1,
    );
    assert_eq!(affected(&r, SnapMode::LastCorrection), vec![1]);
    assert_eq!(affected(&r, SnapMode::AllCorrections), vec![0, 1]);
    r.corrections.clear();
    assert!(affected(&r, SnapMode::LastCorrection).is_empty());
    let g = grid();
    let v = Volume::zeros(g);
    let none = TransformChain::new();
    let Err(e) = prepare(&r, SnapMode::AllCorrections, &v, &v, &none, &none) else {
        panic!("Snap without corrections must fail");
    };
    assert!(
        e.to_string().contains("Snap needs an included correction"),
        "{e}"
    );
}

#[test]
fn the_moving_image_shows_the_subject_through_the_correction() {
    let g = Grid::new([12, 12, 12], [1.0; 3], [-6.0; 3], IDENTITY3).unwrap();
    let data: Vec<f64> = (0..g.num_voxels())
        .map(|i| {
            let p = g.index_to_point(g.ijk(i).map(|v| v as f64));
            3.0 * p[0] - 2.0 * p[1] + 0.5 * p[2]
        })
        .collect();
    let source = Volume::from_vec(g, data).unwrap();
    let t = [1.0, 2.0, 0.0];
    let s = [2.0, 1.0, 1.0];
    let mut c = corr("p", 15.0, &[t]);
    c.source = vec![s];
    let r = record(vec![c], 0.0);
    let shift = AffineTransform::new(IDENTITY3, [1.0, 0.0, 0.0], [0.0; 3]);
    let back = AffineTransform::new(IDENTITY3, [-1.0, 0.0, 0.0], [0.0; 3]);
    let auto = TransformChain::from_queue(vec![TransformElem::Affine(shift)]);
    let to_world = TransformChain::from_queue(vec![TransformElem::Affine(back)]);
    let p = prepare(
        &r,
        SnapMode::AllCorrections,
        &source,
        &source,
        &auto,
        &to_world,
    )
    .unwrap();
    assert_eq!(p.affected, vec![0]);
    let mg = *p.moving.grid();
    assert_eq!(mg.size(), [12, 12, 12]);
    let q = ras_to_lps(t);
    let idx = mg.point_to_index(q).map(|v| v.round() as usize);
    let got = p.moving.data()[mg.linear_index(idx[0], idx[1], idx[2])];
    let ls = ras_to_lps(s);
    let want = 3.0 * (ls[0] + 1.0) - 2.0 * ls[1] + 0.5 * ls[2];
    assert!((got - want).abs() < 1e-6, "{got} vs {want}");
    let last = prepare(
        &r,
        SnapMode::LastCorrection,
        &source,
        &source,
        &auto,
        &to_world,
    )
    .unwrap();
    assert_eq!(last.fixed.grid().size(), [12, 12, 12]);
}

#[test]
fn snap_moves_the_target_onto_the_template_structure() {
    let c = case("template");
    let far = [-14.0, 12.0, -10.0];
    let ch = changes(
        Frame::Template,
        vec![
            corr("far", 10.0, &[far]),
            corr("blob", 15.0, &[SUBJECT_BLOB]),
        ],
    );
    let images = SnapImages {
        subject: &c.subject,
        template: &c.template,
    };
    let out = snap_with(
        &c.sub,
        &c.opts,
        &ch,
        SnapMode::LastCorrection,
        images,
        None,
        &cpu,
    )
    .unwrap();
    assert_eq!(out.mode, SnapMode::LastCorrection);
    assert_eq!(out.moved.len(), 1);
    let m = &out.moved[0];
    assert_eq!((m.index, m.name.as_str()), (1, "blob"));
    assert_eq!(m.previous_target, vec![SUBJECT_BLOB]);
    let before = dist(SUBJECT_BLOB, TEMPLATE_BLOB);
    let after = dist(m.target[0], TEMPLATE_BLOB);
    assert!(
        after < 0.4 * before,
        "{:?}: {after} mm from the template blob",
        m.target
    );
    assert!(out.grid.iter().all(|n| *n < 32), "{:?}", out.grid);
    let mut applied = ch.clone();
    out.apply(&mut applied);
    assert_eq!(applied.corrections[0], ch.corrections[0]);
    assert_eq!(applied.corrections[1].target, m.target);
    assert_eq!(
        applied.corrections[1].snap,
        Some(json!({"mode": "last_correction", "previous_target": [SUBJECT_BLOB]}))
    );
    let all = snap_with(
        &c.sub,
        &c.opts,
        &ch,
        SnapMode::AllCorrections,
        images,
        None,
        &cpu,
    )
    .unwrap();
    assert_eq!(all.grid, [32, 32, 32]);
    assert_eq!(
        all.moved.iter().map(|m| m.index).collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert!(dist(all.moved[1].target[0], TEMPLATE_BLOB) < 0.4 * before);
    let far_moved = dist(all.moved[0].target[0], far);
    let blob_moved = dist(all.moved[1].target[0], SUBJECT_BLOB);
    assert!(far_moved < 0.5 * blob_moved, "{far_moved} vs {blob_moved}");
}

#[test]
fn snap_in_the_native_frame_moves_the_target_onto_the_subject_structure() {
    let c = case("native");
    let ch = changes(Frame::Native, vec![corr("blob", 15.0, &[TEMPLATE_BLOB])]);
    let out = snap_with(
        &c.sub,
        &c.opts,
        &ch,
        SnapMode::LastCorrection,
        SnapImages {
            subject: &c.subject,
            template: &c.template,
        },
        None,
        &cpu,
    )
    .unwrap();
    let before = dist(SUBJECT_BLOB, TEMPLATE_BLOB);
    let after = dist(out.moved[0].target[0], SUBJECT_BLOB);
    assert!(after < 0.4 * before, "{:?}", out.moved[0].target);
}

#[test]
fn snap_in_the_native_frame_reads_the_template_through_the_automatic_inverse() {
    let shift_ras = [8.0, 0.0, 0.0];
    let c = case_with("native_shift", ras_to_lps(shift_ras));
    let seen: [f64; 3] = std::array::from_fn(|a| TEMPLATE_BLOB[a] - shift_ras[a]);
    let ch = changes(Frame::Native, vec![corr("blob", 15.0, &[seen])]);
    let out = snap_with(
        &c.sub,
        &c.opts,
        &ch,
        SnapMode::LastCorrection,
        SnapImages {
            subject: &c.subject,
            template: &c.template,
        },
        None,
        &cpu,
    )
    .unwrap();
    let before = dist(seen, SUBJECT_BLOB);
    let after = dist(out.moved[0].target[0], SUBJECT_BLOB);
    assert!(before > 3.9);
    assert!(after < 0.4 * before, "{:?}", out.moved[0].target);
}

#[test]
fn snap_on_the_gpu_engine_moves_the_target_like_the_cpu_engine() {
    use crate::reg_backend::RegEngine;
    let engine = match crate::reg_backend::WgpuEngine::create() {
        Ok(e) => e,
        Err(e) => {
            eprintln!("skipped: no GPU ({e})");
            return;
        }
    };
    let gpu = |plan: &StagePlan,
               fixed: &Volume<f64>,
               moving: &Volume<f64>,
               cancel: Option<&AtomicBool>|
     -> PipelineResult<Registered> {
        let out = engine
            .register_stages_cancellable(
                plan,
                std::slice::from_ref(fixed),
                std::slice::from_ref(moving),
                None,
                cancel,
            )
            .map_err(|e| fail(e.to_string()))?;
        Ok(Registered {
            pair: out.pair,
            engine: engine.label(),
        })
    };
    let c = case("gpu");
    let ch = changes(Frame::Template, vec![corr("blob", 15.0, &[SUBJECT_BLOB])]);
    let images = SnapImages {
        subject: &c.subject,
        template: &c.template,
    };
    let on_gpu = snap_with(
        &c.sub,
        &c.opts,
        &ch,
        SnapMode::LastCorrection,
        images,
        None,
        &gpu,
    )
    .unwrap();
    let on_cpu = snap_with(
        &c.sub,
        &c.opts,
        &ch,
        SnapMode::LastCorrection,
        images,
        None,
        &cpu,
    )
    .unwrap();
    let before = dist(SUBJECT_BLOB, TEMPLATE_BLOB);
    let g = on_gpu.moved[0].target[0];
    assert!(dist(g, TEMPLATE_BLOB) < 0.4 * before, "{g:?}");
    assert!(
        dist(g, on_cpu.moved[0].target[0]) < 0.5,
        "{g:?} vs {:?}",
        on_cpu.moved[0].target
    );
}

#[test]
fn a_cancelled_snap_reports_the_cancel_and_changes_nothing() {
    let c = case("cancel");
    let ch = changes(Frame::Template, vec![corr("blob", 15.0, &[SUBJECT_BLOB])]);
    let stop = AtomicBool::new(true);
    let e = snap_with(
        &c.sub,
        &c.opts,
        &ch,
        SnapMode::LastCorrection,
        SnapImages {
            subject: &c.subject,
            template: &c.template,
        },
        Some(&stop),
        &cpu,
    )
    .unwrap_err();
    assert!(matches!(e, PipelineError::Cancelled), "{e}");
    assert!(!derivatives::refinement_record(&c.sub).exists());
}

#[test]
fn a_snap_mark_from_the_view_is_kept_and_an_old_one_follows_its_points() {
    let mut snapped = corr("a", 15.0, &[[1.0, 2.0, 3.0]]);
    snapped.snap = Some(snap_mark(SnapMode::AllCorrections, &[[0.0; 3]]));
    let existing = record(vec![snapped.clone()], 0.1);
    let mut plain = snapped.clone();
    plain.snap = None;
    let kept = merge_changes(
        Some(&existing),
        &changes(Frame::Template, vec![plain.clone()]),
        SPACE,
    );
    assert_eq!(kept.corrections[0].snap, snapped.snap);
    let mut moved = plain.clone();
    moved.target = vec![[0.0; 3]];
    let dropped = merge_changes(
        Some(&existing),
        &changes(Frame::Template, vec![moved.clone()]),
        SPACE,
    );
    assert_eq!(dropped.corrections[0].snap, None);
    let mut carried = moved.clone();
    carried.snap = snapped.snap.clone();
    let stale = merge_changes(
        Some(&existing),
        &changes(Frame::Template, vec![carried]),
        SPACE,
    );
    assert_eq!(stale.corrections[0].snap, None);
    let mut fresh = moved;
    fresh.snap = Some(snap_mark(SnapMode::LastCorrection, &[[1.0, 2.0, 3.0]]));
    let from_view = merge_changes(
        Some(&existing),
        &changes(Frame::Template, vec![fresh.clone()]),
        SPACE,
    );
    assert_eq!(from_view.corrections[0].snap, fresh.snap);
    assert_eq!(from_view.version, RECORD_VERSION);
    assert_eq!(from_view.snapped(), 1);
}

#[test]
fn a_moving_image_finer_than_the_fixed_one_is_resampled_at_the_fixed_spacing() {
    let fine = slicer_grid([60, 64, 68], 0.5, [3.0, -2.0, 1.0], rot_z(10.0));
    let fixed_grid = Grid::new([80; 3], [1.0; 3], [-40.0; 3], IDENTITY3).unwrap();
    assert_eq!(hardened_spacing(&fine, &fixed_grid), [1.0; 3]);
    let coarse = slicer_grid([20, 22, 24], 1.5, [3.0, -2.0, 1.0], rot_z(10.0));
    assert_eq!(hardened_spacing(&coarse, &fixed_grid), [1.5; 3]);
    let (m, t) = (rot_x(20.0), [4.0, -3.0, 2.0]);
    let to_world = ras_affine(m, t);
    let automatic = ras_affine_inverse(m, t);
    let g = resampled_grid(&fine, &to_world, [1.0; 3]).unwrap();
    let same = resampled_grid(&fine, &to_world, fine.spacing()).unwrap();
    assert_eq!(g.direction(), fine.direction());
    for a in 0..3 {
        let span = g.size()[a] as f64;
        let fine_span = same.size()[a] as f64 * 0.5;
        assert!(
            (span - fine_span).abs() <= 1.0,
            "{a}: {span} vs {fine_span}"
        );
    }
    let source = index_coded(fine);
    let fixed = Volume::zeros(fixed_grid);
    let centre = lps_to_ras(to_world.apply(fine.index_to_point([30.0, 32.0, 34.0])));
    let r = record(vec![corr("p", 4.0, &[centre])], 0.1);
    let all = prepare(
        &r,
        SnapMode::AllCorrections,
        &fixed,
        &source,
        &automatic,
        &to_world,
    )
    .unwrap();
    assert_eq!(all.moving.grid().spacing(), [1.0; 3]);
    assert_eq!(all.moving.grid().direction(), fine.direction());
    assert_eq!(all.moving.grid().size(), g.size());
    assert!(all.moving.grid().num_voxels() * 4 < source.grid().num_voxels());
}

#[test]
fn a_correction_below_a_micrometre_counts_as_none_and_keeps_the_fold() {
    let subject = slicer_grid([70, 72, 74], 1.5, [3.0, -2.0, 1.0], rot_z(10.0));
    let (m, t) = (rot_x(20.0), [4.0, -3.0, 2.0]);
    let to_world = ras_affine(m, t);
    let automatic = ras_affine_inverse(m, t);
    let source = index_coded(subject);
    let fixed = Volume::zeros(Grid::new([140; 3], [1.0; 3], [-70.0; 3], IDENTITY3).unwrap());
    let centre = lps_to_ras(to_world.apply(subject.index_to_point([35.0, 36.0, 37.0])));
    let mut c = corr("p", 4.0, &[centre]);
    c.source = vec![[centre[0] + 1e-9, centre[1], centre[2]]];
    let r = record(vec![c.clone()], 0.1);
    assert!(correction_is_zero(&r).unwrap());
    let p = prepare(
        &r,
        SnapMode::AllCorrections,
        &fixed,
        &source,
        &automatic,
        &to_world,
    )
    .unwrap();
    assert_eq!(p.moving.data(), source.data());
    c.source = vec![[centre[0] + 0.01, centre[1], centre[2]]];
    assert!(!correction_is_zero(&record(vec![c], 0.1)).unwrap());
}

#[test]
fn the_snap_memory_check_plans_both_images_and_names_the_snap_remedy() {
    use crate::reg_backend::RegBackend;
    assert_eq!(
        snap_capacity_gate(RegBackend::Wgpu, [8; 3], [8; 3], None),
        Ok(false)
    );
    let roomy = fastwarp_gpu::CapacityCaps {
        max_storage_buffer_binding_size: u64::MAX,
        memory_budget: u64::MAX,
    };
    let need = fastwarp_gpu::plan_capacity_pair([16; 3], [16; 3], 1, &roomy)
        .unwrap()
        .level_total_bytes;
    let just = fastwarp_gpu::CapacityCaps {
        memory_budget: need,
        ..roomy
    };
    assert_eq!(
        snap_capacity_gate(RegBackend::Wgpu, [16; 3], [16; 3], Some(&just)),
        Ok(false)
    );
    assert_eq!(
        snap_capacity_gate(RegBackend::Auto, [16; 3], [40; 3], Some(&just)),
        Ok(true)
    );
    let e = snap_capacity_gate(RegBackend::Wgpu, [16; 3], [40; 3], Some(&just)).unwrap_err();
    assert!(
        e.contains("moving [40, 40, 40]") && e.contains("Last correction"),
        "{e}"
    );
    assert!(!e.contains("--norm-isotropic-mm"), "{e}");
}

#[test]
fn the_correction_field_equals_the_grid_evaluation_slab_by_slab() {
    use fastwarp_reg::landmark::{FitOptions, Landmark, LandmarkField};
    let landmarks: Vec<Landmark> = (0..60)
        .map(|n| {
            let f = n as f64;
            let target = [
                -30.0 + 1.1 * f,
                25.0 * (0.3 * f).sin(),
                18.0 * (0.17 * f).cos(),
            ];
            Landmark {
                target,
                source: [
                    target[0] + 0.8 * (0.5 * f).sin(),
                    target[1] - 0.6,
                    target[2] + 0.4 * (0.2 * f).cos(),
                ],
                radius: 3.0 + (n % 7) as f64,
            }
        })
        .collect();
    let (field, _) = LandmarkField::fit(&landmarks, &FitOptions::new(0.1)).unwrap();
    for grid in [
        slicer_grid([70, 72, 74], 1.5, [3.0, -2.0, 1.0], rot_z(10.0)),
        Grid::new(
            [700, 400, 3],
            [0.2, 0.3, 4.0],
            [-70.0, -60.0, -4.0],
            IDENTITY3,
        )
        .unwrap(),
    ] {
        let ours = correction_on(&field, &grid).unwrap();
        let whole = field.evaluate_grid(&grid).unwrap();
        assert_eq!(ours.grid(), &grid);
        let mut worst = 0.0f64;
        for (o, w) in ours.data().as_chunks::<3>().0.iter().zip(whole.data()) {
            for a in 0..3 {
                worst = worst.max((o[a] as f64 - w[a]).abs());
            }
        }
        let peak = whole
            .data()
            .iter()
            .flatten()
            .fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(peak > 0.1, "{peak}");
        assert!(worst <= 1e-6 * peak.max(1.0), "{worst}");
    }
}

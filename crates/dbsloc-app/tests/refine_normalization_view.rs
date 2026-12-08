// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

#![allow(clippy::unwrap_used, clippy::expect_used)]

use dbsloc_pipeline::norm_refine::{fit_correction, Record};
use dbsloc_viz::warp_refine_app::{CorrectionEdit, RefineFrame, WarpRefinePanel};
use dbsloc_viz::warp_refine_fixture::{write_fixture, Fixture, FixtureOptions, BUMP_CENTRE_RAS};

fn flip(p: [f64; 3]) -> [f64; 3] {
    [-p[0], -p[1], p[2]]
}

fn fixture() -> (tempfile::TempDir, Fixture) {
    let dir = tempfile::tempdir().unwrap();
    let fx = write_fixture(
        dir.path(),
        &FixtureOptions {
            template: None,
            template_t2: None,
            atlas_dir: None,
        },
    )
    .unwrap();
    (dir, fx)
}

fn pipeline_record(edit: &dbsloc_viz::warp_refine_app::RecordEdit) -> Record {
    let mut value = serde_json::to_value(edit).unwrap();
    value
        .as_object_mut()
        .unwrap()
        .insert("version".into(), serde_json::json!(1));
    serde_json::from_value(value).unwrap()
}

fn offsets(centre: [f64; 3]) -> Vec<[f64; 3]> {
    let mut out = Vec::new();
    for dx in [-9.0, -3.5, 0.0, 4.0, 11.0] {
        for dy in [-7.0, 0.0, 6.5] {
            for dz in [-5.5, 0.0, 8.0] {
                out.push([centre[0] + dx, centre[1] + dy, centre[2] + dz]);
            }
        }
    }
    out
}

fn max_gap(
    points: &[[f64; 3]],
    shown: impl Fn([f64; 3]) -> [f64; 3],
    reference: impl Fn([f64; 3]) -> [f64; 3],
) -> f64 {
    points
        .iter()
        .map(|&p| {
            let a = shown(p);
            let b = reference(p);
            (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
        })
        .fold(0.0, f64::max)
}

#[test]
fn template_frame_view_matches_the_saved_composite() {
    let (_d, fx) = fixture();
    let panel = WarpRefinePanel::new(fx.request.clone()).unwrap();
    let record = pipeline_record(panel.record());
    let fit = fit_correction(&fx.forward, &fx.inverse, &record, &fx.template_grid, None).unwrap();
    let points = offsets(BUMP_CENTRE_RAS);
    let gap = max_gap(
        &points,
        |y| panel.shown_point(y),
        |y| flip(fit.forward.apply(flip(y))),
    );
    assert!(
        gap < 0.05,
        "template frame: view and saved composite differ by {gap} mm"
    );
    let moved = max_gap(
        &points,
        |y| panel.shown_point(y),
        |y| panel.automatic_point(y),
    );
    assert!(
        moved > 1.0,
        "the correction should move the view, moved {moved} mm"
    );
}

#[test]
fn native_frame_view_matches_the_saved_composite() {
    let (_d, fx) = fixture();
    let mut request = fx.request.clone();
    let target = flip(fx.forward.apply(flip(BUMP_CENTRE_RAS)));
    let source = [target[0] - 2.5, target[1] + 1.0, target[2] - 1.5];
    let mut record = request.record.clone().unwrap();
    record.frame = RefineFrame::Native;
    record.corrections = vec![CorrectionEdit {
        name: "point_1".into(),
        kind: "point".into(),
        radius_mm: 12.0,
        include: true,
        source: vec![source],
        target: vec![target],
        snap: None,
    }];
    request.frame = RefineFrame::Native;
    request.record = Some(record);
    let anchor = request.anchor_nii.clone().unwrap();
    let panel = WarpRefinePanel::new(request).unwrap();
    let anchor_grid = fastwarp_reg::nifti_io::read_grid(&anchor).unwrap();
    let fit = fit_correction(
        &fx.forward,
        &fx.inverse,
        &pipeline_record(panel.record()),
        &anchor_grid,
        None,
    )
    .unwrap();
    let points = offsets(target);
    let gap = max_gap(
        &points,
        |x| panel.shown_point(x),
        |x| flip(fit.inverse.apply(flip(x))),
    );
    assert!(
        gap < 0.05,
        "native frame: view and saved composite differ by {gap} mm"
    );
    let moved = max_gap(
        &points,
        |x| panel.shown_point(x),
        |x| panel.automatic_point(x),
    );
    assert!(
        moved > 1.0,
        "the correction should move the view, moved {moved} mm"
    );
}

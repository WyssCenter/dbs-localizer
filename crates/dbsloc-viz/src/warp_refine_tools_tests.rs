// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::warp_refine_app::RefineFrame;
use fastwarp_reg::field_ops::VectorField;

fn grid() -> Grid {
    Grid::new(
        [40, 40, 40],
        [2.0; 3],
        [-40.0; 3],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    .unwrap()
}

fn close(a: P3, b: P3, tol: f64) -> bool {
    dist(a, b) <= tol
}

fn corr(name: &str, kind: &str, source: Vec<P3>, target: Vec<P3>) -> CorrectionEdit {
    CorrectionEdit {
        name: name.into(),
        kind: kind.into(),
        radius_mm: 15.0,
        include: true,
        source,
        target,
        snap: None,
    }
}

#[test]
fn rounding_is_half_to_even_like_python() {
    for (x, want) in [
        (0.5, 0.0),
        (1.5, 2.0),
        (2.5, 2.0),
        (-0.5, 0.0),
        (-1.5, -2.0),
        (2.4, 2.0),
        (2.6, 3.0),
        (7.0, 7.0),
    ] {
        assert_eq!(round_half_even(x), want, "{x}");
    }
    assert_eq!(round_to(12.345_6, 2), 12.35);
    assert_eq!(round_to(7.25, 1), 7.3);
}

#[test]
fn resampling_keeps_the_end_by_the_half_step_rule() {
    let a = resample_polyline(&[[0.0; 3], [3.3, 0.0, 0.0]], 1.0);
    let xs: Vec<f64> = a.iter().map(|p| (p[0] * 1e9).round() / 1e9).collect();
    assert_eq!(xs, vec![0.0, 1.0, 2.0, 3.3]);
    let b = resample_polyline(&[[0.0; 3], [2.0, 0.0, 0.0], [2.0, 1.7, 0.0]], 1.0);
    assert_eq!(b.len(), 5);
    assert!(close(b[3], [2.0, 0.85, 0.0], 1e-9));
    assert!(close(b[4], [2.0, 1.7, 0.0], 1e-9));
    assert_eq!(
        resample_polyline(&[[0.0; 3], [0.7, 0.0, 0.0]], 1.0),
        vec![[0.7, 0.0, 0.0]]
    );
    let c = resample_polyline(&[[0.0; 3], [1.2, 0.0, 0.0]], 1.0);
    assert_eq!(c, vec![[0.0; 3], [1.2, 0.0, 0.0]]);
    assert!(resample_polyline(&[], 1.0).is_empty());
}

#[test]
fn the_curve_passes_through_its_control_points() {
    let ctrl = vec![[0.0; 3], [3.0, 1.0, 0.0], [6.0, -1.0, 0.0], [9.0, 0.5, 0.0]];
    let c = curve_points(&ctrl);
    for (k, p) in ctrl.iter().enumerate() {
        assert!(close(c[k * CURVE_SUBDIVISIONS], *p, 1e-12), "{k}");
    }
    let r = resample_curve(&ctrl, 1.0);
    for w in r.windows(2).take(r.len() - 2) {
        assert!(
            (dist(w[0], w[1]) - 1.0).abs() < 0.05,
            "{}",
            dist(w[0], w[1])
        );
    }
    assert_eq!(*r.last().unwrap(), ctrl[3]);
}

#[test]
fn a_count_resample_spaces_points_evenly_along_corners() {
    let p = vec![[0.0; 3], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0]];
    let r = resample_count(&p, 5);
    assert_eq!(r.len(), 5);
    assert!(close(r[1], [1.0, 0.0, 0.0], 1e-9));
    assert!(close(r[2], [2.0, 0.0, 0.0], 1e-9));
    assert!(close(r[3], [2.0, 1.0, 0.0], 1e-9));
    assert!(close(r[4], [2.0, 2.0, 0.0], 1e-9));
    assert_eq!(resample_count(&[[1.0; 3]], 3), vec![[1.0; 3]; 3]);
}

#[test]
fn a_smudge_step_adds_the_pointer_motion_with_a_gaussian_weight() {
    let g = grid();
    let mut w = GridField::zeros(g);
    assert_eq!(smudge_radius_voxels(5.0, &g), 2);
    assert_eq!(smudge_radius_voxels(7.0, &g), 4);
    let prev = [1.0, 2.0, 0.0];
    let cur = [0.0, 0.0, 0.0];
    assert!(smudge_step(&mut w, prev, cur, 10.0));
    let c = g
        .point_to_index(flip_xy(cur))
        .map(|v| round_half_even(v) as usize);
    let at = w.data_mut()[g.linear_index(c[0], c[1], c[2])];
    let d = flip_xy([1.0, 2.0, 0.0]);
    for a in 0..3 {
        assert!((f64::from(at[a]) - d[a]).abs() < 1e-6, "{at:?}");
    }
    let side = w.data_mut()[g.linear_index(c[0] + 5, c[1], c[2])];
    let want = (-0.5f64 * 25.0 / 6.25).exp();
    assert!((f64::from(side[1]) - d[1] * want).abs() < 1e-6, "{side:?}");
    assert!(w.data_mut()[g.linear_index(c[0] + 6, c[1], c[2])] == [0.0; 3]);
    let shown = w.cubic(flip_xy(cur));
    assert!(close(shown, d, 1e-5), "{shown:?}");
    let mut brute = w.clone();
    brute.refresh_active();
    assert_eq!(
        brute.cubic(flip_xy([4.0, 1.0, 0.0])),
        w.cubic(flip_xy([4.0, 1.0, 0.0]))
    );
    let edge = flip_xy(g.index_to_point([1.0, 20.0, 20.0]));
    assert!(!smudge_step(&mut w, cur, edge, 10.0));
    w.clear();
    assert!(w.is_zero());
    assert!(w.data_mut().iter().all(|v| *v == [0.0; 3]));
}

#[test]
fn the_smudge_target_is_the_inverse_of_the_temporary_field() {
    let g = grid();
    let mut w = GridField::zeros(g);
    let mut prev = [-3.0, 1.0, 2.0];
    for k in 1..8 {
        let cur = [-3.0 + 0.7 * f64::from(k), 1.0 + 0.2 * f64::from(k), 2.0];
        assert!(smudge_step(&mut w, prev, cur, 12.0));
        prev = cur;
    }
    for p in [[0.0, 2.0, 2.0], [1.5, 2.5, 3.0], [-2.0, 0.0, 1.0]] {
        let t = invert_point(&w, p);
        let back = through(Some(&w), t);
        assert!(close(back, p, 1e-4), "{back:?} {p:?}");
    }
    assert_eq!(through(None, [1.0, 2.0, 3.0]), [1.0, 2.0, 3.0]);
}

#[test]
fn the_ring_has_twelve_pairs_from_the_horizontal_axis() {
    let (s, t) = ring(
        [1.0, 2.0, 3.0],
        [2.0, 0.0, 0.0],
        [0.0, 0.0, 5.0],
        10.0,
        RingMode::Shrink,
        25.0,
    );
    assert_eq!((s.len(), t.len()), (12, 12));
    assert!(close(s[0], [11.0, 2.0, 3.0], 1e-12));
    assert!(close(t[0], [8.5, 2.0, 3.0], 1e-12));
    assert!(close(s[3], [1.0, 2.0, 13.0], 1e-9));
    for (a, b) in s.iter().zip(&t) {
        assert!((dist(*a, [1.0, 2.0, 3.0]) - 10.0).abs() < 1e-9);
        assert!((dist(*b, [1.0, 2.0, 3.0]) - 7.5).abs() < 1e-9);
    }
    let (_, e) = ring(
        [0.0; 3],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        10.0,
        RingMode::Expand,
        200.0,
    );
    assert!((dist(e[0], [0.0; 3]) - 19.5).abs() < 1e-9);
}

#[test]
fn names_count_up_and_stay_unique() {
    let mut rec = RecordEdit::empty(RefineFrame::Template);
    assert_eq!(next_name(&rec, "smudge"), "smudge_1");
    rec.corrections
        .push(corr("smudge_1", "smudge", vec![[0.0; 3]], vec![[0.0; 3]]));
    rec.corrections
        .push(corr("smudge_3", "smudge", vec![[0.0; 3]], vec![[0.0; 3]]));
    rec.corrections
        .push(corr("smudge_x", "smudge", vec![[0.0; 3]], vec![[0.0; 3]]));
    assert_eq!(next_name(&rec, "smudge"), "smudge_4");
    assert_eq!(next_name(&rec, "fixed point"), "fixed point_1");
    assert_eq!(unique_name(&rec, "DISTAL_STN_left"), "DISTAL_STN_left");
    rec.corrections.push(corr(
        "DISTAL_STN_left",
        "draw",
        vec![[0.0; 3]],
        vec![[0.0; 3]],
    ));
    assert_eq!(unique_name(&rec, "DISTAL_STN_left"), "DISTAL_STN_left_2");
}

fn bump_field(g: &Grid) -> GridField {
    GridField::from_vector_field(&VectorField::from_fn(*g, |p| {
        let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        let s = (-r2 / 200.0).exp();
        [1.5 * s, -0.5 * s, 0.8 * s]
    }))
}

#[test]
fn a_new_correction_has_its_sources_mapped_through_the_current_field() {
    let g = grid();
    let u = bump_field(&g);
    let rec = RecordEdit::empty(RefineFrame::Template);
    let cx = CommitContext {
        radius_mm: 12.345,
        current: Some(&u),
        modifiable: None,
    };
    let s = [2.0, -1.0, 3.0];
    let new = NewCorrection {
        kind: "point",
        name: CorrectionName::Numbered("point"),
        source: vec![s],
        target: vec![[4.0, 0.0, 3.0]],
        undo_current: true,
    };
    let out = prepare(&rec, new.clone(), &cx).unwrap();
    let c = &out.corrections[0];
    assert_eq!(c.name, "point_1");
    assert_eq!(c.radius_mm, 12.3);
    assert!(close(c.source[0], through(Some(&u), s), 1e-12));
    assert!(dist(c.source[0], s) > 0.5);
    assert_eq!(c.target, vec![[4.0, 0.0, 3.0]]);
    let fixed = NewCorrection {
        kind: "fixed",
        name: CorrectionName::Numbered("fixed point"),
        source: vec![s],
        target: vec![s],
        undo_current: false,
    };
    let out = prepare(&out, fixed, &cx).unwrap();
    assert_eq!(out.corrections[1].source, vec![s]);
    assert_eq!(out.corrections[1].name, "fixed point_1");
    let big = CommitContext {
        radius_mm: 80.0,
        current: None,
        modifiable: None,
    };
    assert_eq!(
        prepare(&rec, new.clone(), &big).unwrap().corrections[0].radius_mm,
        RADIUS_MAX_MM
    );
    let bad = NewCorrection {
        target: Vec::new(),
        ..new
    };
    assert!(prepare(&rec, bad, &cx).is_err());
}

#[test]
fn modifiable_corrections_move_earlier_targets_by_the_new_inverse() {
    let g = grid();
    let mut rec = RecordEdit::empty(RefineFrame::Template);
    let t0 = [3.0, 2.0, 1.0];
    rec.corrections
        .push(corr("point_1", "point", vec![[5.0, 2.0, 1.0]], vec![t0]));
    rec.corrections[0].snap = Some(crate::warp_refine_app::SnapMark {
        mode: crate::warp_refine_app::SnapMode::LastCorrection,
        previous_target: vec![[5.0, 2.0, 1.0]],
    });
    let new = NewCorrection {
        kind: "point",
        name: CorrectionName::Numbered("point"),
        source: vec![[1.0, 4.0, 1.0]],
        target: vec![[0.0, 2.0, 1.0]],
        undo_current: true,
    };
    let cx = CommitContext {
        radius_mm: 15.0,
        current: None,
        modifiable: Some(&g),
    };
    let out = prepare(&rec, new.clone(), &cx).unwrap();
    let moved = out.corrections[0].target[0];
    assert!(dist(moved, t0) > 0.1, "{moved:?}");
    let alone = fit_alone(&new.source, &new.target, 15.0, rec.stiffness, &g).unwrap();
    assert!(close(through(Some(&alone), moved), t0, 1e-4));
    assert_eq!(out.corrections[0].source, rec.corrections[0].source);
    assert_eq!(out.corrections[0].snap, None);
    let plain = prepare(
        &rec,
        new,
        &CommitContext {
            modifiable: None,
            ..cx
        },
    )
    .unwrap();
    assert_eq!(plain.corrections[0].target[0], t0);
    assert_eq!(plain.corrections[0].snap, rec.corrections[0].snap);
}

#[test]
fn the_editor_undoes_and_redoes_every_table_edit() {
    let mut rec = RecordEdit::empty(RefineFrame::Template);
    rec.corrections
        .push(corr("point_1", "point", vec![[0.0; 3]], vec![[1.0; 3]]));
    let mut ed = CorrectionsEditor::new(rec.clone());
    assert!(!ed.dirty() && !ed.can_undo() && !ed.can_redo());
    let mut next = rec.clone();
    next.corrections
        .push(corr("point_2", "point", vec![[2.0; 3]], vec![[3.0; 3]]));
    assert!(ed.replace(next));
    assert!(ed.dirty());
    assert!(ed.set_include(0, false));
    assert!(!ed.record().corrections[0].include);
    assert_eq!(ed.rename(1, "  "), Err("A correction needs a name.".into()));
    assert!(ed
        .rename(1, "point_1")
        .unwrap_err()
        .contains("already called point_1"));
    assert_eq!(ed.rename(1, " moved "), Ok(true));
    assert_eq!(ed.record().corrections[1].name, "moved");
    assert_eq!(ed.rename(1, "moved"), Ok(false));
    let r0 = ed.rev();
    for r in [16.0, 17.04, 18.06] {
        ed.set_radius(1, r, true);
    }
    ed.end_gesture();
    assert_eq!(ed.record().corrections[1].radius_mm, 18.1);
    assert!(ed.rev() > r0);
    assert!(ed.undo());
    assert_eq!(ed.record().corrections[1].radius_mm, 15.0);
    assert!(ed.redo());
    assert_eq!(ed.record().corrections[1].radius_mm, 18.1);
    ed.set_radius(1, 2.0, false);
    assert_eq!(ed.record().corrections[1].radius_mm, 2.0);
    ed.set_radius(1, 0.2, false);
    assert_eq!(ed.record().corrections[1].radius_mm, RADIUS_MIN_MM);
    assert_eq!(RADIUS_MIN_MM, 1.0);
    ed.set_stiffness(25.0, false);
    assert_eq!(ed.record().stiffness, STIFFNESS_MAX);
    ed.set_field_spacing(0.1, false);
    assert_eq!(ed.record().field_spacing_mm, FIELD_SPACING_RANGE_MM.0);
    assert!(ed.delete(0));
    assert_eq!(ed.record().corrections.len(), 1);
    assert!(!ed.delete(5));
    assert!(ed.undo());
    assert_eq!(ed.record().corrections.len(), 2);
    assert!(ed.can_redo());
    ed.set_include(1, false);
    assert!(!ed.can_redo());
    while ed.undo() {}
    assert_eq!(ed.record(), &rec);
    assert!(!ed.dirty());
    while ed.redo() {}
    assert!(ed.dirty());
    ed.mark_saved();
    assert!(!ed.dirty());
    ed.set_include(0, true);
    assert!(ed.discard());
    assert!(!ed.dirty());
    assert!(ed.undo());
    assert!(ed.dirty());
}

#[test]
fn the_undo_history_is_bounded() {
    let mut ed = CorrectionsEditor::new(RecordEdit::empty(RefineFrame::Template));
    for k in 0..(UNDO_DEPTH + 20) {
        ed.set_stiffness(
            f64::from(u32::try_from(k % 150).unwrap()) * 0.1 + 0.2,
            false,
        );
    }
    let mut n = 0;
    while ed.undo() {
        n += 1;
    }
    assert_eq!(n, UNDO_DEPTH);
}

#[test]
fn a_drawn_line_is_resampled_once_it_is_longer_than_a_millimetre() {
    let mut line = Vec::new();
    draw_add(&mut line, [0.0; 3]);
    draw_add(&mut line, [0.0; 3]);
    draw_add(&mut line, [0.4, 0.0, 0.0]);
    assert_eq!(line.len(), 2);
    for k in 1..=10 {
        draw_add(&mut line, [0.4 * f64::from(k + 1), 0.0, 0.0]);
    }
    assert!((polyline_length(&line) - 4.4).abs() < 1e-6);
    for w in line.windows(2).take(line.len() - 2) {
        assert!((dist(w[0], w[1]) - 1.0).abs() < 1e-6);
    }
}

fn square(x0: f32, y0: f32, side: f32) -> Vec<Segment> {
    let (x1, y1) = (x0 + side, y0 + side);
    vec![
        [[x1, y1], [x0, y1]],
        [[x0, y0], [x1, y0]],
        [[x0, y1], [x0, y0]],
        [[x1, y0], [x1, y1]],
    ]
}

fn area(poly: &[[f64; 2]], tris: &[[usize; 3]]) -> f64 {
    tris.iter()
        .map(|t| 0.5 * cross2(poly[t[0]], poly[t[1]], poly[t[2]]).abs())
        .sum()
}

#[test]
fn unordered_segments_chain_into_loops_that_triangulate() {
    let loops = chain_segments(&square(0.0, 0.0, 4.0));
    assert_eq!(loops.len(), 1);
    assert_eq!(loops[0].len(), 4);
    let tris = triangulate(&loops[0]);
    assert_eq!(tris.len(), 2);
    assert!((area(&loops[0], &tris) - 16.0).abs() < 1e-9);
    let l_shape = [
        [0.0, 0.0],
        [4.0, 0.0],
        [4.0, 1.0],
        [1.0, 1.0],
        [1.0, 4.0],
        [0.0, 4.0],
    ];
    let tris = triangulate(&l_shape);
    assert_eq!(tris.len(), 4);
    assert!((area(&l_shape, &tris) - 7.0).abs() < 1e-9);
    let mut clockwise = l_shape;
    clockwise.reverse();
    assert!((area(&clockwise, &triangulate(&clockwise)) - 7.0).abs() < 1e-9);
    let mut two = square(0.0, 0.0, 2.0);
    two.extend(square(10.0, 10.0, 2.0));
    assert_eq!(chain_segments(&two).len(), 2);
}

#[test]
fn a_line_snaps_onto_the_nearest_structure_outline() {
    let grid = PaneGrid::axis_aligned(64, 64, [0.0; 3], 1.0);
    let contours = vec![
        (7usize, square(10.0, 10.0, 10.0)),
        (3usize, square(40.0, 40.0, 6.0)),
    ];
    let line: Vec<P3> = (0..5)
        .map(|k| [8.0, 12.0 + 1.5 * f64::from(k), 0.0])
        .collect();
    let snap = snap_to_structure(&line, &grid, &contours).unwrap();
    assert_eq!(snap.structure, 7);
    assert_eq!(snap.points.len(), 5);
    for p in &snap.points {
        assert!((p[0] - 10.0).abs() < 1e-9, "{p:?}");
    }
    assert!(close(snap.points[0], [10.0, 10.0, 0.0], 1e-9) || snap.points[0][1] <= 12.0);
    let gaps: Vec<f64> = snap.points.windows(2).map(|w| dist(w[0], w[1])).collect();
    for g in &gaps {
        assert!((g - gaps[0]).abs() < 1e-9, "{gaps:?}");
    }
    let far: Vec<P3> = vec![[45.0, 37.0, 0.0], [47.0, 37.0, 0.0]];
    assert_eq!(
        snap_to_structure(&far, &grid, &contours).unwrap().structure,
        3
    );
    assert!(snap_to_structure(&line[..1], &grid, &contours).is_none());
    assert!(snap_to_structure(&line, &grid, &[]).is_none());
}

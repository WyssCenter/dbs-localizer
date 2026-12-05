#![allow(clippy::unwrap_used, clippy::needless_range_loop)]
// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: Apache-2.0

//! Dense chain fields, inversion with a residual report and Jacobian statistics.

use fastwarp_reg::dense_field::{
    compose_field, invert_field, jacobian_determinant, jacobian_stats, InversionOptions,
};
use fastwarp_reg::field_ops::VectorField;
use fastwarp_reg::linalg::{mat3_det, mat3_mul_vec, Mat3, Vec3, IDENTITY3};
use fastwarp_reg::mask::MaskVolume;
use fastwarp_reg::transform::{
    read_transform_file, write_transform_file, AffineTransform, DisplacementField, TransformChain,
    TransformElem,
};
use fastwarp_reg::Grid;

fn grid(n: usize, spacing: f64, direction: Mat3) -> Grid {
    let half = 0.5 * (n as f64 - 1.0) * spacing;
    Grid::new([n, n, n], [spacing; 3], [-half, -half, -half], direction).unwrap()
}

fn norm(a: Vec3) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn bump(amplitude: Vec3, sigma: f64) -> impl Fn(Vec3) -> Vec3 + Sync {
    move |p: Vec3| {
        let w = (-(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) / (sigma * sigma)).exp();
        [amplitude[0] * w, amplitude[1] * w, amplitude[2] * w]
    }
}

fn oblique() -> Mat3 {
    let (c, s) = (0.3f64.cos(), 0.3f64.sin());
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}

#[test]
fn composed_field_is_the_point_map_minus_the_point() {
    let g = grid(5, 1.5, oblique());
    let mut chain = TransformChain::new();
    chain.push(TransformElem::Affine(AffineTransform::from_offset(
        [[1.1, 0.1, 0.0], [0.0, 0.9, 0.0], [0.0, 0.0, 1.0]],
        [1.0, -2.0, 0.5],
    )));
    let f = compose_field(&chain, &g).unwrap();
    for idx in 0..g.num_voxels() {
        let [i, j, k] = g.ijk(idx);
        let x = g.index_to_point([i as f64, j as f64, k as f64]);
        let p = chain.apply(x);
        let u = f.get(i, j, k).unwrap();
        for a in 0..3 {
            assert!((u[a] - (p[a] - x[a])).abs() < 1e-5);
        }
    }
}

#[test]
fn smooth_fields_invert_below_the_tolerance() {
    for direction in [IDENTITY3, oblique()] {
        let g = grid(41, 2.0, direction);
        let u = VectorField::from_fn(g, bump([3.0, -2.0, 1.5], 15.0));
        let (v, report) = invert_field(&u, None, &InversionOptions::default()).unwrap();
        assert!(report.converged, "{report:?}");
        assert!(report.max_residual_mm <= 0.01);
        assert!(report.mean_residual_mm <= report.max_residual_mm);
        assert_eq!(report.failed_voxels, 0);
        assert_eq!(report.newton_voxels, 0);
        assert!(report.iterations > 1 && report.iterations < 200);
        for (idx, r) in report.residual_mm.data().iter().enumerate() {
            let [i, j, k] = g.ijk(idx);
            let y = g.index_to_point([i as f64, j as f64, k as f64]);
            let vy = v.data()[idx];
            let back = u
                .interpolate([y[0] + vy[0], y[1] + vy[1], y[2] + vy[2]])
                .unwrap_or([0.0; 3]);
            let want = norm([vy[0] + back[0], vy[1] + back[1], vy[2] + back[2]]);
            assert!((r - want).abs() < 1e-12);
        }
        let centre = g.linear_index(20, 20, 20);
        let vc = v.data()[centre];
        let analytic = bump([3.0, -2.0, 1.5], 15.0);
        let yc = g.index_to_point([20.0, 20.0, 20.0]);
        let uc = analytic([yc[0] + vc[0], yc[1] + vc[1], yc[2] + vc[2]]);
        assert!(norm([vc[0] + uc[0], vc[1] + uc[1], vc[2] + uc[2]]) < 0.05);
    }
}

#[test]
fn the_residual_counts_voxels_that_leave_the_grid() {
    let g = grid(21, 1.0, IDENTITY3);
    let u = VectorField::from_fn(g, |_| [3.0, 0.0, 0.0]);
    let (v, report) = invert_field(&u, None, &InversionOptions::default()).unwrap();
    assert!(!report.converged);
    assert!(report.failed_voxels > 0);
    for (idx, r) in report.residual_mm.data().iter().enumerate() {
        let [i, _, _] = g.ijk(idx);
        if (4..=20).contains(&i) {
            assert!(*r <= 0.01, "voxel {idx}: {r}");
            assert!((v.data()[idx][0] + 3.0).abs() < 0.02);
        }
    }
    let failed = report
        .residual_mm
        .data()
        .iter()
        .filter(|r| **r > 0.1)
        .count();
    assert_eq!(failed, report.failed_voxels);
    assert!(report.failed_voxels <= 4 * 21 * 21);
}

#[test]
fn the_newton_step_lowers_the_residual_of_a_short_iteration() {
    let g = grid(31, 2.0, IDENTITY3);
    let u = VectorField::from_fn(g, bump([4.0, 1.0, -2.0], 12.0));
    let short = |newton_polish| InversionOptions {
        max_iterations: 3,
        newton_polish,
        ..InversionOptions::default()
    };
    let (_, plain) = invert_field(&u, None, &short(false)).unwrap();
    let (_, polished) = invert_field(&u, None, &short(true)).unwrap();
    assert_eq!(plain.iterations, 3);
    assert!(!plain.converged && plain.newton_voxels == 0);
    assert!(polished.newton_voxels > 0 && polished.newton_improved > 0);
    assert!(
        polished.max_residual_mm < 0.5 * plain.max_residual_mm,
        "{} vs {}",
        polished.max_residual_mm,
        plain.max_residual_mm
    );
    assert!(polished.mean_residual_mm < plain.mean_residual_mm);
}

#[test]
fn inversion_refuses_bad_options_and_grids() {
    let g = grid(5, 1.0, IDENTITY3);
    let u = VectorField::zeros(g);
    let bad = InversionOptions {
        max_residual_mm: f64::NAN,
        ..InversionOptions::default()
    };
    assert!(invert_field(&u, None, &bad).is_err());
    let other = VectorField::zeros(grid(6, 1.0, IDENTITY3));
    assert!(invert_field(&u, Some(&other), &InversionOptions::default()).is_err());
    let mut broken = VectorField::zeros(g);
    broken.data_mut()[7] = [f64::NAN, 0.0, 0.0];
    assert!(invert_field(&broken, None, &InversionOptions::default()).is_err());
    assert!(invert_field(&u, Some(&broken), &InversionOptions::default()).is_err());
    assert!(jacobian_stats(&broken, None).is_err());
    let (v, report) = invert_field(&u, None, &InversionOptions::default()).unwrap();
    assert_eq!(report.iterations, 0);
    assert!(report.converged && report.max_residual_mm == 0.0);
    assert!(v.data().iter().all(|x| *x == [0.0; 3]));
}

#[test]
fn affine_fields_have_the_determinant_of_their_matrix() {
    let a: Mat3 = [[1.2, 0.1, 0.0], [-0.05, 0.9, 0.2], [0.0, 0.1, 1.1]];
    for direction in [IDENTITY3, oblique()] {
        let g = Grid::new([9, 7, 8], [1.0, 1.5, 2.0], [-4.0, -5.0, -7.0], direction).unwrap();
        let u = VectorField::from_fn(g, |p| {
            let q = mat3_mul_vec(&a, p);
            [q[0] - p[0], q[1] - p[1], q[2] - p[2]]
        });
        let det = jacobian_determinant(&u).unwrap();
        for d in det.data() {
            assert!((d - mat3_det(&a)).abs() < 1e-12, "{d}");
        }
        let stats = jacobian_stats(&u, None).unwrap();
        assert_eq!(stats.voxels, g.num_voxels());
        assert!(!stats.folds() && stats.compressed_voxels == 0);
        assert!((stats.mean - mat3_det(&a)).abs() < 1e-12);
    }
}

#[test]
fn a_synthetic_fold_is_found_and_measured() {
    let g = Grid::new(
        [41, 21, 21],
        [1.0, 1.0, 1.0],
        [-20.0, -10.0, -10.0],
        IDENTITY3,
    )
    .unwrap();
    let u = VectorField::from_fn(g, |p| {
        let w = (-(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) / 16.0).exp();
        [-3.0 * p[0] * w, 0.0, 0.0]
    });
    let stats = jacobian_stats(&u, None).unwrap();
    assert!(stats.folds());
    assert!(stats.min < 0.0);
    assert!(stats.compressed_voxels >= stats.folded_voxels);
    assert_eq!(stats.folded_volume_mm3, stats.folded_voxels as f64);
    let det = jacobian_determinant(&u).unwrap();
    let centre = g.linear_index(20, 10, 10);
    assert!(
        (det.data()[centre] - (1.0 - 3.0)).abs() < 0.2,
        "{}",
        det.data()[centre]
    );
    let far: Vec<f64> = (0..g.num_voxels())
        .map(|idx| if g.ijk(idx)[0] < 5 { 1.0 } else { 0.0 })
        .collect();
    let mask = MaskVolume::new(g, far).unwrap();
    let outside = jacobian_stats(&u, Some(&mask)).unwrap();
    assert!(!outside.folds());
    assert_eq!(outside.voxels, 5 * 21 * 21);
    let coarse = Grid::new([4, 4, 4], [10.0; 3], [-15.0, -15.0, -15.0], IDENTITY3).unwrap();
    let centre_mask = MaskVolume::new(coarse, vec![1.0; 64]).unwrap();
    let inside = jacobian_stats(&u, Some(&centre_mask)).unwrap();
    assert_eq!(inside.folded_voxels, stats.folded_voxels);
    let tilted = Grid::new([41, 21, 21], [1.0; 3], [-20.0, -10.0, -10.0], oblique()).unwrap();
    let tilted_field = VectorField::from_fn(tilted, |p| {
        let w = (-(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) / 16.0).exp();
        [-3.0 * p[0] * w, 0.0, 0.0]
    });
    let tilted_all = jacobian_stats(&tilted_field, None).unwrap();
    let tilted_inside = jacobian_stats(&tilted_field, Some(&centre_mask)).unwrap();
    assert!(tilted_all.folds());
    assert_eq!(tilted_inside.folded_voxels, tilted_all.folded_voxels);
    assert!(tilted_inside.voxels < tilted_all.voxels);
    let empty = MaskVolume::new(g, vec![0.0; g.num_voxels()]).unwrap();
    assert!(jacobian_stats(&u, Some(&empty)).is_err());
}

#[test]
fn chains_gain_elements_at_either_end_and_round_trip_through_files() {
    let g = grid(6, 2.0, oblique());
    let field = DisplacementField::from_fn(g, |p| [0.1 * p[1], -0.05 * p[0], 0.2]);
    let affine = AffineTransform::from_offset(
        [[1.0, 0.05, 0.0], [0.0, 1.1, 0.0], [0.0, 0.0, 0.95]],
        [2.0, -1.0, 0.5],
    );
    let mut chain = TransformChain::new();
    chain.push(TransformElem::DisplacementField(field.clone()));
    chain.prepend(TransformElem::Affine(affine));
    assert!(matches!(chain.queue()[0], TransformElem::Affine(_)));
    let x = [1.0, 2.0, -1.5];
    let want = affine.apply(field.transform_point(x));
    assert!(
        norm([
            chain.apply(x)[0] - want[0],
            chain.apply(x)[1] - want[1],
            chain.apply(x)[2] - want[2]
        ]) < 1e-12
    );
    let dir = std::env::temp_dir().join(format!("fastwarp_dense_field_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let h5 = dir.join("chain.h5");
    write_transform_file(&h5, &chain).unwrap();
    assert_eq!(read_transform_file(&h5).unwrap(), chain);
    let raw = dir.join("field.nii");
    write_transform_file(
        &raw,
        &TransformChain::from_queue(vec![TransformElem::DisplacementField(field.clone())]),
    )
    .unwrap();
    assert_eq!(read_transform_file(&raw).unwrap().len(), 1);
    let nii = dir.join("field.nii.gz");
    let single = TransformChain::from_queue(vec![TransformElem::DisplacementField(field)]);
    write_transform_file(&nii, &single).unwrap();
    let read = read_transform_file(&nii).unwrap();
    match (read.queue(), single.queue()) {
        ([TransformElem::DisplacementField(a)], [TransformElem::DisplacementField(b)]) => {
            assert!(a.grid().approx_eq(b.grid(), 1e-6));
            assert_eq!(a.data(), b.data());
        }
        _ => panic!("expected one displacement field"),
    }
    let mat = dir.join("affine.mat");
    let linear = TransformChain::from_queue(vec![TransformElem::Affine(affine)]);
    write_transform_file(&mat, &linear).unwrap();
    let back = read_transform_file(&mat).unwrap();
    assert!(
        norm([
            back.apply(x)[0] - affine.apply(x)[0],
            back.apply(x)[1] - affine.apply(x)[1],
            back.apply(x)[2] - affine.apply(x)[2]
        ]) < 1e-12
    );
    assert!(write_transform_file(&dir.join("two.nii"), &chain).is_err());
    assert!(write_transform_file(&dir.join("chain.mat"), &chain).is_err());
    assert!(write_transform_file(&dir.join("chain.txt"), &linear).is_err());
    assert!(write_transform_file(&dir.join("empty.h5"), &TransformChain::new()).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

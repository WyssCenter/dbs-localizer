#![allow(clippy::unwrap_used, clippy::needless_range_loop)]
// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: Apache-2.0

//! Landmark displacement fields: analytic and synthetic cases. Fixtures from a WarpDrive reference
//! run (3D Slicer) are not part of these tests yet.

use std::time::Instant;

use fastwarp_reg::landmark::{
    interaction_grid, FitOptions, Landmark, LandmarkField, Solver, SolverPath, CUTOFF_RADII,
};
use fastwarp_reg::linalg::{mat3_mul_vec, Mat3, Vec3, IDENTITY3};
use fastwarp_reg::Grid;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }

    fn point(&mut self, half: f64) -> Vec3 {
        [
            self.range(-half, half),
            self.range(-half, half),
            self.range(-half, half),
        ]
    }
}

fn lm(target: Vec3, shift: Vec3, radius: f64) -> Landmark {
    Landmark {
        target,
        source: add(target, shift),
        radius,
    }
}

fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn norm(a: Vec3) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn fit(
    landmarks: &[Landmark],
    stiffness: f64,
) -> (LandmarkField, fastwarp_reg::landmark::SolverReport) {
    LandmarkField::fit(landmarks, &FitOptions::new(stiffness)).unwrap()
}

fn spread(rng: &mut Lcg, m: usize, spacing: f64, radius: f64) -> Vec<Landmark> {
    let side = (m as f64).cbrt().ceil() as usize;
    (0..m)
        .map(|i| {
            let (x, y, z) = (i % side, (i / side) % side, i / (side * side));
            let jitter = rng.point(0.1 * spacing);
            let t = add(
                [x as f64 * spacing, y as f64 * spacing, z as f64 * spacing],
                jitter,
            );
            lm(t, rng.point(3.0), radius)
        })
        .collect()
}

#[test]
fn single_landmark_matches_the_closed_form() {
    let t = [12.0, -7.5, 30.0];
    let shift = [1.5, -2.0, 0.75];
    let rho = 15.0;
    let lambda = 0.1;
    let (field, report) = fit(&[lm(t, shift, rho)], lambda);
    let kappa = (std::f64::consts::PI / 2.0).powf(1.5) / rho;
    let scale = 1.0 / (1.0 + 15.0 * kappa * lambda);
    assert_eq!(report.rank, 1);
    for x in [t, [20.0, -7.5, 30.0], [0.0, 0.0, 0.0], [12.0, 50.0, 30.0]] {
        let w = (-(norm(sub(x, t)) / rho).powi(2)).exp();
        let w = if norm(sub(x, t)) > CUTOFF_RADII * rho {
            0.0
        } else {
            w
        };
        let u = field.evaluate(x);
        for a in 0..3 {
            assert!((u[a] - scale * shift[a] * w).abs() < 1e-14, "{x:?}");
        }
    }
}

#[test]
fn equal_radii_without_stiffness_interpolate_the_landmarks() {
    let mut rng = Lcg(1);
    let landmarks = spread(&mut rng, 27, 25.0, 15.0);
    for solver in [Solver::Auto, Solver::PseudoInverse] {
        let options = FitOptions {
            solver,
            ..FitOptions::new(0.0)
        };
        let (field, report) = LandmarkField::fit(&landmarks, &options).unwrap();
        assert_eq!(report.rank, 27);
        let mut worst = 0.0f64;
        for l in &landmarks {
            let u = field.evaluate_exact(l.target);
            worst = worst.max(norm(sub(u, sub(l.source, l.target))));
        }
        assert!(worst < 1e-9, "{solver:?}: {worst}");
        if solver == Solver::Auto {
            assert_eq!(report.path, SolverPath::Cholesky);
        }
    }
}

#[test]
fn unequal_radii_solve_the_system_with_row_radii() {
    let mut rng = Lcg(2);
    let mut landmarks = spread(&mut rng, 8, 20.0, 1.0);
    for l in &mut landmarks {
        l.radius = rng.range(8.0, 30.0);
    }
    let (field, report) = fit(&landmarks, 0.0);
    assert_eq!(report.rank, 8);
    let c = field.coefficients();
    let mut row_fit = 0.0f64;
    let mut interpolation = 0.0f64;
    for lk in &landmarks {
        let mut v = [0.0; 3];
        for (j, lj) in landmarks.iter().enumerate() {
            let w = (-(norm(sub(lk.target, lj.target)) / lk.radius).powi(2)).exp();
            for a in 0..3 {
                v[a] += c[j][a] * w;
            }
        }
        let d = sub(lk.source, lk.target);
        row_fit = row_fit.max(norm(sub(v, d)));
        interpolation = interpolation.max(norm(sub(field.evaluate_exact(lk.target), d)));
    }
    assert!(row_fit < 1e-9, "{row_fit}");
    assert!(interpolation > 1e-3, "{interpolation}");
}

#[test]
fn field_does_not_depend_on_landmark_order() {
    let mut rng = Lcg(3);
    let landmarks = spread(&mut rng, 40, 12.0, 15.0);
    let mut shuffled = landmarks.clone();
    for i in (1..shuffled.len()).rev() {
        let j = (rng.next() * (i + 1) as f64) as usize;
        shuffled.swap(i, j);
    }
    let (a, _) = fit(&landmarks, 0.1);
    let (b, _) = fit(&shuffled, 0.1);
    for _ in 0..200 {
        let x = add(rng.point(40.0), [18.0; 3]);
        assert!(norm(sub(a.evaluate(x), b.evaluate(x))) < 1e-10);
    }
}

#[test]
fn field_is_translation_invariant() {
    let mut rng = Lcg(4);
    let landmarks = spread(&mut rng, 30, 12.0, 12.0);
    let delta = [37.5, -12.25, 101.0];
    let moved: Vec<Landmark> = landmarks
        .iter()
        .map(|l| Landmark {
            target: add(l.target, delta),
            source: add(l.source, delta),
            radius: l.radius,
        })
        .collect();
    let (a, _) = fit(&landmarks, 0.5);
    let (b, _) = fit(&moved, 0.5);
    for _ in 0..200 {
        let x = add(rng.point(40.0), [15.0; 3]);
        assert!(norm(sub(a.evaluate(x), b.evaluate(add(x, delta)))) < 1e-9);
    }
}

#[test]
fn field_commutes_with_rotations_and_reflections() {
    let mut rng = Lcg(5);
    let landmarks = spread(&mut rng, 30, 12.0, 14.0);
    let (c, s) = (0.4f64.cos(), 0.4f64.sin());
    let rotation: Mat3 = [
        [c, -s, 0.0],
        [s * 0.6, c * 0.6, -0.8],
        [s * 0.8, c * 0.8, 0.6],
    ];
    let mirror: Mat3 = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let (a, _) = fit(&landmarks, 0.2);
    for m in [rotation, mirror] {
        let moved: Vec<Landmark> = landmarks
            .iter()
            .map(|l| Landmark {
                target: mat3_mul_vec(&m, l.target),
                source: mat3_mul_vec(&m, l.source),
                radius: l.radius,
            })
            .collect();
        let (b, _) = fit(&moved, 0.2);
        for _ in 0..200 {
            let x = add(rng.point(40.0), [15.0; 3]);
            let want = mat3_mul_vec(&m, a.evaluate(x));
            assert!(norm(sub(b.evaluate(mat3_mul_vec(&m, x)), want)) < 1e-9);
        }
    }
}

#[test]
fn stiffness_limits() {
    let mut rng = Lcg(6);
    let landmarks = spread(&mut rng, 20, 15.0, 15.0);
    let misfit = |field: &LandmarkField| {
        landmarks
            .iter()
            .map(|l| norm(sub(field.evaluate_exact(l.target), sub(l.source, l.target))).powi(2))
            .sum::<f64>()
    };
    let (exact, _) = fit(&landmarks, 0.0);
    assert!(misfit(&exact).sqrt() < 1e-9);
    let (tiny, _) = fit(&landmarks, 1e-9);
    assert!(misfit(&tiny).sqrt() < 1e-6);
    let mut previous = 0.0f64;
    for lambda in [0.0, 0.1, 1.0, 5.0, 20.0, 1e3] {
        let (field, _) = fit(&landmarks, lambda);
        let m = misfit(&field);
        assert!(
            m >= previous * (1.0 - 1e-9),
            "lambda {lambda}: {m} < {previous}"
        );
        previous = m;
    }
    let (stiff, _) = fit(&landmarks, 1e9);
    let largest = stiff
        .coefficients()
        .iter()
        .map(|c| norm(*c))
        .fold(0.0f64, f64::max);
    assert!(largest < 1e-6, "{largest}");
}

#[test]
fn cutoff_error_stays_below_its_bound() {
    let mut rng = Lcg(7);
    let landmarks = spread(&mut rng, 64, 4.0, 6.0);
    let (field, _) = fit(&landmarks, 0.0);
    let bound = field.cutoff_error_bound();
    let total: f64 = field.coefficients().iter().map(|c| norm(*c)).sum();
    assert!(bound <= 1.2e-7 * total);
    let mut worst = 0.0f64;
    for _ in 0..4000 {
        let x = add(rng.point(45.0), [6.0; 3]);
        worst = worst.max(norm(sub(field.evaluate(x), field.evaluate_exact(x))));
    }
    assert!(worst <= bound, "{worst} > {bound}");
    let rho = 6.0;
    let shift = [1.0, -2.0, 0.5];
    let (single, _) = fit(&[lm([0.0; 3], shift, rho)], 0.0);
    let outside = CUTOFF_RADII * rho * (1.0 + 1e-6);
    let x = [outside, 0.0, 0.0];
    let tail = (-(outside / rho).powi(2)).exp();
    assert_eq!(single.evaluate(x), [0.0; 3]);
    let exact = single.evaluate_exact(x);
    for a in 0..3 {
        assert!((exact[a] - shift[a] * tail).abs() <= 1e-12 * tail);
    }
    assert!(norm(exact) <= single.cutoff_error_bound());
    let inside = [CUTOFF_RADII * rho * (1.0 - 1e-6), 0.0, 0.0];
    assert_eq!(single.evaluate(inside), single.evaluate_exact(inside));
}

fn parity(field: &LandmarkField, grid: &Grid) -> f64 {
    let values = field.evaluate_grid(grid).unwrap();
    let points: Vec<Vec3> = (0..grid.num_voxels())
        .map(|l| {
            let [i, j, k] = grid.ijk(l);
            grid.index_to_point([i as f64, j as f64, k as f64])
        })
        .collect();
    let at_points = field.evaluate_points(&points);
    let mut worst = 0.0f64;
    for (l, p) in points.iter().enumerate() {
        let single = field.evaluate(*p);
        assert_eq!(single, at_points[l]);
        worst = worst.max(norm(sub(values.data()[l], single)));
    }
    worst
}

#[test]
fn grid_evaluation_matches_point_evaluation() {
    let mut rng = Lcg(8);
    let mut landmarks = spread(&mut rng, 60, 6.0, 1.0);
    for l in &mut landmarks {
        l.radius = rng.range(3.0, 9.0);
    }
    let (field, _) = fit(&landmarks, 0.1);
    let (c, s) = (0.3f64.cos(), 0.3f64.sin());
    let oblique = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
    let sheared = [[1.0, 0.2, 0.0], [0.0, 1.0, 0.1], [0.0, 0.0, 1.0]];
    for dir in [IDENTITY3, oblique, sheared] {
        let grid = Grid::new([37, 29, 33], [1.1, 0.9, 1.3], [-12.0, -6.0, -9.0], dir).unwrap();
        let worst = parity(&field, &grid);
        assert!(worst < 1e-12, "{dir:?}: {worst}");
    }
    let thin = Grid::new([1, 23, 17], [1.0, 0.8, 1.2], [5.0, -6.0, -9.0], oblique).unwrap();
    assert!(parity(&field, &thin) < 1e-12);
    let far = Grid::new([9, 9, 9], [1.0; 3], [500.0, 0.0, 0.0], IDENTITY3).unwrap();
    let values = field.evaluate_grid(&far).unwrap();
    assert!(values.data().iter().all(|v| *v == [0.0; 3]));
}

#[test]
fn duplicate_landmarks_use_the_pseudo_inverse() {
    let mut rng = Lcg(9);
    let mut landmarks = spread(&mut rng, 10, 20.0, 15.0);
    let first = landmarks[0];
    landmarks.push(first);
    let (field, report) = fit(&landmarks, 0.0);
    assert_eq!(report.path, SolverPath::PseudoInverse);
    assert_eq!(report.rank, 10);
    assert_eq!(report.dropped_singular_values.len(), 1);
    assert!(report.condition.is_infinite() || report.condition > 1e12);
    for l in &landmarks {
        assert!(norm(sub(field.evaluate_exact(l.target), sub(l.source, l.target))) < 1e-8);
    }
    let mut conflicting = landmarks.clone();
    conflicting[10].source = add(first.target, [0.0, 4.0, 0.0]);
    let (field, report) = fit(&conflicting, 0.0);
    assert_eq!(report.rank, 10);
    let mean = [
        0.5 * (first.source[0] - first.target[0]),
        0.5 * (first.source[1] - first.target[1] + 4.0),
        0.5 * (first.source[2] - first.target[2]),
    ];
    assert!(norm(sub(field.evaluate_exact(first.target), mean)) < 1e-8);
}

#[test]
fn ill_conditioned_paths_fall_back_to_the_pseudo_inverse() {
    let landmarks: Vec<Landmark> = (0..200)
        .map(|i| {
            let s = i as f64 * 0.5;
            lm([s, 5.0 * (s * 0.05).sin(), 0.0], [1.0, 0.5, 0.0], 15.0)
        })
        .collect();
    let (field, report) = fit(&landmarks, 0.1);
    assert_eq!(report.path, SolverPath::PseudoInverse);
    assert!(report.cholesky_rejected.is_some());
    assert!(report.rank < 200);
    assert_eq!(report.rank + report.dropped_singular_values.len(), 200);
    assert!(report
        .dropped_singular_values
        .iter()
        .all(|s| *s <= report.singular_value_cutoff));
    assert!(report.smallest_singular_value <= report.singular_value_cutoff);
    let u = field.evaluate([50.0, 0.0, 0.0]);
    assert!(u.iter().all(|v| v.is_finite()));
    let (forced, _) = LandmarkField::fit(
        &landmarks,
        &FitOptions {
            solver: Solver::PseudoInverse,
            ..FitOptions::new(0.1)
        },
    )
    .unwrap();
    assert_eq!(forced, field);
}

#[test]
fn cholesky_and_pseudo_inverse_agree_on_well_conditioned_systems() {
    let mut rng = Lcg(10);
    let landmarks = spread(&mut rng, 64, 10.0, 12.0);
    let (a, ra) = fit(&landmarks, 1.0);
    let (b, rb) = LandmarkField::fit(
        &landmarks,
        &FitOptions {
            solver: Solver::PseudoInverse,
            ..FitOptions::new(1.0)
        },
    )
    .unwrap();
    assert_eq!(ra.path, SolverPath::Cholesky);
    assert_eq!(rb.path, SolverPath::PseudoInverse);
    assert!(
        (ra.condition / rb.condition - 1.0).abs() < 1e-3,
        "{} vs {}",
        ra.condition,
        rb.condition
    );
    for (ca, cb) in a.coefficients().iter().zip(b.coefficients()) {
        assert!(norm(sub(*ca, *cb)) < 1e-10 * (1.0 + norm(*cb)));
    }
}

#[test]
fn no_landmarks_give_the_zero_field_and_bad_input_is_refused() {
    let (field, report) = fit(&[], 0.1);
    assert_eq!(report.path, SolverPath::Empty);
    assert_eq!(field.evaluate([1.0, 2.0, 3.0]), [0.0; 3]);
    let grid = Grid::new([4, 4, 4], [1.0; 3], [0.0; 3], IDENTITY3).unwrap();
    assert!(field
        .evaluate_grid(&grid)
        .unwrap()
        .data()
        .iter()
        .all(|v| *v == [0.0; 3]));
    let good = lm([0.0; 3], [1.0, 0.0, 0.0], 10.0);
    for bad in [
        Landmark {
            radius: 0.0,
            ..good
        },
        Landmark {
            radius: f64::NAN,
            ..good
        },
        Landmark {
            target: [f64::INFINITY, 0.0, 0.0],
            ..good
        },
    ] {
        assert!(LandmarkField::fit(&[good, bad], &FitOptions::new(0.1)).is_err());
    }
    assert!(LandmarkField::fit(&[good], &FitOptions::new(-1.0)).is_err());
    let options = FitOptions {
        singular_value_cutoff: f64::NAN,
        ..FitOptions::new(0.1)
    };
    assert!(LandmarkField::fit(&[good], &options).is_err());
}

fn performance_case(radius: f64, mixed: bool, direction: Mat3) -> (f64, f64, f64, SolverPath) {
    let mut rng = Lcg(11);
    let template = Grid::new([197, 233, 189], [1.0; 3], [-98.0, -134.0, -72.0], direction).unwrap();
    let grid = interaction_grid(&template, 2.0).unwrap();
    let mut landmarks = Vec::with_capacity(500);
    for path in 0..5 {
        let start = rng.point(40.0);
        let dir = rng.point(1.0);
        for i in 0..60 {
            let s = i as f64 * 0.8;
            let t = add(
                start,
                [dir[0] * s, dir[1] * s + 3.0 * (s * 0.1).sin(), dir[2] * s],
            );
            let r = if mixed { rng.range(5.0, 50.0) } else { radius };
            landmarks.push(lm(t, [0.5 + 0.1 * path as f64, -1.0, 0.8], r));
        }
    }
    while landmarks.len() < 500 {
        let r = if mixed { rng.range(5.0, 50.0) } else { radius };
        landmarks.push(lm(rng.point(60.0), rng.point(3.0), r));
    }
    let start = Instant::now();
    let (field, report) = fit(&landmarks, 0.1);
    let fit_s = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let values = field.evaluate_grid(&grid).unwrap();
    let grid_s = start.elapsed().as_secs_f64();
    assert_eq!(values.data().len(), grid.num_voxels());
    let points: Vec<Vec3> = (0..512 * 512)
        .map(|i| {
            [
                (i % 512) as f64 * 0.3 - 76.0,
                (i / 512) as f64 * 0.3 - 76.0,
                4.0,
            ]
        })
        .collect();
    let start = Instant::now();
    let _ = field.evaluate_points(&points);
    let points_s = start.elapsed().as_secs_f64();
    eprintln!(
        "landmark performance: M = 500, radius {}, grid {:?} at 2 mm{}: fit {:.3} s ({:?}, rank {}), grid {:.3} s, total {:.3} s; 512x512 points {:.3} s",
        if mixed { "5-50 mm".to_string() } else { format!("{radius} mm") },
        grid.size(),
        if direction == IDENTITY3 { "" } else { ", oblique" },
        fit_s,
        report.path,
        report.rank,
        grid_s,
        fit_s + grid_s,
        points_s,
    );
    (fit_s, grid_s, points_s, report.path)
}

#[test]
#[ignore = "timing; run with --release -- --ignored"]
fn refit_and_interaction_grid_meet_the_time_budget() {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    eprintln!("landmark performance: {threads} threads");
    let (c, s) = (0.2f64.cos(), 0.2f64.sin());
    let oblique: Mat3 = [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]];
    for (radius, mixed, direction) in [
        (15.0, false, IDENTITY3),
        (50.0, false, IDENTITY3),
        (0.0, true, IDENTITY3),
        (50.0, false, oblique),
    ] {
        let (fit_s, grid_s, _, _) = performance_case(radius, mixed, direction);
        if !cfg!(debug_assertions) {
            assert!(
                fit_s + grid_s <= 0.5,
                "refit + grid took {:.3} s",
                fit_s + grid_s
            );
        }
    }
}

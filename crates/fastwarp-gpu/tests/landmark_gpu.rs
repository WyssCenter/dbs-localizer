#![allow(clippy::unwrap_used, clippy::expect_used)]
// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: Apache-2.0

use std::time::Instant;

use fastwarp_gpu::{BackendSelect, GpuContext, GpuError, GpuLandmarkEval};
use fastwarp_reg::field_ops::VectorField;
use fastwarp_reg::landmark::{interaction_grid, FitOptions, Landmark, LandmarkField};
use fastwarp_reg::linalg::{Mat3, Vec3, IDENTITY3};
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

    fn point(&mut self, scale: f64) -> Vec3 {
        [
            self.range(-scale, scale),
            self.range(-scale, scale),
            self.range(-scale, scale),
        ]
    }
}

fn require_adapter() -> bool {
    fastwarp_gpu::device::env_var("FASTWARP_GPU_REQUIRE_ADAPTER")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

fn skip_or_panic(e: GpuError) {
    match e {
        GpuError::NoAdapter(why) => {
            if require_adapter() {
                panic!("no GPU adapter with FASTWARP_GPU_REQUIRE_ADAPTER set: {why}");
            }
            eprintln!("skip: no adapter ({why})");
        }
        e => panic!("device creation failed: {e}"),
    }
}

fn context() -> Option<GpuContext> {
    match GpuContext::new(&BackendSelect::from_env().unwrap_or_default()) {
        Ok(c) => {
            eprintln!(
                "using adapter {} ({}, {})",
                c.info.name, c.info.backend, c.info.device_type
            );
            Some(c)
        }
        Err(e) => {
            skip_or_panic(e);
            None
        }
    }
}

fn oblique() -> Mat3 {
    let (c, s) = (0.2f64.cos(), 0.2f64.sin());
    [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
}

fn template(direction: Mat3) -> Grid {
    Grid::new([197, 233, 189], [1.0; 3], [-98.0, -134.0, -72.0], direction).unwrap()
}

fn plane(direction: Mat3) -> Grid {
    Grid::new([512, 512, 1], [0.3; 3], [-76.0, -76.0, 4.0], direction).unwrap()
}

fn landmarks(radius: Option<f64>, seed: u64) -> Vec<Landmark> {
    let mut rng = Lcg(seed);
    let radius_of = |rng: &mut Lcg| radius.unwrap_or_else(|| rng.range(5.0, 50.0));
    let mut out = Vec::with_capacity(500);
    for path in 0..5 {
        let start = rng.point(40.0);
        let dir = rng.point(1.0);
        for i in 0..60 {
            let s = i as f64 * 0.8;
            let target = [
                start[0] + dir[0] * s,
                start[1] + dir[1] * s + 3.0 * (s * 0.1).sin(),
                start[2] + dir[2] * s,
            ];
            let shift = [0.5 + 0.1 * path as f64, -1.0, 0.8];
            out.push(Landmark {
                target,
                source: [
                    target[0] + shift[0],
                    target[1] + shift[1],
                    target[2] + shift[2],
                ],
                radius: radius_of(&mut rng),
            });
        }
    }
    while out.len() < 500 {
        let target = rng.point(60.0);
        let shift = rng.point(3.0);
        out.push(Landmark {
            target,
            source: [
                target[0] + shift[0],
                target[1] + shift[1],
                target[2] + shift[2],
            ],
            radius: radius_of(&mut rng),
        });
    }
    out
}

fn fit_with(landmarks: &[Landmark], stiffness: f64) -> LandmarkField {
    LandmarkField::fit(landmarks, &FitOptions::new(stiffness))
        .unwrap()
        .0
}

fn fit(landmarks: &[Landmark]) -> LandmarkField {
    fit_with(landmarks, 0.1)
}

fn largest_difference(a: &VectorField, b: &VectorField) -> (f64, f64) {
    assert_eq!(a.data().len(), b.data().len());
    let mut diff = 0.0f64;
    let mut top = 0.0f64;
    for (x, y) in a.data().iter().zip(b.data()) {
        let d = ((x[0] - y[0]).powi(2) + (x[1] - y[1]).powi(2) + (x[2] - y[2]).powi(2)).sqrt();
        diff = diff.max(d);
        top = top.max((y[0] * y[0] + y[1] * y[1] + y[2] * y[2]).sqrt());
    }
    (diff, top)
}

fn check(name: &str, ctx: &GpuContext, eval: &GpuLandmarkEval, field: &LandmarkField, grid: &Grid) {
    let cpu = field.evaluate_grid(grid).unwrap();
    let gpu = eval.evaluate_grid(ctx, field, grid).unwrap();
    assert_eq!(gpu.grid().size(), grid.size(), "{name}: size");
    let (diff, top) = largest_difference(&gpu, &cpu);
    eprintln!(
        "{name}: {} landmarks on {:?}: GPU {diff:.2e} mm from the CPU (largest displacement {top:.3} mm)",
        field.len(),
        grid.size()
    );
    assert!(diff <= 1e-5, "{name}: GPU {diff} mm from the CPU");
}

#[test]
fn gpu_grid_evaluation_matches_the_cpu() {
    let Some(ctx) = context() else { return };
    let eval = GpuLandmarkEval::new(&ctx).unwrap();
    let straight = interaction_grid(&template(IDENTITY3), 2.0).unwrap();
    let tilted = interaction_grid(&template(oblique()), 2.0).unwrap();
    check(
        "15 mm",
        &ctx,
        &eval,
        &fit(&landmarks(Some(15.0), 11)),
        &straight,
    );
    check(
        "50 mm",
        &ctx,
        &eval,
        &fit(&landmarks(Some(50.0), 12)),
        &straight,
    );
    check(
        "5-50 mm, oblique",
        &ctx,
        &eval,
        &fit(&landmarks(None, 13)),
        &tilted,
    );
    check(
        "15 mm, stiffness 0",
        &ctx,
        &eval,
        &fit_with(&landmarks(Some(15.0), 15), 0.0),
        &straight,
    );
    check(
        "512x512 plane",
        &ctx,
        &eval,
        &fit(&landmarks(Some(15.0), 14)),
        &plane(oblique()),
    );
    let sheared = Grid::new(
        [21, 17, 3],
        [1.5, 2.0, 2.5],
        [-20.0, -15.0, -3.0],
        [[1.0, 0.3, 0.0], [0.0, 1.0, 0.2], [0.1, 0.0, 1.0]],
    )
    .unwrap();
    let mut rng = Lcg(21);
    let outside: Vec<Landmark> = (0..40)
        .map(|_| {
            let target = rng.point(45.0);
            let shift = rng.point(2.0);
            Landmark {
                target,
                source: [
                    target[0] + shift[0],
                    target[1] + shift[1],
                    target[2] + shift[2],
                ],
                radius: rng.range(3.0, 12.0),
            }
        })
        .collect();
    let outside = fit(&outside);
    assert!(!GpuLandmarkEval::runs_on_device(&outside, &sheared));
    check(
        "sheared (CPU), thin, landmarks outside",
        &ctx,
        &eval,
        &outside,
        &sheared,
    );
    let nearly = Grid::new(
        [40, 36, 3],
        [1.5, 2.0, 2.5],
        [-30.0, -35.0, -3.0],
        [[1.0, 2e-6, 0.0], [0.0, 1.0, -3e-6], [1e-6, 0.0, 1.0]],
    )
    .unwrap();
    assert!(GpuLandmarkEval::runs_on_device(&outside, &nearly));
    check(
        "nearly orthogonal, thin, landmarks outside",
        &ctx,
        &eval,
        &outside,
        &nearly,
    );
    let zero = eval
        .evaluate_grid(&ctx, &LandmarkField::empty(), &sheared)
        .unwrap();
    assert!(zero.data().iter().all(|v| *v == [0.0; 3]));
}

#[test]
fn gpu_grid_evaluation_runs_in_slabs_under_the_webgpu_default_limits() {
    let field = fit(&landmarks(Some(10.0), 31)[..60]);
    let grid = Grid::new(
        [240, 240, 200],
        [1.0; 3],
        [-120.0, -120.0, -100.0],
        IDENTITY3,
    )
    .unwrap();
    let sel = BackendSelect::from_env().unwrap_or_default();
    let gpu = match GpuContext::new_with_webgpu_default_limits(&sel, |ctx| {
        assert!(
            3 * 4 * grid.num_voxels() as u64 > ctx.device.limits().max_storage_buffer_binding_size,
            "the grid must need more than one slab"
        );
        GpuLandmarkEval::new(&ctx)?.evaluate_grid(&ctx, &field, &grid)
    }) {
        Ok(v) => v,
        Err(e) => return skip_or_panic(e),
    };
    let plane = 240 * 240;
    let picked: Vec<usize> = (0..grid.num_voxels())
        .filter(|v| v % 101 == 0 || (176..200).contains(&(v / plane)))
        .collect();
    let points: Vec<Vec3> = picked
        .iter()
        .map(|&v| {
            let [i, j, k] = grid.ijk(v);
            grid.index_to_point([i as f64, j as f64, k as f64])
        })
        .collect();
    let cpu = field.evaluate_points(&points);
    let mut diff = 0.0f64;
    for (&v, c) in picked.iter().zip(&cpu) {
        let g = gpu.data()[v];
        diff = diff
            .max(((g[0] - c[0]).powi(2) + (g[1] - c[1]).powi(2) + (g[2] - c[2]).powi(2)).sqrt());
    }
    eprintln!(
        "240x240x200 in slabs: GPU {diff:.2e} mm from the CPU at {} voxels",
        picked.len()
    );
    assert!(diff <= 1e-5, "GPU {diff} mm from the CPU");
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn seconds(runs: usize, mut f: impl FnMut()) -> f64 {
    median(
        (0..runs)
            .map(|_| {
                let t = Instant::now();
                f();
                t.elapsed().as_secs_f64()
            })
            .collect(),
    )
}

#[test]
#[ignore = "timing; run with --release -- --ignored"]
fn gpu_grid_evaluation_meets_the_time_budget() {
    let Some(ctx) = context() else { return };
    let eval = GpuLandmarkEval::new(&ctx).unwrap();
    let grid = interaction_grid(&template(IDENTITY3), 2.0).unwrap();
    let preview = plane(oblique());
    for (label, radius, seed) in [
        ("15 mm", Some(15.0), 11),
        ("50 mm", Some(50.0), 12),
        ("5-50 mm", None, 13),
    ] {
        let lms = landmarks(radius, seed);
        let field = fit(&lms);
        let fit_s = seconds(3, || drop(fit(&lms)));
        eval.evaluate_grid(&ctx, &field, &grid).unwrap();
        let cpu_grid = seconds(3, || drop(field.evaluate_grid(&grid).unwrap()));
        let gpu_grid = seconds(5, || drop(eval.evaluate_grid(&ctx, &field, &grid).unwrap()));
        let cpu_plane = seconds(3, || drop(field.evaluate_grid(&preview).unwrap()));
        let gpu_plane = seconds(5, || {
            drop(eval.evaluate_grid(&ctx, &field, &preview).unwrap())
        });
        eprintln!(
            "landmark grid on the GPU: M = 500, radius {label}: fit {fit_s:.3} s; grid {:?} at 2 mm \
             CPU {cpu_grid:.4} s, GPU {gpu_grid:.4} s; 512x512 plane CPU {cpu_plane:.4} s, GPU \
             {gpu_plane:.4} s (medians, GPU times include the tile lists, upload and readback)",
            grid.size()
        );
        if radius == Some(15.0) && !cfg!(debug_assertions) {
            assert!(
                fit_s + gpu_grid <= 0.1,
                "refit + GPU grid took {:.3} s",
                fit_s + gpu_grid
            );
            assert!(gpu_plane <= 0.033, "GPU plane took {gpu_plane:.4} s");
        }
    }
}

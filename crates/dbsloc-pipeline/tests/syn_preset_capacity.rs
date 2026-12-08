// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

#![allow(clippy::unwrap_used)]

use dbsloc_pipeline::ants_argv::SynSchedule;
use dbsloc_pipeline::options::SynPreset;
use fastwarp_gpu::{plan_capacity_syn, BackendSelect, CapacityCaps, GpuError, WgpuBackend};
use fastwarp_reg::linalg::IDENTITY3;
use fastwarp_reg::recipe::SynRecipe;
use fastwarp_reg::syn::{run_syn, SynChannel, SynOptions};
use fastwarp_reg::{AffineTransform, Grid, Volume};

const N: usize = 96;

fn backend() -> Option<WgpuBackend> {
    match WgpuBackend::new(&BackendSelect::from_env().unwrap_or_default()) {
        Ok(b) => Some(b),
        Err(GpuError::NoAdapter(why)) => {
            eprintln!("skip: no adapter ({why})");
            None
        }
        Err(e) => panic!("backend creation failed: {e}"),
    }
}

fn image(shift: f64, contrast: fn(f64) -> f64) -> Volume<f64> {
    let grid = Grid::new([N; 3], [1.0; 3], [0.0; 3], IDENTITY3).unwrap();
    let c = (N as f64 - 1.0) / 2.0;
    let blobs = [
        ([0.0, 0.0, 0.0], 18.0, 1.0),
        ([12.0, 6.0, -4.0], 7.0, 0.8),
        ([-10.0, 9.0, 8.0], 9.0, 0.6),
    ];
    let data = (0..grid.num_voxels())
        .map(|lin| {
            let [i, j, k] = grid.ijk(lin);
            let p = [i as f64 - c - shift, j as f64 - c, k as f64 - c];
            let v: f64 = blobs
                .iter()
                .map(|(b, s, a)| {
                    let d2: f64 = (0..3).map(|x| (p[x] - b[x]).powi(2)).sum();
                    a * (-d2 / (2.0 * s * s)).exp()
                })
                .sum();
            contrast(v)
        })
        .collect();
    Volume::from_vec(grid, data).unwrap()
}

fn peak(recipe: &SynRecipe, channels: usize) -> Option<u64> {
    let gpu = backend()?;
    let contrasts: [fn(f64) -> f64; 2] = [|v| v, |v| (1.5 * v).sin()];
    let ch: Vec<SynChannel> = contrasts
        .iter()
        .take(channels)
        .map(|f| SynChannel {
            fixed: image(0.0, *f),
            moving: image(2.0, *f),
        })
        .collect();
    run_syn(
        &gpu,
        recipe,
        &ch,
        &AffineTransform::identity(),
        &SynOptions::default(),
    )
    .unwrap();
    Some(gpu.peak_allocated_bytes())
}

#[test]
#[ignore = "full.yml: slow, about 66 s"]
fn the_gpu_capacity_plan_bounds_the_pool_peak_of_the_leaddbs_preset() {
    let caps = CapacityCaps {
        max_storage_buffer_binding_size: u64::MAX,
        memory_budget: u64::MAX,
    };
    let mut failures = Vec::new();
    for channels in [1usize, 2] {
        let mut peaks = Vec::new();
        for preset in [SynPreset::Ours, SynPreset::Leaddbs] {
            let mut recipe = SynSchedule::new(preset, 1.0).main(channels);
            recipe.iterations = vec![2; recipe.shrink_factors.len()];
            recipe.convergence_threshold = -1.0;
            let Some(peak) = peak(&recipe, channels) else {
                return;
            };
            let plan =
                plan_capacity_syn([N; 3], [N; 3], channels, &recipe.shrink_factors, &caps).unwrap();
            let gate = dbsloc_pipeline::norm_grid::plan_syn_capacity([N; 3], channels, None, &caps)
                .unwrap();
            let per = |b: u64| b as f64 / (N * N * N) as f64;
            eprintln!(
                "{preset:?} channels {channels} levels {:?}: peak {:.1} B/voxel, level plan {:.1}, pipeline plan {:.1}",
                recipe.shrink_factors,
                per(peak),
                per(plan.level_total_bytes),
                per(gate.level_total_bytes)
            );
            if peak > plan.level_total_bytes {
                failures.push(format!(
                    "{preset:?} channels {channels}: peak {peak} above the level plan {}",
                    plan.level_total_bytes
                ));
            }
            peaks.push(peak);
        }
        let added = (peaks[1] as f64 - peaks[0] as f64) / (N * N * N) as f64;
        eprintln!("channels {channels}: leaddbs - ours = {added:.1} B/voxel");
        if added > 1.0 {
            failures.push(format!(
                "channels {channels}: the leaddbs preset adds {added:.1} B/voxel to the pool peak"
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

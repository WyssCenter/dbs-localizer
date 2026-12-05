// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::HashMap;
use std::path::PathBuf;

use fastwarp_reg::linalg::{Mat3, Vec3};
use fastwarp_reg::mask::MaskVolume;
use fastwarp_reg::metric::mi::{MattesMi, MiBinning, MiInputs};
use fastwarp_reg::transform::{AffineTransform, LinearMovingTransform, ParametricTransform};
use fastwarp_reg::{Grid, TransformChain, Volume};

const BINS: usize = 50;

struct Fixture {
    fields: HashMap<String, Vec<f64>>,
}

impl Fixture {
    fn load() -> Self {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data/mattes/linear_moving_mask.txt");
        let text = std::fs::read_to_string(&path).unwrap();
        let fields = text
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
            .map(|line| {
                let (key, values) = line.split_once(':').unwrap();
                let values = values
                    .split_whitespace()
                    .map(|v| v.parse::<f64>().unwrap())
                    .collect();
                (key.to_string(), values)
            })
            .collect();
        Self { fields }
    }

    fn get(&self, key: &str) -> &[f64] {
        self.fields
            .get(key)
            .unwrap_or_else(|| panic!("{key} missing"))
    }

    fn grid(&self, role: &str) -> Grid {
        let size = self.get(&format!("{role}_size"));
        let v3 = |k: &str| -> Vec3 {
            let v = self.get(&format!("{role}_{k}"));
            [v[0], v[1], v[2]]
        };
        let d = self.get(&format!("{role}_direction"));
        let direction: Mat3 = [[d[0], d[1], d[2]], [d[3], d[4], d[5]], [d[6], d[7], d[8]]];
        Grid::new(
            [size[0] as usize, size[1] as usize, size[2] as usize],
            v3("spacing"),
            v3("origin"),
            direction,
        )
        .unwrap()
    }
}

/// The sampled Mattes value with identity transforms when every voxel centre of the fixed grid
/// (inside the fixed mask, when given) is a sample, which is ITK's dense evaluation for that point
/// set.
fn value(
    fixed: &Volume<f64>,
    moving: &Volume<f64>,
    fixed_mask: Option<&MaskVolume>,
    moving_mask: Option<&MaskVolume>,
) -> (f64, usize) {
    value_at(fixed, moving, fixed_mask, moving_mask, [0.0; 3])
}

fn value_at(
    fixed: &Volume<f64>,
    moving: &Volume<f64>,
    fixed_mask: Option<&MaskVolume>,
    moving_mask: Option<&MaskVolume>,
    shift: Vec3,
) -> (f64, usize) {
    let g = fixed.grid();
    let [nx, ny, nz] = g.size();
    let mut samples = Vec::new();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let p = g.index_to_point([i as f64, j as f64, k as f64]);
                if fixed_mask.is_none_or(|m| m.is_inside(p)) {
                    samples.push(p);
                }
            }
        }
    }
    let chain = TransformChain::new();
    let binning =
        MiBinning::with_moving_mask(fixed, moving, &samples, &chain, BINS, moving_mask).unwrap();
    let moving_transform = LinearMovingTransform {
        outer: AffineTransform::from_translation(shift),
        optimised: ParametricTransform::euler3d([0.0; 6], [0.0; 3]),
    };
    let e = MattesMi { bins: BINS }
        .evaluate(
            &binning,
            &MiInputs {
                fixed,
                moving,
                samples: &samples,
                fixed_transform: &chain,
                moving_transform: &moving_transform,
                fixed_bin: None,
                moving_mask,
            },
            false,
        )
        .unwrap();
    (e.value, e.num_valid)
}

#[test]
fn a_moving_mask_restricts_the_sampled_metric_as_itk_does() {
    let f = Fixture::load();
    let fixed_grid = f.grid("fixed");
    let fixed = Volume::from_vec(fixed_grid, f.get("fixed").to_vec()).unwrap();
    let moving = Volume::from_vec(f.grid("moving"), f.get("moving").to_vec()).unwrap();
    let moving_mask =
        MaskVolume::new(f.grid("moving_mask_grid"), f.get("moving_mask").to_vec()).unwrap();
    let mut counts = Vec::new();
    for (key, mm) in [("value_none", None), ("value_moving", Some(&moving_mask))] {
        let want = f.get(key)[0];
        let (got, valid) = value(&fixed, &moving, None, mm);
        eprintln!("{key}: FastWarp {got:.9} ITK {want:.9} ({valid} valid samples)");
        assert!(
            (got - want).abs() < 2e-6 * want.abs().max(1.0),
            "{key}: FastWarp {got} ITK {want}"
        );
        counts.push(valid);
    }
    assert!(counts[1] < counts[0]);
}

#[test]
fn a_sample_counts_only_inside_both_masks() {
    let f = Fixture::load();
    let fixed_grid = f.grid("fixed");
    let fixed = Volume::from_vec(fixed_grid, f.get("fixed").to_vec()).unwrap();
    let moving = Volume::from_vec(f.grid("moving"), f.get("moving").to_vec()).unwrap();
    let fixed_mask = MaskVolume::new(fixed_grid, f.get("fixed_mask").to_vec()).unwrap();
    let moving_mask =
        MaskVolume::new(f.grid("moving_mask_grid"), f.get("moving_mask").to_vec()).unwrap();
    let [nx, ny, nz] = fixed_grid.size();
    let mut both = 0;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let p = fixed_grid.index_to_point([i as f64, j as f64, k as f64]);
                if fixed_mask.is_inside(p)
                    && moving_mask.is_inside(p)
                    && moving
                        .grid()
                        .contains_continuous_index(moving.grid().point_to_index(p))
                {
                    both += 1;
                }
            }
        }
    }
    let (_, only_fixed) = value(&fixed, &moving, Some(&fixed_mask), None);
    let (_, only_moving) = value(&fixed, &moving, None, Some(&moving_mask));
    let (_, valid) = value(&fixed, &moving, Some(&fixed_mask), Some(&moving_mask));
    assert!(valid < only_fixed && valid < only_moving);
    assert_eq!(valid, both);
}

#[test]
fn the_moving_mask_is_tested_at_the_mapped_point() {
    let f = Fixture::load();
    let fixed_grid = f.grid("fixed");
    let fixed = Volume::from_vec(fixed_grid, f.get("fixed").to_vec()).unwrap();
    let moving = Volume::from_vec(f.grid("moving"), f.get("moving").to_vec()).unwrap();
    let mask_grid = f.grid("moving_mask_grid");
    let half = (0..mask_grid.num_voxels())
        .map(|lin| {
            let [i, j, k] = mask_grid.ijk(lin);
            let p = mask_grid.index_to_point([i as f64, j as f64, k as f64]);
            f64::from(u8::from(p[0] > 1.0))
        })
        .collect();
    let moving_mask = MaskVolume::new(mask_grid, half).unwrap();
    let shift = [3.0, -1.5, 0.5];
    let [nx, ny, nz] = fixed_grid.size();
    let (mut at_mapped, mut at_sample) = (0, 0);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let p = fixed_grid.index_to_point([i as f64, j as f64, k as f64]);
                let q = [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]];
                let in_moving = moving
                    .grid()
                    .contains_continuous_index(moving.grid().point_to_index(q));
                if in_moving && moving_mask.is_inside(q) {
                    at_mapped += 1;
                }
                if in_moving && moving_mask.is_inside(p) {
                    at_sample += 1;
                }
            }
        }
    }
    let (_, valid) = value_at(&fixed, &moving, None, Some(&moving_mask), shift);
    eprintln!(
        "{valid} valid; inside the mask at the mapped point {at_mapped}, at the sample {at_sample}"
    );
    assert!(valid <= at_mapped && at_mapped - valid <= 5);
    assert!(valid.abs_diff(at_sample) > 20);
}

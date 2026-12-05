// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::HashMap;
use std::path::PathBuf;

use fastwarp_reg::preprocess::{
    histogram_match_values, histogram_match_volume, HISTOGRAM_MATCH_LEVELS, HISTOGRAM_MATCH_POINTS,
};
use fastwarp_reg::{Grid, Volume};

fn load(name: &str) -> HashMap<String, Vec<f64>> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/histogram_matching")
        .join(format!("{name}.txt"));
    let text = std::fs::read_to_string(&path).unwrap();
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|line| {
            let (key, values) = line.split_once(':').unwrap();
            let values = values
                .split_whitespace()
                .map(|v| v.parse::<f64>().unwrap())
                .collect();
            (key.to_string(), values)
        })
        .collect()
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

#[test]
fn matches_itk_with_the_ants_registration_settings() {
    let f = load("ants_settings");
    assert_eq!(f["levels"][0] as usize, HISTOGRAM_MATCH_LEVELS);
    assert_eq!(f["points"][0] as usize, HISTOGRAM_MATCH_POINTS);
    let size = &f["size"];
    let grid = Grid::new(
        [size[0] as usize, size[1] as usize, size[2] as usize],
        [1.0; 3],
        [0.0; 3],
        fastwarp_reg::linalg::IDENTITY3,
    )
    .unwrap();
    let source = Volume::from_vec(grid, f["source"].clone()).unwrap();
    let reference = Volume::from_vec(grid, f["reference"].clone()).unwrap();
    let matched = histogram_match_volume(&source, &reference).unwrap();
    let diff = max_abs_diff(matched.data(), &f["matched"]);
    eprintln!("ants_settings: largest difference from ITK {diff:.3e}");
    assert!(diff < 1e-5, "largest difference from ITK {diff}");
    assert_ne!(matched.data(), source.data());
}

#[test]
fn matches_itk_with_other_levels_and_match_points() {
    let f = load("few_points");
    let out = histogram_match_values(
        &f["source"],
        &f["reference"],
        f["levels"][0] as usize,
        f["points"][0] as usize,
    )
    .unwrap();
    let diff = max_abs_diff(&out, &f["matched"]);
    eprintln!("few_points: largest difference from ITK {diff:.3e}");
    assert!(diff < 1e-5, "largest difference from ITK {diff}");
}

// SPDX-FileCopyrightText: 1999-2019 Insight Software Consortium
// SPDX-FileCopyrightText: 2020-present NumFOCUS
// SPDX-FileCopyrightText: ANTs developers
// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: Apache-2.0
//
// Copyright NumFOCUS (Insight Software Consortium)
// Copyright 2026 Wyss Center for Bio and Neuroengineering
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Portions derived from ANTs `itkantsRegistrationHelper.hxx` (`PreprocessImage`: 256-bin
// histogram, marginal scale 10, quantile window, windowing to [0, 1]; the call site in
// `RegistrationHelper::SetUpRegistration`) and from ITK `itkImageToHistogramFilter.hxx`
// (`InitializeOutputHistogram`, `ApplyMarginalScale`, `ThreadedStreamedGenerateData`),
// `itkHistogram.hxx` (`Initialize` with `float` bin intervals, `GetIndex`, `Quantile`) and
// `itkIntensityWindowingImageFilter.h` (`IntensityWindowingTransform`), and from ITK
// `itkHistogramMatchingImageFilter.hxx` (`BeforeThreadedGenerateData`, `ComputeMinMaxMean`,
// `ConstructHistogramFromIntensityRange`, `DynamicThreadedGenerateData`: quantile table, gradients
// and the piecewise-linear map) with `itkHistogram.hxx` (`GetIndex`) and ITK's
// `Math::AlmostEquals` test against zero, as the ANTs helper calls it with
// `--use-histogram-matching 1`. See `docs/THIRD_PARTY_PORTS.md`.

//! `antsRegistration` intensity preprocessing: winsorise by histogram quantiles and rescale, and
//! the optional histogram matching of the moving image to the fixed image.

use rayon::prelude::*;

use crate::error::{invalid, Result};
use crate::volume::Volume;

const HISTOGRAM_BINS: usize = 256;
const MARGINAL_SCALE: f64 = 10.0;
const SUM_CHUNK: usize = 1 << 16;

/// Histogram levels of `antsRegistration --use-histogram-matching 1`
/// (`SetNumberOfHistogramLevels(256)` in the ANTs helper's `PreprocessImage`).
pub const HISTOGRAM_MATCH_LEVELS: usize = 256;
/// Match points of `antsRegistration --use-histogram-matching 1` (`SetNumberOfMatchPoints(12)`).
pub const HISTOGRAM_MATCH_POINTS: usize = 12;

struct Histogram {
    min: Vec<f64>,
    max: Vec<f64>,
    freq: Vec<f64>,
}

impl Histogram {
    fn build(values: &[f64]) -> Result<Self> {
        let mut lo = f64::MAX;
        let mut hi = f64::MIN;
        let mut finite = 0usize;
        for v in values {
            if !v.is_finite() {
                continue;
            }
            finite += 1;
            lo = lo.min(*v);
            hi = hi.max(*v);
        }
        if finite == 0 {
            return Err(invalid("preprocess", "image has no finite values"));
        }
        let margin = ((hi - lo) / HISTOGRAM_BINS as f64) / MARGINAL_SCALE;
        let upper = hi + margin;
        let interval = (upper as f32 - lo as f32) / HISTOGRAM_BINS as f32;
        let mut min = vec![0.0; HISTOGRAM_BINS];
        let mut max = vec![0.0; HISTOGRAM_BINS];
        for j in 0..HISTOGRAM_BINS - 1 {
            min[j] = lo + f64::from(j as f32 * interval);
            max[j] = lo + f64::from((j as f32 + 1.0) * interval);
        }
        min[HISTOGRAM_BINS - 1] = lo + f64::from((HISTOGRAM_BINS as f32 - 1.0) * interval);
        max[HISTOGRAM_BINS - 1] = upper;
        let mut h = Self {
            min,
            max,
            freq: vec![0.0; HISTOGRAM_BINS],
        };
        let counts = values
            .par_iter()
            .fold(
                || vec![0u64; HISTOGRAM_BINS],
                |mut acc, v| {
                    if v.is_finite() {
                        acc[h.index_of(*v)] += 1;
                    }
                    acc
                },
            )
            .reduce(
                || vec![0u64; HISTOGRAM_BINS],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            );
        for (f, c) in h.freq.iter_mut().zip(counts) {
            *f = c as f64;
        }
        Ok(h)
    }

    /// The histogram of `HistogramMatchingImageFilter::ConstructHistogramFromIntensityRange`:
    /// `levels` bins laid out by `Histogram::Initialize` from `valid_min` to `valid_max` (the
    /// bin interval computed in `float`), the first bin's minimum and the last bin's maximum
    /// widened to the true range, filled with the values inside `[valid_min, valid_max]` that
    /// `Histogram::GetIndex` places in a bin.
    fn for_matching(
        values: &[f64],
        levels: usize,
        valid_min: f64,
        valid_max: f64,
        true_min: f64,
        true_max: f64,
    ) -> Self {
        let interval = (valid_max as f32 - valid_min as f32) / levels as f32;
        let mut min = vec![0.0; levels];
        let mut max = vec![0.0; levels];
        for j in 0..levels - 1 {
            min[j] = valid_min + f64::from(j as f32 * interval);
            max[j] = valid_min + f64::from((j as f32 + 1.0) * interval);
        }
        min[levels - 1] = valid_min + f64::from((levels as f32 - 1.0) * interval);
        max[levels - 1] = valid_max;
        min[0] = true_min;
        max[levels - 1] = true_max;
        let mut h = Self {
            min,
            max,
            freq: vec![0.0; levels],
        };
        let counts = values
            .par_chunks(SUM_CHUNK)
            .fold(
                || vec![0u64; levels],
                |mut acc, chunk| {
                    for v in chunk {
                        if *v >= valid_min && *v <= valid_max {
                            if let Some(i) = h.itk_index(*v) {
                                acc[i] += 1;
                            }
                        }
                    }
                    acc
                },
            )
            .reduce(
                || vec![0u64; levels],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            );
        for (f, c) in h.freq.iter_mut().zip(counts) {
            *f = c as f64;
        }
        h
    }

    /// ITK `Histogram::GetIndex` with its bins clipped at the ends: `None` below the first
    /// bin's minimum or above the last bin's maximum (which itself belongs to the last bin),
    /// otherwise the bin its binary search stops at.
    fn itk_index(&self, v: f64) -> Option<usize> {
        let n = self.min.len() as i64;
        if v < self.min[0] {
            return None;
        }
        let last = (n - 1) as usize;
        if v >= self.max[last] {
            return (v == self.max[last]).then_some(last);
        }
        let mut begin: i64 = 0;
        let mut end: i64 = n - 1;
        let mut mid = (end + 1) / 2;
        loop {
            let at = usize::try_from(mid).ok().filter(|m| *m < self.min.len())?;
            let median = self.min[at];
            if v < median {
                end = mid - 1;
            } else if v > median {
                if v < self.max[at] && v >= self.min[at] {
                    return Some(at);
                }
                begin = mid + 1;
            } else {
                return Some(at);
            }
            if begin > end {
                return None;
            }
            mid = begin + (end - begin) / 2;
        }
    }

    fn index_of(&self, v: f64) -> usize {
        if v < self.min[0] {
            return 0;
        }
        let n = self.min.len();
        if v >= self.max[n - 1] {
            return n - 1;
        }
        self.min.partition_point(|m| *m <= v).saturating_sub(1)
    }

    fn quantile(&self, p: f64) -> f64 {
        let size = self.freq.len();
        let total: f64 = self.freq.iter().sum();
        let mut cumulated = 0.0;
        if p < 0.5 {
            let mut n = 0usize;
            let mut p_n = 0.0;
            let mut p_prev;
            let mut f_n;
            loop {
                f_n = self.freq[n];
                cumulated += f_n;
                p_prev = p_n;
                p_n = cumulated / total;
                n += 1;
                if !(n < size && p_n < p) {
                    break;
                }
            }
            let proportion = f_n / total;
            let min = self.min[n - 1];
            let interval = self.max[n - 1] - min;
            min + ((p - p_prev) / proportion) * interval
        } else {
            let mut n = size as i64 - 1;
            let mut m = 0usize;
            let mut p_n = 1.0;
            let mut p_prev;
            let mut f_n;
            loop {
                f_n = self.freq[n as usize];
                cumulated += f_n;
                p_prev = p_n;
                p_n = 1.0 - cumulated / total;
                n -= 1;
                m += 1;
                if !(m < size && p_n > p) {
                    break;
                }
            }
            let proportion = f_n / total;
            let bin = (n + 1) as usize;
            let max = self.max[bin];
            let interval = max - self.min[bin];
            max - ((p_prev - p) / proportion) * interval
        }
    }
}

/// The two window bounds `PreprocessImage` derives from the histogram: the lower and upper
/// quantile values, each rounded to `f32` (ITK stores them in `float` variables).
///
/// With quantiles `(0, 1)` the upper bound is not the image maximum but
/// `max + (max - min) / 2560` (the histogram's marginal-scale margin).
pub fn quantile_window(values: &[f64], lower: f32, upper: f32) -> Result<(f64, f64)> {
    let h = Histogram::build(values)?;
    let lo = h.quantile(f64::from(lower)) as f32;
    let hi = h.quantile(f64::from(upper)) as f32;
    Ok((f64::from(lo), f64::from(hi)))
}

/// Minimum, maximum and mean of the finite values (`ComputeMinMaxMean`); the sum runs over fixed
/// chunks in order, so the mean does not depend on the number of threads.
fn min_max_mean(values: &[f64]) -> Option<(f64, f64, f64)> {
    let parts: Vec<(f64, f64, f64, usize)> = values
        .par_chunks(SUM_CHUNK)
        .map(|chunk| {
            chunk
                .iter()
                .filter(|v| v.is_finite())
                .fold((f64::MAX, f64::MIN, 0.0, 0usize), |(lo, hi, sum, n), v| {
                    (lo.min(*v), hi.max(*v), sum + v, n + 1)
                })
        })
        .collect();
    let (lo, hi, sum, n) = parts.into_iter().fold(
        (f64::MAX, f64::MIN, 0.0, 0usize),
        |(lo, hi, sum, n), (a, b, s, c)| (lo.min(a), hi.max(b), sum + s, n + c),
    );
    (n > 0).then(|| (lo, hi, sum / n as f64))
}

/// ITK's `Math::NotAlmostEquals(x, 0.0)` for a `double`: farther from zero than a tenth of the
/// machine epsilon (any non-zero value beyond that is more than four ULPs away from zero).
fn not_almost_zero(x: f64) -> bool {
    x.abs() > 0.1 * f64::EPSILON
}

/// The quantile table of one image: the threshold (the mean), the `points` quantiles
/// `j / (points + 1)` of the histogram of the values from the mean to the maximum, and the
/// maximum; with the image's true minimum and maximum.
struct MatchTable {
    min: f64,
    max: f64,
    q: Vec<f64>,
}

fn match_table(values: &[f64], role: &str, levels: usize, points: usize) -> Result<MatchTable> {
    let (min, max, mean) = min_max_mean(values).ok_or_else(|| {
        invalid(
            "histogram matching",
            format!("the {role} image has no finite value"),
        )
    })?;
    let h = Histogram::for_matching(values, levels, mean, max, min, max);
    let delta = 1.0 / (points as f64 + 1.0);
    let mut q = Vec::with_capacity(points + 2);
    q.push(mean);
    for j in 1..=points {
        q.push(h.quantile(j as f64 * delta));
    }
    q.push(max);
    Ok(MatchTable { min, max, q })
}

/// ITK's `HistogramMatchingImageFilter` with the threshold at the mean intensity: maps `source`
/// so that its histogram above its mean matches that of `reference` above its mean. Both
/// histograms have `levels` bins from the mean to the maximum; `points` quantiles of each,
/// with the means and the maxima, are the knots of a piecewise-linear map, extended below the
/// source's mean towards the two minima and constant (the reference maximum) from the source
/// maximum up.
///
/// The computation is in `f64`, as ITK runs it on `double` images (`antsRegistration` without
/// `--float`); the bin interval of each histogram is a `float`, as in ITK's
/// `Histogram::Initialize`. Non-finite values are left out of the statistics and pass through
/// unchanged. Fails for an image without a finite value, or for `levels < 2` or `points == 0`.
pub fn histogram_match_values(
    source: &[f64],
    reference: &[f64],
    levels: usize,
    points: usize,
) -> Result<Vec<f64>> {
    if levels < 2 || points == 0 {
        return Err(invalid(
            "histogram matching",
            "at least two histogram levels and one match point are required",
        ));
    }
    let r = match_table(reference, "reference", levels, points)?;
    let s = match_table(source, "source", levels, points)?;
    let n = points + 2;
    let gradients: Vec<f64> = (0..n - 1)
        .map(|j| {
            let d = s.q[j + 1] - s.q[j];
            if not_almost_zero(d) {
                (r.q[j + 1] - r.q[j]) / d
            } else {
                0.0
            }
        })
        .collect();
    let lower = {
        let d = s.q[0] - s.min;
        if not_almost_zero(d) {
            (r.q[0] - r.min) / d
        } else {
            0.0
        }
    };
    let upper = {
        let d = s.q[n - 1] - s.max;
        if not_almost_zero(d) {
            (r.q[n - 1] - r.max) / d
        } else {
            0.0
        }
    };
    Ok(source
        .par_iter()
        .map(|v| {
            if !v.is_finite() {
                return *v;
            }
            let j = s.q.iter().position(|q| *v < *q).unwrap_or(n);
            if j == 0 {
                r.min + (v - s.min) * lower
            } else if j == n {
                r.max + (v - s.max) * upper
            } else {
                r.q[j - 1] + (v - s.q[j - 1]) * gradients[j - 1]
            }
        })
        .collect())
}

/// The histogram matching of `antsRegistration --use-histogram-matching 1`: `moving` (already
/// preprocessed, as the helper's `PreprocessImage` hands it over) mapped onto the histogram of
/// `fixed` with [`HISTOGRAM_MATCH_LEVELS`] levels, [`HISTOGRAM_MATCH_POINTS`] match points and
/// the threshold at the mean intensity ([`histogram_match_values`]). Keeps the moving grid.
pub fn histogram_match_volume(moving: &Volume<f64>, fixed: &Volume<f64>) -> Result<Volume<f64>> {
    let data = histogram_match_values(
        moving.data(),
        fixed.data(),
        HISTOGRAM_MATCH_LEVELS,
        HISTOGRAM_MATCH_POINTS,
    )?;
    Volume::from_vec(*moving.grid(), data)
}

/// `PreprocessImage` without histogram matching (every `antsRegistration` recipe of the cohort pipeline passes
/// `--use-histogram-matching 0`): linear map of `[lo, hi]` (the quantile window) onto
/// `[out_min, out_max]`, values outside the window clamped to the output bounds.
///
/// `antsRegistration` always runs this on every metric image, with quantiles `(0, 1)` unless
/// `--winsorize-image-intensities [lower,upper]` is given, and the output range `[0, 1]`.
/// Non-finite voxels are ignored when the window is computed (`std::min`/`std::max` semantics of
/// ITK `ImageToHistogramFilter`) and pass through the map unchanged, like
/// `IntensityWindowingTransform`; fails for an all-non-finite image and for a degenerate window
/// (`hi <= lo`, e.g. a constant image).
pub fn preprocess_values(
    values: &[f64],
    lower_quantile: f32,
    upper_quantile: f32,
    out_min: f64,
    out_max: f64,
) -> Result<Vec<f64>> {
    let (lo, hi) = quantile_window(values, lower_quantile, upper_quantile)?;
    if hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
        return Err(invalid(
            "preprocess",
            format!("degenerate intensity window [{lo}, {hi}]"),
        ));
    }
    let scale = (out_max - out_min) / (hi - lo);
    let shift = out_min - lo * scale;
    Ok(values
        .iter()
        .map(|x| {
            if *x < lo {
                out_min
            } else if *x > hi {
                out_max
            } else {
                x * scale + shift
            }
        })
        .collect())
}

/// [`preprocess_values`] on a [`Volume`], keeping its grid.
pub fn preprocess_volume(
    vol: &Volume<f64>,
    lower_quantile: f32,
    upper_quantile: f32,
    out_min: f64,
    out_max: f64,
) -> Result<Volume<f64>> {
    let data = preprocess_values(vol.data(), lower_quantile, upper_quantile, out_min, out_max)?;
    Volume::from_vec(*vol.grid(), data)
}

/// The `PreprocessImage` of a stage whose argv omits `--winsorize-image-intensities`: the helper
/// holds `m_WinsorizeImageIntensities = false`, `m_LowerQuantile = 0.0`, `m_UpperQuantile = 1.0`,
/// so the quantile window is `(0, 1)` and the output range `[0, 1]`. The CT → anchor coreg argv
/// omits the flag, so this is the preprocessing that stage runs. Histogram matching is off: the
/// `antsRegistration` CLI initialises `UseHistogramMatching` to false
/// (`antsRegistrationTemplateHeader.h`) and no cohort recipe passes it.
pub fn preprocess_volume_no_winsorize(vol: &Volume<f64>) -> Result<Volume<f64>> {
    preprocess_volume(vol, 0.0, 1.0, 0.0, 1.0)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn ramp(n: usize) -> Vec<f64> {
        (0..n).map(|i| i as f64).collect()
    }

    #[test]
    fn no_winsorizing_maps_min_to_zero_and_max_just_below_one() {
        let v = ramp(1000);
        let out = preprocess_values(&v, 0.0, 1.0, 0.0, 1.0).unwrap();
        assert_eq!(out[0], 0.0);
        let want_max = 999.0 / (999.0 + 999.0 / 2560.0);
        assert!((out[999] - want_max).abs() < 1e-6, "{}", out[999]);
        assert!(out.windows(2).all(|w| w[1] > w[0]));
    }

    #[test]
    fn winsorizing_clamps_the_tails_and_is_affine_inside() {
        let mut v = ramp(1000);
        v[3] = -5000.0;
        v[997] = 9000.0;
        let out = preprocess_values(&v, 0.005, 0.995, 0.0, 1.0).unwrap();
        assert_eq!(out[3], 0.0);
        assert_eq!(out[997], 1.0);
        let (lo, hi) = quantile_window(&v, 0.005, 0.995).unwrap();
        assert!(lo > -5000.0 && lo < 100.0 && hi > 500.0 && hi < 9000.0);
        let mid = (500.0 - lo) / (hi - lo);
        assert!((out[500] - mid).abs() < 1e-12);
    }

    #[test]
    fn quantile_interpolates_inside_the_bin_like_itk() {
        let v = ramp(2560);
        let (lo, hi) = quantile_window(&v, 0.25, 0.75).unwrap();
        assert!((lo - 640.0).abs() < 5.0, "{lo}");
        assert!((hi - 1920.0).abs() < 5.0, "{hi}");
    }

    #[test]
    fn output_range_and_degenerate_inputs() {
        let v = ramp(100);
        let out = preprocess_values(&v, 0.0, 1.0, -1.0, 3.0).unwrap();
        assert_eq!(out[0], -1.0);
        assert!(out[99] < 3.0 && out[99] > 2.99);
        assert!(preprocess_values(&[2.0; 10], 0.0, 1.0, 0.0, 1.0).is_err());
        assert!(preprocess_values(&[], 0.0, 1.0, 0.0, 1.0).is_err());
        let mixed = preprocess_values(&[1.0, 3.0, f64::NAN], 0.0, 1.0, 0.0, 1.0).unwrap();
        assert_eq!(mixed[0], 0.0);
        assert!(mixed[1] > 0.99 && mixed[1] < 1.0);
        assert!(mixed[2].is_nan());
        assert!(preprocess_values(&[f64::NAN, f64::INFINITY], 0.0, 1.0, 0.0, 1.0).is_err());
    }

    #[test]
    fn invariant_to_affine_intensity_changes() {
        let v: Vec<f64> = (0..500).map(|i| ((i * 37) % 101) as f64).collect();
        let w: Vec<f64> = v.iter().map(|x| 3.0 * x + 40.0).collect();
        let a = preprocess_values(&v, 0.005, 0.995, 0.0, 1.0).unwrap();
        let b = preprocess_values(&w, 0.005, 0.995, 0.0, 1.0).unwrap();
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-5);
        }
    }

    #[test]
    fn matching_an_image_to_itself_changes_nothing() {
        let v: Vec<f64> = (0..4000)
            .map(|i| ((i * 7919) % 1013) as f64 / 1013.0)
            .collect();
        let out = histogram_match_values(&v, &v, 256, 12).unwrap();
        for (a, b) in out.iter().zip(&v) {
            assert!((a - b).abs() < 1e-12, "{a} {b}");
        }
    }

    #[test]
    fn matching_recovers_an_increasing_affine_intensity_change() {
        let v: Vec<f64> = (0..6000)
            .map(|i| ((i * 104_729) % 2003) as f64 / 2003.0)
            .collect();
        let reference: Vec<f64> = v.iter().map(|x| 3.0 * x + 0.5).collect();
        let out = histogram_match_values(&v, &reference, 256, 12).unwrap();
        for (a, b) in out.iter().zip(&reference) {
            assert!((a - b).abs() < 2e-5, "{a} {b}");
        }
    }

    #[test]
    fn the_map_is_monotone_ends_at_the_reference_maximum_and_keeps_non_finite_values() {
        let source: Vec<f64> = (0..3000).map(|i| (i as f64 / 3000.0).powi(2)).collect();
        let reference: Vec<f64> = (0..2000)
            .map(|i| (i as f64 / 2000.0).sqrt() * 5.0)
            .collect();
        let out = histogram_match_values(&source, &reference, 256, 12).unwrap();
        assert!(out.windows(2).all(|w| w[1] >= w[0]));
        let ref_max = reference.iter().copied().fold(f64::MIN, f64::max);
        assert_eq!(*out.last().unwrap(), ref_max);
        let ref_min = reference.iter().copied().fold(f64::MAX, f64::min);
        assert!((out[0] - ref_min).abs() < 1e-12, "{}", out[0]);
        let mut with_nan = source.clone();
        with_nan[5] = f64::NAN;
        let out_nan = histogram_match_values(&with_nan, &reference, 256, 12).unwrap();
        assert!(out_nan[5].is_nan());
        assert!(histogram_match_values(&[f64::NAN], &reference, 256, 12).is_err());
        assert!(histogram_match_values(&source, &[], 256, 12).is_err());
        assert!(histogram_match_values(&source, &reference, 1, 12).is_err());
        assert!(histogram_match_values(&source, &reference, 256, 0).is_err());
    }

    #[test]
    fn the_histogram_index_follows_the_itk_binary_search() {
        let values: Vec<f64> = (0..100).map(f64::from).collect();
        let h = Histogram::for_matching(&values, 7, 10.0, 99.0, 0.0, 99.0);
        assert_eq!(h.itk_index(-1.0), None);
        assert_eq!(h.itk_index(99.0), Some(6));
        assert_eq!(h.itk_index(99.5), None);
        for v in [0.0, 5.0, 10.0, 22.7, 50.0, 98.9] {
            let want = (0..7).find(|&j| v >= h.min[j] && v < h.max[j]);
            assert_eq!(h.itk_index(v), want, "{v}");
        }
        let total: f64 = h.freq.iter().sum();
        assert_eq!(total, 90.0);
        assert_eq!(
            h.freq[0],
            (10..=22).filter(|v| f64::from(*v) < h.max[0]).count() as f64
        );
    }

    #[test]
    fn the_coreg_path_uses_the_unwinsorized_quantile_window() {
        use crate::grid::Grid;
        use crate::linalg::IDENTITY3;
        use crate::volume::Volume;
        let g = Grid::new([102, 1, 1], [1.0; 3], [0.0; 3], IDENTITY3).unwrap();
        let mut values: Vec<f64> = (0..=100).map(f64::from).collect();
        values.push(9000.0);
        let v = Volume::from_vec(g, values).unwrap();
        let out = preprocess_volume_no_winsorize(&v).unwrap();
        let direct = preprocess_values(v.data(), 0.0, 1.0, 0.0, 1.0).unwrap();
        assert_eq!(out.data(), direct.as_slice());
        let (lo, hi) = quantile_window(v.data(), 0.0, 1.0).unwrap();
        assert_eq!(lo, 0.0);
        assert!(hi > 9000.0);
        let wins = preprocess_volume(&v, 0.005, 0.995, 0.0, 1.0).unwrap();
        assert_eq!(wins.data()[101], 1.0);
        assert!(out.data()[101] < 1.0);
    }
}

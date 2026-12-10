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
// Portions derived from ITK `itkImageRegistrationMethodv4.hxx` (`GenerateData`,
// `InitializeRegistrationAtEachLevel`: shrunk virtual domain, per-level smoothing of the
// full-resolution images, `SetMetricSamplePoints`, `InitializeCenterOfLinearOutputTransform`,
// composite of the earlier transforms with the optimised one applied first) and from ANTs
// `itkantsRegistrationHelper.hxx` (`AddLinearTransformToCompositeTransform`,
// `CollapseLinearTransforms`: collapse of `[initial, rigid, affine]` into one affine transform
// whose centre is that of the last matrix-offset transform). See `docs/THIRD_PARTY_PORTS.md`.

//! The linear stages of an `antsRegistration` run (centre-of-mass initialisation, `Rigid`,
//! `Affine`, both with Mattes mutual information) over an engine that evaluates the metric.

use fastwarp_core::Stopwatch;
use std::borrow::Cow;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use rayon::prelude::*;

use crate::error::{check_cancel, invalid, Result};
use crate::exec::block_ready;
use crate::grid::Grid;
use crate::init::{initial_transform, InitFeature};
use crate::interp::linear_at_point;
use crate::linalg::{mat3_mul_vec, vec3_add, vec3_sub, Vec3};
use crate::mask::MaskVolume;
use crate::metric::mi::{fixed_sample_range, is_no_valid_sample, MattesMi, MiBinning, MiInputs};
use crate::optimizer::{corner_points, optimise_level_async, CgSettings, CgTrace, LinearMetric};
use crate::pyramid::{
    level_virtual_grid, shrink_factors_per_dimension, smooth_for_level, SigmaUnits,
};
use crate::sampling::{metric_sample_points, SamplingSpec, SamplingStrategy, SeedSequence};
use crate::transform::{
    AffineTransform, LinearMovingTransform, ParametricTransform, TransformChain,
};
use crate::volume::Volume;

/// `--random-seed` of the cohort recipes.
pub const COHORT_RANDOM_SEED: u32 = 20_260_910;
/// Histogram bins of `MI[...,1,32,Regular,0.25]`.
pub const COHORT_MI_BINS: usize = 32;
/// Sampling percentage of `MI[...,1,32,Regular,0.25]`.
pub const COHORT_MI_SAMPLING: f32 = 0.25;

/// Kind of linear transform a stage optimises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearKind {
    /// `Rigid[step]`: `Euler3DTransform`, six parameters.
    Rigid,
    /// `Affine[step]`: twelve parameters.
    Affine,
}

/// One `Rigid` or `Affine` stage with a Mattes MI metric as `antsRegistration` runs it.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearRecipe {
    /// Transform kind.
    pub kind: LinearKind,
    /// `Rigid[step]` / `Affine[step]` gradient step (maximum step in millimetres).
    pub gradient_step: f64,
    /// `--convergence [iterations,threshold,window]`: iterations per level.
    pub iterations: Vec<u32>,
    /// Convergence threshold.
    pub convergence_threshold: f64,
    /// Convergence window size.
    pub convergence_window: usize,
    /// `--shrink-factors`.
    pub shrink_factors: Vec<u32>,
    /// `--smoothing-sigmas`.
    pub smoothing_sigmas: Vec<f64>,
    /// Unit of the sigmas.
    pub sigma_units: SigmaUnits,
    /// Histogram bins of `MI[...]`.
    pub bins: usize,
    /// Sampling percentage of `MI[...]` (regular sampling).
    pub sampling_percentage: f32,
    /// `--random-seed`.
    pub seed: u32,
    /// Fixed-image mask (`--masks [fixed,NULL]`), evaluated in physical space during sample
    /// generation and by the metric. `None` samples the whole virtual domain.
    pub mask: Option<MaskVolume>,
    /// Moving-image mask (`--masks [fixed,moving]`): a sample counts only when the moving
    /// transform maps it inside this mask (nearest voxel, physical space), as ITK's
    /// `TransformAndEvaluateMovingPoint` tests it, and the moving intensity range of the metric
    /// is measured over the moving voxels inside it. `None` uses the whole moving image.
    pub moving_mask: Option<MaskVolume>,
    /// Keep the smoothed image pairs of the earlier levels in the [`SmoothCache`] so a chained
    /// stage reuses them. A single CT → anchor stage turns this off to bound host memory: a
    /// 512×512×300 CT is 78.6 M voxels (≈ 0.63 GB per `f64` copy). With the cache on, the retained
    /// pairs of a `3x2x1x0vox` stage reach ≈ 4 GB; with it off the pair of a level is dropped after
    /// that level and the two channels are smoothed sequentially, so the peak is the two raw
    /// volumes plus one smoothed pair plus one channel's three working copies. Measured on such a
    /// CT in release (`host_peak`), peak working set 3.52 GiB, under the 4 GB budget.
    pub cache_smoothed_images: bool,
}

impl LinearRecipe {
    fn cohort(kind: LinearKind) -> Self {
        Self {
            kind,
            gradient_step: 0.1,
            iterations: vec![1000, 500, 250, 100],
            convergence_threshold: 1e-6,
            convergence_window: 10,
            shrink_factors: vec![8, 4, 2, 1],
            smoothing_sigmas: vec![3.0, 2.0, 1.0, 0.0],
            sigma_units: SigmaUnits::Voxels,
            bins: COHORT_MI_BINS,
            sampling_percentage: COHORT_MI_SAMPLING,
            seed: COHORT_RANDOM_SEED,
            mask: None,
            moving_mask: None,
            cache_smoothed_images: true,
        }
    }

    /// The same recipe with a fixed-image mask.
    pub fn with_mask(mut self, mask: MaskVolume) -> Self {
        self.mask = Some(mask);
        self
    }

    /// The same recipe with a moving-image mask.
    pub fn with_moving_mask(mut self, mask: MaskVolume) -> Self {
        self.moving_mask = Some(mask);
        self
    }

    /// The cohort `Rigid[0.1]` stage: `MI[...,1,32,Regular,0.25]`, `[1000x500x250x100,1e-6,10]`,
    /// `8x4x2x1`, `3x2x1x0vox`.
    pub fn cohort_rigid() -> Self {
        Self::cohort(LinearKind::Rigid)
    }

    /// The cohort `Affine[0.1]` stage (same metric and schedule).
    pub fn cohort_affine() -> Self {
        Self::cohort(LinearKind::Affine)
    }

    /// The argument strings of the stage as `antsRegistration` takes them, from `--transform`
    /// through `--smoothing-sigmas`; `fixed` and `moving` are the image paths of the `MI` metric.
    pub fn to_ants_args(&self, fixed: &str, moving: &str) -> Vec<String> {
        fn join_x<T: std::fmt::Display>(values: &[T]) -> String {
            values
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("x")
        }
        let kind = match self.kind {
            LinearKind::Rigid => "Rigid",
            LinearKind::Affine => "Affine",
        };
        let unit = match self.sigma_units {
            SigmaUnits::Voxels => "vox",
            SigmaUnits::Millimetres => "mm",
        };
        vec![
            "--transform".to_string(),
            format!("{kind}[{}]", self.gradient_step),
            "--metric".to_string(),
            format!(
                "MI[{fixed},{moving},1,{},Regular,{}]",
                self.bins, self.sampling_percentage
            ),
            "--convergence".to_string(),
            format!(
                "[{},{:e},{}]",
                join_x(&self.iterations),
                self.convergence_threshold,
                self.convergence_window
            ),
            "--shrink-factors".to_string(),
            join_x(&self.shrink_factors),
            "--smoothing-sigmas".to_string(),
            format!("{}{unit}", join_x(&self.smoothing_sigmas)),
        ]
    }

    /// Number of resolution levels.
    pub fn levels(&self) -> usize {
        self.iterations.len()
    }

    /// Checks that the per-level vectors agree and every value is usable.
    pub fn validate(&self) -> Result<()> {
        let n = self.iterations.len();
        if n == 0
            || self.shrink_factors.len() != n
            || self.smoothing_sigmas.len() != n
            || self.shrink_factors.contains(&0)
        {
            return Err(invalid(
                "linear recipe",
                "iterations, shrink factors and smoothing sigmas must have one entry per level",
            ));
        }
        if self.convergence_window < 2 || self.bins <= 4 {
            return Err(invalid("linear recipe", "window below 2 or at most 4 bins"));
        }
        if !(self.sampling_percentage > 0.0 && self.sampling_percentage <= 1.0) {
            return Err(invalid(
                "linear recipe",
                "sampling percentage outside (0, 1]",
            ));
        }
        if !(self.gradient_step.is_finite() && self.gradient_step > 0.0) {
            return Err(invalid("linear recipe", "gradient step must be positive"));
        }
        if self
            .smoothing_sigmas
            .iter()
            .any(|v| !(v.is_finite() && *v >= 0.0))
        {
            return Err(invalid(
                "linear recipe",
                "smoothing sigmas must be finite and non-negative",
            ));
        }
        if !self.convergence_threshold.is_finite() {
            return Err(invalid(
                "linear recipe",
                "convergence threshold must be finite",
            ));
        }
        Ok(())
    }
}

/// The sample set of one level with everything the metric needs from the fixed image: points
/// whose fixed point lies inside the fixed buffer, their fixed-axis bin, and the binning.
#[derive(Clone, Debug)]
pub struct PreparedSamples {
    /// Sample points (virtual domain, LPS mm).
    pub points: Vec<Vec3>,
    /// Fixed-axis histogram bin of each point.
    pub fixed_bin: Vec<u32>,
    /// Intensity ranges and bin geometry of the level.
    pub binning: MiBinning,
    /// The moving-image mask every evaluation tests the mapped samples against; `None` without
    /// one.
    pub moving_mask: Option<Arc<MaskVolume>>,
}

/// ITK's metric initialisation for a level: fixed range over the samples, moving range over the
/// whole moving image, and the fixed bin of every sample inside the fixed buffer.
pub fn prepare_samples(
    fixed: &Volume<f64>,
    moving: &Volume<f64>,
    samples: &[Vec3],
    bins: usize,
) -> Result<PreparedSamples> {
    prepare_samples_masked(fixed, moving, samples, bins, None)
}

/// [`prepare_samples`] with a moving-image mask: the moving range is measured over the moving
/// voxels whose centres lie inside the mask, and the mask goes with the samples to every
/// evaluation of the level.
pub fn prepare_samples_masked(
    fixed: &Volume<f64>,
    moving: &Volume<f64>,
    samples: &[Vec3],
    bins: usize,
    moving_mask: Option<Arc<MaskVolume>>,
) -> Result<PreparedSamples> {
    let binning = MiBinning::with_moving_mask(
        fixed,
        moving,
        samples,
        &TransformChain::new(),
        bins,
        moving_mask.as_deref(),
    )?;
    let kept: Vec<Option<u32>> = samples
        .par_iter()
        .map(|s| {
            linear_at_point(fixed, *s)
                .filter(|v| v.is_finite())
                .map(|v| binning.fixed_bin(v) as u32)
        })
        .collect();
    let mut points = Vec::with_capacity(samples.len());
    let mut fixed_bin = Vec::with_capacity(samples.len());
    for (s, b) in samples.iter().zip(kept) {
        if let Some(b) = b {
            points.push(*s);
            fixed_bin.push(b);
        }
    }
    Ok(PreparedSamples {
        points,
        fixed_bin,
        binning,
        moving_mask,
    })
}

/// Evaluates the metric of a level. Implemented by the CPU reference ([`CpuLinearEngine`]) and by
/// the GPU backend.
///
/// Preparing a level is `async` like the metric itself ([`LinearMetric`]), so that an engine can
/// wait for its device without blocking; on a native engine the futures are ready when first
/// polled.
#[allow(async_fn_in_trait)]
pub trait LinearEngine: Sync {
    /// The metric of one prepared level.
    type Level<'a>: LinearMetric
    where
        Self: 'a;

    /// A short name for records.
    fn name(&self) -> String;

    /// Builds the metric of a level from its smoothed images and prepared samples.
    async fn prepare_level<'a>(
        &'a self,
        fixed: Volume<f64>,
        moving: Volume<f64>,
        samples: PreparedSamples,
    ) -> Result<Self::Level<'a>>;

    /// Whether every future of this engine is ready when first polled (a native device or the
    /// CPU), so that a stage may wait for it while a thread of its own prepares the next level.
    fn completes_at_once(&self) -> bool {
        false
    }

    async fn prepare_level_borrowed<'a>(
        &'a self,
        fixed: &'a Volume<f64>,
        moving: &'a Volume<f64>,
        samples: PreparedSamples,
    ) -> Result<Self::Level<'a>> {
        self.prepare_level(fixed.clone(), moving.clone(), samples)
            .await
    }
}

/// The `f64` CPU reference engine: [`MattesMi`] on the sampled points.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuLinearEngine;

/// The metric of one level on the CPU.
pub struct CpuLevel<'a> {
    fixed: Cow<'a, Volume<f64>>,
    moving: Cow<'a, Volume<f64>>,
    samples: PreparedSamples,
    chain: TransformChain,
}

impl LinearMetric for CpuLevel<'_> {
    async fn value(&self, t: &LinearMovingTransform) -> Result<f64> {
        Ok(self.evaluate(t, false)?.0)
    }

    async fn value_and_derivative(&self, t: &LinearMovingTransform) -> Result<(f64, Vec<f64>)> {
        self.evaluate(t, true)
    }
}

impl CpuLevel<'_> {
    fn evaluate(&self, t: &LinearMovingTransform, derivative: bool) -> Result<(f64, Vec<f64>)> {
        let inputs = MiInputs {
            fixed: self.fixed.as_ref(),
            moving: self.moving.as_ref(),
            samples: &self.samples.points,
            fixed_transform: &self.chain,
            moving_transform: t,
            fixed_bin: Some(&self.samples.fixed_bin),
            moving_mask: self.samples.moving_mask.as_deref(),
        };
        let mi = MattesMi {
            bins: self.samples.binning.bins,
        };
        let e = mi.evaluate(&self.samples.binning, &inputs, derivative)?;
        Ok((e.value, e.derivative))
    }
}

impl LinearEngine for CpuLinearEngine {
    type Level<'a> = CpuLevel<'a>;

    fn name(&self) -> String {
        "cpu-f64".to_string()
    }

    fn completes_at_once(&self) -> bool {
        true
    }

    async fn prepare_level<'a>(
        &'a self,
        fixed: Volume<f64>,
        moving: Volume<f64>,
        samples: PreparedSamples,
    ) -> Result<CpuLevel<'a>> {
        Ok(CpuLevel {
            fixed: Cow::Owned(fixed),
            moving: Cow::Owned(moving),
            samples,
            chain: TransformChain::new(),
        })
    }

    async fn prepare_level_borrowed<'a>(
        &'a self,
        fixed: &'a Volume<f64>,
        moving: &'a Volume<f64>,
        samples: PreparedSamples,
    ) -> Result<CpuLevel<'a>> {
        Ok(CpuLevel {
            fixed: Cow::Borrowed(fixed),
            moving: Cow::Borrowed(moving),
            samples,
            chain: TransformChain::new(),
        })
    }
}

/// What one level of a linear stage did.
#[derive(Clone, Debug)]
pub struct LinearLevelTrace {
    /// Level index.
    pub level: usize,
    /// Shrink factors applied to the fixed grid.
    pub shrink_factors: [u32; 3],
    /// Voxels of the level grid.
    pub grid_size: [usize; 3],
    /// Samples that entered the metric.
    pub samples: usize,
    /// The optimiser trace.
    pub cg: CgTrace,
    /// Wall-clock seconds of the level (smoothing, sampling, metric set-up and optimisation).
    pub seconds: f64,
    /// Parameters at the end of the level.
    pub parameters: Vec<f64>,
    /// Why the level was skipped (its samples leave the metric undefined), with the parameters
    /// carried over unchanged; `None` for a level that ran.
    pub skipped: Option<String>,
}

/// Result of one linear stage.
#[derive(Clone, Debug)]
pub struct LinearStageResult {
    /// The optimised transform with its centre.
    pub transform: ParametricTransform,
    /// The same as an [`AffineTransform`].
    pub affine: AffineTransform,
    /// Per-level traces.
    pub levels: Vec<LinearLevelTrace>,
    /// Why the stage was dropped: at the level named, an evaluation of the metric had no usable
    /// sample, so the stage contributes the identity (`transform` is the start), as
    /// antsRegistration drops a stage whose metric throws; `levels` holds the levels that ended
    /// before it. `None` for a stage that ran.
    pub dropped: Option<String>,
}

impl LinearStageResult {
    /// The metric value on the last `DIAGNOSTIC` line of the last level (what ANTs prints on
    /// stdout with `--verbose 1`). `None` when the last level took no iteration or the stage
    /// was dropped.
    pub fn final_metric(&self) -> Option<f64> {
        if self.dropped.is_some() {
            return None;
        }
        self.levels.last().and_then(|l| l.cg.final_value())
    }

    /// One message per skipped level and one for a dropped stage, the stage named as `stage`
    /// (for example "rigid stage").
    pub fn warnings(&self, stage: &str) -> Vec<String> {
        let n = self.levels.len();
        self.levels
            .iter()
            .filter_map(|l| {
                l.skipped.as_ref().map(|why| {
                    format!(
                        "{stage}: level {} of {n} (shrink factors {}) was skipped: {why}; \
                         its parameters carry over to the next level",
                        l.level + 1,
                        shrink_text(l.shrink_factors)
                    )
                })
            })
            .chain(self.dropped.as_ref().map(|why| {
                format!(
                    "{stage} was dropped: {why}; as antsRegistration does, the stage contributes \
                     the identity and the next stage starts from the transform before it"
                )
            }))
            .collect()
    }
}

fn kind_label(kind: LinearKind) -> &'static str {
    match kind {
        LinearKind::Rigid => "Rigid",
        LinearKind::Affine => "Affine",
    }
}

fn shrink_text(f: [u32; 3]) -> String {
    format!("{}x{}x{}", f[0], f[1], f[2])
}

/// Why a level's sample set leaves Mattes MI undefined (ITK would throw at the metric's
/// initialisation): no candidate point lands on a fixed voxel, or all that do see one value.
fn degenerate_level(fixed: &Volume<f64>, candidates: &[Vec3]) -> Option<String> {
    let (observed, range) = fixed_sample_range(fixed, candidates, &TransformChain::new());
    match range {
        None => Some(format!(
            "no sample point lands on the fixed image inside the fixed mask, if one is given ({} \
             candidate points on the level grid)",
            candidates.len()
        )),
        Some((lo, hi)) if hi - lo <= f64::EPSILON => Some(format!(
            "the fixed image takes a single value at its {observed} sample point(s) ({} \
             candidate points)",
            candidates.len()
        )),
        _ => None,
    }
}

fn skipped_trace() -> CgTrace {
    CgTrace {
        values: Vec::new(),
        converged_value: None,
        iterations: 0,
        converged: false,
        best_value: f64::NAN,
        scales: Vec::new(),
        initial_learning_rate: 0.0,
        final_learning_rate: 0.0,
        line_search_evaluations: 0,
    }
}

/// Runs one linear stage: the optimised transform starts at `start` and is applied first, then
/// `outer` (the earlier transforms of the composite).
///
/// `fixed` and `moving` are the preprocessed full-resolution images of the first metric. Per
/// level: the fixed grid shrunk by the level factors is the virtual domain, both images are
/// smoothed at full resolution, one sample set is drawn with the next seed of the stage, the
/// metric is initialised, and ITK's conjugate-gradient optimiser runs.
pub fn run_linear_stage<E: LinearEngine>(
    engine: &E,
    recipe: &LinearRecipe,
    fixed: &Volume<f64>,
    moving: &Volume<f64>,
    outer: AffineTransform,
    start: ParametricTransform,
) -> Result<LinearStageResult> {
    run_linear_stage_cached(
        engine,
        recipe,
        fixed,
        moving,
        outer,
        start,
        &mut SmoothCache::default(),
        None,
    )
}

/// Which image pair a [`SmoothCache`] holds smoothed copies of: the buffers, the grid and a
/// fingerprint of sampled voxel values, so a cache handed to another pair (or to a new image
/// that reuses a freed buffer) is emptied instead of answering with the wrong images.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PairId {
    fixed_ptr: usize,
    moving_ptr: usize,
    fixed_len: usize,
    moving_len: usize,
    fixed_size: [usize; 3],
    probe: u64,
}

impl PairId {
    fn of(fixed: &Volume<f64>, moving: &Volume<f64>) -> Self {
        const PROBES: usize = 64;
        let mut probe = 0xcbf2_9ce4_8422_2325u64;
        for vol in [fixed, moving] {
            let data = vol.data();
            for i in 0..PROBES.min(data.len()) {
                let v = data[i * data.len() / PROBES.min(data.len())];
                probe = (probe ^ v.to_bits()).wrapping_mul(0x0100_0000_01b3);
            }
        }
        Self {
            fixed_ptr: fixed.data().as_ptr() as usize,
            moving_ptr: moving.data().as_ptr() as usize,
            fixed_len: fixed.data().len(),
            moving_len: moving.data().len(),
            fixed_size: fixed.grid().size(),
            probe,
        }
    }
}

type SmoothedPair<'r> = (Cow<'r, Volume<f64>>, Cow<'r, Volume<f64>>);

/// Smoothed copies of one image pair per sigma, shared by the stages of a chain (both linear
/// stages smooth the same full-resolution images with the same sigmas) and then by the SyN stage
/// ([`SmoothCache::take`]).
#[derive(Default)]
pub struct SmoothCache {
    owner: Option<PairId>,
    entries: Vec<(u64, bool, Volume<f64>, Volume<f64>)>,
    samples: Vec<(SampleKey, PreparedSamples)>,
    planned: Vec<SampleKey>,
    plan_active: bool,
    plan_pair: Option<PairId>,
}

/// What the prepared samples of a level without a fixed mask depend on: the smoothed pair, the
/// level grid, the generator seed, the sampling percentage and the bin count. The rigid and the
/// affine stage of the cohort recipe share it at every level.
#[derive(Clone, Copy, Debug, PartialEq)]
struct SampleKey {
    pair: PairId,
    sigma: u64,
    voxels: bool,
    grid: Grid,
    seed: u32,
    percentage: u32,
    bins: usize,
}

impl SmoothCache {
    /// Drops every stored pair (the raw images stay with the caller).
    pub fn clear(&mut self) {
        self.entries.clear();
        self.samples.clear();
        self.planned.clear();
        self.plan_active = false;
        self.owner = None;
    }

    /// Drops the sample sets kept for the next linear stage.
    pub fn clear_samples(&mut self) {
        self.samples.clear();
        self.planned.clear();
        self.plan_active = false;
        self.plan_pair = None;
    }

    fn has_smoothed(&self, pair: PairId, sigma: f64, units: SigmaUnits) -> bool {
        let voxels = units == SigmaUnits::Voxels;
        self.owner == Some(pair)
            && self
                .entries
                .iter()
                .any(|(k, v, _, _)| *k == sigma.to_bits() && *v == voxels)
    }

    fn has_samples(&self, key: &SampleKey) -> bool {
        self.samples.iter().any(|(k, _)| k == key)
    }

    /// Records the sample sets that the linear `stages`, run in this order on `fixed` /
    /// `moving`, will draw, so that a stage keeps a copy of a level's samples only when a later
    /// stage draws the same set. Without a plan every stage keeps its samples, as a caller that
    /// runs stages one by one (a linear session) may still run a later one.
    pub fn plan_samples<'r>(
        &mut self,
        fixed: &Volume<f64>,
        moving: &Volume<f64>,
        stages: impl IntoIterator<Item = &'r LinearRecipe>,
    ) {
        let pair = PairId::of(fixed, moving);
        let fixed_grid = *fixed.grid();
        self.clear_samples();
        self.plan_active = true;
        self.plan_pair = Some(pair);
        for recipe in stages {
            if recipe.mask.is_some()
                || recipe.moving_mask.is_some()
                || !recipe.cache_smoothed_images
            {
                continue;
            }
            let mut seeds = SeedSequence::new(recipe.seed);
            for level in 0..recipe.levels() {
                let seed = seeds.next_seed();
                let factors = shrink_factors_per_dimension(
                    recipe.shrink_factors[level],
                    fixed_grid.spacing(),
                );
                let Ok(grid) = level_virtual_grid(&fixed_grid, factors) else {
                    continue;
                };
                self.planned.push(SampleKey {
                    pair,
                    sigma: recipe.smoothing_sigmas[level].to_bits(),
                    voxels: recipe.sigma_units == SigmaUnits::Voxels,
                    grid,
                    seed,
                    percentage: recipe.sampling_percentage.to_bits(),
                    bins: recipe.bins,
                });
            }
        }
    }

    /// Removes one planned use of `key` and tells whether a later stage still plans one (always
    /// `true` without a plan).
    fn consume_planned(&mut self, key: &SampleKey) -> bool {
        if !self.plan_active {
            return true;
        }
        if let Some(at) = self.planned.iter().position(|k| k == key) {
            self.planned.remove(at);
        }
        self.planned.contains(key)
    }

    fn take_samples(&mut self, key: &SampleKey) -> Option<PreparedSamples> {
        let at = self.samples.iter().position(|(k, _)| k == key)?;
        Some(self.samples.swap_remove(at).1)
    }

    /// Removes and returns the smoothed pair stored for `sigma` and `units`, when the cache holds
    /// copies of exactly this `fixed` / `moving` pair.
    pub fn take(
        &mut self,
        fixed: &Volume<f64>,
        moving: &Volume<f64>,
        sigma: f64,
        units: SigmaUnits,
    ) -> Option<(Volume<f64>, Volume<f64>)> {
        if self.owner != Some(PairId::of(fixed, moving)) {
            return None;
        }
        let voxels = units == SigmaUnits::Voxels;
        let key = sigma.to_bits();
        let at = self
            .entries
            .iter()
            .position(|(k, v, _, _)| *k == key && *v == voxels)?;
        let (_, _, f, m) = self.entries.swap_remove(at);
        Some((f, m))
    }

    fn get<'r>(
        &'r mut self,
        fixed: &'r Volume<f64>,
        moving: &'r Volume<f64>,
        sigma: f64,
        units: SigmaUnits,
        retain: bool,
    ) -> Result<SmoothedPair<'r>> {
        if sigma <= 0.0 {
            return Ok((Cow::Borrowed(fixed), Cow::Borrowed(moving)));
        }
        let id = PairId::of(fixed, moving);
        if self.owner != Some(id) {
            self.entries.clear();
            self.samples.clear();
            if self.plan_pair != Some(id) {
                self.planned.clear();
                self.plan_active = false;
            }
            self.owner = Some(id);
        }
        let voxels = units == SigmaUnits::Voxels;
        let key = sigma.to_bits();
        let found = self
            .entries
            .iter()
            .position(|(k, v, _, _)| *k == key && *v == voxels);
        let at = match found {
            Some(at) => at,
            None if retain => {
                let (f, m) = rayon::join(
                    || smooth_for_level(fixed, sigma, units),
                    || smooth_for_level(moving, sigma, units),
                );
                self.entries.push((key, voxels, f?, m?));
                self.entries.len() - 1
            }
            None => {
                let f = smooth_for_level(fixed, sigma, units)?;
                let m = smooth_for_level(moving, sigma, units)?;
                return Ok((Cow::Owned(f), Cow::Owned(m)));
            }
        };
        let (_, _, f, m) = &self.entries[at];
        Ok((Cow::Borrowed(f), Cow::Borrowed(m)))
    }
}

/// [`run_linear_stage`] with an explicit cache of smoothed images.
#[allow(clippy::too_many_arguments)]
pub fn run_linear_stage_cached<E: LinearEngine>(
    engine: &E,
    recipe: &LinearRecipe,
    fixed: &Volume<f64>,
    moving: &Volume<f64>,
    outer: AffineTransform,
    start: ParametricTransform,
    cache: &mut SmoothCache,
    cancel: Option<&AtomicBool>,
) -> Result<LinearStageResult> {
    block_ready(run_linear_stage_cached_async(
        engine, recipe, fixed, moving, outer, start, cache, cancel,
    ))
}

/// What a thread prepares for the next level of a linear stage while the current one runs: the
/// smoothed pair when the cache does not hold it, and the prepared samples (no fixed mask) when
/// the cache does not hold them and their images are at hand.
struct Prefetch {
    grid: Grid,
    sigma: f64,
    smooth: bool,
    samples: Option<SampleKey>,
}

/// The output of [`Prefetch::run`]; a part that failed is left out and computed again by the
/// level itself, so errors appear where they always did.
struct Prefetched {
    sigma: f64,
    smoothed: Option<(Volume<f64>, Volume<f64>)>,
    samples: Option<(SampleKey, PreparedSamples)>,
}

impl Prefetch {
    fn run(
        &self,
        fixed: &Volume<f64>,
        moving: &Volume<f64>,
        recipe: &LinearRecipe,
        spec: SamplingSpec,
    ) -> Prefetched {
        let units = recipe.sigma_units;
        let smoothed = if self.smooth {
            match rayon::join(
                || smooth_for_level(fixed, self.sigma, units),
                || smooth_for_level(moving, self.sigma, units),
            ) {
                (Ok(f), Ok(m)) => Some((f, m)),
                _ => None,
            }
        } else {
            None
        };
        let samples = self.samples.and_then(|key| {
            let (f, m) = match &smoothed {
                Some((f, m)) => (f, m),
                None if self.sigma <= 0.0 => (fixed, moving),
                None => return None,
            };
            let raw =
                metric_sample_points(&self.grid, spec, &mut SeedSequence::new(key.seed), None);
            if degenerate_level(f, &raw).is_some() {
                return None;
            }
            let p = prepare_samples(f, m, &raw, recipe.bins).ok()?;
            (!p.points.is_empty()).then_some((key, p))
        });
        Prefetched {
            sigma: self.sigma,
            smoothed,
            samples,
        }
    }
}

/// The [`Prefetch`] of level `next`, or `None` when the cache already holds everything.
fn next_level_prefetch(
    cache: &SmoothCache,
    fixed: &Volume<f64>,
    moving: &Volume<f64>,
    recipe: &LinearRecipe,
    fixed_grid: &Grid,
    next: usize,
    seeds: &SeedSequence,
) -> Option<Prefetch> {
    let factors = shrink_factors_per_dimension(recipe.shrink_factors[next], fixed_grid.spacing());
    let grid = level_virtual_grid(fixed_grid, factors).ok()?;
    let sigma = recipe.smoothing_sigmas[next];
    let pair = PairId::of(fixed, moving);
    let smooth = sigma > 0.0
        && sigma.to_bits() != recipe.smoothing_sigmas[next - 1].to_bits()
        && !cache.has_smoothed(pair, sigma, recipe.sigma_units);
    let samples = (recipe.mask.is_none() && recipe.moving_mask.is_none())
        .then(|| SampleKey {
            pair,
            sigma: sigma.to_bits(),
            voxels: recipe.sigma_units == SigmaUnits::Voxels,
            grid,
            seed: seeds.peek().wrapping_add(1),
            percentage: recipe.sampling_percentage.to_bits(),
            bins: recipe.bins,
        })
        .filter(|k| !cache.has_samples(k) && (sigma <= 0.0 || smooth));
    (smooth || samples.is_some()).then_some(Prefetch {
        grid,
        sigma,
        smooth,
        samples,
    })
}

/// [`run_linear_stage_cached`] as a future, for an engine that waits for its device.
#[allow(clippy::too_many_arguments)]
pub async fn run_linear_stage_cached_async<E: LinearEngine>(
    engine: &E,
    recipe: &LinearRecipe,
    fixed: &Volume<f64>,
    moving: &Volume<f64>,
    outer: AffineTransform,
    start: ParametricTransform,
    cache: &mut SmoothCache,
    cancel: Option<&AtomicBool>,
) -> Result<LinearStageResult> {
    recipe.validate()?;
    let expected = match recipe.kind {
        LinearKind::Rigid => 6,
        LinearKind::Affine => 12,
    };
    if start.number_of_parameters() != expected {
        return Err(invalid(
            "linear stage",
            "start transform does not match the stage kind",
        ));
    }
    let fixed_grid: Grid = *fixed.grid();
    let mut seeds = SeedSequence::new(recipe.seed);
    let spec = SamplingSpec {
        strategy: SamplingStrategy::Regular,
        percentage: recipe.sampling_percentage,
    };
    let mut current = LinearMovingTransform {
        outer,
        optimised: start,
    };
    let mut levels = Vec::with_capacity(recipe.levels());
    let mut dropped = None;
    let moving_mask = recipe.moving_mask.clone().map(Arc::new);
    for level in 0..recipe.levels() {
        check_cancel(cancel)?;
        let t0 = Stopwatch::start();
        let factors =
            shrink_factors_per_dimension(recipe.shrink_factors[level], fixed_grid.spacing());
        let grid = level_virtual_grid(&fixed_grid, factors)?;
        let sigma = recipe.smoothing_sigmas[level];
        let reuse =
            recipe.mask.is_none() && recipe.moving_mask.is_none() && recipe.cache_smoothed_images;
        let sample_key = reuse.then(|| SampleKey {
            pair: PairId::of(fixed, moving),
            sigma: sigma.to_bits(),
            voxels: recipe.sigma_units == SigmaUnits::Voxels,
            grid,
            seed: seeds.peek(),
            percentage: spec.percentage.to_bits(),
            bins: recipe.bins,
        });
        let prefetch = (cfg!(not(target_arch = "wasm32"))
            && rayon::current_thread_index().is_none()
            && engine.completes_at_once()
            && recipe.cache_smoothed_images
            && level + 1 < recipe.levels())
        .then(|| next_level_prefetch(cache, fixed, moving, recipe, &fixed_grid, level + 1, &seeds))
        .flatten();
        let wanted = sample_key
            .as_ref()
            .is_some_and(|k| cache.consume_planned(k));
        let reused = sample_key.as_ref().and_then(|k| cache.take_samples(k));
        let (fixed_s, moving_s) = cache.get(
            fixed,
            moving,
            sigma,
            recipe.sigma_units,
            recipe.cache_smoothed_images,
        )?;
        let mask = recipe.mask.as_ref();
        let keep = |p: Vec3| match mask {
            Some(m) => m.is_inside(p),
            None => true,
        };
        let (prepared, skip, candidates) = match reused {
            Some(p) => {
                seeds.next_seed();
                let n = p.points.len();
                (Some(p), None, n)
            }
            None => {
                let raw = metric_sample_points(&grid, spec, &mut seeds, Some(&keep));
                let skip = degenerate_level(&fixed_s, &raw);
                let prepared = match skip {
                    Some(_) => None,
                    None => Some(prepare_samples_masked(
                        &fixed_s,
                        &moving_s,
                        &raw,
                        recipe.bins,
                        moving_mask.clone(),
                    )?),
                };
                (prepared, skip, raw.len())
            }
        };
        let skip = match &prepared {
            Some(p) if p.points.is_empty() => Some(format!(
                "no sample point lies inside the fixed image ({candidates} candidate points)"
            )),
            _ => skip,
        };
        let store = match (&sample_key, &prepared, &skip) {
            (Some(k), Some(p), None) if wanted => Some((*k, p.clone())),
            _ => None,
        };
        let Some(prepared) = prepared.filter(|_| skip.is_none()) else {
            levels.push(LinearLevelTrace {
                level,
                shrink_factors: factors,
                grid_size: grid.size(),
                samples: 0,
                cg: skipped_trace(),
                seconds: t0.elapsed().as_secs_f64(),
                parameters: current.optimised.parameters(),
                skipped: skip,
            });
            continue;
        };
        let sample_count = prepared.points.len();
        let corners = corner_points(&grid);
        let settings = CgSettings::ants(
            recipe.gradient_step,
            recipe.iterations[level],
            recipe.convergence_threshold,
            recipe.convergence_window,
        );
        let run = async {
            let metric = engine
                .prepare_level_borrowed(&fixed_s, &moving_s, prepared)
                .await?;
            optimise_level_async(&metric, &corners, current, &settings, cancel).await
        };
        let (outcome, fetched) = match &prefetch {
            Some(p) => std::thread::scope(|s| {
                match std::thread::Builder::new()
                    .spawn_scoped(s, || p.run(fixed, moving, recipe, spec))
                {
                    Ok(job) => {
                        let outcome = block_ready(run);
                        (outcome, job.join().ok())
                    }
                    Err(_) => (block_ready(run), None),
                }
            }),
            None => (run.await, None),
        };
        let (next, cg) = match outcome {
            Ok(done) => done,
            Err(e) if is_no_valid_sample(&e) => {
                dropped = Some(format!(
                    "level {} of {} (shrink factors {}): {e}",
                    level + 1,
                    recipe.levels(),
                    shrink_text(factors)
                ));
                break;
            }
            Err(e) => return Err(e),
        };
        current = next;
        levels.push(LinearLevelTrace {
            level,
            shrink_factors: factors,
            grid_size: grid.size(),
            samples: sample_count,
            cg,
            seconds: t0.elapsed().as_secs_f64(),
            parameters: current.optimised.parameters(),
            skipped: None,
        });
        drop((fixed_s, moving_s));
        if let Some(entry) = store {
            cache.samples.push(entry);
        }
        if let Some(fetched) = fetched.filter(|_| cache.owner == Some(PairId::of(fixed, moving))) {
            if let Some((f, m)) = fetched.smoothed.filter(|_| {
                !cache.has_smoothed(PairId::of(fixed, moving), fetched.sigma, recipe.sigma_units)
            }) {
                let voxels = recipe.sigma_units == SigmaUnits::Voxels;
                cache.entries.push((fetched.sigma.to_bits(), voxels, f, m));
            }
            if let Some(entry) = fetched.samples {
                cache.samples.push(entry);
            }
        }
    }
    if dropped.is_some() {
        return Ok(LinearStageResult {
            transform: start,
            affine: start.to_affine(),
            levels,
            dropped,
        });
    }
    if !levels.is_empty() && levels.iter().all(|l| l.skipped.is_some()) {
        let detail: Vec<String> = levels
            .iter()
            .map(|l| {
                format!(
                    "level {} (shrink factors {}): {}",
                    l.level + 1,
                    shrink_text(l.shrink_factors),
                    l.skipped.as_deref().unwrap_or_default()
                )
            })
            .collect();
        return Err(invalid(
            "linear stage",
            format!(
                "every level of the {} stage has too few usable samples for Mattes mutual \
                 information ({}); use smaller shrink factors, a larger sampling percentage, a \
                 larger fixed mask, or a finer registration grid (iso_mm)",
                kind_label(recipe.kind),
                detail.join("; ")
            ),
        ));
    }
    Ok(LinearStageResult {
        transform: current.optimised,
        affine: current.optimised.to_affine(),
        levels,
        dropped: None,
    })
}

/// The affine transform with the same map and centre `center`.
pub fn with_center(a: &AffineTransform, center: Vec3) -> AffineTransform {
    let offset = a.offset();
    let mc = mat3_mul_vec(&a.matrix, center);
    let translation = vec3_add(vec3_sub(offset, center), mc);
    AffineTransform::new(a.matrix, translation, center)
}

/// Result of [`run_linear_chain`].
#[derive(Clone, Debug)]
pub struct LinearChainResult {
    /// The centre-of-mass initial transform.
    pub initial: AffineTransform,
    /// The rigid stage.
    pub rigid: LinearStageResult,
    /// The affine stage.
    pub affine: LinearStageResult,
    /// `initial(rigid(affine(x)))` collapsed into one affine transform whose centre is the last
    /// linear transform's centre (what `0GenericAffine.mat` and composite element 0 hold).
    pub total: AffineTransform,
}

impl LinearChainResult {
    /// The metric value on the last `DIAGNOSTIC` line of the last (`Affine`) stage.
    pub fn final_metric(&self) -> Option<f64> {
        self.affine.final_metric()
    }
}

/// Centre-of-mass initialisation, then a `Rigid` and an `Affine` stage, each appended to the
/// composite (the optimised transform of a stage is applied first) and centred like the previous
/// linear transform; the result is collapsed as ANTs does.
///
/// `fixed_raw` / `moving_raw` feed the initialiser (the images as the command line names them);
/// `fixed` / `moving` are the preprocessed images the metrics see.
pub fn run_linear_chain<E: LinearEngine>(
    engine: &E,
    rigid: &LinearRecipe,
    affine: &LinearRecipe,
    fixed_raw: &Volume<f64>,
    moving_raw: &Volume<f64>,
    fixed: &Volume<f64>,
    moving: &Volume<f64>,
) -> Result<LinearChainResult> {
    run_linear_chain_cached(
        engine,
        rigid,
        affine,
        fixed_raw,
        moving_raw,
        fixed,
        moving,
        &mut SmoothCache::default(),
        None,
    )
}

/// [`run_linear_chain`] with an explicit cache of smoothed images, left filled for the SyN stage
/// ([`crate::syn::run_syn_cached`]).
#[allow(clippy::too_many_arguments)]
pub fn run_linear_chain_cached<E: LinearEngine>(
    engine: &E,
    rigid: &LinearRecipe,
    affine: &LinearRecipe,
    fixed_raw: &Volume<f64>,
    moving_raw: &Volume<f64>,
    fixed: &Volume<f64>,
    moving: &Volume<f64>,
    cache: &mut SmoothCache,
    cancel: Option<&AtomicBool>,
) -> Result<LinearChainResult> {
    block_ready(run_linear_chain_cached_async(
        engine, rigid, affine, fixed_raw, moving_raw, fixed, moving, cache, cancel,
    ))
}

/// [`run_linear_chain_cached`] as a future, for an engine that waits for its device.
#[allow(clippy::too_many_arguments)]
pub async fn run_linear_chain_cached_async<E: LinearEngine>(
    engine: &E,
    rigid: &LinearRecipe,
    affine: &LinearRecipe,
    fixed_raw: &Volume<f64>,
    moving_raw: &Volume<f64>,
    fixed: &Volume<f64>,
    moving: &Volume<f64>,
    cache: &mut SmoothCache,
    cancel: Option<&AtomicBool>,
) -> Result<LinearChainResult> {
    if rigid.kind != LinearKind::Rigid || affine.kind != LinearKind::Affine {
        return Err(invalid(
            "linear chain",
            "expected a rigid then an affine recipe",
        ));
    }
    let initial = initial_transform(fixed_raw, moving_raw, InitFeature::CentreOfMass)?;
    cache.plan_samples(fixed, moving, [rigid, affine]);
    let rigid_result = match run_linear_stage_cached_async(
        engine,
        rigid,
        fixed,
        moving,
        initial,
        ParametricTransform::euler3d([0.0; 6], initial.center),
        cache,
        cancel,
    )
    .await
    {
        Ok(r) => r,
        Err(e) => {
            cache.clear_samples();
            return Err(e);
        }
    };
    let after_rigid = AffineTransform::compose(&initial, &rigid_result.affine);
    let start_affine = ParametricTransform::affine(&AffineTransform::new(
        crate::linalg::IDENTITY3,
        [0.0; 3],
        rigid_result.affine.center,
    ));
    let affine_result = run_linear_stage_cached_async(
        engine,
        affine,
        fixed,
        moving,
        after_rigid,
        start_affine,
        cache,
        cancel,
    )
    .await;
    cache.clear_samples();
    let affine_result = affine_result?;
    let collapsed = AffineTransform::compose(&after_rigid, &affine_result.affine);
    let total = with_center(&collapsed, affine_result.affine.center);
    Ok(LinearChainResult {
        initial,
        rigid: rigid_result,
        affine: affine_result,
        total,
    })
}

/// Result of [`run_rigid_registration`].
#[derive(Clone, Debug)]
pub struct RigidRegistrationResult {
    /// The centre-of-mass initial transform.
    pub initial: AffineTransform,
    /// The rigid stage.
    pub rigid: LinearStageResult,
    /// `initial(rigid(x))` collapsed into one affine transform (what `0GenericAffine.mat` holds).
    pub total: AffineTransform,
}

impl RigidRegistrationResult {
    /// The metric value on the last `DIAGNOSTIC` line of the last level: the value ANTs prints
    /// on stdout and the score the multi-start picks its best start with.
    pub fn final_metric(&self) -> Option<f64> {
        self.rigid.final_metric()
    }
}

/// Centre-of-mass initialisation followed by one `Rigid` stage, the shape of the
/// `--initial-moving-transform [fixed,moving,1] --transform Rigid[...]` call that registers a
/// second pre-op contrast onto the anchor image.
///
/// `fixed` and `moving` are the images exactly as the command line names them (no winsorising);
/// both the initialiser and the metric see them.
pub fn run_rigid_registration<E: LinearEngine>(
    engine: &E,
    recipe: &LinearRecipe,
    fixed: &Volume<f64>,
    moving: &Volume<f64>,
) -> Result<RigidRegistrationResult> {
    run_rigid_registration_cancellable(engine, recipe, fixed, moving, None)
}

pub fn run_rigid_registration_cancellable<E: LinearEngine>(
    engine: &E,
    recipe: &LinearRecipe,
    fixed: &Volume<f64>,
    moving: &Volume<f64>,
    cancel: Option<&AtomicBool>,
) -> Result<RigidRegistrationResult> {
    if recipe.kind != LinearKind::Rigid {
        return Err(invalid("rigid registration", "expected a rigid recipe"));
    }
    check_cancel(cancel)?;
    let initial = initial_transform(fixed, moving, InitFeature::CentreOfMass)?;
    run_rigid_registration_from_cancellable(engine, recipe, fixed, moving, initial, cancel)
}

/// One `Rigid` stage from an arbitrary initial transform, the shape of
/// `--initial-moving-transform <start> --transform Rigid[...]`: ANTs puts `<start>` into the
/// moving initial composite and optimises a fresh `Euler3DTransform` on top, then collapses
/// `[start, rigid]` into one affine whose centre is the rigid transform's.
pub fn run_rigid_registration_from<E: LinearEngine>(
    engine: &E,
    recipe: &LinearRecipe,
    fixed: &Volume<f64>,
    moving: &Volume<f64>,
    initial: AffineTransform,
) -> Result<RigidRegistrationResult> {
    run_rigid_registration_from_cancellable(engine, recipe, fixed, moving, initial, None)
}

pub fn run_rigid_registration_from_cancellable<E: LinearEngine>(
    engine: &E,
    recipe: &LinearRecipe,
    fixed: &Volume<f64>,
    moving: &Volume<f64>,
    initial: AffineTransform,
    cancel: Option<&AtomicBool>,
) -> Result<RigidRegistrationResult> {
    block_ready(run_rigid_registration_from_cancellable_async(
        engine, recipe, fixed, moving, initial, cancel,
    ))
}

/// [`run_rigid_registration_from_cancellable`] as a future, for an engine that waits for its
/// device.
pub async fn run_rigid_registration_from_cancellable_async<E: LinearEngine>(
    engine: &E,
    recipe: &LinearRecipe,
    fixed: &Volume<f64>,
    moving: &Volume<f64>,
    initial: AffineTransform,
    cancel: Option<&AtomicBool>,
) -> Result<RigidRegistrationResult> {
    if recipe.kind != LinearKind::Rigid {
        return Err(invalid("rigid registration", "expected a rigid recipe"));
    }
    let rigid = run_linear_stage_cached_async(
        engine,
        recipe,
        fixed,
        moving,
        initial,
        ParametricTransform::euler3d([0.0; 6], initial.center),
        &mut SmoothCache::default(),
        cancel,
    )
    .await?;
    let collapsed = AffineTransform::compose(&initial, &rigid.affine);
    let total = with_center(&collapsed, rigid.affine.center);
    Ok(RigidRegistrationResult {
        initial,
        rigid,
        total,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::needless_range_loop)]
mod tests {
    use super::*;
    use crate::linalg::{mat3_max_abs_diff, IDENTITY3};
    use crate::transform::ParametricTransform;

    fn volume(n: usize, spacing: f64, pose: &AffineTransform) -> Volume<f64> {
        let g = Grid::new([n, n, n], [spacing; 3], [0.0; 3], IDENTITY3).unwrap();
        let c = (n as f64 - 1.0) * spacing / 2.0;
        let centres = [
            ([0.0, 0.0, 0.0], 9.0, 0.7),
            ([10.0, 4.0, -3.0], 4.5, 0.9),
            ([-9.0, 7.0, 5.0], 5.0, 0.8),
            ([3.0, -10.0, 6.0], 4.0, 0.6),
            ([-4.0, -5.0, -10.0], 4.5, 0.85),
        ];
        let inv = pose.inverse().unwrap();
        let data = (0..g.num_voxels())
            .map(|lin| {
                let [i, j, k] = g.ijk(lin);
                let p = g.index_to_point([i as f64, j as f64, k as f64]);
                let q = inv.apply(p);
                centres
                    .iter()
                    .map(|(b, s, a)| {
                        let d2 = (q[0] - c - b[0]).powi(2)
                            + (q[1] - c - b[1]).powi(2)
                            + (q[2] - c - b[2]).powi(2);
                        a * (-d2 / (2.0 * s * s)).exp()
                    })
                    .sum::<f64>()
                    / 1.6
            })
            .collect();
        Volume::from_vec(g, data).unwrap()
    }

    fn small_recipe(kind: LinearKind) -> LinearRecipe {
        LinearRecipe {
            iterations: vec![60, 40, 30],
            shrink_factors: vec![4, 2, 1],
            smoothing_sigmas: vec![2.0, 1.0, 0.0],
            ..LinearRecipe::cohort(kind)
        }
    }

    fn chain_recipe(kind: LinearKind) -> LinearRecipe {
        LinearRecipe {
            iterations: vec![15, 10, 8],
            ..small_recipe(kind)
        }
    }

    fn one_level_recipe() -> LinearRecipe {
        LinearRecipe {
            iterations: vec![1],
            shrink_factors: vec![2],
            smoothing_sigmas: vec![1.0],
            ..LinearRecipe::cohort(LinearKind::Rigid)
        }
    }

    #[test]
    fn cohort_recipes_match_the_pipeline_argv() {
        let r = LinearRecipe::cohort_rigid();
        assert_eq!(r.iterations, vec![1000, 500, 250, 100]);
        assert_eq!(r.shrink_factors, vec![8, 4, 2, 1]);
        assert_eq!(r.smoothing_sigmas, vec![3.0, 2.0, 1.0, 0.0]);
        assert_eq!(
            (r.bins, r.sampling_percentage, r.seed),
            (32, 0.25, 20_260_910)
        );
        assert!(r.validate().is_ok());
        let mut bad = r.clone();
        bad.shrink_factors.pop();
        assert!(bad.validate().is_err());
    }

    #[test]
    fn collapse_keeps_the_map_and_changes_only_the_centre() {
        let a = AffineTransform::new(
            [[0.9, 0.1, 0.0], [-0.1, 1.1, 0.05], [0.0, 0.0, 1.0]],
            [1.0, -2.0, 3.0],
            [5.0, 6.0, 7.0],
        );
        let b = with_center(&a, [-3.0, 2.0, 9.0]);
        for p in [[0.0, 0.0, 0.0], [10.0, -4.0, 8.0]] {
            let (x, y) = (a.apply(p), b.apply(p));
            for d in 0..3 {
                assert!((x[d] - y[d]).abs() < 1e-12);
            }
        }
        assert_eq!(mat3_max_abs_diff(&a.matrix, &b.matrix), 0.0);
    }

    #[test]
    fn the_rigid_stage_recovers_a_known_pose_on_the_cpu_reference() {
        let c = 21.0;
        let truth = AffineTransform::new(
            ParametricTransform::euler3d([0.04, -0.03, 0.06, 2.0, -1.5, 1.0], [c; 3])
                .to_affine()
                .matrix,
            [2.0, -1.5, 1.0],
            [c; 3],
        );
        let fixed = volume(43, 1.0, &AffineTransform::identity());
        let moving = volume(43, 1.0, &truth);
        let out = run_linear_stage(
            &CpuLinearEngine,
            &small_recipe(LinearKind::Rigid),
            &fixed,
            &moving,
            AffineTransform::identity(),
            ParametricTransform::euler3d([0.0; 6], [c; 3]),
        )
        .unwrap();
        let pts = [[10.0, 10.0, 10.0], [30.0, 12.0, 25.0], [20.0, 32.0, 14.0]];
        for p in pts {
            let (got, want) = (out.affine.apply(p), truth.apply(p));
            let e = ((got[0] - want[0]).powi(2)
                + (got[1] - want[1]).powi(2)
                + (got[2] - want[2]).powi(2))
            .sqrt();
            assert!(e < 0.6, "point {p:?}: error {e}");
        }
        assert_eq!(out.levels.len(), 3);
        assert!(out.levels.iter().all(|l| l.samples > 100));
    }

    #[test]
    fn the_chain_aligns_a_shifted_pair_and_writes_a_collapsed_affine() {
        let shift = AffineTransform::from_translation([3.0, -2.0, 1.5]);
        let fixed = volume(43, 1.0, &AffineTransform::identity());
        let moving = volume(43, 1.0, &shift);
        let out = run_linear_chain(
            &CpuLinearEngine,
            &chain_recipe(LinearKind::Rigid),
            &chain_recipe(LinearKind::Affine),
            &fixed,
            &moving,
            &fixed,
            &moving,
        )
        .unwrap();
        assert_eq!(out.total.center, out.affine.affine.center);
        for p in [[10.0, 10.0, 10.0], [30.0, 12.0, 25.0]] {
            let (got, want) = (out.total.apply(p), shift.apply(p));
            let e = ((got[0] - want[0]).powi(2)
                + (got[1] - want[1]).powi(2)
                + (got[2] - want[2]).powi(2))
            .sqrt();
            assert!(e < 0.8, "point {p:?}: error {e}");
        }
    }

    #[test]
    fn the_rigid_registration_aligns_a_shifted_pair_and_rejects_an_affine_recipe() {
        let shift = AffineTransform::from_translation([3.0, -2.0, 1.5]);
        let fixed = volume(43, 1.0, &AffineTransform::identity());
        let moving = volume(43, 1.0, &shift);
        let out = run_rigid_registration(
            &CpuLinearEngine,
            &small_recipe(LinearKind::Rigid),
            &fixed,
            &moving,
        )
        .unwrap();
        assert_eq!(out.total.center, out.rigid.affine.center);
        for p in [[10.0, 10.0, 10.0], [30.0, 12.0, 25.0]] {
            let (got, want) = (out.total.apply(p), shift.apply(p));
            let e = ((got[0] - want[0]).powi(2)
                + (got[1] - want[1]).powi(2)
                + (got[2] - want[2]).powi(2))
            .sqrt();
            assert!(e < 0.8, "point {p:?}: error {e}");
        }
        assert!(run_rigid_registration(
            &CpuLinearEngine,
            &small_recipe(LinearKind::Affine),
            &fixed,
            &moving
        )
        .is_err());
    }

    fn dist(a: Vec3, b: Vec3) -> f64 {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    }

    #[test]
    fn a_supplied_start_is_used_and_the_final_metric_is_reported() {
        let c = 21.0;
        let start = AffineTransform::from_translation([2.0, -1.0, 0.5]);
        let truth = AffineTransform::from_translation([3.0, -2.0, 1.5]);
        let fixed = volume(43, 1.0, &AffineTransform::identity());
        let moving = volume(43, 1.0, &truth);
        let out = run_rigid_registration_from(
            &CpuLinearEngine,
            &small_recipe(LinearKind::Rigid),
            &fixed,
            &moving,
            start,
        )
        .unwrap();
        assert_eq!(out.initial, start);
        assert_eq!(out.total.center, out.rigid.affine.center);
        let metric = out.final_metric().expect("the last level took iterations");
        assert!(metric.is_finite());
        assert_eq!(
            out.rigid.levels.last().unwrap().cg.final_value(),
            Some(metric)
        );
        let probe = [c, c, c];
        let start_err = dist(start.apply(probe), truth.apply(probe));
        let total_err = dist(out.total.apply(probe), truth.apply(probe));
        assert!(
            total_err <= start_err + 0.2,
            "start {start_err} total {total_err}"
        );
    }

    #[test]
    fn a_half_mask_shrinks_the_sample_set_of_a_stage() {
        let fixed = volume(43, 1.0, &AffineTransform::identity());
        let moving = volume(43, 1.0, &AffineTransform::identity());
        let start = ParametricTransform::euler3d([0.0; 6], [21.0; 3]);
        let base = run_linear_stage(
            &CpuLinearEngine,
            &one_level_recipe(),
            &fixed,
            &moving,
            AffineTransform::identity(),
            start,
        )
        .unwrap();
        let g = *fixed.grid();
        let half = g.size()[0] / 2;
        let data: Vec<f64> = (0..g.num_voxels())
            .map(|lin| f64::from(u8::from(g.ijk(lin)[0] >= half)))
            .collect();
        let mask = MaskVolume::from_volume(Volume::from_vec(g, data).unwrap());
        let recipe = one_level_recipe().with_mask(mask);
        let masked = run_linear_stage(
            &CpuLinearEngine,
            &recipe,
            &fixed,
            &moving,
            AffineTransform::identity(),
            start,
        )
        .unwrap();
        assert!(masked.levels[0].samples < base.levels[0].samples);
    }

    fn plane_mask_missed_by_coarse_level(fixed: &Volume<f64>, shrink: u32) -> MaskVolume {
        let g = *fixed.grid();
        let coarse =
            level_virtual_grid(&g, shrink_factors_per_dimension(shrink, g.spacing())).unwrap();
        let hit: Vec<usize> = (0..coarse.num_voxels())
            .map(|lin| {
                let [i, j, k] = coarse.ijk(lin);
                let p = coarse.index_to_point([i as f64, j as f64, k as f64]);
                (g.point_to_index(p)[0] + 0.5).floor() as usize
            })
            .collect();
        let n = g.size()[0];
        let plane = (2..n - 2).find(|x| !hit.contains(x)).unwrap();
        let data: Vec<f64> = (0..g.num_voxels())
            .map(|lin| f64::from(u8::from(g.ijk(lin)[0] == plane)))
            .collect();
        MaskVolume::from_volume(Volume::from_vec(g, data).unwrap())
    }

    #[test]
    fn a_level_without_samples_is_skipped_and_the_finer_levels_run() {
        let fixed = volume(30, 1.0, &AffineTransform::identity());
        let moving = volume(30, 1.0, &AffineTransform::identity());
        let start = ParametricTransform::euler3d([0.0; 6], [14.5; 3]);
        let recipe = LinearRecipe {
            iterations: vec![5, 5],
            shrink_factors: vec![6, 1],
            smoothing_sigmas: vec![0.0, 0.0],
            ..LinearRecipe::cohort(LinearKind::Rigid)
        }
        .with_mask(plane_mask_missed_by_coarse_level(&fixed, 6));
        let out = run_linear_stage(
            &CpuLinearEngine,
            &recipe,
            &fixed,
            &moving,
            AffineTransform::identity(),
            start,
        )
        .unwrap();
        assert_eq!(out.levels.len(), 2);
        assert_eq!(out.levels[0].samples, 0);
        assert_eq!(out.levels[0].cg.iterations, 0);
        assert_eq!(out.levels[0].parameters, start.parameters());
        let why = out.levels[0].skipped.clone().unwrap();
        assert!(why.contains("candidate points"), "{why}");
        assert!(out.levels[1].skipped.is_none());
        assert!(out.levels[1].samples > 0);
        let warnings = out.warnings("rigid stage");
        assert_eq!(warnings.len(), 1);
        assert!(
            warnings[0].starts_with("rigid stage: level 1 of 2 (shrink factors 6x6x6) was skipped"),
            "{}",
            warnings[0]
        );

        let coarse_only = LinearRecipe {
            iterations: vec![5],
            shrink_factors: vec![6],
            smoothing_sigmas: vec![0.0],
            ..recipe
        };
        let e = run_linear_stage(
            &CpuLinearEngine,
            &coarse_only,
            &fixed,
            &moving,
            AffineTransform::identity(),
            start,
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("every level of the Rigid stage"), "{e}");
        assert!(e.contains("level 1 (shrink factors 6x6x6)"), "{e}");
        assert!(e.contains("candidate points"), "{e}");
        assert!(e.contains("smaller shrink factors"), "{e}");
    }

    #[test]
    fn a_stage_whose_metric_loses_every_sample_is_dropped_as_ants_drops_it() {
        let fixed = volume(30, 1.0, &AffineTransform::identity());
        let moving = volume(
            30,
            1.0,
            &AffineTransform::from_translation([1.0, -0.5, 0.5]),
        );
        let start =
            ParametricTransform::affine(&AffineTransform::new(IDENTITY3, [0.0; 3], [14.5; 3]));
        let recipe = LinearRecipe {
            iterations: vec![5, 5],
            shrink_factors: vec![2, 1],
            smoothing_sigmas: vec![1.0, 0.0],
            gradient_step: 1.0e4,
            ..LinearRecipe::cohort(LinearKind::Affine)
        };
        let out = run_linear_stage(
            &CpuLinearEngine,
            &recipe,
            &fixed,
            &moving,
            AffineTransform::identity(),
            start,
        )
        .unwrap();
        let why = out.dropped.clone().unwrap();
        assert!(
            why.starts_with(
                "level 1 of 2 (shrink factors 2x2x2): mattes: all samples map outside the moving \
                 image buffer"
            ),
            "{why}"
        );
        assert!(out.levels.is_empty());
        assert_eq!(out.transform, start);
        assert_eq!(out.affine, start.to_affine());
        assert_eq!(out.final_metric(), None);
        let warnings = out.warnings("affine stage");
        assert_eq!(warnings.len(), 1);
        assert!(
            warnings[0].starts_with("affine stage was dropped: level 1 of 2"),
            "{}",
            warnings[0]
        );

        let ran = run_linear_stage(
            &CpuLinearEngine,
            &LinearRecipe {
                gradient_step: 0.1,
                ..recipe.clone()
            },
            &fixed,
            &moving,
            AffineTransform::identity(),
            start,
        )
        .unwrap();
        assert!(ran.dropped.is_none());
        assert!(ran.warnings("affine stage").is_empty());
        assert!(ran.final_metric().is_some());

        let late = run_linear_stage(
            &CpuLinearEngine,
            &LinearRecipe {
                iterations: vec![0, 5],
                ..recipe.clone()
            },
            &fixed,
            &moving,
            AffineTransform::identity(),
            start,
        )
        .unwrap();
        let why = late.dropped.clone().unwrap();
        assert!(
            why.starts_with("level 2 of 2 (shrink factors 1x1x1)"),
            "{why}"
        );
        assert_eq!(late.levels.len(), 1);
        assert_eq!(late.transform, start);
        assert_eq!(late.final_metric(), None);

        let flat = Volume::from_vec(*moving.grid(), vec![0.5; moving.grid().num_voxels()]).unwrap();
        let e = run_linear_stage(
            &CpuLinearEngine,
            &recipe,
            &fixed,
            &flat,
            AffineTransform::identity(),
            start,
        )
        .unwrap_err();
        assert!(!is_no_valid_sample(&e), "{e}");
    }

    #[test]
    fn a_level_with_one_fixed_value_is_skipped() {
        let g = Grid::new([24, 24, 24], [1.0; 3], [0.0; 3], IDENTITY3).unwrap();
        let fixed = Volume::from_vec(g, vec![1.0; g.num_voxels()]).unwrap();
        let moving = volume(24, 1.0, &AffineTransform::identity());
        let recipe = LinearRecipe {
            iterations: vec![3],
            shrink_factors: vec![2],
            smoothing_sigmas: vec![0.0],
            ..LinearRecipe::cohort(LinearKind::Rigid)
        };
        let e = run_linear_stage(
            &CpuLinearEngine,
            &recipe,
            &fixed,
            &moving,
            AffineTransform::identity(),
            ParametricTransform::euler3d([0.0; 6], [11.5; 3]),
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("takes a single value"), "{e}");
    }

    #[test]
    fn the_smooth_cache_only_answers_for_the_pair_it_was_filled_with() {
        let a = volume(12, 2.0, &AffineTransform::identity());
        let b = volume(12, 2.0, &AffineTransform::identity());
        let other = volume(
            12,
            2.0,
            &AffineTransform::new(IDENTITY3, [3.0, 0.0, 0.0], [0.0; 3]),
        );
        let mut cache = SmoothCache::default();
        let (f, m) = cache.get(&a, &b, 1.5, SigmaUnits::Voxels, true).unwrap();
        let (f, m) = (f.into_owned(), m.into_owned());
        assert_eq!(f, smooth_for_level(&a, 1.5, SigmaUnits::Voxels).unwrap());
        assert_eq!(m, smooth_for_level(&b, 1.5, SigmaUnits::Voxels).unwrap());
        assert!(cache.take(&a, &other, 1.5, SigmaUnits::Voxels).is_none());
        assert!(cache.take(&a, &b, 1.5, SigmaUnits::Millimetres).is_none());
        assert!(cache.take(&a, &b, 2.5, SigmaUnits::Voxels).is_none());
        let (tf, tm) = cache.take(&a, &b, 1.5, SigmaUnits::Voxels).unwrap();
        assert_eq!((tf, tm), (f, m));
        assert!(cache.take(&a, &b, 1.5, SigmaUnits::Voxels).is_none());

        cache.get(&a, &b, 1.5, SigmaUnits::Voxels, true).unwrap();
        cache
            .get(&a, &other, 1.5, SigmaUnits::Voxels, true)
            .unwrap();
        assert!(cache.take(&a, &b, 1.5, SigmaUnits::Voxels).is_none());
    }

    #[test]
    fn a_stage_keeps_samples_only_for_a_later_stage_that_draws_them() {
        let fixed = volume(16, 1.0, &AffineTransform::identity());
        let moving = volume(16, 1.0, &AffineTransform::identity());
        let rigid = chain_recipe(LinearKind::Rigid);
        let affine = chain_recipe(LinearKind::Affine);
        let mut cache = SmoothCache::default();
        cache.plan_samples(&fixed, &moving, [&rigid, &affine]);
        let keys = cache.planned.clone();
        let n = rigid.levels();
        assert_eq!(keys.len(), 2 * n);
        for k in &keys[..n] {
            assert!(cache.consume_planned(k));
        }
        for k in &keys[n..] {
            assert!(!cache.consume_planned(k));
        }
        assert!(cache.planned.is_empty());
    }

    #[test]
    fn without_a_plan_every_stage_keeps_its_samples() {
        let fixed = volume(16, 1.0, &AffineTransform::identity());
        let moving = volume(16, 1.0, &AffineTransform::identity());
        let rigid = chain_recipe(LinearKind::Rigid);
        let mut cache = SmoothCache::default();
        cache.plan_samples(&fixed, &moving, [&rigid]);
        let key = cache.planned[0];
        cache.clear_samples();
        assert!(cache.consume_planned(&key));
        assert!(cache.consume_planned(&key));
    }

    #[test]
    fn a_plan_survives_the_first_smoothing_of_its_pair_and_is_dropped_for_another_pair() {
        let fixed = volume(16, 1.0, &AffineTransform::identity());
        let moving = volume(16, 1.0, &AffineTransform::identity());
        let other = volume(12, 1.0, &AffineTransform::identity());
        let rigid = chain_recipe(LinearKind::Rigid);
        let affine = chain_recipe(LinearKind::Affine);
        let mut cache = SmoothCache::default();
        cache.plan_samples(&fixed, &moving, [&rigid, &affine]);
        let key = cache.planned[0];
        cache
            .get(&fixed, &moving, 1.0, SigmaUnits::Voxels, true)
            .unwrap();
        assert!(cache.consume_planned(&key));
        assert!(!cache.consume_planned(&key));
        cache.plan_samples(&fixed, &moving, [&rigid, &affine]);
        cache
            .get(&other, &other, 1.0, SigmaUnits::Voxels, true)
            .unwrap();
        assert!(cache.planned.is_empty() && !cache.plan_active);
    }
}

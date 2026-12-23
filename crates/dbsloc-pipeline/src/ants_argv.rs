// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

//! Argument vectors for ANTs / N4 (`specs/02` §4.1, `specs/03` §5.1–§5.2, `specs/04` §5).
//!
//! The only argv builders in Wyss DBS Localizer; Python reaches them through the `dbsloc_reconstruct`
//! extension.

use std::path::Path;

use fastwarp_reg::recipe::SynRecipe;

use crate::options::SynPreset;

/// Fixed `antsRegistration --random-seed`.
///
/// ANTs seeds from the **system clock** by default and the MI metric samples voxels randomly,
/// so an unseeded run is never repeatable. A seed alone is **not** sufficient: measured
/// 2026-09-10 on a synthetic pair, hashing the warped output over three runs each, `seed + 1
/// ITK thread` was identical 3/3 while `seed + 2 threads` and `no seed + 1 thread` both varied
/// every time. The multi-threaded metric sums in a nondeterministic order and floating-point
/// addition is not associative, so bit-identical output needs the seed **and**
/// `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1` (`RunOptions::ants_max_threads = Some(1)`). The
/// seed is set unconditionally because it is free and necessary; single-threading is not,
/// because it costs real time on a 0.5 mm template. ANTs requires a nonzero value.
pub const ANTS_RANDOM_SEED: u32 = 20260910;

fn s(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

/// Build `N4BiasFieldCorrection` argv.
pub fn build_n4_argv(n4_bin: &Path, input: &Path, output: &Path) -> Vec<String> {
    vec![
        s(n4_bin),
        "-d".into(),
        "3".into(),
        "-i".into(),
        s(input),
        "-o".into(),
        s(output),
    ]
}

fn mi_stage(fix: &str, mov: &str) -> Vec<String> {
    vec![
        "--metric".into(),
        format!("MI[{fix},{mov},1,32,Regular,0.25]"),
        "--convergence".into(),
        "[1000x500x250x100,1e-6,10]".into(),
        "--shrink-factors".into(),
        "8x4x2x1".into(),
        "--smoothing-sigmas".into(),
        "3x2x1x0vox".into(),
    ]
}

/// Build `antsRegistration` argv for **rigid** CT-to-anchor coregistration (`specs/03` §5.2).
///
/// The CT and the MR image the same head, so the map is rigid; the affine stage this once
/// carried measured scale errors of 6–11 % on five of ten Lead-Tutor subjects (2026-09-11)
/// and displaced one lead by 7 mm.
///
/// `init` = `None` keeps the centre-of-mass initialiser `[fixed,moving,1]`; `Some(path)` passes
/// the transform file verbatim (`specs/03` §5.1 step 4: the best multi-start coarse result).
/// `fixed_mask` adds `--masks [<fixed_mask>,NULL]` (same step: the eroded non-zero anchor mask,
/// so defaced blank regions do not enter the metric).
pub fn build_ants_ct_coreg_argv(
    ants_bin: &Path,
    moving: &Path,
    fixed: &Path,
    out_prefix: &Path,
    init: Option<&Path>,
    fixed_mask: Option<&Path>,
    extra: &[String],
) -> Vec<String> {
    let pfx = s(out_prefix);
    let mov = s(moving);
    let fix = s(fixed);
    let init_arg = match init {
        Some(p) => s(p),
        None => format!("[{fix},{mov},1]"),
    };
    let mut v = vec![
        s(ants_bin),
        "--dimensionality".into(),
        "3".into(),
        "--output".into(),
        format!("[{pfx},{pfx}_Warped.nii.gz]"),
        "--initial-moving-transform".into(),
        init_arg,
        "--transform".into(),
        "Rigid[0.1]".into(),
    ];
    v.extend(mi_stage(&fix, &mov));
    if let Some(mask) = fixed_mask {
        v.push("--masks".into());
        v.push(format!("[{},NULL]", s(mask)));
    }
    v.push("--random-seed".into());
    v.push(ANTS_RANDOM_SEED.to_string());
    v.extend(extra.iter().cloned());
    v
}

/// Coarse rigid schedule of the CT → anchor multi-start (`specs/03` §5.1 step 3).
pub const COARSE_RIGID_TRANSFORM: &str = "Rigid[0.1]";
pub const COARSE_RIGID_CONVERGENCE: &str = "[200x100,1e-6,10]";
pub const COARSE_RIGID_SHRINK_FACTORS: &str = "8x4";
pub const COARSE_RIGID_SMOOTHING_SIGMAS: &str = "3x2vox";

/// One coarse rigid start of the CT → anchor multi-start (`specs/03` §5.1 step 3).
///
/// Two levels, no warped image (`--output [<work_prefix>]`), `--verbose 1` so the
/// `DIAGNOSTIC` lines carrying the metric reach stdout; `extra` is the same pass-through list
/// the full stage receives.
pub fn build_ants_ct_coarse_argv(
    ants_bin: &Path,
    moving: &Path,
    fixed: &Path,
    work_prefix: &Path,
    init: &Path,
    extra: &[String],
) -> Vec<String> {
    let pfx = s(work_prefix);
    let mov = s(moving);
    let fix = s(fixed);
    let mut v = vec![
        s(ants_bin),
        "--dimensionality".into(),
        "3".into(),
        "--output".into(),
        format!("[{pfx}]"),
        "--initial-moving-transform".into(),
        s(init),
        "--transform".into(),
        COARSE_RIGID_TRANSFORM.into(),
        "--metric".into(),
        format!("MI[{fix},{mov},1,32,Regular,0.25]"),
        "--convergence".into(),
        COARSE_RIGID_CONVERGENCE.into(),
        "--shrink-factors".into(),
        COARSE_RIGID_SHRINK_FACTORS.into(),
        "--smoothing-sigmas".into(),
        COARSE_RIGID_SMOOTHING_SIGMAS.into(),
        "--random-seed".into(),
        ANTS_RANDOM_SEED.to_string(),
        "--verbose".into(),
        "1".into(),
    ];
    v.extend(extra.iter().cloned());
    v
}

pub fn build_ants_mr_coreg_argv(
    ants_bin: &Path,
    moving: &Path,
    fixed: &Path,
    out_prefix: &Path,
    init: Option<&Path>,
    extra: &[String],
) -> Vec<String> {
    build_ants_ct_coreg_argv(ants_bin, moving, fixed, out_prefix, init, None, extra)
}

fn is_verbose_flag(token: &str) -> bool {
    token == "--verbose" || token == "-v" || token.starts_with("--verbose=")
}

/// Whether these ANTs arguments ask for the detailed output.
pub(crate) fn asks_for_verbose(args: &[String]) -> bool {
    let Some(i) = args.iter().position(|a| is_verbose_flag(a)) else {
        return false;
    };
    let value = match args[i].split_once('=') {
        Some((_, v)) => Some(v),
        None => args
            .get(i + 1)
            .map(String::as_str)
            .filter(|v| !v.starts_with('-')),
    };
    value != Some("0")
}

/// The pass-through list with exactly one `--verbose 1`, so that `antsRegistration` prints the
/// `DIAGNOSTIC` lines carrying the metric.
pub(crate) fn diagnostic_extra(extra: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(extra.len() + 2);
    let mut after_flag = false;
    for token in extra {
        if is_verbose_flag(token) {
            after_flag = !token.contains('=');
            continue;
        }
        if std::mem::take(&mut after_flag) && !token.starts_with('-') {
            continue;
        }
        out.push(token.clone());
    }
    out.extend(["--verbose".to_owned(), "1".to_owned()]);
    out
}

/// The number of levels over all stages of these `antsRegistration` arguments.
pub(crate) fn configured_levels(argv: &[String]) -> usize {
    argv.windows(2)
        .filter(|w| w[0] == "--shrink-factors")
        .map(|w| w[1].split('x').count())
        .sum()
}

pub const PRECOREG_CONVERGENCE: &str = "[1000x500x250,1e-6,10]";
pub const PRECOREG_SHRINK_FACTORS: &str = "4x2x1";
pub const PRECOREG_SMOOTHING_SIGMAS: &str = "2x1x0vox";

pub fn build_ants_precoreg_argv(
    ants_bin: &Path,
    moving: &Path,
    fixed: &Path,
    out_prefix: &Path,
    extra: &[String],
) -> Vec<String> {
    let mov = s(moving);
    let fix = s(fixed);
    let mut v = vec![
        s(ants_bin),
        "--dimensionality".into(),
        "3".into(),
        "--output".into(),
        format!("[{}]", s(out_prefix)),
        "--initial-moving-transform".into(),
        format!("[{fix},{mov},1]"),
        "--transform".into(),
        "Rigid[0.1]".into(),
        "--metric".into(),
        format!("MI[{fix},{mov},1,32,Regular,0.25]"),
        "--convergence".into(),
        PRECOREG_CONVERGENCE.into(),
        "--shrink-factors".into(),
        PRECOREG_SHRINK_FACTORS.into(),
        "--smoothing-sigmas".into(),
        PRECOREG_SMOOTHING_SIGMAS.into(),
        "--random-seed".into(),
        ANTS_RANDOM_SEED.to_string(),
    ];
    v.extend(extra.iter().cloned());
    v
}

pub const MULTISPECTRAL_CC_WEIGHT: &str = "0.5";

/// The voxel size (mm) of the template Lead-DBS's SyN schedules are written for.
pub const LEADDBS_TEMPLATE_VOXEL_MM: f64 = 0.5;
const SHRINK_ROUNDING_EPSILON: f64 = 1e-9;
const SCRF_REFERENCE_SHRINK: [u32; 4] = [4, 4, 2, 1];
const SCRF_REFERENCE_SIGMAS_VOX: [f64; 4] = [2.0, 2.0, 1.0, 1.0];
const LEADDBS_SYN_GRADIENT_STEP: f64 = 0.3;
const LEADDBS_SYN_UPDATE_FIELD_VARIANCE: f64 = 4.0;
const LEADDBS_SYN_TOTAL_FIELD_VARIANCE: f64 = 3.0;
const LEADDBS_SYN_ITERATIONS: [u32; 4] = [1000, 500, 500, 0];
const LEADDBS_SYN_CONVERGENCE_THRESHOLD: f64 = 1e-7;
const LEADDBS_SYN_CONVERGENCE_WINDOW: usize = 7;
const LEADDBS_SYN_SHRINK: [u32; 4] = [8, 4, 4, 1];
const LEADDBS_SYN_SIGMAS_VOX: [f64; 4] = [4.0, 3.0, 1.0, 1.0];

/// A shrink / smoothing schedule written in voxels of Lead-DBS's 0.5 mm template, kept in
/// millimetres on a grid of `voxel_mm` voxels: shrink factors rounded to whole numbers of at
/// least 1 with the last level always 1, sigmas rounded to 0.001 voxel.
fn leaddbs_schedule_on(shrink: &[u32], sigmas: &[f64], voxel_mm: f64) -> (Vec<u32>, Vec<f64>) {
    let voxel = if voxel_mm.is_finite() && voxel_mm > 0.0 {
        voxel_mm
    } else {
        LEADDBS_TEMPLATE_VOXEL_MM
    };
    let ratio = LEADDBS_TEMPLATE_VOXEL_MM / voxel;
    let last = shrink.len().saturating_sub(1);
    let shrink_factors = shrink
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if i == last {
                1
            } else {
                ((f64::from(*s) * ratio + SHRINK_ROUNDING_EPSILON).round() as u32).max(1)
            }
        })
        .collect();
    let smoothing_sigmas = sigmas
        .iter()
        .map(|s| (s * ratio * 1000.0).round() / 1000.0)
        .collect();
    (shrink_factors, smoothing_sigmas)
}

/// The whole-brain SyN preset of a normalization and the registration voxel size (mm) its
/// millimetre schedules are expressed on (`specs/04` §5.2a, §5.2b).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SynSchedule {
    pub preset: SynPreset,
    pub voxel_mm: f64,
}

impl SynSchedule {
    /// Our preset; the voxel size matters only to the subcortical refine.
    pub const OURS: SynSchedule = SynSchedule {
        preset: SynPreset::Ours,
        voxel_mm: LEADDBS_TEMPLATE_VOXEL_MM,
    };

    pub fn new(preset: SynPreset, voxel_mm: f64) -> Self {
        SynSchedule { preset, voxel_mm }
    }

    /// The whole-brain SyN stage for `channels` channels: ours (`specs/04` §5.1) or Lead-DBS's
    /// parameters and schedule with our metrics and weights (§5.2b).
    pub fn main(&self, channels: usize) -> SynRecipe {
        let ours = SynRecipe::cohort_channels(channels);
        let base = if self.preset.leaddbs_schedule() {
            let (shrink_factors, smoothing_sigmas) =
                leaddbs_schedule_on(&LEADDBS_SYN_SHRINK, &LEADDBS_SYN_SIGMAS_VOX, self.voxel_mm);
            SynRecipe {
                iterations: LEADDBS_SYN_ITERATIONS.to_vec(),
                convergence_threshold: LEADDBS_SYN_CONVERGENCE_THRESHOLD,
                convergence_window: LEADDBS_SYN_CONVERGENCE_WINDOW,
                shrink_factors,
                smoothing_sigmas,
                ..ours
            }
        } else {
            ours
        };
        if self.preset.leaddbs_transform() {
            leaddbs_transform(base)
        } else {
            base
        }
    }

    /// The subcortical refine stage (`specs/04` §5.2a): Lead-DBS's refine schedule, with the
    /// transform parameters of the whole-brain stage, as Lead-DBS uses its preset's for both.
    pub fn refine(&self, channels: usize) -> SynRecipe {
        let (shrink_factors, smoothing_sigmas) = leaddbs_schedule_on(
            &SCRF_REFERENCE_SHRINK,
            &SCRF_REFERENCE_SIGMAS_VOX,
            self.voxel_mm,
        );
        let base = SynRecipe {
            iterations: vec![200, 50, 10, 0],
            convergence_threshold: 1e-6,
            convergence_window: 7,
            shrink_factors,
            smoothing_sigmas,
            ..SynRecipe::cohort_channels(channels)
        };
        if self.preset.leaddbs_transform() {
            leaddbs_transform(base)
        } else {
            base
        }
    }
}

fn leaddbs_transform(r: SynRecipe) -> SynRecipe {
    SynRecipe {
        gradient_step: LEADDBS_SYN_GRADIENT_STEP,
        update_field_variance: LEADDBS_SYN_UPDATE_FIELD_VARIANCE,
        total_field_variance: LEADDBS_SYN_TOTAL_FIELD_VARIANCE,
        ..r
    }
}

/// The subcortical refine SyN stage of `ants_scrf` (`specs/04` §5.2a) for `channels` channels on
/// a registration grid of `voxel_mm` voxels: the transform, metrics and weights of the main SyN
/// stage with Lead-DBS's refine schedule `[200x50x10x0,1e-6,7]`, `4x4x2x1`, `2x2x1x1vox` on its
/// 0.5 mm template, kept in millimetres (level voxels 2, 2, 1, 0.5 mm; sigmas 1, 1, 0.5, 0.5 mm):
/// shrink factors rounded to whole numbers of at least 1 with the last level always 1, sigmas in
/// voxels of `voxel_mm`. On a 1 mm grid: `2x2x1x1`, `1x1x0.5x0.5vox`. The mask is the caller's
/// to set.
pub fn scrf_syn_recipe(channels: usize, voxel_mm: f64) -> SynRecipe {
    SynSchedule::new(SynPreset::Ours, voxel_mm).refine(channels)
}

/// Build the `antsRegistration` argv of `specs/04` §5.1 with our SyN stage (`ours`,
/// `SyN[0.1,3,0]`), for the space bridge and research tools only; the normalization stage uses
/// [`build_ants_normalize_argv`] with the run's preset (`specs/04` §5.2b, default
/// `leaddbs_transform`).
pub fn build_ants_syn_argv(
    ants_bin: &Path,
    moving: &Path,
    fixed: &Path,
    out_prefix: &Path,
    extra: &[String],
) -> Vec<String> {
    syn_argv(
        ants_bin,
        moving,
        fixed,
        None,
        None,
        SynSchedule::OURS,
        out_prefix,
        extra,
    )
}

/// The normalization argv of `specs/04` §5.1–§5.2b: [`build_ants_syn_argv`] (`t2` = `None`) or
/// [`build_ants_syn_multispectral_argv`] (`t2` = `(moving T2, fixed T2)`) with the whole-brain
/// SyN stage of `syn` ([`SynSchedule::main`]), and with `scrf` = the mask the subcortical refine
/// SyN stage after it ([`SynSchedule::refine`]), its fixed mask `scrf`, every earlier stage with
/// `--masks [NULL,NULL]`.
#[allow(clippy::too_many_arguments)]
pub fn build_ants_normalize_argv(
    ants_bin: &Path,
    moving: &Path,
    fixed: &Path,
    t2: Option<(&Path, &Path)>,
    scrf: Option<&Path>,
    syn: SynSchedule,
    out_prefix: &Path,
    extra: &[String],
) -> Vec<String> {
    syn_argv(ants_bin, moving, fixed, t2, scrf, syn, out_prefix, extra)
}

/// The two-channel argv of `specs/04` §5.2 with our SyN stage (`ours`), for the space bridge and
/// research tools only; the normalization stage uses [`build_ants_normalize_argv`].
pub fn build_ants_syn_multispectral_argv(
    ants_bin: &Path,
    moving: &Path,
    fixed: &Path,
    moving_t2: &Path,
    fixed_t2: &Path,
    out_prefix: &Path,
    extra: &[String],
) -> Vec<String> {
    syn_argv(
        ants_bin,
        moving,
        fixed,
        Some((moving_t2, fixed_t2)),
        None,
        SynSchedule::OURS,
        out_prefix,
        extra,
    )
}

const NO_MASKS: &str = "[NULL,NULL]";

#[allow(clippy::too_many_arguments)]
fn syn_argv(
    ants_bin: &Path,
    moving: &Path,
    fixed: &Path,
    t2: Option<(&Path, &Path)>,
    scrf: Option<&Path>,
    syn: SynSchedule,
    out_prefix: &Path,
    extra: &[String],
) -> Vec<String> {
    let masks = |v: &mut Vec<String>| {
        if scrf.is_some() {
            v.extend(["--masks".into(), NO_MASKS.into()]);
        }
    };
    let pfx = s(out_prefix);
    let mov = s(moving);
    let fix = s(fixed);
    let mut v = vec![
        s(ants_bin),
        "--dimensionality".into(),
        "3".into(),
        "--output".into(),
        format!("[{pfx},{pfx}_Warped.nii.gz]"),
        "--winsorize-image-intensities".into(),
        "[0.005,0.995]".into(),
        "--use-histogram-matching".into(),
        "0".into(),
        "--initial-moving-transform".into(),
        format!("[{fix},{mov},1]"),
        "--transform".into(),
        "Rigid[0.1]".into(),
    ];
    v.extend(mi_stage(&fix, &mov));
    masks(&mut v);
    v.extend(["--transform".into(), "Affine[0.1]".into()]);
    v.extend(mi_stage(&fix, &mov));
    masks(&mut v);
    let channels: Vec<(String, String)> = std::iter::once((fix.clone(), mov.clone()))
        .chain(t2.map(|(mov2, fix2)| (s(fix2), s(mov2))))
        .collect();
    let pairs: Vec<(&str, &str)> = channels
        .iter()
        .map(|(f, m)| (f.as_str(), m.as_str()))
        .collect();
    v.extend(syn.main(pairs.len()).to_ants_args(&pairs));
    if let Some(mask) = scrf {
        masks(&mut v);
        v.extend(syn.refine(pairs.len()).to_ants_args(&pairs));
        v.extend(["--masks".into(), format!("[{},NULL]", s(mask))]);
    }
    v.extend([
        "--write-composite-transform".into(),
        "1".into(),
        "--random-seed".into(),
        ANTS_RANDOM_SEED.to_string(),
    ]);
    v.extend(extra.iter().cloned());
    v
}

const APPLY_TRANSFORMS_PASS_THROUGH: [&str; 5] = [
    "--float",
    "--verbose",
    "--default-value",
    "--output-data-type",
    "--input-image-type",
];

pub fn apply_transforms_extra(extra: &[String]) -> Vec<String> {
    let mut keep = false;
    extra
        .iter()
        .filter(|token| {
            if token.starts_with("--") {
                keep = APPLY_TRANSFORMS_PASS_THROUGH.contains(&token.as_str());
            }
            keep
        })
        .cloned()
        .collect()
}

/// Build `antsApplyTransforms` argv to warp a CT into template space.
pub fn build_ants_apply_transforms_argv(
    apply_bin: &Path,
    input: &Path,
    reference: &Path,
    output: &Path,
    transform: &Path,
    extra: &[String],
) -> Vec<String> {
    let mut v = vec![
        s(apply_bin),
        "-d".into(),
        "3".into(),
        "-i".into(),
        s(input),
        "-r".into(),
        s(reference),
        "-o".into(),
        s(output),
        "-n".into(),
        "Linear".into(),
        "-t".into(),
        s(transform),
    ];
    v.extend(apply_transforms_extra(extra));
    v
}

/// `antsApplyTransforms` argv that resamples a brain mask (linear) onto `reference`;
/// `invert_affine` wraps `transform` as `[<file>,1]`, the inverse of a `.mat` affine.
pub fn build_ants_mask_apply_argv(
    apply_bin: &Path,
    input: &Path,
    reference: &Path,
    output: &Path,
    transform: &Path,
    invert_affine: bool,
    extra: &[String],
) -> Vec<String> {
    let token = if invert_affine {
        format!("[{},1]", transform.display())
    } else {
        s(transform)
    };
    let mut v = vec![
        s(apply_bin),
        "-d".into(),
        "3".into(),
        "-i".into(),
        s(input),
        "-r".into(),
        s(reference),
        "-o".into(),
        s(output),
        "-n".into(),
        "Linear".into(),
        "-t".into(),
        token,
    ];
    v.extend(apply_transforms_extra(extra));
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn p(x: &str) -> PathBuf {
        PathBuf::from(x)
    }

    #[test]
    fn the_diagnostic_list_asks_for_the_detailed_output_exactly_once() {
        for (extra, asks, want) in [
            (vec![], false, vec!["--verbose", "1"]),
            (
                vec!["--verbose", "1", "--float", "1"],
                true,
                vec!["--float", "1", "--verbose", "1"],
            ),
            (
                vec!["--float", "1", "--verbose", "0"],
                false,
                vec!["--float", "1", "--verbose", "1"],
            ),
            (
                vec!["--verbose=1", "--float", "1"],
                true,
                vec!["--float", "1", "--verbose", "1"],
            ),
            (
                vec!["--verbose", "--float", "1"],
                true,
                vec!["--float", "1", "--verbose", "1"],
            ),
        ] {
            let extra = strs(&extra);
            assert_eq!(asks_for_verbose(&extra), asks, "{extra:?}");
            assert_eq!(diagnostic_extra(&extra), strs(&want), "{extra:?}");
        }
    }

    fn strs(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| (*x).to_owned()).collect()
    }

    #[test]
    fn apply_transforms_receives_only_the_pass_through_options_it_accepts() {
        let extra = strs(&[
            "--use-histogram-matching",
            "1",
            "--float",
            "1",
            "--winsorize-image-intensities",
            "[0.01,0.99]",
            "--default-value",
            "-1",
            "--verbose",
        ]);
        assert_eq!(
            apply_transforms_extra(&extra),
            strs(&["--float", "1", "--default-value", "-1", "--verbose"])
        );
        let a = build_ants_apply_transforms_argv(
            &p("antsApplyTransforms"),
            &p("/c.nii.gz"),
            &p("/t.nii"),
            &p("/o.nii.gz"),
            &p("/x.h5"),
            &extra,
        );
        assert!(!a
            .iter()
            .any(|x| x.contains("histogram") || x.contains("winsorize")));
        let m = build_ants_mask_apply_argv(
            &p("antsApplyTransforms"),
            &p("/m.nii.gz"),
            &p("/t.nii"),
            &p("/o.nii.gz"),
            &p("/x.mat"),
            true,
            &extra,
        );
        assert_eq!(
            m[m.len() - 5..],
            strs(&["--float", "1", "--default-value", "-1", "--verbose"])[..]
        );
        let r = build_ants_syn_argv(&p("a"), &p("/m"), &p("/f"), &p("/o"), &extra);
        assert_eq!(r[r.len() - extra.len()..], extra[..]);
    }

    #[test]
    fn precoreg_argv_matches_the_snapshot() {
        let got = build_ants_precoreg_argv(
            &p("antsRegistration"),
            &p("/m.nii.gz"),
            &p("/f.nii.gz"),
            &p("/o/.partial-pfx"),
            &strs(&["--verbose", "1"]),
        );
        let want = strs(&[
            "antsRegistration",
            "--dimensionality",
            "3",
            "--output",
            "[/o/.partial-pfx]",
            "--initial-moving-transform",
            "[/f.nii.gz,/m.nii.gz,1]",
            "--transform",
            "Rigid[0.1]",
            "--metric",
            "MI[/f.nii.gz,/m.nii.gz,1,32,Regular,0.25]",
            "--convergence",
            "[1000x500x250,1e-6,10]",
            "--shrink-factors",
            "4x2x1",
            "--smoothing-sigmas",
            "2x1x0vox",
            "--random-seed",
            "20260910",
            "--verbose",
            "1",
        ]);
        assert_eq!(got, want);
    }

    #[test]
    fn full_coreg_argv_matches_the_python_snapshot() {
        let got = build_ants_ct_coreg_argv(
            &p("antsRegistration"),
            &p("/m.nii.gz"),
            &p("/f.nii.gz"),
            &p("/o/pfx"),
            Some(&p("/o/_multistart/coarse_p20_0GenericAffine.mat")),
            Some(&p("/o/_multistart/fixed_mask.nii.gz")),
            &strs(&["--verbose", "1"]),
        );
        let want = strs(&[
            "antsRegistration",
            "--dimensionality",
            "3",
            "--output",
            "[/o/pfx,/o/pfx_Warped.nii.gz]",
            "--initial-moving-transform",
            "/o/_multistart/coarse_p20_0GenericAffine.mat",
            "--transform",
            "Rigid[0.1]",
            "--metric",
            "MI[/f.nii.gz,/m.nii.gz,1,32,Regular,0.25]",
            "--convergence",
            "[1000x500x250x100,1e-6,10]",
            "--shrink-factors",
            "8x4x2x1",
            "--smoothing-sigmas",
            "3x2x1x0vox",
            "--masks",
            "[/o/_multistart/fixed_mask.nii.gz,NULL]",
            "--random-seed",
            "20260910",
            "--verbose",
            "1",
        ]);
        assert_eq!(got, want);
        let com = build_ants_ct_coreg_argv(
            &p("antsRegistration"),
            &p("/m.nii.gz"),
            &p("/f.nii.gz"),
            &p("/o/pfx"),
            None,
            None,
            &[],
        );
        assert_eq!(com[6], "[/f.nii.gz,/m.nii.gz,1]");
        assert!(!com.iter().any(|a| a == "--masks"));
        for gone in [
            "--float",
            "--interpolation",
            "--winsorize-image-intensities",
            "--use-histogram-matching",
        ] {
            assert!(!com.iter().any(|a| a == gone), "{gone}");
        }
    }

    #[test]
    fn coarse_argv_matches_the_python_snapshot_for_every_start() {
        for tag in ["m40", "m20", "p00", "p20", "p40"] {
            let work = format!("/o/_multistart/coarse_{tag}_");
            let start = format!("/o/_multistart/start_{tag}.txt");
            let got = build_ants_ct_coarse_argv(
                &p("antsRegistration"),
                &p("/m.nii.gz"),
                &p("/f.nii.gz"),
                &p(&work),
                &p(&start),
                &[],
            );
            let want = strs(&[
                "antsRegistration",
                "--dimensionality",
                "3",
                "--output",
                &format!("[{work}]"),
                "--initial-moving-transform",
                &start,
                "--transform",
                "Rigid[0.1]",
                "--metric",
                "MI[/f.nii.gz,/m.nii.gz,1,32,Regular,0.25]",
                "--convergence",
                "[200x100,1e-6,10]",
                "--shrink-factors",
                "8x4",
                "--smoothing-sigmas",
                "3x2vox",
                "--random-seed",
                "20260910",
                "--verbose",
                "1",
            ]);
            assert_eq!(got, want, "{tag}");
        }
        let extra = build_ants_ct_coarse_argv(
            &p("a"),
            &p("m"),
            &p("f"),
            &p("w"),
            &p("s"),
            &strs(&["--float", "1"]),
        );
        assert_eq!(&extra[extra.len() - 2..], &strs(&["--float", "1"])[..]);
    }

    #[test]
    fn syn_argv_matches_the_python_snapshot() {
        let got = build_ants_syn_argv(
            &p("antsRegistration"),
            &p("/m.nii.gz"),
            &p("/t.nii.gz"),
            &p("/n/pfx"),
            &strs(&["--float", "1"]),
        );
        let mi = "MI[/t.nii.gz,/m.nii.gz,1,32,Regular,0.25]";
        let want = strs(&[
            "antsRegistration",
            "--dimensionality",
            "3",
            "--output",
            "[/n/pfx,/n/pfx_Warped.nii.gz]",
            "--winsorize-image-intensities",
            "[0.005,0.995]",
            "--use-histogram-matching",
            "0",
            "--initial-moving-transform",
            "[/t.nii.gz,/m.nii.gz,1]",
            "--transform",
            "Rigid[0.1]",
            "--metric",
            mi,
            "--convergence",
            "[1000x500x250x100,1e-6,10]",
            "--shrink-factors",
            "8x4x2x1",
            "--smoothing-sigmas",
            "3x2x1x0vox",
            "--transform",
            "Affine[0.1]",
            "--metric",
            mi,
            "--convergence",
            "[1000x500x250x100,1e-6,10]",
            "--shrink-factors",
            "8x4x2x1",
            "--smoothing-sigmas",
            "3x2x1x0vox",
            "--transform",
            "SyN[0.1,3,0]",
            "--metric",
            "CC[/t.nii.gz,/m.nii.gz,1,4]",
            "--convergence",
            "[100x70x50x20,1e-6,10]",
            "--shrink-factors",
            "8x4x2x1",
            "--smoothing-sigmas",
            "3x2x1x0vox",
            "--write-composite-transform",
            "1",
            "--random-seed",
            "20260910",
            "--float",
            "1",
        ]);
        assert_eq!(got, want);
    }

    #[test]
    fn mr_coreg_argv_is_the_ct_full_stage_with_com_init_and_no_mask() {
        let got = build_ants_mr_coreg_argv(
            &p("antsRegistration"),
            &p("/raw/sub-1_ses-preop_T2w.nii.gz"),
            &p("/pre/sub-1_ses-preop_T1w_N4.nii.gz"),
            &p("/c/sub-1_T2w_to_T1w"),
            None,
            &strs(&["--float", "1"]),
        );
        let want = strs(&[
            "antsRegistration",
            "--dimensionality",
            "3",
            "--output",
            "[/c/sub-1_T2w_to_T1w,/c/sub-1_T2w_to_T1w_Warped.nii.gz]",
            "--initial-moving-transform",
            "[/pre/sub-1_ses-preop_T1w_N4.nii.gz,/raw/sub-1_ses-preop_T2w.nii.gz,1]",
            "--transform",
            "Rigid[0.1]",
            "--metric",
            "MI[/pre/sub-1_ses-preop_T1w_N4.nii.gz,/raw/sub-1_ses-preop_T2w.nii.gz,1,32,Regular,0.25]",
            "--convergence",
            "[1000x500x250x100,1e-6,10]",
            "--shrink-factors",
            "8x4x2x1",
            "--smoothing-sigmas",
            "3x2x1x0vox",
            "--random-seed",
            "20260910",
            "--float",
            "1",
        ]);
        assert_eq!(got, want);
        assert_eq!(
            got,
            build_ants_ct_coreg_argv(
                &p("antsRegistration"),
                &p("/raw/sub-1_ses-preop_T2w.nii.gz"),
                &p("/pre/sub-1_ses-preop_T1w_N4.nii.gz"),
                &p("/c/sub-1_T2w_to_T1w"),
                None,
                None,
                &strs(&["--float", "1"]),
            )
        );
    }

    #[test]
    fn multispectral_syn_argv_adds_one_weighted_cc_per_channel_to_syn_only() {
        let single = build_ants_syn_argv(
            &p("antsRegistration"),
            &p("/m.nii.gz"),
            &p("/t.nii.gz"),
            &p("/n/pfx"),
            &strs(&["--float", "1"]),
        );
        let multi = build_ants_syn_multispectral_argv(
            &p("antsRegistration"),
            &p("/m.nii.gz"),
            &p("/t.nii.gz"),
            &p("/m2.nii.gz"),
            &p("/t2.nii.gz"),
            &p("/n/pfx"),
            &strs(&["--float", "1"]),
        );
        let syn = single.iter().position(|a| a == "SyN[0.1,3,0]").unwrap();
        assert_eq!(multi[..=syn], single[..=syn]);
        assert_eq!(
            multi[syn + 1..syn + 5],
            strs(&[
                "--metric",
                "CC[/t.nii.gz,/m.nii.gz,0.5,4]",
                "--metric",
                "CC[/t2.nii.gz,/m2.nii.gz,0.5,4]",
            ])[..]
        );
        assert_eq!(multi[syn + 5..], single[syn + 3..]);
        assert_eq!(multi.len(), single.len() + 2);
        assert_eq!(
            multi.iter().filter(|a| a.starts_with("MI[")).count(),
            2,
            "rigid and affine stay T1-only"
        );
        assert!(!multi
            .iter()
            .any(|a| a.contains("m2.nii.gz") && a.starts_with("MI[")));
    }

    #[test]
    fn apply_and_n4_argv() {
        let a = build_ants_apply_transforms_argv(
            &p("antsApplyTransforms"),
            &p("/c.nii.gz"),
            &p("/t.nii"),
            &p("/o.nii.gz"),
            &p("/n/pfxComposite.h5"),
            &strs(&["--float", "1"]),
        );
        assert_eq!(
            a,
            strs(&[
                "antsApplyTransforms",
                "-d",
                "3",
                "-i",
                "/c.nii.gz",
                "-r",
                "/t.nii",
                "-o",
                "/o.nii.gz",
                "-n",
                "Linear",
                "-t",
                "/n/pfxComposite.h5",
                "--float",
                "1"
            ])
        );
        let n4 = build_n4_argv(&p("/ants/N4"), &p("/in.nii.gz"), &p("/out.nii.gz"));
        assert_eq!(
            &n4[1..],
            &["-d", "3", "-i", "/in.nii.gz", "-o", "/out.nii.gz"]
        );
    }

    #[test]
    fn every_registration_is_seeded() {
        let bin = p("antsRegistration");
        let x = p("x.nii.gz");
        for argv in [
            build_ants_ct_coreg_argv(&bin, &x, &x, &p("pfx"), None, None, &[]),
            build_ants_ct_coarse_argv(&bin, &x, &x, &p("w"), &x, &[]),
            build_ants_syn_argv(&bin, &x, &x, &p("pfx"), &[]),
            build_ants_mr_coreg_argv(&bin, &x, &x, &p("pfx"), None, &[]),
            build_ants_syn_multispectral_argv(&bin, &x, &x, &x, &x, &p("pfx"), &[]),
        ] {
            let i = argv
                .iter()
                .position(|a| a == "--random-seed")
                .expect("seeded");
            assert_eq!(argv[i + 1], ANTS_RANDOM_SEED.to_string());
        }
    }

    #[test]
    fn the_scrf_argv_appends_a_masked_syn_stage_and_unmasks_the_earlier_ones() {
        let bin = p("antsRegistration");
        let extra = strs(&["--float", "1"]);
        let mask = p("/lead/secondstepmask.nii");
        let plain =
            build_ants_syn_argv(&bin, &p("/m.nii.gz"), &p("/t.nii.gz"), &p("/n/pfx"), &extra);
        assert_eq!(
            build_ants_normalize_argv(
                &bin,
                &p("/m.nii.gz"),
                &p("/t.nii.gz"),
                None,
                None,
                SynSchedule::OURS,
                &p("/n/pfx"),
                &extra
            ),
            plain
        );
        let got = build_ants_normalize_argv(
            &bin,
            &p("/m.nii.gz"),
            &p("/t.nii.gz"),
            None,
            Some(&mask),
            SynSchedule::new(SynPreset::Ours, 0.5),
            &p("/n/pfx"),
            &extra,
        );
        let unmasked: Vec<String> = got
            .iter()
            .filter(|a| a.as_str() != "--masks" && a.as_str() != "[NULL,NULL]")
            .cloned()
            .collect();
        let syn_end = plain
            .iter()
            .position(|a| a == "--write-composite-transform")
            .unwrap();
        assert_eq!(unmasked[..syn_end], plain[..syn_end]);
        assert_eq!(
            unmasked[syn_end..],
            strs(&[
                "--transform",
                "SyN[0.1,3,0]",
                "--metric",
                "CC[/t.nii.gz,/m.nii.gz,1,4]",
                "--convergence",
                "[200x50x10x0,1e-6,7]",
                "--shrink-factors",
                "4x4x2x1",
                "--smoothing-sigmas",
                "2x2x1x1vox",
                "[/lead/secondstepmask.nii,NULL]",
                "--write-composite-transform",
                "1",
                "--random-seed",
                "20260910",
                "--float",
                "1",
            ])[..]
        );
        let mask_args: Vec<&str> = got
            .iter()
            .enumerate()
            .filter(|(_, a)| a.as_str() == "--masks")
            .map(|(i, _)| got[i + 1].as_str())
            .collect();
        assert_eq!(
            mask_args,
            [
                "[NULL,NULL]",
                "[NULL,NULL]",
                "[NULL,NULL]",
                "[/lead/secondstepmask.nii,NULL]"
            ]
        );
        let transforms = got.iter().filter(|a| a.as_str() == "--transform").count();
        assert_eq!(transforms, 4, "one --masks per stage");
        for (i, a) in got
            .iter()
            .enumerate()
            .filter(|(_, a)| a.as_str() == "--masks")
        {
            assert_eq!(got[i - 2], "--smoothing-sigmas", "{i}: {a}");
        }
    }

    #[test]
    fn the_scrf_schedule_keeps_lead_dbs_millimetres_on_any_grid() {
        let at = |mm: f64| {
            let r = scrf_syn_recipe(1, mm);
            (r.shrink_factors, r.smoothing_sigmas)
        };
        assert_eq!(at(0.5), (vec![4, 4, 2, 1], vec![2.0, 2.0, 1.0, 1.0]));
        assert_eq!(at(1.0), (vec![2, 2, 1, 1], vec![1.0, 1.0, 0.5, 0.5]));
        assert_eq!(at(2.0), (vec![1, 1, 1, 1], vec![0.5, 0.5, 0.25, 0.25]));
        assert_eq!(at(0.8), (vec![3, 3, 1, 1], vec![1.25, 1.25, 0.625, 0.625]));
        assert_eq!(at(0.25), (vec![8, 8, 4, 1], vec![4.0, 4.0, 2.0, 2.0]));
        assert_eq!(at(0.0), at(0.5));
        let r = scrf_syn_recipe(2, 1.0);
        assert_eq!(r.iterations, vec![200, 50, 10, 0]);
        assert_eq!(r.convergence_window, 7);
        assert_eq!(r.channel_weights, vec![0.5, 0.5]);
        let got = build_ants_normalize_argv(
            &p("antsRegistration"),
            &p("/m.nii.gz"),
            &p("/t.nii.gz"),
            None,
            Some(&p("/lead/secondstepmask.nii")),
            SynSchedule::new(SynPreset::Ours, 1.0),
            &p("/n/pfx"),
            &[],
        );
        let tail: Vec<&str> = got[got.len() - 16..].iter().map(String::as_str).collect();
        assert_eq!(
            tail,
            [
                "--transform",
                "SyN[0.1,3,0]",
                "--metric",
                "CC[/t.nii.gz,/m.nii.gz,1,4]",
                "--convergence",
                "[200x50x10x0,1e-6,7]",
                "--shrink-factors",
                "2x2x1x1",
                "--smoothing-sigmas",
                "1x1x0.5x0.5vox",
                "--masks",
                "[/lead/secondstepmask.nii,NULL]",
                "--write-composite-transform",
                "1",
                "--random-seed",
                "20260910",
            ]
        );
    }

    #[test]
    fn the_scrf_argv_matches_its_literal_snapshot() {
        let got = build_ants_normalize_argv(
            &p("antsRegistration"),
            &p("/m.nii.gz"),
            &p("/t.nii.gz"),
            None,
            Some(&p("/lead/secondstepmask.nii")),
            SynSchedule::new(SynPreset::Ours, 0.5),
            &p("/n/pfx"),
            &strs(&["--float", "1"]),
        );
        let mi = "MI[/t.nii.gz,/m.nii.gz,1,32,Regular,0.25]";
        let want = strs(&[
            "antsRegistration",
            "--dimensionality",
            "3",
            "--output",
            "[/n/pfx,/n/pfx_Warped.nii.gz]",
            "--winsorize-image-intensities",
            "[0.005,0.995]",
            "--use-histogram-matching",
            "0",
            "--initial-moving-transform",
            "[/t.nii.gz,/m.nii.gz,1]",
            "--transform",
            "Rigid[0.1]",
            "--metric",
            mi,
            "--convergence",
            "[1000x500x250x100,1e-6,10]",
            "--shrink-factors",
            "8x4x2x1",
            "--smoothing-sigmas",
            "3x2x1x0vox",
            "--masks",
            "[NULL,NULL]",
            "--transform",
            "Affine[0.1]",
            "--metric",
            mi,
            "--convergence",
            "[1000x500x250x100,1e-6,10]",
            "--shrink-factors",
            "8x4x2x1",
            "--smoothing-sigmas",
            "3x2x1x0vox",
            "--masks",
            "[NULL,NULL]",
            "--transform",
            "SyN[0.1,3,0]",
            "--metric",
            "CC[/t.nii.gz,/m.nii.gz,1,4]",
            "--convergence",
            "[100x70x50x20,1e-6,10]",
            "--shrink-factors",
            "8x4x2x1",
            "--smoothing-sigmas",
            "3x2x1x0vox",
            "--masks",
            "[NULL,NULL]",
            "--transform",
            "SyN[0.1,3,0]",
            "--metric",
            "CC[/t.nii.gz,/m.nii.gz,1,4]",
            "--convergence",
            "[200x50x10x0,1e-6,7]",
            "--shrink-factors",
            "4x4x2x1",
            "--smoothing-sigmas",
            "2x2x1x1vox",
            "--masks",
            "[/lead/secondstepmask.nii,NULL]",
            "--write-composite-transform",
            "1",
            "--random-seed",
            "20260910",
            "--float",
            "1",
        ]);
        assert_eq!(got, want);
    }

    #[test]
    fn the_multispectral_scrf_stage_uses_both_channels_with_half_weight() {
        let bin = p("antsRegistration");
        let mask = p("/m/coarse_mask.nii.gz");
        let got = build_ants_normalize_argv(
            &bin,
            &p("/m.nii.gz"),
            &p("/t.nii.gz"),
            Some((&p("/m2.nii.gz"), &p("/t2.nii.gz"))),
            Some(&mask),
            SynSchedule::new(SynPreset::Ours, 0.5),
            &p("/n/pfx"),
            &[],
        );
        let syn: Vec<usize> = got
            .iter()
            .enumerate()
            .filter(|(_, a)| a.as_str() == "SyN[0.1,3,0]")
            .map(|(i, _)| i)
            .collect();
        assert_eq!(syn.len(), 2);
        assert_eq!(
            got[syn[1] + 1..syn[1] + 14],
            strs(&[
                "--metric",
                "CC[/t.nii.gz,/m.nii.gz,0.5,4]",
                "--metric",
                "CC[/t2.nii.gz,/m2.nii.gz,0.5,4]",
                "--convergence",
                "[200x50x10x0,1e-6,7]",
                "--shrink-factors",
                "4x4x2x1",
                "--smoothing-sigmas",
                "2x2x1x1vox",
                "--masks",
                "[/m/coarse_mask.nii.gz,NULL]",
                "--write-composite-transform",
            ])[..]
        );
        assert_eq!(got[syn[0] + 1..syn[0] + 5], got[syn[1] + 1..syn[1] + 5]);
        let plain = build_ants_syn_multispectral_argv(
            &bin,
            &p("/m.nii.gz"),
            &p("/t.nii.gz"),
            &p("/m2.nii.gz"),
            &p("/t2.nii.gz"),
            &p("/n/pfx"),
            &[],
        );
        assert_eq!(
            build_ants_normalize_argv(
                &bin,
                &p("/m.nii.gz"),
                &p("/t.nii.gz"),
                Some((&p("/m2.nii.gz"), &p("/t2.nii.gz"))),
                None,
                SynSchedule::OURS,
                &p("/n/pfx"),
                &[],
            ),
            plain
        );
        let r = scrf_syn_recipe(2, 0.5);
        assert_eq!(r.channel_weights, vec![0.5, 0.5]);
        assert_eq!(
            r.shrink_factors.last(),
            fastwarp_reg::recipe::SynRecipe::cohort()
                .shrink_factors
                .last()
        );
        assert!(r.fixed_mask.is_none() && r.moving_mask.is_none());
    }

    #[test]
    fn the_leaddbs_preset_keeps_lead_dbs_millimetres_on_any_grid() {
        let at = |mm: f64| {
            let r = SynSchedule::new(SynPreset::Leaddbs, mm).main(1);
            (r.shrink_factors, r.smoothing_sigmas)
        };
        assert_eq!(at(0.5), (vec![8, 4, 4, 1], vec![4.0, 3.0, 1.0, 1.0]));
        assert_eq!(at(1.0), (vec![4, 2, 2, 1], vec![2.0, 1.5, 0.5, 0.5]));
        assert_eq!(
            at(0.7),
            (vec![6, 3, 3, 1], vec![2.857, 2.143, 0.714, 0.714])
        );
        assert_eq!(at(2.0), (vec![2, 1, 1, 1], vec![1.0, 0.75, 0.25, 0.25]));
        assert_eq!(at(1.5), (vec![3, 1, 1, 1], vec![1.333, 1.0, 0.333, 0.333]));
        assert_eq!(
            SynSchedule::new(SynPreset::Leaddbs, 1.5)
                .refine(1)
                .shrink_factors,
            vec![1, 1, 1, 1]
        );
        assert_eq!(at(f64::NAN), at(0.5));
        let main = SynSchedule::new(SynPreset::Leaddbs, 1.0).main(2);
        main.validate().unwrap();
        assert_eq!(
            (
                main.gradient_step,
                main.update_field_variance,
                main.total_field_variance
            ),
            (0.3, 4.0, 3.0)
        );
        assert_eq!(main.iterations, vec![1000, 500, 500, 0]);
        assert_eq!(main.convergence_threshold, 1e-7);
        assert_eq!(main.convergence_window, 7);
        assert_eq!(main.channel_weights, vec![0.5, 0.5]);
        assert_eq!(main.cc_radius, 4);
        assert!(main.channel_metrics.is_empty());
        for mm in [0.5, 1.0] {
            let ours = SynSchedule::new(SynPreset::Ours, mm);
            let lead = SynSchedule::new(SynPreset::Leaddbs, mm);
            assert_eq!(ours.main(1), fastwarp_reg::recipe::SynRecipe::cohort());
            assert_eq!(ours.refine(2), scrf_syn_recipe(2, mm));
            let refine = lead.refine(1);
            assert_eq!(
                fastwarp_reg::recipe::SynRecipe {
                    gradient_step: 0.1,
                    update_field_variance: 3.0,
                    total_field_variance: 0.0,
                    ..refine.clone()
                },
                scrf_syn_recipe(1, mm)
            );
            assert_eq!(refine.gradient_step, 0.3);
            assert_eq!(lead.main(1).shrink_factors.last(), Some(&1));
        }
    }

    #[test]
    fn the_split_presets_take_one_half_of_the_leaddbs_preset_each() {
        use fastwarp_reg::recipe::SynRecipe;
        for mm in [0.5, 1.0] {
            let at = |p: SynPreset| SynSchedule::new(p, mm);
            let ours = SynRecipe::cohort();
            let full = at(SynPreset::Leaddbs).main(1);
            let schedule = at(SynPreset::LeaddbsSchedule).main(1);
            let transform = at(SynPreset::LeaddbsTransform).main(1);
            schedule.validate().unwrap();
            transform.validate().unwrap();
            assert_eq!(
                (
                    schedule.gradient_step,
                    schedule.update_field_variance,
                    schedule.total_field_variance
                ),
                (0.1, 3.0, 0.0)
            );
            assert_eq!(
                SynRecipe {
                    gradient_step: 0.3,
                    update_field_variance: 4.0,
                    total_field_variance: 3.0,
                    ..schedule.clone()
                },
                full
            );
            assert_eq!(
                (
                    transform.gradient_step,
                    transform.update_field_variance,
                    transform.total_field_variance
                ),
                (0.3, 4.0, 3.0)
            );
            assert_eq!(
                SynRecipe {
                    gradient_step: 0.1,
                    update_field_variance: 3.0,
                    total_field_variance: 0.0,
                    ..transform.clone()
                },
                ours
            );
            assert_eq!(schedule.iterations, vec![1000, 500, 500, 0]);
            assert_eq!(transform.iterations, ours.iterations);
            let refine = |p: SynPreset| at(p).refine(1);
            assert_eq!(refine(SynPreset::LeaddbsSchedule), refine(SynPreset::Ours));
            assert_eq!(
                refine(SynPreset::LeaddbsTransform),
                refine(SynPreset::Leaddbs)
            );
            assert_eq!(refine(SynPreset::LeaddbsTransform).gradient_step, 0.3);
            assert_eq!(refine(SynPreset::LeaddbsSchedule).gradient_step, 0.1);
        }
    }

    #[test]
    fn the_leaddbs_preset_argv_matches_its_literal_snapshot() {
        let got = build_ants_normalize_argv(
            &p("antsRegistration"),
            &p("/m.nii.gz"),
            &p("/t.nii.gz"),
            None,
            None,
            SynSchedule::new(SynPreset::Leaddbs, 1.0),
            &p("/n/pfx"),
            &strs(&["--float", "1"]),
        );
        let mi = "MI[/t.nii.gz,/m.nii.gz,1,32,Regular,0.25]";
        let want = strs(&[
            "antsRegistration",
            "--dimensionality",
            "3",
            "--output",
            "[/n/pfx,/n/pfx_Warped.nii.gz]",
            "--winsorize-image-intensities",
            "[0.005,0.995]",
            "--use-histogram-matching",
            "0",
            "--initial-moving-transform",
            "[/t.nii.gz,/m.nii.gz,1]",
            "--transform",
            "Rigid[0.1]",
            "--metric",
            mi,
            "--convergence",
            "[1000x500x250x100,1e-6,10]",
            "--shrink-factors",
            "8x4x2x1",
            "--smoothing-sigmas",
            "3x2x1x0vox",
            "--transform",
            "Affine[0.1]",
            "--metric",
            mi,
            "--convergence",
            "[1000x500x250x100,1e-6,10]",
            "--shrink-factors",
            "8x4x2x1",
            "--smoothing-sigmas",
            "3x2x1x0vox",
            "--transform",
            "SyN[0.3,4,3]",
            "--metric",
            "CC[/t.nii.gz,/m.nii.gz,1,4]",
            "--convergence",
            "[1000x500x500x0,1e-7,7]",
            "--shrink-factors",
            "4x2x2x1",
            "--smoothing-sigmas",
            "2x1.5x0.5x0.5vox",
            "--write-composite-transform",
            "1",
            "--random-seed",
            "20260910",
            "--float",
            "1",
        ]);
        assert_eq!(got, want);
        let half = build_ants_normalize_argv(
            &p("antsRegistration"),
            &p("/m.nii.gz"),
            &p("/t.nii.gz"),
            Some((&p("/m2.nii.gz"), &p("/t2.nii.gz"))),
            Some(&p("/lead/secondstepmask.nii")),
            SynSchedule::new(SynPreset::Leaddbs, 0.5),
            &p("/n/pfx"),
            &[],
        );
        let syn = half.iter().position(|a| a == "SyN[0.3,4,3]").unwrap();
        assert_eq!(
            half[syn - 1..],
            strs(&[
                "--transform",
                "SyN[0.3,4,3]",
                "--metric",
                "CC[/t.nii.gz,/m.nii.gz,0.5,4]",
                "--metric",
                "CC[/t2.nii.gz,/m2.nii.gz,0.5,4]",
                "--convergence",
                "[1000x500x500x0,1e-7,7]",
                "--shrink-factors",
                "8x4x4x1",
                "--smoothing-sigmas",
                "4x3x1x1vox",
                "--masks",
                "[NULL,NULL]",
                "--transform",
                "SyN[0.3,4,3]",
                "--metric",
                "CC[/t.nii.gz,/m.nii.gz,0.5,4]",
                "--metric",
                "CC[/t2.nii.gz,/m2.nii.gz,0.5,4]",
                "--convergence",
                "[200x50x10x0,1e-6,7]",
                "--shrink-factors",
                "4x4x2x1",
                "--smoothing-sigmas",
                "2x2x1x1vox",
                "--masks",
                "[/lead/secondstepmask.nii,NULL]",
                "--write-composite-transform",
                "1",
                "--random-seed",
                "20260910",
            ])[..]
        );
    }

    #[test]
    fn native_recipes_render_the_syn_argv() {
        use fastwarp_reg::linear::{LinearRecipe, COHORT_RANDOM_SEED};
        use fastwarp_reg::recipe::SynRecipe;

        assert_eq!(COHORT_RANDOM_SEED, ANTS_RANDOM_SEED);
        let bin = p("antsRegistration");
        let (mov, fix) = (p("m.nii.gz"), p("f.nii.gz"));
        let (mov2, fix2) = (p("m2.nii.gz"), p("f2.nii.gz"));
        let (sm, sf) = (s(&mov), s(&fix));
        let (sm2, sf2) = (s(&mov2), s(&fix2));

        let transforms = |argv: &[String]| -> Vec<usize> {
            argv.iter()
                .enumerate()
                .filter(|(_, a)| a.as_str() == "--transform")
                .map(|(i, _)| i)
                .collect()
        };
        let slice_to_sigmas = |argv: &[String], from: usize| -> Vec<String> {
            let end = argv[from..]
                .iter()
                .position(|a| a == "--smoothing-sigmas")
                .expect("sigmas")
                + from
                + 2;
            argv[from..end].to_vec()
        };

        let t1 = build_ants_syn_argv(&bin, &mov, &fix, &p("pfx"), &[]);
        let at = transforms(&t1);
        assert_eq!(at.len(), 3);
        assert_eq!(
            slice_to_sigmas(&t1, at[0]),
            LinearRecipe::cohort_rigid().to_ants_args(&sf, &sm)
        );
        assert_eq!(
            slice_to_sigmas(&t1, at[1]),
            LinearRecipe::cohort_affine().to_ants_args(&sf, &sm)
        );
        assert_eq!(
            slice_to_sigmas(&t1, at[2]),
            SynRecipe::cohort().to_ants_args(&[(sf.as_str(), sm.as_str())])
        );

        let ms = build_ants_syn_multispectral_argv(&bin, &mov, &fix, &mov2, &fix2, &p("pfx"), &[]);
        let at = transforms(&ms);
        assert_eq!(
            slice_to_sigmas(&ms, at[2]),
            SynRecipe::cohort_multispectral()
                .to_ants_args(&[(sf.as_str(), sm.as_str()), (sf2.as_str(), sm2.as_str())])
        );
    }
}

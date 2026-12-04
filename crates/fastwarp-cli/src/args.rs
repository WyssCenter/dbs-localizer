// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: Apache-2.0

//! The arguments of the `fastwarp` command line.

use std::path::PathBuf;

use clap::{ArgAction, Args, Parser, Subcommand, ValueEnum};

/// GPU image registration (Rigid, Affine, SyN) with ANTs-compatible outputs.
///
/// Exit status: 0 success, 1 registration failed, 2 invalid arguments, 3 file could not be read
/// or written, 4 no usable GPU, 5 the grid does not fit the GPU, 6 cancelled, 7 the registration
/// does not fit the host memory (CPU engine), 8 the --adapter name (or FASTWARP_GPU_ADAPTER)
/// matches no GPU adapter.
#[derive(Parser, Debug)]
#[command(
    name = "fastwarp",
    bin_name = "fastwarp",
    version,
    max_term_width = 100
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Registration of MOVING to FIXED: Rigid, Affine and SyN by default, any start, linear stages
    /// and SyN stages with a stage-list recipe.
    Register(RegisterArgs),
    /// One rigid or affine fit of MOVING to FIXED (Mattes mutual information).
    Linear(LinearArgs),
    /// Resample an image onto a reference grid through transforms (antsApplyTransforms).
    Apply(ApplyArgs),
    /// Write transforms as one displacement field on a reference grid
    /// (antsApplyTransforms --compose).
    Compose(ComposeArgs),
    /// Print the default registration recipe as JSON.
    Recipe(RecipeArgs),
    /// Describe the GPU FastWarp would use, as JSON.
    GpuInfo(GpuInfoArgs),
    /// Check whether a registration fits the GPU (exit 0 if it fits, 5 if not; 7 with --engine
    /// cpu, which checks the host memory).
    Fits(FitsArgs),
    /// Time FastWarp registrations on synthetic volumes or on your images.
    Bench(BenchArgs),
    /// Run antsRegistration arguments (ANTs 2.6.5, supported subset).
    ///
    /// Takes the arguments of antsRegistration, runs the subset FastWarp supports and writes the
    /// files antsRegistration writes; anything else is refused with exit status 2.
    /// `fastwarp ants-registration --help` lists the subset.
    #[command(name = "ants-registration", disable_help_flag = true)]
    AntsRegistration(AntsArgs),
    /// Run antsApplyTransforms arguments (ANTs 2.6.5, supported subset).
    ///
    /// Takes the arguments of antsApplyTransforms and writes what it writes; anything else is
    /// refused with exit status 2. `fastwarp ants-apply-transforms --help` lists the subset.
    #[command(name = "ants-apply-transforms", disable_help_flag = true)]
    AntsApplyTransforms(AntsArgs),
    /// Run antsJointFusion arguments (ANTs 2.6.5): joint label and intensity fusion on the CPU.
    ///
    /// Takes the arguments of antsJointFusion and writes what it writes; anything else is refused
    /// with exit status 2. `fastwarp ants-joint-fusion --help` lists the options.
    #[command(name = "ants-joint-fusion", disable_help_flag = true)]
    AntsJointFusion(AntsArgs),
}

/// The arguments of a compatibility-mode command, passed through unparsed.
#[derive(Args, Debug)]
pub struct AntsArgs {
    /// The arguments of the ANTs program.
    #[arg(
        value_name = "ARGS",
        num_args = 0..,
        trailing_var_arg = true,
        allow_hyphen_values = true
    )]
    pub args: Vec<String>,
}

fn channels_parser() -> clap::builder::RangedI64ValueParser<u32> {
    clap::value_parser!(u32).range(1..)
}

#[derive(Args, Debug)]
pub struct RegisterArgs {
    /// Fixed image (NIfTI).
    pub fixed: PathBuf,
    /// Moving image (NIfTI).
    pub moving: PathBuf,
    /// Output prefix: writes <PREFIX>Composite.h5, <PREFIX>InverseComposite.h5 and
    /// <PREFIX>0GenericAffine.mat (see --outputs). A prefix ending in a path separator is a
    /// folder.
    #[arg(short = 'o', long = "output", value_name = "PREFIX")]
    pub output: PathBuf,
    /// Transform files: composite (Composite.h5, InverseComposite.h5, 0GenericAffine.mat), split
    /// (what antsRegistration writes without --write-composite-transform: 0GenericAffine.mat and,
    /// after a SyN stage, 1Warp.nii.gz and 1InverseWarp.nii.gz) or both.
    #[arg(long, value_enum, default_value_t = Outputs::Composite)]
    pub outputs: Outputs,
    /// A further channel for the SyN stage (for example T2w): its fixed image on the grid of FIXED
    /// and its moving image already in the space of MOVING. Repeat for more channels; they follow
    /// the pair of FIXED and MOVING.
    #[arg(long = "channel", value_names = ["FIXED", "MOVING"], num_args = 2, action = ArgAction::Append)]
    pub channel: Vec<PathBuf>,
    /// Spacing of the isotropic registration grid in millimetres. Default: the smallest voxel
    /// spacing of FIXED (the Python function register_syn defaults to 1.0 mm instead).
    #[arg(long, value_name = "MM")]
    pub iso_mm: Option<f64>,
    /// Recipe as a JSON file: the form `fastwarp recipe` prints, or the stage-list form
    /// {"initial": ..., "stages": [...]}; fields left out keep the default.
    #[arg(long, value_name = "FILE")]
    pub recipe: Option<PathBuf>,
    /// Fixed-image mask (NIfTI, any grid): the metrics of every stage use only its non-zero
    /// voxels (for example the brain, without a lesion); a stage-list recipe can switch it off
    /// per stage ("fixed_mask": false).
    #[arg(long, value_name = "MASK")]
    pub mask: Option<PathBuf>,
    /// Moving-image mask (NIfTI, any grid): the SyN stages use only its non-zero voxels (for
    /// example everything but a resection cavity); a stage-list recipe can switch it off per SyN
    /// stage ("moving_mask": false). The linear stages do not use it.
    #[arg(long, value_name = "MASK")]
    pub moving_mask: Option<PathBuf>,
    /// Fixed-image mask (NIfTI, any grid) that checks the rigid and affine stages, for example
    /// the brain mask of a template when MOVING reaches far below the brain: the linear stages run
    /// again sampling only inside it, and that result is used when it places the mask more than
    /// 10 mm away from the plain one. Not part of ANTs; off by default.
    #[arg(long, value_name = "MASK")]
    pub linear_check_mask: Option<PathBuf>,
    /// Also write <PREFIX>_Warped.nii.gz, MOVING on the registration grid.
    #[arg(long)]
    pub write_warped: bool,
    #[command(flatten)]
    pub common: Common,
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outputs {
    Composite,
    Split,
    Both,
}

impl RegisterArgs {
    /// The fixed and moving image of each channel with the names the messages use: the positional
    /// pair, then each --channel.
    pub fn channel_pairs(&self) -> Vec<(PathBuf, PathBuf, String, String)> {
        let mut pairs = vec![(
            self.fixed.clone(),
            self.moving.clone(),
            "fixed image".to_string(),
            "moving image".to_string(),
        )];
        let (chunks, _) = self.channel.as_chunks::<2>();
        for (i, [f, m]) in chunks.iter().enumerate() {
            pairs.push((
                f.clone(),
                m.clone(),
                format!("fixed image of --channel {}", i + 1),
                format!("moving image of --channel {}", i + 1),
            ));
        }
        pairs
    }
}

impl Outputs {
    pub fn name(self) -> &'static str {
        match self {
            Outputs::Composite => "composite",
            Outputs::Split => "split",
            Outputs::Both => "both",
        }
    }
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearTransform {
    Rigid,
    Affine,
}

impl LinearTransform {
    pub fn name(self) -> &'static str {
        match self {
            LinearTransform::Rigid => "rigid",
            LinearTransform::Affine => "affine",
        }
    }
}

#[derive(Args, Debug)]
pub struct LinearArgs {
    /// Fixed image (NIfTI).
    pub fixed: PathBuf,
    /// Moving image (NIfTI).
    pub moving: PathBuf,
    /// Output prefix: writes <PREFIX>0GenericAffine.mat. Without it nothing is written.
    #[arg(short = 'o', long = "output", value_name = "PREFIX")]
    pub output: Option<PathBuf>,
    /// Transform to fit.
    #[arg(long, value_enum, default_value_t = LinearTransform::Rigid)]
    pub transform: LinearTransform,
    /// Fixed-image mask (NIfTI, any grid): the metric samples only its non-zero voxels.
    #[arg(long, value_name = "MASK")]
    pub mask: Option<PathBuf>,
    /// Winsorize both images at these intensity quantiles, for example 0.005,0.995.
    #[arg(long, value_name = "LOWER,UPPER", value_parser = parse_winsorize)]
    pub winsorize: Option<(f32, f32)>,
    /// Start from this affine transform file (.mat or .txt, mapping fixed points to moving
    /// points) instead of the centres of intensity mass.
    #[arg(long, value_name = "FILE")]
    pub initial: Option<PathBuf>,
    /// Stage schedule as a JSON file (the fields of the "rigid" entry of `fastwarp recipe`).
    #[arg(long, value_name = "FILE")]
    pub stage: Option<PathBuf>,
    #[command(flatten)]
    pub common: Common,
}

#[derive(Args, Debug)]
pub struct ApplyArgs {
    /// Reference image: its grid is the output grid.
    #[arg(short = 'r', long, value_name = "REFERENCE")]
    pub reference: PathBuf,
    /// Image to resample.
    #[arg(short = 'i', long, value_name = "INPUT")]
    pub input: PathBuf,
    /// Output image (NIfTI, float32).
    #[arg(short = 'o', long, value_name = "OUTPUT")]
    pub output: PathBuf,
    /// Transform file (.h5, .mat, .txt, or a .nii/.nii.gz displacement field). Repeat it as in
    /// antsApplyTransforms: the first one given maps the reference point first. [FILE,1] uses
    /// the inverse of a linear transform (a displacement field cannot be inverted).
    #[arg(
        short = 't',
        long = "transform",
        value_name = "FILE",
        required = true,
        value_parser = parse_transform
    )]
    pub transforms: Vec<TransformArg>,
    /// Interpolator: linear, nearestNeighbor or lanczosWindowedSinc.
    #[arg(short = 'n', long, value_name = "NAME", default_value = "linear")]
    pub interpolation: String,
    /// Value of points that map outside the input image.
    #[arg(
        short = 'f',
        long,
        value_name = "VALUE",
        default_value_t = 0.0,
        allow_negative_numbers = true
    )]
    pub default_value: f64,
}

#[derive(Args, Debug)]
pub struct ComposeArgs {
    /// Reference image: the field is written on its grid.
    #[arg(short = 'r', long, value_name = "REFERENCE")]
    pub reference: PathBuf,
    /// Output displacement field (.nii or .nii.gz).
    #[arg(short = 'o', long, value_name = "FIELD")]
    pub output: PathBuf,
    /// Transform file, repeated as for `fastwarp apply` ([FILE,1] for the inverse of a linear
    /// transform).
    #[arg(
        short = 't',
        long = "transform",
        value_name = "FILE",
        required = true,
        value_parser = parse_transform
    )]
    pub transforms: Vec<TransformArg>,
    /// Gzip level 0 to 9 of a .nii.gz output (0 stores without compressing).
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(0..=9))]
    pub compression_level: Option<u32>,
}

#[derive(Args, Debug)]
pub struct RecipeArgs {
    /// Number of channels (1 or more; more than 1 is a multispectral SyN stage).
    #[arg(long, default_value_t = 1, value_parser = channels_parser())]
    pub channels: u32,
}

#[derive(Args, Debug)]
pub struct GpuInfoArgs {
    /// Pick the GPU whose name contains this text (overrides FASTWARP_GPU_ADAPTER).
    #[arg(long, value_name = "NAME")]
    pub adapter: Option<String>,
    /// Accepted for symmetry with the other commands; the output is always JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct FitsArgs {
    /// Fixed image (NIfTI; only the header is read).
    pub fixed: PathBuf,
    /// Moving image (NIfTI; only the header is read). Without it the moving grid is assumed to
    /// be the fixed grid.
    pub moving: Option<PathBuf>,
    /// Spacing of the isotropic registration grid in millimetres. Default: the smallest voxel
    /// spacing of FIXED, as for `fastwarp register` (fastwarp.fits_gpu defaults to 1.0 mm).
    #[arg(long, value_name = "MM")]
    pub iso_mm: Option<f64>,
    /// Number of channels (1 or more; more than 1 is a multispectral SyN stage).
    #[arg(long, default_value_t = 1, value_parser = channels_parser())]
    pub channels: u32,
    /// Recipe as a JSON file, as for `fastwarp register`: the check covers its stages (a chain
    /// without a SyN stage needs far less memory).
    #[arg(long, value_name = "FILE")]
    pub recipe: Option<PathBuf>,
    #[command(flatten)]
    pub common: Common,
}

#[derive(Args, Debug)]
pub struct BenchArgs {
    /// Fixed image (NIfTI) to time instead of the synthetic volumes; give MOVING too.
    #[arg(requires = "moving")]
    pub fixed: Option<PathBuf>,
    /// Moving image (NIfTI).
    pub moving: Option<PathBuf>,
    /// Synthetic size to run; repeat for several. Default: mni-1mm and mni-0.5mm.
    #[arg(
        long = "size",
        value_name = "NAME",
        value_enum,
        conflicts_with = "fixed"
    )]
    pub sizes: Vec<crate::bench::Size>,
    /// Registration grid spacing in millimetres for FIXED / MOVING. Default: the smallest voxel
    /// spacing of FIXED, as for `fastwarp register`. Synthetic volumes register at their own
    /// spacing.
    #[arg(long, value_name = "MM", requires = "fixed")]
    pub iso_mm: Option<f64>,
    /// Timed runs per size.
    #[arg(long, value_name = "N", default_value_t = 1,
          value_parser = clap::value_parser!(u32).range(1..))]
    pub repeat: u32,
    /// Untimed warm-up runs before the timed ones. Default: 1 when --repeat is above 1, else 0.
    #[arg(long, value_name = "N")]
    pub warmup: Option<u32>,
    /// Cap on the CPU threads FastWarp uses for its host-side work (image resampling, intensity
    /// preprocessing, reading the input images); the GPU work is not limited. Default: all
    /// logical cores, or RAYON_NUM_THREADS.
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub threads: Option<u32>,
    /// Recipe as a JSON file; fields left out keep the default.
    #[arg(long, value_name = "FILE")]
    pub recipe: Option<PathBuf>,
    #[command(flatten)]
    pub common: Common,
}

/// Options most commands share.
#[derive(Args, Debug, Default)]
pub struct Common {
    /// Engine: gpu, cpu or auto (the GPU, else the CPU with a warning). The CPU engine is much
    /// slower than the GPU, and its results agree with the GPU's within tolerance, not bit for
    /// bit. Default: FASTWARP_ENGINE, else gpu.
    #[arg(long, value_name = "ENGINE", value_parser = ["gpu", "cpu", "auto"])]
    pub engine: Option<String>,
    /// Pick the GPU whose name contains this text (overrides FASTWARP_GPU_ADAPTER).
    #[arg(long, value_name = "NAME")]
    pub adapter: Option<String>,
    /// Print the result as JSON on standard output.
    #[arg(long)]
    pub json: bool,
}

/// One `-t` value: a transform file, used inverted with `[FILE,1]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransformArg {
    pub path: PathBuf,
    pub invert: bool,
}

/// `FILE`, `[FILE]`, `[FILE,0]` or `[FILE,1]` (antsApplyTransforms' `useInverse` flag; `true` /
/// `false` are accepted as well).
pub fn parse_transform(s: &str) -> Result<TransformArg, String> {
    let t = s.trim();
    let Some(inner) = t.strip_prefix('[') else {
        if t.is_empty() {
            return Err("expected a transform file".into());
        }
        return Ok(TransformArg {
            path: PathBuf::from(t),
            invert: false,
        });
    };
    let inner = inner
        .strip_suffix(']')
        .ok_or_else(|| format!("{s:?}: expected [FILE,0] or [FILE,1]"))?;
    let (path, invert) = match inner.rsplit_once(',') {
        Some((p, f)) => match f.trim() {
            "0" | "false" => (p.trim(), false),
            "1" | "true" => (p.trim(), true),
            other if other.chars().all(|c| c.is_ascii_digit()) => {
                return Err(format!("{s:?}: the inverse flag is 0 or 1, not {other:?}"))
            }
            _ => (inner.trim(), false),
        },
        None => (inner.trim(), false),
    };
    if path.is_empty() {
        return Err(format!("{s:?}: expected a transform file"));
    }
    Ok(TransformArg {
        path: PathBuf::from(path),
        invert,
    })
}

/// `LOWER,UPPER` quantiles, `0 <= LOWER < UPPER <= 1`.
pub fn parse_winsorize(s: &str) -> Result<(f32, f32), String> {
    let (lo, hi) = s
        .split_once(',')
        .ok_or_else(|| "expected LOWER,UPPER, for example 0.005,0.995".to_string())?;
    let num = |t: &str| {
        t.trim()
            .parse::<f32>()
            .map_err(|_| format!("{t:?} is not a number"))
    };
    let (lo, hi) = (num(lo)?, num(hi)?);
    if !(0.0 <= lo && lo < hi && hi <= 1.0) {
        return Err("expected quantiles with 0 <= LOWER < UPPER <= 1".into());
    }
    Ok((lo, hi))
}

// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

#![allow(clippy::needless_range_loop)]

pub mod axis;
pub mod calib;
pub mod cues;
pub mod geom;
pub mod model;
pub mod nnls;
pub mod posterior;
pub mod slice_model;
pub mod v3;

use std::time::Instant;

use fastwarp_core::{dot3, Mat4};
use ndarray::Array3;
use rayon::prelude::*;
use serde_json::{json, Value};
use thiserror::Error;

use crate::electrode_catalog::{ElectrodeGeometry, MetalMaterial, MetalPart, MetalPartKind};
use crate::math::{norm3, scale3, sub3, unit3};
use crate::orientation::{
    lead_family, refit_axis_excluding, LeadFamily, FLAG_AXIS_REFIT_UNAVAILABLE,
    FLAG_HIGH_POLAR_ANGLE,
};
use calib::{AxialFit, Bands, BlurFit};
use cues::{CueResult, SliceTemplates, Variances, THETA_STEPS};
use geom::{wrap180, Ct, LeadFrame};
use model::LeadModel;
use posterior::{Mode, Posterior, RollStatus};
use slice_model::{
    zero_harmonics, Harmonics, ModelParams, SliceModel, C64, HARMONICS, TEMPLATE_ANGLES, VIEWS,
};

pub const METHOD: &str = "roll_fusion_v1";
pub const METHOD_VERSION: &str = "roll_fusion_v1.3";
pub const METHOD_V2: &str = "roll_fusion_v2";
pub const METHOD_VERSION_V2: &str = "roll_fusion_v2.1";
pub const METHOD_V3: &str = "roll_fusion_v3";
pub const METHOD_VERSION_V3: &str = "roll_fusion_v3.0";
pub const WINDOW_MARKER_ARCS_DEG: [f64; 5] = [60.0, 90.0, 120.0, 150.0, 180.0];
pub const TILT_NUISANCE_HARMONICS: [usize; 2] = [2, 4];
pub const TILT_NUISANCE_MIN_POLAR_DEG: f64 = 1.0;
pub const SYSTEMATIC_SCALE: f64 = 0.5;
pub const ESTIMATE_MIN_SIGNAL: f64 = 4.0;
pub const ESTIMATE_VARIANCE_FLOOR_DEG2: f64 = 0.25;
pub const WIDENING_MIN_DEG: f64 = 0.5;
pub const P_SAT_MM: f64 = 0.5;
pub const THETA_GRID_STEP_DEG: f64 = 10.0;
pub const TEMPERATURE_WINDOW: f64 = 1.0;
pub const TEMPERATURE_SENSIGHT: f64 = 1.0;
pub const PIECE_TOLERANCE_DEG: f64 = 45.0;
pub const PIECE_OBLIQUE_SD_DEG: f64 = 10.0;
pub const PIECE_OBLIQUE_FROM_DEG: f64 = 40.0;
pub const PIECE_OBLIQUE_AT_DEG: f64 = 50.0;
pub const PIECE_OBLIQUE_MAX_SD_DEG: f64 = 30.0;
pub const DISAGREEMENT_SIGNAL: f64 = 9.0;
pub const DISAGREEMENT_WINDOW_DEG: f64 = 20.0;
pub const DISAGREEMENT_MASS: f64 = 0.01;
pub const SLAB_HALF_WIDTHS: f64 = 2.0;
pub const MARKER_AXIS_MARGIN_MM: f64 = 0.5;
pub const SHIFT_GRID_STEP_MM: f64 = 0.05;
pub const SHIFT_GRID_MIN_HALF_MM: f64 = 0.3;
pub const SHIFT_GRID_MAX_POINTS: usize = 21;
pub const SHIFT_PRIOR_FLOOR_MM: f64 = 0.1;
pub const NOISE_FLOOR_HU: f64 = 0.5;
pub const NOISE_PRIOR_DOF: f64 = 4.0;
pub const SIGMA_N_ESTIMATE_REL_SD: f64 = 0.3;
pub const COM_DEFAULT_SIGMA_MM: f64 = 0.05;
pub const DEPENDENCE_MIN_BLOCKS: usize = 4;
pub const HIGH_POLAR_ANGLE_DEG: f64 = 55.0;

pub const FLAG_CUE_DISAGREEMENT: &str = "cue_disagreement";
pub const FLAG_PLACEBO_LIMITED: &str = "placebo_limited";
pub const FLAG_PIECES_INCONSISTENT: &str = "marker_pieces_inconsistent";
pub const FLAG_CALIBRATION_LIMITED: &str = "calibration_limited";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusionVersion {
    V1,
    V2,
    V3,
}

impl FusionVersion {
    pub fn method(self) -> &'static str {
        match self {
            FusionVersion::V1 => METHOD,
            FusionVersion::V2 => METHOD_V2,
            FusionVersion::V3 => METHOD_V3,
        }
    }

    pub fn version(self) -> &'static str {
        match self {
            FusionVersion::V1 => METHOD_VERSION,
            FusionVersion::V2 => METHOD_VERSION_V2,
            FusionVersion::V3 => METHOD_VERSION_V3,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RollFamily {
    Window,
    SenSight,
}

impl RollFamily {
    pub fn temperature(self) -> f64 {
        match self {
            RollFamily::Window => TEMPERATURE_WINDOW,
            RollFamily::SenSight => TEMPERATURE_SENSIGHT,
        }
    }
}

pub fn roll_family(model: &ElectrodeGeometry) -> Option<RollFamily> {
    let lm = LeadModel::new(model)?;
    let markers = lm.directional_markers();
    let has_segments = !lm.segment_levels().is_empty();
    match lead_family(model) {
        LeadFamily::Boston | LeadFamily::Abbott
            if has_segments && markers.len() == 1 && markers[0].kind == MetalPartKind::Marker =>
        {
            Some(RollFamily::Window)
        }
        LeadFamily::Medtronic
            if has_segments
                && markers.len() == 2
                && markers.iter().all(|m| m.kind == MetalPartKind::MarkerPiece) =>
        {
            Some(RollFamily::SenSight)
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ScanMeta {
    pub slice_thickness_mm: Option<f64>,
}

#[derive(Debug, Error, PartialEq)]
pub enum RollError {
    #[error("head and tail coincide")]
    DegenerateLead,
    #[error("the CT voxel-to-world affine is singular")]
    SingularAffine,
    #[error("the electrode model has no metal-part geometry")]
    NoParts,
    #[error("the electrode model has no supported orientation marker")]
    UnsupportedMarker,
    #[error("no CT slice through the marker or segment levels lies inside the volume")]
    NoSlice,
    #[error(
        "the lead is too close to the border of the CT volume: {needed_mm:.1} mm are needed around it within the slices, {available_mm:.1} mm are available"
    )]
    Border { needed_mm: f64, available_mm: f64 },
    #[error("{0}")]
    Calibration(String),
}

#[derive(Clone, Debug)]
pub struct RollEstimate {
    pub status: RollStatus,
    pub theta_deg: f64,
    pub candidates: Vec<Mode>,
    pub signal: f64,
    pub axial_shift_mm: f64,
    pub polar_angle_deg: f64,
    pub flags: Vec<&'static str>,
    pub log_likelihood: Vec<f64>,
    pub log: Value,
    frame: LeadFrame,
    axis: [f64; 3],
}

impl RollEstimate {
    pub fn direction(&self, theta_deg: f64) -> [f64; 3] {
        let w = self.frame.w(theta_deg.to_radians());
        let p = sub3(w, scale3(self.axis, dot3(w, self.axis)));
        if norm3(p) > 1e-9 {
            unit3(p)
        } else {
            w
        }
    }
}

struct Group<'a> {
    name: &'static str,
    marker: Option<&'a MetalPart>,
    ranges: Vec<(f64, f64)>,
}

struct SliceRec {
    k: usize,
    s: f64,
    group: Option<usize>,
    level: Option<usize>,
    observed: Harmonics,
    model: SliceModel,
}

fn slab_distance(z_lo: f64, z_hi: f64, range: (f64, f64)) -> Option<f64> {
    if z_hi < range.0 || z_lo > range.1 {
        return None;
    }
    let centre = 0.5 * (z_lo + z_hi);
    Some(if centre < range.0 {
        range.0 - centre
    } else if centre > range.1 {
        centre - range.1
    } else {
        0.0
    })
}

struct Environment {
    var: Variances,
    var_metal: Variances,
    metal_slices: usize,
    amplitudes: [f64; 2],
    mean_s: f64,
    s_range: (f64, f64),
    offset: Harmonics,
    slope: Harmonics,
    slices: usize,
    limited: bool,
}

impl Environment {
    fn at(&self, s: f64) -> Harmonics {
        let ds = s.clamp(self.s_range.0, self.s_range.1) - self.mean_s;
        let mut out = self.offset;
        for band in 0..2 {
            for h in 0..HARMONICS {
                out[band][h] += self.slope[band][h] * ds;
            }
        }
        out
    }
}

fn fit_line(values: &[C64], ds: &[f64], with_slope: bool) -> (C64, C64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<C64>() / n;
    if !with_slope {
        return (mean, C64::new(0.0, 0.0));
    }
    let sxx: f64 = ds.iter().map(|d| d * d).sum();
    if sxx < 1e-12 {
        return (mean, C64::new(0.0, 0.0));
    }
    let slope = values
        .iter()
        .zip(ds)
        .map(|(v, d)| (*v - mean) * *d)
        .sum::<C64>()
        / sxx;
    (mean, slope)
}

type FreeSlice = (f64, Harmonics, Harmonics, Harmonics, bool);

fn environment(free: &[FreeSlice], fallback_var: f64) -> Environment {
    let n = free.len();
    let floor = NOISE_FLOOR_HU * NOISE_FLOOR_HU;
    if n == 0 {
        return Environment {
            var: [[fallback_var.max(floor); HARMONICS]; 2],
            var_metal: [[fallback_var.max(floor); HARMONICS]; 2],
            metal_slices: 0,
            amplitudes: [0.0; 2],
            mean_s: 0.0,
            s_range: (0.0, 0.0),
            offset: zero_harmonics(),
            slope: zero_harmonics(),
            slices: 0,
            limited: true,
        };
    }
    let quiet: Vec<&FreeSlice> = free.iter().filter(|f| f.4).collect();
    let with_slope = quiet.len() >= 3;
    let cols = match quiet.len() {
        0 => 0,
        1 | 2 => 1,
        _ => 2,
    };
    let mean_s = if quiet.is_empty() {
        free.iter().map(|f| f.0).sum::<f64>() / n as f64
    } else {
        quiet.iter().map(|f| f.0).sum::<f64>() / quiet.len() as f64
    };
    let quiet_ds: Vec<f64> = quiet.iter().map(|f| f.0 - mean_s).collect();
    let (s_lo, s_hi) = if quiet.is_empty() {
        (mean_s, mean_s)
    } else {
        (
            quiet.iter().map(|f| f.0).fold(f64::INFINITY, f64::min),
            quiet.iter().map(|f| f.0).fold(f64::NEG_INFINITY, f64::max),
        )
    };
    let mut offset = zero_harmonics();
    let mut slope = zero_harmonics();
    if !quiet.is_empty() {
        for band in 0..2 {
            for h in 0..HARMONICS {
                let values: Vec<C64> = quiet.iter().map(|f| f.1[band][h]).collect();
                let (a, b) = fit_line(&values, &quiet_ds, with_slope);
                offset[band][h] = a;
                slope[band][h] = b;
            }
        }
    }
    let line_at = |s: f64, band: usize, h: usize| -> C64 {
        offset[band][h] + slope[band][h] * (s.clamp(s_lo, s_hi) - mean_s)
    };
    let mut gram = vec![vec![0.0; 2]; 2];
    let mut rhs = vec![0.0; 2];
    for f in free {
        for band in 0..2 {
            for h in 0..HARMONICS {
                let z = f.1[band][h] - line_at(f.0, band, h);
                let (ts, tm) = (f.2[band][h], f.3[band][h]);
                gram[0][0] += ts.norm_sqr();
                gram[1][1] += tm.norm_sqr();
                let cross = (ts.conj() * tm).re;
                gram[0][1] += cross;
                gram[1][0] += cross;
                rhs[0] += (ts.conj() * z).re;
                rhs[1] += (tm.conj() * z).re;
            }
        }
    }
    let (amps, _) = nnls::solve_nonneg(&gram, &rhs, &[true, true]);
    let mut raw = [[0.0; HARMONICS]; 2];
    let dof = (2 * n.saturating_sub(cols)) as f64;
    for band in 0..2 {
        for h in 0..HARMONICS {
            let rss: f64 = free
                .iter()
                .map(|f| {
                    (f.1[band][h]
                        - line_at(f.0, band, h)
                        - f.2[band][h] * amps[0]
                        - f.3[band][h] * amps[1])
                        .norm_sqr()
                })
                .sum();
            raw[band][h] = if dof > 0.0 { rss / dof } else { fallback_var };
        }
    }
    let mut var = [[0.0; HARMONICS]; 2];
    for band in 0..2 {
        let pooled = raw[band].iter().sum::<f64>() / HARMONICS as f64;
        for h in 0..HARMONICS {
            var[band][h] = ((dof * raw[band][h] + NOISE_PRIOR_DOF * pooled)
                / (dof + NOISE_PRIOR_DOF))
                .max(floor);
        }
    }
    let metal: Vec<&FreeSlice> = free.iter().filter(|f| !f.4).collect();
    let mut var_metal = var;
    if !metal.is_empty() {
        let metal_dof = (2 * metal.len()) as f64;
        for band in 0..2 {
            let mut raw_metal = [0.0; HARMONICS];
            for (h, slot) in raw_metal.iter_mut().enumerate() {
                let rss: f64 = metal
                    .iter()
                    .map(|f| {
                        (f.1[band][h]
                            - line_at(f.0, band, h)
                            - f.2[band][h] * amps[0]
                            - f.3[band][h] * amps[1])
                            .norm_sqr()
                    })
                    .sum();
                *slot = rss / metal_dof;
            }
            let pooled = raw_metal.iter().sum::<f64>() / HARMONICS as f64;
            for h in 0..HARMONICS {
                let shrunk = (metal_dof * raw_metal[h] + NOISE_PRIOR_DOF * pooled)
                    / (metal_dof + NOISE_PRIOR_DOF);
                var_metal[band][h] = shrunk.max(var[band][h]);
            }
        }
    }
    Environment {
        var,
        var_metal,
        metal_slices: metal.len(),
        amplitudes: [amps[0], amps[1]],
        mean_s,
        s_range: (s_lo, s_hi),
        offset,
        slope,
        slices: n,
        limited: n < 3 || quiet.len() < 3,
    }
}

fn background_variance(ct: &Ct<'_>, frame: &LeadFrame, slices: &[f64]) -> Option<f64> {
    let shell = Bands {
        near: vec![8.0, 8.5, 9.0, 9.5, 10.0],
        far: Vec::new(),
    };
    let mut total = 0.0;
    let mut count = 0usize;
    for &s in slices {
        if ct.border_margin_mm(frame.axis_point(s)) < ct.needed_margin_mm(10.0, frame.u) {
            continue;
        }
        let (z, _) = slice_model::observed_harmonics(ct, frame, s, &shell);
        for v in z[0] {
            total += v.norm_sqr();
            count += 2;
        }
    }
    (count > 0).then(|| total / count as f64)
}

pub fn conductor_weight_of(axial: &AxialFit) -> f64 {
    if axial.limited || !axial.c.is_finite() || axial.c <= 0.0 || !axial.d.is_finite() {
        model::CONDUCTOR_WEIGHT
    } else {
        (axial.d / axial.c).clamp(0.0, 1.0)
    }
}

pub fn piece_direction_sd_deg(alpha_rad: f64) -> f64 {
    let from = PIECE_OBLIQUE_FROM_DEG.to_radians().tan();
    let at = PIECE_OBLIQUE_AT_DEG.to_radians().tan();
    let excess = (alpha_rad.tan() - from) / (at - from);
    (PIECE_OBLIQUE_SD_DEG * excess).clamp(0.0, PIECE_OBLIQUE_MAX_SD_DEG)
}

fn marginalise_direction(ell: &[f64], sd_deg: f64) -> Vec<f64> {
    let n = ell.len();
    if n == 0 || sd_deg <= 0.0 {
        return ell.to_vec();
    }
    let step = 360.0 / n as f64;
    let reach = ((3.0 * sd_deg / step).ceil() as usize).min((n - 1) / 2);
    let weights: Vec<(isize, f64)> = (-(reach as isize)..=reach as isize)
        .map(|k| (k, -0.5 * (k as f64 * step / sd_deg).powi(2)))
        .collect();
    let norm = log_sum_exp(&weights.iter().map(|(_, w)| *w).collect::<Vec<f64>>());
    (0..n)
        .map(|t| {
            let terms: Vec<f64> = weights
                .iter()
                .map(|(k, w)| ell[(t as isize + k).rem_euclid(n as isize) as usize] + w)
                .collect();
            log_sum_exp(&terms) - norm
        })
        .collect()
}

pub(crate) fn with_marker_arc(part: &MetalPart, width_deg: f64) -> MetalPart {
    if part.kind != MetalPartKind::Marker || part.is_full_circle() {
        return part.clone();
    }
    let centre = 0.5 * (part.arc0_deg[0] + part.arc0_deg[1]);
    let start = (centre - 0.5 * width_deg).rem_euclid(360.0);
    MetalPart {
        arc0_deg: [start, start + width_deg],
        arc1_deg: [start, start + width_deg],
        knots: Vec::new(),
        ..part.clone()
    }
}

fn curve_max(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

fn adjust_marker_block(
    block: &[f64],
    family: RollFamily,
    name: &str,
    piece_sd: f64,
    calibration: Option<&v3::FamilyCalibration>,
) -> Vec<f64> {
    match (family, calibration) {
        (RollFamily::SenSight, None) => marginalise_direction(block, piece_sd),
        (RollFamily::Window, None) => block.to_vec(),
        (_, Some(c)) => {
            let shifted = v3::shift_curve(block, -v3::piece_correction(name) * c.piece_offset_deg);
            let sd = match family {
                RollFamily::SenSight => piece_sd.max(c.marker_sd_deg),
                RollFamily::Window => c.marker_sd_deg,
            };
            marginalise_direction(&shifted, sd)
        }
    }
}

fn log_sum_exp(values: &[f64]) -> f64 {
    let top = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !top.is_finite() {
        return top;
    }
    top + values.iter().map(|v| (v - top).exp()).sum::<f64>().ln()
}

#[derive(Clone, Debug, PartialEq)]
pub struct DirectionEstimate {
    pub name: String,
    pub period_deg: f64,
    pub signal: f64,
    pub offset_deg: f64,
    pub variance_deg2: f64,
}

pub fn direction_estimate(
    name: &str,
    ell: &[f64],
    period_deg: f64,
    centre_deg: f64,
) -> Option<DirectionEstimate> {
    let n = ell.len();
    let top = ell.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let signal = 2.0 * top;
    if n == 0
        || signal
            .partial_cmp(&ESTIMATE_MIN_SIGNAL)
            .is_none_or(|o| o.is_lt())
    {
        return None;
    }
    let half = (0.5 * period_deg).round() as i64;
    let centre = centre_deg.round() as i64;
    let window: Vec<(f64, f64)> = (-half + 1..=half)
        .map(|d| (d as f64, ell[(centre + d).rem_euclid(n as i64) as usize]))
        .collect();
    let peak = window.iter().map(|w| w.1).fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = window.iter().map(|w| (w.1 - peak).exp()).collect();
    let total: f64 = weights.iter().sum();
    let mean = window
        .iter()
        .zip(&weights)
        .map(|(w, p)| w.0 * p)
        .sum::<f64>()
        / total;
    let var = window
        .iter()
        .zip(&weights)
        .map(|(w, p)| (w.0 - mean).powi(2) * p)
        .sum::<f64>()
        / total;
    Some(DirectionEstimate {
        name: name.to_owned(),
        period_deg,
        signal,
        offset_deg: mean + (centre as f64 - centre_deg),
        variance_deg2: var.max(ESTIMATE_VARIANCE_FLOOR_DEG2),
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Systematic {
    pub q: f64,
    pub sigma_sys_deg: f64,
    pub widening_deg: f64,
}

pub fn systematic_of(estimates: &[DirectionEstimate]) -> Systematic {
    let n = estimates.len();
    if n < 2 {
        return Systematic::default();
    }
    let w: Vec<f64> = estimates.iter().map(|e| 1.0 / e.variance_deg2).collect();
    let sw: f64 = w.iter().sum();
    let sw2: f64 = w.iter().map(|x| x * x).sum();
    let mean = estimates
        .iter()
        .zip(&w)
        .map(|(e, wi)| wi * e.offset_deg)
        .sum::<f64>()
        / sw;
    let q: f64 = estimates
        .iter()
        .zip(&w)
        .map(|(e, wi)| wi * (e.offset_deg - mean).powi(2))
        .sum();
    let denom = sw - sw2 / sw;
    let s2 = if denom > 0.0 {
        ((q - (n as f64 - 1.0)) / denom).max(0.0)
    } else {
        0.0
    };
    let re = 1.0
        / estimates
            .iter()
            .map(|e| 1.0 / (e.variance_deg2 + s2))
            .sum::<f64>();
    Systematic {
        q,
        sigma_sys_deg: s2.sqrt(),
        widening_deg: SYSTEMATIC_SCALE * (re - 1.0 / sw).max(0.0).sqrt(),
    }
}

fn fold_period(scaled: &[f64], period_deg: usize) -> Vec<f64> {
    (0..scaled.len())
        .map(|t| {
            let alias = scaled[(t + period_deg) % scaled.len()];
            log_sum_exp(&[scaled[t], alias]) - std::f64::consts::LN_2
        })
        .collect()
}

fn tilt_direction(frame: &LeadFrame, n: [f64; 3]) -> ([f64; 2], bool) {
    let p = sub3(n, scale3(frame.u, dot3(n, frame.u)));
    let alpha = norm3(p).min(1.0).asin().to_degrees();
    if alpha < TILT_NUISANCE_MIN_POLAR_DEG {
        return ([1.0, 0.0], false);
    }
    let omega = dot3(p, frame.b0).atan2(dot3(p, frame.a0));
    ([omega.cos(), omega.sin()], true)
}

fn tilt_nuisance(frame: &LeadFrame, n: [f64; 3]) -> (Option<f64>, [Option<C64>; HARMONICS]) {
    let (direction, oblique) = tilt_direction(frame, n);
    if !oblique {
        return (None, [None; HARMONICS]);
    }
    let omega_n = direction[1].atan2(direction[0]);
    let mut q = [None; HARMONICS];
    for h in TILT_NUISANCE_HARMONICS {
        q[h - 1] = Some(C64::from_polar(1.0, h as f64 * omega_n));
    }
    (Some(omega_n.to_degrees()), q)
}

fn mass_near(ell: &[f64], centre_deg: f64, period_deg: f64, window_deg: f64) -> f64 {
    let top = ell.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut inside = 0.0;
    let mut total = 0.0;
    for (i, v) in ell.iter().enumerate() {
        let p = (v - top).exp();
        total += p;
        let d =
            (i as f64 - centre_deg + 0.5 * period_deg).rem_euclid(period_deg) - 0.5 * period_deg;
        if d.abs() <= window_deg {
            inside += p;
        }
    }
    inside / total
}

fn stats(values: &[[f64; 2]]) -> ([f64; 2], f64) {
    let n = values.len() as f64;
    let mean = [
        values.iter().map(|v| v[0]).sum::<f64>() / n,
        values.iter().map(|v| v[1]).sum::<f64>() / n,
    ];
    let ss: f64 = values
        .iter()
        .map(|v| (v[0] - mean[0]).powi(2) + (v[1] - mean[1]).powi(2))
        .sum();
    let dof = 2.0 * (n - 1.0);
    (mean, if dof > 0.0 { (ss / dof).sqrt() } else { 0.0 })
}

struct CueLog {
    name: String,
    count: usize,
    unit: &'static str,
    result: CueResult,
    period: f64,
}

fn cue_json(c: &CueLog) -> Value {
    json!({
        "name": c.name,
        c.unit: c.count,
        "signal": c.result.signal(),
        "tau": c.result.tau,
        "dof": c.result.dof,
        "best_theta_deg": c.result.best_deg,
        "amplitudes": c.result.amplitudes,
    })
}

type PickedSlice = (usize, f64, Option<(usize, usize)>, LeadFrame);

#[allow(clippy::too_many_lines)]
pub fn estimate_roll_fusion(
    data: &Array3<f64>,
    aff: &Mat4,
    head_in: [f64; 3],
    tail: [f64; 3],
    model: &ElectrodeGeometry,
    meta: &ScanMeta,
    version: FusionVersion,
) -> Result<RollEstimate, RollError> {
    let started = Instant::now();
    let v2 = matches!(version, FusionVersion::V2 | FusionVersion::V3);
    let v3 = version == FusionVersion::V3;
    let calibration = if v3 {
        Some(v3::active().map_err(RollError::Calibration)?)
    } else {
        None
    };
    let axis = sub3(tail, head_in);
    if norm3(axis) < 1e-6 {
        return Err(RollError::DegenerateLead);
    }
    let u0 = unit3(axis);
    let ct = Ct::new(data, aff).ok_or(RollError::SingularAffine)?;
    let lm = LeadModel::new(model).ok_or(RollError::NoParts)?;
    let family = roll_family(model).ok_or(RollError::UnsupportedMarker)?;
    let polar_angle_deg = dot3(u0, ct.n).abs().min(1.0).acos().to_degrees();
    let mut flags: Vec<&'static str> = Vec::new();
    if polar_angle_deg > HIGH_POLAR_ANGLE_DEG {
        flags.push(FLAG_HIGH_POLAR_ANGLE);
    }

    let exclude: Vec<(f64, f64)> = lm
        .marker_parts()
        .map(|p| {
            (
                lm.s_of(p.z0_mm, 0.0) - MARKER_AXIS_MARGIN_MM,
                lm.s_of(p.z1_mm, 0.0) + MARKER_AXIS_MARGIN_MM,
            )
        })
        .collect();
    let (h, u) = match refit_axis_excluding(data, aff, head_in, u0, &exclude) {
        Some(fit) => fit,
        None => {
            flags.push(FLAG_AXIS_REFIT_UNAVAILABLE);
            (head_in, u0)
        }
    };
    let frame = LeadFrame::new(h, u);
    let rate = ct.slice_rate(frame.u);
    if rate.abs() < 1e-9 {
        return Err(RollError::NoSlice);
    }
    let alpha = dot3(frame.u, ct.n).abs().min(1.0).acos();
    let bands = calib::bands(lm.r_out);

    let prior = match meta.slice_thickness_mm {
        Some(t) if t.is_finite() && t > 0.0 => (t / 2.355, 0.15 * t / 2.355),
        _ => (ct.dz / 2.355, 0.5 * ct.dz / 2.355),
    };
    let blur0 = calib::fit_in_plane_blur(&ct, &frame, &lm, 0.0);
    let samples = calib::axial_samples(&ct, &frame, &lm);
    let fallback_sigma_a = |sigma_xy: f64| {
        ((prior.0 * alpha.cos()).powi(2) + (sigma_xy * alpha.sin()).powi(2))
            .sqrt()
            .clamp(calib::SIGMA_A_MIN_MM, calib::SIGMA_A_MAX_MM)
    };
    let axial0 = calib::fit_axial_profile(
        &samples,
        &lm,
        blur0.sigma_xy_mm,
        fallback_sigma_a(blur0.sigma_xy_mm),
        ct.hu_max,
        None,
    );
    let blur: BlurFit = calib::fit_in_plane_blur(&ct, &frame, &lm, axial0.shift_mm);
    let axial_free: AxialFit = if (blur.sigma_xy_mm - blur0.sigma_xy_mm).abs() > 1e-9 {
        calib::fit_axial_profile(
            &samples,
            &lm,
            blur.sigma_xy_mm,
            fallback_sigma_a(blur.sigma_xy_mm),
            ct.hu_max,
            None,
        )
    } else {
        axial0
    };
    let sigma_a_free = axial_free.sigma_a_mm;
    let blur_at_bound = sigma_a_free <= calib::SIGMA_A_MIN_MM + 1e-9
        || sigma_a_free >= calib::SIGMA_A_MAX_MM - 1e-9;
    let sigma_n = calib::slice_sigma(
        if blur_at_bound {
            f64::NAN
        } else {
            sigma_a_free
        },
        blur.sigma_xy_mm,
        alpha,
        prior,
        SIGMA_N_ESTIMATE_REL_SD,
    );
    let sigma_s = ((sigma_n * alpha.cos()).powi(2) + (blur.sigma_xy_mm * alpha.sin()).powi(2))
        .sqrt()
        .clamp(calib::SIGMA_A_MIN_MM, calib::SIGMA_A_MAX_MM);
    let axial: AxialFit = calib::fit_axial_profile(
        &samples,
        &lm,
        blur.sigma_xy_mm,
        sigma_s,
        ct.hu_max,
        Some(sigma_s),
    );
    let mut calibration_limited = blur.limited || axial.limited || blur_at_bound;
    let lm = LeadModel {
        conductor_weight: conductor_weight_of(&axial),
        ..lm
    };
    let params = ModelParams {
        sigma_xy: blur.sigma_xy_mm,
        sigma_n,
        p_sat: P_SAT_MM,
    };
    let half_slab = SLAB_HALF_WIDTHS * axial.sigma_a_mm;
    let s_min = -lm.z_first - 3.0;
    let s_max = lm.s_of(lm.parts.iter().map(|p| p.z1_mm).fold(0.0, f64::max), 0.0);
    let cue_range = lm
        .directional()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |acc, p| {
            (
                acc.0.min(lm.s_of(p.z0_mm, axial.shift_mm)),
                acc.1.max(lm.s_of(p.z1_mm, axial.shift_mm)),
            )
        });
    let (axis_offset, axis_moments, axis_tilt) = if v2 {
        let z_top = lm.parts.iter().map(|p| p.z1_mm).fold(0.0, f64::max);
        let steps = ((s_max - s_min) / axis::PLANE_STEP_MM).floor() as usize;
        let positions: Vec<f64> = (0..=steps)
            .map(|i| s_min + i as f64 * axis::PLANE_STEP_MM)
            .filter(|&s| {
                let z_lo = lm.z_of(s - half_slab, axial.shift_mm);
                let z_hi = lm.z_of(s + half_slab, axial.shift_mm);
                z_hi >= 0.0
                    && z_lo <= z_top
                    && !lm
                        .directional()
                        .any(|p| slab_distance(z_lo, z_hi, (p.z0_mm, p.z1_mm)).is_some())
            })
            .collect();
        let moments: Vec<axis::PlaneMoment> = positions
            .par_iter()
            .filter_map(|&s| axis::plane_moment(&ct, &frame, s))
            .collect();
        let (tilt_dir, oblique) = tilt_direction(&frame, ct.n);
        let along: Vec<axis::PlaneMoment> = if oblique {
            moments
                .iter()
                .filter(|m| {
                    let z_lo = lm.z_of(m.s - half_slab, axial.shift_mm);
                    let z_hi = lm.z_of(m.s + half_slab, axial.shift_mm);
                    !lm.parts
                        .iter()
                        .any(|p| [p.z0_mm, p.z1_mm].iter().any(|z| *z >= z_lo && *z <= z_hi))
                })
                .copied()
                .collect()
        } else {
            moments.clone()
        };
        (
            axis::fit_axis_offset(&moments, &along, tilt_dir, cue_range),
            moments,
            (tilt_dir, oblique),
        )
    } else {
        (axis::AxisOffset::none(), Vec::new(), ([1.0, 0.0], false))
    };
    let calibrated = started.elapsed().as_secs_f64();

    let markers = lm.directional_markers();
    let mut groups: Vec<Group<'_>> = markers
        .iter()
        .enumerate()
        .map(|(i, m)| Group {
            name: match (family, i) {
                (RollFamily::Window, _) => "marker",
                (RollFamily::SenSight, 0) => "piece_distal",
                (RollFamily::SenSight, _) => "piece_proximal",
            },
            marker: Some(*m),
            ranges: vec![(m.z0_mm, m.z1_mm)],
        })
        .collect();
    let segment_group = groups.len();
    groups.push(Group {
        name: "segment",
        marker: None,
        ranges: lm.segment_levels(),
    });

    let k_head = ct.slice_coord(frame.h);
    let mut picked: Vec<PickedSlice> = Vec::new();
    let rho_max = bands
        .near
        .iter()
        .chain(bands.far.iter())
        .copied()
        .fold(0.0, f64::max);
    let needed_mm = ct.needed_margin_mm(rho_max, frame.u);
    let mut short: Option<f64> = None;
    for k in 0..data.dim().2 {
        let (local, s) = axis_offset.slice_frame(&frame, ct.n, (k as f64 - k_head) / rate);
        if s < s_min || s > s_max {
            continue;
        }
        let available_mm = ct.border_margin_mm(local.axis_point(s));
        let z_lo = lm.z_of(s - half_slab, axial.shift_mm);
        let z_hi = lm.z_of(s + half_slab, axial.shift_mm);
        let mut best: Option<(usize, usize, f64)> = None;
        for (g, group) in groups.iter().enumerate() {
            for (r, range) in group.ranges.iter().enumerate() {
                if let Some(d) = slab_distance(z_lo, z_hi, *range) {
                    if best.is_none_or(|(_, _, bd)| d < bd) {
                        best = Some((g, r, d));
                    }
                }
            }
        }
        if available_mm < needed_mm {
            if best.is_some() {
                short = Some(short.map_or(available_mm, |m: f64| m.min(available_mm)));
            }
            continue;
        }
        picked.push((k, s, best.map(|(g, r, _)| (g, r)), local));
    }
    if let Some(available_mm) = short {
        return Err(RollError::Border {
            needed_mm,
            available_mm: available_mm.max(0.0),
        });
    }
    if !picked.iter().any(|(_, _, g, _)| g.is_some()) {
        return Err(RollError::NoSlice);
    }
    let foreign: Vec<Vec<[f64; 2]>> = picked
        .iter()
        .map(|(k, s, _, local)| calib::foreign_metal(&ct, *k, local.axis_point(*s), lm.r_out))
        .collect();
    let foreign_reach = foreign
        .iter()
        .flatten()
        .map(|p| p[0].hypot(p[1]))
        .fold(0.0, f64::max);
    let kernel =
        slice_model::ramp_kernel(params.sigma_xy, slice_model::kernel_len_for(foreign_reach));
    let slices: Vec<SliceRec> = picked
        .par_iter()
        .zip(foreign.par_iter())
        .map(|((k, s, group, local), f)| SliceRec {
            k: *k,
            s: *s,
            group: group.map(|g| g.0),
            level: group.map(|g| g.1),
            observed: slice_model::observed_harmonics(&ct, local, *s, &bands).0,
            model: SliceModel::new(&ct, local, &lm, *s, f, &bands, &params, &kernel),
        })
        .collect();

    let free: Vec<FreeSlice> = slices
        .par_iter()
        .filter(|r| r.group.is_none())
        .map(|r| {
            let (ts, tm, _) = r.model.template(&lm, 0.0, axial.shift_mm, &params, &kernel);
            let z_lo = lm.z_of(r.s - half_slab, axial.shift_mm);
            let z_hi = lm.z_of(r.s + half_slab, axial.shift_mm);
            let quiet = !lm.parts.iter().any(|p| {
                p.material == MetalMaterial::Ptir
                    && slab_distance(z_lo, z_hi, (p.z0_mm, p.z1_mm)).is_some()
            });
            (r.s, r.observed, ts, tm, quiet)
        })
        .collect();
    let fallback_var = if free.len() <= 3 {
        let cue_s: Vec<f64> = slices.iter().map(|r| r.s).collect();
        background_variance(&ct, &frame, &cue_s).unwrap_or(25.0)
    } else {
        25.0
    };
    let env = environment(&free, fallback_var);
    calibration_limited |= env.limited;

    let shifts: Vec<f64> = match family {
        RollFamily::Window => vec![axial.shift_mm],
        RollFamily::SenSight => {
            let half = (3.0 * axial.sigma_shift_mm).max(SHIFT_GRID_MIN_HALF_MM);
            let mut n = (half / SHIFT_GRID_STEP_MM).round() as usize;
            let mut step = SHIFT_GRID_STEP_MM;
            if 2 * n + 1 > SHIFT_GRID_MAX_POINTS {
                n = (SHIFT_GRID_MAX_POINTS - 1) / 2;
                step = half / n as f64;
            }
            (0..=2 * n)
                .map(|i| axial.shift_mm + (i as f64 - n as f64) * step)
                .collect()
        }
    };
    let window_v2 = v2 && family == RollFamily::Window;
    let arc_widths: Vec<Option<f64>> = if window_v2 {
        WINDOW_MARKER_ARCS_DEG.iter().map(|w| Some(*w)).collect()
    } else {
        vec![None]
    };
    let arc_parts: Vec<Vec<MetalPart>> = arc_widths
        .iter()
        .map(|w| match w {
            Some(w) => lm.parts.iter().map(|p| with_marker_arc(p, *w)).collect(),
            None => lm.parts.to_vec(),
        })
        .collect();
    let arc_models: Vec<LeadModel<'_>> = arc_parts
        .iter()
        .map(|parts| LeadModel {
            parts,
            z_first: lm.z_first,
            r_out: lm.r_out,
            conductor_weight: lm.conductor_weight,
        })
        .collect();
    let variants: Vec<(f64, usize)> = shifts
        .iter()
        .flat_map(|&s| (0..arc_models.len()).map(move |a| (s, a)))
        .collect();
    let centre_shift = variants.len() / 2;
    let grid_n = (360.0 / THETA_GRID_STEP_DEG).round() as usize;
    let cue_idx: Vec<usize> = (0..slices.len())
        .filter(|&i| slices[i].group.is_some())
        .collect();
    let jobs: Vec<(usize, usize, usize)> = cue_idx
        .iter()
        .flat_map(|&i| {
            let n_shift = if slices[i].group == Some(segment_group) {
                1
            } else {
                variants.len()
            };
            (0..n_shift).flat_map(move |sh| (0..grid_n).map(move |g| (i, sh, g)))
        })
        .collect();
    let computed: Vec<(Harmonics, Harmonics, Harmonics)> = jobs
        .par_iter()
        .map(|&(i, sh, g)| {
            let (model_v, shift) = if slices[i].group == Some(segment_group) {
                (&lm, axial.shift_mm)
            } else {
                (&arc_models[variants[sh].1], variants[sh].0)
            };
            slices[i].model.template(
                model_v,
                g as f64 * THETA_GRID_STEP_DEG,
                shift,
                &params,
                &kernel,
            )
        })
        .collect();
    let templates_of = |i: usize, sh: usize| -> SliceTemplates {
        let sh = if slices[i].group == Some(segment_group) {
            0
        } else {
            sh
        };
        let mut streak = Vec::with_capacity(grid_n);
        let mut metal = Vec::with_capacity(grid_n);
        let mut still = Vec::with_capacity(grid_n);
        for (job, t) in jobs.iter().zip(&computed) {
            if job.0 == i && job.1 == sh {
                streak.push(t.0);
                metal.push(t.1);
                still.push(t.2);
            }
        }
        SliceTemplates {
            grid_step_deg: THETA_GRID_STEP_DEG,
            streak,
            metal,
            still,
        }
    };
    let (omega_n_deg, nuisance) = if v2 {
        tilt_nuisance(&frame, ct.n)
    } else {
        (None, [None; HARMONICS])
    };
    let observed_of = |i: usize| -> Harmonics {
        let e = env.at(slices[i].s);
        let mut z = slices[i].observed;
        for band in 0..2 {
            for h in 0..HARMONICS {
                z[band][h] -= e[band][h];
            }
        }
        z
    };
    let profile_for = |group: usize, sh: usize| -> (CueResult, usize) {
        let idx: Vec<usize> = cue_idx
            .iter()
            .copied()
            .filter(|&i| slices[i].group == Some(group))
            .collect();
        let observed: Vec<Harmonics> = idx.iter().map(|&i| observed_of(i)).collect();
        let templates: Vec<SliceTemplates> = idx.iter().map(|&i| templates_of(i, sh)).collect();
        (
            if group == segment_group {
                cues::profile_cue_with(&observed, &templates, &env.var_metal, &nuisance)
            } else {
                cues::profile_cue(&observed, &templates, &env.var)
            },
            idx.len(),
        )
    };
    let level_cue = |level: usize| -> CueResult {
        let idx: Vec<usize> = cue_idx
            .iter()
            .copied()
            .filter(|&i| slices[i].group == Some(segment_group) && slices[i].level == Some(level))
            .collect();
        let observed: Vec<Harmonics> = idx.iter().map(|&i| observed_of(i)).collect();
        let templates: Vec<SliceTemplates> = idx.iter().map(|&i| templates_of(i, 0)).collect();
        cues::profile_cue_with(&observed, &templates, &env.var_metal, &nuisance)
    };
    let profile_over_shifts = |group: usize, n_shift: usize| -> (Vec<CueResult>, usize) {
        let mut results: Vec<(CueResult, usize)> = (0..n_shift)
            .into_par_iter()
            .map(|sh| profile_for(group, sh))
            .collect();
        let count = results.first().map(|r| r.1).unwrap_or(0);
        let best = results
            .iter()
            .map(|r| r.0.ell.iter().copied().fold(0.0, f64::max))
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let tau = results[best].0.tau;
        for r in results.iter_mut() {
            r.0.tau = tau;
        }
        (results.into_iter().map(|r| r.0).collect(), count)
    };

    let settings = cues::ComSettings::new(axial.b, axial.c, ct.hu_max);
    let render = cues::RenderParams {
        sigma_xy: params.sigma_xy,
        sigma_a: axial.sigma_a_mm,
        b: axial.b,
        c: axial.c,
        hu_max: ct.hu_max,
    };
    let offset_at = |plane: &LeadFrame, s: f64| -> Option<[f64; 2]> {
        if window_v2 {
            cues::moment_offset(&ct, plane, s)
        } else {
            cues::observed_offset(&ct, plane, s, &settings)
        }
    };
    let reference: Vec<[f64; 2]> = lm
        .invariant_contacts()
        .flat_map(|p| {
            cues::plane_positions(
                lm.s_of(p.z0_mm, axial.shift_mm),
                lm.s_of(p.z1_mm, axial.shift_mm),
            )
        })
        .filter_map(|s| offset_at(&axis_offset.plane_frame(&frame, s), s))
        .collect();
    let (v_ref, sigma_v) = if reference.len() >= 2 {
        let (mean, sd) = stats(&reference);
        (mean, sd.max(cues::COM_SIGMA_FLOOR_MM))
    } else {
        calibration_limited = true;
        ([0.0; 2], COM_DEFAULT_SIGMA_MM)
    };
    let com_over_shifts = |part: &MetalPart| -> (Vec<CueResult>, usize) {
        let planes = cues::plane_positions(
            lm.s_of(part.z0_mm, axial.shift_mm),
            lm.s_of(part.z1_mm, axial.shift_mm),
        );
        let seen: Vec<(f64, [f64; 2])> = planes
            .iter()
            .filter_map(|&s| {
                offset_at(&axis_offset.plane_frame(&frame, s), s)
                    .map(|v| (s, [v[0] - v_ref[0], v[1] - v_ref[1]]))
            })
            .collect();
        let observed: Vec<[f64; 2]> = seen.iter().map(|x| x.1).collect();
        let n_eff = cues::effective_planes(part.z1_mm - part.z0_mm, axial.sigma_a_mm);
        let mut results: Vec<CueResult> = variants
            .par_iter()
            .map(|&(shift, a)| {
                let predicted: Vec<[f64; 2]> = seen
                    .iter()
                    .map(|x| {
                        if window_v2 {
                            cues::predicted_moment(&arc_models[a], x.0, shift, &render)
                        } else {
                            cues::predicted_offset(&arc_models[a], x.0, shift, &render, &settings)
                        }
                    })
                    .collect();
                cues::com_cue(&observed, &predicted, sigma_v, n_eff)
            })
            .collect();
        let best = results
            .iter()
            .map(|r| r.ell.iter().copied().fold(0.0, f64::max))
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let tau = results[best].tau;
        for r in results.iter_mut() {
            r.tau = tau;
        }
        (results, observed.len())
    };

    let r_hat = block_dependence(
        &frame,
        &axis_offset,
        &slices,
        &groups,
        &env,
        &offset_at,
        v_ref,
        &templates_of,
        centre_shift,
    );

    let (segment, segment_count) = profile_over_shifts(segment_group, 1);
    let segment = segment.into_iter().next().unwrap_or_else(CueResult::empty);
    let segment_period = match family {
        RollFamily::Window => 120.0,
        RollFamily::SenSight => 60.0,
    };
    let fam: Option<v3::FamilyCalibration> = calibration.as_ref().map(|c| *c.0.family(family));
    let segment_scaled: Vec<f64> = {
        let scaled = segment.scaled();
        let folded = match family {
            RollFamily::Window => scaled,
            RollFamily::SenSight => fold_period(&scaled, 60),
        };
        match fam {
            Some(c) => marginalise_direction(&folded, c.segment_sd_deg),
            None => folded,
        }
    };
    let segment_raw: Vec<f64> = {
        let scaled = segment.scaled();
        match family {
            RollFamily::Window => scaled,
            RollFamily::SenSight => fold_period(&scaled, 60),
        }
    };
    let piece_sd = piece_direction_sd_deg(alpha);
    let mut per_shift: Vec<Vec<f64>> = vec![segment_scaled.clone(); variants.len()];
    let mut block_logs: Vec<Value> = Vec::new();
    let mut cue_logs: Vec<CueLog> = Vec::new();
    let mut marker_cues: Vec<(Vec<CueResult>, Vec<CueResult>, f64)> = Vec::new();
    let mut piece_blocks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); variants.len()];
    for (g, group) in groups.iter().enumerate() {
        let Some(part) = group.marker else {
            continue;
        };
        let (profile, n_slices) = profile_over_shifts(g, variants.len());
        let (com, n_planes) = com_over_shifts(part);
        let dependence = r_hat[g];
        for (sh, total) in per_shift.iter_mut().enumerate() {
            let block = cues::fuse_block(&profile[sh], &com[sh], dependence);
            if family == RollFamily::SenSight {
                piece_blocks[sh].push(block);
                continue;
            }
            let block = adjust_marker_block(&block, family, group.name, piece_sd, fam.as_ref());
            for (t, b) in total.iter_mut().zip(&block) {
                *t += b;
            }
        }
        block_logs.push(json!({"block": group.name, "dependence": dependence}));
        marker_cues.push((profile, com, dependence));
        cue_logs.push(CueLog {
            name: match family {
                RollFamily::Window => "marker_profile".to_owned(),
                RollFamily::SenSight => group.name.replace("piece_", "piece_profile_"),
            },
            count: n_slices,
            unit: "slices",
            result: CueResult::empty(),
            period: if family == RollFamily::Window {
                180.0
            } else {
                360.0
            },
        });
        cue_logs.push(CueLog {
            name: match family {
                RollFamily::Window => "marker_com".to_owned(),
                RollFamily::SenSight => group.name.replace("piece_", "piece_com_"),
            },
            count: n_planes,
            unit: "planes",
            result: CueResult::empty(),
            period: 360.0,
        });
    }
    let piece_names: Vec<&str> = groups
        .iter()
        .filter(|g| g.marker.is_some())
        .map(|g| g.name)
        .collect();
    for (total, blocks) in per_shift.iter_mut().zip(&piece_blocks) {
        for (block, name) in blocks.iter().zip(&piece_names) {
            let block = adjust_marker_block(block, family, name, piece_sd, fam.as_ref());
            for (t, b) in total.iter_mut().zip(&block) {
                *t += b;
            }
        }
    }

    let prior_sd = axial.sigma_shift_mm.max(SHIFT_PRIOR_FLOOR_MM);
    let log_prior: Vec<f64> = {
        let raw: Vec<f64> = variants
            .iter()
            .map(|(s, _)| -0.5 * ((s - axial.shift_mm) / prior_sd).powi(2))
            .collect();
        let norm = log_sum_exp(&raw);
        raw.iter().map(|v| v - norm).collect()
    };
    let temperature = family.temperature();
    let log_likelihood: Vec<f64> = (0..THETA_STEPS)
        .map(|t| {
            let terms: Vec<f64> = (0..variants.len())
                .map(|sh| per_shift[sh][t] + log_prior[sh])
                .collect();
            log_sum_exp(&terms) / temperature
        })
        .collect();
    let mut best_shift = centre_shift;
    let mut best_value = f64::NEG_INFINITY;
    for (sh, row) in per_shift.iter().enumerate() {
        for v in row {
            if v + log_prior[sh] > best_value {
                best_value = v + log_prior[sh];
                best_shift = sh;
            }
        }
    }
    let fused: Posterior = posterior::analyse(&log_likelihood, 0.0);
    let mut estimates: Vec<DirectionEstimate> = Vec::new();
    let mut systematic = Systematic::default();
    let mut widened = log_likelihood.clone();
    if v2 {
        let marker_groups = groups.iter().filter(|g| g.marker.is_some());
        for ((profile, com, dependence), group) in marker_cues.iter().zip(marker_groups) {
            let block = adjust_marker_block(
                &cues::fuse_block(&profile[best_shift], &com[best_shift], *dependence),
                family,
                group.name,
                piece_sd,
                fam.as_ref(),
            );
            estimates.extend(direction_estimate(
                group.name,
                &block,
                360.0,
                fused.best_deg,
            ));
        }
        for level in 0..groups[segment_group].ranges.len() {
            let scaled = level_cue(level).scaled();
            let (ell, period) = match family {
                RollFamily::Window => (scaled, 120.0),
                RollFamily::SenSight => (fold_period(&scaled, 60), 60.0),
            };
            let ell = match fam {
                Some(c) => marginalise_direction(&ell, c.segment_sd_deg),
                None => ell,
            };
            estimates.extend(direction_estimate(
                &format!("segment_level_{}", level + 1),
                &ell,
                period,
                fused.best_deg,
            ));
        }
        systematic = systematic_of(&estimates);
        if systematic.widening_deg >= WIDENING_MIN_DEG {
            widened = marginalise_direction(&log_likelihood, systematic.widening_deg);
        }
    }
    let mut post: Posterior = posterior::analyse(&widened, 0.0);
    post.signal = fused.signal;

    let mut slot = 0;
    let mut piece_best: Vec<Option<f64>> = Vec::new();
    for (profile, com, dependence) in &marker_cues {
        cue_logs[slot].result = profile[best_shift].clone();
        cue_logs[slot + 1].result = com[best_shift].clone();
        slot += 2;
        let block = cues::fuse_block(&profile[best_shift], &com[best_shift], *dependence);
        let flat = block.iter().all(|v| (v - block[0]).abs() < 1e-12);
        piece_best.push((!flat).then(|| cues::argmax(&block) as f64));
    }
    cue_logs.push(CueLog {
        name: "segment_profile".to_owned(),
        count: segment_count,
        unit: "slices",
        result: segment,
        period: segment_period,
    });
    let cue_shift: Vec<f64> = groups
        .iter()
        .filter(|g| g.marker.is_some())
        .flat_map(|group| {
            let shift = fam.as_ref().map_or(0.0, |c| {
                v3::piece_correction(group.name) * c.piece_offset_deg
            });
            [shift, shift]
        })
        .collect();
    let disagreement = cue_logs.iter().enumerate().any(|(i, c)| {
        c.result.signal() >= DISAGREEMENT_SIGNAL
            && mass_near(
                &c.result.scaled(),
                post.best_deg - cue_shift.get(i).copied().unwrap_or(0.0),
                c.period,
                DISAGREEMENT_WINDOW_DEG,
            ) < DISAGREEMENT_MASS
    });
    if disagreement {
        flags.push(FLAG_CUE_DISAGREEMENT);
    }
    let inconsistent = family == RollFamily::SenSight
        && matches!(
            piece_best.as_slice(),
            [Some(a), Some(b)] if wrap180(a - b - fam.map_or(0.0, |c| c.piece_offset_deg)).abs() > PIECE_TOLERANCE_DEG
        );
    if inconsistent {
        flags.push(FLAG_PIECES_INCONSISTENT);
    }
    if calibration_limited {
        flags.push(FLAG_CALIBRATION_LIMITED);
    }
    let marker_signal = estimates
        .iter()
        .filter(|e| e.period_deg == 360.0)
        .map(|e| e.signal)
        .fold(0.0, f64::max);
    let raw_variants: Vec<usize> = (0..variants.len())
        .filter(|&v| (variants[v].0 - axial.shift_mm).abs() < 1e-9)
        .collect();
    let marker_groups: Vec<(usize, &Group<'_>)> = groups
        .iter()
        .enumerate()
        .filter(|(_, g)| g.marker.is_some())
        .collect();
    let mut raw_estimates: Vec<v3::RawEstimate> = Vec::new();
    let mut marker_evidence = 0.0f64;
    let mut fused_evidence = 0.0f64;
    let mut placebo_log: Vec<v3::PlaceboDraw> = Vec::new();
    let mut placebo_zone = (0.0, 0.0);
    if v3 {
        let mut raw_totals: Vec<Vec<f64>> = vec![segment_raw.clone(); raw_variants.len()];
        for ((profile, com, dependence), (_, group)) in marker_cues.iter().zip(&marker_groups) {
            for (total, &v) in raw_totals.iter_mut().zip(&raw_variants) {
                let block = cues::fuse_block(&profile[v], &com[v], *dependence);
                for (t, b) in total.iter_mut().zip(&block) {
                    *t += b;
                }
            }
            let best = raw_variants
                .iter()
                .map(|&v| cues::fuse_block(&profile[v], &com[v], *dependence))
                .max_by(|a, b| curve_max(a).total_cmp(&curve_max(b)));
            if let Some(block) = best {
                marker_evidence = marker_evidence.max(2.0 * curve_max(&block));
                raw_estimates.extend(v3::raw_estimate(
                    group.name,
                    v3::Kind::Marker,
                    &block,
                    360.0,
                ));
            }
        }
        fused_evidence = raw_totals
            .iter()
            .map(|t| 2.0 * curve_max(t))
            .fold(0.0, f64::max);
        for level in 0..groups[segment_group].ranges.len() {
            let scaled = level_cue(level).scaled();
            let (ell, period) = match family {
                RollFamily::Window => (scaled, 120.0),
                RollFamily::SenSight => (fold_period(&scaled, 60), 60.0),
            };
            raw_estimates.extend(v3::raw_estimate(
                &format!("segment_level_{}", level + 1),
                v3::Kind::Segment,
                &ell,
                period,
            ));
        }
        let dir_lo = lm
            .directional()
            .map(|p| p.z0_mm)
            .fold(f64::INFINITY, f64::min);
        let dir_hi = lm
            .directional()
            .map(|p| p.z1_mm)
            .fold(f64::NEG_INFINITY, f64::max);
        let zone_lo = lm.s_of(dir_hi, axial.shift_mm) + half_slab + v3::PLACEBO_GAP_MM;
        let zone_hi = zone_lo + v3::PLACEBO_SPAN_MM;
        placebo_zone = (zone_lo, zone_hi);
        let zone_positions: Vec<f64> = {
            let steps = ((zone_hi - zone_lo) / axis::PLANE_STEP_MM).floor() as usize;
            (0..=steps)
                .map(|i| zone_lo + i as f64 * axis::PLANE_STEP_MM)
                .collect()
        };
        let zone_moments: Vec<axis::PlaneMoment> = zone_positions
            .par_iter()
            .filter_map(|&s| axis::plane_moment(&ct, &frame, s))
            .collect();
        let real_boundary = |s: f64| {
            let z_lo = lm.z_of(s - half_slab, axial.shift_mm);
            let z_hi = lm.z_of(s + half_slab, axial.shift_mm);
            lm.parts
                .iter()
                .any(|p| [p.z0_mm, p.z1_mm].iter().any(|z| *z >= z_lo && *z <= z_hi))
        };
        let span_lo = lm.s_of(dir_lo, axial.shift_mm) - half_slab;
        let span_hi = lm.s_of(dir_hi, axial.shift_mm) + half_slab;
        let mut placebo_shifts: Vec<f64> = Vec::new();
        let mut d = zone_lo - span_lo;
        while span_hi + d <= zone_hi + 1e-9 {
            placebo_shifts.push(d);
            d += v3::PLACEBO_STEP_MM;
        }
        let placebo_at = |d: f64| -> Option<v3::PlaceboDraw> {
            let shift_p = axial.shift_mm + d;
            let meets_moved = |s: f64| {
                let z_lo = lm.z_of(s - half_slab, shift_p);
                let z_hi = lm.z_of(s + half_slab, shift_p);
                lm.directional()
                    .any(|p| slab_distance(z_lo, z_hi, (p.z0_mm, p.z1_mm)).is_some())
            };
            let across: Vec<axis::PlaneMoment> = axis_moments
                .iter()
                .chain(&zone_moments)
                .filter(|m| !meets_moved(m.s))
                .copied()
                .collect();
            let along: Vec<axis::PlaneMoment> = if axis_tilt.1 {
                across
                    .iter()
                    .filter(|m| !real_boundary(m.s))
                    .copied()
                    .collect()
            } else {
                across.clone()
            };
            let offset = axis::fit_axis_offset(
                &across,
                &along,
                axis_tilt.0,
                (span_lo + half_slab + d, span_hi - half_slab + d),
            );
            let mut picked_p: Vec<(usize, f64, usize, LeadFrame)> = Vec::new();
            for k in 0..data.dim().2 {
                let (local, s) = offset.slice_frame(&frame, ct.n, (k as f64 - k_head) / rate);
                let z_lo = lm.z_of(s - half_slab, shift_p);
                let z_hi = lm.z_of(s + half_slab, shift_p);
                let mut best: Option<(usize, f64)> = None;
                for (g, group) in groups.iter().enumerate() {
                    for range in &group.ranges {
                        if let Some(dist) = slab_distance(z_lo, z_hi, *range) {
                            if best.is_none_or(|(_, bd)| dist < bd) {
                                best = Some((g, dist));
                            }
                        }
                    }
                }
                let Some((g, _)) = best else {
                    continue;
                };
                if ct.border_margin_mm(local.axis_point(s)) < needed_mm {
                    return None;
                }
                picked_p.push((k, s, g, local));
            }
            if picked_p.is_empty() {
                return None;
            }
            let foreign_p: Vec<Vec<[f64; 2]>> = picked_p
                .iter()
                .map(|(k, s, _, local)| {
                    calib::foreign_metal(&ct, *k, local.axis_point(*s), lm.r_out)
                })
                .collect();
            let reach = foreign_p
                .iter()
                .flatten()
                .map(|p| p[0].hypot(p[1]))
                .fold(foreign_reach, f64::max);
            let kernel_p =
                slice_model::ramp_kernel(params.sigma_xy, slice_model::kernel_len_for(reach));
            let models: Vec<SliceModel> = picked_p
                .iter()
                .zip(&foreign_p)
                .map(|((_, s, _, local), f)| {
                    SliceModel::new(&ct, local, &lm, *s, f, &bands, &params, &kernel_p)
                })
                .collect();
            let observed: Vec<Harmonics> = picked_p
                .iter()
                .map(|(_, s, _, local)| {
                    let mut z = slice_model::observed_harmonics(&ct, local, *s, &bands).0;
                    let e = env.at(*s);
                    for band in 0..2 {
                        for h in 0..HARMONICS {
                            z[band][h] -= e[band][h];
                        }
                    }
                    z
                })
                .collect();
            let templates_for = |i: usize, model_v: &LeadModel<'_>| -> SliceTemplates {
                let mut streak = Vec::with_capacity(grid_n);
                let mut metal = Vec::with_capacity(grid_n);
                let mut still = Vec::with_capacity(grid_n);
                for gi in 0..grid_n {
                    let t = models[i].template(
                        model_v,
                        gi as f64 * THETA_GRID_STEP_DEG,
                        shift_p,
                        &params,
                        &kernel_p,
                    );
                    streak.push(t.0);
                    metal.push(t.1);
                    still.push(t.2);
                }
                SliceTemplates {
                    grid_step_deg: THETA_GRID_STEP_DEG,
                    streak,
                    metal,
                    still,
                }
            };
            let members = |g: usize| -> Vec<usize> {
                (0..picked_p.len())
                    .filter(|&i| picked_p[i].2 == g)
                    .collect()
            };
            let seg_idx = members(segment_group);
            let seg_observed: Vec<Harmonics> = seg_idx.iter().map(|&i| observed[i]).collect();
            let seg_templates: Vec<SliceTemplates> =
                seg_idx.iter().map(|&i| templates_for(i, &lm)).collect();
            let seg_scaled = {
                let scaled = cues::profile_cue_with(
                    &seg_observed,
                    &seg_templates,
                    &env.var_metal,
                    &nuisance,
                )
                .scaled();
                match family {
                    RollFamily::Window => scaled,
                    RollFamily::SenSight => fold_period(&scaled, 60),
                }
            };
            let mut totals: Vec<Vec<f64>> = vec![seg_scaled; raw_variants.len()];
            let mut blocks_best: Vec<(String, f64)> = Vec::new();
            for (g, group) in &marker_groups {
                let Some(part) = group.marker else {
                    continue;
                };
                let idx = members(*g);
                let obs: Vec<Harmonics> = idx.iter().map(|&i| observed[i]).collect();
                let planes = cues::plane_positions(
                    lm.s_of(part.z0_mm, shift_p),
                    lm.s_of(part.z1_mm, shift_p),
                );
                let seen: Vec<(f64, [f64; 2])> = planes
                    .iter()
                    .filter_map(|&s| {
                        offset_at(&offset.plane_frame(&frame, s), s)
                            .map(|v| (s, [v[0] - v_ref[0], v[1] - v_ref[1]]))
                    })
                    .collect();
                let com_observed: Vec<[f64; 2]> = seen.iter().map(|x| x.1).collect();
                let n_eff = cues::effective_planes(part.z1_mm - part.z0_mm, axial.sigma_a_mm);
                let mut profiles: Vec<CueResult> = Vec::new();
                let mut coms: Vec<CueResult> = Vec::new();
                for &v in &raw_variants {
                    let model_v = &arc_models[variants[v].1];
                    let tmpl: Vec<SliceTemplates> =
                        idx.iter().map(|&i| templates_for(i, model_v)).collect();
                    profiles.push(cues::profile_cue(&obs, &tmpl, &env.var));
                    let predicted: Vec<[f64; 2]> = seen
                        .iter()
                        .map(|x| {
                            if window_v2 {
                                cues::predicted_moment(model_v, x.0, shift_p, &render)
                            } else {
                                cues::predicted_offset(model_v, x.0, shift_p, &render, &settings)
                            }
                        })
                        .collect();
                    coms.push(cues::com_cue(&com_observed, &predicted, sigma_v, n_eff));
                }
                for list in [&mut profiles, &mut coms] {
                    let best = list
                        .iter()
                        .map(|r| r.ell.iter().copied().fold(0.0, f64::max))
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                    let tau = list.get(best).map_or(1.0, |r| r.tau);
                    for r in list.iter_mut() {
                        r.tau = tau;
                    }
                }
                let mut best_block = f64::NEG_INFINITY;
                for (vi, total) in totals.iter_mut().enumerate() {
                    let block = cues::fuse_block(&profiles[vi], &coms[vi], r_hat[*g]);
                    best_block = best_block.max(2.0 * curve_max(&block));
                    for (t, b) in total.iter_mut().zip(&block) {
                        *t += b;
                    }
                }
                blocks_best.push((group.name.to_owned(), best_block.max(0.0)));
            }
            let fused = totals
                .iter()
                .map(|t| 2.0 * curve_max(t))
                .fold(f64::NEG_INFINITY, f64::max);
            fused.is_finite().then(|| v3::PlaceboDraw {
                shift_mm: d,
                blocks: blocks_best,
                fused: fused.max(0.0),
            })
        };
        placebo_log = placebo_shifts
            .par_iter()
            .filter_map(|&d| placebo_at(d))
            .collect();
    }
    if v3 && placebo_log.len() < v3::PLACEBO_MIN_DRAWS {
        flags.push(FLAG_PLACEBO_LIMITED);
    }
    let gates = fam.as_ref().map(|c| v3::effective_gates(c, &placebo_log));
    let mut status = posterior::status_of(&post, disagreement || inconsistent);
    if let Some((_, fused_gate)) = gates {
        if fused_evidence
            .partial_cmp(&fused_gate)
            .is_none_or(|o| o.is_lt())
        {
            status = RollStatus::LowSignal;
        }
    }
    let window_marker_weak =
        window_v2 && status == RollStatus::Ambiguous && marker_signal < posterior::LAMBDA_MIN;
    let marker_limited = window_marker_weak
        || gates.is_some_and(|(marker_gate, _)| {
            status == RollStatus::Ambiguous
                && marker_evidence
                    .partial_cmp(&marker_gate)
                    .is_none_or(|o| o.is_lt())
        });
    if marker_limited {
        status = RollStatus::LowSignal;
    }
    let finished = started.elapsed().as_secs_f64();

    let roll_free = slices.iter().filter(|r| r.group.is_none()).count();
    let mut log = json!({
        "method": version.method(),
        "method_version": version.version(),
        "family": match family { RollFamily::Window => "window_marker", RollFamily::SenSight => "sensight" },
        "constants": {
            "lambda_min": posterior::LAMBDA_MIN,
            "p_sat_mm": P_SAT_MM,
            "temperature": temperature,
            "localised_width_deg": posterior::LOCALISED_WIDTH_DEG,
            "localised_mass": posterior::LOCALISED_MASS,
            "resolved_mass": posterior::RESOLVED_MASS,
            "resolved_width_deg": posterior::RESOLVED_WIDTH_DEG,
            "near_band_mm": [lm.r_out + calib::NEAR_INNER_MARGIN_MM, calib::BAND_SPLIT_MM],
            "far_band_mm": [calib::BAND_SPLIT_MM, calib::FAR_OUTER_MM],
            "mode_merge_deg": posterior::MODE_MERGE_DEG,
            "mode_merge_drop": posterior::MODE_MERGE_DROP,
            "candidate_floor": posterior::CANDIDATE_FLOOR,
            "disagreement_signal": DISAGREEMENT_SIGNAL,
            "disagreement_window_deg": DISAGREEMENT_WINDOW_DEG,
            "piece_tolerance_deg": PIECE_TOLERANCE_DEG,
            "piece_direction_sd_deg": piece_sd,
            "conductor_weight": lm.conductor_weight,
            "piece_oblique_sd_deg": PIECE_OBLIQUE_SD_DEG,
            "piece_oblique_from_deg": PIECE_OBLIQUE_FROM_DEG,
            "piece_oblique_at_deg": PIECE_OBLIQUE_AT_DEG,
            "piece_oblique_max_sd_deg": PIECE_OBLIQUE_MAX_SD_DEG,
            "theta_grid_deg": 1.0,
            "template_grid_deg": THETA_GRID_STEP_DEG,
            "views": VIEWS,
            "template_angles": TEMPLATE_ANGLES,
        },
        "calibration": {
            "sigma_xy_mm": params.sigma_xy,
            "sigma_xy_slices": blur.slices,
            "sigma_n_mm": sigma_n,
            "sigma_n_prior_mm": [prior.0, prior.1],
            "sigma_a_mm": axial.sigma_a_mm,
            "sigma_a_free_mm": sigma_a_free,
            "axial_shift_mm": axial.shift_mm,
            "sigma_axial_shift_mm": axial.sigma_shift_mm,
            "b_hu": axial.b,
            "c_hu": axial.c,
            "d_hu": axial.d,
            "axial_profile_radii_mm": axial.radii_mm,
            "axial_profile_samples": axial.samples,
            "censored_fraction": axial.censored_fraction,
            "hu_max": ct.hu_max,
            "slice_spacing_mm": ct.dz,
            "gantry_tilt_deg": ct.tilt_deg,
            "roll_free_slices": roll_free,
            "roll_free_amplitudes": env.amplitudes,
            "environment_slices": env.slices,
            "noise_variance": env.var.iter().map(|b| b.to_vec()).collect::<Vec<_>>(),
            "noise_variance_metal": env.var_metal.iter().map(|b| b.to_vec()).collect::<Vec<_>>(),
            "metal_slices": env.metal_slices,
            "com_reference_planes": reference.len(),
            "com_sigma_mm": sigma_v,
            "com_thresholds_hu": [settings.tau_lo, settings.tau_hi],
            "blocks": block_logs,
        },
        "slices": slices.iter().enumerate().map(|(i, r)| {
            let pairs = |z: &Harmonics| -> Vec<Vec<[f64; 2]>> {
                z.iter()
                    .map(|band| band.iter().map(|c| [c.re, c.im]).collect())
                    .collect()
            };
            let fitted = r.group.map(|_| templates_of(i, best_shift).at(post.best_deg));
            json!({
                "k": r.k,
                "s_mm": r.s,
                "cue": r.group.map(|g| groups[g].name),
                "harmonics": pairs(&observed_of(i)),
                "template_streak": fitted.as_ref().map(|t| pairs(&t.0)),
                "template_metal": fitted.as_ref().map(|t| pairs(&t.1)),
            })
        }).collect::<Vec<_>>(),
        "cues": cue_logs.iter().map(cue_json).collect::<Vec<_>>(),
        "axial_shift_grid_mm": shifts,
        "axial_shift_mm": variants[best_shift].0,
        "posterior": {
            "theta_deg": (0..THETA_STEPS).collect::<Vec<_>>(),
            "log_likelihood": widened,
        },
        "candidates_theta_deg": post.candidates.iter().map(|m| m.best_deg).collect::<Vec<_>>(),
        "candidate_mass": post.candidates.iter().map(|m| m.mass).collect::<Vec<_>>(),
        "signal": post.signal,
        "status": status.as_str(),
        "flags": flags,
        "timings_s": {"calibration": calibrated, "total": finished},
    });
    if let (true, Some(obj)) = (v2, log.as_object_mut()) {
        obj.insert(
            "axis_offset".into(),
            json!({
                "components": axis_offset.directions.iter().zip(&axis_offset.components).zip(["tilt", "across"]).map(|((d, c), name)| json!({
                    "name": name,
                    "direction_a0_b0": d,
                    "degree": c.degree,
                    "coefficients_mm": c.coeffs,
                    "s_mean_mm": c.s_mean,
                    "s_scale_mm": c.s_scale,
                    "planes": c.planes,
                    "planes_used": c.used,
                    "runs": c.runs,
                    "residual_rms_mm": c.rms_mm,
                })).collect::<Vec<_>>(),
                "max_offset_mm": axis_offset.max_mm,
                "applied": axis_offset.applied,
                "cue_range_mm": [cue_range.0, cue_range.1],
                "plane_step_mm": axis::PLANE_STEP_MM,
                "grid_step_mm": axis::GRID_STEP_MM,
                "disk_mm": axis::DISK_MM,
                "background_mm": axis::BACKGROUND_MM,
                "recentre_rounds": axis::RECENTRE_ROUNDS,
                "min_snr": axis::MIN_SNR,
                "run_gap_mm": axis::RUN_GAP_MM,
                "min_planes_per_term": axis::MIN_PLANES_PER_TERM,
                "reject_scales": axis::REJECT_SCALES,
                "max_degree": axis::MAX_DEGREE,
                "max_applied_offset_mm": axis::MAX_OFFSET_MM,
            }),
        );
        obj.insert(
            "tilt_nuisance".into(),
            json!({
                "applied": omega_n_deg.is_some(),
                "omega_n_deg": omega_n_deg,
                "harmonics": TILT_NUISANCE_HARMONICS,
                "min_polar_angle_deg": TILT_NUISANCE_MIN_POLAR_DEG,
                "cue": "segment_profile",
            }),
        );
        obj.insert(
            "systematic".into(),
            json!({
                "estimates": estimates.iter().map(|e| json!({
                    "name": e.name,
                    "period_deg": e.period_deg,
                    "signal": e.signal,
                    "offset_deg": e.offset_deg,
                    "sd_deg": e.variance_deg2.sqrt(),
                })).collect::<Vec<_>>(),
                "q": systematic.q,
                "sigma_sys_deg": systematic.sigma_sys_deg,
                "widening_deg": systematic.widening_deg,
                "applied": systematic.widening_deg >= WIDENING_MIN_DEG,
                "scale": SYSTEMATIC_SCALE,
                "estimate_min_signal": ESTIMATE_MIN_SIGNAL,
                "estimate_variance_floor_deg2": ESTIMATE_VARIANCE_FLOOR_DEG2,
                "widening_min_deg": WIDENING_MIN_DEG,
                "fused_best_theta_deg": fused.best_deg,
                "log_likelihood_unwidened": log_likelihood,
            }),
        );
    }

    if let (Some((cal, source)), Some(obj)) = (&calibration, log.as_object_mut()) {
        let c = cal.family(family);
        obj.insert(
            "v3_raw".into(),
            v3::raw_json(
                &raw_estimates,
                marker_evidence,
                fused_evidence,
                &placebo_log,
            ),
        );
        obj.insert(
            "v3_calibration".into(),
            json!({
                "source": source,
                "constants": c.to_json(),
                "marker_direction_sd_deg": match family {
                    RollFamily::SenSight => piece_sd.max(c.marker_sd_deg),
                    RollFamily::Window => c.marker_sd_deg,
                },
                "marker_evidence": marker_evidence,
                "marker_gate": c.marker_gate,
                "fused_evidence": fused_evidence,
                "fused_gate": c.fused_gate,
                "marker_gate_effective": gates.map(|g| g.0),
                "fused_gate_effective": gates.map(|g| g.1),
                "ambiguous_to_low_signal": marker_limited,
                "placebo_zone_mm": [placebo_zone.0, placebo_zone.1],
                "placebo_draws": placebo_log.len(),
                "placebo_span_mm": v3::PLACEBO_SPAN_MM,
                "placebo_gap_mm": v3::PLACEBO_GAP_MM,
                "placebo_step_mm": v3::PLACEBO_STEP_MM,
                "gate_quantile": v3::GATE_QUANTILE,
                "gate_floor": v3::GATE_FLOOR,
                "piece_offset_prior_sd_deg": v3::PIECE_OFFSET_PRIOR_SD_DEG,
            }),
        );
    }
    if let (true, Some(obj)) = (window_v2, log.as_object_mut()) {
        obj.insert(
            "window_marker".into(),
            json!({
                "marker_signal": if v3 { marker_evidence } else { marker_signal },
                "min_signal": gates.map_or(posterior::LAMBDA_MIN, |g| g.0),
                "ambiguous_to_low_signal": marker_limited,
                "centre_of_mass": "first_moment",
            }),
        );
    }
    if let (true, Some(obj)) = (arc_widths.len() > 1, log.as_object_mut()) {
        let per_variant: Vec<f64> = per_shift
            .iter()
            .zip(&log_prior)
            .map(|(row, p)| log_sum_exp(row) + p)
            .collect();
        let evidence: Vec<f64> = (0..arc_widths.len())
            .map(|a| {
                let terms: Vec<f64> = per_variant
                    .iter()
                    .zip(&variants)
                    .filter(|(_, v)| v.1 == a)
                    .map(|(e, _)| *e)
                    .collect();
                log_sum_exp(&terms)
            })
            .collect();
        let norm = log_sum_exp(&evidence);
        obj.insert(
            "marker_arc".into(),
            json!({
                "widths_deg": arc_widths,
                "weights": evidence.iter().map(|e| (e - norm).exp()).collect::<Vec<_>>(),
                "best_width_deg": arc_widths[variants[best_shift].1],
                "catalogue_width_deg": markers.first().map(|m| model::arc_width(m.arc0_deg)),
            }),
        );
    }

    Ok(RollEstimate {
        status,
        theta_deg: post.best_deg,
        candidates: post.candidates.clone(),
        signal: post.signal,
        axial_shift_mm: variants[best_shift].0,
        polar_angle_deg,
        flags,
        log_likelihood: widened,
        log,
        frame,
        axis: u0,
    })
}

#[allow(clippy::too_many_arguments)]
fn block_dependence(
    frame: &LeadFrame,
    axis_offset: &axis::AxisOffset,
    slices: &[SliceRec],
    groups: &[Group<'_>],
    env: &Environment,
    offset_at: &dyn Fn(&LeadFrame, f64) -> Option<[f64; 2]>,
    v_ref: [f64; 2],
    templates_of: &dyn Fn(usize, usize) -> SliceTemplates,
    shift_index: usize,
) -> Vec<f64> {
    let mut runs: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    for (i, r) in slices.iter().enumerate() {
        let joins = current
            .last()
            .is_some_and(|&j: &usize| slices[j].k + 1 == r.k);
        if r.group.is_none() && (current.is_empty() || joins) {
            current.push(i);
        } else {
            if !current.is_empty() {
                runs.push(std::mem::take(&mut current));
            }
            if r.group.is_none() {
                current.push(i);
            }
        }
    }
    if !current.is_empty() {
        runs.push(current);
    }
    groups
        .iter()
        .enumerate()
        .map(|(g, group)| {
            let Some(part) = group.marker else {
                return 1.0;
            };
            let cue: Vec<usize> = (0..slices.len())
                .filter(|&i| slices[i].group == Some(g))
                .collect();
            if cue.is_empty() {
                return 1.0;
            }
            let blocks: Vec<&[usize]> = runs
                .iter()
                .flat_map(|run| run.chunks_exact(cue.len()))
                .collect();
            if blocks.len() < DEPENDENCE_MIN_BLOCKS {
                return 1.0;
            }
            let templates: Vec<SliceTemplates> =
                cue.iter().map(|&i| templates_of(i, shift_index)).collect();
            let centre_phi = {
                let arc = part.arc_at(0.5 * (part.z0_mm + part.z1_mm));
                0.5 * (arc[0] + arc[1])
            };
            let mut gs = Vec::new();
            let mut vs = Vec::new();
            for block in blocks {
                let s_lo = slices[block[0]].s;
                let s_hi = slices[block[block.len() - 1]].s;
                let offsets: Vec<[f64; 2]> = cues::plane_positions(s_lo, s_hi)
                    .into_iter()
                    .filter_map(|s| offset_at(&axis_offset.plane_frame(frame, s), s))
                    .collect();
                if offsets.is_empty() {
                    continue;
                }
                let mean = [
                    offsets.iter().map(|v| v[0]).sum::<f64>() / offsets.len() as f64 - v_ref[0],
                    offsets.iter().map(|v| v[1]).sum::<f64>() / offsets.len() as f64 - v_ref[1],
                ];
                for d in 0..36 {
                    let roll = d as f64 * 10.0;
                    let mut stat = 0.0;
                    for (&i, t) in block.iter().zip(&templates) {
                        let e = env.at(slices[i].s);
                        let (ts, _) = t.at(roll);
                        for band in 0..2 {
                            for h in 0..2 {
                                let z = slices[i].observed[band][h] - e[band][h];
                                stat += (z * ts[band][h].conj()).re / env.var[band][h];
                            }
                        }
                    }
                    let dir = (roll + centre_phi - 90.0).to_radians();
                    gs.push(stat);
                    vs.push(mean[0] * dir.cos() + mean[1] * dir.sin());
                }
            }
            cues::dependence(&gs, &vs)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_slices_set_their_own_noise_and_never_lower_it() {
        let zero = zero_harmonics();
        let mut loud = zero_harmonics();
        loud[0][0] = C64::new(30.0, 0.0);
        loud[1][3] = C64::new(0.0, 12.0);
        let quiet: Vec<FreeSlice> = (0..5)
            .map(|i| (18.0 + i as f64, zero, zero, zero, true))
            .collect();
        let plain = environment(&quiet, 25.0);
        assert_eq!(plain.metal_slices, 0);
        assert_eq!(plain.var_metal, plain.var);
        let mut with_metal = quiet.clone();
        with_metal.push((0.0, loud, zero, zero, false));
        with_metal.push((6.0, loud, zero, zero, false));
        let env = environment(&with_metal, 25.0);
        assert_eq!(env.metal_slices, 2);
        for band in 0..2 {
            for h in 0..HARMONICS {
                assert!(env.var_metal[band][h] >= env.var[band][h]);
            }
        }
        assert!(env.var_metal[0][0] > 1.5 * env.var[0][0]);
        let raw = 2.0 * 900.0 / 4.0;
        let expected =
            (4.0 * raw + NOISE_PRIOR_DOF * raw / HARMONICS as f64) / (4.0 + NOISE_PRIOR_DOF);
        assert!(
            (env.var_metal[0][0] - expected).abs() < 1e-6,
            "{}",
            env.var_metal[0][0]
        );
        assert!(env.var_metal[1][3] > env.var[1][3]);
    }

    #[test]
    fn a_direction_estimate_is_the_local_mean_and_spread_of_its_cue() {
        let ell: Vec<f64> = (0..360)
            .map(|i| {
                let d = geom::wrap180(i as f64 - 100.0);
                (20.0 - 0.5 * (d / 5.0).powi(2)).max(0.0)
            })
            .collect();
        let e = direction_estimate("piece", &ell, 360.0, 95.4).unwrap();
        assert!((e.offset_deg - 4.6).abs() < 0.05, "{}", e.offset_deg);
        assert!((e.variance_deg2 - 25.0).abs() < 1.5, "{}", e.variance_deg2);
        assert_eq!(e.signal, 40.0);
        let periodic: Vec<f64> = (0..360)
            .map(|i| {
                let d = (i as f64 - 100.0).rem_euclid(60.0);
                let d = if d > 30.0 { d - 60.0 } else { d };
                (20.0 - 0.5 * (d / 5.0).powi(2)).max(0.0)
            })
            .collect();
        let folded = direction_estimate("segment", &periodic, 60.0, 157.0).unwrap();
        assert!(
            (folded.offset_deg - 3.0).abs() < 0.05,
            "{}",
            folded.offset_deg
        );
        assert!(
            (folded.variance_deg2 - 25.0).abs() < 1.5,
            "{}",
            folded.variance_deg2
        );
        let weak: Vec<f64> = ell.iter().map(|v| v * 0.05).collect();
        assert!(direction_estimate("weak", &weak, 360.0, 100.0).is_none());
    }

    #[test]
    fn v2_fits_the_axis_and_the_tilt_nuisance_on_a_tilted_rendered_lead() {
        let Some(model) = crate::electrode_catalog::by_name("Medtronic B33005") else {
            panic!("catalogue model missing");
        };
        let Some(lm) = LeadModel::new(model) else {
            panic!("no metal parts");
        };
        let tilt = 20f64.to_radians();
        let u = [0.0, tilt.sin(), tilt.cos()];
        let frame = LeadFrame::new([0.0, -2.0, 0.0], u);
        let (data, aff) =
            calib::tests::rendered_lead(&lm, &frame, 0.0, 0.5, 0.5, 6000.0, f64::INFINITY);
        let tail = crate::math::add3(frame.h, scale3(u, 10.0));
        let meta = ScanMeta {
            slice_thickness_mm: Some(0.5),
        };
        let v1 = estimate_roll_fusion(&data, &aff, frame.h, tail, model, &meta, FusionVersion::V1);
        let v2 = estimate_roll_fusion(&data, &aff, frame.h, tail, model, &meta, FusionVersion::V2);
        let (Ok(v1), Ok(v2)) = (v1, v2) else {
            panic!("estimation failed");
        };
        assert!(v1.log.get("axis_offset").is_none());
        assert_eq!(v1.log["method"], METHOD);
        assert_eq!(v2.log["method"], METHOD_V2);
        let offset = &v2.log["axis_offset"];
        assert_eq!(offset["applied"], true, "{offset}");
        let fitted = |s: f64| -> [f64; 2] {
            let mut out = [0.0; 2];
            for c in offset["components"].as_array().into_iter().flatten() {
                let t = (s - c["s_mean_mm"].as_f64().unwrap_or(0.0))
                    / c["s_scale_mm"].as_f64().unwrap_or(1.0);
                let v: f64 = c["coefficients_mm"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .enumerate()
                    .map(|(k, x)| x.as_f64().unwrap_or(0.0) * t.powi(k as i32))
                    .sum();
                let d = &c["direction_a0_b0"];
                out[0] += v * d[0].as_f64().unwrap_or(0.0);
                out[1] += v * d[1].as_f64().unwrap_or(0.0);
            }
            out
        };
        for s in [2.0, 8.0, 14.0] {
            let d = sub3(frame.h, v2.frame.axis_point(s));
            let off = sub3(d, scale3(u, dot3(d, u)));
            let truth = [dot3(off, v2.frame.a0), dot3(off, v2.frame.b0)];
            let e = fitted(s);
            assert!(
                (e[0] - truth[0]).hypot(e[1] - truth[1]) < 0.05,
                "s {s}: fitted {e:?}, true axis {truth:?}"
            );
        }
        assert_eq!(v2.log["tilt_nuisance"]["applied"], true);
        let systematic = &v2.log["systematic"];
        assert!(
            systematic["estimates"].as_array().map_or(0, Vec::len) >= 2,
            "{systematic}"
        );
        assert_eq!(v2.status, RollStatus::Resolved);
        assert!(
            geom::wrap180(v2.theta_deg - 90.0).abs() < 5.0,
            "{}",
            v2.theta_deg
        );
    }

    #[test]
    fn the_systematic_term_widens_only_for_excess_scatter() {
        let est = |offset_deg: f64, sd: f64| DirectionEstimate {
            name: "x".into(),
            period_deg: 360.0,
            signal: 50.0,
            offset_deg,
            variance_deg2: sd * sd,
        };
        let agree = systematic_of(&[est(1.0, 2.0), est(-1.0, 2.0)]);
        assert_eq!(agree.sigma_sys_deg, 0.0);
        assert_eq!(agree.widening_deg, 0.0);
        let apart = systematic_of(&[est(10.0, 2.0), est(-10.0, 2.0)]);
        assert!((apart.q - 50.0).abs() < 1e-9);
        assert!((apart.sigma_sys_deg - 14.0).abs() < 1e-9);
        assert!((apart.widening_deg - 98f64.sqrt() * SYSTEMATIC_SCALE).abs() < 1e-9);
        assert_eq!(systematic_of(&[est(30.0, 1.0)]), Systematic::default());
    }

    #[test]
    fn conductor_weight_follows_the_calibrated_ratio_within_its_bounds() {
        let fit = |c: f64, d: f64, limited: bool| AxialFit {
            c,
            d,
            limited,
            ..AxialFit::fallback(0.5, 3071.0)
        };
        assert!((conductor_weight_of(&fit(40000.0, 18000.0, false)) - 0.45).abs() < 1e-12);
        assert_eq!(conductor_weight_of(&fit(40000.0, 90000.0, false)), 1.0);
        assert_eq!(conductor_weight_of(&fit(40000.0, -5.0, false)), 0.0);
        assert_eq!(
            conductor_weight_of(&fit(40000.0, 18000.0, true)),
            model::CONDUCTOR_WEIGHT
        );
        assert_eq!(
            conductor_weight_of(&fit(0.0, 18000.0, false)),
            model::CONDUCTOR_WEIGHT
        );
        assert_eq!(
            conductor_weight_of(&fit(f64::INFINITY, f64::INFINITY, false)),
            model::CONDUCTOR_WEIGHT
        );
        assert_eq!(
            conductor_weight_of(&fit(40000.0, f64::NAN, false)),
            model::CONDUCTOR_WEIGHT
        );
    }

    #[test]
    fn piece_direction_uncertainty_starts_at_forty_degrees_and_is_capped() {
        assert_eq!(piece_direction_sd_deg(0.0), 0.0);
        assert_eq!(piece_direction_sd_deg(40f64.to_radians()), 0.0);
        assert!((piece_direction_sd_deg(50f64.to_radians()) - PIECE_OBLIQUE_SD_DEG).abs() < 1e-9);
        let mid = piece_direction_sd_deg(45f64.to_radians());
        assert!(mid > 0.0 && mid < PIECE_OBLIQUE_SD_DEG);
        assert_eq!(
            piece_direction_sd_deg(80f64.to_radians()),
            PIECE_OBLIQUE_MAX_SD_DEG
        );
    }

    #[test]
    fn marginalising_a_direction_widens_a_peak_and_keeps_a_flat_curve() {
        let flat = vec![3.0; 360];
        for v in marginalise_direction(&flat, 10.0) {
            assert!((v - 3.0).abs() < 1e-9);
        }
        let peak: Vec<f64> = (0..360)
            .map(|i| -0.5 * (wrap180(i as f64 - 90.0) / 4.0).powi(2))
            .collect();
        assert_eq!(marginalise_direction(&peak, 0.0), peak);
        let wide = marginalise_direction(&peak, 10.0);
        let top = wide.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!((wide[90] - top).abs() < 1e-12);
        let sd = |l: &[f64]| -> f64 {
            let w: Vec<f64> = l.iter().map(|v| v.exp()).collect();
            let total: f64 = w.iter().sum();
            (w.iter()
                .enumerate()
                .map(|(i, p)| p * wrap180(i as f64 - 90.0).powi(2))
                .sum::<f64>()
                / total)
                .sqrt()
        };
        let expected = (4.0f64.powi(2) + 10.0f64.powi(2)).sqrt();
        assert!((sd(&wide) - expected).abs() < 0.3, "{}", sd(&wide));
    }
    #[test]
    fn a_marker_arc_variant_keeps_the_centre_and_sets_the_width() {
        let Some(model) = crate::electrode_catalog::by_name("Boston Scientific Vercise Directed")
        else {
            panic!("catalogue model missing");
        };
        let Some(lm) = LeadModel::new(model) else {
            panic!("no metal parts");
        };
        let markers = lm.directional_markers();
        let Some(marker) = markers.first() else {
            panic!("no directional marker");
        };
        let centre = 0.5 * (marker.arc0_deg[0] + marker.arc0_deg[1]);
        for width in WINDOW_MARKER_ARCS_DEG {
            let narrow = with_marker_arc(marker, width);
            assert_eq!(model::arc_width(narrow.arc0_deg), width);
            assert_eq!(model::arc_width(narrow.arc1_deg), width);
            let mid = 0.5 * (narrow.arc0_deg[0] + narrow.arc0_deg[1]);
            assert!(geom::wrap180(mid - centre).abs() < 1e-9, "{mid} {centre}");
            assert_eq!(narrow.z0_mm, marker.z0_mm);
            assert_eq!(narrow.z1_mm, marker.z1_mm);
        }
        let mut wrapped = (*marker).clone();
        wrapped.arc0_deg = [340.0, 400.0];
        wrapped.arc1_deg = [340.0, 400.0];
        assert_eq!(with_marker_arc(&wrapped, 120.0).arc0_deg, [310.0, 430.0]);
        let mut ring = (*marker).clone();
        ring.arc0_deg = [0.0, 360.0];
        ring.arc1_deg = [0.0, 360.0];
        assert_eq!(with_marker_arc(&ring, 60.0).arc0_deg, [0.0, 360.0]);
        for part in lm.parts.iter().filter(|p| p.kind != MetalPartKind::Marker) {
            let same = with_marker_arc(part, 60.0);
            assert_eq!(same.arc0_deg, part.arc0_deg);
            assert_eq!(same.arc1_deg, part.arc1_deg);
        }
    }

    #[test]
    fn v2_resolves_a_rendered_window_marker_lead_and_logs_the_marker_arc() {
        let Some(model) = crate::electrode_catalog::by_name("Boston Scientific Vercise Directed")
        else {
            panic!("catalogue model missing");
        };
        let Some(lm) = LeadModel::new(model) else {
            panic!("no metal parts");
        };
        let tilt = 20f64.to_radians();
        let u = [0.0, tilt.sin(), tilt.cos()];
        let frame = LeadFrame::new([0.0, -2.0, 0.0], u);
        let (data, aff) =
            calib::tests::rendered_lead(&lm, &frame, 0.0, 0.5, 0.5, 6000.0, f64::INFINITY);
        let tail = crate::math::add3(frame.h, scale3(u, 10.0));
        let meta = ScanMeta {
            slice_thickness_mm: Some(0.5),
        };
        let v1 = estimate_roll_fusion(&data, &aff, frame.h, tail, model, &meta, FusionVersion::V1);
        let v2 = estimate_roll_fusion(&data, &aff, frame.h, tail, model, &meta, FusionVersion::V2);
        let (Ok(v1), Ok(v2)) = (v1, v2) else {
            panic!("estimation failed");
        };
        assert!(v1.log.get("marker_arc").is_none());
        assert!(v1.log.get("window_marker").is_none());
        assert_eq!(v2.log["method_version"], METHOD_VERSION_V2);
        let arc = &v2.log["marker_arc"];
        let weights: Vec<f64> = arc["weights"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_f64)
            .collect();
        assert_eq!(weights.len(), WINDOW_MARKER_ARCS_DEG.len(), "{arc}");
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-9, "{arc}");
        let window = &v2.log["window_marker"];
        assert!(
            window["marker_signal"].as_f64().unwrap_or(0.0) >= posterior::LAMBDA_MIN,
            "{window}"
        );
        assert_eq!(window["ambiguous_to_low_signal"], false);
        assert_eq!(arc["catalogue_width_deg"], 152.0, "{arc}");
        assert_eq!(v2.status, RollStatus::Resolved);
        assert!(
            geom::wrap180(v2.theta_deg - 90.0).abs() < 5.0,
            "{}",
            v2.theta_deg
        );
        assert!(
            geom::wrap180(v2.theta_deg - v1.theta_deg).abs() < 5.0,
            "v1 {} v2 {}",
            v1.theta_deg,
            v2.theta_deg
        );
    }
    fn rotated(frame: &LeadFrame, phi_deg: f64) -> LeadFrame {
        let (s, c) = phi_deg.to_radians().sin_cos();
        let mix = |a: [f64; 3], b: [f64; 3], x: f64, y: f64| {
            [
                a[0] * x + b[0] * y,
                a[1] * x + b[1] * y,
                a[2] * x + b[2] * y,
            ]
        };
        LeadFrame {
            h: frame.h,
            u: frame.u,
            a0: mix(frame.a0, frame.b0, c, s),
            b0: mix(frame.a0, frame.b0, -s, c),
        }
    }

    fn vercise_scene(model_name: &str) -> (&'static ElectrodeGeometry, LeadFrame, [f64; 3]) {
        let Some(model) = crate::electrode_catalog::by_name(model_name) else {
            panic!("catalogue model missing");
        };
        let tilt = 20f64.to_radians();
        let u = [0.0, tilt.sin(), tilt.cos()];
        let frame = LeadFrame::new([0.0, -2.0, 0.0], u);
        let tail = crate::math::add3(frame.h, scale3(u, 10.0));
        (model, frame, tail)
    }

    #[test]
    fn v3_follows_a_rotation_of_the_rendered_lead() {
        let (model, frame, tail) = vercise_scene("Boston Scientific Vercise Directed");
        let Some(lm) = LeadModel::new(model) else {
            panic!("no metal parts");
        };
        let meta = ScanMeta {
            slice_thickness_mm: Some(0.5),
        };
        let mut rolls = Vec::new();
        for phi in [0.0, 50.0] {
            let (data, aff) = calib::tests::rendered_lead(
                &lm,
                &rotated(&frame, phi),
                0.0,
                0.5,
                0.5,
                6000.0,
                f64::INFINITY,
            );
            let Ok(est) =
                estimate_roll_fusion(&data, &aff, frame.h, tail, model, &meta, FusionVersion::V3)
            else {
                panic!("estimation failed");
            };
            assert_eq!(est.log["method_version"], METHOD_VERSION_V3);
            assert_eq!(est.log["v3_calibration"]["source"], "frozen");
            assert_ne!(
                est.status,
                RollStatus::LowSignal,
                "{}",
                est.log["v3_calibration"]
            );
            rolls.push(est.theta_deg);
        }
        assert!(
            geom::wrap180(rolls[1] - rolls[0] - 50.0).abs() < 3.0,
            "{rolls:?}"
        );
    }

    #[test]
    fn v3_reports_low_signal_for_a_lead_without_directional_metal() {
        let (model, frame, tail) = vercise_scene("Boston Scientific Vercise Directed");
        let Some(lm) = LeadModel::new(model) else {
            panic!("no metal parts");
        };
        let rings: Vec<MetalPart> = lm
            .parts
            .iter()
            .map(|p| {
                let mut ring = p.clone();
                ring.arc0_deg = [0.0, 360.0];
                ring.arc1_deg = [0.0, 360.0];
                ring
            })
            .collect();
        let ring_model = LeadModel {
            parts: &rings,
            ..lm
        };
        let (data, aff) =
            calib::tests::rendered_lead(&ring_model, &frame, 0.0, 0.5, 0.5, 6000.0, f64::INFINITY);
        let meta = ScanMeta {
            slice_thickness_mm: Some(0.5),
        };
        let Ok(est) =
            estimate_roll_fusion(&data, &aff, frame.h, tail, model, &meta, FusionVersion::V3)
        else {
            panic!("estimation failed");
        };
        assert_eq!(
            est.status,
            RollStatus::LowSignal,
            "{}",
            est.log["v3_calibration"]
        );
    }
}

// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{Result, SimError};
use crate::phantom::Phantom;
use crate::physics::{Paths, Physics};
use crate::recon::{FanFilter, Kernel};
use crate::rng::ChaCha8;
use crate::vec3::{unit, V3};

/// z-interpolation of a helical scan to axial slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Hash)]
pub enum HelicalInterpolation {
    /// Linear interpolation between the nearest direct or complementary rays (180° LI;
    /// multi-row: 180MLI).
    #[serde(rename = "180li")]
    Li180,
    /// Linear interpolation between the nearest rays of the same view angle (360° LI).
    #[serde(rename = "360li")]
    Li360,
}

impl HelicalInterpolation {
    pub fn name(self) -> &'static str {
        match self {
            HelicalInterpolation::Li180 => "180li",
            HelicalInterpolation::Li360 => "360li",
        }
    }
}

/// Helical (spiral) acquisition (specs/20 §15 *Helical acquisition*): a multi-row detector, rows
/// as parallel fan beams (or a cone when `cone`), the table moving `pitch · rows · row_mm` per
/// rotation, and z-interpolation of the line integrals to axial slices followed by a
/// rectangular z-filter, then the same fan-beam filtered back projection as the axial mode.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Helical {
    /// Detector rows.
    pub rows: usize,
    /// Collimated width of one row at the isocentre (mm).
    pub row_mm: f64,
    /// Table feed per rotation over the total collimation.
    pub pitch: f64,
    pub interpolation: HelicalInterpolation,
    /// Width of the rectangular z-filter applied after the interpolation (mm); 0 = none.
    pub z_filter_mm: f64,
    /// Rows diverge from the focal spot (cone beam); otherwise each row is a fan in its own
    /// plane. The reconstruction ignores the cone angle either way.
    pub cone: bool,
    /// Samples across the width of one row (trapezoidal row profile, FWHM = `row_mm`).
    pub sub_rows: usize,
}

impl Helical {
    /// Parallel rows, a z-filter of the slice thickness and 3 samples per row.
    pub fn new(
        rows: usize,
        row_mm: f64,
        pitch: f64,
        interpolation: HelicalInterpolation,
        slice_thickness_mm: f64,
    ) -> Self {
        Self {
            rows,
            row_mm,
            pitch,
            interpolation,
            z_filter_mm: slice_thickness_mm,
            cone: false,
            sub_rows: 3,
        }
    }

    pub fn collimation_mm(&self) -> f64 {
        self.rows as f64 * self.row_mm
    }

    pub fn feed_mm(&self) -> f64 {
        self.pitch * self.collimation_mm()
    }

    /// Centre of row `r` relative to the focal spot's table position (mm, at the isocentre).
    pub fn offset(&self, r: f64) -> f64 {
        (r - 0.5 * (self.rows as f64 - 1.0)) * self.row_mm
    }

    /// Largest z gap between neighbouring measured rays of one view angle (mm), including the
    /// complementary rays for 180LI at every fan angle up to `fan_half` (radians).
    pub fn max_gap_mm(&self, fan_half: f64) -> f64 {
        let feed = self.feed_mm();
        let base: Vec<f64> = (-4..=4)
            .flat_map(|m| (0..self.rows).map(move |r| (m, r)))
            .map(|(m, r)| f64::from(m) * feed + self.offset(r as f64))
            .collect();
        let shifts: Vec<Option<f64>> = match self.interpolation {
            HelicalInterpolation::Li360 => vec![None],
            HelicalInterpolation::Li180 => (-4..=4)
                .map(|i| {
                    let g = fan_half * f64::from(i) / 4.0;
                    Some(feed * (0.5 + g / std::f64::consts::PI))
                })
                .collect(),
        };
        shifts
            .into_iter()
            .map(|shift| {
                let mut z = base.clone();
                if let Some(d) = shift {
                    z.extend(base.iter().map(|b| b + d));
                }
                z.sort_by(f64::total_cmp);
                z.windows(2)
                    .filter(|w| w[0] >= -feed && w[0] <= feed)
                    .map(|w| w[1] - w[0])
                    .fold(0.0, f64::max)
            })
            .fold(0.0, f64::max)
    }

    /// Band beyond the first and last slice centre whose rows are traced (mm).
    pub fn band_margin_mm(&self, fan_half: f64) -> f64 {
        0.5 * self.z_filter_mm.max(0.0) + self.max_gap_mm(fan_half) + 2.0 * self.row_mm
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Protocol {
    pub source_isocentre_mm: f64,
    pub source_detector_mm: f64,
    pub channels: usize,
    pub channel_mm: f64,
    /// Channel offset in channels (quarter-detector offset).
    pub channel_offset: f64,
    pub views: usize,
    pub slice_thickness_mm: f64,
    pub spacing_mm: f64,
    /// Number of slices; 0 = enough to cover the leads from the apex to the top of the
    /// marker plus `slab_margin_mm`. A fixed count is anchored on the marker top.
    pub slices: usize,
    #[serde(default = "default_slab_margin")]
    pub slab_margin_mm: f64,
    pub tilt_deg: f64,
    pub sub_slices: usize,
    /// Trapezoidal slice sensitivity profile: plateau and base as fractions of the thickness.
    pub profile_plateau: f64,
    pub profile_base: f64,
    pub aperture_samples: usize,
    /// Photons per ray; `None` = noise-free.
    pub i0: Option<f64>,
    pub sigma_det_channels: f64,
    /// Focal spot width (FWHM, mm); blurs the projections by its image at the isocentre,
    /// `f · (SDD − SID) / SID` on the detector. Default `FOCAL_SPOT_MM`; sweep levels
    /// `FOCAL_SPOT_LEVELS_MM`.
    #[serde(default = "default_focal_spot")]
    pub focal_spot_mm: f64,
    /// Scatter left after the scanner's scatter correction, as a fraction of the metal-free
    /// primary signal of the same ray: it fills the shadow of the metal, lowering the metal's
    /// reconstructed values and deepening the streaks. The scanner's water calibration removes
    /// it from metal-free rays, so the signal is divided by `1 + scatter_residual`. Default
    /// `SCATTER_RESIDUAL`; sweep levels `SCATTER_LEVELS`.
    #[serde(default = "default_scatter")]
    pub scatter_residual: f64,
    /// Lowest signal (photons per ray) kept before the logarithm: photon starvation and the
    /// electronic noise floor cap the line integrals of rays through metal.
    #[serde(default = "default_count_floor")]
    pub count_floor: f64,
    /// Slice sensitivity profile FWHM as a multiple of the nominal slice thickness (spiral
    /// reconstructions broaden it). Default `PROFILE_FWHM_FACTOR`; sweep levels
    /// `PROFILE_FACTOR_LEVELS`.
    #[serde(default = "default_profile_factor")]
    pub profile_fwhm_factor: f64,
    /// Wide component of the in-plane point-spread function: the projections are blurred by
    /// `(1 − w) · G(core) + w · G(skirt)`, `w` this weight and the core the detector and
    /// focal-spot blur. 0 = a single Gaussian (default); sweep level `SKIRT_LEVEL`.
    #[serde(default)]
    pub skirt_weight: f64,
    /// Standard deviation of the wide component at the isocentre (mm).
    #[serde(default)]
    pub skirt_sigma_mm: f64,
    /// Soft cap (line-integral units) on the attenuation that platinum–iridium adds to a ray:
    /// the excess over the same ray traced without it becomes `c · tanh(excess / c)`.
    /// Empirical: calibrated on clinical CTs, whose metal reads several times weaker than the
    /// polychromatic model gives (specs/20 §15). 0 = no cap. Default `METAL_EXCESS_CAP`;
    /// sweep levels `METAL_CAP_LEVELS`.
    #[serde(default)]
    pub metal_excess_cap: f64,
    /// Gaussian blur (standard deviation, mm) applied in-plane and along the slice normal
    /// after the reconstruction is clamped to the stored scale: the scanner clips before it
    /// reformats (thin slices combined into the written thickness, in-plane resampling), so
    /// clipped metal reads just below the top of the scale and its edges spread. 0 = none.
    /// Defaults `POST_CLIP_SIGMA_XY_MM` / `POST_CLIP_SIGMA_Z_MM`; sweep level `post-clip blur 0`.
    #[serde(default)]
    pub post_clip_sigma_xy_mm: f64,
    #[serde(default)]
    pub post_clip_sigma_z_mm: f64,
    pub kernel: Kernel,
    pub pixel_mm: f64,
    /// Region of interest (mm, in-plane); `None` = both leads plus the margin. A given size
    /// grows to that when it is smaller.
    pub roi_mm: Option<[f64; 2]>,
    /// Least in-plane margin around the leads (mm); a lead tilted against the slices gets
    /// more (`case::border_margin_mm`).
    pub roi_margin_mm: f64,
    pub extended_hu: bool,
    /// Helical acquisition; `None` = axial (the default). In helical mode the slice profile
    /// comes from the rows and the z-interpolation, so `profile_fwhm_factor` and `sub_slices`
    /// are not used, and `I0` is scaled by `row_mm / slice_thickness_mm` per row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub helical: Option<Helical>,
}

fn default_slab_margin() -> f64 {
    5.0
}

/// Defaults calibrated on clinical SenSight CTs (specs/20 §15 *Calibrated defaults*, 2026-12-04):
/// image statistics of six real leads (in-plane and axial blur of the shaft, clipped radius and
/// radial profile of the ring contacts, segment and marker contrast, streaks, noise) against the
/// same statistics measured on simulated leads. Every value of version 0.2 stays a sweep level.
/// Photons per ray (version 0.2: 3e5, sweep level `I0 3e5`).
pub const I0: f64 = 1e5;
/// Nominal small focal spot of head CT tubes (mm, assumed; version 0.2: none).
pub const FOCAL_SPOT_MM: f64 = 0.9;
pub const FOCAL_SPOT_LEVELS_MM: [f64; 1] = [0.0];
/// Residual scatter after the grid and the scanner's correction, fraction of the metal-free
/// primary (assumed; version 0.2: none).
pub const SCATTER_RESIDUAL: f64 = 0.06;
pub const SCATTER_LEVELS: [f64; 2] = [0.0, 0.03];
/// Slice-profile FWHM over the nominal thickness (helical z-interpolation; version 0.2: 1).
pub const PROFILE_FWHM_FACTOR: f64 = 1.6;
pub const PROFILE_FACTOR_LEVELS: [f64; 2] = [1.0, 1.3];
/// Soft cap on the platinum–iridium excess of a ray (line-integral units; version 0.2: none).
pub const METAL_EXCESS_CAP: f64 = 0.25;
pub const METAL_CAP_LEVELS: [f64; 2] = [0.0, 0.5];
/// Blur after the clamp to the stored scale (mm; version 0.2: none).
pub const POST_CLIP_SIGMA_XY_MM: f64 = 0.15;
pub const POST_CLIP_SIGMA_Z_MM: f64 = 0.3;
/// Wide point-spread component: (weight, standard deviation in mm); off by default.
pub const SKIRT_WEIGHT: f64 = 0.0;
pub const SKIRT_SIGMA_MM: f64 = 0.0;
pub const SKIRT_LEVEL: (f64, f64) = (0.1, 2.5);
/// In-plane distance from the isocentre (mm) up to which the lead reach of a cone-beam helical
/// scan covers the rays' z spread; the leads lie within about 25 mm (`case.rs` targets).
pub const CONE_REACH_RADIUS_MM: f64 = 100.0;
/// Upper bound of the cap and of every extra blur width (mm), so a kernel stays small.
pub const MAX_BLUR_MM: f64 = 10.0;

/// A field missing from a saved case takes the value of the version that did not write it.
fn default_focal_spot() -> f64 {
    0.0
}

pub const COUNT_FLOOR: f64 = 1.0;

fn default_count_floor() -> f64 {
    COUNT_FLOOR
}

fn default_scatter() -> f64 {
    0.0
}

fn default_profile_factor() -> f64 {
    1.0
}

impl Default for Protocol {
    fn default() -> Self {
        Self {
            source_isocentre_mm: 595.0,
            source_detector_mm: 1085.0,
            channels: 900,
            channel_mm: 1.0,
            channel_offset: 0.25,
            views: 1152,
            slice_thickness_mm: 1.0,
            spacing_mm: 1.0,
            slices: 0,
            slab_margin_mm: default_slab_margin(),
            tilt_deg: 0.0,
            sub_slices: 9,
            profile_plateau: 0.6,
            profile_base: 1.4,
            aperture_samples: 2,
            i0: Some(I0),
            sigma_det_channels: 0.4,
            focal_spot_mm: FOCAL_SPOT_MM,
            scatter_residual: SCATTER_RESIDUAL,
            count_floor: COUNT_FLOOR,
            profile_fwhm_factor: PROFILE_FWHM_FACTOR,
            skirt_weight: SKIRT_WEIGHT,
            skirt_sigma_mm: SKIRT_SIGMA_MM,
            metal_excess_cap: METAL_EXCESS_CAP,
            post_clip_sigma_xy_mm: POST_CLIP_SIGMA_XY_MM,
            post_clip_sigma_z_mm: POST_CLIP_SIGMA_Z_MM,
            kernel: Kernel::Standard,
            pixel_mm: 0.45,
            roi_mm: None,
            roi_margin_mm: 15.0,
            extended_hu: false,
            helical: None,
        }
    }
}

impl Protocol {
    /// Reduced protocol of the `quick` set (specs/20 §15).
    pub fn quick() -> Self {
        Self {
            views: 576,
            slab_margin_mm: 2.0,
            ..Self::default()
        }
    }

    pub fn fan_angle_step(&self) -> f64 {
        self.channel_mm / self.source_detector_mm
    }

    /// Channel spacing projected to the isocentre (mm).
    pub fn iso_channel_mm(&self) -> f64 {
        self.channel_mm * self.source_isocentre_mm / self.source_detector_mm
    }

    pub fn table_step_mm(&self) -> f64 {
        self.spacing_mm / self.tilt_deg.to_radians().cos()
    }

    /// Total Gaussian blur of the projections (channels): detector blur and focal spot.
    pub fn blur_channels(&self) -> f64 {
        let m = (self.source_detector_mm - self.source_isocentre_mm) / self.source_isocentre_mm;
        let focal = self.focal_spot_mm * m / (2.0 * (2.0 * 2f64.ln()).sqrt()) / self.channel_mm;
        self.sigma_det_channels.hypot(focal)
    }

    pub fn profile_fwhm_mm(&self) -> f64 {
        self.slice_thickness_mm * self.profile_fwhm_factor
    }

    /// Sub-slice offsets along the slice normal (mm) and their weights (sum 1).
    pub fn sub_slice_profile(&self) -> Vec<(f64, f64)> {
        trapezoid_profile(
            self.profile_fwhm_mm(),
            self.profile_plateau,
            self.profile_base,
            self.sub_slices,
        )
    }

    /// Extent of the rays beyond the last slice centre that the leads must reach (mm), before
    /// the safety margin of the caller.
    pub fn z_reach_mm(&self) -> f64 {
        match &self.helical {
            None => 0.5 * self.profile_base * self.slice_thickness_mm,
            Some(h) => {
                let fan_half = 0.5 * self.channels as f64 * self.fan_angle_step();
                let cone = if h.cone {
                    (0.5 * h.rows as f64 + 1.0) * h.row_mm * CONE_REACH_RADIUS_MM
                        / self.source_isocentre_mm
                } else {
                    0.0
                };
                h.band_margin_mm(fan_half) + 0.5 * self.profile_base * h.row_mm + cone
            }
        }
    }

    pub fn validate(&self, case: &str) -> Result<()> {
        let bad = |why: &str| {
            Err(SimError::InvalidCase {
                case: case.to_owned(),
                why: why.to_owned(),
            })
        };
        if self.channels < 16 || self.views < 16 {
            return bad("too few channels or views");
        }
        if !(self.source_detector_mm > self.source_isocentre_mm && self.source_isocentre_mm > 0.0) {
            return bad("source-detector distance must exceed source-isocentre distance");
        }
        if !(self.slice_thickness_mm > 0.0 && self.spacing_mm > 0.0 && self.pixel_mm > 0.0) {
            return bad("slice thickness, spacing and pixel size must be positive");
        }
        if self.tilt_deg.is_nan() || self.tilt_deg.abs() >= 45.0 {
            return bad("gantry tilt must be below 45 degrees");
        }
        if !(0.0 < self.profile_plateau && self.profile_plateau < 1.0 && self.profile_base > 1.0) {
            return bad("slice profile: plateau below 1 and base above 1 slice thickness");
        }
        let non_negative = |v: f64| (0.0..=MAX_BLUR_MM).contains(&v);
        if ![
            self.metal_excess_cap,
            self.post_clip_sigma_xy_mm,
            self.post_clip_sigma_z_mm,
        ]
        .into_iter()
        .all(non_negative)
        {
            return bad("metal cap and post-clip blur must lie in 0-10");
        }
        if !(0.0..=1.0).contains(&self.skirt_weight) || !non_negative(self.skirt_sigma_mm) {
            return bad("skirt weight must lie in 0-1 and its width in 0-10 mm");
        }
        if self.i0.is_some_and(|i| i.is_nan() || i < 1.0) {
            return bad("I0 must be at least 1");
        }
        if let Some(h) = &self.helical {
            if self.tilt_deg != 0.0 {
                return bad("helical acquisition needs a gantry tilt of 0");
            }
            if !(1..=320).contains(&h.rows) || !(1..=15).contains(&h.sub_rows) {
                return bad("helical: 1-320 rows and 1-15 samples per row");
            }
            if !(0.1..=5.0).contains(&h.row_mm) || !(0.1..=2.0).contains(&h.pitch) {
                return bad("helical: row width 0.1-5 mm and pitch 0.1-2");
            }
            if !(0.0..=MAX_BLUR_MM).contains(&h.z_filter_mm) {
                return bad("helical: z-filter width must lie in 0-10 mm");
            }
            if h.interpolation == HelicalInterpolation::Li360 && h.pitch > 1.0 {
                return bad("helical: 360LI needs a pitch of at most 1");
            }
        }
        Ok(())
    }
}

/// Trapezoidal sensitivity profile of FWHM `t` (plateau and base as fractions of it) sampled at
/// `k` points: offsets and weights (sum 1).
pub fn trapezoid_profile(t: f64, plateau: f64, base: f64, k: usize) -> Vec<(f64, f64)> {
    let a = 0.5 * plateau * t;
    let b = 0.5 * base * t;
    let k = k.max(1);
    if k == 1 {
        return vec![(0.0, 1.0)];
    }
    let raw: Vec<(f64, f64)> = (0..k)
        .map(|i| {
            let d = -b + (i as f64 + 0.5) * 2.0 * b / k as f64;
            let w = if d.abs() <= a {
                1.0
            } else {
                ((b - d.abs()) / (b - a)).max(0.0)
            };
            (d, w)
        })
        .collect();
    let s: f64 = raw.iter().map(|r| r.1).sum();
    raw.into_iter().map(|(d, w)| (d, w / s)).collect()
}

/// Where the slices and the reconstruction grid lie.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SlabPlan {
    /// World z of the isocentre of slice 0 (on the gantry axis, x = y = 0).
    pub z0: f64,
    pub slices: usize,
    /// In-plane coordinates of the first pixel (along x and the tilted y axis).
    pub x_lo: f64,
    pub y_lo: f64,
    pub nx: usize,
    pub ny: usize,
}

pub struct HuVolume {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub hu: Vec<f32>,
    /// Rows of the voxel-to-world matrix (RAS mm).
    pub affine: [[f64; 4]; 3],
}

impl HuVolume {
    pub fn get(&self, i: usize, j: usize, k: usize) -> f32 {
        self.hu[(k * self.ny + j) * self.nx + i]
    }
}

pub fn slice_axes(tilt_deg: f64) -> (V3, V3, V3) {
    let (s, c) = tilt_deg.to_radians().sin_cos();
    ([1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c])
}

pub fn affine(p: &Protocol, plan: &SlabPlan) -> [[f64; 4]; 3] {
    let (_, e2, _) = slice_axes(p.tilt_deg);
    let d = p.pixel_mm;
    let t = p.table_step_mm();
    [
        [d, 0.0, 0.0, plan.x_lo],
        [0.0, d * e2[1], 0.0, plan.y_lo * e2[1]],
        [0.0, d * e2[2], t, plan.z0 + plan.y_lo * e2[2]],
    ]
}

/// Detector blur: Gaussian weights at channel offsets `-r..=r` (not normalised).
pub fn blur_weights(sigma: f64) -> Vec<f64> {
    if sigma <= 0.0 {
        return vec![1.0];
    }
    let r = (3.0 * sigma).ceil() as isize;
    (-r..=r)
        .map(|k| (-(k * k) as f64 / (2.0 * sigma * sigma)).exp())
        .collect()
}

fn blur(row: &mut [f64], sigma: f64) {
    if sigma <= 0.0 {
        return;
    }
    let w = blur_weights(sigma);
    let r = (w.len() / 2) as isize;
    let src = row.to_vec();
    let n = src.len() as isize;
    for (i, out) in row.iter_mut().enumerate() {
        let (mut s, mut ws) = (0.0, 0.0);
        for (k, wk) in (-r..=r).zip(w.iter()) {
            let j = i as isize + k;
            if (0..n).contains(&j) {
                s += wk * src[j as usize];
                ws += wk;
            }
        }
        *out = s / ws;
    }
}

/// Detector, focal-spot and skirt blur of one projection (`Protocol::skirt_weight`).
fn blur_psf(row: &mut [f64], p: &Protocol) {
    let w = p.skirt_weight.clamp(0.0, 1.0);
    if w <= 0.0 || p.skirt_sigma_mm <= 0.0 {
        blur(row, p.blur_channels());
        return;
    }
    let mut wide = row.to_vec();
    blur(&mut wide, p.skirt_sigma_mm / p.iso_channel_mm());
    blur(row, p.blur_channels());
    for (r, s) in row.iter_mut().zip(&wide) {
        *r = (1.0 - w) * *r + w * s;
    }
}

struct Rig<'a> {
    phantom: &'a Phantom,
    phys: &'a Physics,
    p: &'a Protocol,
    n_ch: usize,
    alpha: f64,
    dist: f64,
    centre: f64,
    e1: V3,
    e2: V3,
    a_n: usize,
    detail_margin: f64,
    need_background: bool,
}

struct Rays {
    inten: Vec<f64>,
    background: Vec<f64>,
    metal: Vec<bool>,
}

impl Rays {
    fn new(n: usize) -> Self {
        Self {
            inten: vec![0.0; n],
            background: vec![0.0; n],
            metal: vec![false; n],
        }
    }
}

impl Rig<'_> {
    fn gamma(&self, c: f64) -> f64 {
        (c - self.centre) * self.alpha
    }

    fn source(&self, o: V3, sb: f64, cb: f64) -> V3 {
        let (e1, e2, dist) = (self.e1, self.e2, self.dist);
        [
            o[0] + dist * (cb * e1[0] + sb * e2[0]),
            o[1] + dist * (cb * e1[1] + sb * e2[1]),
            o[2] + dist * (cb * e1[2] + sb * e2[2]),
        ]
    }

    /// Unit directions of the channel centres and of the aperture samples of one view.
    fn view_dirs(&self, sb: f64, cb: f64) -> (Vec<V3>, Vec<V3>) {
        let (e1, e2) = (self.e1, self.e2);
        let dir = |g: f64| {
            let (sg, cg) = g.sin_cos();
            let (dc, ds) = (-(cb * cg - sb * sg), -(sb * cg + cb * sg));
            [
                dc * e1[0] + ds * e2[0],
                dc * e1[1] + ds * e2[1],
                dc * e1[2] + ds * e2[2],
            ]
        };
        let a_n = self.a_n;
        let centre_dirs: Vec<V3> = (0..self.n_ch).map(|c| dir(self.gamma(c as f64))).collect();
        let sub_dirs: Vec<V3> = if a_n > 1 {
            (0..self.n_ch * a_n)
                .map(|i| {
                    dir(self.gamma((i / a_n) as f64 + ((i % a_n) as f64 + 0.5) / a_n as f64 - 0.5))
                })
                .collect()
        } else {
            Vec::new()
        };
        (centre_dirs, sub_dirs)
    }

    /// Adds the transmitted intensity of every channel from source `src`, weighted by `w`.
    fn accumulate(&self, src: V3, centre_dirs: &[V3], sub_dirs: &[V3], w: f64, rays: &mut Rays) {
        let (phantom, phys, a_n) = (self.phantom, self.phys, self.a_n);
        for (c, ((out, bg), hit)) in rays
            .inten
            .iter_mut()
            .zip(rays.background.iter_mut())
            .zip(rays.metal.iter_mut())
            .enumerate()
        {
            let (paths, detailed) = phantom.trace(src, centre_dirs[c], self.detail_margin);
            *hit |= paths.ptir > 0.0;
            let t = if a_n > 1 && detailed {
                sub_dirs[c * a_n..(c + 1) * a_n]
                    .iter()
                    .map(|d| {
                        let sub = phantom.paths(src, *d);
                        *hit |= sub.ptir > 0.0;
                        phys.transmission(&sub)
                    })
                    .sum::<f64>()
                    / a_n as f64
            } else {
                phys.transmission(&paths)
            };
            if self.need_background {
                *bg += w * if paths.ptir == 0.0 && !(a_n > 1 && detailed) {
                    t
                } else {
                    phys.transmission(&Paths { ptir: 0.0, ..paths })
                };
            }
            *out += w * t;
        }
    }

    /// Scatter, Poisson counts, logarithm, water precorrection and metal cap of one projection,
    /// then the detector blur and the fan-beam weight `D cos γ`.
    fn lines(&self, rays: &Rays, i0: Option<f64>, rng: &mut ChaCha8) -> Vec<f64> {
        let (p, phys) = (self.p, self.phys);
        let mut lines: Vec<f64> = rays
            .inten
            .iter()
            .zip(&rays.background)
            .zip(&rays.metal)
            .map(|((&i, &b), &hit)| {
                let i = (i + p.scatter_residual * b) / (1.0 + p.scatter_residual);
                let line = match i0 {
                    Some(i0) => -(rng.poisson(i0 * i).max(p.count_floor) / i0).ln(),
                    None => -i.max(1e-300).ln(),
                };
                let line = phys.water_precorrect(line);
                let cap = p.metal_excess_cap;
                if cap > 0.0 && hit {
                    let base = phys.water_precorrect(-b.max(1e-300).ln());
                    let excess = line - base;
                    if excess > 0.0 {
                        return base + cap * (excess / cap).tanh();
                    }
                }
                line
            })
            .collect();
        blur_psf(&mut lines, p);
        for (c, l) in lines.iter_mut().enumerate() {
            *l *= self.dist * self.gamma(c as f64).cos();
        }
        lines
    }

    fn backproject(
        &self,
        q: &[Vec<f64>],
        views: &[(f64, f64)],
        plan: &SlabPlan,
        slice: &mut [f32],
    ) {
        let (p, dist, alpha, centre, n_ch) =
            (self.p, self.dist, self.alpha, self.centre, self.n_ch);
        let dbeta = std::f64::consts::TAU / p.views as f64;
        let mu_ref = self.phys.mu_ref;
        slice
            .par_chunks_mut(plan.nx)
            .enumerate()
            .for_each(|(k, line)| {
                let y = plan.y_lo + k as f64 * p.pixel_mm;
                for (i, out) in line.iter_mut().enumerate() {
                    let x = plan.x_lo + i as f64 * p.pixel_mm;
                    let mut f = 0.0;
                    for (qv, &(sb, cb)) in q.iter().zip(views.iter()) {
                        let vx = x - dist * cb;
                        let vy = y - dist * sb;
                        let l2 = vx * vx + vy * vy;
                        let g = (-cb * vy + sb * vx).atan2(-cb * vx - sb * vy);
                        let idx = g / alpha + centre;
                        if idx < 0.0 || idx >= (n_ch - 1) as f64 {
                            continue;
                        }
                        let i0 = idx as usize;
                        let fr = idx - i0 as f64;
                        f += ((1.0 - fr) * qv[i0] + fr * qv[i0 + 1]) / l2;
                    }
                    *out = (1000.0 * (f * dbeta - mu_ref) / mu_ref) as f32;
                }
            });
    }
}

/// Simulates the scan of `phantom` and reconstructs the slab in Hounsfield units: axial
/// (one fan-beam rotation per slice) by default, helical when `Protocol::helical` is set.
pub fn scan(phantom: &Phantom, p: &Protocol, plan: &SlabPlan, seed: u64) -> Result<HuVolume> {
    let phys = Physics::shared()?;
    let n_ch = p.channels;
    let alpha = p.fan_angle_step();
    let filter = FanFilter::new(n_ch, alpha, p.kernel).ok_or_else(|| SimError::InvalidCase {
        case: format!("seed {seed}"),
        why: "filter size".into(),
    })?;
    let (e1, e2, nrm) = slice_axes(p.tilt_deg);
    let rig = Rig {
        phantom,
        phys,
        p,
        n_ch,
        alpha,
        dist: p.source_isocentre_mm,
        centre: 0.5 * (n_ch as f64 - 1.0) - p.channel_offset,
        e1,
        e2,
        a_n: p.aperture_samples.max(1),
        detail_margin: 2.0 * p.iso_channel_mm(),
        need_background: p.scatter_residual > 0.0 || p.metal_excess_cap > 0.0,
    };
    let views: Vec<(f64, f64)> = (0..p.views)
        .map(|v| (std::f64::consts::TAU * v as f64 / p.views as f64).sin_cos())
        .collect();
    let hu = match &p.helical {
        Some(h) => scan_helical(&rig, h, plan, seed, &filter, &views)?,
        None => scan_axial(&rig, nrm, plan, seed, &filter, &views),
    };
    Ok(HuVolume {
        nx: plan.nx,
        ny: plan.ny,
        nz: plan.slices,
        hu,
        affine: affine(p, plan),
    })
}

fn scan_axial(
    rig: &Rig,
    nrm: V3,
    plan: &SlabPlan,
    seed: u64,
    filter: &FanFilter,
    views: &[(f64, f64)],
) -> Vec<f32> {
    let p = rig.p;
    let profile = p.sub_slice_profile();
    let mut hu = vec![0f32; plan.nx * plan.ny * plan.slices];
    for j in 0..plan.slices {
        let oz = plan.z0 + j as f64 * p.table_step_mm();
        let q: Vec<Vec<f64>> = views
            .par_iter()
            .enumerate()
            .map(|(v, &(sb, cb))| {
                let (centre_dirs, sub_dirs) = rig.view_dirs(sb, cb);
                let mut rays = Rays::new(rig.n_ch);
                for &(off, w) in &profile {
                    let o = [nrm[0] * off, nrm[1] * off, oz + nrm[2] * off];
                    rig.accumulate(rig.source(o, sb, cb), &centre_dirs, &sub_dirs, w, &mut rays);
                }
                let mut rng = ChaCha8::new(seed, 1 + (j * p.views + v) as u64);
                filter.apply(&rig.lines(&rays, p.i0, &mut rng))
            })
            .collect();
        let slice = &mut hu[j * plan.nx * plan.ny..(j + 1) * plan.nx * plan.ny];
        rig.backproject(&q, views, plan, slice);
    }
    hu
}

const HELIX_STREAM: u64 = 1 << 40;
const HELIX_PHASE_STREAM: u64 = (1 << 40) - 1;
/// Upper bound on the stored helical projections (bytes).
pub const MAX_HELIX_BYTES: usize = 3 << 30;

/// The measured helical rows: global view `g` (source angle `2π g / views`, table position
/// `z_ref + g · feed / views`) holds the rows `lo..hi` whose centres lie in the band of z
/// the reconstruction needs.
struct Helix<'a> {
    h: &'a Helical,
    n_ch: usize,
    views: usize,
    z_ref: f64,
    dz_view: f64,
    g_lo: i64,
    index: Vec<(usize, usize, usize)>,
    data: Vec<f32>,
    centre: f64,
    /// How far beyond the nearest row a bracketing sample may lie (mm).
    reach: f64,
    /// Fractional view shift of the complementary ray per channel (180LI).
    comp_shift: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Sample {
    z: f64,
    g: i64,
    frac: f64,
    r: usize,
    comp: bool,
}

impl Helix<'_> {
    fn rows(&self, g: i64) -> Option<(usize, usize, usize)> {
        let i = g.checked_sub(self.g_lo)?;
        usize::try_from(i)
            .ok()
            .and_then(|i| self.index.get(i).copied())
    }

    fn row(&self, g: i64, r: usize) -> Option<&[f32]> {
        let (lo, hi, off) = self.rows(g)?;
        if r < lo || r >= hi {
            return None;
        }
        let s = (off + r - lo) * self.n_ch;
        self.data.get(s..s + self.n_ch)
    }

    /// Rows available at fractional view `g + frac` (both neighbours when `frac > 0`).
    fn available(&self, g: i64, frac: f64) -> Option<(usize, usize)> {
        let (lo, hi, _) = self.rows(g)?;
        if frac > 0.0 {
            let (lo2, hi2, _) = self.rows(g + 1)?;
            Some((lo.max(lo2), hi.min(hi2)))
        } else {
            Some((lo, hi))
        }
    }

    /// Nearest measured samples below and above `t` among the rays at fractional view
    /// `gf + m · views` (all rotations m).
    fn bracket(&self, gf: f64, t: f64, comp: bool) -> (Option<Sample>, Option<Sample>) {
        let h = self.h;
        let w = h.row_mm;
        let feed = h.feed_mm();
        let off0 = h.offset(0.0);
        let span = h.rows as f64 * w;
        let base = self.z_ref + gf * self.dz_view;
        let m_lo = ((t - base - off0 - span - self.reach) / feed).floor() as i64;
        let m_hi = ((t - base - off0 + self.reach) / feed).ceil() as i64;
        let (mut below, mut above): (Option<Sample>, Option<Sample>) = (None, None);
        for m in m_lo..=m_hi {
            let gm = gf + (m * self.views as i64) as f64;
            let g = gm.floor();
            let frac = gm - g;
            let g = g as i64;
            let Some((lo, hi)) = self.available(g, frac) else {
                continue;
            };
            if hi <= lo {
                continue;
            }
            let zs = self.z_ref + gm * self.dz_view;
            let rf = (t - zs - off0) / w;
            let fl = rf.floor();
            if fl >= lo as f64 {
                let r = (fl as usize).min(hi - 1);
                let z = zs + h.offset(r as f64);
                if below.is_none_or(|b| z > b.z) {
                    below = Some(Sample {
                        z,
                        g,
                        frac,
                        r,
                        comp,
                    });
                }
            }
            let ce = rf.ceil();
            if ce <= (hi - 1) as f64 {
                let r = (ce.max(lo as f64)) as usize;
                let z = zs + h.offset(r as f64);
                if above.is_none_or(|a| z < a.z) {
                    above = Some(Sample {
                        z,
                        g,
                        frac,
                        r,
                        comp,
                    });
                }
            }
        }
        (below, above)
    }

    /// Value of a sample at the (possibly fractional) channel `c`.
    fn value(&self, s: Sample, c: f64) -> Option<f64> {
        let at = |g: i64| -> Option<f64> {
            let row = self.row(g, s.r)?;
            let c = c.clamp(0.0, (self.n_ch - 1) as f64);
            let c0 = c.floor() as usize;
            let fc = c - c0 as f64;
            let c1 = (c0 + 1).min(self.n_ch - 1);
            Some((1.0 - fc) * f64::from(row[c0]) + fc * f64::from(row[c1]))
        };
        if s.frac > 0.0 {
            Some((1.0 - s.frac) * at(s.g)? + s.frac * at(s.g + 1)?)
        } else {
            at(s.g)
        }
    }

    fn mix(&self, b: Option<Sample>, a: Option<Sample>, t: f64) -> Option<[(Sample, f64); 2]> {
        match (b, a) {
            (Some(b), Some(a)) => {
                let lam = if a.z > b.z {
                    (t - b.z) / (a.z - b.z)
                } else {
                    0.0
                };
                Some([(b, 1.0 - lam), (a, lam)])
            }
            (Some(s), None) | (None, Some(s)) => {
                ((s.z - t).abs() <= self.reach).then_some([(s, 1.0), (s, 0.0)])
            }
            (None, None) => None,
        }
    }

    fn closer(x: Option<Sample>, y: Option<Sample>, below: bool) -> Option<Sample> {
        match (x, y) {
            (Some(x), Some(y)) => Some(if (x.z > y.z) == below { x } else { y }),
            (x, None) => x,
            (None, y) => y,
        }
    }

    /// Interpolated projection of view angle `v` at the targets `(z, weight)`.
    fn projection(&self, v: usize, targets: &[(f64, f64)]) -> Option<Vec<f64>> {
        let mut row = vec![0.0; self.n_ch];
        for &(t, wt) in targets {
            let (db, da) = self.bracket(v as f64, t, false);
            match self.h.interpolation {
                HelicalInterpolation::Li360 => {
                    let pair = self.mix(db, da, t)?;
                    for (s, lam) in pair {
                        if lam == 0.0 {
                            continue;
                        }
                        let data = self.row(s.g, s.r)?;
                        for (out, d) in row.iter_mut().zip(data) {
                            *out += wt * lam * f64::from(*d);
                        }
                    }
                }
                HelicalInterpolation::Li180 => {
                    for (c, out) in row.iter_mut().enumerate() {
                        let (cb, ca) = self.bracket(v as f64 + self.comp_shift[c], t, true);
                        let b = Self::closer(db, cb, true);
                        let a = Self::closer(da, ca, false);
                        let pair = self.mix(b, a, t)?;
                        for (s, lam) in pair {
                            if lam == 0.0 {
                                continue;
                            }
                            let ch = if s.comp {
                                2.0 * self.centre - c as f64
                            } else {
                                c as f64
                            };
                            *out += wt * lam * self.value(s, ch)?;
                        }
                    }
                }
            }
        }
        Some(row)
    }
}

fn scan_helical(
    rig: &Rig,
    h: &Helical,
    plan: &SlabPlan,
    seed: u64,
    filter: &FanFilter,
    views: &[(f64, f64)],
) -> Result<Vec<f32>> {
    let p = rig.p;
    let (nv, n_ch) = (p.views, rig.n_ch);
    let feed = h.feed_mm();
    let dz_view = feed / nv as f64;
    let fan_half = 0.5 * n_ch as f64 * rig.alpha;
    let ext = h.band_margin_mm(fan_half);
    let z_last = plan.z0 + plan.slices.saturating_sub(1) as f64 * p.spacing_mm;
    let band = (plan.z0 - ext, z_last + ext);
    let z_ref = plan.z0 + feed * ChaCha8::new(seed, HELIX_PHASE_STREAM).uniform();
    let (off0, off_last) = (h.offset(0.0), h.offset(h.rows as f64 - 1.0));
    let g_lo = ((band.0 - off_last - z_ref) / dz_view).floor() as i64;
    let g_hi = ((band.1 - off0 - z_ref) / dz_view).ceil() as i64;
    let mut index = Vec::new();
    let mut total = 0usize;
    for g in g_lo..=g_hi {
        let zs = z_ref + g as f64 * dz_view;
        let lo = ((band.0 - zs - off0) / h.row_mm)
            .ceil()
            .clamp(0.0, h.rows as f64) as usize;
        let hi =
            (((band.1 - zs - off0) / h.row_mm).floor() + 1.0).clamp(0.0, h.rows as f64) as usize;
        let hi = hi.max(lo);
        index.push((lo, hi, total));
        total += hi - lo;
    }
    if total.saturating_mul(n_ch).saturating_mul(4) > MAX_HELIX_BYTES {
        return Err(SimError::InvalidCase {
            case: format!("seed {seed}"),
            why: format!(
                "helical projections need {total} rows of {n_ch} channels, above the memory limit"
            ),
        });
    }
    let mut data = vec![0f32; total * n_ch];
    let mut chunks: Vec<&mut [f32]> = Vec::with_capacity(index.len());
    let mut rest: &mut [f32] = &mut data;
    for &(lo, hi, _) in &index {
        let (a, b) = std::mem::take(&mut rest).split_at_mut((hi - lo) * n_ch);
        chunks.push(a);
        rest = b;
    }
    let profile = trapezoid_profile(h.row_mm, p.profile_plateau, p.profile_base, h.sub_rows);
    let i0 = p.i0.map(|i| i * h.row_mm / p.slice_thickness_mm);
    chunks
        .into_par_iter()
        .zip(index.par_iter())
        .enumerate()
        .for_each(|(i, (chunk, &(lo, hi, _)))| {
            let g = g_lo + i as i64;
            let (sb, cb) = views[g.rem_euclid(nv as i64) as usize];
            let zs = z_ref + g as f64 * dz_view;
            let (centre_dirs, sub_dirs) = rig.view_dirs(sb, cb);
            for r in lo..hi {
                let mut rays = Rays::new(n_ch);
                for &(d, w) in &profile {
                    let off = h.offset(r as f64) + d;
                    if h.cone {
                        let slope = off / rig.dist;
                        let tilt = |v: &V3| unit([v[0], v[1], v[2] + slope]);
                        let cd: Vec<V3> = centre_dirs.iter().map(tilt).collect();
                        let sd: Vec<V3> = sub_dirs.iter().map(tilt).collect();
                        rig.accumulate(rig.source([0.0, 0.0, zs], sb, cb), &cd, &sd, w, &mut rays);
                    } else {
                        let src = rig.source([0.0, 0.0, zs + off], sb, cb);
                        rig.accumulate(src, &centre_dirs, &sub_dirs, w, &mut rays);
                    }
                }
                let stream = HELIX_STREAM + (i * h.rows + r) as u64;
                let mut rng = ChaCha8::new(seed, stream);
                let lines = rig.lines(&rays, i0, &mut rng);
                let s = (r - lo) * n_ch;
                for (o, l) in chunk[s..s + n_ch].iter_mut().zip(&lines) {
                    *o = *l as f32;
                }
            }
        });
    let dbeta = std::f64::consts::TAU / nv as f64;
    let helix = Helix {
        h,
        n_ch,
        views: nv,
        z_ref,
        dz_view,
        g_lo,
        index,
        data,
        centre: rig.centre,
        reach: h.max_gap_mm(fan_half) + h.row_mm,
        comp_shift: (0..n_ch)
            .map(|c| 0.5 * nv as f64 + 2.0 * rig.gamma(c as f64) / dbeta)
            .collect(),
    };
    let zf = h.z_filter_mm.max(0.0);
    let n_zf = if zf > 0.0 {
        ((zf / (0.25 * h.row_mm)).ceil() as usize).max(1)
    } else {
        1
    };
    let mut hu = vec![0f32; plan.nx * plan.ny * plan.slices];
    for k in 0..plan.slices {
        let zk = plan.z0 + k as f64 * p.spacing_mm;
        let targets: Vec<(f64, f64)> = (0..n_zf)
            .map(|j| {
                (
                    zk - 0.5 * zf + (j as f64 + 0.5) * zf / n_zf as f64,
                    1.0 / n_zf as f64,
                )
            })
            .collect();
        let q: Option<Vec<Vec<f64>>> = (0..nv)
            .into_par_iter()
            .map(|v| helix.projection(v, &targets).map(|row| filter.apply(&row)))
            .collect();
        let q = q.ok_or_else(|| SimError::InvalidCase {
            case: format!("seed {seed}"),
            why: format!("helical data do not cover slice {k}"),
        })?;
        let slice = &mut hu[k * plan.nx * plan.ny..(k + 1) * plan.nx * plan.ny];
        rig.backproject(&q, views, plan, slice);
    }
    Ok(hu)
}

/// Top of the stored scale (HU).
pub fn scale_max(extended: bool) -> f64 {
    if extended {
        32767.0
    } else {
        3071.0
    }
}

/// Clamps and rounds to the stored integer scale.
pub fn to_int16(v: &HuVolume, extended: bool) -> Vec<i16> {
    let hi = scale_max(extended);
    v.hu.iter()
        .map(|&h| f64::from(h).round().clamp(-1024.0, hi) as i16)
        .collect()
}

/// Clamps to the stored scale and then blurs (`Protocol::post_clip_sigma_xy_mm`,
/// `post_clip_sigma_z_mm`); without a blur the volume is left as it is.
pub fn clip_then_blur(v: &mut HuVolume, p: &Protocol) {
    let sx = p.post_clip_sigma_xy_mm / p.pixel_mm;
    let sz = p.post_clip_sigma_z_mm / p.spacing_mm;
    if sx <= 0.0 && sz <= 0.0 {
        return;
    }
    let hi = scale_max(p.extended_hu) as f32;
    for h in v.hu.iter_mut() {
        *h = h.clamp(-1024.0, hi);
    }
    let (nx, ny, nz) = (v.nx, v.ny, v.nz);
    let mut line = Vec::new();
    let mut pass = |hu: &mut [f32], n: usize, stride: usize, starts: Vec<usize>, sigma: f64| {
        if sigma <= 0.0 || n < 2 {
            return;
        }
        for s in starts {
            line.clear();
            line.extend((0..n).map(|k| f64::from(hu[s + k * stride])));
            blur(&mut line, sigma);
            for (k, val) in line.iter().enumerate() {
                hu[s + k * stride] = *val as f32;
            }
        }
    };
    let rows: Vec<usize> = (0..ny * nz).map(|r| r * nx).collect();
    pass(&mut v.hu, nx, 1, rows, sx);
    let cols: Vec<usize> = (0..nz)
        .flat_map(|k| (0..nx).map(move |i| k * nx * ny + i))
        .collect();
    pass(&mut v.hu, ny, nx, cols, sx);
    let pillars: Vec<usize> = (0..nx * ny).collect();
    pass(&mut v.hu, nz, nx * ny, pillars, sz);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_then_blur_clamps_before_it_spreads() {
        let n = 15;
        let mut v = HuVolume {
            nx: n,
            ny: n,
            nz: n,
            hu: vec![0.0; n * n * n],
            affine: [[0.0; 4]; 3],
        };
        let c = (7 * n + 7) * n + 7;
        v.hu[c] = 20000.0;
        let p = Protocol::default();
        clip_then_blur(&mut v, &p);
        let total: f64 = v.hu.iter().map(|h| f64::from(*h)).sum();
        assert!((total - 3071.0).abs() < 1.0, "{total}");
        assert!(v.hu[c] < 3071.0 && v.hu[c] > 0.0);
        assert!((v.get(6, 7, 7) - v.get(8, 7, 7)).abs() < 1e-3);
        assert!(
            (v.get(7, 6, 7) - v.get(7, 7, 6)).abs() > 1.0,
            "z blur differs"
        );
        let mut off = HuVolume {
            hu: vec![5000.0; n * n * n],
            ..v
        };
        clip_then_blur(
            &mut off,
            &Protocol {
                post_clip_sigma_xy_mm: 0.0,
                post_clip_sigma_z_mm: 0.0,
                ..p
            },
        );
        assert!(off.hu.iter().all(|h| *h == 5000.0), "no blur, no clamp");
    }

    #[test]
    fn sub_slice_profile_has_the_requested_fwhm() {
        let p = Protocol {
            slice_thickness_mm: 2.0,
            sub_slices: 401,
            ..Protocol::default()
        };
        let prof = p.sub_slice_profile();
        let peak = prof.iter().map(|x| x.1).fold(0.0, f64::max);
        let above: Vec<f64> = prof
            .iter()
            .filter(|x| x.1 >= 0.5 * peak)
            .map(|x| x.0)
            .collect();
        let width = above[above.len() - 1] - above[0];
        assert!((width - p.profile_fwhm_mm()).abs() < 0.02, "{width}");
        assert!((p.profile_fwhm_mm() - 2.0 * p.profile_fwhm_factor).abs() < 1e-12);
        let s: f64 = Protocol::default()
            .sub_slice_profile()
            .iter()
            .map(|x| x.1)
            .sum();
        assert!((s - 1.0).abs() < 1e-12);
    }

    #[test]
    fn affine_of_a_tilted_slab_is_sheared() {
        let p = Protocol {
            tilt_deg: 15.0,
            ..Protocol::default()
        };
        let plan = SlabPlan {
            z0: -10.0,
            slices: 3,
            x_lo: -5.0,
            y_lo: -6.0,
            nx: 10,
            ny: 10,
        };
        let a = affine(&p, &plan);
        let t = 15f64.to_radians();
        assert!((a[2][1] - 0.45 * t.sin()).abs() < 1e-12);
        assert!((a[2][2] - 1.0 / t.cos()).abs() < 1e-12);
        assert!((a[1][3] + 6.0 * t.cos()).abs() < 1e-12);
    }
}

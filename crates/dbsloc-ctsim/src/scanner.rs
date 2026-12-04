// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{Result, SimError};
use crate::phantom::Phantom;
use crate::physics::{Paths, Physics};
use crate::recon::{FanFilter, Kernel};
use crate::rng::ChaCha8;
use crate::vec3::V3;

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
        let t = self.profile_fwhm_mm();
        let a = 0.5 * self.profile_plateau * t;
        let b = 0.5 * self.profile_base * t;
        let k = self.sub_slices.max(1);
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
        Ok(())
    }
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

/// Simulates the scan of `phantom` and reconstructs the slab in Hounsfield units.
pub fn scan(phantom: &Phantom, p: &Protocol, plan: &SlabPlan, seed: u64) -> Result<HuVolume> {
    let phys = Physics::shared()?;
    let n_ch = p.channels;
    let alpha = p.fan_angle_step();
    let dist = p.source_isocentre_mm;
    let centre = 0.5 * (n_ch as f64 - 1.0) - p.channel_offset;
    let gamma = |c: f64| (c - centre) * alpha;
    let filter = FanFilter::new(n_ch, alpha, p.kernel).ok_or_else(|| SimError::InvalidCase {
        case: format!("seed {seed}"),
        why: "filter size".into(),
    })?;
    let (e1, e2, nrm) = slice_axes(p.tilt_deg);
    let profile = p.sub_slice_profile();
    let a_n = p.aperture_samples.max(1);
    let views: Vec<(f64, f64)> = (0..p.views)
        .map(|v| (std::f64::consts::TAU * v as f64 / p.views as f64).sin_cos())
        .collect();
    let mut hu = vec![0f32; plan.nx * plan.ny * plan.slices];
    let detail_margin = 2.0 * p.iso_channel_mm();
    for j in 0..plan.slices {
        let oz = plan.z0 + j as f64 * p.table_step_mm();
        let q: Vec<Vec<f64>> = views
            .par_iter()
            .enumerate()
            .map(|(v, &(sb, cb))| {
                let dir = |g: f64| {
                    let (sg, cg) = g.sin_cos();
                    let (dc, ds) = (-(cb * cg - sb * sg), -(sb * cg + cb * sg));
                    [
                        dc * e1[0] + ds * e2[0],
                        dc * e1[1] + ds * e2[1],
                        dc * e1[2] + ds * e2[2],
                    ]
                };
                let centre_dirs: Vec<V3> = (0..n_ch).map(|c| dir(gamma(c as f64))).collect();
                let sub_dirs: Vec<V3> = if a_n > 1 {
                    (0..n_ch * a_n)
                        .map(|i| {
                            dir(gamma(
                                (i / a_n) as f64 + ((i % a_n) as f64 + 0.5) / a_n as f64 - 0.5,
                            ))
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let mut inten = vec![0.0; n_ch];
                let mut background = vec![0.0; n_ch];
                let mut metal = vec![false; n_ch];
                let need_background = p.scatter_residual > 0.0 || p.metal_excess_cap > 0.0;
                for &(off, w) in &profile {
                    let o = [nrm[0] * off, nrm[1] * off, oz + nrm[2] * off];
                    let src = [
                        o[0] + dist * (cb * e1[0] + sb * e2[0]),
                        o[1] + dist * (cb * e1[1] + sb * e2[1]),
                        o[2] + dist * (cb * e1[2] + sb * e2[2]),
                    ];
                    for (c, ((out, bg), hit)) in inten
                        .iter_mut()
                        .zip(background.iter_mut())
                        .zip(metal.iter_mut())
                        .enumerate()
                    {
                        let (paths, detailed) = phantom.trace(src, centre_dirs[c], detail_margin);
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
                        if need_background {
                            *bg += w * if paths.ptir == 0.0 && !(a_n > 1 && detailed) {
                                t
                            } else {
                                phys.transmission(&Paths { ptir: 0.0, ..paths })
                            };
                        }
                        *out += w * t;
                    }
                }
                let mut rng = ChaCha8::new(seed, 1 + (j * p.views + v) as u64);
                let mut lines: Vec<f64> = inten
                    .iter()
                    .zip(&background)
                    .zip(&metal)
                    .map(|((&i, &b), &hit)| {
                        let i = (i + p.scatter_residual * b) / (1.0 + p.scatter_residual);
                        let line = match p.i0 {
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
                    *l *= dist * gamma(c as f64).cos();
                }
                filter.apply(&lines)
            })
            .collect();
        let dbeta = std::f64::consts::TAU / p.views as f64;
        let mu_ref = phys.mu_ref;
        let slice = &mut hu[j * plan.nx * plan.ny..(j + 1) * plan.nx * plan.ny];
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
    Ok(HuVolume {
        nx: plan.nx,
        ny: plan.ny,
        nz: plan.slices,
        hu,
        affine: affine(p, plan),
    })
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

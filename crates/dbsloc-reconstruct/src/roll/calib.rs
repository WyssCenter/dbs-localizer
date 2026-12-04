// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::f64::consts::PI;

use rayon::prelude::*;

use super::geom::{Ct, LeadFrame};
use super::model::{arc_width, LeadModel};
use super::nnls::solve_nonneg;
use crate::electrode_catalog::{MetalMaterial, MetalPart};
use crate::math::{add3, scale3};

pub const NEAR_INNER_MARGIN_MM: f64 = 0.6;
pub const BAND_SPLIT_MM: f64 = 2.5;
pub const FAR_OUTER_MM: f64 = 6.0;
pub const BAND_STEP_MM: f64 = 0.25;
pub const SHIFT_RANGE_MM: f64 = 1.5;
pub const SHIFT_STEP_MM: f64 = 0.05;
pub const SIGMA_A_MIN_MM: f64 = 0.15;
pub const SIGMA_A_MAX_MM: f64 = 1.5;
pub const SIGMA_A_STEP_MM: f64 = 0.05;
pub const SIGMA_XY_MIN_MM: f64 = 0.15;
pub const SIGMA_XY_MAX_MM: f64 = 1.5;
pub const SIGMA_XY_STEP_MM: f64 = 0.025;
pub const SIGMA_XY_PIXEL_FACTOR: f64 = 0.85;
pub const SIGMA_N_FLOOR_MM: f64 = 0.15;
pub const FOREIGN_HU: f64 = 2000.0;
pub const FOREIGN_INNER_MARGIN_MM: f64 = 3.0;
pub const FOREIGN_OUTER_MM: f64 = 40.0;
pub const K2_CENSOR_TOLERANCE: f64 = 0.002;
pub const K2_DEFAULT_SIGMA_SHIFT_MM: f64 = 0.5;

const PROFILE_STEP_MM: f64 = 0.1;
const PROFILE_MARGIN_MM: f64 = 2.0;
const PROFILE_ANGLES: usize = 36;
const Z_STEP_MM: f64 = 0.05;
const Z_PAD_MM: f64 = 8.0;
const RADIAL_STEP_MM: f64 = 0.05;
const RADIAL_COUNT: usize = 81;
const RADIAL_ANGLES: usize = 180;
const CENSOR_ROUNDS: usize = 4;

pub struct Bands {
    pub near: Vec<f64>,
    pub far: Vec<f64>,
}

pub fn bands(r_out: f64) -> Bands {
    let mut near = Vec::new();
    let mut r = r_out + NEAR_INNER_MARGIN_MM;
    while r < BAND_SPLIT_MM - 1e-9 {
        near.push(r);
        r += BAND_STEP_MM;
    }
    let n_far = ((FAR_OUTER_MM - BAND_SPLIT_MM) / BAND_STEP_MM).round() as usize;
    let far = (0..=n_far)
        .map(|i| BAND_SPLIT_MM + i as f64 * BAND_STEP_MM)
        .collect();
    Bands { near, far }
}

pub fn annulus_blur(r_in: f64, r_out: f64, sigma: f64, rho: f64) -> f64 {
    const NR: usize = 24;
    const NPHI: usize = 96;
    let dr = (r_out - r_in) / NR as f64;
    let dphi = 2.0 * PI / NPHI as f64;
    let inv = 1.0 / (2.0 * sigma * sigma);
    let mut total = 0.0;
    for ir in 0..NR {
        let r = r_in + (ir as f64 + 0.5) * dr;
        let mut ring = 0.0;
        for ip in 0..NPHI {
            let phi = (ip as f64 + 0.5) * dphi;
            ring += (-(rho * rho + r * r - 2.0 * rho * r * phi.cos()) * inv).exp();
        }
        total += ring * r;
    }
    total * dr * dphi * inv / PI
}

fn censored_fit(
    cols: &[&[f64]],
    y: &[f64],
    censored: &[bool],
    nonneg: &[bool],
) -> Option<(Vec<f64>, f64, usize)> {
    let n = y.len();
    let m = cols.len();
    let mut active: Vec<bool> = censored.iter().map(|c| !c).collect();
    let mut out = None;
    for _ in 0..CENSOR_ROUNDS {
        let count = active.iter().filter(|a| **a).count();
        if count <= m {
            return out;
        }
        let mut gram = vec![vec![0.0; m]; m];
        let mut rhs = vec![0.0; m];
        let mut yy = 0.0;
        for i in (0..n).filter(|&i| active[i]) {
            yy += y[i] * y[i];
            for a in 0..m {
                rhs[a] += cols[a][i] * y[i];
                for b in 0..m {
                    gram[a][b] += cols[a][i] * cols[b][i];
                }
            }
        }
        let (x, value) = solve_nonneg(&gram, &rhs, nonneg);
        out = Some((x.clone(), (yy + value).max(0.0), count));
        let mut changed = false;
        for i in 0..n {
            if censored[i] {
                let pred: f64 = (0..m).map(|a| x[a] * cols[a][i]).sum();
                let want = pred < y[i];
                if want != active[i] {
                    active[i] = want;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    out
}

#[derive(Clone, Debug)]
pub struct AxialFit {
    pub shift_mm: f64,
    pub sigma_shift_mm: f64,
    pub sigma_a_mm: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub limited: bool,
    pub censored_fraction: f64,
    pub samples: usize,
    pub radii_mm: Vec<f64>,
}

impl AxialFit {
    pub fn fallback(sigma_a_mm: f64, hu_max: f64) -> AxialFit {
        AxialFit {
            shift_mm: 0.0,
            sigma_shift_mm: K2_DEFAULT_SIGMA_SHIFT_MM,
            sigma_a_mm,
            b: 0.0,
            c: hu_max,
            d: 0.0,
            limited: true,
            censored_fraction: 0.0,
            samples: 0,
            radii_mm: Vec::new(),
        }
    }
}

struct AxialBasis {
    z0: f64,
    ptir: Vec<f64>,
    conductor: Vec<f64>,
}

fn band_response(part: &MetalPart, sigma_xy: f64, radii: &[f64]) -> f64 {
    radii
        .iter()
        .map(|&rho| annulus_blur(part.r_in_mm, part.r_out_mm, sigma_xy, rho))
        .sum::<f64>()
        / radii.len().max(1) as f64
}

fn axial_basis(lm: &LeadModel<'_>, sigma_xy: f64, radii: &[f64], z_hi: f64) -> AxialBasis {
    let z0 = -Z_PAD_MM;
    let n = ((z_hi + Z_PAD_MM - z0) / Z_STEP_MM).ceil() as usize + 1;
    let mut ptir = vec![0.0; n];
    let mut conductor = vec![0.0; n];
    for part in lm.parts {
        let response = band_response(part, sigma_xy, radii);
        let target = match part.material {
            MetalMaterial::Ptir => &mut ptir,
            MetalMaterial::Conductor => &mut conductor,
        };
        for (i, slot) in target.iter_mut().enumerate() {
            let z = z0 + (i as f64 + 0.5) * Z_STEP_MM;
            if z >= part.z0_mm && z < part.z1_mm {
                *slot += response * arc_width(part.arc_at(z)) / 360.0;
            }
        }
    }
    AxialBasis {
        z0,
        ptir,
        conductor,
    }
}

fn gaussian_smooth(raw: &[f64], sigma: f64, step: f64) -> Vec<f64> {
    let half = (4.0 * sigma / step).ceil() as isize;
    let kernel: Vec<f64> = (-half..=half)
        .map(|i| (-0.5 * (i as f64 * step / sigma).powi(2)).exp())
        .collect();
    let norm: f64 = kernel.iter().sum();
    let n = raw.len() as isize;
    (0..n)
        .map(|i| {
            let mut acc = 0.0;
            for (j, w) in kernel.iter().enumerate() {
                let idx = (i + j as isize - half).clamp(0, n - 1);
                acc += w * raw[idx as usize];
            }
            acc / norm
        })
        .collect()
}

fn lookup(values: &[f64], z0: f64, z: f64) -> f64 {
    let f = (z - z0) / Z_STEP_MM - 0.5;
    if f <= 0.0 {
        return values[0];
    }
    let i = f.floor() as usize;
    if i + 1 >= values.len() {
        return values[values.len() - 1];
    }
    let t = f - i as f64;
    values[i] * (1.0 - t) + values[i + 1] * t
}

pub struct AxialSamples {
    pub s: Vec<f64>,
    pub value: Vec<f64>,
    pub censored: Vec<bool>,
    pub radii_mm: Vec<f64>,
    pub censored_fraction: f64,
    pub limited: bool,
}

pub fn axial_samples(ct: &Ct<'_>, frame: &LeadFrame, lm: &LeadModel<'_>) -> AxialSamples {
    let radii = bands(lm.r_out).near;
    let s_lo = -lm.z_first - PROFILE_MARGIN_MM;
    let z_end = lm
        .last_marker_end_mm()
        .unwrap_or_else(|| lm.parts.iter().map(|p| p.z0_mm).fold(0.0, f64::max));
    let s_hi = lm.s_of(z_end, 0.0) + PROFILE_MARGIN_MM;
    let steps = ((s_hi - s_lo) / PROFILE_STEP_MM).round() as usize;
    let nk = ct.data.dim().2 as f64;
    let reach = radii.last().copied().unwrap_or(BAND_SPLIT_MM) + 0.5;
    let dirs: Vec<[f64; 3]> = (0..PROFILE_ANGLES)
        .map(|j| frame.w(2.0 * PI * j as f64 / PROFILE_ANGLES as f64))
        .collect();
    let mut s_used = Vec::new();
    let mut rows: Vec<Vec<(f64, usize)>> = Vec::new();
    for i in 0..=steps {
        let s = s_lo + i as f64 * PROFILE_STEP_MM;
        let centre = frame.axis_point(s);
        let k = ct.slice_coord(centre);
        if !(k >= 0.0 && k <= nk - 1.0) || !ct.holds_square(centre, frame.a0, frame.b0, reach) {
            continue;
        }
        let row: Vec<(f64, usize)> = radii
            .iter()
            .map(|&rho| {
                let mut sum = 0.0;
                let mut hit = 0usize;
                for d in &dirs {
                    let v = ct.sample(add3(centre, scale3(*d, rho)));
                    sum += v;
                    if v >= ct.censor_level() {
                        hit += 1;
                    }
                }
                (sum / dirs.len() as f64, hit)
            })
            .collect();
        s_used.push(s);
        rows.push(row);
    }
    let total = (rows.len() * PROFILE_ANGLES).max(1) as f64;
    let fraction: Vec<f64> = (0..radii.len())
        .map(|r| rows.iter().map(|row| row[r].1).sum::<usize>() as f64 / total)
        .collect();
    let mut keep: Vec<usize> = (0..radii.len())
        .filter(|&r| fraction[r] <= K2_CENSOR_TOLERANCE)
        .collect();
    let limited = keep.is_empty();
    if limited {
        keep = (0..radii.len()).collect();
    }
    let value = rows
        .iter()
        .map(|row| keep.iter().map(|&r| row[r].0).sum::<f64>() / keep.len().max(1) as f64)
        .collect();
    let censored = rows
        .iter()
        .map(|row| keep.iter().any(|&r| row[r].1 > 0))
        .collect();
    let censored_fraction = if radii.is_empty() {
        0.0
    } else {
        fraction.iter().sum::<f64>() / radii.len() as f64
    };
    AxialSamples {
        s: s_used,
        value,
        censored,
        radii_mm: keep.iter().map(|&r| radii[r]).collect(),
        censored_fraction,
        limited,
    }
}

type ShiftFit = Option<(Vec<f64>, f64, usize)>;

pub fn fit_axial_profile(
    samples: &AxialSamples,
    lm: &LeadModel<'_>,
    sigma_xy: f64,
    fallback_sigma_a: f64,
    hu_max: f64,
    fixed_sigma_a: Option<f64>,
) -> AxialFit {
    let n = samples.s.len();
    if n < 20 || samples.radii_mm.is_empty() {
        return AxialFit::fallback(fallback_sigma_a, hu_max);
    }
    let z_hi = samples.s.iter().copied().fold(0.0, f64::max) + lm.z_first + SHIFT_RANGE_MM;
    let basis = axial_basis(lm, sigma_xy, &samples.radii_mm, z_hi);
    let n_sigma = match fixed_sigma_a {
        Some(_) => 1,
        None => ((SIGMA_A_MAX_MM - SIGMA_A_MIN_MM) / SIGMA_A_STEP_MM).round() as usize + 1,
    };
    let sigma_at =
        |is: usize| fixed_sigma_a.unwrap_or(SIGMA_A_MIN_MM + is as f64 * SIGMA_A_STEP_MM);
    let n_shift = (2.0 * SHIFT_RANGE_MM / SHIFT_STEP_MM).round() as usize + 1;
    let ones = vec![1.0; n];
    let grid: Vec<(usize, Vec<ShiftFit>)> = (0..n_sigma)
        .into_par_iter()
        .map(|is| {
            let sigma = sigma_at(is);
            let m = gaussian_smooth(&basis.ptir, sigma, Z_STEP_MM);
            let k = gaussian_smooth(&basis.conductor, sigma, Z_STEP_MM);
            let fits = (0..n_shift)
                .map(|id| {
                    let shift = -SHIFT_RANGE_MM + id as f64 * SHIFT_STEP_MM;
                    let col_m: Vec<f64> = samples
                        .s
                        .iter()
                        .map(|s| lookup(&m, basis.z0, lm.z_of(*s, shift)))
                        .collect();
                    let col_k: Vec<f64> = samples
                        .s
                        .iter()
                        .map(|s| lookup(&k, basis.z0, lm.z_of(*s, shift)))
                        .collect();
                    censored_fit(
                        &[&ones, &col_m, &col_k],
                        &samples.value,
                        &samples.censored,
                        &[false, true, true],
                    )
                })
                .collect();
            (is, fits)
        })
        .collect();
    let mut best: Option<(usize, usize, f64)> = None;
    for (is, fits) in &grid {
        for (id, fit) in fits.iter().enumerate() {
            if let Some((x, rss, _)) = fit {
                if x[1] > 0.0 && best.is_none_or(|(_, _, r)| *rss < r) {
                    best = Some((*is, id, *rss));
                }
            }
        }
    }
    let Some((is, id, rss)) = best else {
        return AxialFit::fallback(fallback_sigma_a, hu_max);
    };
    let fits = &grid.iter().find(|(i, _)| *i == is).map(|(_, f)| f);
    let Some(fits) = fits else {
        return AxialFit::fallback(fallback_sigma_a, hu_max);
    };
    let Some((x, _, count)) = fits[id].clone() else {
        return AxialFit::fallback(fallback_sigma_a, hu_max);
    };
    let mut shift = -SHIFT_RANGE_MM + id as f64 * SHIFT_STEP_MM;
    let mut sigma_shift = SHIFT_RANGE_MM;
    let mut limited = samples.limited;
    let neighbours = (id > 0 && id + 1 < n_shift)
        .then(|| fits[id - 1].as_ref().zip(fits[id + 1].as_ref()))
        .flatten();
    match neighbours {
        Some(((_, lo, _), (_, hi, _))) => {
            let curvature = (lo - 2.0 * rss + hi) / (SHIFT_STEP_MM * SHIFT_STEP_MM);
            if curvature > 0.0 {
                shift -= 0.5 * (hi - lo) / (SHIFT_STEP_MM * curvature);
                let dof = count.saturating_sub(3).max(1) as f64;
                let correlated = (2.5 * sigma_at(is) / PROFILE_STEP_MM).max(1.0);
                sigma_shift = (2.0 * correlated * (rss / dof) / curvature).sqrt();
            } else {
                limited = true;
            }
        }
        None => limited = true,
    }
    AxialFit {
        shift_mm: shift,
        sigma_shift_mm: sigma_shift.clamp(1e-3, SHIFT_RANGE_MM),
        sigma_a_mm: sigma_at(is),
        b: x[0],
        c: x[1],
        d: x[2],
        limited,
        censored_fraction: samples.censored_fraction,
        samples: n,
        radii_mm: samples.radii_mm.clone(),
    }
}

#[derive(Clone, Debug)]
pub struct BlurFit {
    pub sigma_xy_mm: f64,
    pub slices: usize,
    pub limited: bool,
}

pub struct RadialProfile {
    pub value: Vec<f64>,
    pub censored: Vec<bool>,
}

pub fn radial_profile(ct: &Ct<'_>, frame: &LeadFrame, centre: [f64; 3]) -> RadialProfile {
    let dirs: Vec<[f64; 3]> = (0..RADIAL_ANGLES)
        .map(|j| frame.slice_direction(2.0 * PI * j as f64 / RADIAL_ANGLES as f64, ct.n))
        .collect();
    let mut value = Vec::with_capacity(RADIAL_COUNT);
    let mut censored = Vec::with_capacity(RADIAL_COUNT);
    for i in 0..RADIAL_COUNT {
        let rho = i as f64 * RADIAL_STEP_MM;
        let mut sum = 0.0;
        let mut hit = false;
        for d in &dirs {
            let v = ct.sample(add3(centre, scale3(*d, rho)));
            sum += v;
            hit |= v >= ct.censor_level();
        }
        value.push(sum / dirs.len() as f64);
        censored.push(hit);
    }
    RadialProfile { value, censored }
}

pub fn fit_radial_sigma(profile: &RadialProfile, r_in: f64, r_out: f64) -> Option<f64> {
    let n_sigma = ((SIGMA_XY_MAX_MM - SIGMA_XY_MIN_MM) / SIGMA_XY_STEP_MM).round() as usize + 1;
    let ones = vec![1.0; RADIAL_COUNT];
    let fits: Vec<Option<(f64, f64)>> = (0..n_sigma)
        .into_par_iter()
        .map(|is| {
            let sigma = SIGMA_XY_MIN_MM + is as f64 * SIGMA_XY_STEP_MM;
            let model: Vec<f64> = (0..RADIAL_COUNT)
                .map(|i| annulus_blur(r_in, r_out, sigma, i as f64 * RADIAL_STEP_MM))
                .collect();
            let (x, rss, _) = censored_fit(
                &[&ones, &model],
                &profile.value,
                &profile.censored,
                &[false, true],
            )?;
            (x[1] > 0.0).then_some((sigma, rss))
        })
        .collect();
    fits.into_iter()
        .flatten()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(sigma, _)| sigma)
}

pub fn fit_in_plane_blur(
    ct: &Ct<'_>,
    frame: &LeadFrame,
    lm: &LeadModel<'_>,
    shift_mm: f64,
) -> BlurFit {
    let fallback = BlurFit {
        sigma_xy_mm: SIGMA_XY_PIXEL_FACTOR * 0.5 * (ct.pixel[0] + ct.pixel[1]),
        slices: 0,
        limited: true,
    };
    let rate = ct.slice_rate(frame.u);
    if rate.abs() < 1e-9 {
        return fallback;
    }
    let k_head = ct.slice_coord(frame.h);
    let reach = ct.needed_margin_mm((RADIAL_COUNT - 1) as f64 * RADIAL_STEP_MM, frame.u);
    let pick = |inset: f64| -> Vec<([f64; 3], &MetalPart)> {
        (0..ct.data.dim().2)
            .filter_map(|k| {
                let s = (k as f64 - k_head) / rate;
                let centre = frame.axis_point(s);
                if ct.border_margin_mm(centre) < reach {
                    return None;
                }
                let z = lm.z_of(s, shift_mm);
                lm.invariant_contacts()
                    .find(|p| {
                        let pad = inset * (p.z1_mm - p.z0_mm);
                        z >= p.z0_mm + pad && z <= p.z1_mm - pad
                    })
                    .map(|p| (centre, p))
            })
            .collect()
    };
    let mut chosen = pick(1.0 / 3.0);
    if chosen.len() < 2 {
        chosen = pick(0.0);
    }
    let mut sigmas: Vec<f64> = chosen
        .iter()
        .filter_map(|(centre, part)| {
            fit_radial_sigma(
                &radial_profile(ct, frame, *centre),
                part.r_in_mm,
                part.r_out_mm,
            )
        })
        .collect();
    if sigmas.len() < 2 {
        return fallback;
    }
    sigmas.sort_by(f64::total_cmp);
    let mid = sigmas.len() / 2;
    let median = if sigmas.len() % 2 == 1 {
        sigmas[mid]
    } else {
        0.5 * (sigmas[mid - 1] + sigmas[mid])
    };
    BlurFit {
        sigma_xy_mm: median,
        slices: sigmas.len(),
        limited: false,
    }
}

pub fn slice_sigma(
    sigma_a: f64,
    sigma_xy: f64,
    polar_rad: f64,
    prior: (f64, f64),
    estimate_rel_sd: f64,
) -> f64 {
    let (cos, sin) = (polar_rad.cos(), polar_rad.sin());
    let solved = (sigma_a * sigma_a - (sigma_xy * sin).powi(2)) / (cos * cos).max(1e-6);
    let (prior_mean, prior_sd) = prior;
    let value = if solved.is_finite() && solved > 0.0 {
        let est = solved.sqrt();
        let (wa, wb) = (
            1.0 / (estimate_rel_sd * est).powi(2),
            1.0 / prior_sd.powi(2),
        );
        (wa * est + wb * prior_mean) / (wa + wb)
    } else {
        prior_mean
    };
    value.max(SIGMA_N_FLOOR_MM)
}

pub fn foreign_metal(ct: &Ct<'_>, k: usize, centre: [f64; 3], r_out: f64) -> Vec<[f64; 2]> {
    let dims = ct.data.dim();
    let mut out = Vec::new();
    let inner = r_out + FOREIGN_INNER_MARGIN_MM;
    for i in 0..dims.0 {
        for j in 0..dims.1 {
            let value = ct.data[[i, j, k]];
            if value.is_nan() || value < FOREIGN_HU {
                continue;
            }
            let p = ct.voxel_world(i, j, k);
            let d = [p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]];
            let x = d[0] * ct.p1[0] + d[1] * ct.p1[1] + d[2] * ct.p1[2];
            let y = d[0] * ct.p2[0] + d[1] * ct.p2[1] + d[2] * ct.p2[2];
            let dist = x.hypot(y);
            if dist > inner && dist < FOREIGN_OUTER_MM {
                out.push([x, y]);
            }
        }
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn bands_follow_the_lead_radius() {
        let b = bands(0.68);
        assert_eq!(b.near.len(), 5);
        assert!((b.near[0] - 1.28).abs() < 1e-12);
        assert_eq!(b.far.len(), 15);
        assert!((b.far[0] - 2.5).abs() < 1e-12 && (b.far[14] - 6.0).abs() < 1e-12);
    }

    #[test]
    fn annulus_blur_keeps_the_area_and_tends_to_the_annulus() {
        let (r_in, r_out, sigma) = (0.3, 0.65, 0.4);
        let mut integral = 0.0;
        let step = 0.01;
        for i in 0..600 {
            let rho = (i as f64 + 0.5) * step;
            integral += annulus_blur(r_in, r_out, sigma, rho) * 2.0 * PI * rho * step;
        }
        let area = PI * (r_out * r_out - r_in * r_in);
        assert!((integral - area).abs() < 0.01 * area, "{integral} {area}");
        assert!((annulus_blur(r_in, r_out, 0.06, 0.475) - 1.0).abs() < 0.03);
        assert!(annulus_blur(r_in, r_out, 0.06, 0.0) < 1e-4);
    }

    #[test]
    fn censored_points_pull_the_fit_only_from_below() {
        let x: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let ones = vec![1.0; 20];
        let mut y: Vec<f64> = x.iter().map(|v| 2.0 + 3.0 * v).collect();
        let mut censored = vec![false; 20];
        for i in 15..20 {
            y[i] = 40.0;
            censored[i] = true;
        }
        let (fit, rss, count) = censored_fit(&[&ones, &x], &y, &censored, &[false, true]).unwrap();
        assert!((fit[0] - 2.0).abs() < 1e-9 && (fit[1] - 3.0).abs() < 1e-9);
        assert!(rss < 1e-12);
        assert_eq!(count, 15);
        for value in y.iter_mut().take(20).skip(15) {
            *value = 80.0;
        }
        let (fit, _, count) = censored_fit(&[&ones, &x], &y, &censored, &[false, true]).unwrap();
        assert!(fit[1] > 3.0);
        assert!(count > 15);
    }

    #[test]
    fn slice_sigma_is_solved_from_the_axial_blur_and_weighted_with_the_prior() {
        let polar = 30f64.to_radians();
        let (sn, sxy) = (0.5, 0.4);
        let sa = ((sn * polar.cos()).powi(2) + (sxy * polar.sin()).powi(2)).sqrt();
        let loose = slice_sigma(sa, sxy, polar, (0.9, 1e6), 0.3);
        assert!((loose - sn).abs() < 1e-6);
        let tight = slice_sigma(sa, sxy, polar, (0.9, 1e-6), 0.3);
        assert!((tight - 0.9).abs() < 1e-6);
        assert_eq!(
            slice_sigma(0.05, 0.4, 0.0, (0.01, 0.001), 0.3),
            SIGMA_N_FLOOR_MM
        );
        assert!((slice_sigma(0.1, 0.9, 1.2, (0.42, 0.1), 0.3) - 0.42).abs() < 1e-12);
    }

    pub(crate) fn rendered_lead(
        lm: &LeadModel<'_>,
        frame: &LeadFrame,
        shift_mm: f64,
        sigma_xy: f64,
        sigma_a: f64,
        metal_hu: f64,
        top_hu: f64,
    ) -> (ndarray::Array3<f64>, fastwarp_core::Mat4) {
        let (pixel, spacing) = (0.4, 0.5);
        let dims = (61usize, 61usize, 64usize);
        let aff = [
            [pixel, 0.0, 0.0, -12.0],
            [0.0, pixel, 0.0, -12.0],
            [0.0, 0.0, spacing, -6.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let taps = |sigma: f64, n: i32| -> Vec<(f64, f64)> {
            let raw: Vec<(f64, f64)> = (-n..=n)
                .map(|i| {
                    let x = 3.0 * sigma * i as f64 / n as f64;
                    (x, (-0.5 * (x / sigma).powi(2)).exp())
                })
                .collect();
            let total: f64 = raw.iter().map(|t| t.1).sum();
            raw.into_iter().map(|(x, w)| (x, w / total)).collect()
        };
        let (in_plane, axial) = (taps(sigma_xy, 7), taps(sigma_a, 4));
        let cells: Vec<f64> = (0..dims.0 * dims.1 * dims.2)
            .into_par_iter()
            .map(|index| {
                let (i, rest) = (index / (dims.1 * dims.2), index % (dims.1 * dims.2));
                let (j, k) = (rest / dims.2, rest % dims.2);
                let p = fastwarp_core::apply_rowmajor(&aff, [i as f64, j as f64, k as f64]);
                let (s, rho, _) = frame.cylindrical(p);
                if rho > 4.5 {
                    return 30.0;
                }
                let d = crate::math::sub3(p, frame.h);
                let (x, y) = (
                    fastwarp_core::dot3(d, frame.a0),
                    fastwarp_core::dot3(d, frame.b0),
                );
                let mut metal = 0.0;
                for (dz, wz) in &axial {
                    let z = lm.z_of(s + dz, shift_mm);
                    for (dx, wx) in &in_plane {
                        for (dy, wy) in &in_plane {
                            let (px, py) = (x + dx, y + dy);
                            metal += wz
                                * wx
                                * wy
                                * lm.occupancy(z, px.hypot(py), py.atan2(px).to_degrees());
                        }
                    }
                }
                (30.0 + metal_hu * metal).min(top_hu)
            })
            .collect();
        let data = ndarray::Array3::from_shape_vec(dims, cells).unwrap_or_default();
        (data, aff)
    }

    const TRUE_SIGMA_MM: f64 = 0.5;

    fn recovered_calibration(
        metal_hu: f64,
        top_hu: f64,
        shift_mm: f64,
    ) -> (AxialSamples, AxialFit, AxialFit, f64) {
        let Some(model) = crate::electrode_catalog::by_name("Medtronic B33005") else {
            panic!("catalogue model missing");
        };
        let Some(lm) = LeadModel::new(model) else {
            panic!("no metal parts");
        };
        let frame = LeadFrame::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        let (data, aff) = rendered_lead(
            &lm,
            &frame,
            shift_mm,
            TRUE_SIGMA_MM,
            TRUE_SIGMA_MM,
            metal_hu,
            top_hu,
        );
        let Some(ct) = Ct::new(&data, &aff) else {
            panic!("affine");
        };
        let samples = axial_samples(&ct, &frame, &lm);
        assert!(!samples.limited, "censored {}", samples.censored_fraction);
        let free = fit_axial_profile(&samples, &lm, TRUE_SIGMA_MM, 0.4, ct.hu_max, None);
        let fixed = fit_axial_profile(
            &samples,
            &lm,
            TRUE_SIGMA_MM,
            0.4,
            ct.hu_max,
            Some(TRUE_SIGMA_MM),
        );
        let blur = fit_in_plane_blur(&ct, &frame, &lm, free.shift_mm);
        assert!(blur.slices >= 2, "{} slices", blur.slices);
        (samples, free, fixed, blur.sigma_xy_mm)
    }

    #[test]
    fn axial_shift_and_blurs_are_recovered_on_a_rendered_lead() {
        for shift in [-0.3, 0.0, 0.3, 0.6] {
            let (samples, free, fixed, sigma_xy) =
                recovered_calibration(6000.0, f64::INFINITY, shift);
            assert_eq!(samples.censored_fraction, 0.0);
            assert!(
                (free.shift_mm - shift).abs() < 0.12,
                "axial shift {} (true {shift})",
                free.shift_mm
            );
            assert!(
                (fixed.shift_mm - shift).abs() < 0.12,
                "axial shift {} with the blur fixed (true {shift})",
                fixed.shift_mm
            );
            assert!(
                (free.sigma_a_mm - TRUE_SIGMA_MM).abs() < 0.11,
                "axial blur {} (true {TRUE_SIGMA_MM})",
                free.sigma_a_mm
            );
            assert!(free.sigma_shift_mm > 0.0 && free.sigma_shift_mm < 0.3);
            assert!(
                (sigma_xy - TRUE_SIGMA_MM).abs() <= 0.1 * TRUE_SIGMA_MM + 1e-9,
                "in-plane blur {sigma_xy} (true {TRUE_SIGMA_MM})"
            );
        }
    }

    #[test]
    fn axial_shift_is_recovered_when_the_scale_top_censors_the_near_band() {
        let shift = 0.3;
        let (samples, free, fixed, _) = recovered_calibration(200_000.0, 3071.0, shift);
        assert!(samples.censored_fraction > 0.0);
        assert!(
            (free.shift_mm - shift).abs() < 0.12,
            "axial shift {} (true {shift})",
            free.shift_mm
        );
        assert!(
            (fixed.shift_mm - shift).abs() < 0.12,
            "axial shift {} with the blur fixed (true {shift})",
            fixed.shift_mm
        );
        assert!(
            (free.sigma_a_mm - TRUE_SIGMA_MM).abs() < 0.11,
            "axial blur {} (true {TRUE_SIGMA_MM})",
            free.sigma_a_mm
        );
    }
}

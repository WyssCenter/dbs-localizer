// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use super::geom::{Ct, LeadFrame};
use super::model::LeadModel;
use super::nnls::solve_nonneg;
use super::slice_model::{gauss_hermite, rotate_harmonics, Harmonics, C64, HARMONICS};
use crate::math::{add3, scale3};

pub const THETA_STEPS: usize = 360;
pub const COM_PLANE_STEP_MM: f64 = 0.2;
pub const COM_GRID_HALF: i32 = 30;
pub const COM_GRID_STEP_MM: f64 = 0.1;
pub const COM_SIGMA_FLOOR_MM: f64 = 0.01;
pub const COM_CORRELATION_LENGTHS: f64 = 2.5;

pub type Variances = [[f64; HARMONICS]; 2];

#[derive(Clone, Debug)]
pub struct CueResult {
    pub ell: Vec<f64>,
    pub tau: f64,
    pub dof: f64,
    pub best_deg: f64,
    pub amplitudes: [f64; 2],
}

impl CueResult {
    pub fn empty() -> CueResult {
        CueResult {
            ell: vec![0.0; THETA_STEPS],
            tau: 1.0,
            dof: 0.0,
            best_deg: 0.0,
            amplitudes: [0.0; 2],
        }
    }

    pub fn signal(&self) -> f64 {
        2.0 * self.ell.iter().copied().fold(0.0, f64::max) / self.tau
    }

    pub fn scaled(&self) -> Vec<f64> {
        self.ell.iter().map(|v| v / self.tau).collect()
    }
}

pub fn argmax(values: &[f64]) -> usize {
    let mut best = 0;
    for (i, v) in values.iter().enumerate() {
        if *v > values[best] {
            best = i;
        }
    }
    best
}

pub struct SliceTemplates {
    pub grid_step_deg: f64,
    pub streak: Vec<Harmonics>,
    pub metal: Vec<Harmonics>,
    pub still: Vec<Harmonics>,
}

impl SliceTemplates {
    pub fn at(&self, theta_deg: f64) -> (Harmonics, Harmonics) {
        let n = self.streak.len() as i64;
        let cell = (theta_deg / self.grid_step_deg).floor();
        let t = theta_deg / self.grid_step_deg - cell;
        let weights = [
            0.5 * (-t * t * t + 2.0 * t * t - t),
            0.5 * (3.0 * t * t * t - 5.0 * t * t + 2.0),
            0.5 * (-3.0 * t * t * t + 4.0 * t * t + t),
            0.5 * (t * t * t - t * t),
        ];
        let mut streak = super::slice_model::zero_harmonics();
        let mut metal = super::slice_model::zero_harmonics();
        for (offset, w) in (-1i64..=2).zip(weights) {
            let knot = cell as i64 + offset;
            let idx = knot.rem_euclid(n) as usize;
            let delta = theta_deg - knot as f64 * self.grid_step_deg;
            let mut moving = self.streak[idx];
            for band in 0..2 {
                for h in 0..HARMONICS {
                    moving[band][h] -= self.still[idx][band][h];
                }
            }
            let turned = rotate_harmonics(&moving, delta);
            let turned_metal = rotate_harmonics(&self.metal[idx], delta);
            for band in 0..2 {
                for h in 0..HARMONICS {
                    streak[band][h] += (turned[band][h] + self.still[idx][band][h]) * w;
                    metal[band][h] += turned_metal[band][h] * w;
                }
            }
        }
        (streak, metal)
    }
}

pub type Nuisance = [Option<C64>; HARMONICS];

pub const NO_NUISANCE: Nuisance = [None; HARMONICS];

pub fn residual_at(
    observed: &[Harmonics],
    templates: &[(Harmonics, Harmonics)],
    var: &Variances,
) -> (f64, f64, [f64; 2]) {
    residual_with(observed, templates, var, &NO_NUISANCE)
}

pub fn residual_with(
    observed: &[Harmonics],
    templates: &[(Harmonics, Harmonics)],
    var: &Variances,
    nuisance: &Nuisance,
) -> (f64, f64, [f64; 2]) {
    let mut gram = vec![vec![0.0; 2]; 2];
    let mut rhs = vec![0.0; 2];
    let mut r0 = 0.0;
    for (z, (ts, tm)) in observed.iter().zip(templates) {
        for band in 0..2 {
            for h in 0..HARMONICS {
                let w = 1.0 / var[band][h];
                let (zv, s, m) = (z[band][h], ts[band][h], tm[band][h]);
                if let Some(q) = nuisance[h] {
                    let (zi, si, mi) = ((q * zv).im, (q * s).im, (q * m).im);
                    r0 += zi * zi * w;
                    gram[0][0] += si * si * w;
                    gram[1][1] += mi * mi * w;
                    gram[0][1] += si * mi * w;
                    gram[1][0] += si * mi * w;
                    rhs[0] += si * zi * w;
                    rhs[1] += mi * zi * w;
                    continue;
                }
                r0 += zv.norm_sqr() * w;
                gram[0][0] += s.norm_sqr() * w;
                gram[1][1] += m.norm_sqr() * w;
                let cross = (s.conj() * m).re * w;
                gram[0][1] += cross;
                gram[1][0] += cross;
                rhs[0] += (s.conj() * zv).re * w;
                rhs[1] += (m.conj() * zv).re * w;
            }
        }
    }
    let (x, value) = solve_nonneg(&gram, &rhs, &[true, true]);
    (r0, (r0 + value).max(0.0), [x[0], x[1]])
}

pub fn profile_cue(
    observed: &[Harmonics],
    templates: &[SliceTemplates],
    var: &Variances,
) -> CueResult {
    profile_cue_with(observed, templates, var, &NO_NUISANCE)
}

pub fn profile_cue_with(
    observed: &[Harmonics],
    templates: &[SliceTemplates],
    var: &Variances,
    nuisance: &Nuisance,
) -> CueResult {
    if observed.is_empty() {
        return CueResult::empty();
    }
    let mut ell = Vec::with_capacity(THETA_STEPS);
    let mut residual = Vec::with_capacity(THETA_STEPS);
    let mut amps = Vec::with_capacity(THETA_STEPS);
    for i in 0..THETA_STEPS {
        let theta = i as f64;
        let at: Vec<(Harmonics, Harmonics)> = templates.iter().map(|t| t.at(theta)).collect();
        let (r0, r, a) = residual_with(observed, &at, var, nuisance);
        ell.push(0.5 * (r0 - r));
        residual.push(r);
        amps.push(a);
    }
    let best = argmax(&ell);
    let dropped = nuisance.iter().filter(|q| q.is_some()).count();
    let dof = (observed.len() * 2 * (HARMONICS * 2 - dropped)) as f64 - 2.0;
    CueResult {
        tau: (residual[best] / dof.max(1.0)).max(1.0),
        dof,
        best_deg: best as f64,
        amplitudes: amps[best],
        ell,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ComSettings {
    pub tau_lo: f64,
    pub tau_hi: f64,
    pub ceiling: Option<f64>,
}

impl ComSettings {
    pub fn new(b: f64, c: f64, hu_max: f64) -> ComSettings {
        let range = c.min(hu_max - b).max(1.0);
        ComSettings {
            tau_lo: b + 0.4 * range,
            tau_hi: b + 0.8 * range,
            ceiling: None,
        }
    }

    fn weight(&self, value: f64) -> f64 {
        ((value - self.tau_lo) / (self.tau_hi - self.tau_lo)).clamp(0.0, 1.0)
    }
}

pub fn soft_centroid(
    settings: &ComSettings,
    value_at: &dyn Fn(f64, f64) -> Option<f64>,
) -> Option<[f64; 2]> {
    let mut sum = [0.0; 2];
    let mut total = 0.0;
    for i in -COM_GRID_HALF..=COM_GRID_HALF {
        for j in -COM_GRID_HALF..=COM_GRID_HALF {
            let (x, y) = (i as f64 * COM_GRID_STEP_MM, j as f64 * COM_GRID_STEP_MM);
            let Some(value) = value_at(x, y) else {
                continue;
            };
            let w = settings.weight(value);
            if w > 0.0 {
                sum[0] += w * x;
                sum[1] += w * y;
                total += w;
            }
        }
    }
    (total > 0.0).then(|| [sum[0] / total, sum[1] / total])
}

pub fn plane_positions(s_lo: f64, s_hi: f64) -> Vec<f64> {
    let n = ((s_hi - s_lo) / COM_PLANE_STEP_MM).floor().max(0.0) as usize;
    let start = 0.5 * (s_lo + s_hi) - 0.5 * n as f64 * COM_PLANE_STEP_MM;
    (0..=n)
        .map(|i| start + i as f64 * COM_PLANE_STEP_MM)
        .collect()
}

pub fn observed_offset(
    ct: &Ct<'_>,
    frame: &LeadFrame,
    s: f64,
    settings: &ComSettings,
) -> Option<[f64; 2]> {
    let centre = frame.axis_point(s);
    let k = ct.slice_coord(centre);
    if !(k >= 0.0 && k <= ct.data.dim().2 as f64 - 1.0)
        || !ct.holds_square(
            centre,
            frame.a0,
            frame.b0,
            COM_GRID_HALF as f64 * COM_GRID_STEP_MM,
        )
    {
        return None;
    }
    let ignore_ceiling = settings.ceiling.is_some();
    soft_centroid(settings, &|x, y| {
        let p = add3(centre, add3(scale3(frame.a0, x), scale3(frame.b0, y)));
        if ignore_ceiling && ct.at_ceiling(p) {
            return None;
        }
        Some(ct.sample(p))
    })
}

#[derive(Clone, Copy, Debug)]
pub struct RenderParams {
    pub sigma_xy: f64,
    pub sigma_a: f64,
    pub b: f64,
    pub c: f64,
    pub hu_max: f64,
}

pub fn rendered_plane(lm: &LeadModel<'_>, s: f64, shift_mm: f64, p: &RenderParams) -> Vec<f64> {
    rendered_plane_cells(lm, s, shift_mm, p, COM_GRID_HALF)
}

fn rendered_plane_cells(
    lm: &LeadModel<'_>,
    s: f64,
    shift_mm: f64,
    p: &RenderParams,
    cells: i32,
) -> Vec<f64> {
    let side = (2 * cells + 1) as usize;
    let gh = gauss_hermite();
    let mut occ = vec![0.0; side * side];
    let reach = lm.r_out + COM_GRID_STEP_MM;
    for i in 0..side {
        for j in 0..side {
            let x = (i as i32 - cells) as f64 * COM_GRID_STEP_MM;
            let y = (j as i32 - cells) as f64 * COM_GRID_STEP_MM;
            let r = x.hypot(y);
            if r > reach {
                continue;
            }
            let phi = y.atan2(x).to_degrees() + 90.0;
            let mut acc = 0.0;
            for (offset, w) in gh {
                acc += w * lm.occupancy(lm.z_of(s + offset * p.sigma_a, shift_mm), r, phi);
            }
            occ[i * side + j] = acc;
        }
    }
    let half = ((4.0 * p.sigma_xy / COM_GRID_STEP_MM).ceil() as usize).max(1);
    let kernel: Vec<f64> = (0..=2 * half)
        .map(|k| {
            let d = (k as f64 - half as f64) * COM_GRID_STEP_MM / p.sigma_xy;
            (-0.5 * d * d).exp()
        })
        .collect();
    let norm: f64 = kernel.iter().sum();
    let blur = |src: &[f64], along_rows: bool| -> Vec<f64> {
        let mut dst = vec![0.0; side * side];
        for i in 0..side {
            for j in 0..side {
                let mut acc = 0.0;
                for (k, w) in kernel.iter().enumerate() {
                    let off = k as i64 - half as i64;
                    let (a, b) = if along_rows {
                        (i as i64 + off, j as i64)
                    } else {
                        (i as i64, j as i64 + off)
                    };
                    if a >= 0 && b >= 0 && (a as usize) < side && (b as usize) < side {
                        acc += w * src[a as usize * side + b as usize];
                    }
                }
                dst[i * side + j] = acc / norm;
            }
        }
        dst
    };
    let blurred = blur(&blur(&occ, true), false);
    blurred
        .into_iter()
        .map(|v| (p.b + p.c * v).min(p.hu_max))
        .collect()
}

pub fn predicted_offset(
    lm: &LeadModel<'_>,
    s: f64,
    shift_mm: f64,
    render: &RenderParams,
    settings: &ComSettings,
) -> [f64; 2] {
    let image = rendered_plane(lm, s, shift_mm, render);
    let side = (2 * COM_GRID_HALF + 1) as usize;
    soft_centroid(settings, &|x, y| {
        let i = ((x / COM_GRID_STEP_MM).round() as i32 + COM_GRID_HALF) as usize;
        let j = ((y / COM_GRID_STEP_MM).round() as i32 + COM_GRID_HALF) as usize;
        let value = image[i.min(side - 1) * side + j.min(side - 1)];
        match settings.ceiling {
            Some(c) if value >= c - 0.5 => None,
            _ => Some(value),
        }
    })
    .unwrap_or([0.0; 2])
}

fn disk_moment(pts: &[(f64, f64, f64)]) -> Option<[f64; 2]> {
    use super::axis::{plane_background, BACKGROUND_MM, DISK_MM, MIN_SNR};
    let ring: Vec<&(f64, f64, f64)> = pts
        .iter()
        .filter(|p| (BACKGROUND_MM[0]..=BACKGROUND_MM[1]).contains(&p.0.hypot(p.1)))
        .collect();
    let (coef, sd) = plane_background(&ring)?;
    let mut m0 = 0.0;
    let mut m1 = [0.0; 2];
    let mut r2 = 0.0;
    for p in pts {
        if p.0.hypot(p.1) > DISK_MM {
            continue;
        }
        let v = p.2 - (coef[0] + coef[1] * p.0 + coef[2] * p.1);
        m0 += v;
        m1[0] += v * p.0;
        m1[1] += v * p.1;
        r2 += p.0 * p.0 + p.1 * p.1;
    }
    let noise_m0 = sd * (r2 / (DISK_MM * DISK_MM)).max(1.0).sqrt();
    if m0.partial_cmp(&(MIN_SNR * noise_m0)) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let offset = [m1[0] / m0, m1[1] / m0];
    (offset[0].hypot(offset[1]) <= DISK_MM).then_some(offset)
}

pub fn moment_offset(ct: &Ct<'_>, frame: &LeadFrame, s: f64) -> Option<[f64; 2]> {
    use super::axis::{BACKGROUND_MM, GRID_STEP_MM};
    let centre = frame.axis_point(s);
    let k = ct.slice_coord(centre);
    let reach = BACKGROUND_MM[1];
    if !(k >= 0.0 && k <= ct.data.dim().2 as f64 - 1.0)
        || !ct.holds_square(centre, frame.a0, frame.b0, reach)
    {
        return None;
    }
    let half = (reach / GRID_STEP_MM).ceil() as i32;
    let mut pts: Vec<(f64, f64, f64)> = Vec::new();
    for i in -half..=half {
        for j in -half..=half {
            let (x, y) = (i as f64 * GRID_STEP_MM, j as f64 * GRID_STEP_MM);
            if x.hypot(y) > reach {
                continue;
            }
            let p = add3(centre, add3(scale3(frame.a0, x), scale3(frame.b0, y)));
            pts.push((x, y, ct.sample(p)));
        }
    }
    disk_moment(&pts)
}

pub fn predicted_moment(
    lm: &LeadModel<'_>,
    s: f64,
    shift_mm: f64,
    render: &RenderParams,
) -> [f64; 2] {
    let reach = super::axis::BACKGROUND_MM[1];
    let cells = (reach / COM_GRID_STEP_MM).ceil() as i32;
    let image = rendered_plane_cells(lm, s, shift_mm, render, cells);
    let side = (2 * cells + 1) as usize;
    let mut pts: Vec<(f64, f64, f64)> = Vec::new();
    for i in 0..side {
        for j in 0..side {
            let x = (i as i32 - cells) as f64 * COM_GRID_STEP_MM;
            let y = (j as i32 - cells) as f64 * COM_GRID_STEP_MM;
            if x.hypot(y) > reach {
                continue;
            }
            pts.push((x, y, image[i * side + j]));
        }
    }
    disk_moment(&pts).unwrap_or([0.0; 2])
}

pub fn rotate2(v: [f64; 2], theta_deg: f64) -> [f64; 2] {
    let (s, c) = theta_deg.to_radians().sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1]]
}

pub fn com_cue(
    observed: &[[f64; 2]],
    predicted_at_zero: &[[f64; 2]],
    sigma_v: f64,
    n_eff: f64,
) -> CueResult {
    let n = observed.len();
    if n == 0 {
        return CueResult::empty();
    }
    let weight = (n_eff / n as f64).min(1.0);
    let scale = weight / (sigma_v * sigma_v);
    let mut ell = Vec::with_capacity(THETA_STEPS);
    let mut residual = Vec::with_capacity(THETA_STEPS);
    for i in 0..THETA_STEPS {
        let mut gain = 0.0;
        let mut left = 0.0;
        for (v, mu0) in observed.iter().zip(predicted_at_zero) {
            let mu = rotate2(*mu0, i as f64);
            let d2 = (v[0] - mu[0]).powi(2) + (v[1] - mu[1]).powi(2);
            gain += v[0] * v[0] + v[1] * v[1] - d2;
            left += d2;
        }
        ell.push(0.5 * scale * gain);
        residual.push(scale * left);
    }
    let best = argmax(&ell);
    let dof = (2.0 * n_eff.min(n as f64) - 1.0).max(1.0);
    CueResult {
        tau: (residual[best] / dof).max(1.0),
        dof,
        best_deg: best as f64,
        amplitudes: [0.0; 2],
        ell,
    }
}

pub fn effective_planes(span_mm: f64, sigma_a: f64) -> f64 {
    (span_mm / (COM_CORRELATION_LENGTHS * sigma_a)).max(1.0)
}

pub fn dependence(g: &[f64], v: &[f64]) -> f64 {
    let (mut gv, mut gg, mut vv) = (0.0, 0.0, 0.0);
    for (a, b) in g.iter().zip(v) {
        gv += a * b;
        gg += a * a;
        vv += b * b;
    }
    let den = (gg * vv).sqrt();
    if den > 0.0 && den.is_finite() {
        (gv / den).clamp(0.0, 1.0)
    } else {
        1.0
    }
}

pub fn fuse_block(a: &CueResult, b: &CueResult, r_hat: f64) -> Vec<f64> {
    a.ell
        .iter()
        .zip(&b.ell)
        .map(|(x, y)| (x / a.tau + y / b.tau) / (1.0 + r_hat))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::slice_model::{zero_harmonics, C64};
    use super::*;

    fn unit_var() -> Variances {
        [[1.0; HARMONICS]; 2]
    }

    fn rotating_template(amplitude: f64, harmonic: usize) -> SliceTemplates {
        let grid: Vec<Harmonics> = (0..36)
            .map(|g| {
                let mut t = zero_harmonics();
                t[0][harmonic - 1] = C64::from_polar(
                    amplitude,
                    -(harmonic as f64) * (g as f64 * 10.0).to_radians(),
                );
                t
            })
            .collect();
        SliceTemplates {
            grid_step_deg: 10.0,
            streak: grid.clone(),
            metal: vec![zero_harmonics(); 36],
            still: vec![zero_harmonics(); 36],
        }
    }

    #[test]
    fn profile_likelihood_equals_the_closed_form_on_a_hand_case() {
        let templates = [rotating_template(2.0, 1)];
        let truth = 73.0f64;
        let mut z = zero_harmonics();
        z[0][0] = C64::from_polar(6.0, -truth.to_radians());
        let cue = profile_cue(&[z], &templates, &unit_var());
        assert_eq!(cue.best_deg, 73.0);
        assert!((cue.ell[73] - 18.0).abs() < 1e-9);
        assert!((cue.amplitudes[0] - 3.0).abs() < 1e-9);
        let off = 0.5 * 36.0 * (30f64.to_radians().cos()).powi(2);
        assert!((cue.ell[103] - off).abs() < 1e-9);
        assert!(cue.ell[253].abs() < 1e-12);
        assert_eq!(cue.tau, 1.0);
        assert_eq!(cue.dof, 30.0);
        assert!((cue.signal() - 36.0).abs() < 1e-9);
    }

    #[test]
    fn the_tilt_nuisance_ignores_a_pattern_symmetric_about_the_tilt_plane() {
        let templates = [rotating_template(2.0, 3)];
        let truth = 25.0f64;
        let omega_n = 70f64.to_radians();
        let mut z = zero_harmonics();
        z[0][2] = C64::from_polar(5.0, -3.0 * truth.to_radians());
        for (h, amp) in [(2usize, 40.0), (4, 25.0)] {
            z[0][h - 1] = C64::from_polar(amp, -(h as f64) * omega_n);
            z[1][h - 1] = C64::from_polar(-0.5 * amp, -(h as f64) * omega_n);
        }
        let mut nuisance = NO_NUISANCE;
        for h in [2usize, 4] {
            nuisance[h - 1] = Some(C64::from_polar(1.0, h as f64 * omega_n));
        }
        let plain = profile_cue(&[z], &templates, &unit_var());
        let with = profile_cue_with(&[z], &templates, &unit_var(), &nuisance);
        assert!(plain.tau > 50.0, "{}", plain.tau);
        assert!((with.tau - 1.0).abs() < 1e-9, "{}", with.tau);
        assert_eq!(with.dof, plain.dof - 4.0);
        assert_eq!(with.best_deg % 120.0, truth);
        assert!((with.ell[25] - plain.ell[25]).abs() < 1e-9);
        let mut odd = z;
        odd[0][1] = C64::from_polar(60.0, -2.0 * omega_n + 0.5);
        let kept = profile_cue_with(&[odd], &templates, &unit_var(), &nuisance);
        assert!(kept.tau > 10.0, "{}", kept.tau);
    }

    #[test]
    fn a_three_fold_template_repeats_every_120_degrees() {
        let templates = [rotating_template(1.0, 3)];
        let mut z = zero_harmonics();
        z[0][2] = C64::from_polar(4.0, -3.0 * 20f64.to_radians());
        let cue = profile_cue(&[z], &templates, &unit_var());
        for k in 0..3 {
            assert!((cue.ell[20 + 120 * k] - 8.0).abs() < 1e-9);
        }
        assert!(cue.ell[80].abs() < 1e-9);
    }

    #[test]
    fn overdispersion_scales_a_cue_whose_model_misses_the_data() {
        let templates = [rotating_template(1.0, 1)];
        let mut z = zero_harmonics();
        z[0][0] = C64::new(3.0, 0.0);
        z[1][4] = C64::new(40.0, 0.0);
        let cue = profile_cue(&[z], &templates, &unit_var());
        assert!((cue.tau - 1600.0 / 30.0).abs() < 1e-9);
        assert!(cue.signal() < 9.0 / 50.0);
    }

    #[test]
    fn centre_of_mass_cue_is_rotation_equivariant() {
        let mu0 = [[0.15, 0.0], [0.12, 0.02]];
        for truth in [0.0, 40.0, 215.0] {
            let observed: Vec<[f64; 2]> = mu0.iter().map(|m| rotate2(*m, truth)).collect();
            let cue = com_cue(&observed, &mu0, 0.02, 2.0);
            assert_eq!(cue.best_deg, truth);
            let shifted: Vec<[f64; 2]> = observed.iter().map(|m| rotate2(*m, 25.0)).collect();
            let again = com_cue(&shifted, &mu0, 0.02, 2.0);
            assert_eq!(again.best_deg, (truth + 25.0) % 360.0);
            assert!((again.signal() - cue.signal()).abs() < 1e-9);
        }
    }

    #[test]
    fn block_dependence_is_one_for_identical_cues_and_small_for_independent_noise() {
        let mut state = 12345u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let g: Vec<f64> = (0..2000).map(|_| next()).collect();
        let v: Vec<f64> = (0..2000).map(|_| next()).collect();
        assert!((dependence(&g, &g) - 1.0).abs() < 1e-12);
        assert!(dependence(&g, &v) < 0.1);
        assert_eq!(dependence(&[], &[]), 1.0);
        let a = CueResult {
            ell: vec![4.0; THETA_STEPS],
            tau: 2.0,
            ..CueResult::empty()
        };
        assert!((fuse_block(&a, &a, 1.0)[0] - 2.0).abs() < 1e-12);
        assert!((fuse_block(&a, &a, 0.0)[0] - 4.0).abs() < 1e-12);
    }

    #[test]
    fn soft_centroid_follows_a_shifted_blob() {
        let settings = ComSettings::new(0.0, 5000.0, 3071.0);
        let c = soft_centroid(&settings, &|x, y| {
            Some(3071.0 * (-((x - 0.2).powi(2) + (y + 0.1).powi(2)) / 0.5).exp())
        })
        .unwrap();
        assert!((c[0] - 0.2).abs() < 1e-3 && (c[1] + 0.1).abs() < 1e-3);
        assert!(soft_centroid(&settings, &|_, _| Some(100.0)).is_none());
    }

    #[test]
    fn ceiling_cells_leave_the_soft_centroid() {
        let mut settings = ComSettings::new(0.0, 5000.0, 3071.0);
        let value = |x: f64| {
            if x < 0.0 {
                3071.0
            } else if x < 1.0 {
                3000.0
            } else {
                0.0
            }
        };
        let all = soft_centroid(&settings, &|x, _| Some(value(x))).unwrap();
        settings.ceiling = Some(3071.0);
        let kept = predicted_or_observed(&settings, value);
        assert!(all[0] < -0.5, "{all:?}");
        assert!(kept[0] > 0.3 && kept[0] < 1.0, "{kept:?}");
    }

    fn predicted_or_observed(settings: &ComSettings, value: impl Fn(f64) -> f64) -> [f64; 2] {
        soft_centroid(settings, &|x, _| {
            let v = value(x);
            match settings.ceiling {
                Some(c) if v >= c - 0.5 => None,
                _ => Some(v),
            }
        })
        .unwrap()
    }
    #[test]
    fn the_rendered_moment_points_to_the_marker_for_every_arc_width() {
        let Some(model) = crate::electrode_catalog::by_name("Boston Scientific Vercise Directed")
        else {
            panic!("catalogue model missing");
        };
        let Some(lm) = LeadModel::new(model) else {
            panic!("no metal parts");
        };
        let Some(marker) = lm.directional_markers().first().copied() else {
            panic!("no directional marker");
        };
        let render = RenderParams {
            sigma_xy: 0.5,
            sigma_a: 0.5,
            b: 30.0,
            c: 6000.0,
            hu_max: f64::INFINITY,
        };
        let s = lm.s_of(0.5 * (marker.z0_mm + marker.z1_mm), 0.0);
        let directions: Vec<f64> = super::super::WINDOW_MARKER_ARCS_DEG
            .iter()
            .map(|&width| {
                let parts: Vec<_> = lm
                    .parts
                    .iter()
                    .map(|p| super::super::with_marker_arc(p, width))
                    .collect();
                let variant = LeadModel {
                    parts: &parts,
                    ..lm
                };
                let m = predicted_moment(&variant, s, 0.0, &render);
                assert!(m[0].hypot(m[1]) > 0.02, "width {width}: {m:?}");
                m[1].atan2(m[0]).to_degrees()
            })
            .collect();
        assert!(directions[0].abs() < 2.0, "{directions:?}");
        for d in &directions {
            assert!(
                super::super::geom::wrap180(d - directions[0]).abs() < 1.0,
                "{directions:?}"
            );
        }
    }
}

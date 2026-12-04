// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::f64::consts::PI;

use nalgebra::Complex;

use super::calib::Bands;
use super::geom::{Ct, LeadFrame};
use super::model::LeadModel;
use crate::math::{add3, scale3};
use fastwarp_core::dot3;

pub const VIEWS: usize = 360;
pub const BIN_MM: f64 = 0.1;
pub const CELL_MM: f64 = 0.1;
pub const GRID_HALF_MM: f64 = 12.0;
pub const TEMPLATE_ANGLES: usize = 60;
pub const HARMONICS: usize = 8;
pub const KERNEL_SIGMA_FLOOR_MM: f64 = 0.2;

const GH_NODES: [f64; 9] = [
    -3.190_993_201_781_53,
    -2.266_580_584_531_84,
    -1.468_553_289_216_67,
    -0.723_551_018_752_838,
    0.0,
    0.723_551_018_752_838,
    1.468_553_289_216_67,
    2.266_580_584_531_84,
    3.190_993_201_781_53,
];
const GH_WEIGHTS: [f64; 9] = [
    3.960_697_726_326_44e-5,
    4.943_624_275_536_94e-3,
    8.847_452_739_437_66e-2,
    4.326_515_590_025_56e-1,
    7.202_352_156_060_51e-1,
    4.326_515_590_025_56e-1,
    8.847_452_739_437_66e-2,
    4.943_624_275_536_94e-3,
    3.960_697_726_326_44e-5,
];
const GH_REACH: f64 = 2.3;

pub type C64 = Complex<f64>;
pub type Harmonics = [[C64; HARMONICS]; 2];

pub fn zero_harmonics() -> Harmonics {
    [[C64::new(0.0, 0.0); HARMONICS]; 2]
}

pub fn gauss_hermite() -> [(f64, f64); 9] {
    let norm = PI.sqrt();
    let mut out = [(0.0, 0.0); 9];
    for i in 0..9 {
        out[i] = (GH_NODES[i] * std::f64::consts::SQRT_2, GH_WEIGHTS[i] / norm);
    }
    out
}

pub fn harmonics_of(profile: &[f64]) -> [C64; HARMONICS] {
    let n = profile.len();
    let mut out = [C64::new(0.0, 0.0); HARMONICS];
    for (h, slot) in out.iter_mut().enumerate() {
        let mut acc = C64::new(0.0, 0.0);
        for (j, p) in profile.iter().enumerate() {
            let arg = -((h + 1) as f64) * 2.0 * PI * j as f64 / n as f64;
            acc += C64::from_polar(*p, arg);
        }
        *slot = acc * (2.0 / n as f64);
    }
    out
}

pub fn rotate_harmonics(t: &Harmonics, delta_deg: f64) -> Harmonics {
    let mut out = *t;
    for band in out.iter_mut() {
        for (h, v) in band.iter_mut().enumerate() {
            *v *= C64::from_polar(1.0, -((h + 1) as f64) * delta_deg.to_radians());
        }
    }
    out
}

pub fn saturation(p: f64, p_sat: f64) -> f64 {
    p_sat * (1.0 - (-p / p_sat).exp()) - p
}

pub fn ramp_kernel(sigma_xy: f64, len: usize) -> Vec<f64> {
    let sigma = sigma_xy.max(KERNEL_SIGMA_FLOOR_MM);
    let a = 2.0 * PI * PI * sigma * sigma;
    let nu_max = (30.0 / a).sqrt();
    let t_max = len as f64 * BIN_MM;
    let d_nu = (0.05 / t_max.max(1.0)).min(nu_max / 400.0);
    let steps = (nu_max / d_nu).ceil() as usize;
    let weights: Vec<(f64, f64)> = (0..=steps)
        .map(|i| {
            let nu = i as f64 * d_nu;
            let w = if i == 0 || i == steps { 0.5 } else { 1.0 };
            (nu, w * nu * (-a * nu * nu).exp() * d_nu)
        })
        .collect();
    (0..len)
        .map(|i| {
            let t = i as f64 * BIN_MM;
            2.0 * weights
                .iter()
                .map(|(nu, w)| w * (2.0 * PI * nu * t).cos())
                .sum::<f64>()
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
pub struct ModelParams {
    pub sigma_xy: f64,
    pub sigma_n: f64,
    pub p_sat: f64,
}

struct Cell {
    x: f64,
    y: f64,
    first: usize,
}

pub struct SliceModel {
    pub s: f64,
    cells: Vec<Cell>,
    nodes: Vec<[f32; 3]>,
    weights: [(f64, f64); 9],
    nb: usize,
    nt: usize,
    pts: Vec<[f64; 2]>,
    near_radii: usize,
    far_radii: usize,
    trig: Vec<(f64, f64)>,
    foreign_lead_bins: Vec<f64>,
    foreign_streak: Vec<f64>,
}

fn splat(bins: &mut [f64], half: usize, t: f64, value: f64) {
    let f = t / BIN_MM + half as f64;
    if f < 0.0 {
        return;
    }
    let i = f.floor() as usize;
    let frac = f - i as f64;
    if i < bins.len() {
        bins[i] += value * (1.0 - frac);
    }
    if i + 1 < bins.len() {
        bins[i + 1] += value * frac;
    }
}

fn interp(values: &[f64], half: usize, t: f64) -> f64 {
    let f = t / BIN_MM + half as f64;
    if f < 0.0 {
        return 0.0;
    }
    let i = f.floor() as usize;
    if i + 1 >= values.len() {
        return 0.0;
    }
    let frac = f - i as f64;
    values[i] * (1.0 - frac) + values[i + 1] * frac
}

impl SliceModel {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ct: &Ct<'_>,
        frame: &LeadFrame,
        lm: &LeadModel<'_>,
        s: f64,
        foreign: &[[f64; 2]],
        bands: &Bands,
        params: &ModelParams,
        kernel: &[f64],
    ) -> SliceModel {
        let centre = frame.axis_point(s);
        let cos = dot3(frame.u, ct.n).abs().max(1e-3);
        let tan = (1.0 - cos * cos).max(0.0).sqrt() / cos;
        let weights = gauss_hermite();
        let extent = (lm.r_out / cos
            + GH_REACH * std::f64::consts::SQRT_2 * params.sigma_n * tan
            + 1.5 * CELL_MM)
            .min(GRID_HALF_MM);
        let half_cells = (extent / CELL_MM).ceil() as i64;
        let mut cells = Vec::new();
        let mut nodes = Vec::new();
        for ix in -half_cells..=half_cells {
            for iy in -half_cells..=half_cells {
                let (x, y) = (ix as f64 * CELL_MM, iy as f64 * CELL_MM);
                let base = add3(centre, add3(scale3(ct.p1, x), scale3(ct.p2, y)));
                let mut any = false;
                let mut local = [[0f32; 3]; 9];
                for (g, (offset, _)) in weights.iter().enumerate() {
                    let p = add3(base, scale3(ct.n, offset * params.sigma_n));
                    let (ps, pr, pw) = frame.cylindrical(p);
                    any |= pr < lm.r_out + CELL_MM;
                    local[g] = [ps as f32, pr as f32, pw.to_degrees() as f32];
                }
                if any {
                    cells.push(Cell {
                        x,
                        y,
                        first: nodes.len(),
                    });
                    nodes.extend_from_slice(&local);
                }
            }
        }
        let reach = cells.iter().map(|c| c.x.hypot(c.y)).fold(0.0, f64::max) + 2.0 * BIN_MM;
        let nb = (reach / BIN_MM).ceil() as usize;

        let mut pts = Vec::new();
        for radii in [&bands.near, &bands.far] {
            for &rho in radii.iter() {
                for j in 0..TEMPLATE_ANGLES {
                    let omega = 2.0 * PI * j as f64 / TEMPLATE_ANGLES as f64;
                    let d = scale3(frame.slice_direction(omega, ct.n), rho);
                    pts.push([dot3(d, ct.p1), dot3(d, ct.p2)]);
                }
            }
        }
        let pt_reach = pts.iter().map(|p| p[0].hypot(p[1])).fold(0.0, f64::max);
        let nt = (pt_reach / BIN_MM).ceil() as usize + 2;
        let trig: Vec<(f64, f64)> = (0..VIEWS)
            .map(|v| (PI * v as f64 / VIEWS as f64).sin_cos())
            .collect();

        let lead_len = 2 * nb + 1;
        let mut foreign_lead_bins = vec![0.0; VIEWS * lead_len];
        let mut foreign_streak = vec![0.0; pts.len()];
        if !foreign.is_empty() {
            let far = foreign.iter().map(|p| p[0].hypot(p[1])).fold(0.0, f64::max)
                + ct.pixel[0].max(ct.pixel[1])
                + 2.0 * BIN_MM;
            let nf = (far / BIN_MM).ceil() as usize;
            let sub = [-0.25, 0.25];
            let piece = 0.25 * ct.pixel[0] * ct.pixel[1] / BIN_MM;
            let mut full = vec![0.0; 2 * nf + 1];
            let mut filtered = vec![0.0; 2 * nt + 1];
            for (v, (sin, cos)) in trig.iter().enumerate() {
                full.iter_mut().for_each(|b| *b = 0.0);
                for f in foreign {
                    for dx in sub {
                        for dy in sub {
                            let x = f[0] + dx * ct.pixel[0];
                            let y = f[1] + dy * ct.pixel[1];
                            splat(&mut full, nf, x * cos + y * sin, piece);
                        }
                    }
                }
                for i in 0..lead_len {
                    let j = i + nf;
                    if j >= nb && j - nb < full.len() {
                        foreign_lead_bins[v * lead_len + i] = full[j - nb];
                    }
                }
                filtered.iter_mut().for_each(|b| *b = 0.0);
                for (j, p) in full.iter().enumerate() {
                    if *p <= 0.0 {
                        continue;
                    }
                    let q = saturation(*p, params.p_sat) * BIN_MM;
                    let tj = j as i64 - nf as i64;
                    for (i, slot) in filtered.iter_mut().enumerate() {
                        let d = (i as i64 - nt as i64 - tj).unsigned_abs() as usize;
                        if d < kernel.len() {
                            *slot += q * kernel[d];
                        }
                    }
                }
                for (pt, acc) in pts.iter().zip(foreign_streak.iter_mut()) {
                    *acc += interp(&filtered, nt, pt[0] * cos + pt[1] * sin);
                }
            }
            let scale = PI / VIEWS as f64;
            foreign_streak.iter_mut().for_each(|v| *v *= scale);
        }
        SliceModel {
            s,
            cells,
            nodes,
            weights,
            nb,
            nt,
            pts,
            near_radii: bands.near.len(),
            far_radii: bands.far.len(),
            trig,
            foreign_lead_bins,
            foreign_streak,
        }
    }

    fn metal(&self, lm: &LeadModel<'_>, theta_deg: f64, shift_mm: f64) -> Vec<f64> {
        self.cells
            .iter()
            .map(|cell| {
                let mut mu = 0.0;
                for (g, (_, w)) in self.weights.iter().enumerate() {
                    let [s, r, omega] = self.nodes[cell.first + g];
                    let (r, omega) = (r as f64, omega as f64);
                    if r >= lm.r_out + CELL_MM {
                        continue;
                    }
                    mu += w * lm.coverage(
                        lm.z_of(s as f64, shift_mm),
                        r,
                        omega - theta_deg + 90.0,
                        CELL_MM,
                    );
                }
                mu
            })
            .collect()
    }

    pub fn images(
        &self,
        lm: &LeadModel<'_>,
        theta_deg: f64,
        shift_mm: f64,
        params: &ModelParams,
        kernel: &[f64],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mu = self.metal(lm, theta_deg, shift_mm);
        let lead_len = 2 * self.nb + 1;
        let mut bins = vec![0.0; lead_len];
        let mut filtered = vec![0.0; 2 * self.nt + 1];
        let mut mixed = vec![0.0; 2 * self.nt + 1];
        let mut streak = vec![0.0; self.pts.len()];
        let mut still = vec![0.0; self.pts.len()];
        let path = CELL_MM * CELL_MM / BIN_MM;
        for (v, (sin, cos)) in self.trig.iter().enumerate() {
            bins.iter_mut().for_each(|b| *b = 0.0);
            for (cell, m) in self.cells.iter().zip(&mu) {
                if *m > 0.0 {
                    splat(&mut bins, self.nb, cell.x * cos + cell.y * sin, m * path);
                }
            }
            filtered.iter_mut().for_each(|b| *b = 0.0);
            let foreign = &self.foreign_lead_bins[v * lead_len..(v + 1) * lead_len];
            let mut overlap = false;
            for (i, p) in bins.iter().enumerate() {
                if *p <= 0.0 {
                    continue;
                }
                let alone = saturation(*p, params.p_sat);
                let dq = (saturation(p + foreign[i], params.p_sat)
                    - saturation(foreign[i], params.p_sat))
                    * BIN_MM;
                let dq_mixed = dq - alone * BIN_MM;
                let ti = i as i64 - self.nb as i64;
                for (j, slot) in filtered.iter_mut().enumerate() {
                    let d = (j as i64 - self.nt as i64 - ti).unsigned_abs() as usize;
                    if d < kernel.len() {
                        *slot += dq * kernel[d];
                    }
                }
                if foreign[i] > 0.0 {
                    if !overlap {
                        mixed.iter_mut().for_each(|b| *b = 0.0);
                        overlap = true;
                    }
                    for (j, slot) in mixed.iter_mut().enumerate() {
                        let d = (j as i64 - self.nt as i64 - ti).unsigned_abs() as usize;
                        if d < kernel.len() {
                            *slot += dq_mixed * kernel[d];
                        }
                    }
                }
            }
            for (pt, acc) in self.pts.iter().zip(streak.iter_mut()) {
                *acc += interp(&filtered, self.nt, pt[0] * cos + pt[1] * sin);
            }
            if overlap {
                for (pt, acc) in self.pts.iter().zip(still.iter_mut()) {
                    *acc += interp(&mixed, self.nt, pt[0] * cos + pt[1] * sin);
                }
            }
        }
        let scale = PI / VIEWS as f64;
        for ((s, q), f) in streak
            .iter_mut()
            .zip(still.iter_mut())
            .zip(&self.foreign_streak)
        {
            *s = *s * scale + f;
            *q = *q * scale + f;
        }
        let sigma = params.sigma_xy;
        let inv = 1.0 / (2.0 * sigma * sigma);
        let norm = CELL_MM * CELL_MM * inv / PI;
        let cut = (4.5 * sigma).powi(2);
        let near_pts = self.near_radii * TEMPLATE_ANGLES;
        let mut metal = vec![0.0; self.pts.len()];
        for (pt, slot) in self.pts.iter().zip(metal.iter_mut()).take(near_pts) {
            let mut acc = 0.0;
            for (cell, m) in self.cells.iter().zip(&mu) {
                if *m > 0.0 {
                    let d2 = (pt[0] - cell.x).powi(2) + (pt[1] - cell.y).powi(2);
                    if d2 < cut {
                        acc += m * (-d2 * inv).exp();
                    }
                }
            }
            *slot = acc * norm;
        }
        (streak, metal, still)
    }

    fn band_harmonics(&self, image: &[f64]) -> Harmonics {
        let mut out = zero_harmonics();
        let mut offset = 0;
        for (band, count) in [self.near_radii, self.far_radii].into_iter().enumerate() {
            if count == 0 {
                continue;
            }
            let mut profile = vec![0.0; TEMPLATE_ANGLES];
            for r in 0..count {
                for (j, p) in profile.iter_mut().enumerate() {
                    *p += image[offset + r * TEMPLATE_ANGLES + j];
                }
            }
            profile.iter_mut().for_each(|p| *p /= count as f64);
            out[band] = harmonics_of(&profile);
            offset += count * TEMPLATE_ANGLES;
        }
        out
    }

    pub fn template(
        &self,
        lm: &LeadModel<'_>,
        theta_deg: f64,
        shift_mm: f64,
        params: &ModelParams,
        kernel: &[f64],
    ) -> (Harmonics, Harmonics, Harmonics) {
        let (streak, metal, still) = self.images(lm, theta_deg, shift_mm, params, kernel);
        (
            self.band_harmonics(&streak),
            self.band_harmonics(&metal),
            self.band_harmonics(&still),
        )
    }
}

pub fn kernel_len_for(foreign_reach_mm: f64) -> usize {
    ((foreign_reach_mm + 2.0 * GRID_HALF_MM + 4.0) / BIN_MM).ceil() as usize
}

pub fn observed_harmonics(
    ct: &Ct<'_>,
    frame: &LeadFrame,
    s: f64,
    bands: &Bands,
) -> (Harmonics, [f64; 2]) {
    const ANGLES: usize = 360;
    let centre = frame.axis_point(s);
    let dirs: Vec<[f64; 3]> = (0..ANGLES)
        .map(|j| frame.slice_direction((j as f64).to_radians(), ct.n))
        .collect();
    let mut out = zero_harmonics();
    let mut means = [0.0; 2];
    for (band, radii) in [&bands.near, &bands.far].into_iter().enumerate() {
        if radii.is_empty() {
            continue;
        }
        let profile: Vec<f64> = dirs
            .iter()
            .map(|d| {
                radii
                    .iter()
                    .map(|&rho| ct.sample(add3(centre, scale3(*d, rho))))
                    .sum::<f64>()
                    / radii.len() as f64
            })
            .collect();
        means[band] = profile.iter().sum::<f64>() / ANGLES as f64;
        out[band] = harmonics_of(&profile);
    }
    (out, means)
}

#[cfg(test)]
mod tests {
    use super::super::calib::bands;
    use super::super::cues::{profile_cue, SliceTemplates};
    use super::super::geom::wrap180;
    use super::super::posterior;
    use super::*;
    use crate::electrode_by_name;
    use ndarray::Array3;

    const P: ModelParams = ModelParams {
        sigma_xy: 0.5,
        sigma_n: 0.4,
        p_sat: 0.5,
    };

    fn templates(
        u: [f64; 3],
        s: f64,
        foreign: &[[f64; 2]],
        thetas: &[f64],
    ) -> Vec<(Harmonics, Harmonics, Harmonics)> {
        let data = Array3::<f64>::zeros((4, 4, 4));
        let mut aff = [[0.0; 4]; 4];
        for (i, row) in aff.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        let ct = Ct::new(&data, &aff).unwrap();
        let frame = LeadFrame::new([0.0; 3], u);
        let model = electrode_by_name("Medtronic B33005").unwrap();
        let lm = LeadModel::new(model).unwrap();
        let b = bands(lm.r_out);
        let reach = foreign.iter().map(|p| p[0].hypot(p[1])).fold(0.0, f64::max);
        let kernel = ramp_kernel(P.sigma_xy, kernel_len_for(reach));
        let slice = SliceModel::new(&ct, &frame, &lm, s, foreign, &b, &P, &kernel);
        thetas
            .iter()
            .map(|t| slice.template(&lm, *t, 0.0, &P, &kernel))
            .collect()
    }

    fn largest(t: &Harmonics) -> f64 {
        t.iter().flatten().map(|c| c.norm()).fold(0.0, f64::max)
    }

    #[test]
    fn a_ring_contact_gives_no_angular_harmonic_and_ignores_the_roll() {
        let up = [0.0, 0.0, 1.0];
        let ring = templates(up, 0.0, &[], &[0.0, 40.0]);
        let star = templates(up, 2.0, &[], &[0.0]);
        let scale = largest(&star[0].1);
        assert!(scale > 0.0);
        assert!(largest(&ring[0].0) < 0.05 * largest(&star[0].0));
        assert!(largest(&ring[0].1) < 0.05 * scale);
        for band in 0..2 {
            for h in 0..HARMONICS {
                assert!((ring[0].0[band][h] - ring[1].0[band][h]).norm() < 0.01 * scale);
                assert!((ring[0].1[band][h] - ring[1].1[band][h]).norm() < 0.01 * scale);
            }
        }
    }

    #[test]
    fn a_three_fold_level_gives_harmonics_three_and_six_only() {
        let star = templates([0.0, 0.0, 1.0], 2.0, &[], &[15.0]);
        for image in [&star[0].0, &star[0].1] {
            for band in image {
                let main = band[2].norm().max(band[5].norm());
                for (h, value) in band.iter().enumerate() {
                    if h != 2 && h != 5 {
                        assert!(
                            value.norm() <= 0.1 * main + 1e-12,
                            "h{} {}",
                            h + 1,
                            value.norm()
                        );
                    }
                }
            }
        }
        let phase = -star[0].1[0][2].arg().to_degrees() / 3.0;
        assert!(wrap180(3.0 * (phase - 15.0)).abs() < 6.0, "{phase}");
    }

    #[test]
    fn a_wire_beside_a_ring_gives_a_dark_band_along_the_joining_line() {
        let wire = [[10.0, 0.0]];
        let t = templates([0.0, 0.0, 1.0], 0.0, &wire, &[0.0]);
        let far = &t[0].0[1];
        let odd = far[0].norm().max(far[2].norm());
        assert!(far[1].norm() > 2.0 * odd);
        let bright = -far[1].arg().to_degrees() / 2.0;
        let frame = LeadFrame::new([0.0; 3], [0.0, 0.0, 1.0]);
        let (_, _, omega) = frame.cylindrical([10.0, 0.0, 0.0]);
        let across = omega.to_degrees() + 90.0;
        assert!(
            wrap180(2.0 * (bright - across)).abs() < 10.0,
            "{bright} {across}"
        );
    }

    #[test]
    fn rotated_templates_match_an_exact_computation() {
        let grid: Vec<f64> = (0..36).map(|g| g as f64 * 10.0).collect();
        for (u, s, period, truth) in [
            ([0.0, 0.0, 1.0], 2.0, 120.0, 24.0),
            ([0.0, 0.5, 0.866], 2.0, 120.0, 27.0),
            ([0.3, 0.4, 0.866], 13.6, 360.0, 22.0),
            ([0.3, 0.4, 0.866], 13.6, 360.0, 25.0),
        ] {
            let on_grid = templates(u, s, &[[9.0, 4.0]], &grid);
            let exact = templates(u, s, &[[9.0, 4.0]], &[truth]);
            let mut z = zero_harmonics();
            for band in 0..2 {
                for h in 0..HARMONICS {
                    z[band][h] = exact[0].0[band][h] + exact[0].1[band][h] * 0.7;
                }
            }
            let scale = largest(&exact[0].1).max(largest(&exact[0].0));
            let var = [[(0.02 * scale).powi(2); HARMONICS]; 2];
            let stack = SliceTemplates {
                grid_step_deg: 10.0,
                streak: on_grid.iter().map(|t| t.0).collect(),
                metal: on_grid.iter().map(|t| t.1).collect(),
                still: on_grid.iter().map(|t| t.2).collect(),
            };
            let cue = profile_cue(&[z], &[stack], &var);
            let best = posterior::analyse(&cue.ell, 0.0).best_deg;
            let miss = (best - truth + 0.5 * period).rem_euclid(period) - 0.5 * period;
            assert!(miss.abs() <= 0.2, "{u:?} {s} {best}");
        }
    }
}

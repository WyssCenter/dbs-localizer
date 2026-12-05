// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use fastwarp_core::dot3;

use super::geom::{Ct, LeadFrame};
use crate::math::{add3, scale3};

pub const PLANE_STEP_MM: f64 = 0.2;
pub const GRID_STEP_MM: f64 = 0.1;
pub const DISK_MM: f64 = 2.0;
pub const BACKGROUND_MM: [f64; 2] = [2.5, 3.5];
pub const RECENTRE_ROUNDS: usize = 2;
pub const MIN_SNR: f64 = 5.0;
pub const RUN_GAP_MM: f64 = 1.0;
pub const MAX_DEGREE: usize = 2;
pub const MIN_PLANES_PER_TERM: usize = 3;
pub const MAX_OFFSET_MM: f64 = 0.5;
pub const REJECT_SCALES: f64 = 3.0;

#[derive(Clone, Copy, Debug)]
pub struct PlaneMoment {
    pub s: f64,
    pub offset: [f64; 2],
    pub sd_mm: f64,
}

pub fn plane_moment(ct: &Ct<'_>, frame: &LeadFrame, s: f64) -> Option<PlaneMoment> {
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
    let mut c = [0.0f64; 2];
    let mut last: Option<PlaneMoment> = None;
    for _ in 0..=RECENTRE_ROUNDS {
        let ring: Vec<&(f64, f64, f64)> = pts
            .iter()
            .filter(|p| {
                let r = (p.0 - c[0]).hypot(p.1 - c[1]);
                (BACKGROUND_MM[0]..=BACKGROUND_MM[1]).contains(&r)
            })
            .collect();
        let (coef, sd) = plane_background(&ring)?;
        let mut m0 = 0.0;
        let mut m1 = [0.0; 2];
        let mut r2 = [0.0; 2];
        for p in &pts {
            let (dx, dy) = (p.0 - c[0], p.1 - c[1]);
            if dx.hypot(dy) > DISK_MM {
                continue;
            }
            let v = p.2 - (coef[0] + coef[1] * p.0 + coef[2] * p.1);
            m0 += v;
            m1[0] += v * dx;
            m1[1] += v * dy;
            r2[0] += dx * dx;
            r2[1] += dy * dy;
        }
        let noise_m0 = sd * ((r2[0] + r2[1]) / (DISK_MM * DISK_MM)).max(1.0).sqrt();
        if m0.partial_cmp(&(MIN_SNR * noise_m0)) != Some(std::cmp::Ordering::Greater) {
            return None;
        }
        let shift = [m1[0] / m0, m1[1] / m0];
        c = [c[0] + shift[0], c[1] + shift[1]];
        if c[0].hypot(c[1]) > DISK_MM {
            return None;
        }
        let sd_mm = sd * (0.5 * (r2[0] + r2[1])).sqrt() / m0;
        last = Some(PlaneMoment {
            s,
            offset: c,
            sd_mm,
        });
    }
    last
}

pub(crate) fn plane_background(ring: &[&(f64, f64, f64)]) -> Option<([f64; 3], f64)> {
    let mut keep: Vec<bool> = vec![true; ring.len()];
    let mut out = None;
    for _ in 0..2 {
        let mut g = [[0.0f64; 3]; 3];
        let mut b = [0.0f64; 3];
        let mut n = 0usize;
        for (p, k) in ring.iter().zip(&keep) {
            if !k {
                continue;
            }
            let row = [1.0, p.0, p.1];
            for a in 0..3 {
                b[a] += row[a] * p.2;
                for c in 0..3 {
                    g[a][c] += row[a] * row[c];
                }
            }
            n += 1;
        }
        if n < 8 {
            return out;
        }
        let coef = solve3(g, b)?;
        let res: Vec<f64> = ring
            .iter()
            .map(|p| p.2 - (coef[0] + coef[1] * p.0 + coef[2] * p.1))
            .collect();
        let mut abs: Vec<f64> = res
            .iter()
            .zip(&keep)
            .filter(|(_, k)| **k)
            .map(|(r, _)| r.abs())
            .collect();
        abs.sort_by(f64::total_cmp);
        let mad = 1.4826 * abs[abs.len() / 2];
        let sd = mad.max(1.0);
        out = Some((coef, sd));
        for (k, r) in keep.iter_mut().zip(&res) {
            *k = r.abs() <= 3.0 * sd;
        }
    }
    out
}

fn solve3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let pivot = (col..3).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[pivot][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in 0..3 {
            if row != col {
                let f = a[row][col] / a[col][col];
                for c in col..3 {
                    a[row][c] -= f * a[col][c];
                }
                b[row] -= f * b[col];
            }
        }
    }
    Some([b[0] / a[0][0], b[1] / a[1][1], b[2] / a[2][2]])
}

#[derive(Clone, Debug, Default)]
pub struct Component {
    pub degree: Option<usize>,
    pub coeffs: Vec<f64>,
    pub s_mean: f64,
    pub s_scale: f64,
    pub planes: usize,
    pub used: usize,
    pub runs: usize,
    pub rms_mm: f64,
}

impl Component {
    pub fn at(&self, s: f64) -> f64 {
        let t = (s - self.s_mean) / self.s_scale.max(1e-9);
        let mut out = 0.0;
        let mut power = 1.0;
        for c in &self.coeffs {
            out += c * power;
            power *= t;
        }
        out
    }
}

#[derive(Clone, Debug)]
pub struct AxisOffset {
    pub directions: [[f64; 2]; 2],
    pub components: [Component; 2],
    pub max_mm: f64,
    pub applied: bool,
}

impl AxisOffset {
    pub fn none() -> AxisOffset {
        AxisOffset {
            directions: [[1.0, 0.0], [0.0, 1.0]],
            components: [Component::default(), Component::default()],
            max_mm: 0.0,
            applied: false,
        }
    }

    pub fn fitted(&self, s: f64) -> [f64; 2] {
        let mut out = [0.0; 2];
        for (d, c) in self.directions.iter().zip(&self.components) {
            let v = c.at(s);
            out[0] += v * d[0];
            out[1] += v * d[1];
        }
        out
    }

    pub fn at(&self, s: f64) -> [f64; 2] {
        if self.applied {
            self.fitted(s)
        } else {
            [0.0; 2]
        }
    }

    pub fn plane_frame(&self, frame: &LeadFrame, s: f64) -> LeadFrame {
        let e = self.at(s);
        LeadFrame {
            h: add3(
                frame.h,
                add3(scale3(frame.a0, e[0]), scale3(frame.b0, e[1])),
            ),
            ..*frame
        }
    }

    pub fn slice_frame(&self, frame: &LeadFrame, n: [f64; 3], s0: f64) -> (LeadFrame, f64) {
        if !self.applied {
            return (*frame, s0);
        }
        let un = dot3(frame.u, n);
        if un.abs() < 1e-6 {
            return (*frame, s0);
        }
        let mut s = s0;
        for _ in 0..2 {
            let e = self.at(s);
            let d = add3(scale3(frame.a0, e[0]), scale3(frame.b0, e[1]));
            s = s0 - dot3(n, d) / un;
        }
        (self.plane_frame(frame, s), s)
    }
}

pub fn runs_of(s: &[f64]) -> usize {
    if s.is_empty() {
        return 0;
    }
    1 + s.windows(2).filter(|w| w[1] - w[0] > RUN_GAP_MM).count()
}

pub fn fit_component(samples: &[(f64, f64, f64)]) -> Component {
    let mut out = Component {
        planes: samples.len(),
        s_scale: 1.0,
        ..Component::default()
    };
    let mut sorted: Vec<f64> = samples.iter().map(|m| m.0).collect();
    sorted.sort_by(f64::total_cmp);
    out.runs = runs_of(&sorted);
    if out.runs < 2 {
        return out;
    }
    let max_degree = (out.runs - 1).min(MAX_DEGREE);
    let Some(degree) = (0..=max_degree)
        .rev()
        .find(|d| samples.len() >= MIN_PLANES_PER_TERM * (d + 1))
    else {
        return out;
    };
    let (lo, hi) = (sorted[0], sorted[sorted.len() - 1]);
    out.s_mean = 0.5 * (lo + hi);
    out.s_scale = (0.5 * (hi - lo)).max(1.0);
    let terms = degree + 1;
    let mut keep = vec![true; samples.len()];
    for round in 0..3 {
        let mut g = vec![vec![0.0; terms]; terms];
        let mut b = vec![0.0; terms];
        let mut used = 0usize;
        for (m, k) in samples.iter().zip(&keep) {
            if !k {
                continue;
            }
            let w = 1.0 / m.2.max(1e-3).powi(2);
            let t = (m.0 - out.s_mean) / out.s_scale;
            let basis: Vec<f64> = (0..terms).map(|p| t.powi(p as i32)).collect();
            for a in 0..terms {
                b[a] += w * basis[a] * m.1;
                for c in 0..terms {
                    g[a][c] += w * basis[a] * basis[c];
                }
            }
            used += 1;
        }
        if used < MIN_PLANES_PER_TERM * terms {
            out.coeffs.clear();
            return out;
        }
        let Some(x) = solve_small(&g, &b) else {
            out.coeffs.clear();
            return out;
        };
        out.coeffs = x;
        out.used = used;
        if round == 2 {
            break;
        }
        let norm: Vec<f64> = samples
            .iter()
            .map(|m| (m.1 - out.at(m.0)).abs() / m.2.max(1e-3))
            .collect();
        let mut kept: Vec<f64> = norm
            .iter()
            .zip(&keep)
            .filter(|(_, k)| **k)
            .map(|(v, _)| *v)
            .collect();
        kept.sort_by(f64::total_cmp);
        let scale = (kept[kept.len() / 2] / 0.6745).max(0.5);
        for (k, v) in keep.iter_mut().zip(&norm) {
            *k = *v <= REJECT_SCALES * scale;
        }
    }
    let mut kept_s: Vec<f64> = samples
        .iter()
        .zip(&keep)
        .filter(|(_, k)| **k)
        .map(|(m, _)| m.0)
        .collect();
    kept_s.sort_by(f64::total_cmp);
    let kept_runs = runs_of(&kept_s);
    if kept_runs.saturating_sub(1).min(MAX_DEGREE) < degree {
        let kept: Vec<(f64, f64, f64)> = samples
            .iter()
            .zip(&keep)
            .filter(|(_, k)| **k)
            .map(|(m, _)| *m)
            .collect();
        let mut refit = fit_component(&kept);
        refit.planes = samples.len();
        return refit;
    }
    out.runs = kept_runs;
    out.degree = Some(degree);
    let residuals: Vec<f64> = samples
        .iter()
        .zip(&keep)
        .filter(|(_, k)| **k)
        .map(|(m, _)| (m.1 - out.at(m.0)).powi(2))
        .collect();
    out.rms_mm = (residuals.iter().sum::<f64>() / residuals.len().max(1) as f64).sqrt();
    out
}

pub fn fit_axis_offset(
    across: &[PlaneMoment],
    along: &[PlaneMoment],
    tilt_dir: [f64; 2],
    cue_range: (f64, f64),
) -> AxisOffset {
    let perp = [-tilt_dir[1], tilt_dir[0]];
    let project = |set: &[PlaneMoment], d: [f64; 2]| -> Vec<(f64, f64, f64)> {
        set.iter()
            .map(|m| (m.s, m.offset[0] * d[0] + m.offset[1] * d[1], m.sd_mm))
            .collect()
    };
    let mut out = AxisOffset {
        directions: [tilt_dir, perp],
        components: [
            fit_component(&project(along, tilt_dir)),
            fit_component(&project(across, perp)),
        ],
        max_mm: 0.0,
        applied: false,
    };
    let steps = 50;
    out.max_mm = (0..=steps)
        .map(|i| {
            let s = cue_range.0 + (cue_range.1 - cue_range.0) * i as f64 / steps as f64;
            let f = out.fitted(s);
            f[0].hypot(f[1])
        })
        .fold(0.0, f64::max);
    out.applied = out.components.iter().any(|c| c.degree.is_some()) && out.max_mm <= MAX_OFFSET_MM;
    out
}

fn solve_small(g: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = g.len();
    let mut a: Vec<Vec<f64>> = g.to_vec();
    let mut rhs: Vec<f64> = b.to_vec();
    for col in 0..n {
        let pivot = (col..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[pivot][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, pivot);
        rhs.swap(col, pivot);
        for row in 0..n {
            if row != col {
                let f = a[row][col] / a[col][col];
                for c in col..n {
                    a[row][c] -= f * a[col][c];
                }
                rhs[row] -= f * rhs[col];
            }
        }
    }
    Some((0..n).map(|i| rhs[i] / a[i][i]).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::sub3;
    use ndarray::Array3;

    fn moments(f: impl Fn(f64) -> [f64; 2], ss: &[f64]) -> Vec<PlaneMoment> {
        ss.iter()
            .map(|&s| PlaneMoment {
                s,
                offset: f(s),
                sd_mm: 0.01,
            })
            .collect()
    }

    #[test]
    fn a_curved_axis_is_recovered_between_three_runs() {
        let curve = |s: f64| [0.002 * (s - 8.0).powi(2) - 0.05, -0.01 * s + 0.08];
        let ss: Vec<f64> = (0..10)
            .map(|i| -2.0 + 0.2 * i as f64)
            .chain((0..15).map(|i| 6.0 + 0.2 * i as f64))
            .chain((0..8).map(|i| 17.0 + 0.2 * i as f64))
            .collect();
        let m = moments(curve, &ss);
        let tilt = [0.6, 0.8];
        let fit = fit_axis_offset(&m, &m, tilt, (1.0, 15.0));
        assert_eq!(fit.components[0].degree, Some(2));
        assert_eq!(fit.components[1].runs, 3);
        assert!(fit.applied);
        for s in [1.0, 4.0, 12.0, 15.0] {
            let (got, want) = (fit.at(s), curve(s));
            assert!((got[0] - want[0]).abs() < 1e-9 && (got[1] - want[1]).abs() < 1e-9);
        }
    }

    #[test]
    fn each_component_takes_its_own_planes() {
        let ss: Vec<f64> = (0..10)
            .map(|i| 0.2 * i as f64)
            .chain((0..10).map(|i| 8.0 + 0.2 * i as f64))
            .collect();
        let across = moments(|s| [0.0, 0.01 * s], &ss);
        let along = moments(|_| [0.3, 0.0], &ss[..10]);
        let fit = fit_axis_offset(&across, &along, [1.0, 0.0], (2.0, 7.0));
        assert_eq!(fit.components[0].degree, None);
        assert_eq!(fit.components[1].degree, Some(1));
        assert!(fit.applied);
        let e = fit.at(5.0);
        assert!(e[0].abs() < 1e-12 && (e[1] - 0.05).abs() < 1e-9, "{e:?}");
    }

    #[test]
    fn one_run_gives_nothing_and_large_offsets_are_not_applied() {
        let one: Vec<f64> = (0..10).map(|i| 0.2 * i as f64).collect();
        let m = moments(|s| [0.01 * s, 0.0], &one);
        let none = fit_axis_offset(&m, &m, [1.0, 0.0], (2.0, 7.0));
        assert!(!none.applied);
        assert_eq!(none.at(5.0), [0.0, 0.0]);
        let two: Vec<f64> = (0..10)
            .map(|i| 0.2 * i as f64)
            .chain((0..10).map(|i| 8.0 + 0.2 * i as f64))
            .collect();
        let m = moments(|s| [0.2 * s, 0.0], &two);
        let far = fit_axis_offset(&m, &m, [1.0, 0.0], (2.0, 7.0));
        assert!(!far.applied && far.max_mm > MAX_OFFSET_MM);
        assert_eq!(far.at(5.0), [0.0, 0.0]);
    }

    #[test]
    fn an_outlying_plane_is_rejected() {
        let ss: Vec<f64> = (0..12)
            .map(|i| 0.2 * i as f64)
            .chain((0..12).map(|i| 8.0 + 0.2 * i as f64))
            .collect();
        let mut m = moments(|_| [0.1, -0.05], &ss);
        for (i, x) in m.iter_mut().enumerate() {
            x.offset[0] += if i % 2 == 0 { 0.002 } else { -0.002 };
        }
        m[3].offset = [0.9, 0.9];
        let fit = fit_axis_offset(&m, &m, [1.0, 0.0], (2.0, 7.0));
        assert!(fit.components[0].used < m.len());
        let e = fit.at(4.0);
        assert!(
            (e[0] - 0.1).abs() < 0.01 && (e[1] + 0.05).abs() < 0.01,
            "{e:?}"
        );
    }

    #[test]
    fn a_run_dropped_by_the_rejection_lowers_the_degree() {
        let mut samples = Vec::new();
        for (start, count, wild) in [(0.0, 11, false), (5.0, 11, false), (10.0, 10, true)] {
            for i in 0..count {
                let s = start + 0.2 * i as f64;
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                let v = 0.01 * s + if wild { 3.0 * sign } else { 0.0 };
                samples.push((s, v, 0.05));
            }
        }
        let c = fit_component(&samples);
        assert_eq!(c.degree, Some(1));
        assert_eq!(c.runs, 2);
        assert_eq!(c.planes, 32);
        assert_eq!(c.used, 22);
        assert!((c.at(3.0) - 0.03).abs() < 1e-6, "{}", c.at(3.0));
    }

    #[test]
    fn the_slice_frame_stays_in_its_slice() {
        let frame = LeadFrame::new([1.0, 2.0, 3.0], [0.4, 0.2, 1.0]);
        let n = [0.0, 0.0, 1.0];
        let mut off = AxisOffset::none();
        off.components[0].coeffs = vec![0.2];
        off.components[1].coeffs = vec![-0.1];
        off.applied = true;
        let s0 = 5.0;
        let (local, s) = off.slice_frame(&frame, n, s0);
        let straight = frame.axis_point(s0);
        let moved = local.axis_point(s);
        assert!((dot3(n, moved) - dot3(n, straight)).abs() < 1e-12);
        let d = sub3(moved, frame.axis_point(s));
        assert!((dot3(d, frame.a0) - 0.2).abs() < 1e-12 && (dot3(d, frame.b0) + 0.1).abs() < 1e-12);
        off.components[0].coeffs = vec![0.2, 0.3];
        off.components[0].s_scale = 10.0;
        off.components[1].coeffs = vec![-0.1, -0.2];
        off.components[1].s_scale = 10.0;
        let (local, s) = off.slice_frame(&frame, n, s0);
        let moved = local.axis_point(s);
        assert!((dot3(n, moved) - dot3(n, straight)).abs() < 1e-4);
        assert!((s - s0).abs() > 1e-3);
        let d = sub3(moved, frame.axis_point(s));
        let e = off.at(s);
        assert!(
            (dot3(d, frame.a0) - e[0]).abs() < 1e-12 && (dot3(d, frame.b0) - e[1]).abs() < 1e-12
        );
    }

    #[test]
    fn the_plane_moment_finds_an_offset_rod() {
        let mut data = Array3::<f64>::from_elem((80, 80, 40), 30.0);
        let (cx, cy) = (40.0 * 0.25 + 0.15, 40.0 * 0.25 - 0.1);
        for i in 0..80 {
            for j in 0..80 {
                let (x, y) = (i as f64 * 0.25, j as f64 * 0.25);
                let r2 = (x - cx).powi(2) + (y - cy).powi(2);
                let v = 30.0 + 2500.0 * (-r2 / (2.0 * 0.5f64.powi(2))).exp();
                for k in 0..40 {
                    data[[i, j, k]] = v;
                }
            }
        }
        let aff = [
            [0.25, 0.0, 0.0, 0.0],
            [0.0, 0.25, 0.0, 0.0],
            [0.0, 0.0, 0.5, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let ct = Ct::new(&data, &aff).unwrap();
        let frame = LeadFrame::new([10.0, 10.0, 2.0], [0.0, 0.0, 1.0]);
        let m = plane_moment(&ct, &frame, 5.0).unwrap();
        let world = [
            m.offset[0] * frame.a0[0] + m.offset[1] * frame.b0[0],
            m.offset[0] * frame.a0[1] + m.offset[1] * frame.b0[1],
        ];
        assert!(
            (world[0] - 0.15).abs() < 0.01 && (world[1] + 0.1).abs() < 0.01,
            "{world:?}"
        );
    }
}

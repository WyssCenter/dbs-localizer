// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use fastwarp_core::{apply_rowmajor, dot3, invert_rowmajor, Mat4};
use ndarray::Array3;

use crate::math::{add3, cross3, norm3, scale3, sub3, unit3};
use crate::sampling::trilinear_sample_in_bounds;

pub const HU_MIN: f64 = -1024.0;
pub const HU_SCALE_MAX: f64 = 3071.0;
pub const CEILING_MIN_VOXELS: usize = 20;

pub struct Ct<'a> {
    pub data: &'a Array3<f64>,
    pub aff: Mat4,
    pub inv: Mat4,
    pub p1: [f64; 3],
    pub p2: [f64; 3],
    pub n: [f64; 3],
    pub dz: f64,
    pub tilt_deg: f64,
    pub pixel: [f64; 2],
    pub hu_max: f64,
    pub ceiling: Option<f64>,
    pub ceiling_voxels: usize,
}

fn column(aff: &Mat4, c: usize) -> [f64; 3] {
    [aff[0][c], aff[1][c], aff[2][c]]
}

impl<'a> Ct<'a> {
    pub fn new(data: &'a Array3<f64>, aff: &Mat4) -> Option<Ct<'a>> {
        let inv = invert_rowmajor(aff)?;
        let (c1, c2, c3) = (column(aff, 0), column(aff, 1), column(aff, 2));
        let p1 = unit3(c1);
        let n_raw = cross3(c1, c2);
        if norm3(n_raw) < 1e-12 || norm3(c3) < 1e-12 {
            return None;
        }
        let mut n = unit3(n_raw);
        if dot3(n, c3) < 0.0 {
            n = scale3(n, -1.0);
        }
        let p2 = cross3(n, p1);
        let dz = dot3(c3, n).abs();
        let tilt_deg = dot3(unit3(c3), n).abs().min(1.0).acos().to_degrees();
        let top = data.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let ceiling_voxels = if top.is_finite() {
            data.iter().filter(|v| **v >= top - 0.5).count()
        } else {
            0
        };
        let ceiling = (ceiling_voxels >= CEILING_MIN_VOXELS).then_some(top);
        let hu_max = if top.is_finite() && top > HU_SCALE_MAX {
            top
        } else {
            HU_SCALE_MAX
        };
        Some(Ct {
            data,
            aff: *aff,
            inv,
            p1,
            p2,
            n,
            dz,
            tilt_deg,
            pixel: [norm3(c1), norm3(c2)],
            hu_max,
            ceiling,
            ceiling_voxels,
        })
    }

    pub fn sample(&self, p: [f64; 3]) -> f64 {
        let v = trilinear_sample_in_bounds(self.data, apply_rowmajor(&self.inv, p));
        if v.is_nan() {
            HU_MIN
        } else {
            v.clamp(HU_MIN, self.hu_max)
        }
    }

    pub fn at_ceiling(&self, p: [f64; 3]) -> bool {
        let Some(ceiling) = self.ceiling else {
            return false;
        };
        let ijk = apply_rowmajor(&self.inv, p);
        let (ni, nj, nk) = self.data.dim();
        let index = |v: f64, n: usize| {
            let r = v.round();
            (r >= 0.0 && r <= n as f64 - 1.0).then_some(r as usize)
        };
        match (index(ijk[0], ni), index(ijk[1], nj), index(ijk[2], nk)) {
            (Some(i), Some(j), Some(k)) => self.data[[i, j, k]] >= ceiling - 0.5,
            _ => false,
        }
    }

    pub fn censor_level(&self) -> f64 {
        self.hu_max - 1.0
    }

    pub fn slice_rate(&self, u: [f64; 3]) -> f64 {
        self.inv[2][0] * u[0] + self.inv[2][1] * u[1] + self.inv[2][2] * u[2]
    }

    pub fn slice_coord(&self, p: [f64; 3]) -> f64 {
        apply_rowmajor(&self.inv, p)[2]
    }

    pub fn border_margin_mm(&self, p: [f64; 3]) -> f64 {
        let ijk = apply_rowmajor(&self.inv, p);
        let dims = self.data.dim();
        let mi = ijk[0].min(dims.0 as f64 - 1.0 - ijk[0]) * self.pixel[0];
        let mj = ijk[1].min(dims.1 as f64 - 1.0 - ijk[1]) * self.pixel[1];
        mi.min(mj)
    }

    pub fn needed_margin_mm(&self, rho_max_mm: f64, u: [f64; 3]) -> f64 {
        let cos_alpha = dot3(unit3(u), self.n).abs().clamp(0.05, 1.0);
        rho_max_mm / cos_alpha + self.pixel[0].max(self.pixel[1])
    }

    pub fn holds(&self, p: [f64; 3]) -> bool {
        let ijk = apply_rowmajor(&self.inv, p);
        let dims = self.data.dim();
        let top = [dims.0, dims.1, dims.2];
        (0..3).all(|a| ijk[a] >= 0.0 && ijk[a] <= top[a] as f64 - 1.0)
    }

    pub fn holds_square(&self, centre: [f64; 3], a: [f64; 3], b: [f64; 3], half_mm: f64) -> bool {
        let reach = half_mm + self.pixel[0].max(self.pixel[1]);
        [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)]
            .iter()
            .all(|(x, y)| {
                self.holds(add3(
                    centre,
                    add3(scale3(a, x * reach), scale3(b, y * reach)),
                ))
            })
    }

    pub fn voxel_world(&self, i: usize, j: usize, k: usize) -> [f64; 3] {
        apply_rowmajor(&self.aff, [i as f64, j as f64, k as f64])
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LeadFrame {
    pub h: [f64; 3],
    pub u: [f64; 3],
    pub a0: [f64; 3],
    pub b0: [f64; 3],
}

impl LeadFrame {
    pub fn new(h: [f64; 3], u: [f64; 3]) -> LeadFrame {
        let u = unit3(u);
        let project = |a: [f64; 3]| sub3(a, scale3(u, dot3(a, u)));
        let mut a = project([0.0, 1.0, 0.0]);
        if norm3(a) < 1e-6 {
            a = project([1.0, 0.0, 0.0]);
        }
        let a0 = unit3(a);
        LeadFrame {
            h,
            u,
            a0,
            b0: cross3(u, a0),
        }
    }

    pub fn w(&self, omega_rad: f64) -> [f64; 3] {
        let (s, c) = omega_rad.sin_cos();
        add3(scale3(self.a0, c), scale3(self.b0, s))
    }

    pub fn axis_point(&self, s: f64) -> [f64; 3] {
        add3(self.h, scale3(self.u, s))
    }

    pub fn cylindrical(&self, p: [f64; 3]) -> (f64, f64, f64) {
        let d = sub3(p, self.h);
        let s = dot3(d, self.u);
        let (x, y) = (dot3(d, self.a0), dot3(d, self.b0));
        (s, x.hypot(y), y.atan2(x))
    }

    pub fn slice_direction(&self, omega_rad: f64, n: [f64; 3]) -> [f64; 3] {
        let w = self.w(omega_rad);
        let un = dot3(self.u, n);
        sub3(w, scale3(self.u, dot3(w, n) / un))
    }
}

pub fn wrap180(deg: f64) -> f64 {
    let d = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if d <= -180.0 {
        d + 360.0
    } else {
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lead_frame_of_a_vertical_lead_is_anterior_then_left() {
        let f = LeadFrame::new([0.0; 3], [0.0, 0.0, 1.0]);
        assert!(norm3(sub3(f.a0, [0.0, 1.0, 0.0])) < 1e-12);
        assert!(norm3(sub3(f.b0, [-1.0, 0.0, 0.0])) < 1e-12);
        let w = f.w(30f64.to_radians());
        assert!((crate::orientation::roll_from_anterior_deg(f.u, w) - 30.0).abs() < 1e-9);
        assert!((crate::orientation::roll_azimuth_deg(w).unwrap() - 30.0).abs() < 1e-9);
    }

    #[test]
    fn lead_frame_falls_back_when_the_lead_points_anterior() {
        let f = LeadFrame::new([0.0; 3], [0.0, 1.0, 0.0]);
        assert!(norm3(sub3(f.a0, [1.0, 0.0, 0.0])) < 1e-12);
        assert!((dot3(cross3(f.a0, f.b0), f.u) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn theta_equals_the_roll_from_anterior_for_tilted_and_mirrored_leads() {
        for u in [[0.2, 0.3, 1.0], [-0.2, 0.3, 1.0], [0.5, -0.1, 0.8]] {
            let f = LeadFrame::new([1.0, 2.0, 3.0], u);
            for theta in [-170.0, -40.0, 0.0, 25.0, 180.0] {
                let w = f.w(f64::to_radians(theta));
                let got = crate::orientation::roll_from_anterior_deg(f.u, w);
                assert!(wrap180(got - theta).abs() < 1e-9, "{u:?} {theta} {got}");
            }
        }
        let right = LeadFrame::new([0.0; 3], [0.2, 0.3, 1.0]);
        let left = LeadFrame::new([0.0; 3], [-0.2, 0.3, 1.0]);
        let (wr, wl) = (right.w(0.7), left.w(-0.7));
        assert!(norm3(sub3([-wr[0], wr[1], wr[2]], wl)) < 1e-12);
    }

    #[test]
    fn cylindrical_inverts_the_frame() {
        let f = LeadFrame::new([1.0, -2.0, 0.5], [0.1, 0.2, 1.0]);
        let p = add3(f.axis_point(3.0), scale3(f.w(1.1), 0.7));
        let (s, r, om) = f.cylindrical(p);
        assert!((s - 3.0).abs() < 1e-12 && (r - 0.7).abs() < 1e-12 && (om - 1.1).abs() < 1e-12);
    }

    #[test]
    fn slice_direction_lies_in_the_slice_and_projects_back() {
        let f = LeadFrame::new([0.0; 3], [0.3, 0.1, 1.0]);
        let n = [0.0, 0.0, 1.0];
        let d = f.slice_direction(0.4, n);
        assert!(dot3(d, n).abs() < 1e-12);
        let back = sub3(d, scale3(f.u, dot3(d, f.u)));
        assert!(norm3(sub3(back, f.w(0.4))) < 1e-12);
    }

    #[test]
    fn a_plateau_at_the_top_value_is_the_ceiling() {
        let eye = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let mut data = Array3::<f64>::zeros((6, 6, 6));
        data[[1, 1, 1]] = 3071.0;
        let ct = Ct::new(&data, &eye).unwrap();
        assert_eq!(ct.ceiling, None);
        assert!(!ct.at_ceiling([1.0, 1.0, 1.0]));
        for i in 0..CEILING_MIN_VOXELS {
            data[[i % 6, (i / 6) % 6, 3]] = 3071.0;
        }
        let ct = Ct::new(&data, &eye).unwrap();
        assert_eq!(ct.ceiling, Some(3071.0));
        assert!(ct.at_ceiling([0.2, 0.1, 2.8]));
        assert!(!ct.at_ceiling([5.0, 5.0, 5.0]));
        assert!(!ct.at_ceiling([-3.0, 0.0, 3.0]));
    }

    #[test]
    fn slice_normal_spacing_and_tilt_follow_the_affine() {
        let data = Array3::<f64>::zeros((4, 4, 4));
        let shear = 15f64.to_radians().tan();
        let aff = [
            [0.5, 0.0, 0.0, 0.0],
            [0.0, 0.5, shear, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let ct = Ct::new(&data, &aff).unwrap();
        assert!(norm3(sub3(ct.n, [0.0, 0.0, 1.0])) < 1e-12);
        assert!((ct.dz - 1.0).abs() < 1e-12);
        assert!((ct.tilt_deg - 15.0).abs() < 1e-9);
        assert_eq!(ct.hu_max, HU_SCALE_MAX);
    }
}

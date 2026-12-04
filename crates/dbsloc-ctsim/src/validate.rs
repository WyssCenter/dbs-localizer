// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use serde::Serialize;

use crate::error::Result;
use crate::geometry::{GeometryOverrides, LeadGeometry, LeadModel, Perturbation};
use crate::phantom::{Body, LeadInstance, LeadVolume, Phantom, Region};
use crate::physics::Material;
use crate::recon::Kernel;
use crate::scanner::{scan, HuVolume, Protocol, SlabPlan};

#[derive(Clone, Debug, Serialize)]
pub struct Check {
    pub name: String,
    pub measured: f64,
    pub target: f64,
    pub limit: String,
    pub unit: String,
    /// `None` for report-only checks.
    pub pass: Option<bool>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub protocol: Protocol,
    pub checks: Vec<Check>,
}

impl Report {
    pub fn passed(&self) -> bool {
        self.checks.iter().all(|c| c.pass != Some(false))
    }

    pub fn markdown(&self) -> String {
        let mut s =
            String::from("| Check | Measured | Target | Limit | Result |\n|---|---|---|---|---|\n");
        for c in &self.checks {
            let r = match c.pass {
                Some(true) => "pass",
                Some(false) => "FAIL",
                None => "report",
            };
            s.push_str(&format!(
                "| {} | {:.3} {} | {:.3} {} | {} | {} |\n",
                c.name, c.measured, c.unit, c.target, c.unit, c.limit, r
            ));
        }
        s
    }
}

fn water_cylinder() -> Vec<Region> {
    vec![Region {
        body: Body::Cylinder {
            centre: [0.0; 3],
            axis: [0.0, 0.0, 1.0],
            radius: 100.0,
            half_length: 100.0,
        },
        material: Material::Water,
    }]
}

fn plan(p: &Protocol, centre: [f64; 2], size: [f64; 2]) -> SlabPlan {
    let nx = (size[0] / p.pixel_mm).round() as usize;
    let ny = (size[1] / p.pixel_mm).round() as usize;
    SlabPlan {
        z0: 0.0,
        slices: 1,
        x_lo: centre[0] - 0.5 * (nx as f64 - 1.0) * p.pixel_mm,
        y_lo: centre[1] - 0.5 * (ny as f64 - 1.0) * p.pixel_mm,
        nx,
        ny,
    }
}

fn pixels<'a>(
    v: &'a HuVolume,
    pl: &SlabPlan,
    px: f64,
) -> impl Iterator<Item = (f64, f64, f64)> + 'a {
    let (x0, y0, nx) = (pl.x_lo, pl.y_lo, pl.nx);
    v.hu.iter().enumerate().map(move |(i, h)| {
        (
            x0 + (i % nx) as f64 * px,
            y0 + (i / nx) as f64 * px,
            f64::from(*h),
        )
    })
}

fn mean(xs: impl Iterator<Item = f64>) -> f64 {
    let (s, n) = xs.fold((0.0, 0usize), |(s, n), x| (s + x, n + 1));
    if n == 0 {
        f64::NAN
    } else {
        s / n as f64
    }
}

/// Width at half maximum of a sampled profile above `base`, by linear interpolation
/// outward from the peak.
pub fn fwhm(xs: &[f64], ys: &[f64], base: f64) -> f64 {
    let Some((ip, peak)) = ys
        .iter()
        .enumerate()
        .map(|(i, y)| (i, y - base))
        .max_by(|a, b| a.1.total_cmp(&b.1))
    else {
        return f64::NAN;
    };
    let half = 0.5 * peak;
    let cross = |range: Box<dyn Iterator<Item = usize>>| {
        let mut prev = ip;
        for i in range {
            let y = ys[i] - base;
            if y < half {
                let yp = ys[prev] - base;
                let f = (yp - half) / (yp - y);
                return Some(xs[prev] + f * (xs[i] - xs[prev]));
            }
            prev = i;
        }
        None
    };
    match (
        cross(Box::new((0..ip).rev())),
        cross(Box::new(ip + 1..ys.len())),
    ) {
        (Some(a), Some(b)) => (b - a).abs(),
        _ => f64::NAN,
    }
}

fn check(
    name: &str,
    measured: f64,
    target: f64,
    limit: String,
    unit: &str,
    pass: Option<bool>,
) -> Check {
    Check {
        name: name.into(),
        measured,
        target,
        limit,
        unit: unit.into(),
        pass,
    }
}

fn water(p: &Protocol) -> Result<Check> {
    let ph = Phantom {
        shells: water_cylinder(),
        inclusions: Vec::new(),
        leads: Vec::new(),
    };
    let pl = plan(p, [0.0, 0.0], [40.0, 40.0]);
    let v = scan(&ph, p, &pl, 101)?;
    let m = mean(
        pixels(&v, &pl, p.pixel_mm)
            .filter(|q| q.0.hypot(q.1) <= 15.0)
            .map(|q| q.2),
    );
    Ok(check(
        "water cylinder mean",
        m,
        0.0,
        "±5 HU".into(),
        "HU",
        Some(m.abs() <= 5.0),
    ))
}

/// Radius of the solid platinum rods (specs/20 §15 leaves it open). The band comes mostly from
/// photon starvation on the rays through both rods and depends steeply on the radius
/// (version 0.2 protocol: 0.45 mm −112 HU, 0.5 mm −347 HU, 0.6 mm −1084 HU; version 0.3
/// default: 0.5 mm −417 HU). Without scatter and below 0.45 mm the band turns slightly bright:
/// platinum's K edge at 78.4 keV removes the high energies first, so the beam behind thin
/// platinum gets softer. The check runs without the metal excess cap, which would hide the
/// starvation it tests.
pub const ROD_RADIUS_MM: f64 = 0.5;

fn rods(p: &Protocol, radius: f64) -> Result<Check> {
    let p = &Protocol {
        metal_excess_cap: 0.0,
        ..p.clone()
    };
    let rod = |x: f64| Region {
        body: Body::Cylinder {
            centre: [x, 0.0, 0.0],
            axis: [0.0, 0.0, 1.0],
            radius,
            half_length: 50.0,
        },
        material: Material::PtIr,
    };
    let ph = Phantom {
        shells: water_cylinder(),
        inclusions: vec![rod(-10.0), rod(10.0)],
        leads: Vec::new(),
    };
    let pl = plan(p, [0.0, 0.0], [40.0, 40.0]);
    let v = scan(&ph, p, &pl, 102)?;
    let band = mean(
        pixels(&v, &pl, p.pixel_mm)
            .filter(|q| q.1.abs() <= 0.5 && q.0.abs() <= 7.0)
            .map(|q| q.2),
    );
    let bg = mean(
        pixels(&v, &pl, p.pixel_mm)
            .filter(|q| (6.0..=10.0).contains(&q.1.abs()) && q.0.abs() <= 7.0)
            .map(|q| q.2),
    );
    let d = band - bg;
    Ok(check(
        "platinum rod pair: dark band minus background",
        d,
        -100.0,
        "≤ −100 HU, band not darker than air (−1024 HU)".into(),
        "HU",
        Some(d <= -100.0 && band >= -1024.0),
    ))
}

fn slice_profile(p: &Protocol, thickness: f64) -> Result<Check> {
    let beta: f64 = 20f64.to_radians();
    let (sb, cb) = beta.sin_cos();
    let ph = Phantom {
        shells: water_cylinder(),
        inclusions: vec![Region {
            body: Body::Cuboid {
                centre: [0.0; 3],
                axes: [[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]],
                half: [12.0, 12.0, 0.1],
            },
            material: Material::Bone,
        }],
        leads: Vec::new(),
    };
    let mut q = Protocol {
        slice_thickness_mm: thickness,
        spacing_mm: thickness,
        pixel_mm: 0.2,
        i0: None,
        ..p.clone()
    };
    if let Some(h) = q.helical.as_mut() {
        h.z_filter_mm = thickness;
    }
    let pl = plan(&q, [0.0, 0.0], [24.0, 12.0]);
    let v = scan(&ph, &q, &pl, 103)?;
    let xs: Vec<f64> = (0..pl.nx)
        .map(|i| pl.x_lo + i as f64 * q.pixel_mm)
        .collect();
    let ys: Vec<f64> = (0..pl.nx)
        .map(|i| {
            mean((0..pl.ny).filter_map(|j| {
                let y = pl.y_lo + j as f64 * q.pixel_mm;
                (y.abs() <= 4.0).then(|| f64::from(v.get(i, j, 0)))
            }))
        })
        .collect();
    let base = mean(
        xs.iter()
            .zip(ys.iter())
            .filter(|(x, _)| (8.5..=10.5).contains(&x.abs()))
            .map(|(_, y)| *y),
    );
    let m = fwhm(&xs, &ys, base) * beta.tan();
    if q.helical.is_some() {
        return Ok(check(
            &format!("slice profile FWHM, tilted plate, {thickness} mm nominal"),
            m,
            thickness,
            "0.9-1.5 × thickness".into(),
            "mm",
            Some((0.9 * thickness..=1.5 * thickness).contains(&m)),
        ));
    }
    let target = q.profile_fwhm_mm();
    Ok(check(
        &format!("slice profile FWHM, tilted plate, {thickness} mm nominal"),
        m,
        target,
        "±10 %".into(),
        "mm",
        Some((m - target).abs() <= 0.10 * target),
    ))
}

/// MTF the reconstruction should have at the isocentre: window, detector aperture samples,
/// detector blur and the linear interpolation of the back projection.
pub fn predicted_mtf(p: &Protocol, f: f64) -> f64 {
    let ds = p.iso_channel_mm();
    let nyq = 0.5 / ds;
    let a = p.aperture_samples.max(1);
    let aperture = (0..a)
        .map(|k| {
            (std::f64::consts::TAU * f * (k as f64 - 0.5 * (a as f64 - 1.0)) * ds / a as f64).cos()
        })
        .sum::<f64>()
        / a as f64;
    let w = crate::scanner::blur_weights(p.blur_channels());
    let r = (w.len() / 2) as f64;
    let blur = w
        .iter()
        .enumerate()
        .map(|(k, wk)| wk * (std::f64::consts::TAU * f * (k as f64 - r) * ds).cos())
        .sum::<f64>()
        / w.iter().sum::<f64>();
    let x = std::f64::consts::PI * f * ds;
    let sinc = if x.abs() < 1e-12 { 1.0 } else { x.sin() / x };
    p.kernel.window(f / nyq) * aperture.abs() * blur * sinc * sinc
}

fn f50(mtf: impl Fn(f64) -> f64) -> f64 {
    let mut prev = (0.0, 1.0);
    for i in 1..4000 {
        let f = i as f64 * 0.0005;
        let m = mtf(f);
        if m < 0.5 {
            return prev.0 + (prev.1 - 0.5) / (prev.1 - m) * (f - prev.0);
        }
        prev = (f, m);
    }
    f64::NAN
}

pub fn bone_edge(p: &Protocol, kernel: Kernel) -> Result<Check> {
    let radius = 8.0;
    let ph = Phantom {
        shells: water_cylinder(),
        inclusions: vec![Region {
            body: Body::Cylinder {
                centre: [0.0; 3],
                axis: [0.0, 0.0, 1.0],
                radius,
                half_length: 60.0,
            },
            material: Material::Bone,
        }],
        leads: Vec::new(),
    };
    let q = Protocol {
        kernel,
        pixel_mm: 0.1,
        i0: None,
        ..p.clone()
    };
    let pl = plan(&q, [0.0, 0.0], [2.0 * radius + 8.0, 2.0 * radius + 8.0]);
    let v = scan(&ph, &q, &pl, 104)?;
    let bin = 0.05;
    let half_n = 80usize;
    let mut sum = vec![0.0; 2 * half_n];
    let mut cnt = vec![0usize; 2 * half_n];
    for (x, y, h) in pixels(&v, &pl, q.pixel_mm) {
        let s = radius - x.hypot(y);
        let k = (s / bin).floor() + half_n as f64;
        if k >= 0.0 && (k as usize) < 2 * half_n {
            sum[k as usize] += h;
            cnt[k as usize] += 1;
        }
    }
    let esf: Vec<f64> = sum
        .iter()
        .zip(cnt.iter())
        .map(|(s, n)| s / (*n).max(1) as f64)
        .collect();
    let lsf: Vec<f64> = esf.windows(2).map(|w| w[1] - w[0]).collect();
    let n = lsf.len() as f64;
    let lsf: Vec<f64> = lsf
        .iter()
        .enumerate()
        .map(|(i, v)| v * (0.5 - 0.5 * (std::f64::consts::TAU * (i as f64 + 0.5) / n).cos()))
        .collect();
    let dc: f64 = lsf.iter().sum();
    let measured_mtf = |f: f64| {
        let (mut re, mut im) = (0.0, 0.0);
        for (i, v) in lsf.iter().enumerate() {
            let a = std::f64::consts::TAU * f * i as f64 * bin;
            re += v * a.cos();
            im -= v * a.sin();
        }
        re.hypot(im) / dc.abs()
    };
    let m = f50(measured_mtf);
    let target = f50(|f| predicted_mtf(&q, f));
    Ok(check(
        &format!("bone edge: 50 % MTF, kernel {}", kernel.dicom_name()),
        m,
        target,
        "±15 %".into(),
        "1/mm",
        Some((m - target).abs() <= 0.15 * target),
    ))
}

fn blooming(p: &Protocol) -> Result<Vec<Check>> {
    let geom = LeadGeometry::build(
        LeadModel::Medtronic3389,
        &Perturbation::default(),
        &GeometryOverrides::default(),
    );
    let level = &geom.levels[1];
    let apex_z = -0.5 * (level.z0 + level.z1);
    let volume = LeadVolume::build(&geom, 20.0, crate::case::LEAD_VOXEL_MM);
    let ph = Phantom {
        shells: water_cylinder(),
        inclusions: Vec::new(),
        leads: vec![LeadInstance {
            geom,
            volume,
            origin: [0.0, 0.0, apex_z],
            ex: [1.0, 0.0, 0.0],
            ey: [0.0, 1.0, 0.0],
            ez: [0.0, 0.0, 1.0],
        }],
    };
    let pl = plan(p, [0.0, 0.0], [16.0, 16.0]);
    let v = scan(&ph, p, &pl, 105)?;
    let mid = pl.ny / 2;
    let xs: Vec<f64> = (0..pl.nx)
        .map(|i| pl.x_lo + i as f64 * p.pixel_mm)
        .collect();
    let row = |clamp: bool| -> Vec<f64> {
        (0..pl.nx)
            .map(|i| {
                let h = mean((mid.saturating_sub(1)..=mid + 1).map(|j| f64::from(v.get(i, j, 0))));
                if clamp {
                    h.clamp(-1024.0, 3071.0)
                } else {
                    h
                }
            })
            .collect()
    };
    let mut out = Vec::new();
    for (clamp, label) in [(true, "stored scale"), (false, "unclamped")] {
        let ys = row(clamp);
        let w = fwhm(&xs, &ys, 0.0);
        out.push(check(
            &format!("ring contact blooming FWHM ({label}), 1.27 mm lead"),
            w,
            1.27,
            "report only".into(),
            "mm",
            None,
        ));
    }
    Ok(out)
}

/// The self-validation of specs/20 §15 on protocol `p` (one slice per phantom).
pub fn run(p: &Protocol) -> Result<Report> {
    let mut checks = vec![water(p)?, rods(p, ROD_RADIUS_MM)?];
    for t in [1.0, 2.0] {
        checks.push(slice_profile(p, t)?);
    }
    for k in [Kernel::Soft, Kernel::Standard, Kernel::Bone] {
        checks.push(bone_edge(p, k)?);
    }
    checks.extend(blooming(p)?);
    Ok(Report {
        protocol: p.clone(),
        checks,
    })
}

/// The checks of a helical protocol (specs/20 §15 *Helical acquisition*): water, and the slice
/// profile with a z-filter of the slice thickness, whose FWHM lies between 0.9 and 1.5 times the
/// thickness (the rectangle widens the profile of the rows and the interpolation).
pub fn run_helical(p: &Protocol) -> Result<Report> {
    let mut checks = vec![water(p)?];
    for t in [1.0, 2.0] {
        checks.push(slice_profile(p, t)?);
    }
    Ok(Report {
        protocol: p.clone(),
        checks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwhm_of_a_triangle() {
        let xs: Vec<f64> = (0..21).map(|i| i as f64 - 10.0).collect();
        let ys: Vec<f64> = xs.iter().map(|x| (4.0 - x.abs()).max(0.0)).collect();
        assert!((fwhm(&xs, &ys, 0.0) - 4.0).abs() < 1e-12);
    }
}

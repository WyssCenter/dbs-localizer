// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use rayon::prelude::*;
use serde::Serialize;

use crate::geometry::LeadGeometry;
use crate::physics::{Material, Paths};
use crate::vec3::{dot, sub, V3};

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Body {
    Ellipsoid {
        centre: V3,
        semi: V3,
    },
    Cylinder {
        centre: V3,
        axis: V3,
        radius: f64,
        half_length: f64,
    },
    Cuboid {
        centre: V3,
        axes: [V3; 3],
        half: V3,
    },
}

fn slab(o: f64, d: f64, lo: f64, hi: f64) -> Option<(f64, f64)> {
    if d.abs() < 1e-15 {
        return (lo..=hi)
            .contains(&o)
            .then_some((f64::NEG_INFINITY, f64::INFINITY));
    }
    let a = (lo - o) / d;
    let b = (hi - o) / d;
    Some((a.min(b), a.max(b)))
}

fn meet(a: Option<(f64, f64)>, b: Option<(f64, f64)>) -> Option<(f64, f64)> {
    let (a, b) = (a?, b?);
    let lo = a.0.max(b.0);
    let hi = a.1.min(b.1);
    (hi > lo).then_some((lo, hi))
}

fn quadratic(a: f64, b: f64, c: f64) -> Option<(f64, f64)> {
    if a < 1e-15 {
        return (c <= 0.0).then_some((f64::NEG_INFINITY, f64::INFINITY));
    }
    let disc = b * b - 4.0 * a * c;
    if disc <= 0.0 {
        return None;
    }
    let s = disc.sqrt();
    Some(((-b - s) / (2.0 * a), (-b + s) / (2.0 * a)))
}

impl Body {
    /// Parameter interval of the line `o + t d` (`d` unit) inside the body.
    pub fn interval(&self, o: V3, d: V3) -> Option<(f64, f64)> {
        match self {
            Body::Ellipsoid { centre, semi } => {
                let q = [
                    (o[0] - centre[0]) / semi[0],
                    (o[1] - centre[1]) / semi[1],
                    (o[2] - centre[2]) / semi[2],
                ];
                let e = [d[0] / semi[0], d[1] / semi[1], d[2] / semi[2]];
                quadratic(dot(e, e), 2.0 * dot(q, e), dot(q, q) - 1.0)
            }
            Body::Cylinder {
                centre,
                axis,
                radius,
                half_length,
            } => {
                let rel = sub(o, *centre);
                let along = dot(rel, *axis);
                let dax = dot(d, *axis);
                let rp = [
                    rel[0] - along * axis[0],
                    rel[1] - along * axis[1],
                    rel[2] - along * axis[2],
                ];
                let dp = [
                    d[0] - dax * axis[0],
                    d[1] - dax * axis[1],
                    d[2] - dax * axis[2],
                ];
                let radial = quadratic(
                    dot(dp, dp),
                    2.0 * dot(rp, dp),
                    dot(rp, rp) - radius * radius,
                );
                meet(radial, slab(along, dax, -half_length, *half_length))
            }
            Body::Cuboid { centre, axes, half } => {
                let rel = sub(o, *centre);
                let mut acc = Some((f64::NEG_INFINITY, f64::INFINITY));
                for k in 0..3 {
                    acc = meet(
                        acc,
                        slab(dot(rel, axes[k]), dot(d, axes[k]), -half[k], half[k]),
                    );
                }
                acc
            }
        }
    }

    /// Whether the line passes within about `margin` of the body (the body grown by `margin`).
    pub fn near(&self, o: V3, d: V3, margin: f64) -> bool {
        let grown = match self {
            Body::Ellipsoid { centre, semi } => Body::Ellipsoid {
                centre: *centre,
                semi: semi.map(|s| s + margin),
            },
            Body::Cylinder {
                centre,
                axis,
                radius,
                half_length,
            } => Body::Cylinder {
                centre: *centre,
                axis: *axis,
                radius: radius + margin,
                half_length: half_length + margin,
            },
            Body::Cuboid { centre, axes, half } => Body::Cuboid {
                centre: *centre,
                axes: *axes,
                half: half.map(|h| h + margin),
            },
        };
        grown.interval(o, d).is_some()
    }

    pub fn chord(&self, o: V3, d: V3) -> f64 {
        self.interval(o, d).map_or(0.0, |(a, b)| b - a)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Region {
    pub body: Body,
    pub material: Material,
}

/// Material codes of `LeadGeometry::material_at` sampled on a regular grid in the lead frame.
pub struct LeadVolume {
    pub h: f64,
    pub half: f64,
    pub n: usize,
    pub nz: usize,
    pub length: f64,
    data: Vec<u8>,
}

impl LeadVolume {
    pub fn build(geom: &LeadGeometry, length: f64, h: f64) -> Self {
        let half = geom.radius;
        let n = (2.0 * half / h).ceil() as usize;
        let nz = (length / h).ceil() as usize;
        let mut data = vec![0u8; n * n * nz];
        data.par_chunks_mut(n * n)
            .enumerate()
            .for_each(|(iz, layer)| {
                let z = (iz as f64 + 0.5) * h;
                for iy in 0..n {
                    let y = -half + (iy as f64 + 0.5) * h;
                    for ix in 0..n {
                        let x = -half + (ix as f64 + 0.5) * h;
                        layer[iy * n + ix] = geom.material_at(x, y, z, length);
                    }
                }
            });
        Self {
            h,
            half,
            n,
            nz,
            length,
            data,
        }
    }

    #[inline]
    fn at(&self, x: f64, y: f64, z: f64) -> u8 {
        let fx = ((x + self.half) / self.h).floor();
        let fy = ((y + self.half) / self.h).floor();
        let fz = (z / self.h).floor();
        if fx < 0.0 || fy < 0.0 || fz < 0.0 {
            return 0;
        }
        let (ix, iy, iz) = (fx as usize, fy as usize, fz as usize);
        if ix >= self.n || iy >= self.n || iz >= self.nz {
            return 0;
        }
        self.data[(iz * self.n + iy) * self.n + ix]
    }
}

/// One lead placed in the world: model frame axes `ex`, `ey` (segment A), `ez` (proximal)
/// and the distal apex as origin.
pub struct LeadInstance {
    pub geom: LeadGeometry,
    pub volume: LeadVolume,
    pub origin: V3,
    pub ex: V3,
    pub ey: V3,
    pub ez: V3,
}

impl LeadInstance {
    fn local(&self, o: V3, d: V3) -> (V3, V3) {
        let r = sub(o, self.origin);
        (
            [dot(r, self.ex), dot(r, self.ey), dot(r, self.ez)],
            [dot(d, self.ex), dot(d, self.ey), dot(d, self.ez)],
        )
    }

    fn envelope(&self, lo: V3, ld: V3, margin: f64) -> Option<(f64, f64)> {
        let r = self.geom.radius + margin;
        let radial = quadratic(
            ld[0] * ld[0] + ld[1] * ld[1],
            2.0 * (lo[0] * ld[0] + lo[1] * ld[1]),
            lo[0] * lo[0] + lo[1] * lo[1] - r * r,
        );
        meet(
            radial,
            slab(lo[2], ld[2], -margin, self.volume.length + margin),
        )
    }

    /// Adds the lead's materials along the ray and returns the length it displaces from the
    /// host, and whether the ray passes within `margin` of the lead.
    pub fn trace(&self, o: V3, d: V3, margin: f64, paths: &mut Paths) -> (f64, bool) {
        let (lo, ld) = self.local(o, d);
        if self.envelope(lo, ld, margin).is_none() {
            return (0.0, false);
        }
        let Some((t0, t1)) = self.envelope(lo, ld, 0.0) else {
            return (0.0, true);
        };
        let step = 0.5 * self.volume.h;
        let n = ((t1 - t0) / step).ceil().max(1.0) as usize;
        let ds = (t1 - t0) / n as f64;
        let mut counts = [0usize; 4];
        for i in 0..n {
            let t = t0 + (i as f64 + 0.5) * ds;
            let m = self
                .volume
                .at(lo[0] + t * ld[0], lo[1] + t * ld[1], lo[2] + t * ld[2]);
            counts[usize::from(m.min(3))] += 1;
        }
        paths.add(Material::Polyurethane, counts[1] as f64 * ds);
        paths.add(Material::PtIr, counts[2] as f64 * ds);
        paths.add(Material::Water, counts[3] as f64 * ds);
        ((counts[1] + counts[2] + counts[3]) as f64 * ds, true)
    }
}

/// Nested shells (outermost first; the innermost is the host of inclusions and leads).
pub struct Phantom {
    pub shells: Vec<Region>,
    pub inclusions: Vec<Region>,
    pub leads: Vec<LeadInstance>,
}

impl Phantom {
    /// Path lengths along the ray, and whether it passes within `margin` of a lead or an
    /// inclusion (where the detector aperture must be integrated).
    pub fn trace(&self, o: V3, d: V3, margin: f64) -> (Paths, bool) {
        let mut p = Paths::default();
        let Some(outer) = self.shells.first() else {
            return (p, false);
        };
        let mut outer_len = outer.body.chord(o, d);
        if outer_len <= 0.0 {
            return (p, false);
        }
        let mut host = outer.material;
        for s in &self.shells[1..] {
            let l = s.body.chord(o, d);
            p.add(host, (outer_len - l).max(0.0));
            outer_len = l;
            host = s.material;
            if l <= 0.0 {
                break;
            }
        }
        p.add(host, outer_len);
        let mut detailed = false;
        if outer_len > 0.0 {
            for inc in &self.inclusions {
                if let Some((a, b)) = inc.body.interval(o, d) {
                    p.add(inc.material, b - a);
                    p.add(host, a - b);
                    detailed = true;
                } else if margin > 0.0 && inc.body.near(o, d, margin) {
                    detailed = true;
                }
            }
            for lead in &self.leads {
                let (l, near) = lead.trace(o, d, margin, &mut p);
                p.add(host, -l);
                detailed |= near;
            }
        }
        p.clamp();
        (p, detailed)
    }

    pub fn paths(&self, o: V3, d: V3) -> Paths {
        self.trace(o, d, 0.0).0
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn chords_of_simple_bodies() {
        let e = Body::Ellipsoid {
            centre: [0.0; 3],
            semi: [2.0, 3.0, 4.0],
        };
        assert!((e.chord([-10.0, 0.0, 0.0], [1.0, 0.0, 0.0]) - 4.0).abs() < 1e-12);
        let c = Body::Cylinder {
            centre: [0.0; 3],
            axis: [0.0, 0.0, 1.0],
            radius: 1.0,
            half_length: 5.0,
        };
        assert!((c.chord([-10.0, 0.0, 0.0], [1.0, 0.0, 0.0]) - 2.0).abs() < 1e-12);
        assert!((c.chord([0.0, 0.0, -10.0], [0.0, 0.0, 1.0]) - 10.0).abs() < 1e-12);
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let b = Body::Cuboid {
            centre: [0.0; 3],
            axes: [[s, s, 0.0], [-s, s, 0.0], [0.0, 0.0, 1.0]],
            half: [1.0, 1.0, 1.0],
        };
        assert!((b.chord([-10.0, 0.0, 0.0], [1.0, 0.0, 0.0]) - 2.0 * 2f64.sqrt()).abs() < 1e-12);
    }
}

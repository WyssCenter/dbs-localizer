// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use crate::case::CaseSpec;
use crate::error::{Result, SimError};
use crate::geometry::{
    GeometryOverrides, LeadModel, PerturbScale, PieceShape, CONDUCTOR_FILL_LEVELS,
    MARKER_OFFSETS_MM, WALL_LEVELS_MM,
};
use crate::recon::Kernel;
use crate::rng::ChaCha8;
use crate::scanner::{
    Helical, HelicalInterpolation, Protocol, FOCAL_SPOT_LEVELS_MM, METAL_CAP_LEVELS,
    PROFILE_FACTOR_LEVELS, SCATTER_LEVELS, SKIRT_LEVEL,
};

pub const SETS: [&str; 5] = ["quick", "full", "null", "helical", "azimuth"];
const BASE_SEED: u64 = 0x2026_1203;

/// Directional models with orientation-marker parts.
pub const DIRECTIONAL: [LeadModel; 7] = [
    LeadModel::BostonVerciseDirected,
    LeadModel::BostonCartesiaHx,
    LeadModel::BostonCartesiaX,
    LeadModel::Abbott6172,
    LeadModel::Abbott6173,
    LeadModel::MedtronicB33005,
    LeadModel::MedtronicB33015,
];

pub const RING_MODEL: LeadModel = LeadModel::Medtronic3389;

pub const GRID_POLARS_DEG: [f64; 7] = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
pub const SWEEP_POLARS_DEG: [f64; 3] = [0.0, 30.0, 50.0];
pub const QUICK_POLARS_DEG: [f64; 2] = [10.0, 40.0];
/// Polar angles of the `polar steep` sweep: real SenSight leads lie 34-54° from the slice
/// normal (sim-to-real research note of 2026-12-04, pending the owner's sign-off).
pub const STEEP_POLARS_DEG: [f64; 3] = [45.0, 55.0, 70.0];

fn seed(set: &str, index: usize) -> u64 {
    let tag = set
        .bytes()
        .fold(0u64, |h, b| h.wrapping_mul(0x100_0000_01b3) ^ u64::from(b));
    BASE_SEED ^ tag.rotate_left(17) ^ (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

struct Builder {
    set: &'static str,
    cases: Vec<CaseSpec>,
}

impl Builder {
    fn push(&mut self, mut c: CaseSpec) {
        let i = self.cases.len();
        c.id = format!("{}-{i:04}", self.set);
        c.set = self.set.to_owned();
        c.seed = seed(self.set, i);
        self.cases.push(c);
    }
}

fn base(model: LeadModel, theta: f64, polar: f64, protocol: Protocol) -> CaseSpec {
    CaseSpec {
        id: String::new(),
        set: String::new(),
        seed: 0,
        model,
        reco_model: None,
        theta_deg: [theta, crate::vec3::wrap_deg(theta + 137.0)],
        polar_deg: polar,
        inter_lead_mm: 24.0,
        perturbation: PerturbScale::Manufacturing,
        reco_error_scale: 1.0,
        protocol,
        factor: "grid".into(),
        geometry: GeometryOverrides::default(),
        mirror_pair: false,
        tilt_azimuth_deg: None,
    }
}

pub fn quick() -> Vec<CaseSpec> {
    let mut b = Builder {
        set: "quick",
        cases: Vec::new(),
    };
    for model in [
        LeadModel::BostonVerciseDirected,
        LeadModel::Abbott6172,
        LeadModel::MedtronicB33005,
        RING_MODEL,
    ] {
        for theta in [25.0, 150.0, -95.0] {
            for polar in QUICK_POLARS_DEG {
                b.push(base(model, theta, polar, Protocol::quick()));
            }
        }
    }
    b.cases
}

type Sweep = (String, Box<dyn Fn(&mut CaseSpec)>);

/// Every calibrated default of version 0.3 set back to its version 0.2 value (specs/20 §15).
pub fn version_0_2(c: &mut CaseSpec) {
    let p = &mut c.protocol;
    p.i0 = Some(3e5);
    p.focal_spot_mm = 0.0;
    p.scatter_residual = 0.0;
    p.profile_fwhm_factor = 1.0;
    p.metal_excess_cap = 0.0;
    p.post_clip_sigma_xy_mm = 0.0;
    p.post_clip_sigma_z_mm = 0.0;
    c.geometry.defaults_0_2 = true;
}

pub fn full() -> Vec<CaseSpec> {
    let mut b = Builder {
        set: "full",
        cases: Vec::new(),
    };
    let mut rng = ChaCha8::new(BASE_SEED, 7);
    for model in DIRECTIONAL {
        for r in 0..24 {
            for polar in GRID_POLARS_DEG {
                let theta = crate::vec3::wrap_deg(15.0 * r as f64 + rng.range(0.0, 15.0));
                b.push(base(model, theta, polar, Protocol::default()));
            }
        }
    }
    let slices = |t: f64, s: f64| Protocol {
        slice_thickness_mm: t,
        spacing_mm: s,
        ..Protocol::default()
    };
    let sweeps: Vec<Sweep> = vec![
        (
            "slices 0.625/0.625".into(),
            Box::new(move |c| c.protocol = slices(0.625, 0.625)),
        ),
        (
            "slices 1.25/1.25".into(),
            Box::new(move |c| c.protocol = slices(1.25, 1.25)),
        ),
        (
            "slices 2.0/1.0".into(),
            Box::new(move |c| c.protocol = slices(2.0, 1.0)),
        ),
        (
            "slices 2.0/2.0".into(),
            Box::new(move |c| c.protocol = slices(2.0, 2.0)),
        ),
        (
            "kernel soft".into(),
            Box::new(|c| c.protocol.kernel = Kernel::Soft),
        ),
        (
            "kernel medium".into(),
            Box::new(|c| c.protocol.kernel = Kernel::Medium),
        ),
        (
            "kernel bone".into(),
            Box::new(|c| c.protocol.kernel = Kernel::Bone),
        ),
        ("tilt 15".into(), Box::new(|c| c.protocol.tilt_deg = 15.0)),
        ("I0 3e5".into(), Box::new(|c| c.protocol.i0 = Some(3e5))),
        ("inter-lead 15".into(), Box::new(|c| c.inter_lead_mm = 15.0)),
        ("inter-lead 30".into(), Box::new(|c| c.inter_lead_mm = 30.0)),
        (
            "marker stress".into(),
            Box::new(|c| c.perturbation = PerturbScale::Stress),
        ),
        (
            "reconstruction error x2".into(),
            Box::new(|c| c.reco_error_scale = 2.0),
        ),
    ];
    let mut sweeps = sweeps;
    for wall in WALL_LEVELS_MM {
        sweeps.push((
            format!("wall {wall}"),
            Box::new(move |c| c.geometry.wall_mm = Some(wall)),
        ));
    }
    for f in FOCAL_SPOT_LEVELS_MM {
        sweeps.push((
            format!("focal spot {f}"),
            Box::new(move |c| c.protocol.focal_spot_mm = f),
        ));
    }
    for f in PROFILE_FACTOR_LEVELS {
        sweeps.push((
            format!("slice profile {f}"),
            Box::new(move |c| c.protocol.profile_fwhm_factor = f),
        ));
    }
    for s in SCATTER_LEVELS {
        sweeps.push((
            format!("scatter {s}"),
            Box::new(move |c| c.protocol.scatter_residual = s),
        ));
    }
    for f in CONDUCTOR_FILL_LEVELS {
        sweeps.push((
            format!("conductor fill {f}"),
            Box::new(move |c| c.geometry.conductor_fill = Some(f)),
        ));
    }
    for m in MARKER_OFFSETS_MM {
        sweeps.push((
            format!("marker offset {m}"),
            Box::new(move |c| c.geometry.marker_offset_mm = Some(m)),
        ));
    }
    sweeps.push((
        "conductor thin coil".into(),
        Box::new(|c| c.geometry.thin_coil = true),
    ));
    for m in METAL_CAP_LEVELS {
        sweeps.push((
            format!("metal cap {m}"),
            Box::new(move |c| c.protocol.metal_excess_cap = m),
        ));
    }
    sweeps.push((
        "post-clip blur 0".into(),
        Box::new(|c| {
            c.protocol.post_clip_sigma_xy_mm = 0.0;
            c.protocol.post_clip_sigma_z_mm = 0.0;
        }),
    ));
    sweeps.push((
        format!("skirt {} {}", SKIRT_LEVEL.0, SKIRT_LEVEL.1),
        Box::new(|c| {
            c.protocol.skirt_weight = SKIRT_LEVEL.0;
            c.protocol.skirt_sigma_mm = SKIRT_LEVEL.1;
        }),
    ));
    sweeps.push(("defaults 0.2".into(), Box::new(version_0_2)));
    for (name, apply) in &sweeps {
        for model in DIRECTIONAL {
            for r in 0..6 {
                for polar in SWEEP_POLARS_DEG {
                    let theta = crate::vec3::wrap_deg(60.0 * r as f64 + rng.range(0.0, 60.0));
                    let mut c = base(model, theta, polar, Protocol::default());
                    apply(&mut c);
                    c.factor = name.clone();
                    b.push(c);
                }
            }
        }
    }
    for step in 0..4 {
        for model in DIRECTIONAL {
            let Some([lo, hi]) = model.marker_arc_range_deg() else {
                continue;
            };
            let arc = lo + (hi - lo) * step as f64 / 3.0;
            for r in 0..6 {
                for polar in SWEEP_POLARS_DEG {
                    let theta = crate::vec3::wrap_deg(60.0 * r as f64 + rng.range(0.0, 60.0));
                    let mut c = base(model, theta, polar, Protocol::default());
                    c.geometry.marker_solid_arc_deg = Some(arc);
                    c.factor = format!("marker arc {arc}");
                    b.push(c);
                }
            }
        }
    }
    for model in DIRECTIONAL.into_iter().filter(|m| m.family() == "sensight") {
        for r in 0..12 {
            for polar in SWEEP_POLARS_DEG {
                let theta = crate::vec3::wrap_deg(30.0 * r as f64 + rng.range(0.0, 30.0));
                let mut c = base(model, theta, polar, Protocol::default());
                c.geometry.sensight_pieces = Some(PieceShape::Curved90);
                c.factor = "sensight pieces curved 90".into();
                b.push(c);
            }
        }
    }
    for model in DIRECTIONAL {
        for r in 0..12 {
            for polar in STEEP_POLARS_DEG {
                let theta = crate::vec3::wrap_deg(30.0 * r as f64 + rng.range(0.0, 30.0));
                let mut c = base(model, theta, polar, Protocol::default());
                c.factor = "polar steep".into();
                b.push(c);
            }
        }
    }
    b.cases
}

pub fn null() -> Vec<CaseSpec> {
    let mut b = Builder {
        set: "null",
        cases: Vec::new(),
    };
    let mut rng = ChaCha8::new(BASE_SEED, 8);
    for model in DIRECTIONAL {
        for polar in [0.0, 20.0, 40.0, 60.0] {
            let mut c = base(
                RING_MODEL,
                rng.range(-180.0, 180.0),
                polar,
                Protocol::default(),
            );
            c.reco_model = Some(model);
            c.factor = "forced model".into();
            b.push(c);
        }
    }
    b.cases
}

/// Models of the `helical` set: one per family.
pub const HELICAL_MODELS: [LeadModel; 3] = [
    LeadModel::BostonVerciseDirected,
    LeadModel::Abbott6172,
    LeadModel::MedtronicB33005,
];

/// Helical protocols of the `helical` set (specs/20 §15 *Helical acquisition*): 16 × 0.75 mm
/// and 64 × 0.625 mm collimation at pitch 0.5, 1 and 1.5 with 180LI, 360LI at pitch 0.5 and 1,
/// a cone beam, no z-filter; 1 mm slices, every other value the default.
pub fn helical_levels() -> Vec<(String, Helical)> {
    use HelicalInterpolation::{Li180, Li360};
    let mut out = Vec::new();
    let mut add =
        |rows: usize, row: f64, pitch: f64, interp: HelicalInterpolation, cone: bool, zf: bool| {
            let mut h = Helical::new(rows, row, pitch, interp, 1.0);
            h.cone = cone;
            if !zf {
                h.z_filter_mm = 0.0;
            }
            let name = format!(
                "helical {rows}x{row} p{pitch} {}{}{}",
                interp.name(),
                if cone { " cone" } else { "" },
                if zf { "" } else { " no z-filter" }
            );
            out.push((name, h));
        };
    for (rows, row) in [(16, 0.75), (64, 0.625)] {
        for pitch in [0.5, 1.0, 1.5] {
            add(rows, row, pitch, Li180, false, true);
        }
    }
    add(16, 0.75, 0.5, Li360, false, true);
    add(16, 0.75, 1.0, Li360, false, true);
    add(64, 0.625, 1.0, Li180, true, true);
    add(16, 0.75, 1.0, Li180, false, false);
    out
}

/// One helical protocol per level (and the axial default as `axial`) × the models of
/// `HELICAL_MODELS` × 6 rolls × polar 0°, 30°, 50°.
pub fn helical() -> Vec<CaseSpec> {
    let mut b = Builder {
        set: "helical",
        cases: Vec::new(),
    };
    let mut rng = ChaCha8::new(BASE_SEED, 9);
    let mut levels: Vec<(String, Option<Helical>)> = vec![("axial".into(), None)];
    levels.extend(helical_levels().into_iter().map(|(n, h)| (n, Some(h))));
    for (name, h) in levels {
        for model in HELICAL_MODELS {
            for r in 0..6 {
                for polar in SWEEP_POLARS_DEG {
                    let theta = crate::vec3::wrap_deg(60.0 * r as f64 + rng.range(0.0, 60.0));
                    let mut c = base(model, theta, polar, Protocol::default());
                    c.protocol.helical = h.clone();
                    c.factor = name.clone();
                    b.push(c);
                }
            }
        }
    }
    b.cases
}

/// Models of the `azimuth` set: SenSight, one Boston and one Abbott lead.
pub const AZIMUTH_MODELS: [LeadModel; 3] = [
    LeadModel::MedtronicB33005,
    LeadModel::BostonVerciseDirected,
    LeadModel::Abbott6172,
];

/// Tilt azimuths of the `azimuth` set: the full circle in 30° steps.
pub const AZIMUTHS_DEG: [f64; 12] = [
    0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0,
];

/// Polar angles of the `azimuth` set.
pub const AZIMUTH_POLARS_DEG: [f64; 3] = [30.0, 45.0, 55.0];

/// The tilt azimuth of the right lead covers the whole circle (the default draw is 90° ± 15°;
/// the left lead tilts at 180° minus it): `AZIMUTH_MODELS` × `AZIMUTHS_DEG` ×
/// `AZIMUTH_POLARS_DEG` × 3 rolls.
pub fn azimuth() -> Vec<CaseSpec> {
    let mut b = Builder {
        set: "azimuth",
        cases: Vec::new(),
    };
    let mut rng = ChaCha8::new(BASE_SEED, 10);
    for model in AZIMUTH_MODELS {
        for az in AZIMUTHS_DEG {
            for polar in AZIMUTH_POLARS_DEG {
                for r in 0..3 {
                    let theta = crate::vec3::wrap_deg(120.0 * r as f64 + rng.range(0.0, 120.0));
                    let mut c = base(model, theta, polar, Protocol::default());
                    c.tilt_azimuth_deg = Some(az);
                    c.factor = format!("tilt azimuth {az}");
                    b.push(c);
                }
            }
        }
    }
    b.cases
}

pub fn by_name(name: &str) -> Result<Vec<CaseSpec>> {
    match name {
        "quick" => Ok(quick()),
        "full" => Ok(full()),
        "null" => Ok(null()),
        "helical" => Ok(helical()),
        "azimuth" => Ok(azimuth()),
        other => Err(SimError::UnknownSet(other.to_owned())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::case::Envelope;

    #[test]
    fn set_sizes_and_unique_seeds() {
        let q = quick();
        assert_eq!(q.len(), 24);
        assert!(q
            .iter()
            .all(|c| c.protocol.views == 576 && c.protocol.slices == 0));
        let f = full();
        assert_eq!(
            f.len(),
            7 * 24 * 7 + 31 * 7 * 18 + 4 * 5 * 18 + 2 * 12 * 3 + 7 * 12 * 3
        );
        assert!(f.iter().filter(|c| c.factor == "grid").all(|c| c.geometry
            == GeometryOverrides::default()
            && c.protocol == Protocol::default()));
        assert!(f
            .iter()
            .any(|c| c.geometry.sensight_pieces == Some(PieceShape::Curved90)));
        assert!(
            f.iter()
                .any(|c| c.geometry.marker_solid_arc_deg == Some(60.0)
                    && c.model.family() == "abbott")
        );
        assert!(f.iter().any(
            |c| c.geometry.marker_solid_arc_deg == Some(180.0) && c.model.family() == "boston"
        ));
        let n = null();
        assert!(n
            .iter()
            .all(|c| c.model == RING_MODEL && c.reco_model.is_some()));
        let mut seeds: Vec<u64> = f
            .iter()
            .chain(q.iter())
            .chain(n.iter())
            .map(|c| c.seed)
            .collect();
        seeds.sort_unstable();
        seeds.dedup();
        assert_eq!(seeds.len(), f.len() + q.len() + n.len());
        assert!(f
            .iter()
            .chain(q.iter())
            .chain(n.iter())
            .all(|c| c.protocol.helical.is_none()));
        let h = helical();
        assert_eq!(h.len(), (1 + helical_levels().len()) * 3 * 6 * 3);
        assert!(h.iter().all(|c| c.protocol.validate(&c.id).is_ok()));
        assert!(h
            .iter()
            .all(|c| (c.factor == "axial") == c.protocol.helical.is_none()));
        let z = azimuth();
        assert_eq!(z.len(), 3 * 12 * 3 * 3);
        assert!(z.iter().all(|c| c.tilt_azimuth_deg.is_some()));
        assert!(f
            .iter()
            .chain(q.iter())
            .chain(n.iter())
            .chain(h.iter())
            .all(|c| c.tilt_azimuth_deg.is_none()));
        let mut zs: Vec<u64> = z.iter().map(|c| c.seed).collect();
        zs.sort_unstable();
        zs.dedup();
        assert_eq!(zs.len(), z.len());
        let core = f.iter().filter(|c| c.envelope() == Envelope::Core).count();
        let outside = f
            .iter()
            .filter(|c| c.envelope() == Envelope::Outside)
            .count();
        assert!(core > 500 && outside > 100);
    }
}

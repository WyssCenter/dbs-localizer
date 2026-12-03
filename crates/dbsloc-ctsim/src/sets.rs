// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use crate::case::CaseSpec;
use crate::error::{Result, SimError};
use crate::geometry::{GeometryOverrides, LeadModel, PerturbScale, WALL_RANGE_MM};
use crate::recon::Kernel;
use crate::rng::ChaCha8;
use crate::scanner::Protocol;

pub const SETS: [&str; 3] = ["quick", "full", "null"];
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
            for polar in [10.0, 40.0] {
                b.push(base(model, theta, polar, Protocol::quick()));
            }
        }
    }
    b.cases
}

type Sweep = (String, Box<dyn Fn(&mut CaseSpec)>);

pub fn full() -> Vec<CaseSpec> {
    let mut b = Builder {
        set: "full",
        cases: Vec::new(),
    };
    let mut rng = ChaCha8::new(BASE_SEED, 7);
    for model in DIRECTIONAL {
        for r in 0..24 {
            for polar in [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0] {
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
            "kernel bone".into(),
            Box::new(|c| c.protocol.kernel = Kernel::Bone),
        ),
        ("tilt 15".into(), Box::new(|c| c.protocol.tilt_deg = 15.0)),
        ("I0 1e5".into(), Box::new(|c| c.protocol.i0 = Some(1e5))),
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
    for wall in WALL_RANGE_MM {
        sweeps.push((
            format!("wall {wall}"),
            Box::new(move |c| c.geometry.wall_mm = Some(wall)),
        ));
    }
    for (name, apply) in &sweeps {
        for model in DIRECTIONAL {
            for r in 0..6 {
                for polar in [0.0, 30.0, 50.0] {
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
                for polar in [0.0, 30.0, 50.0] {
                    let theta = crate::vec3::wrap_deg(60.0 * r as f64 + rng.range(0.0, 60.0));
                    let mut c = base(model, theta, polar, Protocol::default());
                    c.geometry.marker_solid_arc_deg = Some(arc);
                    c.factor = format!("marker arc {arc}");
                    b.push(c);
                }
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

pub fn by_name(name: &str) -> Result<Vec<CaseSpec>> {
    match name {
        "quick" => Ok(quick()),
        "full" => Ok(full()),
        "null" => Ok(null()),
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
        assert_eq!(f.len(), 7 * 24 * 7 + 14 * 7 * 18 + 4 * 5 * 18);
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
        let core = f.iter().filter(|c| c.envelope() == Envelope::Core).count();
        let outside = f
            .iter()
            .filter(|c| c.envelope() == Envelope::Outside)
            .count();
        assert!(core > 500 && outside > 100);
    }
}

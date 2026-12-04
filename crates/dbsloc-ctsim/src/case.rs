// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::error::{Result, SimError};
use crate::geometry::{
    GeometryOverrides, LeadGeometry, LeadModel, LevelKind, PerturbScale, Perturbation,
};
use crate::nifti;
use crate::phantom::{Body, LeadInstance, LeadVolume, Phantom, Region};
use crate::physics::Material;
use crate::rng::ChaCha8;
use crate::scanner::{clip_then_blur, scan, slice_axes, to_int16, Protocol, SlabPlan};
use crate::vec3::{add, axpy, cross, dot, scale, sub, unit, wrap_deg, V3};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const LEAD_VOXEL_MM: f64 = 0.025;
/// Every written CT keeps at least `BORDER_RHO_MM / cos α + BORDER_EXTRA_MM` in-plane around
/// each lead from its tip to its marker top (α = tilt of the lead against the slice normal),
/// and never less than `Protocol::roi_margin_mm`.
pub const BORDER_RHO_MM: f64 = 6.0;
pub const BORDER_EXTRA_MM: f64 = 4.0;
/// Polar-angle limits of the envelopes of specs/20 §16.4: core up to 45°, extended up to 60°,
/// outside beyond (40° / 55° before version 0.3; clinical SenSight leads lie 34-54° from the
/// slice normal).
pub const CORE_POLAR_MAX_DEG: f64 = 45.0;
pub const EXTENDED_POLAR_MAX_DEG: f64 = 60.0;

/// In-plane margin (mm) a lead with axis `u` needs on slices with unit normal `n`.
pub fn border_margin_mm(u: V3, n: V3) -> f64 {
    BORDER_RHO_MM / dot(u, n).abs().max(0.1) + BORDER_EXTRA_MM
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CaseSpec {
    pub id: String,
    pub set: String,
    pub seed: u64,
    /// Lead model simulated on both sides.
    pub model: LeadModel,
    /// Model written into the reconstruction file when it differs (the `null` set).
    pub reco_model: Option<LeadModel>,
    /// Internal roll θ of the right and the left lead (degrees).
    pub theta_deg: [f64; 2],
    pub polar_deg: f64,
    pub inter_lead_mm: f64,
    pub perturbation: PerturbScale,
    /// Multiplies the default reconstruction error (±0.3 mm lateral, ±0.5 mm axial).
    pub reco_error_scale: f64,
    pub protocol: Protocol,
    /// What the case varies: `grid` or the one-factor sweep it belongs to.
    pub factor: String,
    /// Values for the simulator's own geometry assumptions (wall, marker arc).
    #[serde(default = "GeometryOverrides::version_0_2")]
    pub geometry: GeometryOverrides,
    /// The left lead mirrors the right one about x = 0 in head position, trajectory, roll and
    /// reconstruction error and copies its perturbation unchanged (specs/06 §10.7 mirror
    /// phantom; the bench's S6 variant runs it with `PerturbScale::None`). The lead itself
    /// keeps its handedness (segment order, SenSight pieces, coil), because a mirrored lead is
    /// no real device; noise is not mirrored.
    #[serde(default)]
    pub mirror_pair: bool,
    /// Tilt azimuth of the right lead in degrees (the left lead takes 180° minus it); `None`
    /// keeps the default draw of 90° ± 15°.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tilt_azimuth_deg: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Envelope {
    Core,
    Extended,
    Outside,
    Other,
}

impl CaseSpec {
    /// Envelope of specs/20 §16.4 (S1 core, S2 extended, S3 outside).
    pub fn envelope(&self) -> Envelope {
        let p = &self.protocol;
        let t = p.slice_thickness_mm;
        if self.polar_deg > EXTENDED_POLAR_MAX_DEG + 1e-9
            || (t >= 2.0 - 1e-9 && p.spacing_mm >= 2.0 - 1e-9)
        {
            return Envelope::Outside;
        }
        let default_noise = p.i0.is_some_and(|i| (i - crate::scanner::I0).abs() < 1.0);
        if self.polar_deg > CORE_POLAR_MAX_DEG + 1e-9
            || (t > 1.0 + 1e-9 && t <= 2.0 + 1e-9)
            || p.tilt_deg.abs() > 1e-9
        {
            return Envelope::Extended;
        }
        if t <= 1.0 + 1e-9 && default_noise {
            Envelope::Core
        } else {
            Envelope::Other
        }
    }

    pub fn subject(&self) -> String {
        self.id
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .collect()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LeadTruth {
    pub key: String,
    pub side: String,
    pub model: String,
    pub reco_model: String,
    pub theta_deg: f64,
    pub roll_deg: f64,
    pub polar_deg: f64,
    pub azimuth_deg: f64,
    pub head: V3,
    pub tail: V3,
    pub apex: V3,
    /// Proximal end of the marker (of the contact array for a ring lead), on the axis.
    pub top: V3,
    pub axis: V3,
    pub segment_a_direction: V3,
    pub reco_head: V3,
    pub reco_tail: V3,
    pub perturbation: Perturbation,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Truth {
    pub simulator: String,
    pub version: String,
    pub case: CaseSpec,
    pub envelope: Envelope,
    pub leads: Vec<LeadTruth>,
    pub slab: SlabPlan,
    pub affine: [[f64; 4]; 3],
    pub ct: String,
    pub sources: serde_json::Value,
}

pub struct CaseOutput {
    pub dataset: PathBuf,
    pub subject: String,
    pub ct: PathBuf,
    pub reconstruction: PathBuf,
    pub truth: Truth,
}

/// Segment-A direction `w(θ)` in the lead frame of specs/20 §3.
pub fn lead_frame(u: V3, theta_deg: f64) -> (V3, V3) {
    let a = [0.0, 1.0, 0.0];
    let a0 = unit(axpy(a, -dot(a, u), u));
    let b0 = cross(u, a0);
    let (s, c) = theta_deg.to_radians().sin_cos();
    let w = add(scale(a0, c), scale(b0, s));
    (w, cross(w, u))
}

/// `roll_deg` of a segment-A direction (horizontal azimuth, 0° anterior, positive toward −x).
pub fn roll_of(w: V3, fallback: f64) -> f64 {
    if w[0].hypot(w[1]) < 1e-6 {
        return wrap_deg(fallback);
    }
    wrap_deg(f64::atan2(-w[0], w[1]).to_degrees())
}

fn write(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|source| SimError::Write {
            path: dir.to_owned(),
            source,
        })?;
    }
    std::fs::write(path, bytes).map_err(|source| SimError::Write {
        path: path.to_owned(),
        source,
    })
}

fn write_json(path: &Path, v: &serde_json::Value) -> Result<()> {
    let text = serde_json::to_string_pretty(v).map_err(|source| SimError::Json {
        path: path.to_owned(),
        source,
    })?;
    write(path, text.as_bytes())
}

/// ITK affine transform in MAT v4 format: identity.
pub fn identity_itk_mat() -> Vec<u8> {
    let mut b = Vec::with_capacity(193);
    let mut var = |name: &str, vals: &[f64]| {
        for v in [0u32, vals.len() as u32, 1, 0, name.len() as u32 + 1] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(name.as_bytes());
        b.push(0);
        for v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
    };
    var(
        "AffineTransform_double_3_3",
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    );
    var("fixed", &[0.0, 0.0, 0.0]);
    b
}

pub fn head_shells() -> Vec<Region> {
    let e = |semi: V3, material| Region {
        body: Body::Ellipsoid {
            centre: [0.0; 3],
            semi,
        },
        material,
    };
    vec![
        e([75.0, 95.0, 85.0], Material::Water),
        e([70.0, 90.0, 80.0], Material::Bone),
        e([64.0, 84.0, 74.0], Material::Brain),
    ]
}

struct Placed {
    truth: LeadTruth,
    instance: LeadInstance,
}

fn plane_z(p: V3, tan_tilt: f64) -> f64 {
    p[2] - p[1] * tan_tilt
}

fn reco_error(rng: &mut ChaCha8, u: V3, scale_by: f64) -> V3 {
    let (a, b) = lead_frame(u, 0.0);
    let r = 0.3 * scale_by * rng.uniform().sqrt();
    let phi = rng.range(0.0, std::f64::consts::TAU);
    let lateral = add(scale(a, r * phi.cos()), scale(b, r * phi.sin()));
    axpy(lateral, rng.symmetric(0.5 * scale_by), u)
}

/// Builds the phantom, simulates and reconstructs the case, and writes it as a BIDS dataset
/// under `root/<id>`.
pub fn simulate_case(spec: &CaseSpec, root: &Path) -> Result<CaseOutput> {
    let p = &spec.protocol;
    p.validate(&spec.id)?;
    let mut rng = ChaCha8::new(spec.seed, 0);
    let tan_tilt = p.tilt_deg.to_radians().tan();
    let mut drafts = Vec::new();
    let mut first: Option<(f64, V3, Perturbation, f64)> = None;
    let mut first_errors: Option<(V3, V3)> = None;
    for (k, side) in ["right", "left"].iter().enumerate() {
        let sign = if k == 0 { 1.0 } else { -1.0 };
        let psi = 90.0 + rng.symmetric(15.0);
        let mut azimuth = match spec.tilt_azimuth_deg {
            Some(az) if k == 0 => wrap_deg(az),
            Some(az) => wrap_deg(180.0 - az),
            None if k == 0 => psi,
            None => 180.0 - psi,
        };
        let mut head = [
            sign * 0.5 * spec.inter_lead_mm + rng.symmetric(1.0),
            -12.0 + rng.symmetric(1.0),
            -6.0 + rng.symmetric(1.0),
        ];
        let mut pert = Perturbation::draw(&mut rng, spec.model, spec.perturbation);
        let mut theta = spec.theta_deg[k];
        match &first {
            Some((az, h, p0, th)) if spec.mirror_pair => {
                azimuth = 180.0 - az;
                head = [-h[0], h[1], h[2]];
                pert = p0.clone();
                theta = -th;
            }
            _ => first = Some((azimuth, head, pert.clone(), theta)),
        }
        let (sa, ca) = spec.polar_deg.to_radians().sin_cos();
        let (sp, cp) = azimuth.to_radians().sin_cos();
        let u = unit([sa * cp, sa * sp, ca]);
        let geom = LeadGeometry::build(spec.model, &pert, &spec.geometry);
        let apex = axpy(head, -geom.head_z, u);
        let (w, x) = lead_frame(u, theta);
        let tail = axpy(apex, geom.tail_z, u);
        let mut eh = reco_error(&mut rng, u, spec.reco_error_scale);
        let mut et = reco_error(&mut rng, u, spec.reco_error_scale);
        match first_errors {
            Some((h, t)) if spec.mirror_pair => {
                eh = [-h[0], h[1], h[2]];
                et = [-t[0], t[1], t[2]];
            }
            _ => first_errors = Some((eh, et)),
        }
        let truth = LeadTruth {
            key: (k + 1).to_string(),
            side: (*side).to_owned(),
            model: spec.model.catalogue_name().to_owned(),
            reco_model: spec
                .reco_model
                .unwrap_or(spec.model)
                .catalogue_name()
                .to_owned(),
            theta_deg: wrap_deg(theta),
            roll_deg: roll_of(w, theta),
            polar_deg: spec.polar_deg,
            azimuth_deg: azimuth,
            head,
            tail,
            apex,
            top: axpy(apex, geom.top_feature_z, u),
            axis: u,
            segment_a_direction: w,
            reco_head: add(head, eh),
            reco_tail: add(tail, et),
            perturbation: pert,
        };
        drafts.push((truth, geom, x, w, u));
    }
    let margin_z = p.slab_margin_mm;
    let feature_points: Vec<V3> = drafts
        .iter()
        .flat_map(|(t, g, ..)| [t.apex, axpy(t.apex, g.top_feature_z, t.axis)])
        .collect();
    let z_lo = feature_points
        .iter()
        .map(|q| plane_z(*q, tan_tilt))
        .fold(f64::INFINITY, f64::min)
        - margin_z;
    let z_hi = feature_points
        .iter()
        .map(|q| plane_z(*q, tan_tilt))
        .fold(f64::NEG_INFINITY, f64::max)
        + margin_z;
    let step = p.table_step_mm();
    let (slices, z_lo) = if p.slices > 0 {
        (p.slices, z_hi - (p.slices - 1) as f64 * step)
    } else {
        (((z_hi - z_lo) / step).ceil() as usize + 1, z_lo)
    };
    let z_last = z_lo + (slices.saturating_sub(1)) as f64 * step;
    let (_, e2, e3) = slice_axes(p.tilt_deg);
    let margin = drafts
        .iter()
        .map(|(t, ..)| border_margin_mm(t.axis, e3))
        .fold(p.roi_margin_mm, f64::max);
    let inplane: Vec<[f64; 2]> = feature_points
        .iter()
        .map(|q| [q[0], q[1] / e2[1]])
        .collect();
    let lo = |i: usize| inplane.iter().map(|q| q[i]).fold(f64::INFINITY, f64::min);
    let hi = |i: usize| {
        inplane
            .iter()
            .map(|q| q[i])
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let (size, centre) = match p.roi_mm {
        Some(s) => (
            [
                s[0].max(hi(0) - lo(0) + 2.0 * margin),
                s[1].max(hi(1) - lo(1) + 2.0 * margin),
            ],
            [0.5 * (lo(0) + hi(0)), 0.5 * (lo(1) + hi(1))],
        ),
        None => (
            [hi(0) - lo(0) + 2.0 * margin, hi(1) - lo(1) + 2.0 * margin],
            [0.5 * (lo(0) + hi(0)), 0.5 * (lo(1) + hi(1))],
        ),
    };
    let nx = (size[0] / p.pixel_mm - 1e-9).ceil().max(0.0) as usize + 1;
    let ny = (size[1] / p.pixel_mm - 1e-9).ceil().max(0.0) as usize + 1;
    let plan = SlabPlan {
        z0: z_lo,
        slices,
        x_lo: centre[0] - 0.5 * (nx as f64 - 1.0) * p.pixel_mm,
        y_lo: centre[1] - 0.5 * (ny as f64 - 1.0) * p.pixel_mm,
        nx,
        ny,
    };
    let reach = z_last + p.z_reach_mm() + 2.0;
    let mut placed = Vec::new();
    for (truth, geom, x, w, u) in drafts {
        let rise = u[2] - u[1] * tan_tilt;
        let need = if rise > 0.05 {
            (reach - plane_z(truth.apex, tan_tilt)) / rise
        } else {
            150.0
        };
        let length = need.clamp(geom.top_feature_z + 2.0, 150.0);
        let volume = LeadVolume::build(&geom, length, LEAD_VOXEL_MM);
        placed.push(Placed {
            instance: LeadInstance {
                geom,
                volume,
                origin: truth.apex,
                ex: x,
                ey: w,
                ez: u,
            },
            truth,
        });
    }
    let leads: Vec<LeadTruth> = placed.iter().map(|q| q.truth.clone()).collect();
    let phantom = Phantom {
        shells: head_shells(),
        inclusions: Vec::new(),
        leads: placed.into_iter().map(|q| q.instance).collect(),
    };
    let mut vol = scan(&phantom, p, &plan, spec.seed)?;
    clip_then_blur(&mut vol, p);
    let data = to_int16(&vol, p.extended_hu);

    let dataset = root.join(&spec.id);
    let sid = spec.subject();
    let sub = format!("sub-{sid}");
    let anat = dataset.join("rawdata").join(&sub);
    let ct = anat
        .join("ses-postop")
        .join("anat")
        .join(format!("{sub}_ses-postop_CT.nii"));
    write(
        &ct,
        &nifti::encode_i16(
            [vol.nx, vol.ny, vol.nz],
            &vol.affine,
            &data,
            "dbsloc-ctsim synthetic CT",
        ),
    )?;
    let mut sidecar = json!({
            "Modality": "CT",
            "Manufacturer": "dbsloc-ctsim",
            "ManufacturersModelName": "dbsloc-ctsim fan-beam simulator",
            "SoftwareVersions": VERSION,
            "ConversionSoftware": "dbsloc-ctsim",
            "ImageType": ["ORIGINAL", "PRIMARY", "AXIAL"],
            "KVP": crate::physics::KVP,
            "SliceThickness": p.slice_thickness_mm,
            "SpacingBetweenSlices": p.spacing_mm,
            "ConvolutionKernel": p.kernel.dicom_name(),
            "GantryDetectorTilt": p.tilt_deg,
    });
    if let (Some(h), Some(obj)) = (&p.helical, sidecar.as_object_mut()) {
        obj.insert("ScanOptions".into(), json!("HELICAL MODE"));
        obj.insert("SpiralPitchFactor".into(), json!(h.pitch));
        obj.insert("TableFeedPerRotation".into(), json!(h.feed_mm()));
        obj.insert("SingleCollimationWidth".into(), json!(h.row_mm));
        obj.insert("TotalCollimationWidth".into(), json!(h.collimation_mm()));
    }
    write_json(&ct.with_extension("json"), &sidecar)?;
    let t1 = anat
        .join("ses-preop")
        .join("anat")
        .join(format!("{sub}_ses-preop_T1w.nii"));
    let t1_affine = [
        [1.0, 0.0, 0.0, -4.0],
        [0.0, 1.0, 0.0, -4.0],
        [0.0, 0.0, 1.0, -4.0],
    ];
    write(
        &t1,
        &nifti::encode_i16(
            [8, 8, 8],
            &t1_affine,
            &[0i16; 512],
            "dbsloc-ctsim placeholder anchor",
        ),
    )?;
    let deriv = dataset.join("derivatives").join("leaddbs").join(&sub);
    write(
        &deriv
            .join("coregistration")
            .join("transformations")
            .join(format!(
                "{sub}_ses-postop_from-CT_to-anchorNative_mode-image_xfm.mat"
            )),
        &identity_itk_mat(),
    )?;
    let reconstruction = deriv
        .join("reconstruction")
        .join(format!("{sub}_desc-reconstruction.json"));
    write_json(&reconstruction, &reconstruction_json(spec, &sid, &leads))?;

    let ct_rel = ct.strip_prefix(&dataset).map_or_else(
        |_| ct.display().to_string(),
        |r| r.display().to_string().replace('\\', "/"),
    );
    let truth = Truth {
        simulator: "dbsloc-ctsim".into(),
        version: VERSION.into(),
        case: spec.clone(),
        envelope: spec.envelope(),
        leads,
        slab: plan,
        affine: vol.affine,
        ct: ct_rel,
        sources: json!(spec.model.sources()),
    };
    let tj = serde_json::to_value(&truth).map_err(|source| SimError::Json {
        path: dataset.join("truth.json"),
        source,
    })?;
    write_json(&dataset.join("truth.json"), &tj)?;
    Ok(CaseOutput {
        dataset,
        subject: sid,
        ct,
        reconstruction,
        truth,
    })
}

/// Reconstruction file (specs/05 §8, version 2) with the perturbed head and tail and the
/// reconstruct stage's default frame (θ = 0).
fn reconstruction_json(spec: &CaseSpec, sid: &str, leads: &[LeadTruth]) -> serde_json::Value {
    let model = spec.reco_model.unwrap_or(spec.model);
    let geom = LeadGeometry::build(
        model,
        &Perturbation::default(),
        &GeometryOverrides::default(),
    );
    let mut native = serde_json::Map::new();
    let mut props = serde_json::Map::new();
    for l in leads {
        let u = unit(sub(l.reco_tail, l.reco_head));
        let (w, x) = lead_frame(u, 0.0);
        let r = geom.radius;
        let mut coords = Vec::new();
        for level in &geom.levels {
            let c = axpy(l.reco_head, 0.5 * (level.z0 + level.z1) - geom.head_z, u);
            match level.kind {
                LevelKind::Ring => coords.push(c),
                LevelKind::Segmented => {
                    for k in 0..3 {
                        let phi = (model.segment_azimuth_deg(k) - 90.0).to_radians();
                        let dir = add(scale(w, phi.cos()), scale(x, -phi.sin()));
                        coords.push(axpy(c, r, dir));
                    }
                }
            }
        }
        let trajectory: Vec<V3> = (0..50)
            .map(|i| axpy(l.reco_head, -5.0 + 0.5 * i as f64, u))
            .collect();
        native.insert(
            l.key.clone(),
            json!({
                "coords_mm": coords,
                "trajectory": trajectory,
                "markers": {
                    "head": l.reco_head,
                    "tail": l.reco_tail,
                    "x": axpy(l.reco_head, r, x),
                    "y": axpy(l.reco_head, r, w),
                },
                "trajvector": u,
            }),
        );
        props.insert(
            l.key.clone(),
            json!({"elmodel": model.catalogue_name(), "manually_corrected": false}),
        );
    }
    json!({
        "version": 2,
        "subj_id": sid,
        "method": "dbsloc-ctsim",
        "native": native,
        "props": props,
        "meta": {
            "elmodel": model.catalogue_name(),
            "side_keys": "1=right,2=left",
            "tail_fiducial": "fourth_level",
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roll_equals_theta_for_a_vertical_lead() {
        for theta in [0.0, 37.0, 120.0, -150.0] {
            let (w, x) = lead_frame([0.0, 0.0, 1.0], theta);
            assert!((roll_of(w, theta) - wrap_deg(theta)).abs() < 1e-9);
            let z = cross(x, w);
            assert!((z[2] - 1.0).abs() < 1e-12, "x, y, u right-handed");
        }
    }

    #[test]
    fn itk_identity_has_the_expected_layout() {
        let b = identity_itk_mat();
        assert_eq!(b.len(), 193);
        assert_eq!(u32::from_le_bytes([b[16], b[17], b[18], b[19]]), 27);
    }
}

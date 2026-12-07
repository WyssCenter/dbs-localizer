// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use serde::{Deserialize, Serialize};

use crate::error::{Result, SimError};
use crate::rng::ChaCha8;
use crate::vec3::wrap_deg;

/// A document a dimension comes from.
#[derive(Debug)]
pub struct Cite {
    pub document: &'static str,
    pub url: &'static str,
}

pub const MEDTRONIC_SENSIGHT: Cite = Cite {
    document: "Medtronic SenSight Directional Lead Kit B33005, B33015, implant manual (2021-07-01)",
    url: "https://trajectoryguide.greydongilmore.com/static/medtronic_sensight_B33005_B33015_manual_2021.pdf",
};
pub const MEDTRONIC_3389: Cite = Cite {
    document: "Medtronic DBS Lead Kit for Deep Brain Stimulation 3387 3389, implant manual (2019)",
    url: "https://trajectoryguide.greydongilmore.com/static/medtronic_lead_3387_3389_implant_manual_2019.pdf",
};
pub const BOSTON_VERCISE: Cite = Cite {
    document: "Boston Scientific Vercise Deep Brain Stimulation Systems, Surgical Implant Manual 92328632-10",
    url: "https://www.bostonscientific.com/content/dam/elabeling/nm/vercise/92328632-10A_VERCISE_DBS_IFU_EN_s.pdf",
};
pub const ABBOTT_INFINITY: Cite = Cite {
    document: "Abbott (St. Jude Medical) Infinity DBS System, Lead and Extension Kits, instructions for use ARTEN600102241 A",
    url: "https://manuals.eifu.abbott/content/dam/av/manuals-eifu/global/EE/en/ARTEN600102241_A.PDF",
};
pub const ABBOTT_REVIEW: Cite = Cite {
    document: "Update on current technologies for deep brain stimulation in Parkinson's disease, J Mov Disord 2020 (secondary source)",
    url: "https://www.e-jmd.org/upload/jmd-20052.pdf",
};
pub const HUNSCHE_2024: Cite = Cite {
    document: "Hunsche et al. (2024), Stereotact Funct Neurosurg 102(2):120-126, SenSight lead orientation (secondary source)",
    url: "https://doi.org/10.1159/000535716",
};
pub const CTSIM_ASSUMPTION: Cite = Cite {
    document: "dbsloc-ctsim assumption: not published by the manufacturer",
    url: "",
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Basis {
    Stated,
    Figure,
    Secondary,
    Assumed,
}

#[derive(Clone, Copy, Debug)]
pub struct Dim {
    pub value: f64,
    pub basis: Basis,
    pub cite: &'static Cite,
    pub locator: &'static str,
}

const fn dim(value: f64, basis: Basis, cite: &'static Cite, locator: &'static str) -> Dim {
    Dim {
        value,
        basis,
        cite,
        locator,
    }
}

/// Contact wall, marker wall, stylet lumen and conductor coil: not published by any
/// manufacturer, so the simulator's own choice.
pub const WALL: Dim = dim(
    0.15,
    Basis::Assumed,
    &CTSIM_ASSUMPTION,
    "radial thickness of contacts and markers (mm); calibrated on clinical SenSight CTs (specs/20 §15), 0.25 before version 0.3; the full set sweeps 0.1, 0.25 and 0.35",
);
pub const WALL_LEVELS_MM: [f64; 3] = [0.1, 0.25, 0.35];
pub const WALL_0_2_MM: f64 = 0.25;
pub const LUMEN_RADIUS: Dim = dim(
    0.2,
    Basis::Assumed,
    &CTSIM_ASSUMPTION,
    "stylet lumen radius, fluid-filled (mm)",
);
pub const COIL_RADIUS: Dim = dim(
    0.32,
    Basis::Assumed,
    &CTSIM_ASSUMPTION,
    "helical conductor coil radius (mm)",
);
pub const WIRE_RADIUS: Dim = dim(
    0.025,
    Basis::Assumed,
    &CTSIM_ASSUMPTION,
    "conductor wire radius (mm)",
);
pub const COIL_FILARS: usize = 8;
pub const COIL_FILAR_PITCH: Dim = dim(
    0.96,
    Basis::Assumed,
    &CTSIM_ASSUMPTION,
    "pitch of one filar (mm); 8 filars",
);
/// Centre-line radius of the close-wound conductor coil of the `conductor fill` sweep (mm).
pub const FILL_COIL_RADIUS: Dim = dim(
    0.4,
    Basis::Assumed,
    &CTSIM_ASSUMPTION,
    "centre-line radius of the close-wound conductor coil of the conductor-fill sweep (mm)",
);
/// Conductor fill: platinum-iridium cross-section of the close-wound conductor coil per mm of
/// lead over that of a ring contact. Calibrated on the shaft above the marker of clinical
/// SenSight CTs (specs/20 §15); version 0.2 used the thin 8-filar coil (sweep level
/// `conductor thin coil`).
pub const CONDUCTOR_FILL: Dim = dim(
    0.05,
    Basis::Assumed,
    &CTSIM_ASSUMPTION,
    "conductor cross-section per mm of lead over that of a ring contact; calibrated on clinical SenSight CTs",
);
pub const CONDUCTOR_FILL_LEVELS: [f64; 2] = [0.2, 0.4];
/// Proximal shift of the SenSight marker against the manual's figure (mm), measured on
/// clinical SenSight CTs (specs/20 §15); other models keep their stated or drawn position.
pub const SENSIGHT_MARKER_OFFSET: Dim = dim(
    0.2,
    Basis::Assumed,
    &CTSIM_ASSUMPTION,
    "proximal shift of the SenSight orientation marker against Figure 1 (mm); measured on clinical CTs",
);
/// Marker axial offsets of the sweep (mm); 0 is the position of version 0.2.
pub const MARKER_OFFSETS_MM: [f64; 2] = [0.0, 0.4];
pub const FILLET: Dim = dim(
    0.05,
    Basis::Assumed,
    &CTSIM_ASSUMPTION,
    "edge rounding radius of metal parts (mm)",
);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LevelKind {
    Ring,
    Segmented,
}

#[derive(Clone, Copy, Debug)]
pub enum MarkerDims {
    None,
    /// Two rings joined by a solid strip facing segment A; the rest of the circumference
    /// between the rings is a window. `gap` runs from the most proximal contact to the
    /// marker's distal end.
    Window {
        gap: Dim,
        ring: Dim,
        window: Dim,
        solid_arc: Dim,
    },
    /// SenSight: two triangular shell pieces with one axis-parallel fixed edge each. The
    /// distal piece is widest at its distal end and extends clockwise from its fixed edge;
    /// the proximal piece is widest at its proximal end and extends counter-clockwise.
    Sails {
        gap: Dim,
        piece: Dim,
        piece_gap: Dim,
        wide_arc: Dim,
        distal_edge: Dim,
        proximal_edge: Dim,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct LeadDims {
    pub diameter: Dim,
    /// Distal end to the distal edge of the first contact level; 0 for a dome-tip contact.
    pub tip: Dim,
    pub tip_contact: bool,
    pub contact_length: Dim,
    pub spacing: Dim,
    pub levels: &'static [LevelKind],
    pub segment_arc: Option<Dim>,
    pub marker: MarkerDims,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Hash)]
pub enum LeadModel {
    #[serde(rename = "Boston Scientific Vercise Directed")]
    BostonVerciseDirected,
    #[serde(rename = "Boston Scientific Vercise Cartesia HX")]
    BostonCartesiaHx,
    #[serde(rename = "Boston Scientific Vercise Cartesia X")]
    BostonCartesiaX,
    #[serde(rename = "Abbott Directed 6172 (short)")]
    Abbott6172,
    #[serde(rename = "Abbott Directed 6173 (long)")]
    Abbott6173,
    #[serde(rename = "Medtronic B33005")]
    MedtronicB33005,
    #[serde(rename = "Medtronic B33015")]
    MedtronicB33015,
    #[serde(rename = "Medtronic 3389")]
    Medtronic3389,
}

const RING4: &[LevelKind] = &[LevelKind::Ring; 4];
const DIR8: &[LevelKind] = &[
    LevelKind::Ring,
    LevelKind::Segmented,
    LevelKind::Segmented,
    LevelKind::Ring,
];
const CARTESIA_X: &[LevelKind] = &[
    LevelKind::Segmented,
    LevelKind::Segmented,
    LevelKind::Segmented,
    LevelKind::Segmented,
    LevelKind::Segmented,
    LevelKind::Ring,
];
const CARTESIA_HX: &[LevelKind] = &[
    LevelKind::Segmented,
    LevelKind::Segmented,
    LevelKind::Segmented,
    LevelKind::Segmented,
    LevelKind::Ring,
    LevelKind::Ring,
    LevelKind::Ring,
    LevelKind::Ring,
];

const SENSIGHT_MARKER: MarkerDims = MarkerDims::Sails {
    gap: dim(
        3.4,
        Basis::Figure,
        &MEDTRONIC_SENSIGHT,
        "Figure 1: electrode 3 to the distal orientation marker",
    ),
    piece: dim(
        2.4,
        Basis::Figure,
        &MEDTRONIC_SENSIGHT,
        "Figure 1: length of each orientation marker",
    ),
    piece_gap: dim(
        0.1,
        Basis::Figure,
        &MEDTRONIC_SENSIGHT,
        "Figure 1: gap between the two orientation markers",
    ),
    wide_arc: dim(
        72.0,
        Basis::Figure,
        &MEDTRONIC_SENSIGHT,
        "Figure 3: arc of an orientation marker at its wide end (deg)",
    ),
    distal_edge: dim(
        255.0,
        Basis::Figure,
        &MEDTRONIC_SENSIGHT,
        "Figure 3: fixed edge of the distal marker, on the counter-clockwise side of its wide end (deg)",
    ),
    proximal_edge: dim(
        45.0,
        Basis::Secondary,
        &HUNSCHE_2024,
        "fixed edges 210 deg apart; Figure 3 of the manual reads 37 +/- 10 deg, on the clockwise side of the wide end (deg)",
    ),
};

const fn boston_window(gap: Dim, window: Dim) -> MarkerDims {
    MarkerDims::Window {
        gap,
        ring: dim(
            0.5,
            Basis::Figure,
            &BOSTON_VERCISE,
            "Tables 22-24 drawings: marker end rings",
        ),
        window,
        solid_arc: dim(
            150.0,
            Basis::Assumed,
            &CTSIM_ASSUMPTION,
            "solid portion of the marker (deg): the Boston Scientific Vercise manual 92328632-10 (Figure 11, Table 18 drawing) shows it wider than the window but states no angle; middle of the range 120-180 swept by the full set",
        ),
    }
}

const BOSTON_DIAMETER: Dim = dim(
    1.3,
    Basis::Stated,
    &BOSTON_VERCISE,
    "Tables 22-24: lead diameter",
);
const BOSTON_CONTACT: Dim = dim(
    1.5,
    Basis::Stated,
    &BOSTON_VERCISE,
    "Tables 22-24: contact length",
);
const BOSTON_SPACING: Dim = dim(
    0.5,
    Basis::Stated,
    &BOSTON_VERCISE,
    "Tables 22-24: contact spacing (axial)",
);
const BOSTON_ARC: Dim = dim(
    90.0,
    Basis::Stated,
    &BOSTON_VERCISE,
    "Directional Leads: each segmented contact covers 90 degrees",
);
const SENSIGHT_DIAMETER: Dim = dim(
    1.36,
    Basis::Stated,
    &MEDTRONIC_SENSIGHT,
    "Table 1: lead diameter",
);
const SENSIGHT_TIP: Dim = dim(
    1.0,
    Basis::Stated,
    &MEDTRONIC_SENSIGHT,
    "Table 1: distal tip distance",
);
const SENSIGHT_CONTACT: Dim = dim(
    1.5,
    Basis::Stated,
    &MEDTRONIC_SENSIGHT,
    "Figures 1, 2: electrode length",
);
const SENSIGHT_ARC: Dim = dim(
    100.0,
    Basis::Figure,
    &MEDTRONIC_SENSIGHT,
    "Figure 3: arc of an electrode segment (deg)",
);
const ABBOTT_DIAMETER: Dim = dim(
    1.29,
    Basis::Stated,
    &ABBOTT_INFINITY,
    "Table 6: lead diameter",
);
const ABBOTT_TIP: Dim = dim(
    1.0,
    Basis::Assumed,
    &CTSIM_ASSUMPTION,
    "inactive lead tip length (not stated)",
);
const ABBOTT_CONTACT: Dim = dim(
    1.5,
    Basis::Stated,
    &ABBOTT_INFINITY,
    "Table 6: electrode length",
);
const ABBOTT_ARC: Dim = dim(
    102.0,
    Basis::Secondary,
    &ABBOTT_REVIEW,
    "segments 1.15 mm wide on a 1.29 mm lead (deg)",
);
const ABBOTT_MARKER: MarkerDims = MarkerDims::Window {
    gap: dim(
        1.4,
        Basis::Figure,
        &ABBOTT_INFINITY,
        "Table 1 X-ray images: electrode 4 to the directional marker",
    ),
    ring: dim(
        0.3,
        Basis::Figure,
        &ABBOTT_INFINITY,
        "Table 1 X-ray images: marker bands",
    ),
    window: dim(
        1.0,
        Basis::Figure,
        &ABBOTT_INFINITY,
        "Table 1 X-ray images: between the marker bands",
    ),
    solid_arc: dim(
        90.0,
        Basis::Figure,
        &ABBOTT_INFINITY,
        "Table 1 X-ray images, low confidence: projected strip width 0.56 of the lead face-on (2 asin = 68 deg) and 0.31 of the radius edge-on (93 deg); range 60-150 swept by the full set",
    ),
};

pub const BOSTON_MARKER_ARC_RANGE_DEG: [f64; 2] = [120.0, 180.0];
pub const ABBOTT_MARKER_ARC_RANGE_DEG: [f64; 2] = [60.0, 150.0];

impl LeadModel {
    pub const ALL: [LeadModel; 8] = [
        LeadModel::BostonVerciseDirected,
        LeadModel::BostonCartesiaHx,
        LeadModel::BostonCartesiaX,
        LeadModel::Abbott6172,
        LeadModel::Abbott6173,
        LeadModel::MedtronicB33005,
        LeadModel::MedtronicB33015,
        LeadModel::Medtronic3389,
    ];

    /// The electrode-catalogue name (`elmodel`); the only thing taken from the catalogue.
    pub fn catalogue_name(self) -> &'static str {
        match self {
            LeadModel::BostonVerciseDirected => "Boston Scientific Vercise Directed",
            LeadModel::BostonCartesiaHx => "Boston Scientific Vercise Cartesia HX",
            LeadModel::BostonCartesiaX => "Boston Scientific Vercise Cartesia X",
            LeadModel::Abbott6172 => "Abbott Directed 6172 (short)",
            LeadModel::Abbott6173 => "Abbott Directed 6173 (long)",
            LeadModel::MedtronicB33005 => "Medtronic B33005",
            LeadModel::MedtronicB33015 => "Medtronic B33015",
            LeadModel::Medtronic3389 => "Medtronic 3389",
        }
    }

    pub fn from_name(name: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|m| m.catalogue_name() == name)
            .ok_or_else(|| SimError::UnknownModel(name.to_owned()))
    }

    pub fn is_directional(self) -> bool {
        self.dims().levels.contains(&LevelKind::Segmented)
    }

    /// Segments B and C follow A counter-clockwise (+1) or clockwise (-1), seen from proximal
    /// (specs/09: Abbott 6172 / 6173 clockwise).
    pub fn segment_sense(self) -> f64 {
        match self {
            LeadModel::Abbott6172 | LeadModel::Abbott6173 => -1.0,
            _ => 1.0,
        }
    }

    /// Model azimuth of segment `k` (0 = A, 1 = B, 2 = C).
    pub fn segment_azimuth_deg(self, k: usize) -> f64 {
        (SEGMENT_A_DEG + self.segment_sense() * 120.0 * k as f64).rem_euclid(360.0)
    }

    /// Range of the marker's solid arc that the full set sweeps (window markers only).
    pub fn marker_arc_range_deg(self) -> Option<[f64; 2]> {
        match self.family() {
            "boston" => Some(BOSTON_MARKER_ARC_RANGE_DEG),
            "abbott" => Some(ABBOTT_MARKER_ARC_RANGE_DEG),
            _ => None,
        }
    }

    /// Marker shift used when a case does not set one (mm): SenSight only, measured on clinical
    /// CTs; the other markers keep their stated or drawn position.
    pub fn default_marker_offset_mm(self) -> f64 {
        if self.family() == "sensight" {
            SENSIGHT_MARKER_OFFSET.value
        } else {
            0.0
        }
    }

    pub fn family(self) -> &'static str {
        match self {
            LeadModel::BostonVerciseDirected
            | LeadModel::BostonCartesiaHx
            | LeadModel::BostonCartesiaX => "boston",
            LeadModel::Abbott6172 | LeadModel::Abbott6173 => "abbott",
            LeadModel::MedtronicB33005 | LeadModel::MedtronicB33015 => "sensight",
            LeadModel::Medtronic3389 => "ring",
        }
    }

    pub fn dims(self) -> LeadDims {
        match self {
            LeadModel::BostonVerciseDirected => LeadDims {
                diameter: BOSTON_DIAMETER,
                tip: dim(0.0, Basis::Stated, &BOSTON_VERCISE, "Table 22: dome tip contact"),
                tip_contact: true,
                contact_length: BOSTON_CONTACT,
                spacing: BOSTON_SPACING,
                levels: DIR8,
                segment_arc: Some(BOSTON_ARC),
                marker: boston_window(
                    dim(2.0, Basis::Figure, &BOSTON_VERCISE, "Table 22 drawing: array span to the radiopaque marker"),
                    dim(2.0, Basis::Figure, &BOSTON_VERCISE, "Table 22 drawing: marker window"),
                ),
            },
            LeadModel::BostonCartesiaHx => LeadDims {
                diameter: BOSTON_DIAMETER,
                tip: dim(1.0, Basis::Figure, &BOSTON_VERCISE, "Table 24 drawing: non-contact tip"),
                tip_contact: false,
                contact_length: BOSTON_CONTACT,
                spacing: BOSTON_SPACING,
                levels: CARTESIA_HX,
                segment_arc: Some(BOSTON_ARC),
                marker: boston_window(
                    dim(2.0, Basis::Figure, &BOSTON_VERCISE, "Table 24: stated distal length 24.5 mm ends at the marker's proximal end; drawing (re-measured): marker 6.0 mm = rings 0.5 + window 5.0 + 0.5, about 2 mm above the array"),
                    dim(5.0, Basis::Figure, &BOSTON_VERCISE, "Table 24 drawing: marker window, 5.0 of the 6.0 mm dark length"),
                ),
            },
            LeadModel::BostonCartesiaX => LeadDims {
                diameter: BOSTON_DIAMETER,
                tip: dim(1.0, Basis::Figure, &BOSTON_VERCISE, "Table 23 drawing: non-contact tip"),
                tip_contact: false,
                contact_length: BOSTON_CONTACT,
                spacing: BOSTON_SPACING,
                levels: CARTESIA_X,
                segment_arc: Some(BOSTON_ARC),
                marker: boston_window(
                    dim(2.0, Basis::Figure, &BOSTON_VERCISE, "Table 23: stated distal length 20.5 mm ends at the marker's proximal end; drawing (re-measured): marker 6.0 mm = rings 0.5 + window 5.0 + 0.5, about 2 mm above the array"),
                    dim(5.0, Basis::Figure, &BOSTON_VERCISE, "Table 23 drawing: marker window, 5.0 of the 6.0 mm dark length"),
                ),
            },
            LeadModel::Abbott6172 => LeadDims {
                diameter: ABBOTT_DIAMETER,
                tip: ABBOTT_TIP,
                tip_contact: false,
                contact_length: ABBOTT_CONTACT,
                spacing: dim(0.5, Basis::Stated, &ABBOTT_INFINITY, "Table 6: length between electrodes, 6172"),
                levels: DIR8,
                segment_arc: Some(ABBOTT_ARC),
                marker: ABBOTT_MARKER,
            },
            LeadModel::Abbott6173 => LeadDims {
                diameter: ABBOTT_DIAMETER,
                tip: ABBOTT_TIP,
                tip_contact: false,
                contact_length: ABBOTT_CONTACT,
                spacing: dim(1.5, Basis::Stated, &ABBOTT_INFINITY, "Table 6: length between electrodes, 6173"),
                levels: DIR8,
                segment_arc: Some(ABBOTT_ARC),
                marker: ABBOTT_MARKER,
            },
            LeadModel::MedtronicB33005 => LeadDims {
                diameter: SENSIGHT_DIAMETER,
                tip: SENSIGHT_TIP,
                tip_contact: false,
                contact_length: SENSIGHT_CONTACT,
                spacing: dim(0.5, Basis::Stated, &MEDTRONIC_SENSIGHT, "Electrode spacing and numbering: B33005 0.5 mm"),
                levels: DIR8,
                segment_arc: Some(SENSIGHT_ARC),
                marker: SENSIGHT_MARKER,
            },
            LeadModel::MedtronicB33015 => LeadDims {
                diameter: SENSIGHT_DIAMETER,
                tip: SENSIGHT_TIP,
                tip_contact: false,
                contact_length: SENSIGHT_CONTACT,
                spacing: dim(1.5, Basis::Stated, &MEDTRONIC_SENSIGHT, "Electrode spacing and numbering: B33015 1.5 mm"),
                levels: DIR8,
                segment_arc: Some(SENSIGHT_ARC),
                marker: SENSIGHT_MARKER,
            },
            LeadModel::Medtronic3389 => LeadDims {
                diameter: dim(1.27, Basis::Stated, &MEDTRONIC_3389, "Device specifications: diameter"),
                tip: dim(1.5, Basis::Stated, &MEDTRONIC_3389, "Device specifications: distal tip distance"),
                tip_contact: false,
                contact_length: dim(1.5, Basis::Stated, &MEDTRONIC_3389, "Device specifications: electrode length"),
                spacing: dim(0.5, Basis::Stated, &MEDTRONIC_3389, "Device specifications: electrode spacing, 3389"),
                levels: RING4,
                segment_arc: None,
                marker: MarkerDims::None,
            },
        }
    }

    /// Conductor material (1 = platinum-iridium) and where it is stated, per family.
    pub fn conductor_material(self) -> Dim {
        match self.family() {
            "ring" => dim(
                1.0,
                Basis::Stated,
                &MEDTRONIC_3389,
                "materials table: conductor wire platinum-iridium",
            ),
            "sensight" => dim(
                1.0,
                Basis::Stated,
                &MEDTRONIC_SENSIGHT,
                "materials list: polyurethane, platinum iridium (the conductor is not itemised)",
            ),
            _ => dim(
                1.0,
                Basis::Assumed,
                &CTSIM_ASSUMPTION,
                "conductor material: platinum-iridium assumed",
            ),
        }
    }

    /// Every dimension with its source, for `truth.json` and the report.
    pub fn sources(self) -> Vec<serde_json::Value> {
        let d = self.dims();
        let mut out = vec![
            ("diameter_mm", d.diameter),
            ("tip_mm", d.tip),
            ("contact_length_mm", d.contact_length),
            ("spacing_mm", d.spacing),
        ];
        if let Some(a) = d.segment_arc {
            out.push(("segment_arc_deg", a));
        }
        match d.marker {
            MarkerDims::None => {}
            MarkerDims::Window {
                gap,
                ring,
                window,
                solid_arc,
            } => {
                out.push(("marker_gap_mm", gap));
                out.push(("marker_ring_mm", ring));
                out.push(("marker_window_mm", window));
                out.push(("marker_solid_arc_deg", solid_arc));
            }
            MarkerDims::Sails {
                gap,
                piece,
                piece_gap,
                wide_arc,
                distal_edge,
                proximal_edge,
            } => {
                out.push(("marker_gap_mm", gap));
                out.push(("marker_piece_mm", piece));
                out.push(("marker_piece_gap_mm", piece_gap));
                out.push(("marker_wide_arc_deg", wide_arc));
                out.push(("marker_distal_fixed_edge_deg", distal_edge));
                out.push(("marker_proximal_fixed_edge_deg", proximal_edge));
            }
        }
        for (name, v) in [
            ("wall_mm", WALL),
            ("lumen_radius_mm", LUMEN_RADIUS),
            ("coil_radius_mm", COIL_RADIUS),
            ("wire_radius_mm", WIRE_RADIUS),
            ("coil_filar_pitch_mm", COIL_FILAR_PITCH),
            ("fill_coil_radius_mm", FILL_COIL_RADIUS),
            ("conductor_fill", CONDUCTOR_FILL),
            ("conductor_material_pt_ir", self.conductor_material()),
            ("fillet_mm", FILLET),
        ] {
            out.push((name, v));
        }
        if self.family() == "sensight" {
            out.push(("marker_offset_mm", SENSIGHT_MARKER_OFFSET));
        }
        out.into_iter()
            .map(|(name, v)| {
                serde_json::json!({
                    "name": name,
                    "value": v.value,
                    "basis": v.basis,
                    "document": v.cite.document,
                    "url": v.cite.url,
                    "where": v.locator,
                })
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PerturbScale {
    None,
    Manufacturing,
    Stress,
}

/// Random geometric deviation of one simulated lead (specs/20 §15 rule 2).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Perturbation {
    pub diameter_mm: f64,
    pub level_shift_mm: Vec<f64>,
    pub contact_length_mm: Vec<f64>,
    pub segment_width_deg: Vec<f64>,
    pub marker_arc_deg: f64,
    pub marker_axial_mm: f64,
    pub marker_align_deg: f64,
    pub marker_length_mm: f64,
}

impl Perturbation {
    pub fn draw(rng: &mut ChaCha8, model: LeadModel, scale: PerturbScale) -> Self {
        let d = model.dims();
        let n_levels = d.levels.len();
        let n_segments = 3 * d
            .levels
            .iter()
            .filter(|l| **l == LevelKind::Segmented)
            .count();
        let (dim, arc, axial, align, marker_arc) = match scale {
            PerturbScale::None => {
                return Self {
                    level_shift_mm: vec![0.0; n_levels],
                    contact_length_mm: vec![0.0; n_levels],
                    segment_width_deg: vec![0.0; n_segments],
                    ..Self::default()
                }
            }
            PerturbScale::Manufacturing => (0.05, 5.0, 0.2, 3.0, 5.0),
            PerturbScale::Stress => (0.05, 5.0, 0.3, 3.0, 10.0),
        };
        Self {
            diameter_mm: rng.symmetric(dim),
            level_shift_mm: (0..n_levels).map(|_| rng.symmetric(dim)).collect(),
            contact_length_mm: (0..n_levels).map(|_| rng.symmetric(dim)).collect(),
            segment_width_deg: (0..n_segments).map(|_| rng.symmetric(arc)).collect(),
            marker_arc_deg: rng.symmetric(marker_arc),
            marker_axial_mm: rng.symmetric(axial),
            marker_align_deg: rng.symmetric(align),
            marker_length_mm: rng.symmetric(dim),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Shape {
    Full,
    Sector {
        centre_deg: f64,
        width_deg: f64,
    },
    /// Angular extent from the fixed edge: `[edge, edge + width(z)]` when `ccw`, else
    /// `[edge - width(z), edge]`; the width is linear in z, or a quarter circle from the wide
    /// end when `curved`.
    Taper {
        edge_deg: f64,
        width_z0_deg: f64,
        width_z1_deg: f64,
        ccw: bool,
        curved: bool,
    },
}

#[derive(Clone, Debug, Serialize)]
pub struct Part {
    pub label: String,
    pub z0: f64,
    pub z1: f64,
    pub r_in: f64,
    pub r_out: f64,
    pub shape: Shape,
    pub dome: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct Level {
    pub z0: f64,
    pub z1: f64,
    pub kind: LevelKind,
}

/// Lead in its model frame: z from the distal apex along the lead (proximal), model azimuth
/// from +x counter-clockwise seen from the proximal end, segment A at 90° (+y).
#[derive(Clone, Debug, Serialize)]
pub struct LeadGeometry {
    pub model: LeadModel,
    pub radius: f64,
    pub wall: f64,
    pub levels: Vec<Level>,
    pub parts: Vec<Part>,
    pub head_z: f64,
    pub tail_z: f64,
    pub top_feature_z: f64,
    pub coil_z0: f64,
    pub coil: Coil,
}

pub const SEGMENT_A_DEG: f64 = 90.0;

/// Values of the simulator's own assumptions for one case; `None` keeps the default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GeometryOverrides {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_mm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub marker_solid_arc_deg: Option<f64>,
    /// Conductor fill of the close-wound coil, one filar per electrode (`Coil::close_wound`;
    /// default `CONDUCTOR_FILL`, levels `CONDUCTOR_FILL_LEVELS`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conductor_fill: Option<f64>,
    /// The thin 8-filar coil of version 0.2 instead of the close-wound coil.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub thin_coil: bool,
    /// Added to the marker's distance from the contact array (mm); default
    /// `LeadModel::default_marker_offset_mm`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub marker_offset_mm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sensight_pieces: Option<PieceShape>,
    /// Version 0.2 values for every unset field: wall `WALL_0_2_MM`, the thin coil, no marker
    /// offset. A saved case without this field was written before version 0.3 and gets them.
    #[serde(default = "written_before_0_3")]
    pub defaults_0_2: bool,
}

fn written_before_0_3() -> bool {
    true
}

impl GeometryOverrides {
    pub fn version_0_2() -> Self {
        Self {
            defaults_0_2: true,
            ..Self::default()
        }
    }
}

/// Shape of the SenSight marker pieces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PieceShape {
    /// From the implant manual's Figures 1 and 3: 72° at the wide end, straight slanted edge.
    #[default]
    Manual,
    /// From the real-CT evidence of the sim-to-real research note of 2026-12-04 (pending the
    /// owner's sign-off): 90° at the wide end, curved slanted edge (the width falls as a
    /// quarter circle, `w = 90° · √(1 − s²)`, `s` the fraction from the wide end; the curve's
    /// form is the simulator's assumption). Same fixed edges as the detector catalogue, but a
    /// wider taper (mean width 71° against the catalogue's 58°), so it is not a catalogue-shape
    /// control: the detector reads its piece directions about 20° apart at polar 0.
    Curved90,
}

pub const CURVED_PIECE_ARC_DEG: f64 = 90.0;

/// Helical conductor coil: `filars` wires of radius `wire_radius` on a centre line of radius
/// `radius`, pitch `pitch` per filar.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Coil {
    pub filars: usize,
    pub radius: f64,
    pub wire_radius: f64,
    pub pitch: f64,
}

impl Coil {
    /// The close-wound coil whose platinum-iridium cross-section per mm of lead is `fill`
    /// times `contact_area`: with circumference `C` and helix angle `λ`, the wire radius is
    /// `C sin λ / (2N)` and the cross-section `π C² sin λ / (4N)`.
    pub fn close_wound(filars: usize, radius: f64, fill: f64, contact_area: f64) -> Self {
        let n = filars.max(1) as f64;
        let c = std::f64::consts::TAU * radius;
        let sin_l =
            (4.0 * n * fill * contact_area / (std::f64::consts::PI * c * c)).clamp(1e-3, 0.999);
        let cos_l = (1.0 - sin_l * sin_l).sqrt();
        Self {
            filars: filars.max(1),
            radius,
            wire_radius: c * sin_l / (2.0 * n),
            pitch: c * sin_l / cos_l,
        }
    }

    /// Platinum-iridium cross-section per mm of lead (mm²).
    pub fn area_per_length(&self) -> f64 {
        let c = std::f64::consts::TAU * self.radius;
        let sin_l = self.pitch / self.pitch.hypot(c);
        self.filars as f64 * std::f64::consts::PI * self.wire_radius.powi(2) / sin_l
    }
}

impl LeadGeometry {
    pub fn build(model: LeadModel, p: &Perturbation, o: &GeometryOverrides) -> Self {
        let d = model.dims();
        let radius = 0.5 * (d.diameter.value + p.diameter_mm);
        let wall = o.wall_mm.unwrap_or(if o.defaults_0_2 {
            WALL_0_2_MM
        } else {
            WALL.value
        });
        let r_in = radius - wall;
        let pitch = d.contact_length.value + d.spacing.value;
        let get = |v: &Vec<f64>, i: usize| v.get(i).copied().unwrap_or(0.0);
        let mut levels = Vec::new();
        let mut parts = Vec::new();
        let mut seg = 0;
        for (i, kind) in d.levels.iter().enumerate() {
            let dome = d.tip_contact && i == 0;
            let z0 = if dome {
                0.0
            } else {
                d.tip.value + i as f64 * pitch + get(&p.level_shift_mm, i)
            };
            let z1 = if dome {
                d.contact_length.value + get(&p.contact_length_mm, i)
            } else {
                z0 + d.contact_length.value + get(&p.contact_length_mm, i)
            };
            levels.push(Level {
                z0,
                z1,
                kind: *kind,
            });
            match kind {
                LevelKind::Ring => parts.push(Part {
                    label: format!("level {}", i + 1),
                    z0,
                    z1,
                    r_in,
                    r_out: radius,
                    shape: Shape::Full,
                    dome,
                }),
                LevelKind::Segmented => {
                    let arc = d.segment_arc.map_or(90.0, |a| a.value);
                    for (k, name) in ["A", "B", "C"].iter().enumerate() {
                        parts.push(Part {
                            label: format!("level {} segment {name}", i + 1),
                            z0,
                            z1,
                            r_in,
                            r_out: radius,
                            shape: Shape::Sector {
                                centre_deg: model.segment_azimuth_deg(k),
                                width_deg: arc + get(&p.segment_width_deg, seg),
                            },
                            dome: false,
                        });
                        seg += 1;
                    }
                }
            }
        }
        let head_z = 0.5 * (levels[0].z0 + levels[0].z1);
        let t = levels.len().min(4) - 1;
        let tail_z = 0.5 * (levels[t].z0 + levels[t].z1);
        let array_top = levels.last().map_or(0.0, |l| l.z1);
        let mut top = array_top;
        let offset = o.marker_offset_mm.unwrap_or_else(|| {
            if o.defaults_0_2 {
                0.0
            } else {
                model.default_marker_offset_mm()
            }
        });
        let filars = d.levels.iter().map(|l| match l {
            LevelKind::Ring => 1,
            LevelKind::Segmented => 3,
        });
        let contact_area = std::f64::consts::PI * (radius * radius - r_in * r_in);
        let coil = if o.thin_coil || (o.defaults_0_2 && o.conductor_fill.is_none()) {
            Coil {
                filars: COIL_FILARS,
                radius: COIL_RADIUS.value,
                wire_radius: WIRE_RADIUS.value,
                pitch: COIL_FILAR_PITCH.value,
            }
        } else {
            Coil::close_wound(
                filars.sum::<usize>(),
                FILL_COIL_RADIUS.value,
                o.conductor_fill.unwrap_or(CONDUCTOR_FILL.value),
                contact_area,
            )
        };
        match d.marker {
            MarkerDims::None => {}
            MarkerDims::Window {
                gap,
                ring,
                window,
                solid_arc,
            } => {
                let m0 = array_top + gap.value + offset + p.marker_axial_mm;
                let w = window.value + p.marker_length_mm;
                let m1 = m0 + ring.value;
                let m2 = m1 + w;
                let m3 = m2 + ring.value;
                for (label, a, b, shape) in [
                    ("marker distal ring", m0, m1, Shape::Full),
                    (
                        "marker strip",
                        m1,
                        m2,
                        Shape::Sector {
                            centre_deg: SEGMENT_A_DEG + p.marker_align_deg,
                            width_deg: o.marker_solid_arc_deg.unwrap_or(solid_arc.value)
                                + p.marker_arc_deg,
                        },
                    ),
                    ("marker proximal ring", m2, m3, Shape::Full),
                ] {
                    parts.push(Part {
                        label: label.into(),
                        z0: a,
                        z1: b,
                        r_in,
                        r_out: radius,
                        shape,
                        dome: false,
                    });
                }
                top = m3;
            }
            MarkerDims::Sails {
                gap,
                piece,
                piece_gap,
                wide_arc,
                distal_edge,
                proximal_edge,
            } => {
                let len = piece.value + p.marker_length_mm;
                let curved = o.sensight_pieces == Some(PieceShape::Curved90);
                let w = if curved {
                    CURVED_PIECE_ARC_DEG
                } else {
                    wide_arc.value
                } + p.marker_arc_deg;
                let d0 = array_top + gap.value + offset + p.marker_axial_mm;
                let d1 = d0 + len;
                let p0 = d1 + piece_gap.value;
                let p1 = p0 + len;
                parts.push(Part {
                    label: "distal orientation marker (segment b)".into(),
                    z0: d0,
                    z1: d1,
                    r_in,
                    r_out: radius,
                    shape: Shape::Taper {
                        edge_deg: distal_edge.value + p.marker_align_deg,
                        width_z0_deg: w,
                        width_z1_deg: 0.0,
                        ccw: false,
                        curved,
                    },
                    dome: false,
                });
                parts.push(Part {
                    label: "proximal orientation marker (segment a)".into(),
                    z0: p0,
                    z1: p1,
                    r_in,
                    r_out: radius,
                    shape: Shape::Taper {
                        edge_deg: proximal_edge.value + p.marker_align_deg,
                        width_z0_deg: 0.0,
                        width_z1_deg: w,
                        ccw: true,
                        curved,
                    },
                    dome: false,
                });
                top = p1;
            }
        }
        Self {
            model,
            radius,
            wall,
            coil_z0: levels[0].z0.max(radius),
            coil,
            levels,
            parts,
            head_z,
            tail_z,
            top_feature_z: top,
        }
    }

    fn part_contains(&self, part: &Part, r: f64, phi: f64, z: f64) -> bool {
        if z < part.z0 || z > part.z1 {
            return false;
        }
        let f = FILLET.value;
        if part.dome && z < self.radius {
            let d = (r * r + (z - self.radius).powi(2)).sqrt();
            return d >= self.radius - self.wall && d <= self.radius;
        }
        if r < part.r_in || r > part.r_out {
            return false;
        }
        let edge_deg = match part.shape {
            Shape::Full => None,
            Shape::Sector {
                centre_deg,
                width_deg,
            } => {
                let off = wrap_deg(phi - centre_deg).abs();
                if off > 0.5 * width_deg {
                    return false;
                }
                Some(0.5 * width_deg - off)
            }
            Shape::Taper {
                edge_deg,
                width_z0_deg,
                width_z1_deg,
                ccw,
                curved,
            } => {
                let t = if part.z1 > part.z0 {
                    (z - part.z0) / (part.z1 - part.z0)
                } else {
                    0.0
                };
                let w = if curved {
                    let (wide, s) = if width_z0_deg >= width_z1_deg {
                        (width_z0_deg, t)
                    } else {
                        (width_z1_deg, 1.0 - t)
                    };
                    if catalogue_knots() {
                        wide / 90.0 * knot_width(if ccw { &PROXIMAL_KNOTS } else { &DISTAL_KNOTS }, s)
                    } else {
                        wide * (1.0 - s * s).max(0.0).sqrt()
                    }
                } else {
                    width_z0_deg + t * (width_z1_deg - width_z0_deg)
                };
                let off = if ccw {
                    (phi - edge_deg).rem_euclid(360.0)
                } else {
                    (edge_deg - phi).rem_euclid(360.0)
                };
                if off > w {
                    return false;
                }
                Some(off.min(w - off))
            }
        };
        if r > part.r_out - f {
            let rr = r - (part.r_out - f);
            let dz = if part.dome {
                part.z1 - z
            } else {
                (z - part.z0).min(part.z1 - z)
            };
            if dz < f && rr.hypot(f - dz) > f {
                return false;
            }
            if let Some(e) = edge_deg {
                let s = e.to_radians() * r;
                if s < f && rr.hypot(f - s) > f {
                    return false;
                }
            }
        }
        true
    }

    /// 0 = outside the lead, 1 = polyurethane, 2 = platinum–iridium, 3 = lumen fluid.
    pub fn material_at(&self, x: f64, y: f64, z: f64, length: f64) -> u8 {
        if !(0.0..=length).contains(&z) {
            return 0;
        }
        let r2 = x * x + y * y;
        let rad = self.radius;
        let inside = if z < rad {
            r2 + (z - rad).powi(2) <= rad * rad
        } else {
            r2 <= rad * rad
        };
        if !inside {
            return 0;
        }
        let r = r2.sqrt();
        let phi = y.atan2(x).to_degrees();
        if self.parts.iter().any(|p| self.part_contains(p, r, phi, z)) {
            return 2;
        }
        let wr = self.coil.wire_radius;
        let rh = self.coil.radius;
        if z >= self.coil_z0 && (r - rh).abs() <= wr {
            let pitch = self.coil.pitch;
            let spacing = std::f64::consts::TAU / self.coil.filars as f64;
            let phase = (phi.to_radians() - std::f64::consts::TAU * z / pitch).rem_euclid(spacing);
            let s = phase.min(spacing - phase) * rh;
            let sin_psi = pitch / (pitch.hypot(std::f64::consts::TAU * rh));
            if (r - rh).hypot(s * sin_psi) <= wr {
                return 2;
            }
        }
        if r < LUMEN_RADIUS.value && z > rad {
            return 3;
        }
        1
    }
}

const DISTAL_KNOTS: [(f64, f64); 6] = [
    (0.0, 90.0),
    (0.358_7, 70.0),
    (0.706_5, 46.0),
    (0.858_7, 32.0),
    (0.945_7, 20.0),
    (1.0, 6.0),
];
const PROXIMAL_KNOTS: [(f64, f64); 6] = [
    (0.0, 89.0),
    (0.402_2, 66.0),
    (0.684_8, 46.0),
    (0.858_7, 30.0),
    (0.967_4, 14.0),
    (1.0, 4.0),
];

fn catalogue_knots() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DBSLOC_CTSIM_PIECE_KNOTS").is_ok_and(|v| v == "catalogue"))
}

fn knot_width(knots: &[(f64, f64)], s: f64) -> f64 {
    for pair in knots.windows(2) {
        let ((s0, w0), (s1, w1)) = (pair[0], pair[1]);
        if s <= s1 {
            return w0 + (w1 - w0) * ((s - s0) / (s1 - s0)).clamp(0.0, 1.0);
        }
    }
    knots.last().map_or(0.0, |k| k.1)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn head_and_tail_follow_the_published_layout() {
        let none = Perturbation::default();
        let g = LeadGeometry::build(
            LeadModel::MedtronicB33005,
            &none,
            &GeometryOverrides::default(),
        );
        assert!((g.head_z - 1.75).abs() < 1e-12);
        assert!((g.tail_z - g.head_z - 6.0).abs() < 1e-12);
        let b = LeadGeometry::build(
            LeadModel::BostonVerciseDirected,
            &none,
            &GeometryOverrides::default(),
        );
        assert!((b.head_z - 0.75).abs() < 1e-12);
        assert!((b.levels[3].z1 - 7.5).abs() < 1e-12, "array span 7.5 mm");
        let x = LeadGeometry::build(
            LeadModel::BostonCartesiaX,
            &none,
            &GeometryOverrides::default(),
        );
        assert!(
            (x.top_feature_z - 20.5).abs() < 1e-9,
            "distal length 20.5 mm"
        );
        let hx = LeadGeometry::build(
            LeadModel::BostonCartesiaHx,
            &none,
            &GeometryOverrides::default(),
        );
        assert!(
            (hx.top_feature_z - 24.5).abs() < 1e-9,
            "distal length 24.5 mm"
        );
        let r = LeadGeometry::build(
            LeadModel::Medtronic3389,
            &none,
            &GeometryOverrides::default(),
        );
        assert!((r.head_z - 2.25).abs() < 1e-12);
        assert!(!LeadModel::Medtronic3389.is_directional());
    }

    #[test]
    fn segments_and_markers_face_their_documented_directions() {
        let none = Perturbation::default();
        let g = LeadGeometry::build(
            LeadModel::BostonVerciseDirected,
            &none,
            &GeometryOverrides::default(),
        );
        let r = g.radius - 0.05;
        let z_seg = 0.5 * (g.levels[1].z0 + g.levels[1].z1);
        let at = |deg: f64, z: f64| {
            let a = f64::to_radians(deg);
            g.material_at(r * a.cos(), r * a.sin(), z, 40.0)
        };
        assert_eq!(at(90.0, z_seg), 2);
        assert_eq!(at(150.0, z_seg), 1, "gap between A and B");
        let strip = g.parts.iter().find(|p| p.label == "marker strip").unwrap();
        let zm = 0.5 * (strip.z0 + strip.z1);
        assert_eq!(at(90.0, zm), 2);
        assert_eq!(at(270.0, zm), 1, "window opposite the solid portion");
        let s = LeadGeometry::build(
            LeadModel::MedtronicB33005,
            &none,
            &GeometryOverrides::default(),
        );
        let rs = s.radius - 0.05;
        let ats = |deg: f64, z: f64| {
            let a = f64::to_radians(deg);
            s.material_at(rs * a.cos(), rs * a.sin(), z, 40.0)
        };
        let distal = &s.parts[s.parts.len() - 2];
        let proximal = &s.parts[s.parts.len() - 1];
        assert_eq!(
            ats(210.0, distal.z0 + 0.2),
            2,
            "distal piece wide end faces b"
        );
        assert_eq!(ats(90.0, distal.z0 + 0.2), 1);
        assert_eq!(
            ats(90.0, proximal.z1 - 0.2),
            2,
            "proximal piece wide end faces a"
        );
        assert_eq!(
            ats(90.0 + 30.0, proximal.z0 + 0.3),
            1,
            "narrow end of the taper"
        );
    }

    #[test]
    fn sensight_pieces_keep_their_fixed_edges() {
        let none = Perturbation::default();
        let s = LeadGeometry::build(
            LeadModel::MedtronicB33005,
            &none,
            &GeometryOverrides::default(),
        );
        let r = s.radius - 0.05;
        let at = |deg: f64, z: f64| {
            let a = f64::to_radians(deg);
            s.material_at(r * a.cos(), r * a.sin(), z, 40.0)
        };
        let distal = &s.parts[s.parts.len() - 2];
        let proximal = &s.parts[s.parts.len() - 1];
        for f in [0.1, 0.5, 0.85] {
            let zd = distal.z0 + f * (distal.z1 - distal.z0);
            assert_eq!(
                at(255.0 - 2.0, zd),
                2,
                "distal fixed edge at 255, inside at {f}"
            );
            assert_eq!(
                at(255.0 + 2.0, zd),
                1,
                "distal piece ends at its fixed edge"
            );
            let zp = proximal.z0 + f * (proximal.z1 - proximal.z0);
            assert_eq!(
                at(45.0 + 2.0, zp),
                2,
                "proximal fixed edge at 45, inside at {f}"
            );
            assert_eq!(
                at(45.0 - 2.0, zp),
                1,
                "proximal piece ends at its fixed edge"
            );
        }
        assert_eq!(
            at(255.0 - 60.0, distal.z0 + 0.1),
            2,
            "distal piece wide at its distal end"
        );
        assert_eq!(
            at(255.0 - 60.0, distal.z1 - 0.1),
            1,
            "and narrow at its proximal end"
        );
        assert_eq!(
            at(45.0 + 60.0, proximal.z1 - 0.1),
            2,
            "proximal piece wide at its proximal end"
        );
        assert_eq!(
            at(45.0 + 60.0, proximal.z0 + 0.1),
            1,
            "and narrow at its distal end"
        );
    }

    #[test]
    fn abbott_segments_run_clockwise() {
        let none = Perturbation::default();
        let o = GeometryOverrides::default();
        let a = LeadGeometry::build(LeadModel::Abbott6172, &none, &o);
        let b = LeadGeometry::build(LeadModel::BostonVerciseDirected, &none, &o);
        let centre = |g: &LeadGeometry, label: &str| {
            g.parts
                .iter()
                .find(|p| p.label == label)
                .map(|p| match p.shape {
                    Shape::Sector { centre_deg, .. } => centre_deg,
                    _ => f64::NAN,
                })
                .unwrap()
        };
        assert_eq!(centre(&a, "level 2 segment B"), 330.0);
        assert_eq!(centre(&a, "level 2 segment C"), 210.0);
        assert_eq!(centre(&b, "level 2 segment B"), 210.0);
        assert_eq!(centre(&b, "level 2 segment C"), 330.0);
    }

    #[test]
    fn overrides_change_wall_and_marker_arc() {
        let none = Perturbation::default();
        let o = GeometryOverrides {
            wall_mm: Some(0.35),
            marker_solid_arc_deg: Some(150.0),
            ..GeometryOverrides::default()
        };
        let g = LeadGeometry::build(LeadModel::Abbott6172, &none, &o);
        let strip = g.parts.iter().find(|p| p.label == "marker strip").unwrap();
        assert!((strip.r_out - strip.r_in - 0.35).abs() < 1e-12);
        assert!(
            matches!(strip.shape, Shape::Sector { width_deg, .. } if (width_deg - 150.0).abs() < 1e-12)
        );
    }

    #[test]
    fn calibrated_defaults_and_their_version_0_2_levels() {
        let none = Perturbation::default();
        let s = LeadGeometry::build(
            LeadModel::MedtronicB33005,
            &none,
            &GeometryOverrides::default(),
        );
        assert!((s.wall - 0.15).abs() < 1e-12);
        let contact = std::f64::consts::PI * (s.radius.powi(2) - (s.radius - s.wall).powi(2));
        assert!((s.coil.area_per_length() / contact - CONDUCTOR_FILL.value).abs() < 1e-9);
        let old = LeadGeometry::build(
            LeadModel::MedtronicB33005,
            &none,
            &GeometryOverrides {
                wall_mm: Some(0.25),
                thin_coil: true,
                marker_offset_mm: Some(0.0),
                ..GeometryOverrides::default()
            },
        );
        assert_eq!(old.coil.filars, COIL_FILARS);
        let first = |g: &LeadGeometry| g.parts[g.parts.len() - 2].z0;
        let flagged = LeadGeometry::build(
            LeadModel::MedtronicB33005,
            &none,
            &GeometryOverrides::version_0_2(),
        );
        assert_eq!(flagged.wall, old.wall);
        assert_eq!(flagged.coil.filars, old.coil.filars);
        assert_eq!(first(&flagged), first(&old));
        let saved: GeometryOverrides = serde_json::from_str("{}").unwrap();
        assert_eq!(saved, GeometryOverrides::version_0_2());
        assert!((old.coil.wire_radius - WIRE_RADIUS.value).abs() < 1e-12);
        assert!(
            (first(&s) - first(&old) - 0.2).abs() < 1e-12,
            "SenSight marker 0.2 mm proximal"
        );
        let b = |o: &GeometryOverrides| {
            LeadGeometry::build(LeadModel::BostonCartesiaX, &none, o).top_feature_z
        };
        assert_eq!(
            b(&GeometryOverrides::default()),
            b(&GeometryOverrides {
                marker_offset_mm: Some(0.0),
                ..GeometryOverrides::default()
            }),
            "Boston markers keep their drawn position"
        );
    }

    #[test]
    fn perturbations_stay_within_tolerance() {
        let mut rng = ChaCha8::new(11, 0);
        for _ in 0..50 {
            let p = Perturbation::draw(
                &mut rng,
                LeadModel::MedtronicB33005,
                PerturbScale::Manufacturing,
            );
            assert!(p.diameter_mm.abs() <= 0.05 && p.marker_axial_mm.abs() <= 0.2);
            assert!(p.marker_align_deg.abs() <= 3.0 && p.marker_arc_deg.abs() <= 5.0);
            assert!(p.segment_width_deg.iter().all(|v| v.abs() <= 5.0));
            let s = Perturbation::draw(&mut rng, LeadModel::MedtronicB33005, PerturbScale::Stress);
            assert!(s.marker_arc_deg.abs() <= 10.0 && s.marker_axial_mm.abs() <= 0.3);
        }
    }

    #[test]
    fn model_names_exist_in_the_electrode_catalogue() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../dbsloc/electrodes/data/catalogue.json");
        let text = std::fs::read_to_string(path).unwrap();
        let rows: Vec<serde_json::Value> = serde_json::from_str(&text).unwrap();
        let names: Vec<&str> = rows.iter().filter_map(|r| r["elmodel"].as_str()).collect();
        for m in LeadModel::ALL {
            assert!(
                names.contains(&m.catalogue_name()),
                "{}",
                m.catalogue_name()
            );
        }
    }
}

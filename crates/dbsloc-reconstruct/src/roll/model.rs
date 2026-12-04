// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use crate::electrode_catalog::{ElectrodeGeometry, MetalMaterial, MetalPart, MetalPartKind};

pub const CONDUCTOR_WEIGHT: f64 = 0.1;

pub struct LeadModel<'a> {
    pub parts: &'a [MetalPart],
    pub z_first: f64,
    pub r_out: f64,
    pub conductor_weight: f64,
}

pub fn arc_width(arc: [f64; 2]) -> f64 {
    (arc[1] - arc[0]).clamp(0.0, 360.0)
}

pub fn arc_contains(arc: [f64; 2], phi_deg: f64) -> bool {
    let width = arc[1] - arc[0];
    width >= 360.0 || (phi_deg - arc[0]).rem_euclid(360.0) <= width
}

pub fn is_marker(part: &MetalPart) -> bool {
    matches!(
        part.kind,
        MetalPartKind::Marker | MetalPartKind::MarkerPiece
    )
}

impl<'a> LeadModel<'a> {
    pub fn new(model: &'a ElectrodeGeometry) -> Option<LeadModel<'a>> {
        let parts = model.metal_parts();
        let r_out = parts
            .iter()
            .filter(|p| p.material == MetalMaterial::Ptir)
            .map(|p| p.r_out_mm)
            .fold(0.0, f64::max);
        (r_out > 0.0).then(|| LeadModel {
            parts,
            z_first: model.apex_to_first_level_mm(),
            r_out,
            conductor_weight: CONDUCTOR_WEIGHT,
        })
    }

    pub fn part_weight(&self, part: &MetalPart) -> f64 {
        match part.material {
            MetalMaterial::Ptir => 1.0,
            MetalMaterial::Conductor => self.conductor_weight,
        }
    }

    pub fn occupancy(&self, z_mm: f64, r_mm: f64, phi_deg: f64) -> f64 {
        let mut best = 0.0f64;
        for p in self.parts {
            if z_mm < p.z0_mm || z_mm >= p.z1_mm || r_mm < p.r_in_mm || r_mm >= p.r_out_mm {
                continue;
            }
            let w = self.part_weight(p);
            if w > best && (p.is_full_circle() || arc_contains(p.arc_at(z_mm), phi_deg)) {
                best = w;
            }
        }
        best
    }

    pub fn coverage(&self, z_mm: f64, r_mm: f64, phi_deg: f64, cell_mm: f64) -> f64 {
        let edge = |inside_mm: f64| (inside_mm / cell_mm + 0.5).clamp(0.0, 1.0);
        let mut best = 0.0f64;
        for p in self.parts {
            if z_mm < p.z0_mm || z_mm >= p.z1_mm {
                continue;
            }
            let mut cover = edge(p.r_out_mm - r_mm) * edge(r_mm - p.r_in_mm);
            if cover <= 0.0 {
                continue;
            }
            if !p.is_full_circle() {
                let arc = p.arc_at(z_mm);
                let width = arc[1] - arc[0];
                if width < 360.0 {
                    let outside = 0.5 * (360.0 - width);
                    let mut a = (phi_deg - arc[0]).rem_euclid(360.0);
                    if a > width + outside {
                        a -= 360.0;
                    }
                    cover *= edge(a.min(width - a).to_radians() * r_mm);
                }
            }
            best = best.max(self.part_weight(p) * cover);
        }
        best
    }

    pub fn directional(&self) -> impl Iterator<Item = &'a MetalPart> {
        self.parts.iter().filter(|p| !p.is_full_circle())
    }

    pub fn directional_markers(&self) -> Vec<&'a MetalPart> {
        self.directional().filter(|p| is_marker(p)).collect()
    }

    pub fn marker_parts(&self) -> impl Iterator<Item = &'a MetalPart> {
        self.parts.iter().filter(|p| is_marker(p))
    }

    pub fn segment_levels(&self) -> Vec<(f64, f64)> {
        let mut out: Vec<(f64, f64)> = Vec::new();
        for p in self
            .parts
            .iter()
            .filter(|p| p.kind == MetalPartKind::Segment)
        {
            if !out
                .iter()
                .any(|(a, b)| (a - p.z0_mm).abs() < 1e-9 && (b - p.z1_mm).abs() < 1e-9)
            {
                out.push((p.z0_mm, p.z1_mm));
            }
        }
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        out
    }

    pub fn invariant_contacts(&self) -> impl Iterator<Item = &'a MetalPart> {
        self.parts
            .iter()
            .filter(|p| matches!(p.kind, MetalPartKind::Tip | MetalPartKind::Ring))
    }

    pub fn s_of(&self, z_mm: f64, shift_mm: f64) -> f64 {
        z_mm - self.z_first + shift_mm
    }

    pub fn z_of(&self, s_mm: f64, shift_mm: f64) -> f64 {
        s_mm + self.z_first - shift_mm
    }

    pub fn last_marker_end_mm(&self) -> Option<f64> {
        self.marker_parts().map(|p| p.z1_mm).reduce(f64::max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electrode_catalog::by_name;

    #[test]
    fn arcs_wrap_past_360_degrees() {
        assert!(arc_contains([285.0, 375.0], 0.0));
        assert!(arc_contains([285.0, 375.0], 300.0));
        assert!(!arc_contains([285.0, 375.0], 20.0));
        assert!(arc_contains([0.0, 360.0], 123.0));
        assert!(arc_contains([45.0, 135.0], 90.0 + 720.0));
    }

    #[test]
    fn segment_a_of_every_family_is_at_model_azimuth_90() {
        for name in [
            "Boston Scientific Vercise Directed",
            "Abbott Directed 6172 (short)",
            "Medtronic B33005",
        ] {
            let g = by_name(name).unwrap();
            let m = LeadModel::new(g).unwrap();
            let (z0, z1) = m.segment_levels()[0];
            let z = 0.5 * (z0 + z1);
            assert_eq!(m.occupancy(z, 0.5, 90.0), 1.0, "{name}");
            assert_eq!(m.occupancy(z, 0.5, 150.0), 0.0, "{name}");
            assert_eq!(m.occupancy(z, 0.1, 90.0), 0.0, "{name}");
        }
    }

    #[test]
    fn sensight_pieces_sit_on_segments_b_and_a_and_b33015_is_shifted() {
        let m5 = by_name("Medtronic B33005").unwrap();
        let m15 = by_name("Medtronic B33015").unwrap();
        let (a, b) = (LeadModel::new(m5).unwrap(), LeadModel::new(m15).unwrap());
        assert_eq!(a.occupancy(12.05, 0.5, 210.0), 1.0);
        assert_eq!(a.occupancy(12.05, 0.5, 90.0), 0.0);
        assert_eq!(a.occupancy(16.75, 0.5, 90.0), 1.0);
        assert_eq!(a.occupancy(16.75, 0.5, 210.0), 0.0);
        assert_eq!(b.occupancy(15.05, 0.5, 210.0), 1.0);
        assert_eq!(b.occupancy(19.75, 0.5, 90.0), 1.0);
        assert_eq!(a.directional_markers().len(), 2);
        assert_eq!(a.segment_levels().len(), 2);
        assert!((a.s_of(12.0, 0.0) - (12.0 - m5.apex_to_first_level_mm())).abs() < 1e-12);
    }

    #[test]
    fn shaft_counts_as_weak_metal_and_ring_models_have_no_parts() {
        let g = by_name("Boston Scientific Vercise Directed").unwrap();
        let m = LeadModel::new(g).unwrap();
        assert_eq!(m.occupancy(20.0, 0.3, 10.0), CONDUCTOR_WEIGHT);
        assert_eq!(m.occupancy(0.5, 0.1, 10.0), 1.0);
        assert_eq!(m.directional_markers().len(), 1);
        assert!(LeadModel::new(by_name("Medtronic 3389").unwrap()).is_none());
    }
}

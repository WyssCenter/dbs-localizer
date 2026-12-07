// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use serde_json::{json, Value};

use super::geom::wrap180;
use super::nnls::solve_nonneg;
use super::{direction_estimate, posterior, RollFamily, ESTIMATE_VARIANCE_FLOOR_DEG2};

pub const CALIBRATION_ENV: &str = "DBSLOC_ROLL_V3_CALIBRATION";
pub const PLACEBO_GAP_MM: f64 = 0.5;
pub const PLACEBO_SPAN_MM: f64 = 24.0;
pub const PLACEBO_STEP_MM: f64 = 3.0;
pub const GATE_QUANTILE: f64 = 0.95;
pub const GATE_FLOOR: f64 = posterior::LAMBDA_MIN;
pub const PAIR_SD_FRACTION_OF_PERIOD: f64 = 6.0;
pub const PLACEBO_MIN_DRAWS: usize = 2;
pub const PIECE_OFFSET_PRIOR_SD_DEG: f64 = 20.0;
pub const FIT_ROUNDS: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FamilyCalibration {
    pub piece_offset_deg: f64,
    pub marker_sd_deg: f64,
    pub segment_sd_deg: f64,
    pub marker_gate: f64,
    pub fused_gate: f64,
    pub subjects: usize,
    pub leads: usize,
    pub pairs: usize,
    pub placebo: usize,
}

impl FamilyCalibration {
    pub const fn uncalibrated() -> FamilyCalibration {
        FamilyCalibration {
            piece_offset_deg: 0.0,
            marker_sd_deg: 0.0,
            segment_sd_deg: 0.0,
            marker_gate: posterior::LAMBDA_MIN,
            fused_gate: posterior::LAMBDA_MIN,
            subjects: 0,
            leads: 0,
            pairs: 0,
            placebo: 0,
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "piece_offset_deg": self.piece_offset_deg,
            "marker_sd_deg": self.marker_sd_deg,
            "segment_sd_deg": self.segment_sd_deg,
            "marker_gate": self.marker_gate,
            "fused_gate": self.fused_gate,
            "subjects": self.subjects,
            "leads": self.leads,
            "pairs": self.pairs,
            "placebo": self.placebo,
        })
    }

    fn from_json(v: &Value) -> Option<FamilyCalibration> {
        let num = |k: &str| v.get(k).and_then(Value::as_f64).filter(|x| x.is_finite());
        let count = |k: &str| v.get(k).and_then(Value::as_u64).unwrap_or(0) as usize;
        let out = FamilyCalibration {
            piece_offset_deg: num("piece_offset_deg")?,
            marker_sd_deg: num("marker_sd_deg")?,
            segment_sd_deg: num("segment_sd_deg")?,
            marker_gate: num("marker_gate")?,
            fused_gate: num("fused_gate")?,
            subjects: count("subjects"),
            leads: count("leads"),
            pairs: count("pairs"),
            placebo: count("placebo"),
        };
        (out.piece_offset_deg.abs() <= 180.0
            && out.marker_sd_deg >= 0.0
            && out.segment_sd_deg >= 0.0
            && out.marker_gate >= GATE_FLOOR
            && out.fused_gate >= GATE_FLOOR)
            .then_some(out)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Calibration {
    pub sensight: FamilyCalibration,
    pub window: FamilyCalibration,
}

pub const FROZEN: Calibration = Calibration {
    sensight: FamilyCalibration {
        piece_offset_deg: -14.645375478714527,
        marker_sd_deg: 0.0,
        segment_sd_deg: 0.0,
        marker_gate: 54.612642910774575,
        fused_gate: 58.83581872811826,
        subjects: 3,
        leads: 6,
        pairs: 3,
        placebo: 36,
    },
    window: FamilyCalibration {
        piece_offset_deg: 0.0,
        marker_sd_deg: 0.0,
        segment_sd_deg: 0.0,
        marker_gate: 25.0,
        fused_gate: 25.0,
        subjects: 6,
        leads: 12,
        pairs: 0,
        placebo: 52,
    },
};

impl Calibration {
    pub fn family(&self, family: RollFamily) -> &FamilyCalibration {
        match family {
            RollFamily::SenSight => &self.sensight,
            RollFamily::Window => &self.window,
        }
    }

    pub fn to_json(&self) -> Value {
        json!({"sensight": self.sensight.to_json(), "window_marker": self.window.to_json()})
    }

    pub fn from_json(v: &Value) -> Option<Calibration> {
        Some(Calibration {
            sensight: FamilyCalibration::from_json(v.get("sensight")?)?,
            window: FamilyCalibration::from_json(v.get("window_marker")?)
                .filter(|w| w.piece_offset_deg == 0.0)?,
        })
    }
}

pub fn active() -> Result<(Calibration, String), String> {
    let Some(path) = std::env::var_os(CALIBRATION_ENV).filter(|p| !p.is_empty()) else {
        return Ok((FROZEN, "frozen".to_owned()));
    };
    let shown = std::path::Path::new(&path).display().to_string();
    let text =
        std::fs::read_to_string(&path).map_err(|e| format!("{CALIBRATION_ENV}: {shown}: {e}"))?;
    let value: Value =
        serde_json::from_str(&text).map_err(|e| format!("{CALIBRATION_ENV}: {shown}: {e}"))?;
    let calibration = Calibration::from_json(&value)
        .ok_or_else(|| format!("{CALIBRATION_ENV}: {shown}: not a roll_fusion_v3 calibration"))?;
    Ok((calibration, format!("override:{shown}")))
}

pub fn shift_curve(ell: &[f64], delta_deg: f64) -> Vec<f64> {
    let n = ell.len();
    if n == 0 || delta_deg.abs() < 1e-12 {
        return ell.to_vec();
    }
    let step = 360.0 / n as f64;
    (0..n)
        .map(|t| {
            let x = (t as f64 + delta_deg / step).rem_euclid(n as f64);
            let i = x.floor() as usize % n;
            let f = x - x.floor();
            ell[i] * (1.0 - f) + ell[(i + 1) % n] * f
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Marker,
    Segment,
}

impl Kind {
    fn as_str(self) -> &'static str {
        match self {
            Kind::Marker => "marker",
            Kind::Segment => "segment",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RawEstimate {
    pub name: String,
    pub kind: Kind,
    pub period_deg: f64,
    pub theta_deg: f64,
    pub variance_deg2: f64,
    pub signal: f64,
}

pub fn raw_estimate(name: &str, kind: Kind, ell: &[f64], period_deg: f64) -> Option<RawEstimate> {
    let top = ell.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let peak = ell.iter().position(|v| *v == top)? as f64 * 360.0 / ell.len().max(1) as f64;
    let e = direction_estimate(name, ell, period_deg, peak)?;
    Some(RawEstimate {
        name: name.to_owned(),
        kind,
        period_deg,
        theta_deg: (peak + e.offset_deg).rem_euclid(360.0),
        variance_deg2: e.variance_deg2,
        signal: e.signal,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct PlaceboDraw {
    pub shift_mm: f64,
    pub blocks: Vec<(String, f64)>,
    pub fused: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RawLead {
    pub subject: String,
    pub side: String,
    pub family: RollFamily,
    pub estimates: Vec<RawEstimate>,
    pub marker_evidence: f64,
    pub fused_evidence: f64,
    pub placebo: Vec<f64>,
    pub placebo_fused: Vec<f64>,
}

pub fn raw_json(
    estimates: &[RawEstimate],
    marker_evidence: f64,
    fused_evidence: f64,
    placebo: &[PlaceboDraw],
) -> Value {
    json!({
        "estimates": estimates.iter().map(|e| json!({
            "name": e.name,
            "kind": e.kind.as_str(),
            "period_deg": e.period_deg,
            "theta_deg": e.theta_deg,
            "variance_deg2": e.variance_deg2,
            "signal": e.signal,
        })).collect::<Vec<_>>(),
        "marker_evidence": marker_evidence,
        "fused_evidence": fused_evidence,
        "placebo": placebo.iter().map(|p| json!({
            "shift_mm": p.shift_mm,
            "blocks": p.blocks.iter().map(|(name, signal)| json!({"name": name, "signal": signal})).collect::<Vec<_>>(),
            "fused": p.fused,
        })).collect::<Vec<_>>(),
    })
}

pub fn effective_gates(c: &FamilyCalibration, placebo: &[PlaceboDraw]) -> (f64, f64) {
    let own_marker = placebo
        .iter()
        .flat_map(|d| d.blocks.iter().map(|(_, s)| *s))
        .fold(c.marker_gate, f64::max);
    let own_fused = placebo.iter().map(|d| d.fused).fold(c.fused_gate, f64::max);
    (own_marker, own_fused)
}

pub fn raw_from_log(subject: &str, side: &str, entry: &Value) -> Option<RawLead> {
    let family = match entry.get("family")?.as_str()? {
        "sensight" => RollFamily::SenSight,
        "window_marker" => RollFamily::Window,
        _ => return None,
    };
    let raw = entry.get("v3_raw")?;
    let estimates = raw
        .get("estimates")?
        .as_array()?
        .iter()
        .map(|e| {
            Some(RawEstimate {
                name: e.get("name")?.as_str()?.to_owned(),
                kind: match e.get("kind")?.as_str()? {
                    "marker" => Kind::Marker,
                    "segment" => Kind::Segment,
                    _ => return None,
                },
                period_deg: e.get("period_deg")?.as_f64()?,
                theta_deg: e.get("theta_deg")?.as_f64()?,
                variance_deg2: e.get("variance_deg2")?.as_f64()?,
                signal: e.get("signal")?.as_f64()?,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let draws = raw.get("placebo")?.as_array()?;
    let mut placebo = Vec::new();
    let mut placebo_fused = Vec::new();
    for d in draws {
        placebo_fused.push(d.get("fused")?.as_f64()?);
        for b in d.get("blocks")?.as_array()? {
            placebo.push(b.get("signal")?.as_f64()?);
        }
    }
    Some(RawLead {
        subject: subject.to_owned(),
        side: side.to_owned(),
        family,
        estimates,
        marker_evidence: raw.get("marker_evidence")?.as_f64()?,
        fused_evidence: raw.get("fused_evidence")?.as_f64()?,
        placebo,
        placebo_fused,
    })
}

fn wrap_period(x: f64, period: f64) -> f64 {
    (x + 0.5 * period).rem_euclid(period) - 0.5 * period
}

struct Pair {
    diff_deg: f64,
    period_deg: f64,
    variance_deg2: f64,
    kinds: [Kind; 2],
    offset_coef: f64,
    pieces: bool,
}

pub fn piece_correction(name: &str) -> f64 {
    match name {
        "piece_distal" => -0.5,
        "piece_proximal" => 0.5,
        _ => 0.0,
    }
}

fn pairs_of(lead: &RawLead) -> Vec<Pair> {
    let mut out = Vec::new();
    let e = &lead.estimates;
    for i in 0..e.len() {
        for j in i + 1..e.len() {
            let (a, b) = (&e[i], &e[j]);
            let period = a.period_deg.min(b.period_deg);
            let variance = a.variance_deg2.max(ESTIMATE_VARIANCE_FLOOR_DEG2)
                + b.variance_deg2.max(ESTIMATE_VARIANCE_FLOOR_DEG2);
            if variance > (period / PAIR_SD_FRACTION_OF_PERIOD).powi(2) {
                continue;
            }
            out.push(Pair {
                diff_deg: wrap_period(a.theta_deg - b.theta_deg, period),
                period_deg: period,
                variance_deg2: variance,
                kinds: [a.kind, b.kind],
                offset_coef: piece_correction(&a.name) - piece_correction(&b.name),
                pieces: a.kind == Kind::Marker
                    && b.kind == Kind::Marker
                    && piece_correction(&a.name) != 0.0
                    && piece_correction(&b.name) != 0.0,
            });
        }
    }
    out
}

fn quantile_nearest_rank(sorted: &[f64], q: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let rank = ((q * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len());
    Some(sorted[rank - 1])
}

pub fn fit_family(leads: &[RawLead], family: RollFamily) -> FamilyCalibration {
    let mut chosen: Vec<&RawLead> = leads.iter().filter(|l| l.family == family).collect();
    chosen.sort_by(|a, b| {
        (a.subject.as_str(), a.side.as_str()).cmp(&(b.subject.as_str(), b.side.as_str()))
    });
    let mut subjects: Vec<&str> = chosen.iter().map(|l| l.subject.as_str()).collect();
    subjects.dedup();
    let pairs: Vec<Pair> = chosen.iter().flat_map(|l| pairs_of(l)).collect();
    let piece_pairs: Vec<&Pair> = pairs.iter().filter(|p| p.pieces).collect();

    let mut offset = 0.0;
    let mut sd2 = [0.0f64; 2];
    for _ in 0..FIT_ROUNDS {
        if !piece_pairs.is_empty() {
            let prior = 1.0 / (PIECE_OFFSET_PRIOR_SD_DEG * PIECE_OFFSET_PRIOR_SD_DEG);
            let (mut sw, mut swr) = (prior, 0.0);
            for p in &piece_pairs {
                let w = 1.0 / (p.variance_deg2 + 2.0 * sd2[0]);
                sw += w;
                swr += w * p.diff_deg / -p.offset_coef;
            }
            offset = swr / sw;
        }
        let n_piece = piece_pairs.len() as f64;
        let mut gram = vec![vec![0.0; 2]; 2];
        let mut rhs = vec![0.0; 2];
        let mut seen = [false; 2];
        for p in &pairs {
            let mut row = [0.0; 2];
            for k in p.kinds {
                let idx = match k {
                    Kind::Marker => 0,
                    Kind::Segment => 1,
                };
                row[idx] += 1.0;
                seen[idx] = true;
            }
            let mut sq = wrap_period(p.diff_deg + p.offset_coef * offset, p.period_deg).powi(2);
            if p.pieces && n_piece >= 2.0 {
                sq *= n_piece / (n_piece - 1.0);
            }
            let y = sq - p.variance_deg2;
            for a in 0..2 {
                rhs[a] += row[a] * y;
                for b in 0..2 {
                    gram[a][b] += row[a] * row[b];
                }
            }
        }
        for a in 0..2 {
            if !seen[a] {
                gram[a] = vec![0.0; 2];
                gram[a][a] = 1.0;
                for b in 0..2 {
                    if b != a {
                        gram[b][a] = 0.0;
                    }
                }
                rhs[a] = 0.0;
            }
        }
        let (x, _) = solve_nonneg(&gram, &rhs, &[true, true]);
        sd2 = [x[0].max(0.0), x[1].max(0.0)];
    }
    let gate_of = |values: Vec<f64>| -> (f64, usize) {
        let mut v: Vec<f64> = values.into_iter().filter(|x| x.is_finite()).collect();
        v.sort_by(f64::total_cmp);
        (
            quantile_nearest_rank(&v, GATE_QUANTILE)
                .map_or(posterior::LAMBDA_MIN, |q| q.max(GATE_FLOOR)),
            v.len(),
        )
    };
    let (gate, n_placebo) = gate_of(
        chosen
            .iter()
            .flat_map(|l| l.placebo.iter().copied())
            .collect(),
    );
    let (fused_gate, _) = gate_of(
        chosen
            .iter()
            .flat_map(|l| l.placebo_fused.iter().copied())
            .collect(),
    );
    FamilyCalibration {
        piece_offset_deg: if family == RollFamily::SenSight {
            wrap180(offset)
        } else {
            0.0
        },
        marker_sd_deg: sd2[0].sqrt(),
        segment_sd_deg: sd2[1].sqrt(),
        marker_gate: gate,
        fused_gate,
        subjects: subjects.len(),
        leads: chosen.len(),
        pairs: pairs.len(),
        placebo: n_placebo,
    }
}

pub fn fit(leads: &[RawLead]) -> Calibration {
    Calibration {
        sensight: fit_family(leads, RollFamily::SenSight),
        window: fit_family(leads, RollFamily::Window),
    }
}

pub fn leave_one_subject_out(leads: &[RawLead]) -> Vec<(String, Calibration)> {
    let mut subjects: Vec<String> = leads.iter().map(|l| l.subject.clone()).collect();
    subjects.sort();
    subjects.dedup();
    subjects
        .into_iter()
        .map(|s| {
            let rest: Vec<RawLead> = leads.iter().filter(|l| l.subject != s).cloned().collect();
            let c = fit(&rest);
            (s, c)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn estimate(name: &str, kind: Kind, period: f64, theta: f64, var: f64) -> RawEstimate {
        RawEstimate {
            name: name.to_owned(),
            kind,
            period_deg: period,
            theta_deg: theta,
            variance_deg2: var,
            signal: 20.0,
        }
    }

    fn sensight(
        subject: &str,
        side: &str,
        distal: f64,
        proximal: f64,
        levels: [f64; 2],
        placebo: &[f64],
    ) -> RawLead {
        RawLead {
            subject: subject.to_owned(),
            side: side.to_owned(),
            family: RollFamily::SenSight,
            estimates: vec![
                estimate("piece_distal", Kind::Marker, 360.0, distal, 25.0),
                estimate("piece_proximal", Kind::Marker, 360.0, proximal, 25.0),
                estimate("segment_level_1", Kind::Segment, 60.0, levels[0], 16.0),
                estimate("segment_level_2", Kind::Segment, 60.0, levels[1], 16.0),
            ],
            marker_evidence: 30.0,
            fused_evidence: 40.0,
            placebo: placebo.to_vec(),
            placebo_fused: placebo.iter().map(|p| p + 4.0).collect(),
        }
    }

    fn cohort() -> Vec<RawLead> {
        vec![
            sensight("a", "1", 100.0, 120.0, [110.0, 112.0], &[3.0, 5.0, 8.0]),
            sensight("a", "2", 300.0, 318.0, [10.0, 6.0], &[2.0, 12.0]),
            sensight("b", "1", 40.0, 65.0, [52.0, 50.0], &[4.0, 6.0, 7.0, 15.0]),
            sensight("b", "2", 200.0, 216.0, [30.0, 33.0], &[1.0]),
            sensight("c", "1", 10.0, 28.0, [20.0, 25.0], &[9.0, 11.0, 30.0]),
        ]
    }

    #[test]
    fn a_lead_must_beat_its_own_placebo_draws_as_well_as_the_pooled_gate() {
        let mut c = FamilyCalibration::uncalibrated();
        c.marker_gate = 12.0;
        c.fused_gate = 15.0;
        let draws = vec![
            PlaceboDraw {
                shift_mm: 10.0,
                blocks: vec![
                    ("piece_distal".into(), 30.0),
                    ("piece_proximal".into(), f64::NAN),
                ],
                fused: 8.0,
            },
            PlaceboDraw {
                shift_mm: 13.0,
                blocks: vec![("piece_distal".into(), 4.0)],
                fused: 21.0,
            },
        ];
        assert_eq!(effective_gates(&c, &draws), (30.0, 21.0));
        assert_eq!(effective_gates(&c, &[]), (12.0, 15.0));
    }

    #[test]
    fn the_fit_does_not_depend_on_the_order_of_the_leads() {
        let leads = cohort();
        let a = fit(&leads);
        let mut reversed = leads.clone();
        reversed.reverse();
        reversed.swap(0, 2);
        assert_eq!(a, fit(&reversed));
        assert_eq!(
            leave_one_subject_out(&leads),
            leave_one_subject_out(&reversed)
        );
        assert_eq!(fit(&leads), fit(&leads));
    }

    #[test]
    fn leave_one_subject_out_never_sees_the_left_out_subject() {
        let leads = cohort();
        let base = leave_one_subject_out(&leads);
        let mut changed = leads.clone();
        for l in changed.iter_mut().filter(|l| l.subject == "b") {
            l.estimates[0].theta_deg += 70.0;
            l.placebo = vec![500.0; 9];
        }
        let other = leave_one_subject_out(&changed);
        assert_eq!(base.len(), 3);
        for ((sa, ca), (sb, cb)) in base.iter().zip(&other) {
            assert_eq!(sa, sb);
            if sa == "b" {
                assert_eq!(ca, cb);
            } else {
                assert_ne!(ca, cb);
            }
        }
        let held_out = &base.iter().find(|(s, _)| s == "b").map(|x| x.1);
        assert_eq!(held_out.map(|c| c.sensight.subjects), Some(2));
        assert_eq!(held_out.map(|c| c.sensight.leads), Some(3));
    }

    #[test]
    fn a_consistent_piece_offset_is_found_and_scatter_beyond_the_variances_is_measured() {
        let fitted = fit(&cohort()).sensight;
        assert!((fitted.piece_offset_deg + 18.5).abs() < 2.0, "{fitted:?}");
        assert!(fitted.marker_sd_deg < 5.0, "{fitted:?}");
        let mut noisy = cohort();
        for (i, l) in noisy.iter_mut().enumerate() {
            l.estimates[0].theta_deg += if i % 2 == 0 { 25.0 } else { -25.0 };
        }
        let wide = fit(&noisy).sensight;
        assert!(wide.marker_sd_deg > 12.0, "{wide:?}");
        assert_eq!(
            fit(&cohort()).window,
            FamilyCalibration {
                subjects: 0,
                ..FamilyCalibration::uncalibrated()
            }
        );
    }

    #[test]
    fn the_gate_is_an_upper_quantile_of_the_placebo_signals_with_a_floor() {
        let fitted = fit(&cohort()).sensight;
        assert_eq!(fitted.placebo, 13);
        assert_eq!(fitted.marker_gate, 30.0);
        assert_eq!(fitted.fused_gate, 34.0);
        let mut quiet = cohort();
        for l in quiet.iter_mut() {
            l.placebo = vec![1.0, 2.0];
            l.placebo_fused = vec![3.0];
        }
        assert_eq!(fit(&quiet).sensight.marker_gate, GATE_FLOOR);
        assert_eq!(fit(&quiet).sensight.fused_gate, GATE_FLOOR);
        let mut none = cohort();
        for l in none.iter_mut() {
            l.placebo.clear();
            l.placebo_fused.clear();
        }
        assert_eq!(fit(&none).sensight.marker_gate, posterior::LAMBDA_MIN);
        assert_eq!(fit(&none).sensight.fused_gate, posterior::LAMBDA_MIN);
    }

    #[test]
    fn shifting_a_curve_moves_its_peak_and_keeps_its_values() {
        let ell: Vec<f64> = (0..360)
            .map(|t| -(wrap180(t as f64 - 100.0) / 10.0).powi(2))
            .collect();
        let moved = shift_curve(&ell, 20.0);
        let peak = moved
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|x| x.0);
        assert_eq!(peak, Some(80));
        let half = shift_curve(&ell, 0.5);
        assert!((half[100] - 0.5 * (ell[100] + ell[101])).abs() < 1e-12);
        assert_eq!(shift_curve(&ell, 0.0), ell);
    }

    #[test]
    fn a_calibration_round_trips_through_json_and_rejects_negative_widths() {
        let c = fit(&cohort());
        assert_eq!(Calibration::from_json(&c.to_json()), Some(c));
        let mut v = c.to_json();
        v["sensight"]["marker_sd_deg"] = json!(-1.0);
        assert_eq!(Calibration::from_json(&v), None);
        let mut low = c.to_json();
        low["window_marker"]["fused_gate"] = json!(GATE_FLOOR - 1.0);
        assert_eq!(Calibration::from_json(&low), None);
        let mut offset = c.to_json();
        offset["window_marker"]["piece_offset_deg"] = json!(5.0);
        assert_eq!(Calibration::from_json(&offset), None);
    }

    #[test]
    fn a_pair_too_uncertain_for_its_period_carries_no_scatter() {
        let mut lead = cohort()[0].clone();
        lead.estimates[2].variance_deg2 = 400.0;
        let pairs = pairs_of(&lead);
        assert!(pairs
            .iter()
            .all(|p| p.variance_deg2 <= (p.period_deg / PAIR_SD_FRACTION_OF_PERIOD).powi(2)));
        assert_eq!(pairs.len(), 6 - 3);
    }

    #[test]
    fn raw_records_round_trip_through_the_method_log() {
        let lead = &cohort()[0];
        let placebo: Vec<PlaceboDraw> = lead
            .placebo
            .iter()
            .zip(&lead.placebo_fused)
            .enumerate()
            .map(|(i, (s, f))| PlaceboDraw {
                shift_mm: 3.0 * i as f64,
                blocks: vec![("piece_distal".to_owned(), *s)],
                fused: *f,
            })
            .collect();
        let entry = json!({
            "family": "sensight",
            "v3_raw": raw_json(&lead.estimates, lead.marker_evidence, lead.fused_evidence, &placebo),
        });
        assert_eq!(raw_from_log("a", "1", &entry).as_ref(), Some(lead));
    }
}

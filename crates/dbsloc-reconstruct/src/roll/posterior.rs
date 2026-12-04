// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

pub const MODE_MERGE_DEG: usize = 15;
pub const MODE_MERGE_DROP: f64 = 1.0;
pub const CANDIDATE_FLOOR: f64 = 0.01;
pub const MAX_CANDIDATES: usize = 4;
pub const LAMBDA_MIN: f64 = 25.0;
pub const LOCALISED_WIDTH_DEG: f64 = 60.0;
pub const LOCALISED_MASS: f64 = 0.05;
pub const RESOLVED_MASS: f64 = 0.95;
pub const RESOLVED_WIDTH_DEG: f64 = 30.0;

#[derive(Clone, Debug, PartialEq)]
pub struct Mode {
    pub best_deg: f64,
    pub mass: f64,
    pub interval68: [f64; 2],
    pub interval95: [f64; 2],
    pub width68: f64,
    pub width95: f64,
}

#[derive(Clone, Debug)]
pub struct Posterior {
    pub p: Vec<f64>,
    pub best_deg: f64,
    pub candidates: Vec<Mode>,
    pub unlisted: usize,
    pub signal: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RollStatus {
    Resolved,
    Ambiguous,
    LowSignal,
}

impl RollStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            RollStatus::Resolved => "resolved",
            RollStatus::Ambiguous => "ambiguous",
            RollStatus::LowSignal => "low_signal",
        }
    }
}

fn refine(l: &[f64], peak: usize) -> f64 {
    let n = l.len();
    let (lo, mid, hi) = (l[(peak + n - 1) % n], l[peak], l[(peak + 1) % n]);
    let curvature = lo - 2.0 * mid + hi;
    let delta = if curvature < 0.0 {
        (0.5 * (lo - hi) / curvature).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    (peak as f64 + delta).rem_euclid(n as f64)
}

fn arc_min(l: &[f64], from: usize, to: usize) -> (usize, f64) {
    let n = l.len();
    let mut i = from;
    let mut best = (from, l[from]);
    loop {
        if l[i] < best.1 {
            best = (i, l[i]);
        }
        if i == to {
            break;
        }
        i = (i + 1) % n;
    }
    best
}

fn peaks_of(l: &[f64]) -> Vec<usize> {
    let n = l.len();
    let mut peaks: Vec<usize> = (0..n)
        .filter(|&i| l[i] > l[(i + n - 1) % n] && l[i] >= l[(i + 1) % n])
        .collect();
    if peaks.is_empty() {
        peaks.push(0);
    }
    loop {
        if peaks.len() < 2 {
            break;
        }
        let mut merged = false;
        for a in 0..peaks.len() {
            let b = (a + 1) % peaks.len();
            let (pa, pb) = (peaks[a], peaks[b]);
            let gap = (pb + n - pa) % n;
            let lower = l[pa].min(l[pb]);
            let (_, saddle) = arc_min(l, pa, pb);
            if gap < MODE_MERGE_DEG || lower - saddle <= MODE_MERGE_DROP {
                let drop = if l[pa] >= l[pb] { b } else { a };
                peaks.remove(drop);
                merged = true;
                break;
            }
        }
        if !merged {
            break;
        }
    }
    peaks
}

fn shortest_arc(p: &[f64], members: &[usize], peak_pos: usize, level: f64) -> (usize, usize) {
    let total: f64 = members.iter().map(|&i| p[i]).sum();
    let m = members.len();
    if total <= 0.0 {
        return (0, m - 1);
    }
    let prefix: Vec<f64> = std::iter::once(0.0)
        .chain(members.iter().scan(0.0, |acc, &i| {
            *acc += p[i];
            Some(*acc)
        }))
        .collect();
    let mut best = (0, m - 1);
    for start in 0..=peak_pos {
        for end in peak_pos..m {
            if end - start >= best.1 - best.0 {
                break;
            }
            if (prefix[end + 1] - prefix[start]) / total >= level - 1e-12 {
                best = (start, end);
                break;
            }
        }
    }
    best
}

pub fn analyse(l: &[f64], null_level: f64) -> Posterior {
    let n = l.len();
    let top = l.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut p: Vec<f64> = l.iter().map(|v| (v - top).exp()).collect();
    let sum: f64 = p.iter().sum();
    p.iter_mut().for_each(|v| *v /= sum);
    let peaks = peaks_of(l);
    let mut modes: Vec<Mode> = Vec::new();
    for (a, &peak) in peaks.iter().enumerate() {
        let members: Vec<usize> = if peaks.len() == 1 {
            (0..n).map(|i| (peak + n - n / 2 + i) % n).collect()
        } else {
            let prev = peaks[(a + peaks.len() - 1) % peaks.len()];
            let next = peaks[(a + 1) % peaks.len()];
            let (start, _) = arc_min(l, prev, peak);
            let (end, _) = arc_min(l, peak, next);
            let start = if start == peak { peak } else { (start + 1) % n };
            let len = (end + n - start) % n + 1;
            (0..len).map(|i| (start + i) % n).collect()
        };
        let Some(peak_pos) = members.iter().position(|&i| i == peak) else {
            continue;
        };
        let mass: f64 = members.iter().map(|&i| p[i]).sum();
        let interval = |level: f64| -> ([f64; 2], f64) {
            let (s, e) = shortest_arc(&p, &members, peak_pos, level);
            (
                [members[s] as f64 - 0.5, members[e] as f64 + 0.5],
                (e - s + 1) as f64,
            )
        };
        let (interval68, width68) = interval(0.68);
        let (interval95, width95) = interval(0.95);
        modes.push(Mode {
            best_deg: refine(l, peak),
            mass,
            interval68,
            interval95,
            width68,
            width95,
        });
    }
    modes.sort_by(|a, b| b.mass.total_cmp(&a.mass));
    let best_deg = modes.first().map(|m| m.best_deg).unwrap_or(0.0);
    let mut candidates: Vec<Mode> = modes
        .iter()
        .filter(|m| m.mass >= CANDIDATE_FLOOR)
        .take(MAX_CANDIDATES)
        .cloned()
        .collect();
    if candidates.is_empty() {
        candidates.extend(modes.first().cloned());
    }
    let unlisted = modes
        .iter()
        .skip(MAX_CANDIDATES)
        .filter(|m| m.mass >= LOCALISED_MASS)
        .count();
    Posterior {
        p,
        best_deg,
        candidates,
        unlisted,
        signal: 2.0 * (top - null_level),
    }
}

pub fn status_of(post: &Posterior, blocking_flag: bool) -> RollStatus {
    let localised = post
        .candidates
        .iter()
        .any(|m| m.mass >= LOCALISED_MASS && m.width95 <= LOCALISED_WIDTH_DEG);
    if post.signal < LAMBDA_MIN || !localised || post.unlisted > 0 {
        return RollStatus::LowSignal;
    }
    let resolved = post
        .candidates
        .first()
        .is_some_and(|m| m.mass >= RESOLVED_MASS && m.width95 <= RESOLVED_WIDTH_DEG);
    if resolved && !blocking_flag {
        RollStatus::Resolved
    } else {
        RollStatus::Ambiguous
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn more_likely_rolls_than_can_be_listed_is_low_signal() {
        let l: Vec<f64> = (0..360)
            .map(|i| 40.0 * (6.0 * (i as f64).to_radians()).cos())
            .collect();
        let post = analyse(&l, 0.0);
        assert_eq!(post.candidates.len(), MAX_CANDIDATES);
        assert_eq!(post.unlisted, 2);
        assert_eq!(status_of(&post, false), RollStatus::LowSignal);
        let three: Vec<f64> = (0..360)
            .map(|i| 40.0 * (3.0 * (i as f64).to_radians()).cos())
            .collect();
        let post = analyse(&three, 0.0);
        assert_eq!(post.unlisted, 0);
        assert_eq!(status_of(&post, false), RollStatus::Ambiguous);
    }

    fn bump(centre: f64, sigma: f64, height: f64) -> Vec<f64> {
        (0..360)
            .map(|i| {
                let d = (i as f64 - centre + 180.0).rem_euclid(360.0) - 180.0;
                height * (-0.5 * (d / sigma).powi(2)).exp()
            })
            .collect()
    }

    fn quad(centre: f64, sigma: f64, height: f64) -> Vec<f64> {
        (0..360)
            .map(|i| {
                let d = (i as f64 - centre + 180.0).rem_euclid(360.0) - 180.0;
                height - 0.5 * (d / sigma).powi(2)
            })
            .collect()
    }

    fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
        a.iter().zip(b).map(|(x, y)| x + y).collect()
    }

    #[test]
    fn one_narrow_mode_is_resolved_with_its_interval() {
        let post = analyse(&quad(40.3, 3.0, 60.0), 0.0);
        assert_eq!(post.candidates.len(), 1);
        let m = &post.candidates[0];
        assert!((m.best_deg - 40.3).abs() < 0.05, "{}", m.best_deg);
        assert!((m.mass - 1.0).abs() < 1e-9);
        assert!((m.width68 - 6.0).abs() <= 1.0, "{}", m.width68);
        assert!((m.width95 - 12.0).abs() <= 1.5, "{}", m.width95);
        assert!(m.interval95[0] < 40.3 && m.interval95[1] > 40.3);
        assert!((post.signal - 120.0).abs() < 0.1);
        assert_eq!(status_of(&post, false), RollStatus::Resolved);
        assert_eq!(status_of(&post, true), RollStatus::Ambiguous);
    }

    #[test]
    fn two_narrow_modes_are_ambiguous_and_ordered_by_mass() {
        let l = add(&bump(30.0, 4.0, 50.0), &bump(210.0, 4.0, 49.0));
        let post = analyse(&l, 0.0);
        assert_eq!(post.candidates.len(), 2);
        assert!((post.candidates[0].best_deg - 30.0).abs() < 0.1);
        assert!((post.candidates[1].best_deg - 210.0).abs() < 0.1);
        assert!(post.candidates[0].mass > post.candidates[1].mass);
        assert!((post.candidates[0].mass + post.candidates[1].mass - 1.0).abs() < 1e-6);
        assert!(post.candidates[1].width95 < 20.0);
        assert_eq!(status_of(&post, false), RollStatus::Ambiguous);
    }

    #[test]
    fn a_flat_curve_and_a_weak_curve_are_low_signal() {
        let flat = vec![0.0; 360];
        let post = analyse(&flat, 0.0);
        assert_eq!(post.candidates.len(), 1);
        assert_eq!(post.candidates[0].width95, 342.0);
        assert_eq!(status_of(&post, false), RollStatus::LowSignal);
        let weak = analyse(&bump(100.0, 5.0, 10.0), 0.0);
        assert!(weak.signal < LAMBDA_MIN);
        assert_eq!(status_of(&weak, false), RollStatus::LowSignal);
        let broad = analyse(&quad(100.0, 40.0, 40.0), 0.0);
        assert!(broad.candidates[0].width95 > LOCALISED_WIDTH_DEG);
        assert_eq!(status_of(&broad, false), RollStatus::LowSignal);
    }

    #[test]
    fn a_wide_or_uncertain_single_mode_is_ambiguous() {
        let wide = analyse(&quad(100.0, 10.0, 400.0), 0.0);
        assert!(wide.candidates[0].width95 > RESOLVED_WIDTH_DEG);
        assert!(wide.candidates[0].width95 <= LOCALISED_WIDTH_DEG);
        assert_eq!(status_of(&wide, false), RollStatus::Ambiguous);
    }

    #[test]
    fn close_or_shallow_maxima_merge_into_one_mode() {
        let close = add(&bump(100.0, 3.0, 50.0), &bump(110.0, 3.0, 49.5));
        assert_eq!(analyse(&close, 0.0).candidates.len(), 1);
        let shallow: Vec<f64> = (0..360)
            .map(|i| {
                let d = (i as f64 - 180.0) / 30.0;
                40.0 - 0.5 * d * d + 0.4 * (i as f64 * 0.2).sin()
            })
            .collect();
        assert_eq!(analyse(&shallow, 0.0).candidates.len(), 1);
    }

    #[test]
    fn intervals_cross_the_wrap_and_small_modes_are_not_candidates() {
        let l = add(&bump(359.0, 4.0, 60.0), &bump(120.0, 4.0, 52.0));
        let post = analyse(&l, 0.0);
        assert_eq!(post.candidates.len(), 1);
        let m = &post.candidates[0];
        assert!((m.best_deg - 359.0).abs() < 0.1);
        assert!(
            m.interval95[0] > 300.0 && m.interval95[1] < 60.0,
            "{:?}",
            m.interval95
        );
        let l = add(&bump(359.0, 4.0, 60.0), &bump(120.0, 4.0, 57.0));
        let post = analyse(&l, 0.0);
        assert_eq!(post.candidates.len(), 2);
        assert!(post.candidates[1].mass >= CANDIDATE_FLOOR);
    }
}

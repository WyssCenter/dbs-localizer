// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

pub fn solve_dense(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let mut m: Vec<Vec<f64>> = a
        .iter()
        .zip(b)
        .map(|(row, rhs)| {
            let mut r = row.clone();
            r.push(*rhs);
            r
        })
        .collect();
    let scale = m
        .iter()
        .flat_map(|r| r[..n].iter())
        .fold(0.0f64, |acc, v| acc.max(v.abs()));
    if !(scale.is_finite() && scale > 0.0) {
        return None;
    }
    for col in 0..n {
        let pivot = (col..n).max_by(|&i, &j| m[i][col].abs().total_cmp(&m[j][col].abs()))?;
        if m[pivot][col].abs() <= 1e-12 * scale {
            return None;
        }
        m.swap(col, pivot);
        for row in 0..n {
            if row == col {
                continue;
            }
            let f = m[row][col] / m[col][col];
            if f != 0.0 {
                for k in col..=n {
                    let v = m[col][k];
                    m[row][k] -= f * v;
                }
            }
        }
    }
    Some((0..n).map(|i| m[i][n] / m[i][i]).collect())
}

pub fn quadratic_value(gram: &[Vec<f64>], rhs: &[f64], x: &[f64]) -> f64 {
    let mut v = 0.0;
    for i in 0..x.len() {
        v -= 2.0 * x[i] * rhs[i];
        for j in 0..x.len() {
            v += x[i] * gram[i][j] * x[j];
        }
    }
    v
}

pub fn solve_nonneg(gram: &[Vec<f64>], rhs: &[f64], nonneg: &[bool]) -> (Vec<f64>, f64) {
    let n = rhs.len();
    let constrained: Vec<usize> = (0..n).filter(|&i| nonneg[i]).collect();
    let mut best = (vec![0.0; n], 0.0f64);
    let mut have = false;
    for mask in 0..(1usize << constrained.len()) {
        let dropped: Vec<usize> = constrained
            .iter()
            .enumerate()
            .filter(|(bit, _)| mask >> bit & 1 == 1)
            .map(|(_, &i)| i)
            .collect();
        let active: Vec<usize> = (0..n).filter(|i| !dropped.contains(i)).collect();
        let mut x = vec![0.0; n];
        if !active.is_empty() {
            let a: Vec<Vec<f64>> = active
                .iter()
                .map(|&i| active.iter().map(|&j| gram[i][j]).collect())
                .collect();
            let b: Vec<f64> = active.iter().map(|&i| rhs[i]).collect();
            let Some(sol) = solve_dense(&a, &b) else {
                continue;
            };
            if active
                .iter()
                .zip(&sol)
                .any(|(&i, v)| !v.is_finite() || (nonneg[i] && *v < 0.0))
            {
                continue;
            }
            for (&i, v) in active.iter().zip(&sol) {
                x[i] = *v;
            }
        }
        let value = quadratic_value(gram, rhs, &x);
        if !have || value < best.1 {
            best = (x, value);
            have = true;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unconstrained_solution_is_kept_when_it_is_feasible() {
        let gram = vec![vec![2.0, 0.5], vec![0.5, 1.0]];
        let rhs = vec![3.0, 1.0];
        let (x, value) = solve_nonneg(&gram, &rhs, &[true, true]);
        let exact = solve_dense(&gram, &rhs).unwrap();
        assert!((x[0] - exact[0]).abs() < 1e-12 && (x[1] - exact[1]).abs() < 1e-12);
        assert!((value - quadratic_value(&gram, &rhs, &exact)).abs() < 1e-12);
    }

    #[test]
    fn a_negative_coefficient_is_clamped_and_the_other_refitted() {
        let gram = vec![vec![1.0, 0.9], vec![0.9, 1.0]];
        let rhs = vec![1.0, 0.2];
        let (x, _) = solve_nonneg(&gram, &rhs, &[true, true]);
        assert_eq!(x[1], 0.0);
        assert!((x[0] - 1.0).abs() < 1e-12);
        let (free, _) = solve_nonneg(&gram, &rhs, &[true, false]);
        assert!(free[1] < 0.0);
    }

    #[test]
    fn a_singular_system_falls_back_to_a_smaller_one() {
        let gram = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
        let rhs = vec![2.0, 2.0];
        let (x, value) = solve_nonneg(&gram, &rhs, &[true, true]);
        assert!((x[0] + x[1] - 2.0).abs() < 1e-12);
        assert!((value + 4.0).abs() < 1e-12);
    }
}

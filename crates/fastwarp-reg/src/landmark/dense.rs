// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: Apache-2.0

//! Dense symmetric solvers in `f64` for the landmark system: Cholesky with eigenvalue estimates, and a
//! pseudo-inverse from a symmetric eigendecomposition (Householder tridiagonalisation, then the
//! implicit symmetric QR iteration with Wilkinson shifts; Golub and Van Loan, *Matrix
//! Computations*, sections 8.3.1 and 8.3.2).
//!
//! The eigenvectors are never formed: the reflectors and the Givens rotations are kept and applied
//! to the right-hand sides, so a solve after the decomposition costs `O(n²)`. For a symmetric
//! matrix the singular values are the absolute eigenvalues and `V |Λ|⁺ sign(Λ) Vᵀ` is its SVD
//! pseudo-inverse.

use rayon::prelude::*;

use crate::error::{invalid, Result};

const PAR_MIN_ROWS: usize = 32;
const QR_STEPS_PER_EIGENVALUE: usize = 30;
const ESTIMATE_ITERATIONS: usize = 300;
const ESTIMATE_TOLERANCE: f64 = 1e-10;
const ESTIMATE_MIN_ITERATIONS: usize = 30;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Lower Cholesky factor (row-major) of the symmetric matrix `a`, or `None` when a pivot is not
/// positive and finite (the matrix is not positive definite in floating point).
pub(super) fn cholesky(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let s = a[i * n + j] - dot(&l[i * n..i * n + j], &l[j * n..j * n + j]);
            if i == j {
                if !s.is_finite() || s <= 0.0 {
                    return None;
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    Some(l)
}

/// Solves `L Lᵀ x = b` in place for `W` right-hand sides.
pub(super) fn cholesky_solve<const W: usize>(l: &[f64], n: usize, b: &mut [[f64; W]]) {
    for i in 0..n {
        let mut acc = b[i];
        for k in 0..i {
            let lik = l[i * n + k];
            for w in 0..W {
                acc[w] -= lik * b[k][w];
            }
        }
        for v in acc.iter_mut() {
            *v /= l[i * n + i];
        }
        b[i] = acc;
    }
    for i in (0..n).rev() {
        let mut acc = b[i];
        for k in i + 1..n {
            let lki = l[k * n + i];
            for w in 0..W {
                acc[w] -= lki * b[k][w];
            }
        }
        for v in acc.iter_mut() {
            *v /= l[i * n + i];
        }
        b[i] = acc;
    }
}

fn start_vector(n: usize) -> Vec<f64> {
    let v: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.5 * ((i as f64 + 1.0) * 0.618_033_988_749_894_9).fract())
        .collect();
    let norm = dot(&v, &v).sqrt();
    v.into_iter().map(|x| x / norm).collect()
}

fn matvec(a: &[f64], n: usize, v: &[f64]) -> Vec<f64> {
    a.par_chunks(n)
        .with_min_len(PAR_MIN_ROWS)
        .map(|row| dot(row, v))
        .collect()
}

/// Power iteration for the largest eigenvalue of the symmetric positive semi-definite `a`: the
/// Rayleigh quotient (an estimate from below) and whether it converged.
pub(super) fn largest_eigenvalue(a: &[f64], n: usize) -> (f64, bool) {
    let mut v = start_vector(n);
    let mut lambda = 0.0f64;
    for iteration in 0..ESTIMATE_ITERATIONS {
        let w = matvec(a, n, &v);
        let next = dot(&v, &w);
        let norm = dot(&w, &w).sqrt();
        if norm == 0.0 || !norm.is_finite() {
            return (next, false);
        }
        v = w.into_iter().map(|x| x / norm).collect();
        let settled = (next - lambda).abs() <= ESTIMATE_TOLERANCE * next.abs();
        lambda = next;
        if settled && iteration + 1 >= ESTIMATE_MIN_ITERATIONS {
            return (lambda, true);
        }
    }
    (lambda, false)
}

/// Inverse iteration with the Cholesky factor `l` for the smallest eigenvalue of the factored
/// matrix: the estimate (from above) and whether it converged. The minimum number of iterations
/// lets a small component along the smallest eigenvector grow before convergence is tested.
pub(super) fn smallest_eigenvalue(l: &[f64], n: usize) -> (f64, bool) {
    let mut v: Vec<[f64; 1]> = start_vector(n).into_iter().map(|x| [x]).collect();
    let mut mu = 0.0f64;
    for iteration in 0..ESTIMATE_ITERATIONS {
        let mut y = v.clone();
        cholesky_solve(l, n, &mut y);
        let next: f64 = v.iter().zip(&y).map(|(a, b)| a[0] * b[0]).sum();
        let norm = y.iter().map(|x| x[0] * x[0]).sum::<f64>().sqrt();
        if norm == 0.0 || !norm.is_finite() {
            return (1.0 / next, false);
        }
        v = y.into_iter().map(|x| [x[0] / norm]).collect();
        let settled = (next - mu).abs() <= ESTIMATE_TOLERANCE * next.abs();
        mu = next;
        if settled && iteration + 1 >= ESTIMATE_MIN_ITERATIONS {
            return (1.0 / mu, true);
        }
    }
    (1.0 / mu, false)
}

/// The infinity norm (largest absolute row sum) of `a`: an upper bound of its largest absolute
/// eigenvalue.
pub(super) fn infinity_norm(a: &[f64], n: usize) -> f64 {
    a.chunks(n)
        .map(|row| row.iter().map(|x| x.abs()).sum::<f64>())
        .fold(0.0f64, f64::max)
}

struct Reflector {
    offset: usize,
    v: Vec<f64>,
    beta: f64,
}

impl Reflector {
    fn apply<const W: usize>(&self, b: &mut [[f64; W]]) {
        let tail = &mut b[self.offset..];
        let mut s = [0.0; W];
        for (vi, bi) in self.v.iter().zip(tail.iter()) {
            for w in 0..W {
                s[w] += vi * bi[w];
            }
        }
        for v in s.iter_mut() {
            *v *= self.beta;
        }
        for (vi, bi) in self.v.iter().zip(tail.iter_mut()) {
            for w in 0..W {
                bi[w] -= s[w] * vi;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Rotation {
    k: usize,
    c: f64,
    s: f64,
}

/// Eigendecomposition `A = Q Z Λ Zᵀ Qᵀ` of a symmetric matrix, with `Q` kept as Householder
/// reflectors and `Z` as the ordered Givens rotations of the QR iteration.
pub(super) struct SymEigen {
    values: Vec<f64>,
    reflectors: Vec<Reflector>,
    rotations: Vec<Rotation>,
}

impl SymEigen {
    /// Decomposes the symmetric row-major `a` (n × n; only symmetric input is meaningful).
    pub(super) fn new(mut a: Vec<f64>, n: usize) -> Result<Self> {
        let (mut d, mut e, reflectors) = tridiagonalize(&mut a, n);
        let mut rotations = Vec::new();
        tridiagonal_qr(&mut d, &mut e, &mut rotations)?;
        Ok(Self {
            values: d,
            reflectors,
            rotations,
        })
    }

    /// The eigenvalues, in no particular order.
    pub(super) fn values(&self) -> &[f64] {
        &self.values
    }

    /// Replaces `b` by `A⁺ b`, where `A⁺` zeroes every eigenvalue whose absolute value is
    /// at most `cutoff`.
    pub(super) fn pseudo_inverse_solve<const W: usize>(&self, b: &mut [[f64; W]], cutoff: f64) {
        for r in &self.reflectors {
            r.apply(b);
        }
        for r in &self.rotations {
            let (x, y) = (b[r.k], b[r.k + 1]);
            for w in 0..W {
                b[r.k][w] = r.c * x[w] - r.s * y[w];
                b[r.k + 1][w] = r.s * x[w] + r.c * y[w];
            }
        }
        for (bi, &lambda) in b.iter_mut().zip(&self.values) {
            for v in bi.iter_mut() {
                *v = if lambda.abs() > cutoff {
                    *v / lambda
                } else {
                    0.0
                };
            }
        }
        for r in self.rotations.iter().rev() {
            let (x, y) = (b[r.k], b[r.k + 1]);
            for w in 0..W {
                b[r.k][w] = r.c * x[w] + r.s * y[w];
                b[r.k + 1][w] = -r.s * x[w] + r.c * y[w];
            }
        }
        for r in self.reflectors.iter().rev() {
            r.apply(b);
        }
    }
}

/// Householder reduction `T = Qᵀ A Q`; returns the diagonal, the sub-diagonal and the reflectors
/// `P_0, P_1, …` with `Q = P_0 P_1 ⋯`.
fn tridiagonalize(a: &mut [f64], n: usize) -> (Vec<f64>, Vec<f64>, Vec<Reflector>) {
    let mut e = vec![0.0; n.saturating_sub(1)];
    let mut reflectors = Vec::with_capacity(n.saturating_sub(2));
    for k in 0..n.saturating_sub(2) {
        let offset = k + 1;
        let m = n - offset;
        let mut v: Vec<f64> = (0..m).map(|i| a[(offset + i) * n + k]).collect();
        let norm = dot(&v, &v).sqrt();
        if norm == 0.0 {
            continue;
        }
        let alpha = if v[0] >= 0.0 { -norm } else { norm };
        v[0] -= alpha;
        let beta = 2.0 / dot(&v, &v);
        e[k] = alpha;
        let p: Vec<f64> = a[offset * n..]
            .par_chunks(n)
            .with_min_len(PAR_MIN_ROWS)
            .map(|row| beta * dot(&row[offset..], &v))
            .collect();
        let half = 0.5 * beta * dot(&p, &v);
        let w: Vec<f64> = p.iter().zip(&v).map(|(pi, vi)| pi - half * vi).collect();
        a[offset * n..]
            .par_chunks_mut(n)
            .with_min_len(PAR_MIN_ROWS)
            .enumerate()
            .for_each(|(i, row)| {
                let (vi, wi) = (v[i], w[i]);
                for (cell, (vj, wj)) in row[offset..].iter_mut().zip(v.iter().zip(&w)) {
                    *cell -= vi * wj + wi * vj;
                }
            });
        reflectors.push(Reflector { offset, v, beta });
    }
    let d = (0..n).map(|i| a[i * n + i]).collect();
    if n >= 2 {
        e[n - 2] = a[(n - 1) * n + n - 2];
    }
    (d, e, reflectors)
}

/// Givens rotation `(c, s)` with `c·x − s·z = r` and `s·x + c·z = 0`.
fn givens(x: f64, z: f64) -> (f64, f64) {
    if z == 0.0 {
        (1.0, 0.0)
    } else if z.abs() > x.abs() {
        let tau = -x / z;
        let s = 1.0 / (1.0 + tau * tau).sqrt();
        (s * tau, s)
    } else {
        let tau = -z / x;
        let c = 1.0 / (1.0 + tau * tau).sqrt();
        (c, c * tau)
    }
}

/// Diagonalises the symmetric tridiagonal matrix `(d, e)` in place, recording every rotation `G`
/// of `T ← Gᵀ T G` in order.
fn tridiagonal_qr(d: &mut [f64], e: &mut [f64], rotations: &mut Vec<Rotation>) -> Result<()> {
    let n = d.len();
    if n <= 1 {
        return Ok(());
    }
    let max_steps = QR_STEPS_PER_EIGENVALUE * n;
    let mut steps = 0usize;
    loop {
        for i in 0..n - 1 {
            let scale = d[i].abs() + d[i + 1].abs();
            if e[i].abs() <= f64::EPSILON * scale || e[i].abs() < f64::MIN_POSITIVE {
                e[i] = 0.0;
            }
        }
        let mut hi = n - 1;
        while hi > 0 && e[hi - 1] == 0.0 {
            hi -= 1;
        }
        if hi == 0 {
            return Ok(());
        }
        let mut lo = hi - 1;
        while lo > 0 && e[lo - 1] != 0.0 {
            lo -= 1;
        }
        steps += 1;
        if steps > max_steps {
            return Err(invalid(
                "landmark system",
                "the symmetric QR iteration did not converge",
            ));
        }
        qr_step(d, e, lo, hi, rotations);
    }
}

/// One implicit symmetric QR step with a Wilkinson shift on the unreduced block `lo..=hi`.
fn qr_step(d: &mut [f64], e: &mut [f64], lo: usize, hi: usize, rotations: &mut Vec<Rotation>) {
    let delta = 0.5 * (d[hi - 1] - d[hi]);
    let off = e[hi - 1];
    let sign = if delta >= 0.0 { 1.0 } else { -1.0 };
    let mu = d[hi] - off * off / (delta + sign * delta.hypot(off));
    let mut x = d[lo] - mu;
    let mut z = e[lo];
    for k in lo..hi {
        let (c, s) = givens(x, z);
        if k > lo {
            e[k - 1] = c * e[k - 1] - s * z;
        }
        let (a, b, o) = (d[k], d[k + 1], e[k]);
        let (cc, ss, cs) = (c * c, s * s, c * s);
        d[k] = cc * a - 2.0 * cs * o + ss * b;
        d[k + 1] = ss * a + 2.0 * cs * o + cc * b;
        e[k] = cs * (a - b) + (cc - ss) * o;
        if k + 1 < hi {
            z = -s * e[k + 1];
            e[k + 1] *= c;
            x = e[k];
        }
        rotations.push(Rotation { k, c, s });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random_spd(n: usize, seed: u64, shift: f64) -> Vec<f64> {
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let b: Vec<f64> = (0..n * n).map(|_| next()).collect();
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = (0..n).map(|k| b[k * n + i] * b[k * n + j]).sum::<f64>();
            }
            a[i * n + i] += shift;
        }
        a
    }

    fn residual<const W: usize>(a: &[f64], n: usize, x: &[[f64; W]], b: &[[f64; W]]) -> f64 {
        let mut worst = 0.0f64;
        for i in 0..n {
            for w in 0..W {
                let ax: f64 = (0..n).map(|j| a[i * n + j] * x[j][w]).sum();
                worst = worst.max((ax - b[i][w]).abs());
            }
        }
        worst
    }

    #[test]
    fn cholesky_solves_spd_systems() {
        let n = 40;
        let a = random_spd(n, 7, 0.5);
        let l = cholesky(&a, n).unwrap();
        let b: Vec<[f64; 3]> = (0..n).map(|i| [i as f64, 1.0, -0.5 * i as f64]).collect();
        let mut x = b.clone();
        cholesky_solve(&l, n, &mut x);
        assert!(residual(&a, n, &x, &b) < 1e-10);
        assert!(cholesky(&[1.0, 2.0, 2.0, 1.0], 2).is_none());
    }

    #[test]
    fn eigenvalues_of_the_discrete_laplacian() {
        let n = 50;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            a[i * n + i] = 2.0;
            if i + 1 < n {
                a[i * n + i + 1] = -1.0;
                a[(i + 1) * n + i] = -1.0;
            }
        }
        let eig = SymEigen::new(a, n).unwrap();
        let mut got = eig.values().to_vec();
        got.sort_by(f64::total_cmp);
        for (k, g) in got.iter().enumerate() {
            let want = 2.0 - 2.0 * ((k + 1) as f64 * std::f64::consts::PI / (n + 1) as f64).cos();
            assert!((g - want).abs() < 1e-12, "{k}: {g} vs {want}");
        }
    }

    #[test]
    fn pseudo_inverse_matches_cholesky_on_spd_systems() {
        let n = 60;
        let a = random_spd(n, 11, 0.1);
        let b: Vec<[f64; 3]> = (0..n)
            .map(|i| [(i as f64).sin(), 1.0, (i as f64 * 0.3).cos()])
            .collect();
        let eig = SymEigen::new(a.clone(), n).unwrap();
        let mut x = b.clone();
        eig.pseudo_inverse_solve(&mut x, 1e-12);
        assert!(residual(&a, n, &x, &b) < 1e-9);
        let l = cholesky(&a, n).unwrap();
        let mut y = b.clone();
        cholesky_solve(&l, n, &mut y);
        for (xi, yi) in x.iter().zip(&y) {
            for w in 0..3 {
                assert!((xi[w] - yi[w]).abs() < 1e-9 * (1.0 + yi[w].abs()));
            }
        }
    }

    #[test]
    fn eigenvalue_estimates_converge_and_bracket_the_spectrum() {
        let n = 30;
        let u: Vec<f64> = (0..n).map(|i| ((i * 7 + 3) % 11) as f64 - 5.0).collect();
        let uu = dot(&u, &u);
        let lambda: Vec<f64> = (0..n).map(|i| 0.01 * 1.25f64.powi(i as i32)).collect();
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = 0.0;
                for k in 0..n {
                    let hik = f64::from(u8::from(i == k)) - 2.0 * u[i] * u[k] / uu;
                    let hjk = f64::from(u8::from(j == k)) - 2.0 * u[j] * u[k] / uu;
                    s += hik * lambda[k] * hjk;
                }
                a[i * n + j] = s;
            }
        }
        for i in 0..n {
            for j in 0..i {
                a[j * n + i] = a[i * n + j];
            }
        }
        let (max, min) = (lambda[n - 1], lambda[0]);
        let l = cholesky(&a, n).unwrap();
        let (max_est, max_ok) = largest_eigenvalue(&a, n);
        let (min_est, min_ok) = smallest_eigenvalue(&l, n);
        assert!(max_ok && min_ok);
        assert!(infinity_norm(&a, n) >= max);
        assert!((max_est / max - 1.0).abs() < 1e-8, "{max_est} vs {max}");
        assert!((min_est / min - 1.0).abs() < 1e-8, "{min_est} vs {min}");
        let mut got = SymEigen::new(a, n).unwrap().values().to_vec();
        got.sort_by(f64::total_cmp);
        for (g, w) in got.iter().zip(&lambda) {
            assert!((g - w).abs() < 1e-12 * max, "{g} vs {w}");
        }
    }

    #[test]
    fn pseudo_inverse_returns_the_minimum_norm_solution_of_a_singular_system() {
        let u = [1.0, 2.0, -1.0, 0.5];
        let v = [0.0, 1.0, 1.0, -2.0];
        let n = 4;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = 3.0 * u[i] * u[j] + 2.0 * v[i] * v[j];
            }
        }
        let eig = SymEigen::new(a.clone(), n).unwrap();
        let rank = eig.values().iter().filter(|x| x.abs() > 1e-9).count();
        assert_eq!(rank, 2);
        let b: Vec<[f64; 1]> = (0..n)
            .map(|i| [u[i] + v[i] + if i == 0 { 5.0 } else { 0.0 }])
            .collect();
        let mut x = b.clone();
        eig.pseudo_inverse_solve(&mut x, 1e-9);
        let uu: f64 = u.iter().map(|x| x * x).sum();
        let vv: f64 = v.iter().map(|x| x * x).sum();
        let bu: f64 = (0..n).map(|i| b[i][0] * u[i]).sum();
        let bv: f64 = (0..n).map(|i| b[i][0] * v[i]).sum();
        let uv: f64 = (0..n).map(|i| u[i] * v[i]).sum();
        assert!(uv.abs() < 1e-15);
        for i in 0..n {
            let want = bu / (3.0 * uu * uu) * u[i] + bv / (2.0 * vv * vv) * v[i];
            assert!((x[i][0] - want).abs() < 1e-12, "{i}: {} vs {want}", x[i][0]);
        }
    }

    #[test]
    fn small_matrices_decompose() {
        let eig = SymEigen::new(vec![4.0], 1).unwrap();
        assert_eq!(eig.values(), &[4.0]);
        let eig = SymEigen::new(vec![2.0, 1.0, 1.0, 2.0], 2).unwrap();
        let mut v = eig.values().to_vec();
        v.sort_by(f64::total_cmp);
        assert!((v[0] - 1.0).abs() < 1e-14 && (v[1] - 3.0).abs() < 1e-14);
        let eig = SymEigen::new(vec![0.0; 9], 3).unwrap();
        assert!(eig.values().iter().all(|x| *x == 0.0));
    }
}

// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: Apache-2.0

//! Landmark displacement fields: Gaussian radial basis functions with a radius per landmark and an
//! analytic regulariser, the model of manual normalization refinement in WarpDrive.
//!
//! # Model
//!
//! Landmarks `l = 1…M` have a target `t_l`, a source `s_l` and a radius `ρ_l` (mm). The field
//!
//! ```text
//! u(x) = Σ_l c_l ψ(‖x − t_l‖; ρ_l),    ψ(d; ρ) = exp(−(d/ρ)²),    c_l ∈ R³
//! ```
//!
//! asks that `u(t_l) ≈ d_l = s_l − t_l`. The coefficients solve, one axis at a time with the same
//! matrix,
//!
//! ```text
//! (GᵀG + λR) c = Gᵀ d,    G_kj = ψ(‖t_k − t_j‖; ρ_k)
//! ```
//!
//! with the stiffness `λ ≥ 0`. `G` uses the radius of the row landmark `k` while the field uses the
//! radius of the centre `l`, as WarpDrive does: with unequal radii the fit does not interpolate the
//! landmarks exactly even for `λ = 0`. `R` is the analytic integral of the product of the Laplacians
//! of two Gaussian kernels (Shusharina and Sharp 2012) in the form WarpDrive uses: with `r̄` the mean
//! radius, `κ = (π/2)^{3/2} / r̄` and `q_ij = ‖t_i − t_j‖² / (ρ_i ρ_j)`,
//!
//! ```text
//! R_ii = 15κ,    R_ij = κ exp(−q_ij / 2) (q_ij² − 10 q_ij + 15)  (i ≠ j)
//! ```
//!
//! Everything runs in `f64`. The system is solved by Cholesky when the matrix is positive definite,
//! its condition number is below [`CHOLESKY_MAX_CONDITION`] and its smallest singular value is at
//! least [`CHOLESKY_MIN_MARGIN`] times the cutoff; for this test the largest singular value is
//! bounded from above by the infinity norm and the smallest comes from an inverse iteration that
//! must converge (at least 30 steps).
//! Otherwise the system is solved by the pseudo-inverse, which zeroes the
//! singular values at or below an absolute cutoff ([`DEFAULT_SINGULAR_VALUE_CUTOFF`], the tolerance
//! WarpDrive passes to its SVD). [`SolverReport`] says which path ran and what it found.
//!
//! The field is evaluated with a cutoff: a landmark adds nothing at `‖x − t_l‖ > 4ρ_l`, where its
//! term is below `exp(−16) ≈ 1.13e-7` times `‖c_l‖` ([`LandmarkField::cutoff_error_bound`]).
//! [`LandmarkField::evaluate_grid`] visits only the voxels inside each landmark's support and runs
//! the slices in parallel; [`LandmarkField::evaluate_points`] bins the landmarks in space.
//!
//! A fit costs `O(M³)` time and holds a few `M × M` matrices in `f64` (about 10 MB at
//! `M = 500`, 1 GB at `M = 5000`); there is no limit on `M`.
//!
//! All positions are in one physical frame in millimetres, the frame of the [`Grid`] the field is
//! evaluated on (ITK LPS for this crate). The model is invariant under translations and commutes with
//! rotations and reflections, so the frame matters only for consistency.
//!
//! References: N. Shusharina and G. Sharp, *Analytic regularization of landmark-based image
//! registration*, Phys. Med. Biol. (2012); S. Oxenford et al., *WarpDrive: Improving spatial
//! normalization using manual refinements*, Med. Image Anal. 92 (2024) 103041.

mod dense;
mod eval;

use rayon::prelude::*;

use crate::error::{invalid, Result};
use crate::grid::Grid;
use crate::linalg::Vec3;

pub use eval::interaction_grid;

/// A landmark adds nothing to the field farther than this many radii from its target.
pub const CUTOFF_RADII: f64 = 4.0;

/// Absolute cutoff on the singular values of the system matrix: WarpDrive's SVD tolerance.
pub const DEFAULT_SINGULAR_VALUE_CUTOFF: f64 = 1e-6;

/// The Cholesky path runs only when the condition number (estimate) is below this.
pub const CHOLESKY_MAX_CONDITION: f64 = 1e5;

/// The Cholesky path runs only when the smallest singular value (estimate) is at least this many
/// times the singular-value cutoff.
pub const CHOLESKY_MIN_MARGIN: f64 = 1e3;

/// One landmark pair: the subject content the field shows at `source` is shown at `target`, so
/// that `u(target) ≈ source − target`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Landmark {
    /// Target position (mm); the centre of the landmark's kernel.
    pub target: Vec3,
    /// Source position (mm).
    pub source: Vec3,
    /// Gaussian radius `ρ` (mm), positive.
    pub radius: f64,
}

/// Which solver [`LandmarkField::fit`] may use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Solver {
    /// Cholesky when the matrix qualifies (see the module documentation), else the pseudo-inverse.
    #[default]
    Auto,
    /// Always the pseudo-inverse.
    PseudoInverse,
}

/// Options of [`LandmarkField::fit`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitOptions {
    /// Stiffness `λ ≥ 0`; `0` fits the landmarks as closely as the matrix allows.
    pub stiffness: f64,
    /// Absolute cutoff of the pseudo-inverse: singular values at or below it are zeroed.
    pub singular_value_cutoff: f64,
    /// Solver choice.
    pub solver: Solver,
}

impl FitOptions {
    /// Options with the given stiffness, [`DEFAULT_SINGULAR_VALUE_CUTOFF`] and [`Solver::Auto`].
    pub fn new(stiffness: f64) -> Self {
        Self {
            stiffness,
            singular_value_cutoff: DEFAULT_SINGULAR_VALUE_CUTOFF,
            solver: Solver::Auto,
        }
    }
}

/// The solver that produced the coefficients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverPath {
    /// No landmarks: the field is zero.
    Empty,
    /// Cholesky factorisation; the singular values in the report are estimates.
    Cholesky,
    /// Pseudo-inverse from a symmetric eigendecomposition; the singular values are computed.
    PseudoInverse,
}

/// What the solve found.
#[derive(Clone, Debug, PartialEq)]
pub struct SolverReport {
    /// Number of landmarks `M` (the system is `M × M` per axis).
    pub landmarks: usize,
    /// Solver that ran.
    pub path: SolverPath,
    /// Why [`Solver::Auto`] did not use Cholesky; `None` when it did, or when the pseudo-inverse
    /// was asked for.
    pub cholesky_rejected: Option<&'static str>,
    /// Singular values kept (equal to `landmarks` on the Cholesky path).
    pub rank: usize,
    /// Singular values zeroed by the cutoff (the dropped directions), largest first; the same three
    /// times over in a `3M × 3M` formulation.
    pub dropped_singular_values: Vec<f64>,
    /// Largest singular value (a power-iteration estimate from below on the Cholesky path).
    pub largest_singular_value: f64,
    /// Smallest singular value (an estimate from above on the Cholesky path).
    pub smallest_singular_value: f64,
    /// Largest over smallest singular value (from the estimates on the Cholesky path); infinite
    /// for a singular matrix.
    pub condition: f64,
    /// Cutoff the pseudo-inverse used (or would have used).
    pub singular_value_cutoff: f64,
    /// Stiffness of the fit.
    pub stiffness: f64,
}

/// A fitted landmark field `u(x) = Σ_l c_l ψ(‖x − t_l‖; ρ_l)`.
#[derive(Clone, Debug, PartialEq)]
pub struct LandmarkField {
    centres: Vec<Vec3>,
    radii: Vec<f64>,
    coefficients: Vec<Vec3>,
}

#[inline]
pub(crate) fn dist2(a: Vec3, b: Vec3) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}

/// The kernel `ψ` of a squared distance.
#[inline]
pub(crate) fn psi(d2: f64, radius: f64) -> f64 {
    (-d2 / (radius * radius)).exp()
}

fn check_landmarks(landmarks: &[Landmark]) -> Result<()> {
    for (i, l) in landmarks.iter().enumerate() {
        if !l.radius.is_finite() || l.radius <= 0.0 {
            return Err(invalid(
                "landmark field",
                format!(
                    "landmark {i}: radius must be positive and finite, got {}",
                    l.radius
                ),
            ));
        }
        if l.target.iter().chain(&l.source).any(|v| !v.is_finite()) {
            return Err(invalid(
                "landmark field",
                format!("landmark {i}: positions must be finite"),
            ));
        }
    }
    Ok(())
}

/// The design matrix `G` (row-major `M × M`): `G_kj = ψ(‖t_k − t_j‖; ρ_k)`.
fn design_matrix(landmarks: &[Landmark]) -> Vec<f64> {
    let m = landmarks.len();
    let mut g = vec![0.0; m * m];
    g.par_chunks_mut(m.max(1)).enumerate().for_each(|(k, row)| {
        let lk = &landmarks[k];
        for (cell, lj) in row.iter_mut().zip(landmarks) {
            *cell = psi(dist2(lk.target, lj.target), lk.radius);
        }
    });
    g
}

/// The regulariser `R` (row-major `M × M`, symmetric).
fn regulariser_matrix(landmarks: &[Landmark]) -> Vec<f64> {
    let m = landmarks.len();
    if m == 0 {
        return Vec::new();
    }
    let mean_radius = landmarks.iter().map(|l| l.radius).sum::<f64>() / m as f64;
    let kappa = std::f64::consts::FRAC_PI_2.powf(1.5) / mean_radius;
    let mut r = vec![0.0; m * m];
    r.par_chunks_mut(m).enumerate().for_each(|(i, row)| {
        let li = &landmarks[i];
        for (j, (cell, lj)) in row.iter_mut().zip(landmarks).enumerate() {
            *cell = if i == j {
                15.0 * kappa
            } else {
                let q = dist2(li.target, lj.target) / (li.radius * lj.radius);
                kappa * (-0.5 * q).exp() * (q * q - 10.0 * q + 15.0)
            };
        }
    });
    r
}

/// The system `A = GᵀG + λR` and the right-hand sides `Gᵀ d`.
fn normal_equations(landmarks: &[Landmark], stiffness: f64) -> (Vec<f64>, Vec<Vec3>) {
    let m = landmarks.len();
    let g = design_matrix(landmarks);
    let mut gt = vec![0.0; m * m];
    for k in 0..m {
        for j in 0..m {
            gt[j * m + k] = g[k * m + j];
        }
    }
    let r = regulariser_matrix(landmarks);
    let mut a = vec![0.0; m * m];
    a.par_chunks_mut(m).enumerate().for_each(|(i, row)| {
        let ci = &gt[i * m..(i + 1) * m];
        for (j, cell) in row.iter_mut().enumerate() {
            let cj = &gt[j * m..(j + 1) * m];
            let s: f64 = ci.iter().zip(cj).map(|(x, y)| x * y).sum();
            *cell = s + stiffness * r[i * m + j];
        }
    });
    let data: Vec<Vec3> = landmarks
        .iter()
        .map(|l| {
            [
                l.source[0] - l.target[0],
                l.source[1] - l.target[1],
                l.source[2] - l.target[2],
            ]
        })
        .collect();
    let rhs: Vec<Vec3> = (0..m)
        .into_par_iter()
        .map(|i| {
            let ci = &gt[i * m..(i + 1) * m];
            let mut acc = [0.0; 3];
            for (gk, dk) in ci.iter().zip(&data) {
                for a in 0..3 {
                    acc[a] += gk * dk[a];
                }
            }
            acc
        })
        .collect();
    (a, rhs)
}

impl LandmarkField {
    /// The zero field.
    pub fn empty() -> Self {
        Self {
            centres: Vec::new(),
            radii: Vec::new(),
            coefficients: Vec::new(),
        }
    }

    /// Fits the field to `landmarks`. Fails for a non-positive or non-finite radius, a
    /// non-finite position, a negative or non-finite stiffness or cutoff, or when the
    /// eigendecomposition does not converge. No landmarks give the zero field.
    pub fn fit(landmarks: &[Landmark], options: &FitOptions) -> Result<(Self, SolverReport)> {
        check_landmarks(landmarks)?;
        if !options.stiffness.is_finite() || options.stiffness < 0.0 {
            return Err(invalid(
                "landmark field",
                format!(
                    "stiffness must be finite and >= 0, got {}",
                    options.stiffness
                ),
            ));
        }
        let cutoff = options.singular_value_cutoff;
        if !cutoff.is_finite() || cutoff < 0.0 {
            return Err(invalid(
                "landmark field",
                format!("singular value cutoff must be finite and >= 0, got {cutoff}"),
            ));
        }
        let m = landmarks.len();
        let mut report = SolverReport {
            landmarks: m,
            path: SolverPath::Empty,
            cholesky_rejected: None,
            rank: 0,
            dropped_singular_values: Vec::new(),
            largest_singular_value: 0.0,
            smallest_singular_value: 0.0,
            condition: 1.0,
            singular_value_cutoff: cutoff,
            stiffness: options.stiffness,
        };
        if m == 0 {
            return Ok((Self::empty(), report));
        }
        let (a, rhs) = normal_equations(landmarks, options.stiffness);
        let mut coefficients = rhs.clone();
        let mut solved = false;
        if options.solver == Solver::Auto {
            match dense::cholesky(&a, m) {
                None => report.cholesky_rejected = Some("not positive definite"),
                Some(l) => {
                    let (largest, largest_ok) = dense::largest_eigenvalue(&a, m);
                    let (smallest, smallest_ok) = dense::smallest_eigenvalue(&l, m);
                    let bound = dense::infinity_norm(&a, m) / smallest;
                    if !(largest_ok && smallest_ok) {
                        report.cholesky_rejected = Some("eigenvalue estimates did not converge");
                    } else if !(bound.is_finite() && bound < CHOLESKY_MAX_CONDITION) {
                        report.cholesky_rejected = Some("condition number too large");
                    } else if smallest < CHOLESKY_MIN_MARGIN * cutoff {
                        report.cholesky_rejected =
                            Some("smallest singular value too close to the cutoff");
                    } else {
                        dense::cholesky_solve(&l, m, &mut coefficients);
                        report.path = SolverPath::Cholesky;
                        report.rank = m;
                        report.largest_singular_value = largest;
                        report.smallest_singular_value = smallest;
                        report.condition = largest / smallest;
                        solved = true;
                    }
                }
            }
        }
        if !solved {
            let eig = dense::SymEigen::new(a, m)?;
            eig.pseudo_inverse_solve(&mut coefficients, cutoff);
            let mut sv: Vec<f64> = eig.values().iter().map(|v| v.abs()).collect();
            sv.sort_by(|x, y| y.total_cmp(x));
            report.path = SolverPath::PseudoInverse;
            report.rank = sv.iter().filter(|&&s| s > cutoff).count();
            report.dropped_singular_values = sv[report.rank..].to_vec();
            report.largest_singular_value = sv[0];
            report.smallest_singular_value = sv[m - 1];
            report.condition = if sv[m - 1] > 0.0 {
                sv[0] / sv[m - 1]
            } else {
                f64::INFINITY
            };
        }
        let field = Self {
            centres: landmarks.iter().map(|l| l.target).collect(),
            radii: landmarks.iter().map(|l| l.radius).collect(),
            coefficients,
        };
        Ok((field, report))
    }

    /// Number of landmarks.
    pub fn len(&self) -> usize {
        self.centres.len()
    }

    /// Whether the field has no landmarks (and is zero).
    pub fn is_empty(&self) -> bool {
        self.centres.is_empty()
    }

    /// Kernel centres `t_l` (mm).
    pub fn centres(&self) -> &[Vec3] {
        &self.centres
    }

    /// Kernel radii `ρ_l` (mm).
    pub fn radii(&self) -> &[f64] {
        &self.radii
    }

    /// Coefficients `c_l` (mm).
    pub fn coefficients(&self) -> &[Vec3] {
        &self.coefficients
    }

    /// Upper bound of `‖u_exact(x) − u(x)‖` from the cutoff at any point:
    /// `exp(−16) Σ_l ‖c_l‖`.
    pub fn cutoff_error_bound(&self) -> f64 {
        let tail = (-(CUTOFF_RADII * CUTOFF_RADII)).exp();
        tail * self
            .coefficients
            .iter()
            .map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt())
            .sum::<f64>()
    }

    /// `u(x)` with the cutoff: landmarks farther than `4ρ_l` from `x` are skipped.
    pub fn evaluate(&self, x: Vec3) -> Vec3 {
        let mut acc = [0.0; 3];
        for l in 0..self.centres.len() {
            self.add_term(l, x, &mut acc);
        }
        acc
    }

    /// `u(x)` summed over every landmark, without the cutoff.
    pub fn evaluate_exact(&self, x: Vec3) -> Vec3 {
        let mut acc = [0.0; 3];
        for ((t, &rho), c) in self.centres.iter().zip(&self.radii).zip(&self.coefficients) {
            let w = psi(dist2(x, *t), rho);
            for a in 0..3 {
                acc[a] += c[a] * w;
            }
        }
        acc
    }

    #[inline]
    fn add_term(&self, l: usize, x: Vec3, acc: &mut Vec3) {
        let rho = self.radii[l];
        let d2 = dist2(x, self.centres[l]);
        let reach = CUTOFF_RADII * rho;
        if d2 > reach * reach {
            return;
        }
        let w = psi(d2, rho);
        let c = self.coefficients[l];
        for a in 0..3 {
            acc[a] += c[a] * w;
        }
    }

    /// Evaluates the field on every voxel of `grid` (in its physical frame) with the cutoff.
    pub fn evaluate_grid(&self, grid: &Grid) -> Result<crate::field_ops::VectorField> {
        eval::evaluate_grid(self, grid)
    }

    /// Evaluates the field at many points with the cutoff, in parallel; equal to [`Self::evaluate`]
    /// at each point.
    pub fn evaluate_points(&self, points: &[Vec3]) -> Vec<Vec3> {
        eval::evaluate_points(self, points)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lm(t: Vec3, s: Vec3, radius: f64) -> Landmark {
        Landmark {
            target: t,
            source: s,
            radius,
        }
    }

    fn three() -> Vec<Landmark> {
        vec![
            lm([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 10.0),
            lm([10.0, 0.0, 0.0], [10.0, 2.0, 0.0], 20.0),
            lm([0.0, 20.0, 0.0], [0.0, 20.0, -3.0], 40.0),
        ]
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-14 * (1.0 + b.abs())
    }

    #[test]
    fn design_matrix_uses_the_radius_of_the_row_landmark() {
        let g = design_matrix(&three());
        let e = |x: f64| (-x).exp();
        let want = [
            [1.0, e(1.0), e(4.0)],
            [e(0.25), 1.0, e(1.25)],
            [e(0.25), e(0.3125), 1.0],
        ];
        for k in 0..3 {
            for j in 0..3 {
                assert!(
                    close(g[k * 3 + j], want[k][j]),
                    "G[{k}][{j}] = {}",
                    g[k * 3 + j]
                );
            }
        }
    }

    #[test]
    fn regulariser_matches_hand_computed_values() {
        let r = regulariser_matrix(&three());
        let kappa = (std::f64::consts::PI / 2.0).powf(1.5) / (70.0 / 3.0);
        let e = |x: f64| (-x).exp();
        let r12 = kappa * e(0.25) * 10.25;
        let r13 = kappa * e(0.5) * 6.0;
        let r23 = kappa * e(0.3125) * 9.140625;
        let want = [
            [15.0 * kappa, r12, r13],
            [r12, 15.0 * kappa, r23],
            [r13, r23, 15.0 * kappa],
        ];
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    close(r[i * 3 + j], want[i][j]),
                    "R[{i}][{j}] = {}",
                    r[i * 3 + j]
                );
            }
        }
    }

    #[test]
    fn system_matrix_is_exactly_symmetric() {
        let (a, rhs) = normal_equations(&three(), 0.7);
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(a[i * 3 + j].to_bits(), a[j * 3 + i].to_bits());
            }
        }
        let g = design_matrix(&three());
        let d = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, -3.0]];
        for i in 0..3 {
            for ax in 0..3 {
                let want: f64 = (0..3).map(|k| g[k * 3 + i] * d[k][ax]).sum();
                assert!(close(rhs[i][ax], want));
            }
        }
    }
}

// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

//! Synthetic post-operative CTs with exact ground truth for testing the lead-rotation
//! detector (specs/20 §15). Test-only: no pipeline crate depends on it.

pub mod bench;
pub mod case;
pub mod error;
pub mod fft;
pub mod geometry;
pub mod nifti;
pub mod phantom;
pub mod physics;
pub mod recon;
pub mod rng;
pub mod scanner;
pub mod sets;
pub mod validate;
pub mod vec3;

pub use case::{simulate_case, CaseOutput, CaseSpec, Truth};
pub use error::{Result, SimError};
pub use geometry::LeadModel;
pub use scanner::{Helical, HelicalInterpolation, Protocol};

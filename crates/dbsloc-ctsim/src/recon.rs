// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use serde::{Deserialize, Serialize};

use crate::fft::Fft;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Kernel {
    Soft,
    Medium,
    Standard,
    Bone,
}

impl Kernel {
    /// Hann window cutoff as a fraction of the detector Nyquist frequency; `None` = ramp only.
    pub fn hann_cutoff(self) -> Option<f64> {
        match self {
            Kernel::Soft => Some(0.5),
            Kernel::Medium => Some(0.65),
            Kernel::Standard => Some(0.8),
            Kernel::Bone => None,
        }
    }

    pub fn dicom_name(self) -> &'static str {
        match self {
            Kernel::Soft => "SOFT",
            Kernel::Medium => "MEDIUM",
            Kernel::Standard => "STANDARD",
            Kernel::Bone => "BONE",
        }
    }

    /// Window gain at `f`, a fraction of the Nyquist frequency.
    pub fn window(self, f: f64) -> f64 {
        match self.hann_cutoff() {
            None => 1.0,
            Some(c) if f < c => 0.5 + 0.5 * (std::f64::consts::PI * f / c).cos(),
            Some(_) => 0.0,
        }
    }
}

/// Equiangular fan-beam filter (Kak and Slaney, ch. 3.4.2) with a windowed band-limited ramp.
pub struct FanFilter {
    fft: Fft,
    g_re: Vec<f64>,
    g_im: Vec<f64>,
    channels: usize,
    alpha: f64,
}

impl FanFilter {
    pub fn new(channels: usize, alpha: f64, kernel: Kernel) -> Option<Self> {
        let m = (2 * channels).next_power_of_two();
        let fft = Fft::new(m)?;
        let signed = |i: usize| {
            if i <= m / 2 {
                i as f64
            } else {
                i as f64 - m as f64
            }
        };
        let mut re = vec![0.0; m];
        let mut im = vec![0.0; m];
        for (i, v) in re.iter_mut().enumerate() {
            let n = signed(i);
            *v = if n == 0.0 {
                1.0 / (4.0 * alpha * alpha)
            } else if (n as i64) % 2 != 0 {
                -1.0 / (n * n * std::f64::consts::PI.powi(2) * alpha * alpha)
            } else {
                0.0
            };
        }
        fft.transform(&mut re, &mut im, false);
        for k in 0..m {
            let f = k.min(m - k) as f64 / m as f64 / 0.5;
            let w = kernel.window(f);
            re[k] *= w;
            im[k] *= w;
        }
        fft.transform(&mut re, &mut im, true);
        for (i, v) in re.iter_mut().enumerate() {
            let a = signed(i) * alpha;
            let r = if a == 0.0 { 1.0 } else { a / a.sin() };
            *v *= 0.5 * r * r;
        }
        im.iter_mut().for_each(|v| *v = 0.0);
        fft.transform(&mut re, &mut im, false);
        Some(Self {
            fft,
            g_re: re,
            g_im: im,
            channels,
            alpha,
        })
    }

    /// `row`: weighted projection `p D cos γ` per channel; returns the filtered projection.
    pub fn apply(&self, row: &[f64]) -> Vec<f64> {
        let m = self.fft.len();
        let mut re = vec![0.0; m];
        let mut im = vec![0.0; m];
        re[..self.channels].copy_from_slice(&row[..self.channels]);
        self.fft.transform(&mut re, &mut im, false);
        for k in 0..m {
            let (a, b) = (re[k], im[k]);
            re[k] = a * self.g_re[k] - b * self.g_im[k];
            im[k] = a * self.g_im[k] + b * self.g_re[k];
        }
        self.fft.transform(&mut re, &mut im, true);
        re.truncate(self.channels);
        re.iter_mut().for_each(|v| *v *= self.alpha);
        re
    }
}

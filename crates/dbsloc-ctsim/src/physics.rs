// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::error::{Result, SimError};

pub const E_MIN_KEV: f64 = 10.0;
pub const N_ENERGIES: usize = 111;
pub const KVP: f64 = 120.0;
pub const INHERENT_AL_MM: f64 = 2.5;
/// Added flat filtration (simulator assumption): with the inherent 2.5 mm the beam passes
/// 7 mm aluminium equivalent, inside the 6-9 mm typical of clinical CT tubes.
pub const ADDED_AL_MM: f64 = 4.5;
pub const BRAIN_DENSITY_SCALE: f64 = 1.04;

const XCOM_TSV: &str = include_str!("../assets/xcom_mass_attenuation.tsv");

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Material {
    Water,
    Brain,
    Bone,
    PtIr,
    Polyurethane,
    Air,
    Aluminium,
}

impl Material {
    pub const ALL: [Material; 7] = [
        Material::Water,
        Material::Brain,
        Material::Bone,
        Material::PtIr,
        Material::Polyurethane,
        Material::Air,
        Material::Aluminium,
    ];

    /// g/cm³.
    pub fn density(self) -> f64 {
        match self {
            Material::Water => 1.0,
            Material::Brain => BRAIN_DENSITY_SCALE,
            Material::Bone => 1.92,
            Material::PtIr => 21.5,
            Material::Polyurethane => 1.2,
            Material::Air => 0.001_205,
            Material::Aluminium => 2.699,
        }
    }

    /// Mass fractions. Cortical bone: ICRU Report 44; water and dry air: NIST compositions;
    /// polyurethane: the repeat unit C17H16N2O4 (diphenylmethane diisocyanate + ethylene glycol);
    /// brain: water scaled to 40 HU.
    pub fn composition(self) -> &'static [(&'static str, f64)] {
        match self {
            Material::Water | Material::Brain => &[("H", 0.111_894), ("O", 0.888_106)],
            Material::Bone => &[
                ("H", 0.034),
                ("C", 0.155),
                ("N", 0.042),
                ("O", 0.435),
                ("Na", 0.001),
                ("Mg", 0.002),
                ("P", 0.103),
                ("S", 0.003),
                ("Ca", 0.225),
            ],
            Material::PtIr => &[("Pt", 0.9), ("Ir", 0.1)],
            Material::Polyurethane => &[
                ("C", 0.653_77),
                ("H", 0.051_64),
                ("N", 0.089_70),
                ("O", 0.204_90),
            ],
            Material::Air => &[
                ("C", 0.000_124),
                ("N", 0.755_268),
                ("O", 0.231_781),
                ("Ar", 0.012_827),
            ],
            Material::Aluminium => &[("Al", 1.0)],
        }
    }
}

pub struct XcomTable {
    pub energies_kev: Vec<f64>,
    pub symbols: Vec<String>,
    values: Vec<Vec<f64>>,
}

impl XcomTable {
    pub fn embedded() -> Result<Self> {
        Self::parse(XCOM_TSV)
    }

    pub fn parse(text: &str) -> Result<Self> {
        let mut lines = text
            .lines()
            .filter(|l| !l.starts_with('#') && !l.trim().is_empty());
        let header = lines
            .next()
            .ok_or_else(|| SimError::Xcom("no header row".into()))?;
        let symbols: Vec<String> = header.split('\t').skip(1).map(str::to_owned).collect();
        let mut energies = Vec::new();
        let mut values = vec![Vec::new(); symbols.len()];
        for line in lines {
            let mut cols = line.split('\t');
            let e = parse_num(cols.next(), line)?;
            energies.push(e);
            for v in values.iter_mut() {
                v.push(parse_num(cols.next(), line)?);
            }
        }
        if energies.len() != N_ENERGIES
            || energies
                .iter()
                .enumerate()
                .any(|(i, e)| (e - (E_MIN_KEV + i as f64)).abs() > 1e-9)
        {
            return Err(SimError::Xcom(format!(
                "expected {N_ENERGIES} rows at 1 keV steps from {E_MIN_KEV} keV"
            )));
        }
        Ok(Self {
            energies_kev: energies,
            symbols,
            values,
        })
    }

    pub fn mass_attenuation(&self, symbol: &str) -> Option<&[f64]> {
        let i = self.symbols.iter().position(|s| s == symbol)?;
        Some(&self.values[i])
    }

    /// cm²/g by the mixture rule.
    pub fn material_mass_attenuation(&self, m: Material) -> Result<Vec<f64>> {
        let mut out = vec![0.0; self.energies_kev.len()];
        for (sym, w) in m.composition() {
            let mu = self
                .mass_attenuation(sym)
                .ok_or_else(|| SimError::Xcom(format!("element {sym} missing")))?;
            for (o, v) in out.iter_mut().zip(mu) {
                *o += w * v;
            }
        }
        Ok(out)
    }

    /// Linear attenuation in 1/mm.
    pub fn linear_attenuation(&self, m: Material) -> Result<Vec<f64>> {
        let rho = m.density();
        Ok(self
            .material_mass_attenuation(m)?
            .into_iter()
            .map(|v| v * rho / 10.0)
            .collect())
    }
}

fn parse_num(s: Option<&str>, line: &str) -> Result<f64> {
    s.and_then(|v| v.trim().parse::<f64>().ok())
        .ok_or_else(|| SimError::Xcom(format!("bad row: {line}")))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Detection {
    /// Signal proportional to the absorbed energy, weight `E · N(E)` (clinical CT detectors).
    EnergyIntegrating,
    /// Signal proportional to the photon count, weight `N(E)`.
    PhotonCounting,
}

/// Spectrum of a tungsten anode from Kramers' law, photons `N(E) ∝ (E_max − E)/E`, behind
/// aluminium filtration, weighted by the detector response; normalised to sum 1.
pub struct Spectrum {
    pub energies_kev: Vec<f64>,
    pub weights: Vec<f64>,
}

impl Spectrum {
    pub fn kramers(
        kvp: f64,
        filter_al_mm: f64,
        detection: Detection,
        xcom: &XcomTable,
    ) -> Result<Self> {
        let mu_al = xcom.linear_attenuation(Material::Aluminium)?;
        let mut w: Vec<f64> = xcom
            .energies_kev
            .iter()
            .zip(&mu_al)
            .map(|(&e, &mu)| {
                let n = ((kvp - e).max(0.0) / e) * (-mu * filter_al_mm).exp();
                match detection {
                    Detection::EnergyIntegrating => e * n,
                    Detection::PhotonCounting => n,
                }
            })
            .collect();
        let s: f64 = w.iter().sum();
        if s.is_nan() || s <= 0.0 {
            return Err(SimError::Xcom("empty spectrum".into()));
        }
        w.iter_mut().for_each(|v| *v /= s);
        Ok(Self {
            energies_kev: xcom.energies_kev.clone(),
            weights: w,
        })
    }

    pub fn mean_energy(&self) -> f64 {
        self.energies_kev
            .iter()
            .zip(&self.weights)
            .map(|(e, w)| e * w)
            .sum()
    }
}

/// Path lengths (mm) along one ray. `water` is water-equivalent: brain counts 1.04×.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Paths {
    pub water: f64,
    pub bone: f64,
    pub ptir: f64,
    pub pu: f64,
}

impl Paths {
    pub fn add(&mut self, m: Material, length: f64) {
        match m {
            Material::Water => self.water += length,
            Material::Brain => self.water += BRAIN_DENSITY_SCALE * length,
            Material::Bone => self.bone += length,
            Material::PtIr => self.ptir += length,
            Material::Polyurethane => self.pu += length,
            Material::Air | Material::Aluminium => {}
        }
    }

    pub fn clamp(&mut self) {
        self.water = self.water.max(0.0);
        self.bone = self.bone.max(0.0);
        self.ptir = self.ptir.max(0.0);
        self.pu = self.pu.max(0.0);
    }
}

const LUT_WATER_STEP: f64 = 0.5;
const LUT_WATER_N: usize = 841;
const LUT_BONE_STEP: f64 = 0.25;
const LUT_BONE_N: usize = 321;
const PRE_STEP: f64 = 0.5;
const PRE_N: usize = 1201;

pub struct Physics {
    pub spectrum: Spectrum,
    pub mu_water: Vec<f64>,
    pub mu_bone: Vec<f64>,
    pub mu_ptir: Vec<f64>,
    pub mu_pu: Vec<f64>,
    /// Water attenuation (1/mm) the HU scale refers to: slope of the polychromatic water
    /// projection between 140 and 160 mm.
    pub mu_ref: f64,
    lut: Vec<f32>,
    pre: Vec<f64>,
}

impl Physics {
    pub fn new() -> Result<Self> {
        let xcom = XcomTable::embedded()?;
        let spectrum = Spectrum::kramers(
            KVP,
            INHERENT_AL_MM + ADDED_AL_MM,
            Detection::EnergyIntegrating,
            &xcom,
        )?;
        let mu_water = xcom.linear_attenuation(Material::Water)?;
        let mu_bone = xcom.linear_attenuation(Material::Bone)?;
        let mu_ptir = xcom.linear_attenuation(Material::PtIr)?;
        let mu_pu = xcom.linear_attenuation(Material::Polyurethane)?;
        let mut p = Self {
            spectrum,
            mu_water,
            mu_bone,
            mu_ptir,
            mu_pu,
            mu_ref: 0.0,
            lut: Vec::new(),
            pre: Vec::new(),
        };
        let mut lut = vec![0f32; LUT_WATER_N * LUT_BONE_N];
        for i in 0..LUT_WATER_N {
            for j in 0..LUT_BONE_N {
                let t = p.exact_transmission(&Paths {
                    water: i as f64 * LUT_WATER_STEP,
                    bone: j as f64 * LUT_BONE_STEP,
                    ..Paths::default()
                });
                lut[i * LUT_BONE_N + j] = (-t.ln()) as f32;
            }
        }
        p.lut = lut;
        p.pre = (0..PRE_N)
            .map(|i| {
                -p.exact_transmission(&Paths {
                    water: i as f64 * PRE_STEP,
                    ..Paths::default()
                })
                .ln()
            })
            .collect();
        let a = p.pre[(140.0 / PRE_STEP) as usize];
        let b = p.pre[(160.0 / PRE_STEP) as usize];
        p.mu_ref = (b - a) / 20.0;
        Ok(p)
    }

    pub fn shared() -> Result<&'static Physics> {
        static CELL: OnceLock<std::result::Result<Physics, String>> = OnceLock::new();
        CELL.get_or_init(|| Physics::new().map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|e| SimError::Xcom(e.clone()))
    }

    pub fn exact_transmission(&self, p: &Paths) -> f64 {
        let mut t = 0.0;
        for e in 0..self.spectrum.weights.len() {
            let a = self.mu_water[e] * p.water
                + self.mu_bone[e] * p.bone
                + self.mu_ptir[e] * p.ptir
                + self.mu_pu[e] * p.pu;
            t += self.spectrum.weights[e] * (-a).exp();
        }
        t
    }

    pub fn transmission(&self, p: &Paths) -> f64 {
        if p.ptir > 0.0 || p.pu > 0.0 {
            return self.exact_transmission(p);
        }
        let x = p.water / LUT_WATER_STEP;
        let y = p.bone / LUT_BONE_STEP;
        if x >= (LUT_WATER_N - 1) as f64 || y >= (LUT_BONE_N - 1) as f64 {
            return self.exact_transmission(p);
        }
        let (i, j) = (x as usize, y as usize);
        let (fx, fy) = (x - i as f64, y - j as f64);
        let at = |a: usize, b: usize| f64::from(self.lut[a * LUT_BONE_N + b]);
        let v = (1.0 - fx) * ((1.0 - fy) * at(i, j) + fy * at(i, j + 1))
            + fx * ((1.0 - fy) * at(i + 1, j) + fy * at(i + 1, j + 1));
        (-v).exp()
    }

    /// Water beam-hardening correction: the measured log attenuation becomes `mu_ref · L`,
    /// `L` the water thickness with that polychromatic attenuation.
    pub fn water_precorrect(&self, p: f64) -> f64 {
        if p.is_nan() || p <= 0.0 {
            return 0.0;
        }
        let last = self.pre.len() - 1;
        if p >= self.pre[last] {
            let slope = (self.pre[last] - self.pre[last - 1]) / PRE_STEP;
            let l = last as f64 * PRE_STEP + (p - self.pre[last]) / slope;
            return self.mu_ref * l;
        }
        let k = self.pre.partition_point(|&v| v <= p).max(1);
        let (a, b) = (self.pre[k - 1], self.pre[k]);
        let l = ((k - 1) as f64 + (p - a) / (b - a)) * PRE_STEP;
        self.mu_ref * l
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn table_has_every_element_at_one_kev_steps() {
        let x = XcomTable::embedded().unwrap();
        assert_eq!(x.energies_kev.len(), N_ENERGIES);
        for m in Material::ALL {
            let mu = x.material_mass_attenuation(m).unwrap();
            assert!(mu.iter().all(|v| *v > 0.0), "{m:?}");
        }
        let pt = x.mass_attenuation("Pt").unwrap();
        assert!(pt[79 - 10] > 3.0 * pt[78 - 10], "Pt K edge at 78.4 keV");
        let w = x.material_mass_attenuation(Material::Water).unwrap();
        assert!((w[60 - 10] - 0.2059).abs() < 0.001);
    }

    #[test]
    fn spectrum_is_normalised_and_hardened() {
        let x = XcomTable::embedded().unwrap();
        let s = Spectrum::kramers(
            KVP,
            INHERENT_AL_MM + ADDED_AL_MM,
            Detection::EnergyIntegrating,
            &x,
        )
        .unwrap();
        assert!((s.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(*s.weights.last().unwrap(), 0.0);
        let m = s.mean_energy();
        let c = Spectrum::kramers(KVP, INHERENT_AL_MM, Detection::PhotonCounting, &x)
            .unwrap()
            .mean_energy();
        assert!(m > c, "energy weighting and filtration harden the beam");
        assert!((60.0..80.0).contains(&m), "mean energy {m}");
    }

    #[test]
    fn lut_matches_exact_and_precorrection_linearises_water() {
        let p = Physics::shared().unwrap();
        let path = Paths {
            water: 123.4,
            bone: 7.3,
            ..Paths::default()
        };
        let (a, b) = (p.transmission(&path), p.exact_transmission(&path));
        assert!(((a - b) / b).abs() < 1e-3);
        for l in [10.0, 100.0, 180.0, 300.0] {
            let meas = -p
                .exact_transmission(&Paths {
                    water: l,
                    ..Paths::default()
                })
                .ln();
            assert!((p.water_precorrect(meas) - p.mu_ref * l).abs() < 1e-3 * p.mu_ref * l);
        }
        assert!((0.015..0.025).contains(&p.mu_ref), "mu_ref {}", p.mu_ref);
    }
}

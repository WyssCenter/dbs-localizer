// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::path::{Path, PathBuf};

use fastwarp_reg::dense_field::{invert_field, InversionOptions};
use fastwarp_reg::field_ops::VectorField;
use fastwarp_reg::transform::{
    write_transform_file, AffineTransform, DisplacementField, TransformChain, TransformElem,
};
use fastwarp_reg::{Grid, Volume};
use rayon::prelude::*;

use crate::error::{VizError, VizResult};
use crate::refine_volume::RefineVolume;
use crate::scene_manifest::AtlasLeadSetV1;
use crate::warp_refine_app::{
    CorrectionEdit, ImageChoice, RecordEdit, RefineFrame, WarpRefineParams, WarpRefineRequest,
};

pub const BUMP_CENTRE_RAS: [f64; 3] = [-12.0, -13.0, -8.0];
pub const BUMP_RAS: [f64; 3] = [3.0, 0.0, 2.0];
pub const BUMP_RADIUS_MM: f64 = 8.0;
pub const CORRECTION_RADIUS_MM: f64 = 10.0;

pub struct FixtureOptions {
    pub template: Option<PathBuf>,
    pub template_t2: Option<PathBuf>,
    pub atlas_dir: Option<PathBuf>,
}

pub struct Fixture {
    pub dir: PathBuf,
    pub request: WarpRefineRequest,
    pub request_path: PathBuf,
    pub forward: TransformChain,
    pub inverse: TransformChain,
    pub template_grid: Grid,
}

fn flip(p: [f64; 3]) -> [f64; 3] {
    [-p[0], -p[1], p[2]]
}

fn err(what: &str, e: impl std::fmt::Display) -> VizError {
    VizError::NiftiLoad(format!("fixture {what}: {e}"))
}

fn brain(p_ras: [f64; 3]) -> f32 {
    let q = [
        p_ras[0] / 70.0,
        (p_ras[1] + 15.0) / 85.0,
        (p_ras[2] - 5.0) / 62.0,
    ];
    let r2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
    if r2 > 1.0 {
        return 0.0;
    }
    let texture =
        40.0 * (p_ras[0] / 7.0).sin() * (p_ras[1] / 9.0).cos() + 30.0 * (p_ras[2] / 6.0).cos();
    let mut v = 120.0 + texture;
    for c in [[-12.0, -13.0, -8.0], [12.0, -13.0, -8.0]] {
        let d2 = (p_ras[0] - c[0]).powi(2) + (p_ras[1] - c[1]).powi(2) + (p_ras[2] - c[2]).powi(2);
        if d2 < 36.0 {
            v = 40.0;
        }
    }
    v as f32
}

pub fn bump_lps(q: [f64; 3]) -> [f64; 3] {
    let c = flip(BUMP_CENTRE_RAS);
    let b = flip(BUMP_RAS);
    let d2 = (0..3).map(|a| (q[a] - c[a]).powi(2)).sum::<f64>();
    let g = (-d2 / (BUMP_RADIUS_MM * BUMP_RADIUS_MM)).exp();
    [b[0] * g, b[1] * g, b[2] * g]
}

fn synthetic_template(path: &Path) -> VizResult<Grid> {
    let grid = Grid::new(
        [48, 56, 48],
        [2.0; 3],
        [-47.0, -47.0, -40.0],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    .map_err(|e| err("grid", e))?;
    let data = (0..grid.num_voxels())
        .map(|i| {
            let [a, b, c] = grid.ijk(i);
            brain(flip(grid.index_to_point([a as f64, b as f64, c as f64])))
        })
        .collect();
    Volume::from_vec(grid, data)
        .map_err(|e| err("template", e))?
        .save_nifti(path)
        .map_err(|e| err("template", e))?;
    Ok(grid)
}

fn sphere_mask(grid: &Grid, centre_ras: [f64; 3], radius: f64, path: &Path) -> VizResult<()> {
    let data = (0..grid.num_voxels())
        .map(|i| {
            let [a, b, c] = grid.ijk(i);
            let p = flip(grid.index_to_point([a as f64, b as f64, c as f64]));
            let d2 = (0..3).map(|k| (p[k] - centre_ras[k]).powi(2)).sum::<f64>();
            if d2 <= radius * radius {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| err("atlas", e))?;
    }
    Volume::from_vec(*grid, data)
        .map_err(|e| err("atlas", e))?
        .save_nifti(path)
        .map_err(|e| err("atlas", e))
}

pub fn write_fixture(dir: &Path, opts: &FixtureOptions) -> VizResult<Fixture> {
    std::fs::create_dir_all(dir).map_err(|e| err("folder", e))?;
    let (template_path, grid) = match &opts.template {
        Some(t) => (
            t.clone(),
            fastwarp_reg::nifti_io::read_grid(t).map_err(|e| err("template", e))?,
        ),
        None => {
            let p = dir.join("template_t1.nii.gz");
            let g = synthetic_template(&p)?;
            (p, g)
        }
    };
    let warp = DisplacementField::from_fn(grid, |p| {
        [
            2.0 * (p[1] / 15.0).sin(),
            1.5 * (p[0] / 12.0).cos(),
            1.8 * ((p[0] + p[2]) / 18.0).sin(),
        ]
    });
    let (s, c) = 3f64.to_radians().sin_cos();
    let affine = AffineTransform::new(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
        [2.0, -3.0, 4.0],
        [0.0; 3],
    );
    let inverse_affine = affine.inverse().map_err(|e| err("affine", e))?;
    let (inverse_warp, _) = invert_field(
        &VectorField::from_displacement_field(&warp),
        None,
        &InversionOptions::default(),
    )
    .map_err(|e| err("inverse field", e))?;
    let inverse_warp = inverse_warp
        .to_displacement_field()
        .map_err(|e| err("inverse field", e))?;
    let forward = TransformChain::from_queue(vec![
        TransformElem::Affine(affine),
        TransformElem::DisplacementField(warp),
    ]);
    let inverse = TransformChain::from_queue(vec![
        TransformElem::DisplacementField(inverse_warp),
        TransformElem::Affine(inverse_affine),
    ]);
    let forward_path = dir.join("forward.h5");
    let inverse_path = dir.join("inverse.h5");
    write_transform_file(&forward_path, &forward).map_err(|e| err("forward", e))?;
    write_transform_file(&inverse_path, &inverse).map_err(|e| err("inverse", e))?;
    let pad = 8usize;
    let size = grid.size().map(|n| n + 2 * pad);
    let sp = grid.spacing();
    let o = grid.origin();
    let native_grid = Grid::new(
        size,
        sp,
        [
            o[0] + 2.0 - pad as f64 * sp[0],
            o[1] - 3.0 - pad as f64 * sp[1],
            o[2] + 4.0 - pad as f64 * sp[2],
        ],
        grid.direction(),
    )
    .map_err(|e| err("native grid", e))?;
    let template_vol = RefineVolume::load(&template_path)?;
    let native: Vec<f32> = (0..native_grid.num_voxels())
        .into_par_iter()
        .map(|i| {
            let [a, b, c] = native_grid.ijk(i);
            let x = native_grid.index_to_point([a as f64, b as f64, c as f64]);
            let q = inverse.apply(x);
            let bq = bump_lps(q);
            let q = [q[0] + bq[0], q[1] + bq[1], q[2] + bq[2]];
            let v = template_vol.sample_trilinear(template_vol.world_to_voxel_f(flip(q)));
            if v.is_finite() {
                v
            } else {
                0.0
            }
        })
        .collect();
    let native_path = dir.join("sub-synthetic_T1w.nii.gz");
    Volume::from_vec(native_grid, native)
        .map_err(|e| err("subject image", e))?
        .save_nifti(&native_path)
        .map_err(|e| err("subject image", e))?;
    let atlas_dir = match &opts.atlas_dir {
        Some(d) => d.clone(),
        None => {
            let d = dir.join("atlas").join("Synthetic nuclei");
            sphere_mask(
                &grid,
                [12.0, -13.0, -8.0],
                6.0,
                &d.join("rh").join("STN.nii.gz"),
            )?;
            sphere_mask(
                &grid,
                [-12.0, -13.0, -8.0],
                6.0,
                &d.join("lh").join("STN.nii.gz"),
            )?;
            d
        }
    };
    let atlas_name = atlas_dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "Atlas".into());
    let target = BUMP_CENTRE_RAS;
    let source = [
        target[0] - BUMP_RAS[0],
        target[1] - BUMP_RAS[1],
        target[2] - BUMP_RAS[2],
    ];
    let mut template_images = vec![ImageChoice {
        key: "T1w".into(),
        label: "Template T1w".into(),
        path: template_path.clone(),
    }];
    if let Some(t2) = &opts.template_t2 {
        template_images.push(ImageChoice {
            key: "T2w".into(),
            label: "Template T2w".into(),
            path: t2.clone(),
        });
    }
    let request = WarpRefineRequest {
        subj_id: "synthetic".into(),
        dataset_root: None,
        output_dir: None,
        space: "MNI152NLin2009bAsym".into(),
        frame: RefineFrame::Template,
        forward_xfm: forward_path,
        inverse_xfm: inverse_path,
        template_nii: template_path,
        anchor_nii: Some(native_path.clone()),
        record: Some(RecordEdit {
            frame: RefineFrame::Template,
            stiffness: 0.1,
            field_spacing_mm: 2.0,
            corrections: vec![CorrectionEdit {
                name: "point_1".into(),
                kind: "point".into(),
                radius_mm: CORRECTION_RADIUS_MM,
                include: true,
                source: vec![source],
                target: vec![target],
                snap: None,
            }],
        }),
        subject_images: vec![ImageChoice {
            key: "T1w".into(),
            label: "T1w (pre-op)".into(),
            path: native_path,
        }],
        template_images,
        atlas_sets: vec![AtlasLeadSetV1 {
            name: atlas_name,
            dir: atlas_dir,
            id: None,
            layout: None,
            default_on_substrings: None,
            index: None,
        }],
        atlas_set: None,
        params: WarpRefineParams::default(),
    };
    let request_path = dir.join("request.json");
    let text = serde_json::to_string_pretty(&request).map_err(|e| err("request", e))?;
    std::fs::write(&request_path, text).map_err(|e| err("request", e))?;
    Ok(Fixture {
        dir: dir.to_path_buf(),
        request,
        request_path,
        forward,
        inverse,
        template_grid: grid,
    })
}

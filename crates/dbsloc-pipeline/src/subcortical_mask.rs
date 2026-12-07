// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

//! The subcortical template masks of the normalization refine `ants_scrf` (`specs/04` §5.2a)
//! and of brain-shift correction (`specs/18` §3.3a): Lead-DBS's masks when a Lead-DBS folder is
//! set and holds both, otherwise the program's own.

use std::path::{Path, PathBuf};

use fastwarp_reg::{Grid, MaskVolume, Volume};

/// The template space the masks are defined in.
pub const MASK_SPACE: &str = "MNI152NLin2009bAsym";
/// Lead-DBS's coarse mask (file stem).
pub const LEADDBS_COARSE_STEM: &str = "secondstepmask";
/// Lead-DBS's fine mask (file stem).
pub const LEADDBS_FINE_STEM: &str = "thirdstepmask";
/// The program's coarse mask under the resources folder.
pub const OWN_COARSE_FILE: &str = "coarse_mask.nii.gz";
/// The program's fine mask under the resources folder.
pub const OWN_FINE_FILE: &str = "fine_mask.nii.gz";

/// Where the masks come from (method log key `mask_source`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskSource {
    LeadDbs,
    Dbsloc,
}

impl MaskSource {
    pub fn as_str(self) -> &'static str {
        match self {
            MaskSource::LeadDbs => "leaddbs",
            MaskSource::Dbsloc => "dbsloc",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        [MaskSource::LeadDbs, MaskSource::Dbsloc]
            .into_iter()
            .find(|s| s.as_str() == value)
    }
}

/// The resolved coarse and fine masks. The program's own files are named even when they do not
/// exist; the caller checks the one it reads ([`require`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubcorticalMasks {
    pub coarse: PathBuf,
    pub fine: PathBuf,
    pub source: MaskSource,
    /// The template space the masks are defined in: the space asked for when a Lead-DBS folder
    /// holds masks of that space, otherwise [`MASK_SPACE`].
    pub space: String,
    /// The note for a Lead-DBS folder that is set but lacks the masks.
    pub note: Option<String>,
}

/// The folder of the program's own masks below the folder that holds `resources/`.
pub fn own_mask_dir(resources_root: Option<&Path>) -> PathBuf {
    let rel = Path::new("resources")
        .join("templates")
        .join("space")
        .join(MASK_SPACE)
        .join("subcortical");
    match resources_root {
        Some(root) => root.join(rel),
        None => rel,
    }
}

fn mask_file(dir: &Path, stem: &str) -> Option<PathBuf> {
    [".nii", ".nii.gz"]
        .iter()
        .map(|ext| dir.join(format!("{stem}{ext}")))
        .find(|p| p.is_file())
}

/// The folders where a Lead-DBS installation keeps the masks of `space`, for the folder `dir`
/// that names the installation or the atlas folder of one of its spaces (`specs/17`).
fn leaddbs_mask_dirs(dir: &Path, space: &str) -> Vec<PathBuf> {
    let mut dirs = vec![dir
        .join("templates")
        .join("space")
        .join(space)
        .join("subcortical")];
    if let Some(spaces) = dir.parent().and_then(Path::parent) {
        dirs.push(spaces.join(space).join("subcortical"));
    }
    dirs
}

/// Resolves the masks for the template space `space` (`specs/18` §3.3a, `specs/04` §5.2a):
/// Lead-DBS's masks of `space` when `leaddbs_dir` is set and holds both files for it, else
/// Lead-DBS's masks of [`MASK_SPACE`], otherwise the program's own under `resources_root`
/// (in [`MASK_SPACE`]).
pub fn resolve(
    leaddbs_dir: Option<&Path>,
    resources_root: Option<&Path>,
    space: &str,
) -> SubcorticalMasks {
    let own = own_mask_dir(resources_root);
    let mut note = None;
    if let Some(dir) = leaddbs_dir {
        let dir = crate::paths::expand_user(dir);
        let mut spaces = vec![space];
        if space != MASK_SPACE {
            spaces.push(MASK_SPACE);
        }
        for sp in spaces {
            for candidate in leaddbs_mask_dirs(&dir, sp) {
                if let (Some(coarse), Some(fine)) = (
                    mask_file(&candidate, LEADDBS_COARSE_STEM),
                    mask_file(&candidate, LEADDBS_FINE_STEM),
                ) {
                    return SubcorticalMasks {
                        coarse,
                        fine,
                        source: MaskSource::LeadDbs,
                        space: sp.to_owned(),
                        note: None,
                    };
                }
            }
        }
        note = Some(format!(
            "Lead-DBS subcortical masks not found in {}; using the program's own masks",
            dir.display()
        ));
    }
    SubcorticalMasks {
        coarse: own.join(OWN_COARSE_FILE),
        fine: own.join(OWN_FINE_FILE),
        source: MaskSource::Dbsloc,
        space: MASK_SPACE.to_owned(),
        note,
    }
}

#[cfg(test)]
thread_local! {
    static RESOURCES_ROOT: std::cell::RefCell<Option<PathBuf>> =
        const { std::cell::RefCell::new(None) };
}

/// Makes [`resolve_installed`] on this test thread look for the program's own masks below
/// `root` instead of the installed resources folder, until the guard is dropped.
#[cfg(test)]
pub(crate) fn test_resources_root(root: PathBuf) -> TestResourcesRoot {
    TestResourcesRoot(RESOURCES_ROOT.with(|r| r.replace(Some(root))))
}

#[cfg(test)]
pub(crate) struct TestResourcesRoot(Option<PathBuf>);

#[cfg(test)]
impl Drop for TestResourcesRoot {
    fn drop(&mut self) {
        let previous = self.0.take();
        RESOURCES_ROOT.with(|r| *r.borrow_mut() = previous);
    }
}

fn installed_resources_root() -> Option<PathBuf> {
    #[cfg(test)]
    if let Some(root) = RESOURCES_ROOT.with(|r| r.borrow().clone()) {
        return Some(root);
    }
    crate::bundled_bin::find_resources_root()
}

/// [`resolve`] with the resources folder the program finds (`bundled_bin::find_resources_root`).
pub fn resolve_installed(leaddbs_dir: Option<&Path>, space: &str) -> SubcorticalMasks {
    resolve(leaddbs_dir, installed_resources_root().as_deref(), space)
}

/// Whether the physical box of `mask` (its grid, cropped to the voxels inside by [`load_mask`])
/// overlaps the physical box of `grid`; both boxes reach half a voxel past the outer centres.
pub fn overlaps(mask: &MaskVolume, grid: &Grid) -> bool {
    let (a_lo, a_hi) = physical_box(mask.grid());
    let (b_lo, b_hi) = physical_box(grid);
    (0..3).all(|i| a_lo[i] <= b_hi[i] && b_lo[i] <= a_hi[i])
}

fn physical_box(grid: &Grid) -> ([f64; 3], [f64; 3]) {
    let size = grid.size();
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for corner in 0..8 {
        let index = [0, 1, 2].map(|a| {
            if corner & (1 << a) == 0 {
                -0.5
            } else {
                size[a] as f64 - 0.5
            }
        });
        let p = grid.index_to_point(index);
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    (lo, hi)
}

/// `Ok` when `path` exists, else the missing-mask message of `specs/18` §11 after `stage: `.
pub fn require(path: &Path, stage: &str) -> Result<(), String> {
    if path.is_file() {
        Ok(())
    } else {
        Err(format!(
            "{stage}: E_SCRF_mask: missing template mask {}; reinstall the program or set a \
             Lead-DBS folder (specs/17)",
            path.display()
        ))
    }
}

/// Reads a mask image as a registration mask, cropped to the bounding box of its non-zero voxels.
/// The crop keeps the inside test of every physical point unchanged (the voxels it removes are
/// zero and the grid is shifted by whole voxels) and keeps a 0.5 mm template mask small in memory.
pub fn load_mask(path: &Path) -> Result<MaskVolume, String> {
    let vol = Volume::<f32>::load_nifti(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let grid = *vol.grid();
    let [nx, ny, _] = grid.size();
    let mut lo = [usize::MAX; 3];
    let mut hi = [0usize; 3];
    for (i, v) in vol.data().iter().enumerate() {
        if *v != 0.0 {
            let ijk = grid.ijk(i);
            for a in 0..3 {
                lo[a] = lo[a].min(ijk[a]);
                hi[a] = hi[a].max(ijk[a]);
            }
        }
    }
    if lo[0] == usize::MAX {
        return Err(format!(
            "{}: the mask has no voxel inside (every voxel is zero)",
            path.display()
        ));
    }
    let size = [hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1];
    let origin = grid.index_to_point([lo[0] as f64, lo[1] as f64, lo[2] as f64]);
    let cropped = Grid::new(size, grid.spacing(), origin, grid.direction())
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let mut data = Vec::with_capacity(size[0] * size[1] * size[2]);
    let src = vol.data();
    for k in lo[2]..=hi[2] {
        for j in lo[1]..=hi[1] {
            let row = nx * (j + ny * k);
            data.extend(src[row + lo[0]..=row + hi[0]].iter().map(|v| f64::from(*v)));
        }
    }
    MaskVolume::new(cropped, data).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use fastwarp_reg::linalg::IDENTITY3;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("dbsloc_scmask_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn touch(p: &Path) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, b"x").unwrap();
    }

    fn leaddbs_root(root: &Path, files: &[&str]) -> PathBuf {
        let sub = root
            .join("templates")
            .join("space")
            .join(MASK_SPACE)
            .join("subcortical");
        for f in files {
            touch(&sub.join(f));
        }
        std::fs::create_dir_all(sub.parent().unwrap().join("atlases")).unwrap();
        sub
    }

    #[test]
    fn a_leaddbs_folder_with_both_masks_wins_also_when_its_atlas_folder_is_named() {
        let root = scratch("both");
        let sub = leaddbs_root(&root, &["secondstepmask.nii", "thirdstepmask.nii"]);
        let res = root.join("app");
        for dir in [root.clone(), sub.parent().unwrap().join("atlases")] {
            let m = resolve(Some(&dir), Some(&res), MASK_SPACE);
            assert_eq!(m.source, MaskSource::LeadDbs);
            assert_eq!(m.coarse, sub.join("secondstepmask.nii"));
            assert_eq!(m.fine, sub.join("thirdstepmask.nii"));
            assert_eq!(m.note, None);
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_leaddbs_folder_without_both_masks_falls_back_to_ours_with_a_note() {
        let root = scratch("partial");
        leaddbs_root(&root, &["secondstepmask.nii"]);
        let res = root.join("app");
        let m = resolve(Some(&root), Some(&res), MASK_SPACE);
        assert_eq!(m.source, MaskSource::Dbsloc);
        assert_eq!(m.coarse, own_mask_dir(Some(&res)).join(OWN_COARSE_FILE));
        assert_eq!(m.fine, own_mask_dir(Some(&res)).join(OWN_FINE_FILE));
        let note = m.note.unwrap();
        assert!(
            note.starts_with("Lead-DBS subcortical masks not found in ")
                && note.ends_with("; using the program's own masks"),
            "{note}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn without_a_leaddbs_folder_our_masks_are_used_silently_and_gz_masks_count() {
        let root = scratch("none");
        let res = root.join("app");
        let m = resolve(None, Some(&res), MASK_SPACE);
        assert_eq!(m.source, MaskSource::Dbsloc);
        assert_eq!(m.note, None);
        assert!(m.coarse.ends_with(
            "resources/templates/space/MNI152NLin2009bAsym/subcortical/coarse_mask.nii.gz"
        ));
        let e = require(&m.coarse, "normalize").unwrap_err();
        assert!(
            e.starts_with("normalize: E_SCRF_mask: missing template mask ")
                && e.ends_with("; reinstall the program or set a Lead-DBS folder (specs/17)"),
            "{e}"
        );
        touch(&m.coarse);
        require(&m.coarse, "normalize").unwrap();
        let sub = leaddbs_root(
            &root.join("lead"),
            &["secondstepmask.nii.gz", "thirdstepmask.nii.gz"],
        );
        let m = resolve(Some(&root.join("lead")), Some(&res), MASK_SPACE);
        assert_eq!(m.source, MaskSource::LeadDbs);
        assert_eq!(m.coarse, sub.join("secondstepmask.nii.gz"));
        assert_eq!(MaskSource::LeadDbs.as_str(), "leaddbs");
        assert_eq!(MaskSource::Dbsloc.as_str(), "dbsloc");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_cropped_mask_has_the_same_inside_test_as_the_whole_image() {
        let root = scratch("crop");
        let grid = Grid::new([9, 8, 7], [0.5, 0.5, 0.5], [-2.0, 1.0, 3.0], IDENTITY3).unwrap();
        let mut data = vec![0.0f32; grid.num_voxels()];
        for (i, v) in data.iter_mut().enumerate() {
            let [x, y, z] = grid.ijk(i);
            if (2..=5).contains(&x)
                && (3..=4).contains(&y)
                && (1..=5).contains(&z)
                && (x + z) % 3 != 0
            {
                *v = 1.0;
            }
        }
        let path = root.join("mask.nii.gz");
        Volume::from_vec(grid, data.clone())
            .unwrap()
            .save_nifti(&path)
            .unwrap();
        let whole = MaskVolume::new(grid, data.iter().map(|v| f64::from(*v)).collect()).unwrap();
        let cropped = load_mask(&path).unwrap();
        assert_eq!(cropped.grid().size(), [4, 2, 5]);
        for x in -10..20 {
            for y in -4..16 {
                for z in -2..16 {
                    let p =
                        grid.index_to_point([x as f64 * 0.37, y as f64 * 0.61, z as f64 * 0.43]);
                    assert_eq!(whole.is_inside(p), cropped.is_inside(p), "{p:?}");
                }
            }
        }
        let empty = root.join("empty.nii.gz");
        Volume::from_vec(grid, vec![0.0f32; grid.num_voxels()])
            .unwrap()
            .save_nifti(&empty)
            .unwrap();
        assert!(load_mask(&empty).unwrap_err().contains("no voxel inside"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_masks_of_the_asked_space_win_over_the_reference_space_and_ours() {
        let root = scratch("perspace");
        let own = leaddbs_root(&root, &["secondstepmask.nii", "thirdstepmask.nii"]);
        let other = root
            .join("templates")
            .join("space")
            .join("MNI152NLin6Asym")
            .join("subcortical");
        for f in ["secondstepmask.nii", "thirdstepmask.nii"] {
            touch(&other.join(f));
        }
        let res = root.join("app");
        let atlases = other.parent().unwrap().join("atlases");
        std::fs::create_dir_all(&atlases).unwrap();
        for dir in [root.clone(), atlases, own.parent().unwrap().join("atlases")] {
            let m = resolve(Some(&dir), Some(&res), "MNI152NLin6Asym");
            assert_eq!(m.source, MaskSource::LeadDbs);
            assert_eq!(m.space, "MNI152NLin6Asym");
            assert_eq!(m.coarse, other.join("secondstepmask.nii"));
            let m = resolve(Some(&dir), Some(&res), "MNI305");
            assert_eq!(m.space, MASK_SPACE);
            assert_eq!(m.coarse, own.join("secondstepmask.nii"));
            let m = resolve(Some(&dir), Some(&res), MASK_SPACE);
            assert_eq!(m.coarse, own.join("secondstepmask.nii"));
        }
        let m = resolve(None, Some(&res), "MNI152NLin6Asym");
        assert_eq!(
            (m.source, m.space.as_str()),
            (MaskSource::Dbsloc, MASK_SPACE)
        );
        {
            let _root = test_resources_root(res.clone());
            assert_eq!(
                resolve_installed(None, MASK_SPACE).coarse,
                own_mask_dir(Some(&res)).join(OWN_COARSE_FILE)
            );
            {
                let _inner = test_resources_root(root.join("inner"));
                assert_eq!(
                    RESOURCES_ROOT.with(|r| r.borrow().clone()),
                    Some(root.join("inner"))
                );
            }
            assert_eq!(
                RESOURCES_ROOT.with(|r| r.borrow().clone()),
                Some(res.clone())
            );
        }
        assert_eq!(RESOURCES_ROOT.with(|r| r.borrow().clone()), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_mask_overlaps_a_grid_when_their_physical_boxes_meet() {
        let grid = Grid::new([10, 10, 10], [1.0; 3], [0.0; 3], IDENTITY3).unwrap();
        let mask_at = |origin: [f64; 3]| {
            let g = Grid::new([2, 2, 2], [1.0; 3], origin, IDENTITY3).unwrap();
            MaskVolume::new(g, vec![1.0; 8]).unwrap()
        };
        assert!(overlaps(&mask_at([4.0, 4.0, 4.0]), &grid));
        assert!(overlaps(&mask_at([10.0, 4.0, 4.0]), &grid));
        assert!(!overlaps(&mask_at([11.0, 4.0, 4.0]), &grid));
        assert!(!overlaps(&mask_at([4.0, -40.0, 4.0]), &grid));
    }

    #[test]
    fn the_shipped_masks_resolve_without_a_leaddbs_folder_and_cover_the_deep_structures() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let m = resolve(None, Some(&root), MASK_SPACE);
        assert_eq!(m.source, MaskSource::Dbsloc);
        let stn_lps = [12.0, 13.0, -6.0];
        for (path, lo_ml, hi_ml) in [(&m.coarse, 250.0, 400.0), (&m.fine, 35.0, 75.0)] {
            require(path, "brainshift").unwrap();
            let mask = load_mask(path).unwrap();
            assert_eq!(mask.grid().spacing(), [0.5; 3]);
            let inside = mask.data().iter().filter(|v| **v != 0.0).count();
            let ml = inside as f64 * 0.125 / 1000.0;
            assert!(ml > lo_ml && ml < hi_ml, "{}: {ml} ml", path.display());
            for x in [stn_lps[0], -stn_lps[0]] {
                let idx = mask.grid().point_to_index([x, stn_lps[1], stn_lps[2]]);
                let [nx, ny, nz] = mask.grid().size();
                for (v, n) in idx.iter().zip([nx, ny, nz]) {
                    assert!(
                        *v > -0.5 && *v < n as f64 - 0.5,
                        "{idx:?} outside {nx}x{ny}x{nz}"
                    );
                }
                let ijk = idx.map(|v| v.round() as usize);
                let value = mask.data()[ijk[0] + nx * (ijk[1] + ny * ijk[2])];
                assert_eq!(value, 1.0, "{}: no STN at x = {x}", path.display());
            }
        }
    }
}

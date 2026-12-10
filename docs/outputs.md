# Outputs and file layout

## Results of a subject

For each subject, results go to `derivatives/leaddbs/sub-<id>/` in the dataset (or to the *Output
directory* you chose; command line: `--output-dir`). The layout follows Lead-DBS and BIDS
conventions.

| Folder | Contents |
| --- | --- |
| `preprocessing/anat/` | the bias-corrected anchor scan (`…_desc-preproc_T1w.nii.gz`) |
| `coregistration/anat/` | post-operative scans aligned to the anchor (`…_space-anchorNative_desc-preproc_CT.nii.gz`) |
| `coregistration/transformations/` | the transforms between post-op scan and anchor |
| `normalization/anat/` | scans warped to the template (`…_space-MNI152NLin2009bAsym_desc-preproc_…nii.gz`) |
| `normalization/transformations/` | the warps between subject and template space (`…_from-anchorNative_to-MNI152NLin2009bAsym_mode-image_xfm.h5` and the reverse) |
| `normalization/transformations/` (`…_desc-automatic_…`) | while a refinement of the normalization is applied: the automatic warps, kept so that `dbsloc norm refine --revert` can restore them; the plain names then hold the refined warps |
| `warpdrive/` | `sub-<id>_desc-refinement.json`, the refinement record of Refine normalization: the corrections (landmark pairs in template millimetres, radius, kind), the stiffness, the state (`applied`, `reverted`, `reapply_failed`) and, while applied, the solver, Jacobian and inverse-residual report with timings; `imported_from` after an import of a Lead-DBS session, `exported` after `dbsloc norm export-leaddbs`. The normalization method log adds a `refinement` block. After an export with a refinement applied also `source.json`, `target.json` (the landmarks as 3D Slicer markups) and `info.json`, as Lead-DBS's *WarpDrive* writes them |
| `normalization/transformations/` (`…_desc-ants.nii.gz`) | after `dbsloc norm export-leaddbs`: the normalization as Lead-DBS's dense warp pair (displacement fields on the template grid and on the anchor grid); the normalization log's `method` is then `ANTs (Avants 2008)`, with this program's method in `dbsloc_method`; `normalization/log/sub-<id>_desc-leaddbsexport.json` holds the checksums of the exported pair and scans, so that a later export replaces only files it wrote |
| `coregistration/anat/` (`…_ses-preop_space-anchorNative_desc-preproc_acq-<acq>_<suffix>.nii`) | after `dbsloc norm export-leaddbs`: uncompressed copies of the anchor scan and the coregistered pre-op T2w under the names Lead-DBS hands its *WarpDrive* |
| `brainshift/anat/` | with the brain-shift correction on: the box images (anchor, post-op image before and after the correction) and the subcortical masks used |
| `brainshift/transformations/` | the brain-shift transform with Lead-DBS's names: `…_from-anchorNative_to-anchorNativeBSC_desc-instore.mat` (ITK), `…_desc-converted.mat` (4 × 4 matrix) and `…_desc-scrf.mat`, which exists only while the correction is switched on |
| `coregistration/anat/`, `normalization/anat/` (`…_rec-brainshift_…`) | post-op scans with the brain-shift correction applied |
| `coregistration/checkreg/`, `normalization/checkreg/`, `brainshift/checkreg/` | the review images (PNG) |
| `coregistration/log/`, `normalization/log/`, `brainshift/log/` | how each registration was done, and its review decision; `reg_dropped` lists registration stages the graphics-card engine dropped because their similarity measure had no usable sample (as ANTs drops them). The brain-shift log `…_desc-brainshiftmethod.json` also holds the computed shift (`shift_mm`), the mask set (`mask_source`, `mask_files`, `mask_sha256`), the checks (`ct_check`, `coarse_limits`, `fine_guard`), the mask whose result is applied (`applied_mask`) and any `overrides` |
| `reconstruction/` | the reconstruction: `sub-<id>_desc-reconstruction.json` and the Lead-DBS compatible `sub-<id>_desc-reconstruction.mat` |
| `reconstruction/` (`meta.orientation`) | per lead in the reconstruction JSON: `status` (`resolved`, `ambiguous`, `low_signal`, `manual`, `not_directed`, `unsupported_model`, `failed`), `method`, `roll_deg`, and from `roll_fusion_v1` / `roll_fusion_v2` also `interval95_deg` / `interval68_deg`, `candidates_deg` with `candidate_mass`, `signal`, `axial_shift_mm`, `flags`, and for `low_signal` the unapplied `best_guess_deg` |
| `reconstruction/log/` | `sub-<id>_desc-orientationmethod.json`, written by the orientation methods `roll_fusion_v1` and `roll_fusion_v2`: per lead the scan calibration, the slices used, the roll likelihood on a 1° grid, the candidates and the flags (`roll_fusion_v2` adds the axis offset, the tilt correction of the segment cue and the interval widening, and for Boston Scientific and Abbott leads the weight of each orientation-marker width, `marker_arc`, and the marker's own signal, `window_marker`) |
| `reconstruction/viz/` | the 3D scene (`scene_manifest.json`) |
| `stimulations/` | stimulation settings and VTA results, one folder per label ([Stimulation](guide/stimulation.md#results)) |
| `clinical/reports/` | imported session reports |
| `log/` | the methods text `sub-<id>_desc-methods.txt`: one dated paragraph, with references, for each step that ran and each saved manual correction. New paragraphs are added at the end and nothing is overwritten, so you can copy the text into the methods section of a paper (`dbsloc methods my-study 01 --last` prints the latest paragraph of each step) |
| `locks/` | the approval state of each step |
| `prefs/` | settings shared with Lead-DBS, such as the electrode model |

The reconstruction JSON holds, for each lead, the head, tail and contact positions in the
subject's own space (`native`), corrected for brain shift (`scrf`, only while the correction is on; `meta.normalization_refinement` names the refinement of the normalization the template positions were made with)
and in template space, the electrode model, and a record of how it
was made: software version, settings, and any manual corrections. The `.mat` file contains the
same reconstruction in the structure Lead-DBS uses.

Group analyses are stored in `derivatives/leadgroup/<group>/`.

The scans themselves stay in `rawdata/sub-<id>/`; the import can keep a copy of the source DICOM
files in `sourcedata/sub-<id>/DICOM/` ([Importing scans](guide/import.md)).

The derivative names are specified in [`specs/01_bids.md`](../specs/01_bids.md) §7a, the
reconstruction file in [`specs/05_reconstruction.md`](../specs/05_reconstruction.md) §8 and the
`.mat` file in
[`specs/12_reconstruction_mat_and_manual.md`](../specs/12_reconstruction_mat_and_manual.md).

## Files outside the dataset

Settings, downloads and logs are kept in your user folders.

| What | Windows | Linux | macOS |
| --- | --- | --- | --- |
| User data: downloaded templates, backdrops and atlases, connectomes, the anonymisation key, the Lead-Tutor user id | `%APPDATA%\dbsloc` | `~/.local/share/dbsloc` | `~/Library/Application Support/dbsloc` |
| Session logs of the application | `%APPDATA%\dbsloc\logs` | `~/.config/dbsloc/logs` | `~/Library/Application Support/dbsloc/logs` |
| Cache: ready-to-use connectome copies, atlas surface meshes | `%LOCALAPPDATA%\dbsloc\cache` | `~/.cache/dbsloc` | `~/Library/Caches/dbsloc` |

The environment variables `DBSLOC_DATA_DIR` (user data), `DBSLOC_LOG_DIR` (session logs) and
`DBSLOC_CACHE_DIR` (the connectome copies; the atlas meshes stay in the default cache folder)
choose other folders, and the *Connectomes…* window can put
the connectomes elsewhere ([Connectomes](guide/connectomes.md#where-connectomes-are-stored)). The
connectome copies can be deleted at any time.

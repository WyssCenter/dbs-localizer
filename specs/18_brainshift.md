# 18 — Brain-shift correction (subcortical refine, SCRF)

**Status:** normative draft (2026-12-03, owner request of the same date; revised the same day after an independent review and owner decisions, §16); **partly implemented** (2026-12-05, first part of work package 4, §15): the stage body (§3–§5), activation and review semantics (§6), downstream use (§7), records, methods text and errors (§8, §11) and the CLI / `RunOptions` surface with the removal of the debug path (§10) are in `crates/dbsloc-pipeline/src/brainshift.rs`; the GUI step and review window of §9 followed the same day (§15 item 4, choices in §16); our own subcortical masks followed on 2026-12-07 (§3.3a, work package 2 of §15); open: the MATLAB reference harness and the parity checks (§14). Differences of the implementation: §15 item 4. Sources: the Lead-DBS source, read under the owner decision of 2026-12-03 (the project is GPL-3.0-only, so reading it is allowed; no MATLAB code is copied, behaviour is described in our own words and maths): `ea_subcorticalrefine.m`, `ea_compute_scrf.m`, `ea_createscrfmask.m`, `ext_libs/ANTs/ea_ants_linear.m`, `ea_antsmat2mat.m`, `ea_getscrfmat.m`, `ea_refreshscrf.m`, `ea_genscrfimages.m`, `ea_applyscrfmat.m`, `ea_reconstruction2mni.m`, `ea_reconstruction2native.m`, `ea_load_reconstruction.m`, `ea_recalc_reco.m`, `ea_ants_apply_transforms.m`, `ea_autocoord.m`, `ea_checkreg.m`, `BIDSFetcher.m`, `ea_dumpmethod.m`, `ea_reglocked.m`, `ea_tonemapct.m`, `ea_crop_nii.m`, `ea_reslice_nii.m`, `common/uiprefs.json`, `ea_read_bids.m`, `ea_command_line_run.m`, `ea_runProcessing.m`, `ext_libs/ANTs/ea_ants_nonlinear.m` and the ANTs presets; the mask and box images `templates/space/MNI152NLin2009bAsym/{subcortical/secondstepmask.nii, subcortical/thirdstepmask.nii, bb.nii}` (measured here); the engine as of upstream FastWarp `main` at `48543c5` (#88) and the vendored subtree `fastwarp/` (FastWarp 0.2.0); our pipeline (`crates/dbsloc-pipeline/src/{stage_impl,checkreg,derivatives,locks,invalidate,methods_text,lib}.rs`, `vat/engine.rs`); Schönecker et al. (2009).
**Depends on:** `00` (stages §5.2, methods text §5.3, locks §6, invalidation §6.1), `01` (names §7a), `02` §4.3 (anchor), `03` (coregistration, checkreg gate §12.4a), `04` (normalization, engines §5.4, template bridge), `05` (reconstruction blocks, point warp §6), `07` (VTA lead frame), `08` §11 (viewer), `12` (`.mat` twin).

---

## 1. Purpose

Between the pre-operative MRI and the post-operative image (CT or MRI) the brain can move inside the skull: air and fluid enter during surgery (pneumocephalus), and the subcortical targets sag, typically by 1–3 mm and sometimes more. The coregistration of `03` is rigid or affine and dominated by the skull and the whole head, so it aligns the post-op image on the bone but can leave the deep nuclei misaligned. Schönecker et al. (2009) showed that a registration restricted to a subcortical region of interest aligns the deep structures better. Lead-DBS calls the step *brainshift correction* or *subcortical refine* (SCRF): an affine transform from the post-op image to the pre-op anchor, estimated only inside subcortical masks, applied to the electrode coordinates and to the post-op images.

Our implementation must give the **same output quality** as Lead-DBS and be faster: the same registration problem (inputs, region, stages, metric, schedule), solved in process by the FastWarp engine (GPU where available), not a line-by-line port. Lead-DBS has two features with similar names; this spec covers both, the second briefly:

| Feature | What | Section | Order |
|---|---|---|---|
| **Normalization subcortical refine (`ants_scrf`)** | one more SyN stage inside the normalization, driven by the template's coarse subcortical mask | §12 | first |
| **Brain-shift correction (SCRF)** | affine, post-op → pre-op anchor, in anchor-native space, masked by template subcortical masks carried to the subject | §2–§11 | second |

Order (owner decision 2026-12-03, work packages §15): `ants_scrf` first, because Lead-DBS's shipped default normalization includes it (§12), so Lead-DBS-equal output needs it; it needs no new engine feature once the subtree is updated; and the brain-shift references must be made on the final normalization, because the box and the masks are carried to the subject through it. Brain-shift correction follows once the engine gaps of §3.7 are closed upstream in FastWarp.

---

## 2. Lead-DBS behaviour (reference)

### 2.1 Entry points and defaults

- The step runs after normalization (`ea_autocoord.m`) when the *brain shift correction* box is on and the step is not locked (approved, §2.8) or *overwrite approved* is set. It opens the window of §2.6; in automatic mode (`autobrainshift`) the window computes, saves and closes without user input.
- Default on or off depends on the entry point: the GUI's saved defaults (`common/uiprefs.json`) have it **off**; the BIDS reader defaults (`ea_read_bids.m`), the command line `-process` defaults (`ea_command_line_run.m`) and the processing helper (`ea_runProcessing.m`) have it **on**. In every entry point the default mask choice is **Coarse mask**.
- Mask choices (stored as the method string of the log, §2.4): `No mask`, `Coarse mask (Schönecker 2008)`, `Coarse + Fine mask (Schönecker 2008)`. ("2008" is Lead-DBS's label; the paper is Schönecker et al. 2009.)
- The registration method is forced to ANTs whatever coregistration method the user chose; there is no other backend.
- It needs a post-op image and a normalization (the box of §2.2 is carried to the subject through the inverse normalization); without a normalization it stops and asks for one.

### 2.2 Inputs and preparation (`ea_compute_scrf.m`, `ea_createscrfmask.m`)

All work happens in `brainshift/anat/`, in anchor-native world space (the space of the coregistered images, `03`).

1. **Registration box.** The template's bounding-box image `bb.nii` (MNI152NLin2009bAsym: 492 × 492 × 265 voxels of 0.22 mm, every voxel non-zero, world box x −53…55, y −63…45, z −25…33.1 mm) is carried into anchor space through the inverse normalization (linear interpolation, the anchor's grid as reference), cropped to its non-zero voxels plus a rim of `round(2 / mean voxel size)` voxels, and resliced (`ea_reslice_nii`, default path) to an axis-aligned RAS grid with **0.4 mm** isotropic voxels: with the world positions of the eight corner-voxel centres of the cropped image, the grid starts at `round(min)` mm per axis and has `ceil((round(max) − round(min)) / 0.4 + 1)` voxels per axis. The box image is only used for its grid.
2. **Fixed (anchor) image.** The coregistered pre-op anchor resampled onto the box grid by SPM's reslice with SPM's default interpolation (`ea_conformspaceto` passes none, so `realign.write.interp = 4` of `spm_defaults.m` applies: **4th-degree B-spline**), without masking; values outside the anchor's field of view become 0.
3. **Moving image.** CT: by default (`prefs.scrf.tonemap = 'tp_'`) the **tone-mapped** coregistered CT: the tone map is applied on the coregistered CT's own grid (written as a `rec-tonemapped` coregistration image), **then** the result is resampled (trilinear) onto the box grid. The tone map (`ea_tonemapct.m`, mode `heuristic`, the default), per voxel value `v` in HU:
   - `v ≤ 0` → 0 (negative values are clamped, 0 stays 0),
   - `0 < v < 80` → `v / 80`,
   - `80 ≤ v < 1300` → `(v − 80) / 1220`,
   - `v ≥ 1300` → 1.

   This is a saw-tooth: the soft-tissue band and the bone band are each stretched to [0, 1]. MRI: every coregistered post-op MR image is resampled (trilinear) onto the box; voxels with `|v| < 0.1` count as missing; the moving image is the voxel-wise mean over the images that are not missing (0 where all are missing).
4. **Masks** (skipped for `No mask`). The template masks `subcortical/secondstepmask.nii` (*coarse*) and `subcortical/thirdstepmask.nii` (*fine*) are carried to the anchor grid through the inverse normalization with **nearest-neighbour** interpolation (fallback without a normalization: a linear coregistration of the template to the anchor), then onto the box grid (nearest neighbour). Measured here (MNI152NLin2009bAsym, 394 × 466 × 378 voxels of 0.5 mm, binary, both bilateral): coarse 323.9 ml, world box x −42.0…41.5, y −64.5…34.0, z −69.5…27.0 mm (basal ganglia, thalamus and brainstem; the part below z = −25 mm lies outside the registration box); fine 53.5 ml, x −37.5…37.0, y −40.5…29.0, z −19.0…1.0 mm (STN, GPi and thalamus region). Centroids: coarse (−0.1, −18.9, −6.6) mm, fine (0.2, −7.4, −7.3) mm; both fill 40–50 % of their bounding box.
5. Each preparation step (box and anchor, tone-mapped CT, resampled post-op images, MR mean, masks) runs only when its output is missing or *overwrite approved* is set. A later compute in the window therefore reuses the prepared images; a changed coregistration reaches the step only through *overwrite approved*, or because re-running the post-op coregistration deletes `brainshift/` (§2.8).

### 2.3 Registration (`ea_ants_linear.m` with masks)

One `antsRegistration` call, fixed = brainshift anchor, moving = brainshift moving image, both on the box grid. Global options: `--dimensionality 3 --float 1 --interpolation Linear --use-histogram-matching 1 --winsorize-image-intensities [0.005,0.995]`; output = transform prefix and the warped moving image (the *scrf image*).

Schedule, the same for every stage, chosen by the fixed image's size: if any dimension exceeds 256 voxels, convergence `[1000x500x250x100x0,1e-6,10]`, shrink factors `12x8x4x2x1`, smoothing `4x3x2x1x1vox`; otherwise the same convergence with shrink `8x4x2x2x1` and smoothing `3x2x1x0x0vox`. The last level has **0 iterations**, so the finest level that optimises is shrink 2 (0.8 mm on the 0.4 mm box). The size is read from the fixed image's header. The box is about 108 mm wide along x and y (about 270 voxels at 0.4 mm), against a threshold of 256 voxels = 102.4 mm, so a smaller head or another normalization can flip the schedule: our box must have Lead-DBS's exact dimensions (§3.2). No `--random-seed` is passed, so the sampling seed comes from the environment variable `ANTS_RANDOM_SEED` when it is set, otherwise from ANTs's default. With `--use-histogram-matching 1`, ANTs matches the moving image's histogram to the fixed image's for every image metric stage (`itkantsRegistrationHelper.hxx`: both images winsorized and rescaled to [0, 1], then ITK's histogram matching with 256 levels, 12 match points and the threshold at the mean intensity).

| Stage | Transform | Metric | Masks (fixed, moving) | Present for |
|---|---|---|---|---|
| S1 | `Rigid[0.1]` | `MI[fixed,moving,1,32,Regular,0.25]` | none | every choice |
| S2 | `Affine[0.1]` | same | none | every choice |
| S3 | `Affine[0.1]` | same | coarse, coarse | Coarse, Coarse + Fine |
| S4 | `Affine[0.1]` | same | fine, fine | Coarse + Fine |

Initialisation: `--initial-moving-transform [fixed,moving,1]` (translation between the centres of intensity mass). With masks the argv carries this option **twice** (once before S1, once before S3); `antsRegistration` reads every such option into one composite initial transform (`antsRegistrationTemplateHeader.h`), so the centre-of-mass translation acts **twice**; §14 A3 confirms this on the bundled ANTs. Unmasked stages in a masked call carry `--masks [nan,nan]`, which ANTs treats as no mask. Each stage optimises a new transform on top of the previous ones; the result is collapsed into one affine. Lead-DBS's run counter (other metrics on repeated runs) never triggers here, because the result file is moved away after each run.

### 2.4 Transform, files and log (`ea_getscrfmat.m`, `ea_antsmat2mat.m`, `BIDSFetcher.m`)

ANTs writes the affine in ITK form: a 3 × 3 matrix `A`, a translation `t` and a centre `c`, mapping a **fixed** (pre-op) point to a **moving** (post-op) point in LPS millimetres: `y = A (x − c) + c + t`. Lead-DBS converts it to a 4 × 4 RAS matrix `M`:

```
H = [ A   t + c − A c ]      homogeneous, LPS, fixed → moving
    [ 0        1      ]
M = S · H⁻¹ · S,   S = diag(−1, −1, 1, 1)      RAS, moving → fixed
```

`M` maps a point of the coregistered post-op image (anchor-native RAS mm, *before* correction) to the corrected position (anchor-native RAS mm, aligned to the pre-op anatomy). Files (Lead-DBS's anchor space name is always `anchorNative`):

| File | Content |
|---|---|
| `brainshift/transformations/sub-<id>_from-anchorNative_to-anchorNativeBSC_desc-instore.mat` | the ANTs result (MATLAB v4 variables `AffineTransform_float_3_3` and `fixed`); Lead-DBS reads the matrix variable by that name |
| `…_desc-converted.mat` | variable `mat` = `M`, written after each compute |
| `…_desc-scrf.mat` | a copy of `converted` written on *approve* (and in automatic mode); **its existence is what makes every downstream reader apply `M`** |
| `brainshift/log/sub-<id>_desc-brainshiftmethod.json` | `{method: <mask choice string>, approval: 0 or 1}`; written with `approval: 0` on each compute |
| `brainshift/anat/…` | brainshift anchor, moving image, scrf image, `sub-<id>_space-anchorNative_desc-secondstepmask.nii`, `…_desc-thirdstepmask.nii` |
| `brainshift/checkreg/<moving stem>.png`, `<scrf stem>.png` | before and after check images (moving or scrf image over the brainshift anchor) |

Image names: the anchor is the coregistered anchor's name with `anchorNative` replaced by `anchorNative_rec-brainshift`; the moving CT is the tone-mapped coregistered CT (entity `rec-tonemapped`); the post-op MR mean has the suffix `MRI` and no `acq-`; the scrf image of a tone-mapped CT gets `rec-tonemappedbrainshift`, otherwise `anchorNative` becomes `anchorNative_rec-brainshift`. Lead-DBS writes `.nii`.

### 2.5 Corrected images (`ea_genscrfimages.m`)

After each compute, for every post-op image: the coregistered image is resampled (linear) through the ANTs affine onto the anchor's grid and written as `coregistration/anat/<coregistered name with anchorNative → anchorNative_rec-brainshift>` (the tone-mapped CT as `…rec-tonemappedbrainshift…`); that image is then normalized (linear, template grid) to `normalization/anat/<normalized name with <Space> → <Space>_rec-brainshift>`.

### 2.6 The window (`ea_subcorticalrefine.m`)

Two images (the before and after PNGs), the 4 × 4 `M` printed, and the controls: the three mask choices; *Compute* (runs §2.2–§2.5 with the chosen masks); *Approve & save* (copies `converted` → `scrf`, re-propagates an existing reconstruction from its native block, sets `approval: 1`, appends the methods text); *Continue without subcortical transform* (deletes `brainshift/anat/`, `checkreg/`, `transformations/` and the `rec-brainshift` images of the coregistration and normalization folders, keeps the log with `approval: 0`, re-propagates the reconstruction, which drops its `scrf` block); *Back* (to the checkreg window); *Open patient folder*. There is **no manual editing of the transform**: the only manual control is the mask choice and recompute. In automatic mode the window saves as *Approve* does **but leaves `approval` at 0**.

### 2.7 Downstream use

- **Reconstruction file.** Blocks (`12` §3.2): `native` = coordinates as seen in the coregistered post-op image; `scrf = M · native` (contacts, trajectory and the four markers, each as a homogeneous point); the template block is warped from `scrf` (`ea_reconstruction2mni.m`), its `x` / `y` built from the native roll. In the other direction (a template-space reconstruction), the inverse warp writes `scrf` and `native = M⁻¹ · scrf` (`ea_reconstruction2native.m`). A reconstruction re-propagated after the transform file disappeared drops `scrf`.
- **Which block a reader gets.** A native-space request returns `scrf` when present (`ea_load_reconstruction.m`), so VTA modelling, the native 3D view and exports use the corrected coordinates. Manual correction, refinement, Slicer import and re-propagation ask explicitly for `native` and edit the uncorrected coordinates.
- **Normalization of post-op images.** When `…_desc-scrf.mat` exists while the normalization is (re)applied, each post-op image's header is pre-multiplied by `M` before warping, so the plain normalized post-op names then hold corrected images (`ea_ants_apply_transforms.m`).
- **Backdrops.** With a `scrf` block, the 2D and 3D backdrops use the `rec-brainshift` images, generated on demand.
- **VTA (OSS-DBS)** builds its grid from the `scrf` coordinates.

### 2.8 Approval, locking and upstream re-runs

- Locked = the log's `approval` is 1 (`ea_reglocked.m`); a locked step is skipped unless *overwrite approved*. In the checkreg window the brainshift image is the last entry; reaching it opens the SCRF window.
- Re-running the post-op **CT or MR coregistration** with *overwrite approved* deletes the whole `brainshift/` folder (so `scrf.mat` disappears and the correction stops applying). Re-running the **normalization** only warns that brain shift correction should be rerun; the old transform stays active.
- Methods text on approval: a sentence on a refined affine registration restricted to a subcortical region, citing only Horn & Kühn (2015).

### 2.9 Quirks found (recorded so that parity tests do not chase them)

1. The duplicated centre-of-mass initialiser of §2.3 (the translation acts twice).
2. Automatic mode applies the correction downstream (`scrf.mat` written) while the log says not approved.
3. A template-space TRAC/CORE reconstruction is traced on the **uncorrected** normalized post-op image, but its inverse-warped coordinates are stored as `scrf` and `native` is derived through `M⁻¹`: the correction is then applied backwards in `native` and not at all in the template block. The default refined TRAC/CORE re-anchors in native space afterwards and PaCER traces in native space, so the common paths are consistent.
4. Whether the plain normalized post-op image is corrected depends on whether `scrf.mat` existed the last time the normalization was applied (§2.7).
5. A normalization re-run keeps the old transform active although its masks and box came from the old normalization.
6. The methods text does not cite the method's source (Schönecker et al. 2009).

---

## 3. Our algorithm

### 3.1 Inputs

- **Fixed:** the anchor of `02` §4.3 as the pipeline reads it in anchor-native space.
- **Moving:** the subject's post-op modality (`01` §10). CT: the coregistered CT (`01` §7a), tone-mapped in memory with the function of §2.2 step 3 (no `rec-tonemapped` coregistration image is written). MRI: the mean of the coregistered post-op MR images that exist, after resampling onto the box, with the missing-value rule of §2.2 step 3.
- **Normalization:** the subject's normalization for the run's template (`05` §3.3), used in the native → template direction of `05` §6.1.
- **Template data (MNI152NLin2009bAsym):** the header of `bb.nii` (dimensions, spacing, origin) stored as numbers (the image itself, all non-zero, is not needed) and a coarse and a fine subcortical mask, resolved as in §3.3a: Lead-DBS's masks of §2.2 step 4 when a Lead-DBS folder is set, otherwise our own. For another run template, the masks and the box are carried from MNI152NLin2009bAsym through the template bridge of `04` composed with the normalization.

### 3.2 Registration box

An anchor voxel belongs to the box when its centre, mapped to the template through the normalization (the automatic normalization when a refinement of `19` is applied: its `desc-automatic` composites when they exist, else the plain ones; `19` §7.3), lies inside the `bb.nii` image as ITK's linear interpolator sees it (continuous index within −0.5 … size − 0.5 per axis), which is where Lead-DBS's linear warp of the all-non-zero `bb.nii` is non-zero. The crop is the bounding box of those voxels plus a rim of `round(2 / mean anchor voxel size)` voxels; the registration grid follows the rule of §2.2 step 1 **exactly** (start at the rounded minimum corner, size by the same ceiling), because the box size selects the schedule (§2.3). The method log records the box dimensions and the schedule chosen; §14 A0 checks both against Lead-DBS. Images are sampled onto the box once, directly from the files of §3.1: the anchor with a 4th-degree B-spline and 0 outside its field of view (as SPM, §2.2 step 2; G5), the moving image trilinear after the tone map on the coregistered CT's grid (§2.2 step 3), the masks nearest neighbour.

### 3.3 Masks

Each mask is sampled onto the box through the normalization (the automatic one, as in §3.2; nearest neighbour, one interpolation from the template mask instead of two: §3.8 D3). A mask is *inside* where the sampled value is non-zero. A mask with no voxel inside the box fails the stage (§11).

### 3.3a Mask sources (owner decision 2026-12-03)

- **Resolution.** When a Lead-DBS folder is set (`17`: `DBSLOC_LEADDBS_ATLASES_DIR` or the GUI setting; the masks lie in `<Lead-DBS>/templates/space/MNI152NLin2009bAsym/subcortical/`, the sibling of the atlas folder `17` locates) and both mask files are there, Lead-DBS's masks are used; otherwise our own. A folder that is set but lacks the masks falls back to ours with `dbsloc: note: brainshift: Lead-DBS subcortical masks not found in <folder>; using the program's own masks`. The method log records `mask_source`: `"leaddbs"` or `"dbsloc"`. The same rule serves `ants_scrf` (§12), so a mask is always available; for `ants_scrf` on a template of another space, the installation's own masks of that space (`<Lead-DBS>/templates/space/<space>/subcortical/`) come first, as Lead-DBS uses them (`04` §5.2a step 2). Our masks ship with the program (2026-12-07); a missing file means an incomplete installation and fails with the missing-mask message of §11 (prefix `brainshift:` or `normalize:`, `04` §5.2a step 2).
- **Fine step (owner decision 2026-12-07).** Our masks offer the coarse step only: `coarse_fine` is allowed only with Lead-DBS's masks (`mask_source` `"leaddbs"`). With ours a run that asks for the `brainshift` stage fails before its first stage with `E_SCRF_fine` (§11; the same mask resolution as the stage, so a CLI run or a batch stops before preprocess, coreg and normalize) unless the stage would keep an approved result (lock approved, recorded mask `coarse_fine`, no `--overwrite-approved`; then a note; since 2026-12-08 the result counts as kept only when every earlier stage of the same run that invalidates `brainshift` would itself be skipped, and the stage still checks if an earlier stage of the run invalidates that result), this check runs only after the plan succeeded, so a plan error is reported first (owner decision 2026-12-08), `--plan` prints the message as a note, and the stage checks again before any registration (also for *Compute again* with that mask). The GUI disables *Coarse, then fine subcortical mask* on the card and in the review whenever the masks found now (the current Lead-DBS atlases directory) are the program's own; a review whose result used `coarse_fine` then preselects the coarse mask and shows the hint *For Lead-DBS's own masks and the fine step, set your Lead-DBS folder as the Lead-DBS atlases directory below.* The shipped fine mask stays in the resources for the generator check and a later refit; nothing reads it at run time. The program does not download Lead-DBS's masks: they exist only inside Lead-DBS's data package of several gigabytes, which has no pinned download address and no stated licence for these files, so a download could neither be verified against a pinned SHA-256 nor redistributed.
- **Naming the set.** The card and the review name the masks in use: *Program's own masks, built from the AHEAD and MASSP 2.0 atlases (thalamus, striatum, pallidum, subthalamic nucleus, red nucleus, substantia nigra)* or *Lead-DBS's masks (from <folder>)*, with the structure list per atlas in a tooltip; the method log records `mask_files` and `mask_sha256` (§8.2), and the methods text names the set (§8.3).
- **Our masks.** A coarse and a fine binary mask (`uint8` 0 / 1) on Lead-DBS's grid (MNI152NLin2009bAsym, 394 × 466 × 378 voxels of 0.5 mm, origin (−98, −134, −72) mm, RAS), shipped as `resources/templates/space/MNI152NLin2009bAsym/subcortical/{coarse,fine}_mask.nii.gz`. Coarse = union of thalamus, striatum (caudate, putamen, accumbens), pallidum (GPe, GPi), STN, red nucleus and substantia nigra; fine = union of STN, GPi, GPe and putamen. Each mask (implemented 2026-12-07) is `((U ⊕ d) ∪ (B ∩ E))`, closed with radius `c`, then intersected with `B` and the slab `z_min ≤ z ≤ z_max`, where `U` is the union, `⊕ d` a dilation by `d` mm (Euclidean distance), `B` the shipped template brain mask (`res-1mm/brainmask.nii.gz`, sampled linearly onto the 0.5 mm grid, threshold 0.5), `E` an ellipsoid symmetric about x = 0 (centre y, z, radii x, y, z, tilt about the x axis), so the brainstem and the rest of the coarse mask's extent come from `B`. Ten parameters per mask (`d`, `c`, the ellipsoid, the two planes), fitted once by Nelder–Mead on the 1 mm subsample to maximise the Dice coefficient against the Lead-DBS masks; only these numbers are taken from the Lead-DBS masks, no voxel is copied. Result (0.5 mm): coarse 320.6 ml (Lead-DBS 323.9), box x −41.0…41.0, y −59.0…33.5, z −69.5…26.0 mm, centroid (0.0, −18.9, −6.3) mm, fill 0.44, Dice 0.874; fine 49.5 ml (53.5), box x −38.0…38.0, y −35.5…24.5, z −19.0…1.0 mm, centroid (0.0, −8.2, −7.4) mm, fill 0.52, Dice 0.829. The fine mask needs the ellipsoid as well: the dilated structure union alone reaches Dice 0.71, because Lead-DBS's fine mask also covers the midbrain behind the STN.
- **Generator.** `scripts/build_subcortical_masks.py` (like `scripts/build_shipped_template.py`), with the fitted parameters fixed in the script, so its output is reproducible in content (gzip without a time stamp; the compressed bytes may differ between zlib builds, so `--check` compares the uncompressed files with the shipped ones); it prints volume, bounding box, centroid and fill of each mask and, with `--leaddbs <folder>`, the same for the Lead-DBS masks and the Dice coefficient, reading the Lead-DBS masks from a local installation only for that report and for `--fit N` (the fit of the parameters, N evaluations per mask from the start values in the script).
- **Sources** (decision of 2026-12-03, former O5): (a) the AHEAD atlas data (Alkemade et al. 2020, CC-BY-4.0): the GPe, GPi, red nucleus, substantia nigra and STN masks already shipped in `resources/atlases/ahead/structures_mni09b/`; that set has no thalamus or striatum, so these come from the MASSP 2.0 Lifespan Probabilistic Atlas of the same AHEAD database (Bazin et al. 2024, doi:10.21942/uva.27291579.v2, CC-BY-4.0; average maps of thalamus, caudate, putamen and accumbens, both hemispheres, thresholded at 0.5), which the generator downloads from Figshare (a connection error, an incomplete answer, a time-out, a rate limit or a server error is retried up to three times) with a pinned SHA-256 per file into a cache (`DBSLOC_MASSP_DIR`, else `dbsloc/cache/massp2` in the per-user cache folder; not shipped); (b) the brainstem and the rest of the coarse mask's extent cut from the shipped template brain mask by fitted planes and ellipsoids; (c) the margins and the plane and ellipsoid parameters fitted to the Lead-DBS masks by Dice. If the Dice coefficient stays low, check A11 (the effect on the brain-shift transform) decides, not the Dice coefficient.
- **Licence.** The masks carry the licences of their sources (an entry in `REUSE.toml`, a section in `NOTICE` and a row in `docs/LICENSING.md`): `CC-BY-4.0 AND LicenseRef-MNI-ICBM2009` (attribution to AHEAD and MASSP 2.0 with the changes made, and the template brain mask's licence); the script is GPL-3.0-only.

### 3.4 Intensity preparation

As `antsRegistration` does (§2.3): winsorize each image to its `[0.005, 0.995]` quantiles (256-bin histogram) over the box and rescale to [0, 1]; then match the moving image's histogram to the fixed image's (256 levels, 12 match points, threshold at the mean intensity; §3.7 G2).

### 3.5 Stages

The stages, metric, sampling (32 bins, regular sampling of 25 % of the box, `04` §5.4 deviations), gradient steps, schedules and size rule of §2.3, unchanged, including the 0-iteration last level. The mask choice (`RunOptions.brainshift_mask`, §10) selects S1–S2 (`none`), S1–S3 (`coarse`, default) or S1–S4 (`coarse_fine`). S3 and S4 use their mask on the fixed **and** the moving side (§3.7 G1). Initialisation as `antsRegistration` builds it from the argv of §2.3 (the centre-of-mass translation acts twice, §2.3; A3 confirms). Each stage starts from the collapsed result of the previous stages, as `fastwarp_reg::stages::run_linear_stages` already does.

### 3.6 Engine backends (`--reg-backend auto|wgpu|ants`, `04` §5.4)

- The registration follows the **coregister** step's engine (`--coregister-backend`, else `--reg-backend`), because it is a post-op → anchor linear registration. Sampling the box and the masks through the normalization follows the **normalize** engine, as the point warps do. No new flag.
- `wgpu` / `auto` on a GPU: `fastwarp-reg` linear stages on `fastwarp-gpu`; the CPU engine where the engine selection picks it. All resolution, fallback, capacity, device and record rules of `04` §5.4 apply. The box (about 15 M voxels at 0.4 mm) is far below the capacity limits measured there.
- `ants`: one `antsRegistration` call with the argv of §2.3 (masks as `[mask,mask]`, unmasked stages as `[NULL,NULL]`, both initialiser options kept, `--use-histogram-matching 1`) plus our fixed `--random-seed 20260910` of the other ANTs calls (`03`, `04`); Lead-DBS passes none (§2.3), so the reference harness sets `ANTS_RANDOM_SEED` to the same value (§14); in the bundled ANTs both set the same sampler seed, which A1a confirms. This path is the in-tree reference for parity (§14) and the fallback of `auto`. **`coarse_fine` runs as two calls** (owner decision 2026-12-08, because the fine-step guard of §3.9 needs the S3 result, which one call does not write): call 1 is exactly the `coarse` argv (S1–S3, both initialiser options); call 2 has the same global options, `--initial-moving-transform <call 1's …0GenericAffine.mat>` and only S4 (`Affine[0.1]`, same metric and schedule, `--masks [fine,fine]`); its collapsed result is the `coarse_fine` result. **Deviation from Lead-DBS's single call (§2.3):** measured 2026-12-08, a `coarse_fine` run whose S4 has 0 iterations equals the `coarse` run exactly at 1 thread (max |ΔM| = 0, ANTs and wgpu), so call 1 is S3 of the single call; S4 then starts from that result in both forms. The method log records `ants_calls` (1 or 2). The in-process engines run S1–S4 in one stage plan and take S3 as the start composed with the first three stage results.
- Prerequisites: `antsRegistration` only when the step resolves to `ants`; the template masks (§3.1); a coregistered post-op image; a normalization for the run's template.

### 3.7 Engine requirements and gaps

The engine section is written against **upstream FastWarp `main` (`48543c5`, #88)**, not the vendored subtree (FastWarp 0.2.0). Upstream has, beyond the subtree: masks in SyN stages, several SyN stages per registration, per-stage mask switches in stage-list recipes, Mattes MI in SyN stages (#78, #81) and an opt-in CPU engine (#87). Both already have: any number of rigid and affine stages with one fixed mask per stage (`LinearRecipe.mask`, `run_linear_stages`), Mattes MI with 32 bins and regular sampling at 25 %, winsorizing, centre-of-mass, identity or given-affine start, 0-iteration levels, cancellation, ITK `.mat` reading and writing.

G1, G2 and G4 are FastWarp changes and go upstream first (`AGENTS.md` §9 rule 9, `docs/LICENSING.md` "Upstream first"); they come after `ants_scrf` in the work order (§15). **Subtree updated 2026-12-05** to upstream `a9de18f` (#91), which brings G1, G2 and G4 (`docs/PHASE_HISTORY.md`). **Before implementation:** update the subtree to upstream `main` (`git subtree pull --prefix=fastwarp fastwarp main --squash`, `docs/LICENSING.md` *The fastwarp subtree* and "Upstream first"; the pull commit touches only `fastwarp/`, and local edits under `fastwarp/` are resolved first as that section says).

| Gap | Need | Where | Blocking |
|---|---|---|---|
| **G1** moving mask in linear stages | S3 / S4 count a sample `x` only when `x` is inside the fixed mask **and** `T(x)` is inside the moving mask, as ITK's metrics do with `--masks [m,m]` | upstream FastWarp PR: `LinearRecipe` gains a moving mask; CPU reference and WGSL sampler; ITK fixture test. FastWarp's own docs announce it ("will follow") | **yes**, for the parity claim |
| **G2** histogram matching | Lead-DBS sets `--use-histogram-matching 1`, so ANTs remaps the moving image's intensities to the fixed image's histogram before every stage (§2.3); FastWarp has none. The tone-mapped CT against an MR anchor is a strong remap, so the `04` §5.4 finding (no effect for T2w → anchor) does not transfer | upstream FastWarp PR: port ITK's histogram matching (256 levels, 12 match points, mean threshold) as a per-registration option; tested by §14 A4 | **yes** |
| **G3** repeated initialiser | reproduce what A3 shows | `InitialTransform::Affine` with the composed start; no engine change | no |
| **G4** ITK `.mat` with `AffineTransform_float_3_3` | Lead-DBS reads the instore file's matrix by that variable name; FastWarp writes `AffineTransform_double_3_3` (as ANTs does without `--float`) and reads both | upstream: a write option for the float variable (values rounded to `f32`); until then the pipeline writes the file itself in the same layout | yes, for Lead-DBS reading our `instore` |
| **G5** 4th-degree B-spline resampling | the anchor is resampled onto the box like SPM (§2.2 step 2) | pipeline resampler or FastWarp (SPM's order-4 B-spline with prefiltering, 0 outside the field of view); a trilinear stand-in is a deviation measured by A1b | yes, for A1b |

**Is fixed-mask-only sampling equivalent here?** No, although both images share one grid and both masks are identical. With a moving mask, a fixed sample `x` inside the mask counts only when `T(x)` is inside it as well; for `T` near the identity this removes a shell along the mask's border whose thickness is the local displacement, and that shell changes with `T` during the optimisation. For the measured masks, a sphere of the same volume has a surface-to-volume ratio of 0.07 mm⁻¹ (coarse) and 0.13 mm⁻¹ (fine), so each millimetre of shift removes at least about 7 % and 13 % of the samples (more for the real, non-spherical shapes), and those border samples are where the intensity edges that drive the fit lie. The difference is probably small but cannot be argued away, so **G1 is closed in FastWarp first**; the fixed-mask-only variant is kept only as a measured control (§14 A6).

### 3.8 Deliberate differences from Lead-DBS

| # | Lead-DBS | Ours | Why quality is kept or improved |
|---|---|---|---|
| D1 | `antsRegistration` process on resampled files on disk | in-process stages, images sampled onto the box in memory | same problem and schedule; speed |
| D2 | tone-mapped CT written as a `rec-tonemapped` coregistration image | tone map computed in memory | same values |
| D3 | masks: template → anchor grid (nearest) → box (nearest) | template → box directly (nearest) | one nearest-neighbour step instead of two |
| D4 | box image warped and cropped as a file | box from six numbers mapped through the normalization | same grid up to one border voxel; transforms compared in world space |
| D5 | normalized corrected image: two resamplings (correct, then normalize) | one resampling through the composed chain | fewer interpolations |
| D6 | plain normalized post-op names become corrected when `scrf.mat` exists at apply time (§2.9 q4) | plain names are never corrected; corrected images always carry `rec-brainshift` (§7.1) | removes an ambiguity; readers choose explicitly |
| D7 | a normalization re-run keeps the old correction active (§2.9 q5) | `normalize` invalidates `brainshift` (§8.1) | the correction always matches its masks and box |
| D8 | template-path reconstruction traced on uncorrected images (§2.9 q3) | traced on the `rec-brainshift` normalized image when the correction is active (§7.2) | template block consistent with the correction |
| D9 | methods text cites Lead-DBS only | cites Schönecker et al. (2009) and Lead-DBS (§8.3) | correct attribution |

### 3.9 Checks on the input and the result (owner decisions 2026-12-08)

Measured on 12 usable CTs (open-DBS DBS01, DBS03 and the ten Lead-Tutor subjects), the open-DBS CT DBS02 (a CT with no usable signal in the region) and three post-op MRIs (§14 *Thresholds*). Lead-DBS has none of these checks; they only stop or narrow what Lead-DBS would accept.

1. **CT signal check** (post-op CT only, every mask choice). After the tone map and the resampling onto the box (§3.1, §3.2), the share of moving-image voxels that are exactly 0 among the box voxels inside the **coarse** mask (sampled as in §3.3; with `none` it is sampled for this check only, and the check is skipped with a warning when that file is missing, unreadable or empty inside the box, §16 *Missing masks*) must not exceed **5 %**; otherwise the stage stops before any registration with `E_SCRF_moving` (§11). Good scans reach at most 0.51 %, DBS02 61 %. **Override:** `RunOptions.brainshift_override_ct_check` (runner JSON, the GUI card's *Run even if the CT signal check fails*; no CLI flag) lets the stage continue with a warning; the method log records `ct_check` with `overridden: true` and `overrides` lists `ct_check`.
2. **Result limits** (mask `coarse` and `coarse_fine`, on the coarse result S3, both engines). With `M_c` the brain-shift matrix (§4) of the S3 result: the largest shift `|M_c p − p|` over the coarse-mask voxels of the box must not exceed **10 mm**, and every singular value of the 3 × 3 part of `M_c` must lie in **[0.9, 1.1]**; otherwise the stage fails with `E_SCRF_limits` (§11) and writes nothing. **No override.** Normal coarse results reach 3.46 mm and 0.966–1.017; DBS02 with the doubled start 52–78 mm and 0.86–1.14. The mask `none` has no S3 and no limit.
3. **Fine-step guard** (mask `coarse_fine` only). With `M_cf` the brain-shift matrix of the S4 result: the fine step is **rejected** when the mean over the fine-mask voxels of `|M_cf p − M_c p|` exceeds **2.5 mm** or the largest `|σ − 1|` over the singular values `σ` of the 3 × 3 part of `M_cf · M_c⁻¹` exceeds **0.12**; a measure that is not finite counts as exceeded. Both measures and the limits of §3.9 item 2 are computed on the matrices as written (`instore` stores float, so `M_c` and `M_cf` are read back from the float ITK form, §4), so the recorded values match the files; the warning, the review and the methods text name only the measure(s) over their limit. A rejected fine step leaves the coarse result in every output (`instore`, `converted`, the switch, the scrf and `rec-brainshift` images), logs `dbsloc: warning: brainshift: the fine step was rejected (…); the coarse-mask result is kept. …` with both values, and the method log records `fine_guard` (values, limits, `rejected`, `overridden`, `applied`: `fine` or `coarse`) and `applied_mask: "coarse"`. On the measured sample this rejects 0 of 149 normal and 15 of 15 diverged CT fine steps and 0 of 24 MRI fine steps; a 5 % scale limit would reject one normal CT fine step in five, and the scale alone misses translation-type divergences. **Override:** `RunOptions.brainshift_override_fine_guard` (runner JSON, and the review button *Use the fine result*, which computes the stage again with the override, §9) keeps the fine result; the warning says so, `fine_guard.overridden` is true and `overrides` lists `fine_guard`. **Dropped stages (2026-12-10, FastWarp PR 101, engines `wgpu` and CPU only):** an engine drops a stage whose metric has no usable sample, so the stage contributes the identity and `reg_dropped` lists it (`index` 0-based, S1 = 0; `level` 0-based; the reason text counts levels from 1). **S4 dropped** (`coarse_fine`): the result is the coarse result, the method log records `applied_mask: "coarse"` and `fine_guard.applied: "coarse"` with `fine_guard.dropped: "fine stage dropped: <reason>"`, the methods text names the coarse mask, and the run log warns `dbsloc: warning: brainshift: the fine stage S4 was dropped (<reason>); the coarse-mask result is kept`. **S3 dropped** (`coarse` and `coarse_fine`): no masked correction was computed, so the step stops with `E_SCRF_dropped` naming the stage and the reason. **S1 or S2 dropped:** the step goes on (the masked stages still ran), the drop is recorded in `reg_dropped` and logged as `dbsloc: warning: brainshift: stage S<n> was dropped: …`.
4. **Start guess** unchanged: Lead-DBS's doubled centre of mass (§2.3). The identity start was measured as well (§14 *Thresholds*): the coarse result moves by 0.006–0.145 mm, within the seed spread, and the identity start does not make the CT fine step more stable.
5. **GUI hint.** When the post-op image is a CT and `coarse_fine` is chosen, the card shows: *On a post-op CT the fine step is unstable: ANTs itself gives results up to about 2 mm apart from one run to the next, as large as the correction. The coarse mask is recommended.* The choice stays available.

---

## 4. Transform conventions

- The registration produces the ITK affine `(A, t, c)` of §2.4 (fixed = anchor, moving = post-op, LPS, fixed → moving).
- `M = S · H⁻¹ · S` (§2.4) is the **brain-shift matrix**: RAS mm, anchor-native, uncorrected post-op position → corrected position. Every reader uses `M`.
- Corrected image: `I_corr(x) = I_post(H(x))` sampled on the target grid, i.e. the post-op image resampled through the forward ITK transform; equivalently its header pre-multiplied by `M`.
- Points: `p_scrf = M · p_native` (homogeneous). A singular or non-finite `M` fails the stage.
- `converted.mat` is computed from the `f32`-rounded parameters stored in `instore.mat` (G4), so Lead-DBS recomputing it from our `instore` gets the same matrix to rounding.

---

## 5. Outputs

Relative to `<output root>/sub-<id>/` (`01` §2). `<…entities>` as in `01` §7a; `<mod>` = anchor suffix; `<Space>` = the run's template space.

| Output | Name | Notes |
|---|---|---|
| brainshift anchor (box) | `brainshift/anat/<raw anchor entities>_space-anchorNative_rec-brainshift_desc-preproc_<mod>.nii.gz` | review image |
| moving image (box) | CT: `brainshift/anat/<raw CT entities>_space-anchorNative_rec-tonemapped_desc-preproc_CT.nii.gz`; MRI: `brainshift/anat/sub-<id>_ses-postop_space-anchorNative_desc-preproc_MRI.nii.gz` | review image |
| scrf image (box) | CT: `…_rec-tonemappedbrainshift_desc-preproc_CT.nii.gz`; MRI: `…_space-anchorNative_rec-brainshift_desc-preproc_MRI.nii.gz` | moving image resampled through the result |
| masks (box) | `brainshift/anat/sub-<id>_space-anchorNative_desc-secondstepmask.nii.gz`, `…_desc-thirdstepmask.nii.gz` | only the masks used; `uint8` |
| ITK affine | `brainshift/transformations/sub-<id>_from-anchorNative_to-anchorNativeBSC_desc-instore.mat` | ITK MATLAB v4, variables `AffineTransform_float_3_3` and `fixed` (G4) |
| brain-shift matrix | `…_desc-converted.mat` | MATLAB Level-5 v7 (`fastwarp-matfile`), variable `mat`, 4 × 4 `double` |
| active switch | `…_desc-scrf.mat` | same content as `converted`; exists only while the correction is active (§6) |
| method log | `brainshift/log/sub-<id>_desc-brainshiftmethod.json` | §8.2 |
| check images | `brainshift/checkreg/<moving stem>.png`, `<scrf stem>.png` | rule of `03` §12.4a |
| corrected post-op, anchor space | `coregistration/anat/<raw entities>_space-anchorNative_rec-brainshift_desc-preproc_<suffix>.nii.gz` (CT and every post-op MR) | anchor grid, linear |
| corrected post-op, template space | `normalization/anat/<raw entities>_space-<Space>_rec-brainshift_desc-preproc_<suffix>.nii.gz` | template grid of `04`, linear, one resampling (D5); through the plain normalization composites, so refined when a refinement of `19` is applied, which re-applies these images at each save, revert or re-application (`19` §7.3) |

- The transform names follow Lead-DBS exactly and are a documented exception to the transform names of `01` §7a, because Lead-DBS looks them up by exact path. Images are `.nii.gz` like every derivative image of `01` §7a; Lead-DBS finds the transforms, the log and the PNGs without regard to the extension and regenerates its own images when it needs them.
- All outputs are staged as one set (`00` §5.2) and replaced together; a failure keeps the previous set, `scrf.mat` included.
- All names are built by `derivatives.rs`; the reserved names of the former `01` §7a row are replaced by this table.
- **Reading Lead-DBS's results.** A subject folder written by Lead-DBS is used as it is: `…_desc-scrf.mat` (variable `mat`, 4 × 4, finite, invertible; else the error of §11) is applied as `M`; `instore` and `converted` are shown by `dbsloc subject show` only. Its log's `method` string maps to the mask choice (§8.2); its `.nii` images are not needed.

---

## 6. Activation, review and approval

- **Active** = `…_desc-scrf.mat` exists. This is Lead-DBS's rule (§2.4), so subject folders move between the two programs without translation. Every reader (§7) applies `M` exactly when the file exists.
- **Gate on** (`03` §12.4a): the stage writes everything of §5 except `scrf.mat` and runs the review (slides `pre_scrf` = moving image over the brainshift anchor, `post_scrf` = scrf image over the brainshift anchor, both on the box). On approval it writes `scrf.mat`, so the correction applies from the next stage on. Rejected or undecided: the run stops at the gate (`00` §5.2) and `scrf.mat` stays absent.
- **Gate off** (`--no-checkreg`, headless batch): the stage writes `scrf.mat` at completion with `approval: 0`, as Lead-DBS's automatic mode does (§2.9 q2): the correction is applied unreviewed, the same rule as for coreg and normalize outputs when the gate is off (owner decision 2026-12-03).
- **Every writer of the brainshift approval keeps the switch in step**: `checkreg::apply_approval` for branch `brainshift` (viewer, GUI review, server slide approval, `dbsloc lock approve`) writes `scrf.mat` (copy of `converted`) on approve and removes it on reject; the invalidation of `00` §6.1 that clears a brainshift approval removes it too. A change of the switch outside a run invalidates `reconstruct` and its dependents as a completed `brainshift` does (`00` §6.1), so the next run rebuilds the `scrf` and template blocks.
- Lead-DBS's *Continue without* = reject in the review. Outputs other than the switch stay until the stage runs again (`00` §6.1 rule for invalidated outputs).
- A Lead-DBS folder with `scrf.mat` and `approval: 0` (its automatic mode) is applied (rule above) and noted once per run: `dbsloc: note: brainshift: the correction in <path> is applied although its method log does not record an approval (Lead-DBS automatic mode)`.

---

## 7. Application downstream

### 7.1 Normalization

`normalize` never applies `M`: the plain normalized post-op names always hold uncorrected images (D6; replaces the "bake scrf into a temp copy" line of `04` §11). Corrected images exist only under the `rec-brainshift` names of §5, written by `brainshift`.

### 7.2 Reconstruction (`05`)

- **Native CT path** (TRAC/CORE and PaCER): tracing is unchanged (it reads the coregistered, uncorrected CT, so `native` stays "as seen"). When the correction is active, the stage writes the `scrf` block = `M` applied to every point of each native side (contacts, trajectory and the markers `head`, `tail`, `x`, `y`), and every native point that enters the native → template warp of `05` §6.1 enters as `M · p`. Template `x` / `y` keep the **native** roll azimuth (`05` §6.2), as Lead-DBS does. Without the correction no `scrf` block is written and an existing one is dropped.
- **Template path, post-op MRI**: when the correction is active, the traced volume is the `rec-brainshift` normalized MR (D8); this file has no native block and therefore no `scrf` block.
- **Imported and kept sides** (PaCER import, `05` §9a): `native` is taken as it is; `scrf` and the template block are recomputed from it when the correction is active.
- `meta.brainshift` = `{active: bool, transform_sha256: <sha256 of scrf.mat> or null, mask: <choice> or null, applied_mask: <choice> or null}` records the state the file was built with (`mask` the requested choice, `applied_mask` the mask whose result is applied, §8.2). A reader that finds another state on disk (`vat`, the 3D scene, `.mat` export) logs `dbsloc: warning: <reader>: the reconstruction was built with another brain-shift state than the subject has now; run reconstruct again` and uses the file as it is.
- **Orientation** (`06`) and **manual correction** (`05` §9a, edit space `native` per `12` §9): every rewrite of native markers recomputes `scrf` from `native` and the template block from `scrf`.
- **`.mat` twin** (`12` §7): the `scrf` block is written from the reconstruction's `scrf` block (the "omit" row of `12` §7 changes when this is implemented).

### 7.3 VTA, group, Lead-Tutor

`vat` already reads the `scrf` markers before the native ones (`vat/engine.rs`, `07` lead frame); with §7.2 they now exist. Native VTAs are computed at the corrected positions; template-space results follow the template block. Group analyses (`14`) and the Lead-Tutor upload use the template block, so they carry the correction.

### 7.4 Viewer (`08` §11)

- 3D scene, native view: the `scrf` block when present (`12` §5.2), with the `rec-brainshift` anchor-space post-op image as backdrop; template view: the template block, with the `rec-brainshift` normalized image as backdrop when the correction is active.
- *Refine localization* edits `native` over the uncorrected coregistered post-op image (unchanged, `12` §9).
- The checkreg viewer shows the two brainshift slides of §6.

---

## 8. Locks, approval, invalidation, methods text

### 8.1 Locks and invalidation

- The lock `locks/brainshift.json` and the method-log gate work as for `coreg` and `normalize` (`00` §6, `03` §12.4a), including the withdrawal before a re-run.
- Lock inputs with `--fingerprint-locks` (replaces "raw anchor" for this stage in `00` §6): the anchor image the stage reads, every coregistered post-op image it reads, the normalization it samples through, and the mask files used.
- The `reconstruct` lock adds `…_desc-scrf.mat` (its presence and content) to its fingerprinted inputs (`00` §6), so a correction switched on, off or recomputed outside our runs (for example by Lead-DBS in the same folder) is noticed even when the invalidation of §6 did not run.
- An approved, otherwise skippable `brainshift` runs again when the method log records another mask choice than the run asks for, or (since 2026-12-10, one way only) the run asks for the stable fine step (§16) while the record holds the Lead-DBS fine schedule (a record without `schedule.fine_schedule` counts as that); an approved result made with the stable step stays when a later run has the option off (no silent recompute after a restart; the review shows that the stable step was used), or (since 2026-12-08, one way only) the run sets `brainshift_override_fine_guard` while the record holds a rejected fine step without the override (`fine_guard.rejected` true, `fine_guard.overridden` false); an approved result made with the override stays when a later run has the override off (the GUI does not save *Use the fine result*), and the override is irrelevant when the fine step was not rejected, or (explicit backend request only) another registration backend, as `normalize` does (`04` §5.4).
- Dependents unchanged (`00` §6.1): `coreg` → `normalize`, `brainshift`, `reconstruct`; `normalize` → `brainshift`, `reconstruct`; `brainshift` → `reconstruct`. Invalidating `brainshift` clears its approval and removes `scrf.mat` (§6), so a re-run of `coreg` or `normalize` switches the correction off until it is computed again (D7). The planned `refine` stage (`19` §7.3) adds `normalize` → `refine`; neither `brainshift` nor `refine` depends on the other.

### 8.2 Method log

`brainshift/log/sub-<id>_desc-brainshiftmethod.json`, written by the stage with `approval: 0`:

| Key | Value |
|---|---|
| `method` | Lead-DBS's string of the mask whose result is applied: `No mask`, `Coarse mask (Schönecker 2008)`, `Coarse + Fine mask (Schönecker 2008)` (read by Lead-DBS); `Coarse mask (Schönecker 2008)` when the fine-step guard rejected the fine step (§3.9) |
| `mask` | `none`, `coarse`, `coarse_fine`: the requested choice (ours; derived from `method` when absent) |
| `applied_mask` | the mask whose result is applied: `mask`, or `coarse` after a rejected fine step (§3.9). The stage result token carries it (`ok:brainshift:<applied_mask>:<backend>`, §10), and the reconstruction's `meta.brainshift` records both: `mask` (the requested choice, as here) and `applied_mask` (§7.2) |
| `ct_check` | post-op CT only: `{zero_fraction, limit: 0.05, passed, overridden}` (§3.9 item 1); `null` for MRI |
| `coarse_limits` | with a mask: `{max_shift_mm, singular_values, limits: {max_shift_mm: 10, singular_values: [0.9, 1.1]}}` of the coarse result (§3.9 item 2); `null` with `none` |
| `fine_guard` | with `coarse_fine`: `{mean_displacement_mm, max_scale_change, limits: {mean_displacement_mm: 2.5, max_scale_change: 0.12}, rejected, overridden, applied: "fine" \| "coarse"}` (§3.9 item 3); `null` otherwise (with a dropped S4: `applied: "coarse"` and `dropped`) |
| `overrides` | the overrides that took effect: a list of `"ct_check"`, `"fine_guard"` (empty when none) |
| `ants_calls` | `ants` backend only: the number of `antsRegistration` calls (2 for `coarse_fine`, §3.6) |
| `mask_source` | `"leaddbs"` or `"dbsloc"` (§3.3a) |
| `mask_files`, `mask_sha256` | the mask files used (coarse, then fine) and the SHA-256 of each file (`null` when it cannot be read) |
| `approval` | 0 or 1 (branch `brainshift`) |
| `engine`, `custom: false`, `version` | as `01` §7a |
| `postop_modality`, `moving`, `anchor` | `CT` or `MRI`, the images read |
| `box` | `{dims, voxel_mm: 0.4, origin_ras}` |
| `matrix_native_to_scrf_4x4` | `M`, RAS, row-major |
| `shift_mm` | `{mean, max}` of the length of `M·p − p` over the voxel centres inside the fine mask (the coarse mask with `coarse`, the box with `none`) |
| `reg_backend`, `reg_requested`, `reg_note`, `reg_adapter`, `reg_timings`, `reg_levels`, `ants_version` | as `04` §5.4; `reg_levels` lists S1–S4; `reg_dropped` as `04` §5.4 with the stage names `S1`–`S4` (in-process engines only; the `ants` backend records nothing, ANTs prints its own message), and each dropped stage is logged as `dbsloc: warning: brainshift: stage S<n> was dropped: <reason>…` |

### 8.3 Methods text (`00` §5.3)

Written when the stage completes after its review passed (gate off: at completion). Our own wording, for example: "Brain shift between the pre-operative <anchor> and the post-operative <CT or MRI> was corrected by an affine registration of the post-operative image to the pre-operative image restricted to a subcortical region of interest (<coarse mask / coarse, then fine mask / no mask>), following Schönecker et al. (2009) as implemented in Lead-DBS (Horn and Kühn 2015). The registration was carried out with <engine phrase>." With a mask, one more sentence names the set: "The subcortical masks were those distributed with Lead-DBS." or "The subcortical masks were those of Wyss DBS Localizer, built from the AHEAD atlas masks of the globus pallidus, subthalamic nucleus, red nucleus and substantia nigra (Alkemade et al. 2020) and the MASSP 2.0 atlas maps of the thalamus and striatum (Bazin et al. 2020, 2024)." (the latter adds those three references; the `ants_scrf` sentence of `04` §5.2a names our coarse mask the same way). References: Schönecker et al. (2009) (new constant); Horn & Kühn (2015); Avants et al. (2011) when ANTs ran. The present `brainshift` paragraph of `methods_text.rs` (debug apply path) is replaced. The region phrase follows `applied_mask`. **Checks (2026-12-08, §3.9):** a rejected fine step adds "A further step restricted to a fine subcortical region of interest was computed but not used, because it moved the fine region by <d> mm on average and changed a scale by <s> % relative to the coarse result, beyond the program's limits of 2.5 mm and 12 %."; a fine step kept by the override adds "The fine step moved … ; its result was kept at the user's request."; an overridden CT check adds "The post-operative CT failed the program's signal check (<f> % of the voxels in the coarse region of interest held no signal, limit 5 %); the correction was computed at the user's request."

---

## 9. Manual refinement (v1)

Lead-DBS offers no manual editing of the transform (§2.6); v1 offers the same controls.

- **GUI:** the brainshift review (in-process review hook, `03` §12.4a) shows the two slides and beside them: the mask choice (*Coarse subcortical mask (recommended)*, *Coarse, then fine subcortical mask*, *No mask (whole box)*), the computed shift (`shift_mm`), and *Compute again with this mask*, which re-runs the stage body with the chosen mask and replaces the slides; *Approve* and *Reject* as for every gate. **Checks (2026-12-08, §3.9):** when the fine-step guard rejected the fine step, the review says so with both values and the limits and offers *Use the fine result* (while a run waits at the gate only): it answers the gate with `ReviewOutcome::KeepFine`, and the stage computes again with mask `coarse_fine` and `brainshift_override_fine_guard` set, writes new slides and asks again (the fine step is computed again, not swapped in from the first result, so with ANTs it can differ by the run-to-run spread). When the post-op image is a CT, the card shows the hint of §3.9 item 5 with `coarse_fine` and a checkbox *Run even if the CT signal check fails* (`brainshift_override_ct_check`; held for the session, not saved): the CT override sits on the card because the check stops the stage before a review exists. Reject explains: "The correction is not applied. Approve a recomputed result, or run without the brain-shift step." Every control has a tooltip (`docs/agent-rules/gui-ux.md`). `Brainshift` is in `Stage::work_sequence` (`crates/dbsloc-protocol/src/stage.rs`) between normalize and reconstruct; the step card *Brain-shift correction* (`crates/dbsloc-ui/src/settings.rs`, `StageSettings.run_brainshift`, default off, also left off by *Select all steps*) has the mask choice (`StageSettings.brainshift_mask`) and the Lead-DBS atlases directory (the masks' folder) beside it. Implemented 2026-12-05 (§15 item 4).
- **CLI:** no new command and no new flag: set the mask in the run options (§10), re-run with `dbsloc run <dataset> <id> --stages brainshift` (with `--overwrite-approved` when approved), review in the viewer, approve as for other gates.
- Manual nudging of `M` (translation and rotation handles) is left to a later version (owner decision 2026-12-03).

---

## 10. CLI and `RunOptions` surface

- Stage name `brainshift` and its place in the stage order are unchanged. **Off by default** (owner decision 2026-12-03, as Lead-DBS's GUI; it changes every electrode coordinate and needs a review): the stage stays in the stage list, but its body skips with `skip:brainshift: off (enable with --brainshift or the GUI setting)` unless `RunOptions.brainshift` is true. `--brainshift` **replaces** `--no-brainshift` (one flag, no alias; owner decision 2026-12-03) and sets `RunOptions.brainshift = true`, as do the GUI step checkbox, the runner JSON and the server API. `--stages` naming `brainshift` also enables it (naming the stage is an explicit request), also when it is the only stage named. Engines: `--reg-backend`, `--coregister-backend`, `--normalize-backend` (§3.6). Review: `--no-checkreg`, `--headless` as today.
- New run option `RunOptions.brainshift_mask`: `"coarse"` (default; a missing JSON key means the default), `"coarse_fine"`, `"none"`; other values are rejected when the options are parsed (`brainshift_mask: expected coarse, coarse_fine or none, got '<value>'`). Set by the GUI, the runner JSON and the server API. **No CLI flag** for the mask (owner decision 2026-12-03; `AGENTS.md` "Command line stays simple"). Optional `RunOptions.brainshift_stable_fine` (2026-12-10, §16): the shorter fine step for `coarse_fine`, off by default.
- **Removed:** the debug apply path `DBSLOC_SCRF_ANTS=1` with `DBSLOC_SCRF_MOVING`, `_REFERENCE`, `_OUTPUT`, `_WARP`, `_AFFINE`, its result token, the stub token `plan:scrf:subprocess_not_implemented` and their messages in `00` §5.2, the `DBSLOC_SCRF_OUTPUT` watch root (`lib.rs`) and the server's environment entry (`runs.rs`). Reason: the `ants` backend of §3.6 is the real ANTs path; applying an externally made warp and affine to one image is not a brain-shift correction.
- New run options (owner decisions 2026-12-08, §3.9): `RunOptions.brainshift_override_ct_check` and `RunOptions.brainshift_override_fine_guard`, both `false` by default (a missing JSON key means false); set by the runner JSON, the GUI card (CT check) and the review (*Use the fine result*); **no CLI flag**, and the server API does not expose them. `--plan` lists both.
- Results: `ok:brainshift:<mask>:<backend>` (for example `ok:brainshift:coarse:wgpu`), where `<mask>` is the applied mask (`coarse` after a rejected fine step, §3.9; the requested one is in the method log); `skip:brainshift: off (enable with --brainshift or the GUI setting)`; `skip:brainshift: no post-op image`; `skip:approved`; `plan:brainshift`.

---

## 11. Errors (stage message, `00` §5.2)

| Condition | Message |
|---|---|
| no coregistered post-op image | `brainshift: no coregistered post-op image (run coreg first)` |
| no matching normalization | `brainshift: E_SCRF_norm: no normalization of this subject for template <space> (run normalize first); the subcortical masks and the registration box are carried to the subject through it` |
| `coarse_fine` with the program's own masks, no Lead-DBS folder set (§3.3a) | `brainshift: E_SCRF_fine: the coarse_fine mask needs Lead-DBS's subcortical masks; the program's own masks offer the coarse step only. Set the Lead-DBS folder (--leaddbs-atlases-dir, DBSLOC_LEADDBS_ATLASES_DIR or the Lead-DBS atlases directory of the application; specs/17) or use the mask coarse` |
| `coarse_fine`, Lead-DBS folder set without the masks (§3.3a) | `brainshift: E_SCRF_fine: the coarse_fine mask needs Lead-DBS's subcortical masks, and the Lead-DBS folder <folder> has none (secondstepmask and thirdstepmask under templates/space/<space>/subcortical/); the program's own masks offer the coarse step only. Point the Lead-DBS folder to an installation that has them (specs/17) or use the mask coarse` |
| own mask resource missing (incomplete installation) | `brainshift: E_SCRF_mask: missing template mask <path>; reinstall the program or set a Lead-DBS folder (specs/17)` |
| mask empty in the box | `brainshift: E_SCRF_mask_empty: the <coarse or fine> mask has no voxel inside the registration box; check the normalization` |
| box empty or degenerate | `brainshift: E_SCRF_box: the template box maps to an empty region of the anchor image; check the normalization` |
| MR mean empty | `brainshift: E_SCRF_moving: the post-op MR images have no voxel above 0.1 inside the registration box` |
| CT signal check (§3.9 item 1) | `brainshift: E_SCRF_moving: <f> % of the tone-mapped CT voxels inside the coarse mask are 0 (limit 5 %), so the CT holds no usable signal in the subcortical region; check the CT and its coregistration, or override the check (run option brainshift_override_ct_check, or the brain-shift step's setting in the application)` |
| result limits (§3.9 item 2) | `brainshift: E_SCRF_limits: the coarse-mask result moves the coarse mask by up to <d> mm and scales it by <min> to <max>, outside the limits of 10 mm and 0.9 to 1.1, so the registration has failed; check the post-op image, its coregistration and the normalization` |
| dropped coarse-mask stage (§3.9 item 3) | `brainshift: E_SCRF_dropped: the coarse-mask stage S3 was dropped (<reason>), so no masked correction was computed; check the post-op image, its coregistration and the normalization` |
| engine | `brainshift: E_REG_BACKEND: …` and the adapter messages of `04` §5.4; `brainshift: antsRegistration failed with <code>`; `cancelled by user` |
| result | `brainshift: E_SCRF_singular: the registration result is singular or not finite` |
| Lead-DBS file | `brainshift: <path>: expected a finite, invertible 4 x 4 matrix named mat` |
| gate | the messages of `03` §12.4a with the prefix `brainshift:` |

The normalization refine `ants_scrf` reports a missing own mask with the same message and the prefix `normalize:` (§3.3a), and an unreadable, empty or non-overlapping mask and the template-bridge failures as the `normalize: E_SCRF_mask: …` messages listed in `04` §5.2a step 2.

Warning (not an error): `dbsloc: warning: brainshift: the correction moves the subcortical region by up to <d> mm (mean <m> mm); check it in the review` when `shift_mm.max > 5`.

Warnings of the checks (§3.9): `dbsloc: warning: brainshift: the fine step was rejected (it moves the fine mask by <d> mm on average (limit 2.5 mm) and changes a scale by <s> % (limit 12 %)); the coarse-mask result is kept. Check it in the review; the review's button Use the fine result or the run option brainshift_override_fine_guard keeps the fine result instead`; with the override `dbsloc: warning: brainshift: the fine step fails its check (…) but its result is kept, as the override asks`; an overridden CT check `dbsloc: warning: brainshift: <f> % of the tone-mapped CT voxels inside the coarse mask are 0 (limit 5 %); the correction runs anyway, as the override asks`.

---

## 12. Normalization subcortical refine (`ants_scrf`)

**Lead-DBS** (`ea_ants_nonlinear.m`, preset *Effective: Low Variance, Default*): a machine preference (*subcortical refine* in the ANTs settings), **on by default**: `common/ea_prefs_default.mat` (MAT v7.3) holds `machine.normsettings.ants_scrf = 1` (read with h5py by the reviewer, 2026-12-03). It appends one more SyN stage after the whole-brain SyN (and after the slab stage, when present) in the same `antsRegistration` call. Fixed = template, so the mask is the template's `secondstepmask.nii` on the fixed side; the moving mask is the slab mask or none. Transform and metrics as the main SyN stage (`SyN[0.3,4,3]` for the SyN strategy, same channels and weights); schedule convergence `[200x50x10x0,1e-6,7]`, shrink `4x4x2x1`, smoothing `2x2x1x1vox` (BSplineSyN strategy: `[100x70x50x20,1e-6,7]`, `6x4x2x1`, `2x2x1x0vox`). The methods text says the SyN was followed by stages focused on the subcortical mask, citing Schönecker et al. (2009).

**Ours (implemented 2026-12-03, work package 2 of §15; normative text in `04` §5.2a):** an option of the `ants_syn` method (`04` §5.1), `RunOptions.ants_scrf` / `DBSLOC_ANTS_SCRF`, recorded in the normalization method log (`ants_scrf`, `scrf_mask`, `scrf_mask_sha256`, `mask_source`) and compared by the approved-output check of `04` §5.5 when the run sets the option (unset = not requested, the approved outputs are kept). It stays off by default and is an opt-in for Lead-DBS-like runs (owner decision 2026-12-03, after the cohort below). Stage list rigid, affine, SyN (whole brain, mask off), SyN (coarse mask on, our channels and metric of `04` §5.2, Lead-DBS's refine schedule kept in millimetres, so on our 1 mm grid `2x2x1x1` / `1x1x0.5x0.5vox`, `04` §5.2a step 3), on both backends; the coarse mask is resolved as in §3.3a. Acceptance of our mask here: the cohort result with our mask stays within the D9 rule of the result with Lead-DBS's mask. Acceptance: Lead-Tutor cohort with and without the option (D9 rule of `04` §5.2, `scripts/leadtutor_cohort.py compare`). **Result:** Lead-Tutor cohort (2026-12-03, `docs/PHASE_HISTORY.md` 2026-12-03 (e)): with the refine the cohort fails the D9 rule — mean error +0.263 mm (wgpu 1.151 → 1.414 mm), 9 of 10 subjects worse, ANTs the same; the diagnosis found no engine fault (the field changes only within about 15 mm of the mask, forward and inverse consistent): the refine pays off only on top of a Lead-DBS-style Mattes MI whole-brain stage (4-subject check), not on our CC whole-brain SyN. The comparison against Lead-DBS's ANTs call on the same inputs has not run.

---

## 13. Performance targets

Per Lead-Tutor subject, release build, the reference machine of `04` §5.4 (Intel Arc 140V, Vulkan):

- `wgpu`: the whole stage (box and mask sampling, registration S1–S3, outputs of §5, PNGs) at most **60 s** median, registration at most **30 s**; at least **5×** faster than the `ants` backend on the same machine and inputs.
- CPU engine: not slower than the `ants` backend.
- `ants`: no target (reference); `reg_timings` recorded either way.

---

## 14. Acceptance criteria and tests

**Primary reference: open-DBS.** The open-DBS dataset (Science Data Bank, doi:10.57760/sciencedb.26302, CC0, per-file download with MD5 checksums and no account; also OpenNeuro ds005849) holds 14 STN-DBS Parkinson patients: `ses-preop` (T1w, TSE T2w, FLAIR, QSM, SNAP angiography), `ses-postop01m` (T1w, coronal and transversal TSE T2w, QSM, CT), some subjects also later sessions, and `derivatives/leaddbs/sub-DBSxx` with Lead-DBS's coregistration (CT with ANTs, T2w with SPM), normalization, brain-shift correction (method log `Coarse mask (Schönecker 2008)`) and reconstruction. It is the primary real Lead-DBS reference for brain-shift correction, for the CT path and for the post-op MRI path. The data are not committed; they live outside the repository on the development PC (the aihub cluster has no internet access, so data reach it only by copying). The Lead-DBS re-runs of A10 need MATLAB and run on the development PC; the comparisons can run on either machine. Tests read the folder from `DBSLOC_OPENDBS_DIR` and skip when it is unset. Checks on it use Lead-DBS's own coregistered images and normalization from the derivative folder, so they isolate the brain-shift step; the spread of the pass rule comes from two harness runs (below) of Lead-DBS on the same subject with two seeds, because the shipped result is a single run.

**Second reference: MATLAB harness.** No Lead-DBS brain-shift output exists in the Lead-Tutor data (searched 2026-12-03), so references are produced by a harness, `scripts/leaddbs_scrf_reference.py` (new, development tool, not shipped). It builds, per subject, a Lead-DBS derivative folder from **our** coregistered CT, anchor and final normalization (made after the `ants_scrf` work package, §15), runs Lead-DBS's brain-shift step in automatic mode through `matlab -batch` for each mask choice, and collects `instore`, `converted`, the `brainshift/anat/` images and the timings. Sharing the inputs isolates the brain-shift step from coregistration and normalization differences.

Harness requirements (found in the Lead-DBS source):

- The preparation function is local to `ea_compute_scrf.m`, so the harness drives the window function `ea_subcorticalrefine` with `options.autobrainshift = 1` and `options.d2.write = 0`, `options.d3.write = 0` (otherwise the window waits for the user).
- SPM12 and the Lead-DBS checkout on the MATLAB path.
- The normalization method log's `method` string must not contain "affine", so that Lead-DBS resolves the transforms to `…ants.nii.gz`; our normalization (any backend, including `wgpu`) is written under those names as the forward and inverse ITK displacement-field transforms Lead-DBS reads.
- Seeds: Lead-DBS passes no `--random-seed` (§2.3); the harness sets `ANTS_RANDOM_SEED=20260910` (our seed) for the reference run and a second value for the spread run.
- Machine: the local MATLAB R2026a (owner decision 2026-12-03); subjects run one after another, MATLAB's `maxNumCompThreads` and ANTs's `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS` capped at about half the logical cores, because the machine is in use. The compute cluster has no MATLAB.

Data: open-DBS (CT and post-op MRI), the ten Lead-Tutor subjects (CT), and a synthetic phantom with a known affine shift inside the fine mask.

**Metric.** Per subject and mask choice, over the voxel centres `p` inside the fine mask (the coarse mask with `coarse`, the box with `none`) in anchor space and at the subject's reconstructed contacts: `d(p)` = length of `M_ours · p − M_ref · p`; the **spread** `s(p)` = length of `M_ref(seed 1) · p − M_ref(seed 2) · p`; the correction size (length of `M_ref · p − p`) for scale.

**Pass rule** (owner decision 2026-12-08; replaces the provisional floors 0.05 / 0.10 mm of 2026-12-03 and 2026-12-07): per subject, modality and mask choice, our distance to the ANTs result on the same inputs is at most max(the subject's largest pairwise distance between 7 ANTs runs, 5 seeds at 1 thread and 2 runs at 4 threads; the pooled P95 of those pair distances for the modality), separately for the mean over the mask voxels and the maximum at the contacts. Pooled P95 floors: post-op CT `coarse` **0.13 mm** over the mask and **0.13 mm** at the contacts; post-op MRI `coarse` **0.07 / 0.07 mm**. **CT `coarse_fine`: no parity floor**; its distances are reported only (the ANTs spread there is as large as the correction, §3.9, *Thresholds* below). Post-op MRI `coarse_fine` has no measured spread yet (open question, §16).

| # | Check | Pass |
|---|---|---|
| A0 | box grid | our box dimensions, origin and chosen schedule equal Lead-DBS's, every subject |
| A1a | our `ants` argv on Lead-DBS's own `brainshift/anat/` images and masks, same seed | near-exact: max `d` ≤ 0.01 mm (identical up to `float` rounding when the ANTs versions match) |
| A1b | `ants` backend with our preparation (§3.2–§3.4) | pass rule |
| A2 | `wgpu` and CPU engine | pass rule |
| A3 | repeated initialiser | bundled ANTs on one subject with `--verbose 1`, the argv of §2.3 with one and with two initialiser options: confirms that the translation acts twice (§2.3) |
| A4 | histogram matching (G2) | our matched moving image equals ITK's `HistogramMatchingImageFilter` output (256 levels, 12 points, mean threshold) to 1e-5 on the box images; the ANTs on / off difference is reported |
| A5 | conversion | `M` from our reading of the reference `instore` equals the reference `converted` to 1e-6; Lead-DBS's conversion of our `instore` equals our `converted` to 1e-6 |
| A6 | control: fixed-mask-only S3 / S4 | reported only (size of the G1 effect) |
| A7 | phantom | known affine recovered to ≤ 0.05 mm (mean `d` over the fine mask), every backend |
| A8 | end to end | Lead-Tutor scores of the harness's Lead-DBS-corrected coordinates and of ours compared with the D9 rule (`scripts/leadtutor_cohort.py compare --from-scores`); the expert localizations are assumed to be brain-shift corrected (owner assumption, unconfirmed), so both are also reported against the uncorrected run |
| A9 | performance | §13 |
| A10 | open-DBS, CT and post-op MRI | our `ants` argv on the derivative's `brainshift/anat/` images: near-exact as A1a against a harness re-run, and within the pass rule against the shipped transform; our full stage (`ants`, `wgpu`, CPU engine) on the derivative's coregistration and normalization: pass rule against the shipped transform; both modalities, every subject with a brain-shift result |
| A11 | own masks (§3.3a) | the stage with our masks against the stage with Lead-DBS's masks, same engine, on open-DBS and Lead-Tutor: pass rule as A1b; Dice, volume, bounding box and centroid of our masks reported against Lead-DBS's |

**Result A11 (2026-12-07, Lead-Tutor only; open-DBS not run, no MATLAB seed spread yet).** The ten Lead-Tutor subjects (CT), our pipeline up to normalize, the stage once with Lead-DBS's masks and once with ours, same engine. Masks: Dice 0.874 coarse (320.6 ml against 323.9 ml), 0.829 fine (49.5 ml against 53.5 ml). Distance `d` (mean over Lead-DBS's mask voxels / max at the contacts): `coarse` on wgpu 0.07–0.21 mm (median 0.15) / 0.05–0.23 mm (median 0.12), on ANTs 0.11–0.19 / 0.09–0.27 mm, against a correction of 0.27–1.85 mm (median 0.77); `coarse_fine` on wgpu 0.46–1.72 mm (median 0.71) / 0.44–1.44 mm (median 0.76), as large as its correction (0.53–2.06 mm). For scale, the engine difference with Lead-DBS's masks (wgpu against ANTs, `coarse`) is 0.03–0.10 / 0.03–0.09 mm. Summary: `coarse` median 0.15 mm over the mask, at most 0.27 mm at the contacts; `coarse_fine` median 0.71 mm, at most 1.72 mm over the mask. With the provisional floors standing in for the missing spread, **no subject passes** (`coarse` is about three times the engine difference, `coarse_fine` far outside). Owner decisions 2026-12-07: A11 is reported, not a merge blocker; the floors 0.05 / 0.10 mm stay, provisional until the MATLAB harness measures Lead-DBS's own run-to-run spread; `coarse_fine` is withdrawn with our masks (§3.3a *Fine step*); the user guide says that results meant to match Lead-DBS need Lead-DBS's masks.

**Thresholds and spread (2026-12-08; owner decisions §16).** Bundled ANTs 2.6.5 and the FastWarp engine (wgpu, Intel Arc 140V) on the box images the stage writes, Lead-DBS's masks, Lead-DBS's argv of §2.3; 12 usable CTs (open-DBS DBS01, DBS03, the ten Lead-Tutor subjects), the open-DBS CT DBS02 and the post-op T1w of open-DBS DBS01–DBS03; 418 registrations. Lead-Tutor values are given pooled only.

- ANTs pair distances, pooled (mean over the mask / maximum at the contacts): CT `coarse` (252 pairs) P50 0.072 / 0.059, P95 0.131 / 0.129, maximum 0.182 / 0.180 mm; MRI `coarse` (63 pairs) P50 0.023 / 0.020, P95 0.066 / 0.068, maximum 0.073 / 0.071 mm; CT `coarse_fine` without diverged runs (204 pairs) P50 0.65 / 0.66, P95 1.47 / 1.82, maximum 1.89 / 2.64 mm.
- wgpu against ANTs (seed 1, `coarse`) under the pass rule: 12 of 12 CT and 3 of 3 MRI pass (the subject's largest spread alone: 11 of 12 CT; the pooled P95 alone: 11 of 12 CT).
- CT `coarse_fine`: 15 of 166 runs diverged (median distance to the subject's other runs above 3 mm); 8 of 12 CT subjects have at least one diverged or failed run in either engine.
- Start guess: identity against the doubled centre of mass changes the `coarse` result by 0.011–0.106 mm (ANTs) and 0.006–0.145 mm (wgpu), and the CT fine step diverges with either start (3 of 24 identity runs, 12 of 142 doubled-start runs).
- CT signal check, fine-step guard and result limits: the measures and their separation in §3.9.

open-DBS per subject (CT on Lead-DBS's coregistration and normalization; MRI on our coregistration of the post-op T1w and Lead-DBS's normalization):

| Subject | Image | CT zero voxels in the coarse mask | ANTs spread `coarse`, largest pair (mask / contacts, mm) | wgpu vs ANTs `coarse` (mask / contacts, mm) | Pass rule `coarse` | ANTs spread `coarse_fine`, largest pair (mask / contacts, mm) | wgpu vs ANTs `coarse_fine` (mask / contacts, mm) |
|---|---|---|---|---|---|---|---|
| DBS01 | CT | 0.35 % | 0.09 / 0.10 | 0.062 / 0.059 | pass | 0.58 / 0.61 | 0.33 / 0.31 (reported) |
| DBS03 | CT | 0.36 % | 0.12 / 0.09 | 0.075 / 0.048 | pass | 1.65 / 1.46 | 0.94 / 0.90 (reported) |
| DBS02 | CT | 61.27 % | – (every run diverged, correction 52–78 mm, scales 0.86–1.14) | – | stopped by the CT check (§3.9) | – | – |
| DBS01 | MRI | – | 0.07 / 0.07 | 0.023 / 0.020 | pass | not measured | – |
| DBS02 | MRI | – | 0.05 / 0.04 | 0.027 / 0.030 | pass | not measured | – |
| DBS03 | MRI | – | 0.02 / 0.02 | 0.017 / 0.019 | pass | not measured | – |

**Result A11 on open-DBS (2026-12-08; DBS01–DBS03, the 3 of 14 subjects on disk).** Our masks against Lead-DBS's, same engine, distance `d` mean over Lead-DBS's mask / maximum at Lead-DBS's contacts (`reco.native`), and the correction with Lead-DBS's masks:

| Subject | Image | `coarse` wgpu | `coarse` ANTs | `coarse_fine` wgpu | `coarse_fine` ANTs | correction `coarse` |
|---|---|---|---|---|---|---|
| DBS01 | CT | 0.23 / 0.17 | 0.12 / 0.08 | 1.41 / 1.15 | 0.63 / 0.52 | 0.39–0.42 |
| DBS03 | CT | 0.13 / 0.08 | 0.15 / 0.16 | 1.09 / 1.06 | 0.82 / 0.64 | 0.62–0.64 |
| DBS01 | MRI | 0.12 / 0.13 | 0.10 / 0.11 | 0.22 / 0.14 | 0.20 / 0.12 | 0.33–0.34 |
| DBS02 | MRI | 0.09 / 0.12 | 0.08 / 0.10 | 0.17 / 0.18 | 0.28 / 0.21 | 0.35–0.36 |
| DBS03 | MRI | 0.12 / 0.13 | 0.11 / 0.12 | 0.16 / 0.14 | 0.17 / 0.12 | 0.43–0.44 |

DBS02 CT diverged with both mask sets and both engines (excluded; the CT check of §3.9 now stops it). With the floors of the 2026-12-08 rule, CT `coarse` lies at or near the limit (0.12–0.23 mm against 0.13 mm) and MRI `coarse` above it (0.08–0.12 mm against 0.07 mm). Against Lead-DBS's shipped transform (A10-style, CT `coarse`): with Lead-DBS's masks 0.07–0.11 mm over the mask / 0.07–0.12 mm at the contacts, with ours 0.13–0.17 / 0.09–0.15 mm, for a shipped correction of 0.43–0.68 mm. On CT, `coarse_fine` differs between wgpu and ANTs by 0.63–0.98 mm even with Lead-DBS's masks, so its A11 failure is not caused by the masks alone.

**Tests** (Rust unit and driver tests unless noted): checks of §3.9 (2026-12-08): the zero fraction inside the coarse mask only, the CT check error and override, singular values, the fine-step guard on a normal, a scale-type and a translation-type fine step, the result limits on a large shift and a large scale, the result check keeping the coarse result unless the override asks, the ANTs two-call argv at plan level, the review reading the recorded checks, `KeepFine` reaching only the brain-shift gate, the review's *Use the fine result* answering the waiting run, the card's CT hint and override, the methods-text sentences; and tone map at −1, 0, 40, 79.9, 80, 690, 1299.9, 1300, 3000 HU, applied before resampling; ITK ↔ `M` conversion against a hand-computed case with a non-zero centre; `instore` layout and variable names (G4); box grid rule of §2.2 step 1 on hand-made corner sets, including a box on each side of the 256-voxel schedule threshold, and the schedule recorded in the method log; box from a synthetic normalization (identity, scaled, rotated); 4th-degree B-spline anchor sampling against SPM values (G5); histogram matching against ITK fixtures (G2); mask sampling (nearest neighbour, empty-mask error); stage list per mask choice and the doubled initialiser; method log keys and the Lead-DBS `method` strings in both directions; activation rules of §6 (gate on approve and reject, gate off, `apply_approval`, invalidation removes `scrf.mat`, a change outside a run invalidates `reconstruct`, the `reconstruct` lock fingerprints `scrf.mat`); off by default (`skip:brainshift: off (enable with --brainshift or the GUI setting)`), `--brainshift` and `--stages brainshift` enable it, `--no-brainshift` is gone; mask resolution of §3.3a (folder set with masks → `"leaddbs"`, folder set without masks → note and `"dbsloc"`, no folder → `"dbsloc"`), also for `ants_scrf`; the mask generator reproduces the content of the shipped files (pytest, slow; skipped when the download fails, failed instead with `DBSLOC_REQUIRE_MASSP=1`, which the full CI tier sets); the shipped masks resolve without a Lead-DBS folder and cover both STN (Rust); the synthetic end-to-end test runs again without a Lead-DBS folder (`mask_source` `"dbsloc"`); a Lead-DBS fixture folder (`scrf.mat`, `approval: 0`) is applied with the note; `reconstruct` writes `scrf` = `M · native`, warps from it, drops a stale `scrf` block and writes `meta.brainshift`; the template path reads the `rec-brainshift` MR (end-to-end on open-DBS, skipped without `DBSLOC_OPENDBS_DIR`); `.mat` twin `scrf` block; `vat` uses the `scrf` frame; GUI step list contains brainshift between normalize and reconstruct; methods text paragraph and references; every message of §11; run options parse `brainshift` and `brainshift_mask`; the removed `DBSLOC_SCRF_*` variables have no effect; synthetic end-to-end test (pytest, `tests/test_e2e_synthetic*.py`) with the stage requested.

---

## 15. Work packages, in order (owner decision 2026-12-03)

1. **Subtree pull** of upstream FastWarp `main` into `fastwarp/` (`docs/LICENSING.md` *The fastwarp subtree*).
2. **Own subcortical masks** (§3.3a: generator, AHEAD structures, shipped files, licence entries) and **`ants_scrf` in normalize** (§12) with the Lead-Tutor cohort validation. Status 2026-12-03: `ants_scrf` implemented (`04` §5.2a); the cohort failed the D9 rule (§12), so it stays off by default as an opt-in. Own masks implemented 2026-12-07 (§3.3a); check A11 in §14 not passed on Lead-Tutor (`coarse` 0.15 mm, `coarse_fine` 0.71 mm median distance to the stage with Lead-DBS's masks); owner decisions of the same day: A11 reported, not a merge blocker, `coarse_fine` only with Lead-DBS's masks (§16).
3. **Engine gaps upstream in FastWarp** (upstream-first rule, `AGENTS.md` §9 rule 9, `docs/LICENSING.md`): G1 moving mask in linear stages, G2 histogram matching, G4 float ITK `.mat` writer (and G5 if it goes into the engine), with ITK fixtures, docs and changelog; then another subtree pull.
4. **Brain-shift correction and MATLAB references:** stage body, outputs, activation, records, errors, methods text, removal of the debug path (§10), names in `derivatives.rs`, downstream use (§7), GUI step and review (§9); the open-DBS checks and the reference harness with the parity checks (§14), the harness run on the normalization of step 2, with a result report under `docs/`. Specs `00`, `01`, `03`, `05`, `12` are updated to "implemented" with it. Status 2026-12-05: first part implemented (everything of this item except the GUI step and review of §9 and the harness and parity checks of §14), checked with unit tests and a synthetic end-to-end test (`tests/test_e2e_brainshift_synthetic.py`). Differences from this spec in the first part: the masks are sampled from the template straight onto the box grid through the inverse normalization (one nearest-neighbour step instead of anchor grid, then box); every preparation step runs again at each compute (no reuse of prepared images, §2.2 step 5); the standalone viewer (`dbs-localizer checkreg`) keeps the switch in step on approve and reject but does not invalidate `reconstruct` itself; the next run reruns an approved `reconstruct` whose `meta.brainshift` no longer matches the switch (§8.1), and the stale-state warning of §7.2 covers readers in between; of the readers of §7.2 only `vat` logs the stale-state warning so far (3D scene and `.mat` export not yet). **Second part, 2026-12-05: GUI step and review (§9).** The step card and the review of §9 are in `crates/dbsloc-ui` (`StageSettings.run_brainshift`, `brainshift_mask`, `BrainshiftMaskChoice`, readiness `has_brainshift` / `brainshift_review`) and `crates/dbsloc-app` (`panels.rs` card options, `review.rs` brainshift controls, `app.rs` run options); *Compute again with this mask* is a new review answer `ReviewOutcome::Recompute(mask)`: the gate returns `GateError::Recompute`, the stage removes the switch and runs its body again with the mask (`brainshift::compute_once` in a loop), writes new slides and asks again; the review after a run (`prepare_review` for `Stage::Brainshift`) shows the same slides, shift and mask without *Compute again*. Stale-state warnings of §7.2 now also in `visualize` (log), the application's 3D Viewer (a warning above the scene: "The leads shown are out of date: … Run Reconstruct again.") and the `.mat` export after a remap of Refine normalization (`reco_remap.rs`; orientation and manual correction already warn through `sync_scrf_block`). Choices: §16 *GUI choices (2026-12-05)*. **Follow-up, 2026-12-08 (owner decisions §16):** the checks of §3.9 (CT signal check with override, result limits, fine-step guard with override), the ANTs `coarse_fine` as two calls (§3.6), the GUI hint and overrides (§9), the run options (§10), the pass rule and the threshold measurements (§14); the PR #70 leftovers: the early `E_SCRF_fine` check counts an approved brain-shift result as kept only when no earlier stage of the same run would rerun and invalidate it, and runs only after the plan succeeded, so a plan error is reported first. Real runs (release runner, open-DBS, Lead-DBS's coregistration, normalization and masks): DBS02 CT stops with `E_SCRF_moving` (61.3 %), and with the override with `E_SCRF_limits` (73.1 mm, scales 0.802–1.118); DBS01 CT passes with `coarse` (wgpu: shift 0.42 mm mean, 0.85 mm max) and `coarse_fine` (wgpu: 1.08 / 2.80 mm, guard 0.92 mm and 7.5 %, kept; ANTs, two calls: 0.84 / 1.47 mm, guard 0.72 mm and 2.6 %, kept).

---

## 16. Owner decisions and open questions

**Owner decisions (2026-12-03).**

| Topic | Decision |
|---|---|
| Mask files | Own coarse and fine masks built from the full AHEAD atlas and the shipped template brain mask cut by fitted planes and ellipsoids, margins fitted by Dice; A11 decides if Dice stays low (§3.3a, former O4 and O5), and Lead-DBS's masks when a Lead-DBS folder is set; `mask_source` in the method log. Lead-DBS's mask files are not shipped: they come from its data package, which holds no licence file, and Lead-DBS's `LICENSE.md` grants its atlas terms only to "the standard space atlases" and its template notice only to the MNI template files. (Decides the former O4 and supersedes the earlier "read from the installation only".) Implemented 2026-12-07: no single "full AHEAD atlas" covers thalamus and striatum, so the masks are built from three sources, the AHEAD masks shipped for the viewer (GPe, GPi, STN, red nucleus, substantia nigra), the MASSP 2.0 maps (thalamus, caudate, putamen, accumbens; CC BY 4.0) and the template brain mask (§3.3a). |
| Default | Brain-shift correction off by default, as Lead-DBS's GUI; when on, it needs the review (§6, §10). |
| Review gate off | The correction is applied unreviewed, the same rule as for coreg and normalize (§6). |
| Mask choice | `RunOptions.brainshift_mask` only, no CLI flag (§10). |
| Manual nudging | Later version; out of scope here (§9). |
| Post-op MRI data | open-DBS (§14), not committed, path from `DBSLOC_OPENDBS_DIR`; the data live on the aihub cluster (Linux), where A10 runs. |
| Lead-Tutor experts | Assumed brain-shift corrected (unconfirmed); A8 reads the scores with that in mind. |
| `ants_scrf` | Build it. After the cohort (2026-12-03, §12: D9 fail, mean +0.263 mm, 9 of 10 worse, ANTs the same) it stays off by default, an opt-in for Lead-DBS-like runs; it helps only on top of a Lead-DBS-style MI whole-brain stage. Lead-DBS's default is on. |
| Order | Subtree pull → `ants_scrf` + cohort → engine gaps upstream → brain-shift correction + MATLAB references (§15). |
| Reference harness | Local MATLAB R2026a with Lead-DBS, serial runs, about half the cores; not on the cluster (§14). |
| CLI switch (O1) | `--brainshift` replaces `--no-brainshift`; `--stages` naming `brainshift` also enables it; otherwise the body skips (§10). |
| `ants_scrf` masks (O2) | The coarse mask is always available (§3.3a), so `ants_scrf` never skips for a missing mask; the earlier fallback (warning, `"unavailable"`) is no longer needed (§12). |
| Pass-rule floor (O3) | max(spread, 0.05 mm) at the mask voxels, max(spread, 0.10 mm) at the contacts (§14). |

**Owner decisions (2026-12-07, pull request of the own masks).**

| Topic | Decision |
|---|---|
| Fine step | With our masks (`mask_source` `"dbsloc"`) only the coarse step is offered; `coarse_fine` needs Lead-DBS's masks (Lead-DBS folder set, `mask_source` `"leaddbs"`). The stage fails early with `E_SCRF_fine` naming the fix, and the GUI disables the choice with a hint (§3.3a). The program does not download Lead-DBS's masks (§3.3a: no pinned source, no stated licence). |
| Thalamus and striatum source | MASSP 2.0 Lifespan Probabilistic Atlas (Bazin et al. 2024, Figshare record under CC BY 4.0, checked 2026-12-07) is accepted, because no AHEAD release has thalamus and striatum masks. |
| A11 | Reported, not a merge blocker; the floors 0.05 / 0.10 mm stay, provisional until the MATLAB harness measures Lead-DBS's run-to-run spread (§14). |
| Shape fit | Fitting the 20 shape parameters (ten per mask) to Lead-DBS's masks by Dice, with no voxel copied, is approved (both programs GPL-3; `NOTICE` credits Lead-DBS; `docs/LICENSING.md`). |
| Mask source in the GUI | The card and the review name the set of masks in use and what it is built from (§3.3a *Naming the set*); the methods text cites AHEAD and MASSP 2.0 for our masks (§8.3). |

**GUI choices (2026-12-05, made with the GUI part; accepted by the owner 2026-12-07).**

| Topic | Choice |
|---|---|
| *Compute again* after a run | Offered only while a run waits at the gate (the stage body runs inside the run). In a review opened later from the card the mask choice and the button are disabled, with a tooltip: choose the mask on the card and run the step again. |
| Mask after *Compute again* | The chosen mask is also stored as the card's setting, so the next run's approved-output check (§10) agrees with the recomputed result. |
| Decisions before *Compute again* | Slide decisions already made in that review are dropped with the old slides; the recomputed result starts unreviewed. |
| *Select all steps* | Leaves the brain-shift step unticked (off by default, §16 *Default*); *Clear selection* unticks it. |
| Masks folder | The card shows the *Lead-DBS atlases directory* of the Visualize step (the same setting): when it holds Lead-DBS's masks they are used, otherwise the program's own (§3.3a, since 2026-12-07); a line below the mask choice names the set in use (§3.3a *Naming the set*). |
| Guided mode | Has no brain-shift step. |
| Upstream warnings | An unreviewed or rejected brain-shift review does not warn on later cards: an unapproved correction is not applied (§6). |
| Reject text | Shown under the review controls and, after a rejection, in the review result and the Output panel. |
| Missing masks | With the step selected and runnable and no brain-shift result yet (a rerun over a result is checked by the stage itself), a mask file the chosen mask needs and the program cannot find (no Lead-DBS atlases directory with them and the program's own file missing, that is an incomplete installation) is a run blocker in *Before this run can start* and a warning on the card; the mask *No mask (whole box)* needs no file (with a post-op CT the stage samples the coarse mask file for the CT signal check of §3.9 when it exists, and skips that check with the warning `dbsloc: warning: brainshift: the coarse mask <path> is missing, so the CT signal check is skipped; the mask none needs no mask file otherwise` when it is missing, or `… cannot be used for the CT signal check (<reason>), so the check is skipped; …` when it is unreadable or empty inside the box; the GUI readiness check is unchanged). *Coarse, then fine subcortical mask* with the program's own masks is a blocker and a card warning of the same kind (§3.3a *Fine step*). |
| 3D Viewer warning | Shown above the scene when `reconstruction_matches_switch` fails for the scene's subject; the wording is the GUI's ("The leads shown are out of date: <reason>. Run Reconstruct again."), not the log line of §7.2. |

**Owner decisions (2026-12-08, brain-shift follow-up; numbers in §14 *Thresholds and spread*).**

| Topic | Decision |
|---|---|
| CT signal check | Post-op CT only: after the tone map, more than 5 % zero voxels inside the coarse mask stops the stage with `E_SCRF_moving`; the user override `brainshift_override_ct_check` lets it continue (§3.9 item 1). |
| Fine-step guard | `coarse_fine` only: the fine step is rejected when its mean displacement of the fine mask against the coarse result exceeds 2.5 mm or the largest |σ − 1| of `M_cf · M_c⁻¹` exceeds 12 %; then the coarse result is kept, recorded in the method log and the methods text, with a warning; the override `brainshift_override_fine_guard` forces the fine result (§3.9 item 3). |
| Result limits | On the coarse (S3) result, for `coarse` and `coarse_fine`: a shift above 10 mm (maximum over the coarse mask) or a singular value outside 0.9–1.1 is the error `E_SCRF_limits`; no override (§3.9 item 2). |
| Start guess | Unchanged: Lead-DBS's doubled centre of mass (§3.9 item 4). |
| Overrides | A control in the GUI and the run options / runner JSON fields; no CLI flag; the stage outputs record that an override was used (`overrides`, §8.2). The fine override is the review's *Use the fine result*; the CT override is a checkbox on the card, because the check stops the stage before a review exists (§9). |
| GUI hint | Post-op CT with `coarse_fine`: a warning that ANTs itself spreads up to about 2 mm from run to run there; the choice stays (§3.9 item 5). |
| ANTs backend | `coarse_fine` runs as two calls, the `coarse` argv, then the fine stage from its result (§3.6, a documented deviation from Lead-DBS's single call). |
| Pass rule | our-vs-ANTs distance ≤ max(the subject's largest pairwise ANTs distance over 5 seeds at 1 thread + 2 runs at 4 threads, the pooled P95); pooled P95 CT `coarse` 0.13 / 0.13 mm, post-op MRI `coarse` 0.07 / 0.07 mm; CT `coarse_fine` without a parity floor, reported only (§14). |
| PR #70 leftovers | The early `E_SCRF_fine` check treats an approved brain-shift result as kept only when no earlier stage of the same run would rerun and invalidate it; a plan error is reported before `E_SCRF_fine` (§3.3a). |
| Reporting | §14 gives pooled numbers and open-DBS rows per subject; Lead-Tutor numbers are pooled only. |

**Owner decision (2026-12-10): optional stable fine step.**

| Topic | Decision |
|---|---|
| Option | `RunOptions.brainshift_stable_fine` (bool, `false` by default, a missing JSON key means false), environment variable `DBSLOC_BRAINSHIFT_STABLE_FINE` (`RUN_OPTION_ENV`), the GUI checkbox *More stable fine step (differs from Lead-DBS)* on the brain-shift card; no CLI flag, not exposed by the server API; `--plan` lists it. The GUI does not save it: a new session starts with it off, and turning it on needs the confirmation window each time. |
| What it changes | Only S4 (masked affine inside the fine mask), and only with the mask `coarse_fine` (the option has no effect with another mask, the checkbox is greyed out unless `coarse_fine` is chosen and is cleared when the mask changes). S4 runs `[250x100x0,1e-6,10]`, shrink `4x2x1`, smoothing `2x1x1vox`, for both box sizes, instead of the schedule of §2.3. S1–S3 are unchanged. Both backends (ANTs argv, in-process recipe) use the same values. |
| Why | Open-DBS, 11 post-op CTs: spread between repeated runs P95 1.63 → 0.59 mm (ANTs) and 1.42 → 0.68 mm (GPU); diverged runs 12 of 154 → 0 of 66. At shrink 12 / 8 the fine mask leaves only a few hundred samples, so the optimiser can jump to a false optimum (research note `opendbs11_2026-12-09.md`; FastWarp `docs/guide/recipes.md`). |
| Trade-off | Not identical to Lead-DBS's schedule; not checked against Lead-DBS's expert localizations; the schedule for the small box (§2.3) was not measured. The default stays Lead-DBS's schedule. The GUI says so in a confirmation window (*Turn on* / *Cancel*) before the option turns on; turning it off needs no window. |
| Record | The method log's `schedule` carries `fine_schedule` (`lead_dbs` or `stable`) and, for `stable`, `fine_step` with the three values; the review lists *Fine step computed with the more stable schedule, which differs from Lead-DBS's.* The methods text names the schedule as the *Methods text* row below describes. |
| Lock | One way, like `brainshift_override_fine_guard` (§8.1): an approved result with the Lead-DBS schedule runs again when the run asks for the stable step with `coarse_fine`; an approved result made with the stable step is kept when the option is off or unset. A record without `fine_schedule` counts as `lead_dbs`. |
| Limits | The fine-step guard limits (2.5 mm, 12 %, §3.9) were measured with the Lead-DBS schedule only; they were not measured again for the stable step. |
| Methods text | Says the result differs from the Lead-DBS procedure only when the fine result was applied; when the fine step was rejected or dropped, it says the stable schedule was computed but not used. |
| Review of the mask | Switching the mask in the review (`Compute again`) keeps the option as the run was started: the stable step applies after the switch to `coarse_fine` only when the run asked for it (the GUI asks only with `coarse_fine` chosen and clears the option whenever the mask leaves `coarse_fine`, so it never returns without a new confirmation). |

**Open questions.** (1) Post-op MRI `coarse_fine`: no ANTs spread was measured, so the pass rule has no floor for it (§14). (2) The pass rule against Lead-DBS's own results (A1b, A10, A11) still needs Lead-DBS's run-to-run spread from the MATLAB harness; until then the ANTs spread above stands in.

---

## 17. References

- Schönecker T, Kupsch A, Kühn AA, Schneider G-H, Hoffmann K-T (2009) Automated optimization of subcortical cerebral MR imaging–atlas coregistration for improved postoperative electrode localization in deep brain stimulation. *AJNR Am J Neuroradiol* 30(10):1914–1921. doi:10.3174/ajnr.A1741.
- Horn A, Kühn AA (2015) Lead-DBS: a toolbox for deep brain stimulation electrode localizations and visualizations. *NeuroImage* 107:127–135. doi:10.1016/j.neuroimage.2014.12.002.
- Horn A, Li N, Dembek TA, et al. (2019) Lead-DBS v2: towards a comprehensive pipeline for deep brain stimulation imaging. *NeuroImage* 184:293–316. doi:10.1016/j.neuroimage.2018.08.068.
- Avants BB, Tustison NJ, Song G, Cook PA, Klein A, Gee JC (2011) A reproducible evaluation of ANTs similarity metric performance in brain image registration. *NeuroImage* 54(3):2033–2044. doi:10.1016/j.neuroimage.2010.09.025.
- Mattes D, Haynor DR, Vesselle H, Lewellen TK, Eubank W (2003) PET-CT image registration in the chest using free-form deformations. *IEEE Trans Med Imaging* 22(1):120–128. doi:10.1109/TMI.2003.809072.

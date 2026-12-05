# 19 — Refine normalization (WarpDrive-compatible manual refinement)

**Status:** normative draft (2026-12-03, owner request and decisions of the same date, §17); **partly implemented** (2026-12-05): work package 4, the pipeline core (`crates/dbsloc-pipeline/src/norm_refine.rs`: record, fit, composites, `desc-automatic`, images, method log, stage `refine`, locks, invalidation, re-application in `normalize`, methods text), and the minimal `dbsloc norm refine [--revert]` of §10.1; work package 5 (2026-12-05), the reconstruction remap of §8 (`crates/dbsloc-pipeline/src/reco_remap.rs`), with the normalize review note of §7.2; work package 7 (2026-12-05), the viewer core of §9.2 (`crates/dbsloc-viz/src/warp_refine_app.rs`, `warp_refine_render.rs`); work packages 6, 8 and 9 (2026-12-05, §16); work package 11 (2026-12-05), the GUI integration of §9.1 and §9.3 (`crates/dbsloc-app/src/refine_norm.rs`: tab, run pause, review *Refine…*, card action, frame switch); Snap (package 10) and packages 12 and 13 are open; differences and open items in §16 and §17. Sources: the Lead-DBS source, read under the owner decision of 2026-12-03 (the project is GPL-3.0-only, so reading it is allowed; no code is copied, behaviour is described in our own words and maths): `ea_runwarpdrive.m`, `ea_autocoord.m`, `helpers/BIDSFetcher.m`, `helpers/ea_legacy2bids.m`, `ext_libs/ANTs/ea_ants_run.m`, `ext_libs/ANTs/ea_ants_apply_transforms.m`, `ea_normalize_ants.m`, `ea_load_reconstruction.m`, `ea_reconstruction2mni.m`, `ea_checkreg.m`; SlicerNetstim (https://github.com/netstim/SlicerNetstim, commit `4e3d55a8ce9eb999e991792269cec85e82b3ee4d` of 2025-11-10, **BSD 3-Clause**, "Copyright (c) 2021, Netstim Berlin"; read, never run, nothing copied): `WarpDrive/` (identical to the copy in Lead-DBS `ext_libs/SlicerNetstim/WarpDrive`), `FiducialRegistrationVariableRBF/` (the field solver; it states that its logic follows plastimatch), `CompositeToGridTransform/` (the bake); Oxenford et al. (2024); Shusharina & Sharp (2012); the engine as of upstream FastWarp `main` at `48543c5` (#88; no landmark or RBF code there, checked 2026-12-03); our pipeline (`crates/dbsloc-pipeline/src/{point_warp,derivatives,locks,invalidate,manual_correction,methods_text}.rs`) and viewers (`crates/dbsloc-viz/src/{refine_app,checkreg_app}.rs`).
**Depends on:** `00` (stages §5.2, methods text §5.3, locks §6, invalidation §6.1), `01` (names §7a), `04` (normalization outputs §2 / §5.1, engines §5.4, approved-output matching §5.5), `05` (reconstruction blocks, point warp §6, manual correction §9a), `08` §11 (viewers), `11` (atlas sets), `12` (`.mat` twin), `18` (brain-shift correction).

---

## 1. Purpose

Automatic normalization (`04`) sometimes misaligns a deep structure by a few millimetres, most often in atrophied brains. Lead-DBS offers *Refine normalization*: after normalization and brain-shift correction, before reconstruction, it opens **WarpDrive** (a 3D Slicer module) in which an expert drags the subject image locally onto the template and atlas outlines; the corrections are turned into a smooth displacement field that is composed with the automatic warp. Oxenford et al. (2024) show better hippocampus Dice in atrophied brains, higher mutual information to the template and more clustered active contacts after refinement.

Wyss DBS Localizer implements the same step natively: the **same maths** as WarpDrive by default (owner decision Q3), the same tools, inside our application and pipeline, faster, with the automatic warp kept for revert and a fold warning WarpDrive lacks. GUI name: **Refine normalization** (Lead-DBS's own label; owner decision Q10). "WarpDrive" appears only in documentation and in the Lead-DBS interchange files.

---

## 2. Lead-DBS behaviour (reference)

### 2.1 Launch and data flow

- Option *Refine normalization* (`options.normalize.refine`) in `ea_autocoord`, run after normalization, brain-shift correction and Check Results, before reconstruction.
- Subjects whose normalization method log `normalization/log/sub-<id>_desc-normmethod.json` has `approval == 1` are skipped unless *overwrite approved* is set; methods other than ANTs, EasyReg, SynthMorph and SPM (case-sensitive substring of `method`) are skipped with a message.
- `.h5` / `.mat` transforms are first converted to dense ITK displacement fields with `antsApplyTransforms -o [<base>ants.nii.gz,1] --float` (forward on the template `t1.nii` grid, inverse on the anchor grid) and the `.h5` is deleted. WarpDrive works only on the pair `normalization/transformations/sub-<id>_from-anchorNative_to-<Space>_desc-ants.nii.gz` / `…_from-<Space>_to-anchorNative_desc-ants.nii.gz`, Lead-DBS's normal normalization format.
- Slicer is started **asynchronously** with a queue of subjects (*Save and Next*); a reconstruction ticked in the same Lead-DBS run proceeds at once with the old warp.

### 2.2 Session

- **Frames.** Default: template fixed, the subject image shown through the warp, the template as a foreground overlay (opacity slider, template picker over the space folder's `*.nii`, window 100 / level 70), atlas models in template space cut by the slice planes. *Inverse*: native image fixed, template and atlas pulled into native space; correction points are carried across (§4.6).
- **Images.** Every pre-op coregistered image of the subject (`iso_T1w`, `ax_T2w`, …); the template is chosen by the digit after "T" in the key (`T2…` → `t2.nii`), else `t1.nii`.
- **Atlas.** The run's atlas set (`options.atlasset`), else *DISTAL Nano*.
- **Hold keys** in slice views: S hides every visible model, T hides the subject image, O shows the automatic warp (corrections detached), each while held. `+` / `=` multiply the radius by 1.2, `-` by 0.8. Right click or Escape cancels a pending tool action.
- **Parameters:** radius 5–50 mm (default 15), stiffness 0–20 (default 0.1), field spacing 0.5–10 mm (default 2), *Auto update*, *Modifiable corrections* (default off).

### 2.3 Tools

A **correction** is a named set of source landmarks, as many target landmarks, and a radius (stored per landmark). Landmarks of all corrections live in two point lists (*source*, *target*); per point: label = correction name, description = radius, *selected* = included. Tool behaviour in §4.3–§4.5.

### 2.4 Saving and approval

- *Harden changes* (default on): every source point is overwritten with its target, so saved corrections become fixed points; `warpdrive/source.json`, `target.json` (Slicer markups JSON) and `info.json` (`atlasNames`, `inverseApplied`) are written; then a second Slicer process bakes the correction into the dense pair, overwriting it without a backup: forward = correction followed by the forward field, sampled on the template `t1.nii` grid; inverse = inverse field followed by the inverted correction (VTK's per-point Newton inverse), sampled on the grid of the displayed native image. The correction grid is interpolated cubically.
- Harden off: only the three JSON files are written; the warp files are untouched and the next session starts from them with the same corrections.
- WarpDrive has a crash-safety save of the two JSON files before every field computation, but it never runs: the parameter it tests (`subjectPath`) is never set (`WarpDrive.py`), so the files are written only on save (quirk q7).
- *Approve Normalization* writes `approval` 0 / 1 into the normalization method log.
- Nothing is re-run afterwards: later applies use the new dense fields; stored reconstructions keep their template coordinates until the reconstruction is saved again (`ea_reconstruction2mni`).
- Segmentations tab: atlas models can be saved as label images to `segmentations_mni` / `segmentations`, which the next ANTs normalization uses as weight-20 channels.

### 2.5 Snap

*Snap* registers the subject image (through the current warp and corrections) to the template with the SyN stage of the SlicerANTs *QuickSyN* preset — mode *Last correction*: both images cropped to the bounding box of the last correction's points enlarged by max(radius, 30) mm; mode *All corrections*: whole image — and moves the target points of the last (or of every) correction through the result; the field is recomputed. *Auto apply* runs Snap after every correction; Undo restores the previous targets.

### 2.6 Quirks (recorded so that parity tests do not chase them)

- q1: the solver builds its system with the radius of the **evaluation** landmark but evaluates the field with the radius of the **centre** (§3.2); identical with equal radii.
- q2: a fixed point placed during a session pins the **automatic** mapping at that point (no "undo current" for fixed points, §4.4).
- q3: hardened sessions lose the real sources; such files cannot be replayed as corrections.
- q4: no fold or invertibility check; the paper lists "swirling" as a limitation.
- q5: Lead-DBS's launcher matches the method string case-sensitively, so a method log written by us (`ants_syn`) is not offered for WarpDrive by Lead-DBS (§10.2).
- q6: in the native frame (*Inverse*) the saved files differ from what the session showed. Before the bake the correction node is inverted, then inverted back before the inverse bake, so the saved forward field is `y ↦ F((id + v)⁻¹(y))` and the saved inverse `x ↦ I(x) + v(I(x))`, while the views showed `I(x + v(x))`: the native-frame field is applied to template points. Ours saves what the view shows (§4.6, §5.1, D10); native-frame parity is checked on the view and the frame switch, not on saved files (§15.2 R6).
- q7: the crash-safety save of the landmark files never runs (§2.4).
- q8: radii are text in the point descriptions: the tools and the `+` / `-` keys write 2 decimals (`%.2f`), the corrections table 1 decimal (`%.01f`), and the solver reads the text. Ours rounds a radius in the same way at the same control, so the fields match.

---

## 3. Field maths (normative, WarpDrive-exact)

### 3.1 Convention

Template frame (default; native frame in §4.6). The correction is a displacement field `u` on template points: the refined forward map is `y ↦ F(y + u(y))`, where `F` is the automatic forward chain (template point → native point, ITK convention of `04` §5.4a). A landmark pair (source `s`, target `t`) asks that the subject content that the automatic warp shows at `s` is shown at `t`: `u(t) ≈ s − t`.

### 3.2 Fit

Landmarks `i = 1…M`: target `t_i`, source `s_i`, radius `ρ_i` (mm), included only; stiffness `λ ≥ 0`.

- Kernel `ψ(d; ρ) = exp(−(d/ρ)²)`.
- Field `u(x) = Σ_l c_l ψ(‖x − t_l‖; ρ_l)`, `c_l ∈ R³`.
- Data `d_j = s_j − t_j`.
- Matrix `G` (M×M): `G_kj = ψ(‖t_k − t_j‖; ρ_k)` (radius of the row landmark, quirk q1).
- System, one per axis with the same matrix: `(GᵀG + λR) c = Gᵀ d`.
- Regulariser (analytic integral of the product of the Laplacians of two Gaussian kernels): `r̄` = mean of the `ρ_i`, `κ = (π/2)^{3/2} / r̄`, `q_ij = ‖t_i − t_j‖² / (ρ_i ρ_j)`; `R_ii = 15κ`, `R_ij = κ · exp(−q_ij/2) · (q_ij² − 10 q_ij + 15)` for `i ≠ j`.
- Solve: SVD pseudo-inverse in `f64` of the M×M matrix (the reference's 3M×3M block-diagonal system has the same singular values three times) that zeroes the singular values below the reference's cutoff. The reference passes `1e-6` to `vnl_svd`, whose positive tolerance is an **absolute** threshold on the singular values (a negative tolerance would be relative to the largest); harness case (a) confirms the rule on a scaled degenerate system (§15.2 R2) and this section follows what it finds. A Cholesky solve may replace the SVD only when the matrix is positive definite, its condition number is below `1e5` and its smallest singular value exceeds the cutoff by a factor of at least `1e3`; otherwise the SVD runs. The reference computes kernel values, matrix sums, regulariser and coefficients in `float32` (only the SVD runs in `f64`); ours computes in `f64`, and §15.2 R1 / R2 account for the difference. The solver report records `M`, the rank, the dropped directions and the condition estimate.
- `M = 0`: `u ≡ 0` (the corrections table is empty or nothing is included).

### 3.3 Evaluation

- **Interaction grid** (what the views show and what Snap starts from): origin and direction of the automatic forward displacement field's grid (template frame; in Lead-DBS the dense field on the `t1.nii` grid) or of the anchor image's grid (native frame; in Lead-DBS the dense inverse field lies on that grid); spacing `s` = the session's *field spacing* (default 2 mm); size per axis `int(n · h / s)` (`n` voxels of spacing `h` in the field's grid, truncated, as WarpDrive); evaluated exactly (all landmarks), with a cutoff at `‖x − t_l‖ > 4ρ_l` (dropped term ≤ 1.2e-7 · ‖c_l‖, below `f32` resolution); displayed with cubic interpolation, as WarpDrive displays its grid. Points that WarpDrive maps through the current correction (undo-current and modifiable corrections, §4.2) are mapped through this grid with cubic interpolation, not through the analytic field, so the landmark lists match the reference.
- **Stored grid** (the composite element, §5): the template grid (native frame: the anchor grid) resampled to an isotropic voxel of `max(finest voxel of that grid, 1.0 mm)`, same extent, the field evaluated analytically at every voxel (not interpolated from the interaction grid). The difference to WarpDrive's cubic bake is measured by §15 R3.
- Live preview while a tool is active: the same formula at the pane's sample points, or the interaction grid updated incrementally.

### 3.4 Inverse

`C⁻¹` (the inverse of `x ↦ x + u(x)`) on the stored grid: the fixed-point iteration of ITK's inverse-displacement-field filter, run until the maximum residual `‖v(y) + u(y + v(y))‖` is below 0.01 mm or 200 iterations, then one Newton step per voxel whose residual is still above 0.01 mm; the report records the mean and maximum residual and the number of voxels above 0.1 mm (counted as not inverted).

### 3.5 Folds (owner decision Q3)

On the stored grid inside the template brain mask (native frame: the template brain mask carried to the stored native grid through the automatic inverse, amended with package 9 because the pipeline has no anchor head mask): `J(x) = det(I + ∇u(x))` by central differences. `min J ≤ 0` = **fold**; `min J < 0.2` = strong compression. Both are recorded (§6.3); a fold is a warning, never an error: the GUI asks once before saving (*The correction folds the image at <n> places (<v> mm³); save anyway?*), the CLI prints `dbsloc: warning: refine: the correction folds the image in <v> mm³ (minimum Jacobian <j>); check it in Refine normalization`. Strong compression without fold: a note in the status line and the record.

---

## 4. Corrections and tools

### 4.1 Session parameters

| Parameter | Range | Default | Stored in |
|---|---|---|---|
| radius (next correction) | 5–50 mm, `+`/`=` ×1.2, `-` ×0.8, clamped | 15 mm | each correction |
| stiffness λ | 0–20, step 0.1 | 0.1 | record |
| field spacing (interaction grid) | 0.5–10 mm | 2 mm | record |
| auto update | on / off | on (WarpDrive: off; our fit is fast enough, §14) | GUI settings |
| modifiable corrections | on / off | off | GUI settings |
| frame | template / native | template | record |

### 4.2 Undo-current rule

Every new correction except a fixed point has its **source** points mapped through the current correction before it is stored: `s ← s + u(s)` (template frame), where `u` is the field of the last fit as held on the interaction grid (§3.3). With *auto update* off (WarpDrive's default) that is the field of the last *Calculate*, not necessarily of all stored corrections; the harness runs with *auto update* on, so both programs see the same field. All pairs refer to the automatic warp and the field is always refitted from all pairs at once (never composed). With *modifiable corrections* on, before that step a temporary field is fitted from the new correction alone (its radius, the session λ) and the **targets** of all earlier corrections are moved by its inverse map (a target `t` becomes the point `t'` with `t' + u_new(t') = t`).

### 4.3 Tools

| Tool | Input | Landmarks |
|---|---|---|
| **Smudge** | Left drag. On press a temporary field `w` on the interaction grid starts at zero. On every pointer move from `c_{k−1}` to `c_k`: in a cube of half-width `r = round(ρ / spacing)` voxels around the voxel nearest `c_k`, `w += (c_{k−1} − c_k) · exp(−‖Δidx‖² / (2 (r/2)²))` (`Δidx` = voxel offset from that voxel; weight 1 at the centre). A cube that leaves the grid cancels the smudge. The views show `F(C(y + w(y)))` live: the smudge is applied before the correction, as WarpDrive chains its temporary grid under the correction. | On release: the pointer path (press point, then every move) resampled every 1 mm along its length → sources `p`; targets `t` with `t + w(t) = p`; `w` cleared; name `smudge_<n>`. |
| **Draw** — *to nearest structure* (default) | Left drag draws a line in the pane plane; after each added point, once the line is longer than 1 mm, it is resampled every 1 mm along its interpolating curve (the default curve type of Slicer's markups curve, recorded by the harness). | Sources = the `n` line points. Targets: every visible atlas mesh (in the frame's space) is cut by the plane through the first line point with the pane's normal; the mesh whose cut has the vertex nearest that point is chosen; its cut contour is filled with triangles (contour triangulation of the cut polylines); each line point is snapped to the nearest vertex of the filled triangles, consecutive snapped vertices are joined by the shortest path along the triangle edges (interior chords included; Dijkstra on edge lengths), and the joined path is resampled to `n` equidistant points (step = path length / (n − 1)). Name `<atlas group>_<structure>`. Fewer than 2 line points, or no visible mesh cut by the plane: nothing is stored. |
| **Draw** — *from nearest structure* | same | sources and targets swapped. |
| **Draw** — *to following line* | two lines | first line = sources; second line resampled to the same count = targets; name `drawing_<n>`. |
| **Point to point** | click source, move (preview arrow), click target | 1 pair; `point_<n>`. |
| **Shrink / Expand** | click a centre `m` | 12 sources on the circle of radius ρ about `m` in the pane plane (first direction = the pane's horizontal axis, then every 30° about the pane normal); targets on the same rays at ρ·(1 − a) (shrink) or ρ·(1 + a) (expand), a = 5–95 % (default 25 %); name `Shrink_<n>` / `Expand_<n>`. |
| **Fixed point** | click | 1 pair with `s = t` = the clicked point, **no** undo-current (quirk q2); `fixed point_<n>`. |
| **Snap** | button, mode *Last correction* / *All corrections*, *Auto apply* | moves targets, §4.5. |

A pending action is cancelled by right click or Escape. All points are world millimetres in the frame's space.

### 4.4 Corrections table

Rows per correction: include (check box), name (editable, unique), radius (editable), number of points. Actions: delete, *Undo* (removes the last correction, or reverts the last Snap), *Preview selected correction* (moves the crosshair to the correction's centroid and draws arrows source → target), show sources / targets, *Fixed point*. Any change refits when *auto update* is on, otherwise on *Calculate*.

### 4.5 Snap (owner decision Q6: in v1)

Template frame: fixed = the template image matching the shown modality (§9.2), moving = the subject image resampled through the refined forward chain onto the template grid (hardened, as WarpDrive does). Native frame: fixed = the native subject image, moving = the template image resampled through the refined inverse chain onto the anchor grid. *Last correction*: both images cropped to the bounding box of that correction's points enlarged by `max(ρ, 30 mm)` on each side; *All corrections*: the whole images, no crop. Registration: only the last (SyN) stage of the SlicerANTs *QuickSyN* preset, starting from the identity, with the preset's parameters as harness case (d) reads them from the installed preset (`PresetManager().getPresetParametersByName('QuickSyN')`) and pins them in this section before work package 10; on the engine of `04` §5.4 (`--normalize-backend` rule), random seed 20260910. With `T` the Snap result in ANTs convention (fixed point → moving point), each affected target becomes `t ← T⁻¹(t)` (WarpDrive applies the result's transform-to-parent); *All corrections* moves every target, *Last correction* the targets with the last correction's name. The previous targets are kept for Undo. *Auto apply*: Snap after each correction. Snap is cancellable; a failure keeps the targets and shows the engine message.

### 4.6 Native frame (owner decision Q6: in v1)

- The native anchor image is fixed; template and atlas are pulled into native space through the refined inverse chain.
- The correction `v` is a field on native points: refined inverse `x ↦ I(x + v(x))` (`I` = automatic inverse chain, native → template); refined forward `y ↦ (id + v)⁻¹(F(y))`.
- Switching frames converts every correction: each landmark of both lists is mapped through the numerical (Newton) inverse of the automatic chain of the frame being switched to — to native, the inverse of `I` (≈ `F`); to template, the inverse of `F` (≈ `I`) — as WarpDrive maps them through the transform-to-parent of the newly loaded field; then sources and targets are swapped (derivation: the template pair (s, t) asks native point `F(s)` to correspond to template point `t`, i.e. `x + v(x) = F(t)` at `x = F(s)`). Fixed points stay fixed points. The record keeps one frame; switching rewrites it at the next save.

**Implementation (2026-12-05, work package 9, pipeline side; `crates/dbsloc-pipeline/src/norm_refine.rs`).** A record with `frame: "native"` is fitted like a template one (same solver, same rule `v(t) ≈ s − t` on native RAS points); the stored grid is the grid of the anchor image the normalization started from (`Subject::anchor_in_use`; in `normalize`'s re-application the anchor it registered) resampled to an isotropic `max(finest anchor voxel, 1 mm)`, and the record's `applied.stored_grid` gains `frame`. The correction joins the composites in the order of §5.1: forward `[V⁻¹, A, W]` (prepended, applied last), inverse `[W⁻¹, A⁻¹, V]` (appended, applied first). Without the anchor image a native record stops with `refine: E_REFINE_norm: the native frame needs the anchor image the normalization started from, which is missing`. Fold check (§3.5, amended): there is no anchor head mask in the pipeline, so the template brain mask is carried to the stored native grid through the automatic inverse (a voxel `x` is inside when `I(x)` lies in the template mask); `applied.jacobian.mask` names the template mask, and without one every voxel counts, as in the template frame. Save, revert (byte-identical composites), re-application in `normalize` (§7.2), image re-application, the reconstruction remap (§8), the export (§10.2: `info.json` `inverseApplied: true`, the markups hold the native targets, the dense pair is the refined chain as the view shows it, D10) and the method-log block (`frame: native`) need no frame-specific code beyond this. **Frame switch:** `norm_refine::convert_frame(record, to, auto_forward, auto_inverse)` returns the record in the other frame for the viewer, which saves it (no CLI flag, `AGENTS.md` *Command line stays simple*): every landmark of both lists goes through a Newton inverse of the automatic chain of the target frame (to native, `I⁻¹` started at `F(p)`; to template, `F⁻¹` started at `I(p)`; central-difference Jacobian with a 0.05 mm step, at most 50 steps, stop below 1e-6 mm, accepted below 1e-3 mm, else `refine: E_REFINE_landmarks: correction <name>: the landmark <p> cannot be carried to the <frame> frame through the automatic normalization`), then sources and targets are swapped; a correction's `snap` undo state is dropped, because its previous targets belong to the old frame (UNSPECIFIED). Tests: native landmarks map onto their targets through the refined inverse within 1e-4 mm at stored-grid nodes and within 0.1 mm back through the forward; `I_r(F_r(y)) ≈ y` and `F_r(I_r(x)) ≈ x` within 0.1 mm inside the volume on a 2.25 mm test grid; template → native → template within 1e-5 mm; on a curved warp whose inverse chain is not exact, Newton carries every landmark to within 1e-5 mm of `I⁻¹` / `F⁻¹` and a non-invertible chain gives the error above; a template fit and its converted native fit agree within 0.03 mm on a 1 mm grid; revert, re-application, remap, import and export in the native frame; slow end-to-end apply, export (both dense fields equal to `antsApplyTransforms -o [field,1]` of the native-frame composites within 1e-3 mm, `inverseApplied: true`) and revert of a native record with ANTs. The result of `convert_frame` has `applied` and `reapplied` cleared, because it describes no fit until `save` writes it; only `save` should persist it. **Viewer parts not done here (packages 7, 8, 11):** the native-frame panes (native image fixed, template and atlas pulled through the refined inverse), the interaction grid on the inverse field's grid (§3.3), the *Inverse* switch that calls `convert_frame`, and the R6 parity check of the native-frame view against harness case (e).

---

## 5. Composites and files

### 5.1 Composite elements (owner decision Q1)

The correction is one extra element of our ITK composites (`01` §7a names, read by `fastwarp-reg`, `point_warp.rs` and `antsApplyTransforms`). In ITK queue order (last added = first applied, `fastwarp_reg::TransformChain`):

| Frame | Forward (template → native points) | Inverse (native → template points) |
|---|---|---|
| automatic | `[A, W]` | `[W⁻¹, A⁻¹]` |
| template | `[A, W, C]` | `[C⁻¹, W⁻¹, A⁻¹]` |
| native | `[V⁻¹, A, W]` | `[W⁻¹, A⁻¹, V]` |

`C` / `V` = the correction on the stored grid (§3.3), `C⁻¹` / `V⁻¹` per §3.4. The automatic composites are kept byte for byte under `desc-automatic` (§5.2) for revert and re-application.

**Readers of the composites.** Chain appliers (`point_warp.rs`, `ct_recon.rs`, `group/fliplr.rs`, the `vat` stage, the volume apply of `04` §11, the viewers, `antsApplyTransforms`) take any element order. Readers that expect `[affine…, field]` break on a refined chain (the native-frame forward `[V⁻¹, A, W]` starts with a field): `norm_native::forward_linear_part` / `read_forward_linear_part` (the affine twins `desc-affine_mode-image_xfm.mat`, written after `normalize` and by the affine-twin backfill in `stage_impl.rs`) and the two-element check on the just-written registration output in `norm_native.rs`. They read the `desc-automatic` copies when those exist; the affine twins always hold the automatic linear part, which a refinement does not change. Work package 4 starts with a list of every reader of the normalization composites and its rule.

### 5.2 Files

Relative to `<output root>/sub-<id>/` (`01` §2):

| File | Content |
|---|---|
| `normalization/transformations/sub-<id>_from-anchorNative_to-<Space>_mode-image_xfm.h5`, `…_from-<Space>_to-anchorNative_mode-image_xfm.h5` | the **refined** composites when a refinement is applied, else the automatic ones (unchanged names, so every consumer works unchanged) |
| `normalization/transformations/sub-<id>_from-anchorNative_to-<Space>_desc-automatic_mode-image_xfm.h5`, `…_from-<Space>_to-anchorNative_desc-automatic_mode-image_xfm.h5` | the automatic composites; exist exactly while a refinement is applied |
| `normalization/anat/*_space-<Space>_*` | normalized anchor and post-op images re-applied through the refined forward chain (same names, `04` §5.1 step 4 rules), including the corrected `rec-brainshift` images of `18` §5 when the brain-shift correction is active |
| `warpdrive/sub-<id>_desc-refinement.json` | the refinement record (§6.3), authoritative; real sources kept (no hardening) |
| `warpdrive/source.json`, `target.json`, `info.json` | Lead-DBS interchange files, written only by the export (§10.2) and read by the import (§10.3) |
| `locks/refine.json` | lock of the `refine` stage (§7) |
| normalization method log | `refinement` block (§6.4); `method` stays `ants_syn` |

The folder `warpdrive/` is Lead-DBS's (`BIDSFetcher` `warpdriveDir`). All writes of one save are one staged set (`00` §5.2): a failure keeps the previous composites, images, record and lock.

### 5.3 Revert

Restores the `desc-automatic` composites under the plain names (and removes the `desc-automatic` copies), re-applies the normalized images, sets the record's `state` to `reverted` (corrections kept, so a later session can start from them) and runs the invalidation of §7.3.

---

## 6. Records

### 6.1 Coordinates

Record points are RAS millimetres of the frame's space. Lead-DBS files: Slicer markups JSON, `coordinateSystem` `LPS` or `RAS` (both read; written as `LPS`, as Slicer does), points in `markups[0].controlPoints[]` with `label`, `description` (radius in mm as text), `position`, `selected`.

### 6.2 Correction kinds

`smudge`, `draw`, `point`, `shrink`, `expand`, `fixed`, `imported`.

### 6.3 `warpdrive/sub-<id>_desc-refinement.json`

| Key | Value |
|---|---|
| `version` | 1 |
| `state` | `applied` \| `reverted` \| `reapply_failed` |
| `frame`, `space` | `template` \| `native`; template space |
| `stiffness`, `field_spacing_mm` | §4.1 |
| `corrections` | list of `{name, kind, radius_mm, include, source: [[x,y,z],…], target: [[x,y,z],…], snap: null \| {mode, previous_target}, created}` |
| `base` | sha256 of the two automatic composites the corrections were fitted on |
| `applied` | `{forward_sha256, inverse_sha256, stored_grid: {dims, voxel_mm, origin_ras}, solver: {landmarks, rank, dropped, condition}, jacobian: {min, folded_voxels, folded_mm3, compressed_voxels}, inverse_residual_mm: {mean, max, not_inverted_voxels}, at}` or `null` |
| `reapplied` | `null` or `{after: "normalize", at, previous_base}` (§7.2) |
| `imported_from` | `null` or the Lead-DBS files and their sha256 (§10.3) |
| `exported` | `null` or the last export (§10.2) |
| `software` | as `meta.software` of `05` |

### 6.4 Normalization method log

Adds `refinement: {state, frame, corrections, landmarks, stiffness, jacobian_min, record: <path>, record_sha256, applied_at}`; absent without a refinement (a revert removes it). `applied_at` (the record's `applied.at`) dates the review note of §7.2. `04` §5.5 ignores the block when deciding whether `normalize` re-runs (the method stays `ants_syn`).

---

## 7. Pipeline place, locks and invalidation

### 7.1 Stage `refine` (owner decision Q4: Lead-DBS order)

- New stage **`refine`** (label *Refine normalization*) between `brainshift` and `reconstruct`: `bids`, `preprocess`, `precoreg`, `coreg`, `normalize`, `brainshift`, **`refine`**, `reconstruct`, `orientation`, `vat`, `visualize` (`00` §5.2; `dbsloc-protocol` `Stage`; in the GUI the box *Refine by hand after Normalize* in the options of *Normalize*, unticked by default, instead of a row in the step list, amended in package 11).
- **Off by default.** Requested with `--stages … refine` or `RunOptions.refine_normalization = true` (GUI checkbox, runner JSON, server API). No new `dbsloc run` flag.
- Body, requested, in the application: the run pauses as at a review gate and opens the *Refine normalization* tab (§9) for the subject (with *review after all subjects* the stage ends `skip:refine: review after all subjects (open Refine normalization for this subject when the run has finished)` and the tab is opened later from the step card, amended in package 11; a queue like Lead-DBS's *Save and Next* is open). *Save* / *Save and approve* → `ok:refine:<corrections>:<frame>`; *Discard* or *Close without changes* → `skip:refine: no change`; the run continues in each case; *Stop the run* cancels.
- Body, requested, without the application (`dbsloc run`, runner, server): `skip:refine: needs the application (apply a saved refinement with dbsloc norm refine)`.
- Not requested: `skip:refine: off`. Approved (`locks/refine.json`): `skip:approved`. Plan: `plan:refine`.
- The re-application after a new normalization (§7.2) does not need the stage.

### 7.2 Normalize re-run (owner decision Q5)

When `normalize` completes while the record's `state` is `applied` (or `reapply_failed`), it fits the **stored landmarks unchanged** on its new automatic composites, inside its own staged set: new `desc-automatic` copies, refined composites, refined normalized images, record (`base` updated, `reapplied` set, `state: applied`). The normalize checkreg slides then show the refined result, with the note *includes <n> corrections of the refinement of <date>; review them in Refine normalization* (implemented 2026-12-05: a `note` on each `norm` slide of the checkreg manifest while the method-log block is `applied`, shown under the slide name by the registration review, and the log line `dbsloc: note: normalize: the review includes …`; `<date>` is the day of `applied_at`). `refine` is a dependent of `normalize` (§7.3), so its approval is withdrawn for re-review (`invalidated_by: "normalize"`), and the run prints `dbsloc: note: normalize: the refinement (<n> corrections) was applied again on the new normalization; its approval is withdrawn for review in Refine normalization`. If the fit fails, `normalize` commits the automatic composites under the plain names, no `desc-automatic` copies, `state: reapply_failed` with the reason, and warns `dbsloc: warning: normalize: the refinement could not be applied again (<reason>); the automatic normalization is in use`. `state: reverted`: nothing is applied.

### 7.3 Invalidation (`00` §6.1)

| Completed | Direct dependents |
|---|---|
| `normalize` | `brainshift`, **`refine`**, `reconstruct` |
| `brainshift` | `reconstruct` |
| **`refine`** (save, revert, CLI apply, re-application of §7.2 counts as `normalize`) | `vat`, `visualize`, and `reconstruct` **only when no reconstruction file exists**; an existing reconstruction is remapped (§8) instead |

- `brainshift` is not a dependent of `refine`: the brain-shift step carries its box and masks through the **automatic** normalization (`desc-automatic` composites when present, else the plain ones; `18` §3.2–§3.3), so a refinement never changes its registration and the stage order of Lead-DBS needs no loop. Its corrected template-space images (`rec-brainshift`, `18` §5) are made through the plain (refined) composites, and every refine save, revert or re-application re-applies them in its staged set.
- `locks/refine.json`: format of `00` §6; `method: "refine"`; inputs with `--fingerprint-locks`: the two automatic composites and the record. *Save and approve* writes it approved **and** sets `approval: 1` in the normalization method log and approves `locks/normalize.json` (Lead-DBS's *Approve Normalization*); *Save* writes it unapproved and leaves the normalization approval as it is.
- `04` §5.5: an approved `normalize` stays skippable with a refinement applied (outputs on disk are expected to be the refined composites). `overwrite_approved` re-runs `normalize` and therefore re-applies the refinement (§7.2), it never discards it; discarding is *Revert*.
- The `reconstruct` fingerprint inputs (normalized post-op images, `00` §6) change with every save; the remap of §8 refreshes them.

### 7.4 Methods text (`00` §5.3)

Each save, re-application and revert appends a paragraph in our own words, e.g.: "The normalization was refined manually in <template | native> space with <n> corrections (<m> landmark pairs; Gaussian radial basis functions with per-correction radii of <min>–<max> mm and stiffness <λ>), following the WarpDrive method (Oxenford et al. 2024) with the analytic regularisation of Shusharina and Sharp (2012)<; <k> corrections were adjusted by a local SyN registration (Avants et al. 2008)>." Revert: "The manual refinement of the normalization was removed." New reference constants: Oxenford et al. (2024), Shusharina & Sharp (2012).

---

## 8. Reconstruction remap (owner decision Q4, normative for `05` §9a)

Applies only when a refinement is saved, re-applied (§7.2 when `reconstruct` is approved and not re-run), reverted or applied by the CLI **while a reconstruction file exists**. Let `F_old` be the forward chain before the change and `I_new` the inverse chain after it.

- **Native CT path** (file with a `native` block): the template block (`mni`, and `reference` for a non-reference space) is recomputed from `native` (from `scrf` when brain-shift correction is active, `18` §7.2) through `I_new` with the point warp of `05` §6. `native`, `scrf` and the orientation are unchanged.
- **Template path** (post-op MR, `mni` only): every template point `y` (contacts, trajectory, markers) becomes `I_new(F_old(y))`; the roll azimuth is re-read from the moved markers (`05` §9a step 2).
- Reviews, manual corrections and acceptances are **kept**; `meta.normalization_refinement = {record_sha256, forward_sha256}` records the state; the input fingerprints of `meta.reconstruct` and of reviewed sides are refreshed to the new normalized images (the coordinates now match them); `locks/reconstruct.json` keeps its approval with refreshed inputs; the `.mat` twin (`12`) is rewritten; `orientation` is untouched; `vat` and `visualize` are invalidated (§7.3).
- A remap failure leaves the reconstruction unchanged and invalidates `reconstruct` instead, with `dbsloc: warning: refine: the reconstruction could not be remapped (<reason>); run reconstruct again`.
- A reader that finds `meta.normalization_refinement` different from the record on disk warns as `18` §7.2 does for the brain-shift state.

**Implementation (2026-12-05).** `meta.normalization_refinement` is `{record_sha256, forward_sha256}` of the record file and its `applied.forward_sha256`; `reconstruct` stamps it while a refinement is applied, and a remap after a revert removes it. The native path uses the stage's point warp (`05` §6.1, so the brain-shift correction is applied when it is active), the template path rebuilds `x` / `y` at the old marker radius from the roll read back from the moved `y`; both rebuild `reference` when present. The template path also drops `coords_mm_warped` (`05` §6.3) and leaves the `vertical_marker` flags as they are. Fingerprints are refreshed only when they matched before the change (`meta.reconstruct.inputs`, review `inputs`, the inputs of an approved `reconstruct` or `orientation` lock, re-taken from the paths each lock recorded; the `orientation` lock lists the reconstruction file, so the remap would otherwise make it stale), so a review that was already stale stays stale. A template-path file whose `meta.normalization_refinement` differs from the record before the change, or whose `meta.reconstruct.inputs` and review `inputs` all no longer match, was not made with `F_old`; it is not moved and takes the failure path (`the reconstruction was not made with the normalization in use before the change`). The reader warning is in `vat` (`dbsloc: warning: vat: the reconstruction was made with another refinement of the normalization than the subject has now; run reconstruct again`), comparing `record_sha256` and `forward_sha256` (the record holds `applied.forward_sha256`, so a new normalization that applies the refinement again changes both); a file without the stamp whose `meta.reconstruct.inputs` or a review's `inputs` still match (written before the stamp existed) is not warned about; the capture before a change uses the same input check. After the JSON is written, a failed `.mat` export or lock refresh is a warning, as in `reconstruct` (`05` §8.10): the JSON stays authoritative, the next `reconstruct` writes the twin again, and a lock left with old inputs is invalidated by the usual fingerprint check. **Re-application in `normalize`:** the file is remapped from the old refined forward to the new refined inverse, with the fingerprints that were current before `normalize` refreshed to its new outputs (`dbsloc: note: normalize: the reconstruction was remapped through the refinement applied again (<path> path); reconstruct still runs again after the new normalization`, or `dbsloc: warning: normalize: the reconstruction could not be remapped (<reason>); run reconstruct again`, which also invalidates `reconstruct` itself). `normalize` keeps invalidating `reconstruct` (`00` §6.1); the remap keeps the file consistent with the new warp, and the refreshed fingerprints let the `reconstruct` re-run keep the reviewed sides (§9a *Reconstruct re-run*). This is our reading of "re-applied (§7.2 when `reconstruct` is approved and not re-run)": the remap runs whenever a reconstruction file exists.

---

## 9. Viewer and GUI contract (`08` §11.1.10)

### 9.1 Component

`dbsloc_viz::warp_refine_app::WarpRefinePanel` (feature `warp-refine-embed`, library only), embedded by `dbsloc-app` as the tab *Refine normalization* (pop-out F11). Input `WarpRefineRequest` (serde): subject id, space, frame, the automatic forward / inverse chains (paths), the current record, subject images (pre-op coregistered images by key; post-op images through the backdrop picker, owner decision Q9), template images, atlas sets (`11`; default the run's set, DISTAL Minimal when none, owner decision Q7), parameters. Output `WarpRefineOutput { save: Option<RecordEdit>, approve: bool, revert: bool, cancelled, applied: Option<HostApplied>, switch_frame: Option<(RefineFrame, RecordEdit)> }` (`applied` reports a host save or revert to the application, `switch_frame` asks it to carry the record to the other frame; amended in package 11). The panel writes no files itself: *Save*, *Save and approve* and *Revert* go to a `WarpRefineHost` (`check`, `save`, `revert`) on a worker thread. The host of `dbsloc-app` (`refine_view_host.rs`, built from the request's `dataset_root` and `output_dir`) calls `norm_refine::check_changes`, `save_changes` and `revert`, so a save from the view writes what `dbsloc norm refine` writes; before a save it runs the full fit and the panel asks the fold question (§3.5) when the correction folds. Without a host the panel puts the record into `WarpRefineOutput` (amended in package 8). The panel draws no subject heading. Entry points: the `refine` stage (§7.1), *Refine…* on the normalization slide of the registration review, *Refine normalization* on the Normalize step card; the tab follows the subject selection and the run locks of `08` §11.1.9.

### 9.2 Panes and rendering

- Layout as the registration review and the Refine localization view (`08` §11.1.6): axial, coronal, sagittal panes of the fixed image's grid plus controls; `1`/`2`/`3` single pane, `0` three panes; crosshair; wheel steps the hovered pane's slice; Shift + left drag window / level; right drag, pinch or Ctrl + wheel zoom; middle or Alt + left drag pan; `R` resets zoom and pan. Left button belongs to the active tool.
- Initial view: zoom so that about 80 mm fill the shorter pane side around (0, −12, −8.4) mm (template frame; native frame: that point mapped through `F`).
- Template frame: a pane pixel at template point `y` shows the subject image at `F(C(y + w(y)))` = `F(y + w(y) + u(y + w(y)))` (`w` = smudge in progress, applied before the correction as in WarpDrive; trilinear image sampling; `F` precomputed as one dense field on the template grid with the affine folded in). Native frame: the template image and atlas at `I(x + w(x) + v(x + w(x)))`, the same order as the template frame (settled in package 8 from WarpDrive's node hierarchy: the input view observes the output correction, and the smudge chains its temporary grid under the correction in both views).
- Template overlay: the template matching the subject image (key with T2 → T2w template, else T1w), opacity slider 0–100 % (default 0, toggle *Template*), any template image of the space or installed backdrop (`08` §11.1.7) selectable.
- Atlas outlines: the visible structures of the chosen atlas set as contours in each pane (marching squares at the set's threshold on the structure image sampled on the pane grid; colours of `08` §6), structure visibility as in the scene's atlas panel.
- Radius ring: a circle of the current radius at the pointer in the hovered pane.
- Hold keys S (hide outlines), T (hide the subject image), O (automatic warp) — WarpDrive's keys, active only while the pointer is over a pane; `+`/`=`/`-` radius; Escape or right click cancels the pending action (never discards the session); `Ctrl+Z` undo, `Ctrl+Y` or `Ctrl+Shift+Z` redo; `Ctrl+Enter` *Save*. Shortcut rows exported for F1 and listed in `docs/agent-rules/gui-ux.md`.
- Performance: a frame of three panes at 1280×720 within 33 ms on the reference machine (`04` §5.4) during a smudge; CPU path (rayon) first, a wgpu path when the target is missed.

### 9.3 Controls

Tool buttons (§4.3) with tooltips; radius slider; *Frame*: *Template space* / *Native space*; image, template and atlas pickers; corrections table (§4.4); *Snap* with its mode and *Auto apply*; *Advanced* (collapsed): stiffness, field spacing, auto update, modifiable corrections, *Calculate*; status line: number of corrections and landmarks, last fit time, minimum Jacobian (warning colour below 0.2, error colour at ≤ 0), inverse residual after save. Bottom, pinned: *Save*, *Save and approve*, *Discard*, *Revert to automatic normalization* (asks first). Unsaved changes keep the tab on a subject switch with *Save and switch* / *Discard and switch* / *Stay* (`08` §11.1.9). *Frame* carries the shown corrections to the other frame (`norm_refine::convert_frame` in the application, on a worker) and reopens the view there, unsaved (package 11). Screenshot actions `DBSLOC_APP_SCREENSHOT_ACTION=refine-normalization` (card action) and `refine-normalization-gate` (an injected run pause) over synthetic data only.

---

## 10. CLI and interchange

### 10.1 Commands (`AGENTS.md` "Command line stays simple")

New command group `dbsloc norm`, two commands, existing flag names only:

- `dbsloc norm refine <dataset> <subject> [--revert] [--output-dir DIR]` — without `--revert`: fits the record (or, when there is none, imports the Lead-DBS files of §10.3 first) and saves it exactly as the GUI's *Save* (composites, images, record, remap, invalidation, methods text); prints the solver and Jacobian summary. With `--revert`: §5.3. Approval stays `dbsloc lock approve <dataset> <subject> refine`. Exit 0, 1 on an error of §11, 2 on usage.
- `dbsloc norm export-leaddbs <dataset> <subject> [--output-dir DIR]` — the on-demand Lead-DBS export of §10.2 (owner decision Q2). Never run by `dbsloc run`.

### 10.2 Export for Lead-DBS

Writes, as one staged set: the dense pair `normalization/transformations/sub-<id>_from-anchorNative_to-<Space>_desc-ants.nii.gz` (refined forward chain sampled on the template T1w grid) and `…_from-<Space>_to-anchorNative_desc-ants.nii.gz` (refined inverse chain on the anchor grid), float32 ITK displacement NIfTI as `antsApplyTransforms --compose` writes it (`fastwarp` `compose_field`); without a refinement, the automatic chains. With a refinement also `warpdrive/source.json` = `target.json` = the targets (WarpDrive's hardened form, because the exported fields already contain the correction) and `info.json` (`atlasNames` = the atlas set name, `inverseApplied` = native frame). Records `exported` (§6.3). So that Lead-DBS offers WarpDrive on our data (quirk q5, owner decision O3), the export writes into the normalization method log `method` = the name Lead-DBS's ANTs normalization reports for itself (`ANTs (Avants 2008)` in the Lead-DBS version read; the harness checks it against the installed Lead-DBS) and keeps ours as `dbsloc_method: "ants_syn"`; `04` §5.5 reads `dbsloc_method` first when present, so the export never makes `normalize` re-run, and a later `normalize` writes a fresh log without the key. Existing `desc-ants` files are replaced only when this export wrote them (sha256 check below); a later save or revert makes them stale and the record says so (`exported.forward_sha256` ≠ current).

**Lead-DBS method name (read from the Lead-DBS checkout on 2026-12-05; to confirm with the harness).** Lead-DBS starts WarpDrive from `ea_autocoord.m` when `options.normalize.refine` is set, through `ea_runwarpdrive.m` (function `ea_runwarpdrive`). For each subject it reads the normalization log `normalization/log/sub-<id>_desc-normmethod.json` (`helpers/BIDSFetcher.m`, `getNormLog`, `normLog.method`), skips the subject while `approval == 1` (unless *overwrite approved* is set), and offers WarpDrive only when `method` contains `ANTs`, `EasyReg`, `SynthMorph` or `SPM` (MATLAB `contains`, case-sensitive; SPM warps are converted first). It hands WarpDrive the dense pair `<forwardBaseName>ants.nii.gz` / `<inverseBaseName>ants.nii.gz` (`getNormTransform`: `…_from-anchorNative_to-<Space>_desc-` and the reverse); when only `…_desc-ants.h5` / `.mat` exist it converts them with `antsApplyTransforms` and deletes them (`update_ants_transforms`). WarpDrive reads the log's `approval` key and fails without it (`ext_libs/SlicerNetstim/WarpDrive/WarpDriveLib/Helpers/LeadDBSCall.py`, `getApprovedData`). Lead-DBS's own ANTs normalization writes `method = options.normalize.method` and `approval = 0` (`helpers/ea_dumpmethod.m`), the method being `ANTs (Avants 2008)` (`ea_normalize_ants.m`; default `common/ea_prefs_default.m`, `prefs.normalize.default`); `ea_whichnormmethod.m` uses the first word in upper case (`ANTS`). The export therefore writes `method: "ANTs (Avants 2008)"`.

**Implementation (2026-12-05, `crates/dbsloc-pipeline/src/norm_export.rs`).** The dense pair is sampled on the CPU with FW-L2 `fastwarp_reg::dense_field::compose_field` (forward chain on the recorded template's grid, inverse chain on the grid of the anchor image the normalization started from, `Subject::anchor_in_use`) and written with `write_field_nifti` (intent 1007, LPS vectors, the format `antsApplyTransforms -o [field,1]` of ANTs 2.6.5 writes, checked by the slow end-to-end test). The pair is checked against itself: for every anchor voxel `x` whose image `y = x + v(x)` lies in the template grid, `‖v(x) + u(y)‖` with `u` linearly interpolated, recorded as `exported.pair_residual_mm = {mean, max, voxels, outside_voxels, not_inverted_voxels, threshold_mm: 0.1}` (it includes the composites' own inverse error and edge effects; a note names the voxels above 0.1 mm). The method log gets `method: "ANTs (Avants 2008)"`, `dbsloc_method` (the earlier `dbsloc_method`, else the earlier `method` when it is not Lead-DBS's name, else `ants_syn` when the log had no `method`; a log that Lead-DBS wrote, `method: "ANTs (Avants 2008)"` without `dbsloc_method`, is not claimed as ours) and `approval` as the integer Lead-DBS compares (`true` or a number equal to 1 → 1, anything else → 0); a missing log is created. When `approval` is 1 the export notes `dbsloc: note: refine: the normalization is approved, so Lead-DBS does not open WarpDrive for this subject unless Overwrite approved is ticked there` and reports `approved: true`; our approval is not changed. A log that Lead-DBS's own `ea_dumpmethod` rewrites later keeps our `dbsloc_method` (Lead-DBS writes only `method` and `approval`), so the key alone does not say who wrote the `desc-ants` pair; the export therefore records the sha256 of the pair it wrote in `normalization/log/sub-<id>_desc-leaddbsexport.json` = `{at, forward, inverse, forward_sha256, inverse_sha256}` (a file that neither `normalize` nor Lead-DBS rewrites; also in `exported`), checks each file against its own sum, and refuses with `E_REFINE_export` (`<file> was not written by dbsloc norm export-leaddbs or has changed since (Lead-DBS may have normalized again); it is left as it is, move it away to export again`) when an existing `desc-ants` file matches neither, so a Lead-DBS normalization (also one Lead-DBS ran after our export) is never overwritten. Our composites are named `…_mode-image_xfm.h5`, so Lead-DBS's `…_desc-ants*` conversion never touches them. With an applied refinement, `source.json` = `target.json` are Slicer markups files (schema 1.0.3, one `Fiducial` list, `coordinateSystem: "LPS"`, one control point per target with `label` = correction name, `description` = radius with one decimal, `selected` = include), `info.json` = `{atlasNames: ["DISTAL Minimal (Ewert 2017)"], inverseApplied}` (UNSPECIFIED: there is no run option for the atlas set yet, so the default set is named). Refined composites without an `applied` record stop the export (`refine: E_REFINE_export: the normalization is refined, but the refinement record is missing or not applied; run dbsloc norm refine (or --revert) first`). An existing `source.json` / `target.json` pair that holds corrections (source ≠ target) and was not imported into the record stops the export with `E_REFINE_export` (`… holds a Lead-DBS WarpDrive session with corrections that are not in the refinement record; move source.json and target.json away first, or the export would replace them`), so a Lead-DBS session is never overwritten. Without an applied refinement the WarpDrive files of an earlier export are removed when their sha256 still equals `exported.warpdrive_sha256` (others are left as they are; the report lists `removed`). The `desc-ants` pair of an earlier export is not removed by a later change; the stale note below says so. Errors of the export use `E_REFINE_export`, errors in Lead-DBS's files `E_REFINE_import` (§11). `exported` = `{at, refined, forward, inverse, forward_sha256, inverse_sha256 (of the composites exported), dense_forward_sha256, dense_inverse_sha256, pair_residual_mm, method, warpdrive_sha256}`; the report adds `template_reference` and `anchor_reference`, the grids of the two fields; without a record nothing records the export. A later save, revert or re-application in `normalize` notes `dbsloc: note: refine: the Lead-DBS warp files exported <at> no longer match the normalization; run dbsloc norm export-leaddbs again before using them in Lead-DBS`. Readers of the method (`04` §5.5 `approved_outputs_match`, the methods text) use `dbsloc_method` first (`norm_export::recorded_norm_method`). Lead-DBS offers WarpDrive only while the normalization is not approved there.

### 10.3 Import from Lead-DBS

When `warpdrive/source.json` and `target.json` exist and no record exists, `dbsloc norm refine` and the GUI (*Import Lead-DBS refinement*, offered in the tab) read them: corrections grouped by label, radius from `description` (15 mm when not a number), include from `selected`, frame from `info.json` `inverseApplied`, kind `imported`. Pairs with source = target everywhere (a hardened session, quirk q3) are not imported: `dbsloc: note: refine: the Lead-DBS refinement in <dir> was hardened into Lead-DBS's warp files; its landmarks hold no corrections and are not imported`. Imported corrections refer to Lead-DBS's normalization, not ours: they are applied like re-applied landmarks (§7.2) and the `refine` lock stays unapproved for review. Lead-DBS's dense warp files are never read as our normalization (open question O4).

**Implementation (2026-12-05, `norm_export::import_leaddbs`, called by `norm_refine::save`).** Slicer markups JSON with `coordinateSystem` `LPS` (the default) or `RAS`; points are paired by index, must be as many in both files and carry the same label at each index (else `refine: E_REFINE_import: <path>: <reason>`); corrections are grouped by the target's `label` in first-seen order (an empty label becomes `imported`), radius from the target's `description`, include from the target's `selected` (default true). A pair with source = target (within 1e-6 mm) whose label does not start with `fixed point` (WarpDrive's name for its fixed points) was merged into Lead-DBS's warp by an earlier save there: it is not imported, because its correction lives only in Lead-DBS's warp files (O4), and the import warns `dbsloc: warning: refine: the corrections <labels> of the Lead-DBS session were already merged into Lead-DBS's warp files and are not imported; redo them in Refine normalization`; fixed points are imported. `imported_from = {directory, source_sha256, target_sha256, info_sha256, merged_labels, at}`; the record is written by the save's staged set, so a failed fit writes nothing. Log: `dbsloc: note: refine: imported <n> corrections (<m> landmark pairs) from the Lead-DBS refinement in <dir>; they were made on Lead-DBS's normalization and are fitted again on this one; review them in Refine normalization`. A fully hardened session (every source within 1e-6 mm of its target) only notes and reports `action: "none"` (exit 0), and so does a session without landmarks (`… holds no landmarks; nothing is imported`). A native-frame session (`inverseApplied: true`) is imported as a native-frame record with its points as stored (package 9): WarpDrive keeps the lists in the frame of the session and swaps sources and targets only when it switches frames (`Toolbar.py` `initializeCurrentSubject` / `invertSourceTargetNodes` in the Lead-DBS checkout), so no swap is needed when the record keeps that frame; the import note names the frame (`… (<m> landmark pairs, <template|native> frame) …`).

---

## 11. Errors and warnings

| Condition | Message |
|---|---|
| no normalization | `refine: E_REFINE_norm: no normalization of this subject for template <space> (run normalize first)` |
| native frame without the anchor image (implemented 2026-12-05) | `refine: E_REFINE_norm: the native frame needs the anchor image the normalization started from, which is missing` |
| frame switch: a landmark without an inverse through the automatic chain (implemented 2026-12-05) | `refine: E_REFINE_landmarks: correction <name>: the landmark <p> cannot be carried to the <frame> frame through the automatic normalization` |
| automatic chain without a displacement field | `refine: E_REFINE_method: the normalization has no deformable part; refinement needs one` |
| record unreadable | `refine: E_REFINE_record: cannot read <path>: <reason>` |
| unequal lists | `refine: E_REFINE_landmarks: correction <name> has <k> source and <l> target points` |
| radius | `refine: E_REFINE_landmarks: correction <name>: radius <r> mm outside 5–50 mm` |
| solve | `refine: E_REFINE_solve: the landmark system has no finite solution (<detail>)` |
| Lead-DBS file (implemented 2026-12-05: unreadable or malformed markups, unequal counts or labels) | `refine: E_REFINE_import: <path>: <reason>` |
| export (implemented 2026-12-05: anchor image missing, refined composites without an applied record, a Lead-DBS session that would be replaced, write failures) | `refine: E_REFINE_export: <reason>` |
| engine (Snap, inversion) | `refine: E_REG_BACKEND: …` and the adapter messages of `04` §5.4; `cancelled by user` |

Warnings: fold (§3.5); inverse residual: `dbsloc: warning: refine: the inverse of the correction misses by up to <d> mm at <n> voxels; points there map less precisely` when `not_inverted_voxels > 0`; remap failure (§8); re-application failure (§7.2).

---

## 12. FastWarp engine work (upstream first)

Rule: `AGENTS.md` §9 item 9 and `docs/LICENSING.md` "Upstream first": each item is a pull request to https://github.com/WyssCenter/fastwarp with its own tests, documentation and changelog entry, then a `git subtree pull`; the application names the upstream version it needs. Upstream `main` (`48543c5`) has: `TransformChain` read / write (`itk_h5.rs`), dense field NIfTI I/O, `compose_displacement_fields`, `invert_displacement_field` (ITK fixed point, SyN parameters), Gaussian field smoothing, Jacobian statistics (`fastwarp-gpu/src/ab.rs`), chain → dense field (`fastwarp-cli/src/post.rs` `compose_field`), SyN with masks and stage lists on GPU and CPU. The landmark field is written from Shusharina & Sharp (2012), Oxenford et al. (2024) and §3 of this spec, not ported; if any plastimatch- or SlicerNetstim-derived code were used, it would carry its BSD notice and a `docs/THIRD_PARTY_PORTS.md` entry.

| Item | Upstream PR (title) | Content | Size |
|---|---|---|---|
| FW-L1 | `feat: landmark displacement fields with per-landmark gaussian radii and analytic regularisation` | module `fastwarp-reg::landmark`: §3.2 fit (`f64`, pseudo-inverse and Cholesky paths, solver report), §3.3 evaluation on a grid (cutoff, spatial binning, rayon) and at points; small synthetic fixtures from the harness (§15) with their provenance | M |
| FW-L2 | `feat: dense chain fields, inversion with a residual report and jacobian statistics in fastwarp-reg` | move `compose_field` into `fastwarp-reg`; §3.4 inversion: upstream `invert_displacement_field` stops as soon as the max **or** the mean error meets its tolerance, measures errors in voxel units and zeroes the boundary, so add a max-only stop in millimetres (mean tolerance 0), the Newton polish, the residual map and counts; Jacobian determinant on the CPU with a mask, folded voxel count and folded volume (today only statistics in `fastwarp-gpu/src/ab.rs`, without a volume); helpers to push / prepend an element and write the chain | S–M |
| FW-L3 | `feat(gpu): evaluate landmark fields on the gpu` | WGSL kernel for §3.3 grid evaluation, CPU parity test (≤ 1e-5 mm) | S |
| — | none for Snap | Snap needs no engine PR: crop and resample the two images first, then run a `StagePlan` with `InitialTransform::Identity`, no linear stage and one SyN stage (`fastwarp-reg` `stages.rs`; CC and Mattes MI metrics exist, `recipe.rs`) | — |

Before the work: subtree pull of upstream `main` (shared with `18` §15 step 1). **Done 2026-12-05:** FW-L1 (FastWarp #93), FW-L2 (#94) and FW-L3 (#95) are merged upstream and in the subtree at `9da54cf` (`docs/PHASE_HISTORY.md`). FW-L3 meets the §14 interaction and preview targets with 15 mm radii (about 0.07 s, 21 ms per 512 × 512 plane on Intel Arc 140V) and misses them with 50 mm or mixed radii (0.11–0.15 s, 43–75 ms).

---

## 13. Deliberate differences from WarpDrive

| # | WarpDrive | Ours | Why |
|---|---|---|---|
| D1 | dense fields overwritten, no backup | correction as one composite element, automatic composites kept | lossless, revertible, re-applicable (Q1) |
| D2 | hardening loses the real sources | record keeps them; hardened form only in the export | re-application after re-normalization (Q5) |
| D3 | stored field = 2 mm grid, cubic interpolation | analytic on a ≥ 1 mm grid | removes an interpolation step |
| D4 | inverse by VTK per-point Newton at evaluation time | stored inverse grid, fixed point + Newton, residual reported | readable by every consumer |
| D5 | no fold check | Jacobian warning (Q3) | the paper's own limitation |
| D6 | reconstruction coordinates stale until saved again | remapped at save, reviews kept (Q4) | consistent outputs |
| D7 | Lead-DBS continues before WarpDrive closes | the run waits for the tab | the reconstruction uses the refined warp |
| D8 | brain-shift step uses whatever warp exists at its run | box and masks through the automatic warp; corrected template images through the refined one (§7.3) | no ordering loop, consistent images |
| D9 | *Auto update* off | on | our fit is fast (§14) |
| D10 | native-frame save bakes a different mapping than the view showed (q6) | saves what the view showed | the saved warp is the reviewed one |
| D11 | *Undo* removes the last correction (or reverts the last Snap) | every change of the corrections (tool, table, parameters) is undone and redone in order | table edits can be taken back too |

---

## 14. Performance targets

Reference machine of `04` §5.4 (Intel Arc 140V), release build: refit + interaction grid at 2 mm for M ≤ 500 landmarks ≤ 0.5 s on the CPU, ≤ 0.1 s with FW-L3; smudge preview ≤ 33 ms per frame (§9.2); save (fit, stored grid at 1 mm, inverse, composites, re-applied images, remap) ≤ 30 s; Snap (last correction) ≤ 10 s on the GPU. Timings are recorded in the record (`applied.timings`).

---

## 15. Parity harness and acceptance criteria

### 15.1 Harness (owner decision Q8)

`scripts/warpdrive_reference.py` (development tool, not shipped) drives WarpDrive in **3D Slicer headless** through Slicer Python, with scripted landmarks; no human sessions.

- Slicer: `DBSLOC_SLICER_BIN`, else Lead-DBS's custom Slicer (installed by `ea_slicer_for_lead` from Lead-DBS; the harness may install it through `matlab -batch` when MATLAB and Lead-DBS are present), else a Slicer with the SlicerNetstim and SlicerANTs extensions. It checks that `FiducialRegistrationVariableRBF`, `CompositeToGridTransform` and (for Snap) the ANTs registration module load, and stops with a message otherwise.
- Lead-DBS's `ext_libs/SlicerNetstim` holds only the Python modules; the two compiled CLI modules come with Lead-DBS's Slicer build or the SlicerNetstim extension. Invocation per case: (a) `Slicer --launch FiducialRegistrationVariableRBF …` (the CLI module run directly on scripted point files); (b) `Slicer --no-splash --ignore-slicerrc --no-main-window --python-script <generated script>` calling `slicer.cli.run(…, wait_for_completion=True)`; (c) a hidden main window (owner decision O7), whose layout provides the slice widgets, with synthetic interactor events; (e) WarpDrive's `invertSourceTargetNodes` called once the Qt event loop runs. Every run pins *auto update* on and the field spacing at 2 mm unless a case says otherwise, and logs the landmarks and radii as the module received them (after its text round trip, quirk q8). One subject at a time, half the logical cores (`ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS`), as `18` §14.
- Cases: (a) field level — calls `FiducialRegistrationVariableRBF` with scripted fixed / moving points, radii and stiffness on a reference grid, saves the field; (b) bake — `CompositeToGridTransform` forward and inverse as WarpDrive's save does, on a base pair exported from our automatic normalization (§10.2 without refinement); (c) tools — drives the WarpDrive tool effects with synthesised slice-view events (smudge path, draw line, shrink / expand centre, point pair) and saves source / target; (d) Snap — runs the *QuickSyN* preset's SyN stage on the harness images and records the preset's parameters (closes O1); (e) frame switch — the *Inverse* toggle on a scripted session.
- Outputs per case: inputs, Slicer outputs, Slicer and extension versions, timings, under the Lead-Tutor data root (`LeadTutor/warpdrive_ref/`); small synthetic cases (≤ 40³ grids) become committed fixtures `tests/fixtures/warpdrive/` (REUSE-annotated, generated data) and FastWarp test fixtures (FW-L1).
- Landmark sets: single pair; 12-point shrink ring; 200-point smudge-like path; mixed radii 5–50 mm; fixed points among corrections; duplicate and near-duplicate points; λ ∈ {0, 0.1, 5}; on the ten Lead-Tutor subjects, scripted corrections around STN, GPi and the thalamus (radius 10–20 mm, shifts 1–4 mm).

### 15.2 Acceptance

| # | Check | Pass |
|---|---|---|
| R1 | field vs case (a), well-conditioned cases (condition number ≤ 1e4) | max ‖Δu‖ ≤ 1e-3 mm, RMS ≤ 1e-4 mm on the reference grid, landmarks as the module received them |
| R2 | ill-conditioned and degenerate systems (duplicates, λ = 0), incl. the scaled case that settles the SVD cutoff (§3.2) | rank equals the reference's; max ‖Δu‖ ≤ max(1e-3 mm, κ · 1e-7 · max‖d_j‖) (κ = condition number; the reference's `float32` matrix) |
| R3 | forward bake vs case (b), field spacing 2 mm, every radius ≥ 10 mm | within the correction support (voxels within 3ρ of a landmark) and the template brain mask: p99 ≤ 0.05 mm, max ≤ 0.25 mm |
| R4 | inverse bake vs case (b), template frame | within the correction support where min J ≥ 0.2: p99 ≤ 0.1 mm, max ≤ 0.5 mm; folded cases reported only |
| R5 | our consistency | ‖I(F(y)) − y‖ p99 in the brain mask (min J ≥ 0.2) at most the automatic pair's own p99 + 0.05 mm |
| R6 | frame switch vs case (e), native-frame view, round trip | landmarks within 1e-3 mm of the harness; image values of the native-frame view equal WarpDrive's view (`I(x + v(x))`, not its saved files, quirk q6) within interpolation tolerance; template → native → template landmarks within the automatic pair's own consistency + 1e-3 mm |
| R7 | tools vs case (c) | landmark positions within 0.01 mm for every tool, draw to structure included (rule of §4.3), on the same interaction grid (§3.3) |
| R8 | Snap vs case (d) | moved targets within the reference's seed-to-seed spread (rule of `18` §14), mean and max |
| R9 | Lead-Tutor end to end | same scripted corrections replayed in both: template contact coordinates within 0.05 mm per contact; Lead-Tutor scores compared with the D9 rule (`scripts/leadtutor_cohort.py compare --from-scores`) |
| R10 | re-application (§7.2) | landmarks unchanged byte for byte; refine lock withdrawn; slides note; failure path |
| R11 | remap (§8) | CT path equals a fresh point warp within 1e-6 mm; template path; reviews and approvals kept; fingerprints refreshed; `.mat` twin |
| R12 | revert | composites byte-identical to the `desc-automatic` copies; images equal a fresh apply |
| R13 | export | at the nodes of the export grids, points mapped through the exported `desc-ants` pair with `antsApplyTransforms` equal our composites within 0.01 mm; the method log names the Lead-DBS method and Lead-DBS offers the subject for WarpDrive; Slicer loads the export and the hardened session (harness) |
| R14 | import | a scripted non-hardened WarpDrive session imports with the same pairs; a hardened one is refused with the note |
| R15 | performance | §14 |

**Tests** (Rust unit and driver tests unless noted): regulariser and design matrix against hand-computed 3-landmark cases; pseudo-inverse vs Cholesky; cutoff error bound; chain order of §5.1 against a pure translation; Jacobian fold detection on a synthetic fold; inversion residual report; every tool's landmark generation; undo-current and modifiable-corrections rules; markups JSON in LPS and RAS; record keys; stage tokens of §7.1; lock and invalidation table of §7.3 (including "no reconstruction → `reconstruct` invalidated; reconstruction → remapped"); `04` §5.5 keeps an approved refined normalization; `overwrite_approved` re-applies; methods text paragraphs and references; every message of §11; CLI `cli_norm`; panel shortcut table and screenshot action; synthetic end-to-end test (pytest) with `dbsloc norm refine` on a scripted record.

---

## 16. Work packages, in order

| # | Package | Size |
|---|---|---|
| 1 | Subtree pull of upstream FastWarp `main` (shared with `18` §15 step 1) | S |
| 2 | Harness cases (a), (b), (e) and fixtures (§15.1) | M |
| 3 | Upstream FastWarp PRs FW-L1, FW-L2 (then FW-L3), subtree pull | M + S–M (+ S) |
| 4 | Pipeline: `norm_refine.rs` (record, fit, composites, `desc-automatic`, images, method log, staged set), stage `refine`, locks and invalidation (§7), re-application in `normalize` (§7.2), methods text, names in `derivatives.rs` | M |
| 5 | Reconstruction remap (§8) and `05` §9a amendment | S–M |
| 6 | CLI `dbsloc norm refine` / `export-leaddbs`, export and import (§10) | S–M |
| 7 | Viewer core: panes, live rendering, template overlay, pickers, atlas outlines (§9.2) | L |
| 8 | Tools, corrections table, undo, keys (§4.3–§4.4) | L |
| 9 | Native frame (§4.6) | M |
| 10 | Harness case (d) first (pins the QuickSyN parameters), then Snap (§4.5) | M |
| 11 | GUI integration: tab, stage pause, review *Refine…*, card action, save / approve / revert, follow rules, screenshot (§9.1, §9.3) | M |
| 12 | Harness case (c), Lead-Tutor replay R9, result report under `docs/` | M |
| 13 | Docs: user guide page, `cli.md`, `outputs.md`, `RUN_REFERENCE.md`, `AGENTS.md` §12 row, `docs/STATUS.md`, `PHASE_HISTORY`; specs `00`, `01`, `04`, `05`, `08`, `18` updated to "implemented" | S |

**Status of package 4 (2026-12-05).** Done, with these differences: (a) the stored grid is evaluated on the CPU (`LandmarkField::evaluate_grid`), not with FW-L3, which stays for the viewer; (b) resolved by package 5; (c) native-frame records stopped with `E_REFINE_record` until package 9 (done, §4.6) and a missing record with only Lead-DBS's `warpdrive/source.json` says that the import is not implemented (package 6); (d) the GUI pause of §7.1 is not done (package 11); the normalize checkreg note of §7.2 was added with package 5. The minimal `dbsloc norm refine <dataset> <subject> [--revert] [--output-dir DIR]` of package 6 is done; `export-leaddbs` is not. **Readers of the normalization composites (§5.1), as found in package 4:** the chain appliers (`point_warp.rs`, `ct_recon.rs`, `group/fliplr.rs`, `vat`, the volume apply, the viewers, `antsApplyTransforms`) take any order; `norm_native::read_forward_linear_part` is reached by the affine-twin backfill in `stage_impl.rs` (reads `desc-automatic` when it exists) and by `normalize` on its own new composite before the re-application replaces it; the brain-shift step (box, masks, lock inputs) reads the `desc-automatic` pair when it exists.

**Status of package 6 (2026-12-05).** Done: `dbsloc norm export-leaddbs` and the export of §10.2, the import of §10.3 in `dbsloc norm refine`, `crates/dbsloc-pipeline/src/norm_export.rs`; the GUI action *Import Lead-DBS refinement* waits for package 11; the method name and the markups layout are to confirm with the harness (package 2).

**Status of package 9 (2026-12-05).** Pipeline side done (§4.6 *Implementation*): native-frame records are fitted, composed in the order of §5.1, re-applied, reverted, remapped, exported and imported; `convert_frame` carries a record between the frames. The viewer side: native-frame panes and interaction grid in packages 7 and 8, the *Inverse* switch (*Frame*) in package 11; R6 waits for the harness.

**Status of package 7 (2026-12-05).** Done: the viewer core of §9.2 in `crates/dbsloc-viz/src/warp_refine_app.rs` (panel, request, controls), `warp_refine_render.rs` (pane sampling, caches, outlines, preview scheduler) and `pane_view.rs` (pane geometry shared with Refine localization): three panes or one of the fixed image's grid, crosshair, slice wheel, window / level, zoom and pan as in Refine localization; the template frame shows the subject at `F(y + w + u(y + w))` with `u` fitted by FW-L1 on a worker thread, evaluated on the interaction grid (§4.1 field spacing) and read with a cubic kernel, and `F` one dense field from FW-L2 `compose_field` on the template grid (the chain itself outside that grid); the native frame shows the template and the atlas through the automatic inverse with the correction on the anchor grid; template overlay (0–100 %, *Template* toggle, contrast-matched default), subject image, template and atlas-set pickers, atlas outlines by marching squares on the pane grid with the structure list of the set, radius ring, hold keys S / T / O over a pane, `+` / `=` / `-` radius, status line with the minimum Jacobian. CPU path only: three panes at 1280×720 take a median 11.5 ms per frame (maximum 16.8 ms) during a simulated smudge on the shipped template (release-dev build; the preview coarsening was not needed), so the wgpu path of §9.2 is not built. A test holds the view within 0.05 mm of the composites `norm_refine::fit_correction` saves, in both frames. Testing entry point until package 11: `dbs-localizer refine-normalization <request.json>` (a serialized `WarpRefineRequest`), screenshot with `DBSLOC_APP_SCREENSHOT_PNG`. Not in this package: tools, corrections table, undo, Escape, `Ctrl+Z` and `Ctrl+Enter` (package 8), the frame switch (packages 8, 9, 11), save, approve, revert and the panel output (package 11; `WarpRefineOutput` stays empty), post-op images through the backdrop picker (the request lists them as subject images; package 11 fills the list). UNSPECIFIED choices: §17.

**Status of package 8 (2026-12-05).** Done, except Snap (§4.5, package 10): the tools of §4.3 in `crates/dbsloc-viz/src/warp_refine_tools.rs` (tool and pending-action state, smudge step, path resampling, shrink / expand ring, draw snapping to the cut structure, names, the undo-current rule and the *modifiable corrections* step of §4.2, `CorrectionsEditor` with undo and redo) wired into `warp_refine_app.rs`: tool buttons with tooltips, the draw mode, the shrink / expand amount and the radius slider; the corrections table of §4.4 (include, name, radius, points, delete, *Preview selected correction*, show sources / targets); *Undo* / *Redo* (`Ctrl+Z`, `Ctrl+Y` or `Ctrl+Shift+Z`), Escape or right click cancels the pending action, `Ctrl+Enter` saves; *Advanced* (stiffness, field spacing, auto update, modifiable corrections, *Calculate*); the pinned *Save*, *Save and approve*, *Discard* and *Revert to automatic normalization* (asks first). **Save and revert go through the pipeline** (§9.1): the panel hands them to a `WarpRefineHost` on a worker; the application's host (`crates/dbsloc-app/src/refine_view_host.rs`) calls `norm_refine::check_changes` (the full fit without writing; a fold opens the question of §3.5), `norm_refine::save_changes` (merges the view's corrections into the record with `merge_changes`, keeping `created` by name and a correction's `snap` while its points are unchanged, then runs `save`; a save that fails before its staged set is committed puts the previous record back; *Save and approve* then calls `approve_refine` (an approval that fails after a good save is reported as such, the save stands), which approves `refine` and the normalization as `dbsloc lock approve … refine` does) and `norm_refine::revert`. A test holds the composites of a view save byte-identical to those of the CLI path and the record equal apart from its time stamps. A record of the other frame that holds corrections is refused (`E_REFINE_record`, "switch the frame first"). Without a host (no `dataset_root` in the request) the panel fills `WarpRefineOutput`. The two leftovers of package 7 are done: the atlas-set loader stops when the set changes or the view closes (a cancel token checked before the build and per mesh), and one long-lived fit worker keeps only the newest job. The native-frame order of a smudge in progress is settled (§9.2). Frame time with a real smudge dragged through the tool (release build, 1280×720, three panes, shipped template, synthetic subject): median 11.8 ms, maximum 15.1 ms; refit 44 ms for 100 landmarks, 158–329 ms for 500 (radius 15–50 mm). Not in this package: Snap, the frame switch in the view (the frame stays read-only; packages 9 and 11), the GUI tab (package 11). Points the harness must confirm: §17.

**Status of package 5 (2026-12-05).** Done: §8 in `crates/dbsloc-pipeline/src/reco_remap.rs`, wired into save, revert, `dbsloc norm refine` and the re-application of §7.2, and the `05` §9a amendment; differences as written under §8 *Implementation*.

**Status of package 11 (2026-12-05).** Done, except Snap (package 10): the tab *Refine normalization* in `crates/dbsloc-app/src/refine_norm.rs` (transient, closeable only while it holds nothing, pop-out with `F11` or *Open Refine normalization in separate window*, help-window rows from `warp_refine_app::shortcut_rows()`), opened on a worker from `norm_refine::view_request` (the request's `dataset_root` / `output_dir` come from the application, so the host of package 8 always exists) by *Refine normalization* on the *Normalize* step card (`panels::card_norm_refine`, shown once a normalized scan exists, with *Opening the normalization…* / *Saving the corrections…* while busy), by *Refine…* on the header of the normalization review (after a run) and by the run pause. **Run pause (§7.1):** `norm_refine::RefineHook` (`GateRequest { bids_dir, output_dir, subj_id }` → `GateOutcome::{Saved { corrections, frame }, NoChange, Deferred, Cancelled, Failed}`) is passed in `ReviewSetup.refine`; `run_stage` checks the normalization files, calls the hook and maps the outcome to `ok:refine:<n>:<frame>`, `skip:refine: no change`, `skip:refine: review after all subjects (open Refine normalization for this subject when the run has finished)`, a cancel or a failure; without a hook (`dbsloc run`, runner, server) it stays `skip:refine: needs the application (…)`. The application's hook waits for the answer (100 ms polls, the run's stop flag cancels), the tab shows the banner *The run waits for Refine normalization of sub-<id>. Save the corrections, or close without changes to let the run go on.* with *Close without changes* (asks first when there are unsaved corrections) and *Stop the run*, and a host save (`WarpRefineOutput.applied`, *Save* or *Save and approve*) answers `Saved`; *Discard* answers `NoChange`; a revert does not answer. **Frame switch (§4.6, §9.3):** the *Frame* combo (`WarpRefinePanel::can_switch_frame` / `request_frame_switch`, idle only) hands the shown record to the application (`WarpRefineOutput.switch_frame`), which runs `norm_refine::convert_changes` (`convert_frame` on the record's corrections) on a worker and opens a new panel in the other frame with the converted corrections marked unsaved; the host passes `converted_from`, so that the save accepts the converted corrections over a record of the other frame (the field is not stored). Follow rules, locks and quitting as `08` §11.1.9 (`follow.rs` wording of the tab); the view is locked while a run goes on, except during the pause for its subject (§17 (10)). The testing mode `dbs-localizer refine-normalization` and `warp_refine_cli.rs` (feature `warp-refine-viewer`) are removed. Screenshots of the real application on synthetic data (debug build): the card action (`DBSLOC_APP_SCREENSHOT_ACTION=refine-normalization`) and the pause banner with an injected gate (`refine-normalization-gate`; no run, so the run side of the pause is covered by tests only). Choices: §17.

S ≈ up to 3 days, M ≈ 1–2 weeks, L ≈ 3–5 weeks, each with review. Estimate: about 16–20 weeks for the whole (Snap and native frame included); packages 7–8 are about half of it.

---

## 17. Owner decisions and open questions

**Owner decisions (2026-12-03).**

| # | Topic | Decision |
|---|---|---|
| Q1 | Storage | correction as an extra composite element; automatic warp kept for revert (§5) |
| Q2 | Lead-DBS-readable warps | dense `desc-ants.nii.gz` pair on demand, one export command, not on every run (§10.2) |
| Q3 | Maths | WarpDrive's exact maths by default, plus a fold (Jacobian) warning (§3) |
| Q4 | Order | Lead-DBS order: after `normalize` / `brainshift`, before `reconstruct`; remap reconstruction coordinates only when refining after a reconstruction exists (§7, §8) |
| Q5 | Re-normalization | keep the landmarks, re-apply them on the new warp, withdraw the approval for re-review (§7.2) |
| Q6 | v1 scope | Snap and native frame both in v1 (§4.5, §4.6) |
| Q7 | Atlas | the run's atlas set (default DISTAL Minimal), switchable (§9.1) |
| Q8 | Parity fixtures | WarpDrive automated headless in 3D Slicer by script, no human sessions (§15.1) |
| Q9 | Post-op images | through the existing backdrop picker (§9.1) |
| Q10 | Name | *Refine normalization* (§1) |
| O1 | Snap's SyN parameters | read from the installed *QuickSyN* preset by harness case (d), pinned in §4.5 |
| O2 | brain-shift step and refinement | box and masks through the automatic warp, corrected template images through the refined one, re-applied by refine (§7.3, `18` §3.2–§3.3, §5) |
| O3 | Lead-DBS method string | the export writes a Lead-DBS-recognised `method` so Lead-DBS offers WarpDrive on our data (§10.2) |
| O4 | Import of Lead-DBS refined dense warps as our normalization | not in v1 |
| O5 | Lead-DBS segmentation saving (§2.4) | not in v1 |
| O6 | Stored grid for templates finer than 1 mm | keep 1 mm (§3.3) |
| O7 | Tool-level parity without a visible window | a hidden main window is accepted (§15.1) |

**Open questions.** None needs an owner decision. The harness settles four facts before the work packages that depend on them: the meaning of the SVD cutoff (§3.2, package 2), the Lead-DBS method name (§10.2, package 6), the curve type of drawn lines (§4.3, package 8) and the *QuickSyN* parameters (§4.5, package 10).

**UNSPECIFIED, open after package 4 (2026-12-05).** (1) The meaning of the SVD cutoff (§3.2): package 4 ran before the harness (package 2), so it uses what FW-L1 implements, an absolute cutoff of 1e-6 on the singular values of the system matrix (`fastwarp_reg::landmark::DEFAULT_SINGULAR_VALUE_CUTOFF`); harness case (a) must confirm or replace it. (2) The Lead-DBS method name (§10.2): read from the Lead-DBS checkout in package 6 (`ANTs (Avants 2008)`, sources under §10.2); harness case to confirm it against an installed Lead-DBS. (3) Native frame (§4.6, package 9): the fold mask and the stored grid voxel were not written for the native frame; §3.5 and §3.3 are amended to what package 9 does (template brain mask through the automatic inverse; `max(finest anchor voxel, 1 mm)`). The dropped Snap undo state on a frame switch is our reading.

**UNSPECIFIED, chosen in package 7 (2026-12-05; the simplest option unless WarpDrive's behaviour is known).** (1) The cubic kernel for the correction on the interaction grid is Catmull-Rom; outside that grid the correction is zero. (2) The dense field `F` (template frame: the automatic forward chain; native frame: the automatic inverse) is composed on the fixed image's grid, coarsened to an isotropic 1 mm when that grid is finer, so a 0.5 mm anchor or template does not need about 1 GB; the native interaction grid follows §3.3 (the anchor grid). (3) Native frame order of a smudge in progress: `x + w + v(x + w)`, the order of the template frame, where §9.2 writes `I(x + v(x) + w(x))`; both agree to first order; settled in package 8, §9.2 amended to this order. (4) The *Template* toggle switches between 0 and the last opacity above 0 (50 % the first time). (5) Without a tool (package 7), a left click or drag moves the crosshair. (6) `R` resets zoom and pan to the whole slice (zoom 1), as in Refine localization, not to the 80 mm start view. (7) Window / level start at the 0.5–99.5 percentile range of each image, as in Refine localization; Shift + left drag changes the subject image only. (8) The status line's minimum Jacobian is taken on the interaction grid without the brain mask; the saved value (§3.5) stays the one on the stored grid inside the mask. (9) The panel keeps no state between sessions (layout, zoom, opacity, picks); the host decides in package 11. (10) `dbs-localizer refine-normalization <request.json>` is a testing entry point, not a user feature, until package 11. (11) The frame is read-only in the panel. (12) The dense field `F` differs from the chain by up to about 0.02 mm where the grids differ (trilinear resampling). (13) The status line counts the corrections and landmarks of the correction the panes show (the last fit), and says so when a newer change could not be computed. (14) A superseded refit stops before its expensive steps; the atlas-set loader is not cancelled (rare, user-driven); a single long-lived fit worker is left to package 8 (both done there). (15) Load errors of the correction, the images and the atlas set open a window with *Copy* and *Close*, besides the short note in the controls.

**UNSPECIFIED, chosen in package 8 (2026-12-05; WarpDrive's behaviour where the Lead-DBS checkout shows it, else the simplest option; *harness* marks what case (b) must confirm, SlicerNetstim not being available here).** (1) *Harness:* the drawn line and the smudge path are a Catmull-Rom curve through the points (16 subdivisions per segment) resampled every 1 mm along it; the end point is added when the remainder is longer than half a step, else it replaces the last sample (§17 open question on the curve type). (2) The smudge radius in voxels rounds half to even (Python's `round`); at `r = 0` only the nearest voxel moves, with weight 1; a click without a move stores a one-point smudge, as WarpDrive does. (3) *Harness:* the smudge field `w` and the field `u` of the undo-current rule are read on the interaction grid with the Catmull-Rom kernel of package 7 (1); smudge targets solve `t + w(t) = p` by fixed-point iteration. (4) Draw *to* / *from nearest structure* cuts the shown structures with the pane's plane by the outlines' marching squares on the pane grid (§9.2), not by a cut of the mesh; the closed contours are triangulated by ear clipping (a fan when that fails) without cutting out holes; the name is `<atlas set name>_<structure>`, made unique with `_2`, `_3`. (5) Undo and redo keep snapshots of the corrections, stiffness and field spacing, 200 steps; one drag of a slider or value is one step (D11). (6) The table radius is clamped to 5–50 mm like the slider (§4.1; WarpDrive's table accepts 1–50 mm); radii are kept to 0.1 mm everywhere (slider, table, new corrections); names are trimmed, must not be empty and must be unique. (7) *Harness:* with *modifiable corrections* on, the temporary field of the new correction is fitted alone on the interaction grid and the earlier targets are moved by its inverse (fixed-point iteration). (8) *Preview selected correction* moves the crosshair to the centroid of the targets. (9) A new correction waits until a running fit ends, so the undo-current rule uses the newest field. (10) The shrink / expand ring runs counterclockwise on screen, from the pane's right toward its top. (11) Point to point and the click tools act on release; the pending source shows a preview arrow. (12) *Auto update* starts on (D9). (13) *Save* without a change does nothing; *Save and approve* of a record that is applied and unchanged (or with no record and no corrections) only approves, as `dbsloc lock approve … refine` does, and writes nothing else; after a revert the view counts as unsaved, so *Save* applies the shown corrections again. (14) Without a host the testing shell prints `{"save": <record>, "approve": <bool>}` or `{"revert": true}` on stdout. (15) The view's frame is read-only; a view save onto a record of the other frame with corrections is refused. A view save without a record makes a new one; importing a Lead-DBS session stays with `dbsloc norm refine`. (16) The host builds its run options as `dbsloc norm refine` does (dataset, subject, output directory; the template comes from the normalization record). (17) The testing window does not close while a save, check or revert runs; a fit that panics reports an error and the worker goes on.

**UNSPECIFIED, chosen in package 11 (2026-12-05).** (1) The GUI asks for the step with the box *Refine by hand after Normalize* in the options of *Normalize* (`StageSettings.refine_after_normalize`, saved with the settings, unticked by default), not with a row in the step list: the step has no card of its own, and its action sits on the *Normalize* card; the box adds `refine` only to runs that include `normalize` (also each subject of a batch). (2) With the review *After all subjects* the stage does not wait and ends `skip:refine: review after all subjects (…)`; there is no queue like Lead-DBS's *Save and Next* yet, the tab is opened from the step card after the run. (3) With the review *Off* the run still pauses, because the step was asked for explicitly. (4) *Refine…* in the registration review is enabled only after a run (during a run the review answers its own gate and the pause follows); it opens the tab and leaves the review open. (5) The atlas set defaults to DISTAL Minimal when listed, else the first set (the run has no atlas choice of its own). (6) The tab keeps no state between sessions (frame, tool, radius, panes start fresh). (7) Opening the tab, also from a pause, leaves guided mode. (8) While a pause, a save or a frame switch is pending, the tab stays on its subject and shows the follow banner; a closed tab, a closed application or a failed opening answers the pause (`NoChange`, `Cancelled`, `Failed`). (9) The frame switch carries every correction, included or not, starts a fresh undo history and counts as unsaved even when there is nothing to carry. (10) A run that includes `preprocess`, `precoreg`, `coreg` or `normalize` closes the tab (its images change); runs of later steps keep it, and runs wait while it opens, saves or holds unsaved corrections. While a run goes on, the view is locked (`WarpRefinePanel::set_locked`: crosshair tool, tools, table, *Advanced*, frame switch, undo, save and revert off, the reason shown), except while the run waits for the subject the tab shows, so a save never writes beside a running step and no unsaved corrections pile up for the next pause. *Refine…* in the registration review is off, with the reason, while the tab could not open (run, batch, unsaved corrections, import). (11) The pause screenshot injects a gate request instead of running the pipeline.

---

## 18. References

- Oxenford S, Ríos AS, Hollunder B, et al. (2024) WarpDrive: Improving spatial normalization using manual refinements. *Med Image Anal* 92:103041. doi:10.1016/j.media.2023.103041.
- Shusharina N, Sharp G (2012) Analytic regularization of landmark-based image registration (Gaussian radial basis functions). *Phys Med Biol*. (plastimatch)
- Avants BB, Epstein CL, Grossman M, Gee JC. Symmetric diffeomorphic image registration with cross-correlation. *Med Image Anal* 2008;12(1):26–41.
- Horn A, Kühn AA. Lead-DBS: a toolbox for deep brain stimulation electrode localizations and visualizations. *NeuroImage* 2015;107:127–135.
- SlicerNetstim, https://github.com/netstim/SlicerNetstim (BSD 3-Clause), commit `4e3d55a`.
- Feasibility study of 2026-12-03 (session scratchpad, not in the repository).

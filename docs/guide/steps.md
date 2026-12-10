# The processing steps

The pipeline runs its steps in a fixed order. On the command line they have these names (for
`dbsloc run --stages` and `dbsloc lock`):

`bids`, `preprocess`, `precoreg`, `coreg`, `normalize`, `brainshift`, `refine`, `reconstruct`,
`orientation`, `vat`, `visualize`

`bids` finds the subject's scans in the dataset. `brainshift` (brain-shift correction) is off by
default ([Brain-shift correction](#brain-shift-correction)), and `refine` (Refine normalization) runs only when it is asked for
([Refine normalization](#refine-normalization)). Each step uses the results of the steps before it; when a step is
computed again, the approvals of the steps after it are withdrawn ([Running steps
again](rerun.md)). The registration steps run on the graphics card or with the bundled ANTs
programs on the processor ([Engine](pipeline.md#engine)); `--preprocess-backend`,
`--coregister-backend` and `--normalize-backend` choose the engine per step on the command line.

The detailed behaviour of every step is written down in the specifications in
[`specs/`](../../specs), linked from each section below.

## Preprocessing

`preprocess` corrects slow brightness changes across the anchor scan with N4 bias-field
correction and writes `preprocessing/anat/sub-<id>_…_desc-preproc_T1w.nii.gz` (for a T1w
anchor). In the application it is the *Preprocess MRI / CT* card.
Specification: [`specs/02_preprocessing.md`](../../specs/02_preprocessing.md).

## Rigid alignment to the template

`precoreg` aligns the anchor rigidly with the template, which roughly places it in template
orientation; only the image header changes. Once its image exists, it is the anchor for the
coregistration, the normalization, the registration review and everything after. It needs the
template, like the normalization. It runs automatically before *Coregister* or *Normalize*;
`--no-coreg` drops it together with the coregistration.
Specification: [`specs/02_preprocessing.md`](../../specs/02_preprocessing.md) §6.

## Coregistration

`coreg` aligns every other scan of the subject rigidly to the pre-operative anchor: a pre-op T2w,
the post-operative CT and every post-operative MRI. For a CT several starting positions are
tried, so large head tilts are handled. The aligned scans are written to `coregistration/anat/`
with `space-anchorNative` in their names, the transforms to `coregistration/transformations/`,
and a record of how it was done to `coregistration/log/`. The run then pauses for the
[registration review](review.md).
Specification: [`specs/03_coregistration.md`](../../specs/03_coregistration.md).

## Normalization

`normalize` warps the anatomy non-linearly into template space with the SyN method of ANTs
(Avants et al. 2008), after rigid and affine stages. With a pre-op T2w and a T2 template, T1w and
T2w are registered together (*Multispectral (T1w + T2w)*); `--no-norm-multispectral` uses the T1w
only. The registration grid is by default the template's own voxel size (1 mm for the bundled
template); on the graphics card, a default grid that does not fit into its memory is made
coarser step by step, with a warning (a grid you chose is never changed). The normalized scans go to `normalization/anat/`; the forward and inverse
warps go to `normalization/transformations/` as `.h5` files, together with the linear part as
ITK `.mat` files. The run then pauses for the [registration review](review.md).

A *subcortical refine* (as Lead-DBS's option of that name, after Schönecker et al. 2009) adds one
more SyN stage that only the region of a coarse subcortical mask of the template drives. It is off
by default: on the Lead-Tutor test data it made the electrode positions less accurate, so it is
meant for runs that should follow Lead-DBS; set the environment variable `DBSLOC_ANTS_SCRF=1` to turn
it on for `dbsloc run`. It uses the subcortical mask of a Lead-DBS installation when the Lead-DBS
atlases directory points to one, the mask of the template's own space when the installation has
one, and otherwise the program's own coarse mask. Before any registration the step checks that the mask can be read, is not empty and
overlaps the template, and otherwise stops with `E_SCRF_mask`; `dbsloc run --plan` shows the mask
or the error. With `DBSLOC_ANTS_SCRF` unset an approved normalization is kept as it is; with `1`
or `0` it is redone when it was made otherwise, or with another mask.

By default the whole-brain SyN stage uses the program's own schedule with the step sizes of
Lead-DBS's preset (`leaddbs_transform`); on the Lead-Tutor cohort this lowered the mean error from
1.151 mm to 1.041 mm and adds about 0.4 to 1.2 s per subject on a laptop integrated GPU.
`DBSLOC_SYN_PRESET=ours` restores the previous step sizes. The template space bridge and the
registration of the group flip keep the program's own settings. The environment variable
`DBSLOC_SYN_PRESET=leaddbs` runs the whole-brain SyN stage
with the settings of Lead-DBS's preset *Effective: Low Variance, Default* (its step sizes and its
schedule, kept in millimetres) instead of the program's own (`ours`); the similarity
measure and the rigid and affine stages stay the program's. As with the refine, an approved
normalization is redone only when the variable is set and the approved one was made with a different
preset. `leaddbs_schedule` takes only the schedule (iterations, shrink factors, smoothing) of that
preset with the program's own step sizes, and `leaddbs_transform` only its step sizes with the
program's own schedule; the subcortical refine takes the step sizes of the whole-brain preset.

Also for testing, `DBSLOC_LINEAR_CHECK_MASK=1` guards the rigid and affine stages against a wrong
match (for example a template that ends up too small and too high when the scan reaches far below
the brain): they run a second time with the similarity measure restricted to the brain mask that
lies beside the template (`brainmask.nii.gz`), and that result is used only when it places the
brain more than 10 mm from the first one on average. The record says whether it was used. The
option needs the GPU registration backend; with `--reg-backend ants` the step stops with
`E_LINEAR_CHECK_backend`. With the variable unset an approved normalization is kept; with `1` or
`0` it is redone when it was made otherwise. Off by default.

For a template in another space than MNI152NLin2009bAsym, the step also builds (once, and keeps)
a registration from the bundled template to it, so that the reconstruction can also be reported
in MNI152NLin2009bAsym space and the atlases can be shown on the chosen template.
Specification: [`specs/04_normalization.md`](../../specs/04_normalization.md).

## Brain-shift correction

`brainshift` corrects the small shift of the brain between the pre-operative scan and the
post-operative CT or MRI (air entering the skull during surgery), as Lead-DBS's *subcortical
refine* does (after Schönecker et al. 2009). It registers the coregistered post-op image again to
the anchor, affine and only inside a box around the deep brain structures, and then inside a coarse
(and optionally a fine) subcortical mask carried from the template through the normalization.

It is off by default, because it changes every electrode coordinate and should be reviewed. On the
command line `--brainshift` turns it on, and so does naming it in `--stages`
(`dbsloc run my-study 01 --stages brainshift`). It needs the normalization.

Two sets of subcortical masks can be used:

- *Program's own masks, built from the AHEAD and MASSP 2.0 atlases (thalamus, striatum, pallidum,
  subthalamic nucleus, red nucleus, substantia nigra)*: the AHEAD atlas masks of the globus
  pallidus, subthalamic nucleus, red nucleus and substantia nigra and the MASSP 2.0 atlas maps of
  the thalamus, caudate, putamen and nucleus accumbens, joined with part of the template brain mask
  and shaped to cover the same region as Lead-DBS's masks. They are used unless the next set is
  found, and they offer the coarse step only.
- *Lead-DBS's masks (from <folder>)*: used when `--leaddbs-atlases-dir` (or the *Lead-DBS atlases
  directory* in the application) points to a Lead-DBS installation that has its subcortical masks.
  Only they offer *coarse, then fine*.

The record `brainshift/log/…_desc-brainshiftmethod.json` says which set was used (`mask_source`:
`dbsloc` or `leaddbs`, the files in `mask_files` and their SHA-256 in `mask_sha256`), and the
methods text names it. The program's own masks do not yet pass the comparison with Lead-DBS's
masks: on ten test subjects the corrected positions differed from those with Lead-DBS's masks by
about 0.1 to 0.2 mm with the coarse mask (median 0.15 mm, for corrections of 0.3 to 1.9 mm). Use
Lead-DBS's masks when the results must match Lead-DBS. The program does not download Lead-DBS's
masks: they come only inside Lead-DBS's data package of several gigabytes, which has no fixed
download address and no stated licence for them.

The mask choice (`coarse`, the default, `coarse_fine` or `none`) is the run option
`brainshift_mask` and has no flag. `coarse_fine` with the program's own masks stops the run before its
first step with `brainshift: E_SCRF_fine: …`, which names the fix: set the Lead-DBS folder (or,
when one is set, says that it has no masks), or use `coarse`.

The step checks its input and its result:

- **CT signal.** With a post-op CT, the step stops before registering when more than 5 % of the CT
  voxels inside the coarse mask are empty after the CT's intensities are mapped to the brain range
  (`brainshift: E_SCRF_moving: …`): such a CT holds no usable signal near the deep brain
  structures, and the correction would fail. Check the CT and its coregistration. To compute the
  correction anyway, tick *Run even if the CT signal check fails* on the card, or set the run option
  `brainshift_override_ct_check`; the record and the methods text note it.
- **Result limits.** A coarse result that moves the coarse region by more than 10 mm or scales it
  by more than 10 % has failed, and the step stops with `brainshift: E_SCRF_limits: …`. There is no
  override.
- **Dropped stages.** On the GPU (or in-process) engines a stage whose similarity measure has no
  usable sample is dropped, as ANTs does, and the record lists it under `reg_dropped`. If the coarse
  masked stage is dropped, no masked correction was computed and the step stops with
  `brainshift: E_SCRF_dropped: …`. If only the fine stage is dropped, the coarse result is applied,
  the record says `applied_mask: coarse` with the reason (`fine_guard.dropped`), and the review shows
  it.
- **Fine step.** With *Coarse, then fine*, the fine step is not used when it moves the fine region
  by more than 2.5 mm on average, or changes a scale by more than 12 %, compared with the coarse
  result: the coarse result is applied, a warning names both values, and the record
  (`fine_guard`, `applied_mask`) and the methods text say so. The review then offers *Use the fine
  result*, which computes the correction again and keeps the fine step's result; the run option
  `brainshift_override_fine_guard` does the same without the review. On a post-op CT the fine step is
  unstable (ANTs itself gives results up to about 2 mm apart from one run to the next), so the card
  warns when it is chosen for a CT; the coarse mask is recommended.

With ANTs, *Coarse, then fine* runs as two `antsRegistration` calls, the coarse one and then the
fine step starting from its result, so that the fine step can be checked.

The results go to `brainshift/` with Lead-DBS's file names, so Lead-DBS reads them and this
program reads Lead-DBS's. The step then pauses for the [registration review](review.md) with two
images: the post-op image over the anchor before and after the correction. The correction is used
only after it is approved: approving writes `brainshift/transformations/…_desc-scrf.mat`, which
switches it on, and rejecting removes that file. With `--no-checkreg` it is used at once,
unreviewed. While it is on, the reconstruction keeps the uncorrected positions in `native`, adds
the corrected ones as `scrf` and maps the template positions from the corrected ones; corrected
post-op scans are written as `…_rec-brainshift_…` in `coregistration/anat/` and
`normalization/anat/`. A correction of more than 5 mm logs a warning. Turning the step off again
does not switch off a correction that is already in use: the `…_desc-scrf.mat` of the earlier run
still applies, and a run with the step off says so in a note; reject the correction in the review
or delete that file to stop using it.

In the application, tick the *Brain-shift correction* card (between *Normalize to template* and
*Reconstruct electrode*) and choose the *Mask* beside it; the masks are read from the *Lead-DBS
atlases directory* shown on the same card (the setting is shared with *Write electrode image*).
Below the mask the card names the set in use with the words above. With the program's own masks,
*Coarse, then fine subcortical mask* cannot be chosen, and the card says: *For Lead-DBS's own
masks and the fine step, set your Lead-DBS folder as the Lead-DBS atlases directory below.* The
review shows the two images, the computed shift (mean and largest, in millimetres), the mask and
the set of masks. While a run waits there, *Compute again with this mask* computes the correction again with
the mask chosen in the review, replaces the two images and waits again; the chosen mask is also
kept as the card's setting. A review opened later from the card cannot compute again: choose the
mask on the card and run the step again. Rejecting means that the correction is not applied:
approve a recomputed result, or run without the brain-shift step. When the correction changes
after a reconstruction (switched on, off, or computed again), the 3D Viewer shows a warning above
the scene until *Reconstruct electrode* runs again, and the `visualize` and `vat` steps and a
`.mat` export after Refine normalization log one.
Specification: [`specs/18_brainshift.md`](../../specs/18_brainshift.md).

## Refine normalization

`refine` corrects the automatic normalization by hand where it misses the deep brain structures,
as Lead-DBS's *WarpDrive* does (Oxenford et al. 2024). Each correction is a set of landmark pairs:
a point of the template and the point where it should land, with a radius of influence. The
landmarks are turned into a smooth displacement field (Gaussian radial basis functions) that is
added to the normalization as one more transform; the automatic warp is kept, so the correction
can be taken back. A record can also be made in the subject's own space (`"frame": "native"`,
as *WarpDrive*'s *Inverse* view): its landmarks are points of the anchor image, and the correction
is applied there, before the warp to the template.

In the application the corrections are drawn in the *Refine normalization* tab. Open it with
*Refine normalization* on the *Normalize* step card (shown once the normalization exists) or with
*Refine…* in the registration review of the normalization after a run. To correct every subject
during a run, tick *Refine by hand after Normalize* in the options of the *Normalize* step: the run
then pauses after the normalization (and the brain-shift correction, when it is on) and opens the
tab. Saving the corrections lets the run go on; *Close without changes* leaves the normalization
as it is and lets the run go on (it asks first when there are unsaved corrections); *Stop the run*
ends the run there. With the review set to *After all subjects* the run does not pause; open the
tab from the step card when the run has finished. The pause also happens with the review *Off*,
because it was asked for explicitly.

The tab shows the template (or, in the native frame, the anchor image) in three panes with the
subject image through the corrected normalization, the template as an overlay and the outlines of
the chosen atlas set (DISTAL Minimal by default). The tools are *Smudge*, *Draw* (to or from the
nearest structure, or to a line you draw), *Point to point*, *Shrink / Expand* and *Fixed point*;
the corrections table edits each correction's name, radius (1 to 50 mm) and whether it is included, and
*Undo* / *Redo* step through every change. *Frame* switches between *Template space* and *Native
space* and carries the corrections to the other frame; the result counts as unsaved until it is
saved. *Save*, *Save and approve* and *Revert to automatic normalization* do the same as the
command below. The tab follows the subject selection like *Refine localization*: with unsaved
corrections it asks first, and while a run waits for it or a save runs it stays on its subject.
While a run goes on, the tab only shows the normalization (except when the run waits for this
subject); correct and save when the run has finished. A run that computes the normalization (or a
step before it) again closes the tab. *Open Refine
normalization in separate window* (or `F11`) shows it in its own window.

*Snap* fine-tunes the targets of the corrections with a short registration: one SyN stage
registers the image, as the current refined normalization shows it, to the template (in *Native
space*, the template to the image), after lining up their centres of mass, and moves the targets by
the result. *Last correction* registers
a box around the targets of the last correction (at least 30 mm on each side) and moves only those
targets; *All corrections* registers the whole image and moves the targets of every correction.
*Auto apply* runs Snap after each new correction. *Cancel Snap* stops it and keeps the targets;
*Undo* takes a snap back. Snap runs on the graphics card when the normalization does, else with
ANTs. Its settings follow the SyN stage of the SlicerANTs *QuickSyN* preset, as read from its source
(SlicerANTs commit 2a55324); a comparison with WarpDrive's Snap in 3D Slicer is still open.
Excluded corrections are not snapped. If you change a correction while Snap runs, its result is
dropped; locking or closing the tab cancels it.

On the command line the step applies a saved refinement record,
`warpdrive/sub-<id>_desc-refinement.json`, with `dbsloc norm refine my-study 01`; `--revert` goes
back to the automatic normalization and keeps the record. `dbsloc run` skips the step
(`skip:refine: off`, or, when `--stages` names it, a note that it needs the application). Applying a refinement writes the corrected warps under the normal names,
keeps the automatic ones as `…_desc-automatic_…`, warps the normalized scans again and writes the
approval of `refine` as not approved; `dbsloc lock approve my-study 01 refine` approves it and the
normalization, as Lead-DBS's *Approve Normalization* does. It warns when the correction folds the
image. A reconstruction that already exists is moved with the correction: its template-space
positions are computed again from the subject-space ones (CT) or carried through the old and the
new warp (post-operative MRI); manual corrections, rolls and reviews are kept. If that fails, the
step says so and `reconstruct` must run again. When the normalization is computed again, the saved
landmarks are applied again to the new warp, the reconstruction is moved along, and the
registration review of the normalization notes that its images include the refinement.

To open the result in Lead-DBS, `dbsloc norm export-leaddbs my-study 01` writes the normalization
as the two dense warp files Lead-DBS reads (`normalization/transformations/…_desc-ants.nii.gz`),
with the refinement's landmarks in `warpdrive/` for Lead-DBS's *WarpDrive*, and labels the
normalization log with Lead-DBS's method name, which gets the subject past Lead-DBS's check before
it starts *WarpDrive* (only while the normalization is not approved there). *WarpDrive* itself
does not find the subject's scans yet: Lead-DBS looks for the coregistered
pre-operative scans under its own file names, which this program does not write. The export is
never part of a run; after a
later change to the normalization the step notes that the exported files are out of date. It
does not overwrite warp files that Lead-DBS wrote itself; move them away first. In the
other direction, when `warpdrive/` holds a *WarpDrive* session from Lead-DBS and there is no
refinement record yet, `dbsloc norm refine` imports its corrections (in the frame the session was
made in) and fits them on this
program's normalization (a session that Lead-DBS already merged into its warp files holds no
corrections and is not imported).
Specification: [`specs/19_refine_normalization.md`](../../specs/19_refine_normalization.md).

## Reconstruction

`reconstruct` finds each lead and its contacts in the post-operative scan and writes them in the
subject's own (native) space and in template space. It needs the [electrode
model](concepts.md); the contacts are placed from the model's geometry. The *Method*
(`--recon-method`) chooses how the leads are found:

| Method | On a post-op CT | On a post-op MRI |
| --- | --- | --- |
| *Automatic* (`auto`, recommended) | a PaCER result exported beforehand, if one is present; else TRAC/CORE on the coregistered CT, with the points warped to the template | TRAC/CORE on the normalized scan in template space |
| `trac_core` | TRAC/CORE on the coregistered CT | TRAC/CORE on the normalized scan |
| `trac_core_native` | TRAC/CORE on the coregistered CT | refused: needs a CT |
| PaCER (`pacer`) | a PaCER result exported beforehand, if one is present; else PaCER (Husch et al. 2017) on the coregistered CT | refused: PaCER needs a CT |

PaCER is an optional component under its own licence; the release packages include it
([Licences](../licence.md)).

On a post-operative MRI in which the lead appears bright, *Metal appearance: Bright metal
artefact* (`--recon-bright-metal`) traces it as bright metal. If only one lead is found, the step
still succeeds with one lead and a warning.

Each lead is stored with its markers: *head* is the centre of the deepest contact level, *tail*
the 4th contact level from the bottom (the top level on leads with fewer levels). The result is
`reconstruction/sub-<id>_desc-reconstruction.json` and a Lead-DBS compatible
`sub-<id>_desc-reconstruction.mat` beside it ([Outputs](../outputs.md)). After the step, the 3D
scene is written and, when a display is available, opened. Check every lead and correct it where needed ([Checking and
correcting the electrodes](correction.md)).
Specifications: [`specs/05_reconstruction.md`](../../specs/05_reconstruction.md),
[`specs/09_electrode_models.md`](../../specs/09_electrode_models.md),
[`specs/10_pacer.md`](../../specs/10_pacer.md),
[`specs/12_reconstruction_mat_and_manual.md`](../../specs/12_reconstruction_mat_and_manual.md).

## Orientation of directional leads

`orientation` estimates the roll of a directional lead, its rotation about its own axis, from the
artefact of the orientation marker in the post-operative CT, following the DiODe approach. It is
**experimental**. It estimates Boston Scientific Vercise Directed, Vercise Cartesia HX and
Cartesia X and Abbott Directed 6172 / 6173; other directional models, Medtronic SenSight
included, are reported as not supported, and leads without segments are left alone. It needs a
post-operative CT; for a subject with a post-operative MRI the step is skipped. The result is
written into the reconstruction file. You can set or accept the roll by hand in *Refine
localization*.

A second method, `roll_fusion_v1`, is being built for all directional leads; today it covers
Medtronic SenSight B33005 / B33015 and is **experimental**: it has been checked on simulated CTs
only, so it is not chosen automatically. To try it, set the run option `orientation_method` to
`roll_fusion_v1` (or the environment variable `DBSLOC_ORIENTATION_METHOD=roll_fusion_v1`). It
needs no training data: it compares the CT slices across the lead with slices computed from the
metal parts of the lead model, at every roll angle. Each lead gets one of these results:

- **resolved**: one roll, with a 95 % interval;
- **ambiguous**: two or more rolls fit the image; the best one is written and the others are
  listed as candidates, so check the lead in *Refine localization*;
- **low_signal**: the roll cannot be determined from this image (for example thick slices or a
  lead tilted strongly against the slices); the markers are left as they were.

A next version, `roll_fusion_v2` (also experimental, not chosen automatically), follows
a slightly bent lead axis, ignores a pattern of the segmented contacts that comes from the lead's
tilt against the CT slices, and widens the 95 % interval when its separate pieces of evidence
disagree. Since its version `roll_fusion_v2.1` it also estimates the Boston Scientific and Abbott
leads listed above: it allows for an orientation marker of uncertain width, and it reports
`low_signal` instead of `ambiguous` when only the segmented contacts show a direction (they fit
three rolls 120° apart, and only the marker tells them apart). For these leads the default method
stays the DiODe approach. To try it, set `orientation_method` to `roll_fusion_v2` (or
`DBSLOC_ORIENTATION_METHOD=roll_fusion_v2`); `roll_fusion_v1` stays available.

Specification: [`specs/06_orientation.md`](../../specs/06_orientation.md) and
[`specs/20_rotation_detection.md`](../../specs/20_rotation_detection.md).

## Volume of activated tissue

`vat` computes the electric field and the volume of activated tissue for the saved stimulation
settings of the subject, and is skipped when there are none. See [Stimulation and the volume of
activated tissue](stimulation.md).
Specification: [`specs/07_vat.md`](../../specs/07_vat.md).

## Visualization

`visualize` writes the 3D scene, `reconstruction/viz/scene_manifest.json`, that the [3D
viewer](viewer.md) opens. The same file is also written after every reconstruction.
Specifications: [`specs/08_visualization.md`](../../specs/08_visualization.md),
[`specs/11_atlases.md`](../../specs/11_atlases.md).

The order of the steps, the approvals and what a run reports are specified in
[`specs/00_overview.md`](../../specs/00_overview.md).

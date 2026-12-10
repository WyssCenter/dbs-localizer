# Troubleshooting

If your problem is not listed here, see [Getting help](support.md).

## Installation and graphics card

**Windows warns before the installer runs ("Windows protected your PC").** The program is not yet
code-signed. Choose *More info*, then *Run anyway*.

**"No usable graphics driver found" or "Registration runs on the processor".** The graphics card
could not be used, so the application draws its windows and runs the registration on the
processor. Results are the same, but it is slower. Install the current driver from the graphics
card maker; the notice has a button that helps you find it. `dbsloc gpu probe` shows which
graphics card is found and whether it is used (`verdict: GO` means it is).

**The registration does not fit into the graphics card's memory.** With *Auto*, the step
continues on the processor and says so. With *GPU (wgpu)*, choose a coarser *Resolution* on the
*Normalize to template* card (or `--norm-isotropic-mm 1.0`), or use *ANTs (CPU)*.

## Error messages

**"no pre-op anchor" (`E_NO_ANCHOR`).** The subject has no pre-operative MRI in `ses-preop/anat`.
Import one.

**"post-op modality … was requested but … has no post-op … image" (`E_MISS_POSTOP`).** *Post-op
images to use* asks for a CT or MRI that the subject does not have. Set it to *Automatic*.

**"duplicate index rows" (`E_DUPL_RAW`).** Two entries in the subject's list of scans describe the
same kind of scan. Import again with *Replace existing images*, or remove the duplicate entry from
`rawdata/sub-<id>/rawimages.json`.

**"expected …/rawdata/sub-&lt;id&gt;" (`E_NO_SUBJ`) or "not a valid sub-&lt;id&gt; folder name".** The
subject does not exist in this dataset, or its id contains characters other than letters and
digits.

**"no electrode model set".** Choose the *Electrode model* on the *Reconstruct electrode* card, or
pass `--el-model "<name>"`. A name that is not in the list gives "is not in the electrode
catalogue"; the list in the application shows the exact spelling of every model.

**"review not approved".** The run stopped at a registration that has not been approved (for example
in a run with `--headless`). Approve it in the *Registration review* tab or from the step's card,
then run the remaining steps.

**Brain-shift correction stops with `E_SCRF_…`.** The step names the cause:

- `E_SCRF_norm`: the subject has no normalization for the run's template; run *Normalize* first.
- `E_SCRF_fine`: the mask *Coarse, then fine subcortical mask* needs Lead-DBS's subcortical masks. Set your Lead-DBS
  folder as the *Lead-DBS atlases directory* (or `--leaddbs-atlases-dir`), or use the coarse mask.
- `E_SCRF_moving`: the post-op CT holds almost no signal near the deep brain structures (more than
  5 % of its voxels there are empty), or the post-op MRI has none in the box. Check the post-op
  image and its coregistration. To compute the correction anyway, tick *Run even if the CT signal
  check fails* on the card.
- `E_SCRF_limits`: the result moved the deep brain region by more than 10 mm or scaled it by more
  than 10 %, so the registration failed. Check the post-op image, its coregistration and the
  normalization; there is no override.
- `E_SCRF_dropped`: the masked registration had nothing to compare and was dropped, so no
  correction was computed. Check the same images.
- `E_SCRF_mask`, `E_SCRF_mask_empty`, `E_SCRF_box`: a mask file is missing (reinstall, or set the
  Lead-DBS folder), the mask or box lies outside the image, or the template has no link to the
  space of the masks; check the normalization and the template.
- `E_SCRF_singular`: the registration gave no usable result. Check the post-op image and its
  coregistration.

A warning that *the fine step was rejected* is not an error: the coarse result is applied, and the
review offers *Use the fine result* ([Brain-shift correction](guide/steps.md#brain-shift-correction)). If the fine step gives results that differ from run to run, the option *More stable fine step* on the same page may help.

**Refine normalization stops with `E_REFINE_…`.** `E_REFINE_norm`: the subject has no
normalization (or one for another template), or its anchor image is missing; run *Normalize* first. `E_REFINE_record` or
`E_REFINE_landmarks`: the refinement record `warpdrive/sub-<id>_desc-refinement.json` is
unreadable or holds a value outside its range (radius 1 to 50 mm, stiffness 0 to 20, field spacing
0.5 to 10 mm), or the corrections are in another frame than the record (switch the *Frame*
first). `E_REFINE_solve`: the corrections cannot be fitted (the landmark system has no finite
solution); undo the last correction, or raise the *Stiffness* under *Advanced*. `E_REFINE_method`: the normalization has no deformable part to correct.
`E_REFINE_import`: the Lead-DBS *WarpDrive* files in `warpdrive/` do not match each other.
`E_REFINE_export`: `dbsloc norm export-leaddbs` refuses to replace files it did not write, such as
Lead-DBS's own normalization or coregistered scans, or an unimported *WarpDrive* session; move them
away first. It also stops when the coregistered T2w that the normalization used is missing: run `normalize`
again
([Correcting the normalization](guide/refine-normalization.md)).

**DICOM import fails (`E_DCM2NIIX`).** The converter could not read the folder. Make sure the
folder contains the DICOM files themselves (not a ZIP archive), and try one series folder at a
time.

## Electrodes

**A lead was not found.** If only one lead could be traced, the step still succeeds, warns that
the other lead "was not reconstructed and is left out of the file", and the reconstruction
contains one lead. Check the coregistration first (a misaligned CT is the most common cause), then
place the missing lead in *Refine localization*. For a post-operative MRI, try *Metal appearance:
Bright metal artefact*.

**A lead is in the wrong place or tilted strangely.** Look at the coregistration review: the CT's
skull must line up with the MRI. If it does not, reject it and run *Coregister* again, for example
with the other engine. Otherwise correct the lead in *Refine localization*
([Checking and correcting the electrodes](guide/correction.md)).

## Downloads

**Downloads fail behind an institutional proxy ("actively refused", "cannot reach …", certificate
errors).** Connectome, template, atlas and backdrop downloads (and the Lead-Tutor upload) look for
a proxy in this order:

1. the environment variables `HTTPS_PROXY`, `HTTP_PROXY` or `ALL_PROXY`, for example
   `HTTPS_PROXY=http://proxy.example.org:8080`; hosts listed in `NO_PROXY` (for example
   `.harvard.edu,figshare.com`) are reached directly;
2. on Windows, for `https` addresses, the proxy of your user account in *Settings > Network &
   internet > Proxy*: a manual proxy with its exceptions, a setup script (PAC) or *Automatically
   detect settings*, the same settings your browser uses. Changes are picked up within 10
   minutes. If that proxy refuses the connection or asks for a Windows sign-in (NTLM), the
   download is tried once without it;
3. otherwise a direct connection.

Server certificates are checked against the certificate store of the operating system, so a proxy
that inspects encrypted traffic works when your IT department has installed its certificate on
the computer (on Linux without a system certificate bundle, the built-in list of public
certificate authorities is used). If downloads still fail, ask your IT department for the proxy address and set
`HTTPS_PROXY` before starting the application. A long connectome download that is interrupted
resumes where it stopped, and an expired download link is requested again automatically.

## The application closed unexpectedly

On the next start it says so and offers *Open log folder*. Please send us the log, after checking
it for patient information ([Getting help](support.md)).

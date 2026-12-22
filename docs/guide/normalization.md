# Normalization

{func}`~fastwarp.register_syn` aligns a {term}`moving image` to a {term}`fixed image` with a
{term}`rigid`, an {term}`affine` and a deformable {term}`SyN` stage, in one call, and writes the
result as ANTs transform files. A [stage-list recipe](recipes.md#stage-lists) can choose
another start and other stages, for example only the linear ones. All parameters:
{func}`fastwarp.register_syn` in the API reference.

| Argument | Default | Meaning |
| --- | --- | --- |
| `fixed`, `moving` | required | One [image](images.md) each, or a list of images each (see [Several channels](#several-channels)). |
| `out_prefix` | required | Where the files go: a file-name prefix, or a folder when it ends in `/` (see [Output prefix](#output-prefix)). |
| `iso_mm` | `1.0` | Voxel size of the {term}`registration grid`, in millimetres. |
| `write_warped` | `False` | Also write the warped moving image. |
| `adapter` | `None` | Use the GPU whose name contains this text (case-insensitive). `None` uses `FASTWARP_GPU_ADAPTER` if it is set, and otherwise lets FastWarp choose. Refused with `engine="cpu"`. |
| `engine` | `None` | `"gpu"`, `"cpu"` or `"auto"`. `None` uses `FASTWARP_ENGINE` if it is set, and otherwise the GPU. See [CPU engine](cpu.md). |
| `cancel` | `None` | A {class}`~fastwarp.CancelToken` to stop the run from another thread. |
| `recipe` | `None` | The registration schedule; `None` uses the default. See [Recipes](recipes.md). |
| `outputs` | `"composite"` | Which transform files to write: `"composite"`, `"split"` or `"both"`, one of {data}`~fastwarp.OUTPUT_LAYOUTS`. See [Output files](outputs.md). |
| `fixed_mask` | `None` | A mask in the fixed image's space; every stage uses only the voxels inside it (see [Masks](#masks)). |
| `moving_mask` | `None` | A mask in the moving image's space; every stage uses only the voxels inside it (see [Masks](#masks)). |
| `linear_check_mask` | `None` | A mask in the fixed image's space, usually the template's brain, that checks the rigid and affine stages against a wrong match (see [Scans that reach below the brain](#scans-that-reach-below-the-brain)). Not part of ANTs. |

## What happens in a run

The steps of a run, in order. Steps 4 and 5, with a blue frame, run on the GPU; the others run on
the CPU.

```{raw} html
<div class="fw-flow" role="list" aria-label="Steps of a register_syn run">
  <div class="fw-step" role="listitem"><strong>1. Check</strong>arguments, recipe, GPU and its memory</div>
  <div class="fw-step" role="listitem"><strong>2. Prepare</strong>resample to the registration grid, winsorize</div>
  <div class="fw-step" role="listitem"><strong>3. Centre of mass</strong>starting translation</div>
  <div class="fw-step fw-gpu" role="listitem"><strong>4. Rigid, Affine</strong>mutual information, first image</div>
  <div class="fw-step fw-gpu" role="listitem"><strong>5. SyN</strong>cross-correlation, every image</div>
  <div class="fw-step" role="listitem"><strong>6. Write</strong>Composite.h5 and the other files</div>
</div>
```

1. **Check.** The arguments and the recipe are checked; a mistake raises `ValueError`. Then the
   GPU is opened and the [capacity check](gpu.md#what-fits) runs. If there is no usable GPU, or
   the grid does not fit, the call raises {class}`~fastwarp.GpuUnavailableError` or
   {class}`~fastwarp.GpuCapacityError`. No transform has been computed or written at this
   point; only the output folder may have been created.
2. **Prepare.** Every image is resampled to the spacing of the registration grid (see below).
   Then its intensities are {term}`winsorized <winsorize>`: by default the darkest 0.5 % and the
   brightest 0.5 % of the voxels are clipped to the 0.005 and 0.995 quantiles, and the result is
   rescaled to [0, 1]. The recipe key `"winsorize"` changes the quantiles, or with `None` only
   rescales (see [Winsorizing](recipes.md#winsorizing)). With the recipe key `"histogram_matching"`
   the moving image of each channel is then matched to the histogram of its fixed image (see
   [Histogram matching](recipes.md#histogram-matching)); by default there is none.
3. **Start.** By default the {term}`centres of mass <centre of mass>` of the first fixed and the
   first moving image give the starting translation, as
   `antsRegistration --initial-moving-transform [fixed,moving,1]` does. They are computed on the
   resampled images before winsorizing. A stage-list recipe can start from the identity or from
   a given affine instead.
4. **Rigid, then Affine,** on the GPU: {term}`Mattes mutual information` on the first image of
   each side.
5. **SyN,** on the GPU: {term}`cross-correlation` on every image (or, per image, the metric the
   recipe's `channel_metrics` names), starting from the affine.
6. **Write.** The first moving image is warped onto the registration grid (the `warp_s` step),
   and the files are written.

The [recipe](recipes.md) sets the iterations, resolution levels and metric settings of steps 4
and 5, the start of step 3 and the winsorizing of step 2. A stage-list recipe can also leave
out steps 4 or 5, or repeat step 4 with other settings; the capacity check of step 1 then
covers exactly those stages.

## The registration grid

The registration runs on an isotropic grid with `iso_mm` spacing, built from the first fixed
image: it has the fixed image's origin and direction, and along each axis
`floor((n - 1) * spacing / iso_mm) + 1` voxels, where `n` and `spacing` are the fixed image's
size and spacing along that axis. An axis whose spacing already equals `iso_mm` keeps its size.
{func}`~fastwarp.iso_grid_dims` returns the size:

```python
import ants
import fastwarp

fixed = ants.image_read(ants.get_ants_data("mni"))
print(fastwarp.iso_grid_dims(fixed, 1.0), fastwarp.iso_grid_dims(fixed, 2.0))
```

```{code-block} text
:class: fw-output
(182, 218, 182) (91, 109, 91)
```

The moving images are resampled to the same spacing on their own grids. The displacement fields
in the output files lie on the registration grid. A coarser grid (a larger `iso_mm`) needs less
GPU memory and time; a finer one resolves finer detail. [GPU and memory](gpu.md#what-fits) gives
the memory a grid needs.

## Output prefix

`out_prefix` is joined to the file names as text, as in ANTs: the prefix `out/sub_` gives
`out/sub_Composite.h5`, `out/sub_InverseComposite.h5`, `out/sub_0GenericAffine.mat` and, with
`write_warped=True`, `out/sub__Warped.nii.gz` (two underscores, because the prefix ends in one).
With `outputs="split"` or `"both"` the names are those of ANTs' separate files, such as
`out/sub_1Warp.nii.gz`. [Output files](outputs.md) explains what each file holds and which
direction it maps; the result's `files` lists the paths written.

- A prefix that ends in a path separator names a folder: `out/sub/` gives `out/sub/Composite.h5`
  and so on. The separator is `/`, and on Windows also `\`.
- Pass a folder prefix as a string. `pathlib.Path("out/sub/")` drops the trailing separator and
  becomes the prefix `out/sub`, which gives `out/subComposite.h5`.
- `.` and `..` are text as well: the prefix `.` gives `.Composite.h5`. Use `./` for the current
  folder.
- The folder the files go to is created when it does not exist.

## Result

{func}`~fastwarp.register_syn` returns a dictionary:

| Key | Type | Content |
| --- | --- | --- |
| `engine` | `str` | The engine that ran, `"gpu"` or `"cpu"` (see [CPU engine](cpu.md)). |
| `adapter` | `str` | The GPU, its graphics API and type, for example `"Intel(R) Arc(TM) 140V GPU (16GB) (Vulkan, IntegratedGpu)"`; on the CPU engine `"cpu (f64, N threads)"`. |
| `grid` | `list[int]` | Voxels per axis of the registration grid. |
| `total_s` | `float` | Seconds from opening the GPU or the CPU engine to the end of writing the files, including preparing and uploading the images. |
| `resample_s` | `float` | Seconds to resample the images to the registration grid. |
| `preprocess_s` | `float` | Seconds to winsorize and rescale the images. |
| `linear_s` | `float` | Seconds for the centre-of-mass start and the Rigid and Affine stages. |
| `syn_s` | `float` | Seconds for the SyN stages. |
| `warp_s` | `float` | Seconds to warp the first moving image onto the registration grid. |
| `write_s` | `float` | Seconds to write the output files. |
| `levels` | `list[tuple]` | One tuple per SyN level, coarsest first (see below); with [several SyN stages](recipes.md#several-syn-stages) the levels of each stage, one stage after the other; empty without a SyN stage. |
| `syn_stages` | `list[list[tuple]]` | The same tuples grouped by SyN stage: one list per SyN stage, in order (`[levels]` with one SyN stage, `[]` without). |
| `affine_parameters` | `list[float]` | The 12 parameters of the affine (the 3 × 3 matrix row by row, then the translation in millimetres): the start and every linear stage combined, as in `0GenericAffine.mat`. |
| `affine_center` | `list[float]` | The centre of rotation of that affine, in LPS millimetres. |
| `initial_parameters`, `initial_center` | `list[float]` | The start of the chain: the centre-of-mass translation, the identity, or the given affine. |
| `linear_stages` | `list[dict]` | One dict per linear stage, in order: `transform` (`"rigid"` or `"affine"`), `iterations` per level, `metric`, the final negative mutual information (`None` when the last level ran no iteration or the stage was dropped), and `dropped`, the reason (`str`) when the stage was dropped because an evaluation of its metric had no usable sample, and `None` when the stage ran. |
| `linear_check` | `dict` or `None` | What the check of `linear_check_mask` found: `distance_mm` between the plain and the masked result, and `used_mask`, whether the masked result was used. `None` without that mask (see [Scans that reach below the brain](#scans-that-reach-below-the-brain)). |
| `deformable` | `bool` | Whether a SyN stage ran. |
| `files` | `list[str]` | The paths written, in the order composites, `0GenericAffine.mat`, warps, warped image. |
| `peak_gpu_bytes` | `int` or `None` | The most GPU memory the engine's buffers held at one time during the run. `None` on the CPU engine. |
| `memory_budget_bytes` | `int` or `None` | The memory budget the capacity check used. `None` on the CPU engine. |
| `recipe` | `dict` | The full recipe that ran, every field present. |
| `warnings` | `list[str]` | One entry per linear level skipped because its sample points leave mutual information undefined, and one per linear stage dropped because an evaluation of the metric had no usable sample; each is also emitted as a `UserWarning`. Empty when every level ran. |

Each entry of `levels` is a tuple `(level, grid_size, iterations, converged, energy)`:

| Item | Type | Meaning |
| --- | --- | --- |
| `level` | `int` | Index of the level in its SyN stage, from 0 (the coarsest). |
| `grid_size` | `list[int]` | Voxels per axis of the level's grid. |
| `iterations` | `int` | Iterations the level ran. |
| `converged` | `bool` | `True` when the convergence test stopped the level before its iteration limit. |
| `energy` | `float` | The metric value of the last iteration, the negative cross-correlation (or mutual information) of the first channel (lower is better); 0.0 when the level ran no iteration. |

## Several channels

Pass a list of any number of images on each side to use several
{term}`channels <channel>` in the SyN stage, for example a {term}`T1-weighted and a T2-weighted
<T1w, T2w>` scan:

```python
info = fastwarp.register_syn(
    [template_t1, template_t2], [subject_t1, subject_t2], "out/sub_"
)
```

The names are placeholders for your own images. The Rigid and Affine stages use only the first
channel; SyN uses all of them, each with the weight in `channel_weights` (`1 / channels` each by
default). The further moving images must already be aligned to the first one, for example by a
rigid fit with {func}`~fastwarp.linear_session`. Every channel needs more GPU memory, which is the
only limit on their number; pass all lists to {func}`~fastwarp.fits_gpu` to check.

## Masks

A lesion, a tumour or a resection cavity has no counterpart in the other image. Without a mask
the {term}`cross-correlation` of the SyN stage tries to match it anyway: it shrinks or stretches
the tissue around it, and the deformation near it is wrong, sometimes by millimetres.
`fixed_mask` and `moving_mask` leave such regions out of the metric, as
`antsRegistration --masks [fixedMask,movingMask]` does ({term}`cost-function masking`). The
deformation there is then filled in smoothly from the tissue around it.

```python
import ants
import fastwarp

template = ants.image_read(ants.get_ants_data("mni"))
subject = ants.image_read("sub-01_T1w.nii.gz")
cavity = ants.image_read("sub-01_cavity.nii.gz")
info = fastwarp.register_syn(template, subject, "out/sub-01_", moving_mask=cavity == 0)
```

The file names are placeholders for your own images. A mask can be an `ANTsImage` or a tuple
`(array, spacing, origin, direction)`, on any grid; its non-zero voxels are inside.

- `moving_mask` is in the space of the moving image, for example the subject's scan without its
  cavity (`cavity == 0`, everything but the cavity). Every stage uses it: a rigid or affine
  stage counts a sample only when its transform maps the sample inside the mask, and the SyN
  stages use only the voxels inside it. A recipe that switches it off in every stage refuses it.
- `fixed_mask` is in the space of the fixed image, for example the template's brain. Every stage
  uses it: the linear stages sample only inside it, as a [linear fit](linear.md#masks) does, and
  the SyN stages use only the voxels inside it.
- A [stage-list recipe](recipes.md#mask-switches) can switch either mask off for single stages:
  `"fixed_mask": False` or `"moving_mask": False` on a stage. Both default to
  `True`, so a mask applies to every stage it is allowed on, as `antsRegistration --masks` given
  once. A mask that every stage switches off is refused. With switches, a second SyN stage can
  refine the deformation inside a region of the template only (a "subcortical refine", see
  [Several SyN stages](recipes.md#several-syn-stages)).
- In every SyN iteration, the fixed mask is resampled onto the level's grid through the same
  transform as the fixed image, and the moving mask through the same transform as the moving
  image, with nearest-neighbour interpolation. A voxel counts only where both masks are inside:
  the cross-correlation windows sum only these voxels, a voxel outside has no metric value and
  no gradient, and the metric value is the mean over the voxels inside. This is what ITK's
  `SyNImageRegistrationMethod` and ANTs' neighbourhood cross-correlation do with masks. A
  mutual-information channel also counts only the voxels inside both masks, and measures the
  intensity range of each image over the voxels inside its own mask, as ITK's Mattes metric does.
  With several channels the masks apply to every channel.
- Make a mask generous, a few millimetres larger than the lesion: the gradient of the voxels
  next to it still reads the lesion's edge. Do not make it so large that a coarse level keeps no
  voxel inside both masks; that run fails with {class}`~fastwarp.RegistrationError` (ANTs warns
  and goes on without an update at such a level). A mask with no voxel inside at all raises
  `ValueError` before any work.
- Where a level's voxel centre lies exactly halfway between two mask voxels (a mask on the fixed
  image's grid at an even shrink factor), the GPU's 32-bit arithmetic can pick the other voxel
  than ANTs' 64-bit arithmetic does, so the mask's edge can move by one mask voxel in places.
  The same holds for the moving mask of the rigid and affine stages, which the GPU tests at the
  nearest mask voxel of each mapped sample in 32-bit arithmetic.
- Masks need more GPU memory: each mask is kept on its own grid (4 bytes per mask voxel), and
  each level needs about 13 bytes more per voxel (see [GPU and memory](gpu.md#what-fits)). Pass
  the masks to {func}`~fastwarp.fits_gpu` to check.

The command line takes the same masks as `fastwarp register --mask FIXED_MASK --moving-mask
MOVING_MASK`, and [`fastwarp.ants.registration`](ants.md) takes ANTsPy's `mask` and
`moving_mask`.

### Scans that reach below the brain

The rigid and affine stages compare the whole images with {term}`Mattes mutual information`. When
the moving scan shows much more than the template does, for example the neck and the shoulders,
the best match of the whole images can be a wrong one: a template that is too small and sits too
high, with the brain off by 2 cm or more. `antsRegistration` with the same stages finds the same
wrong match, and the SyN stage does not repair it.

`linear_check_mask` checks the linear stages with a mask of the template, usually its brain mask.
This check is not part of ANTs and is off by default:

1. The rigid and affine stages run as usual, as in `antsRegistration`.
2. They run again from the same start, sampling only inside the mask (in place of `fixed_mask`; a
   stage of a [stage-list recipe](recipes.md#mask-switches) that switches `"fixed_mask"` off runs
   without a mask).
3. The voxels inside the mask are mapped by both results. When they land more than 10 mm apart on
   average, the masked result is used; otherwise the result of step 1 is kept, so a run where both
   agree gives the same files as a run without the check.

The SyN stages then start from the chosen affine; the check does not change them. The result's
`linear_check` reports `distance_mm` (the mean distance of step 3) and `used_mask`.

```python
import ants
import fastwarp

template = ants.image_read("tpl-MNI152NLin2009cAsym_res-01_T1w.nii.gz")
brain = ants.image_read("tpl-MNI152NLin2009cAsym_res-01_desc-brain_mask.nii.gz")
subject = ants.image_read("sub-01_T1w.nii.gz")
info = fastwarp.register_syn(template, subject, "out/sub-01_", linear_check_mask=brain)
print(info["linear_check"])
```

The file names are placeholders for your own images. On the command line this is
`fastwarp register template.nii.gz sub-01_T1w.nii.gz -o out/sub-01_ --linear-check-mask brain.nii.gz`.

On the T1-weighted scans of the open LHSCPD dataset of the [accuracy benchmark](../benchmarks.md)
(40 subjects with anatomical fiducials,
registered to MNI152NLin2009cAsym with the default recipe and the template's brain mask as
`linear_check_mask`), the check chose the masked result for 6 subjects. For 4 of them the default
run had found the wrong match, with a mean landmark error of 23 to 28 mm; with the check the error
was 2.6 to 6.4 mm. The other 2 improved from 6.4 and 6.5 mm to 2.7 and 3.9 mm, and the remaining
34 gave the same result as without the check. On the first 20 of the 32 subjects of the SNSX dataset
(7 T) the check kept
every plain result (the two results were at most 5.3 mm apart).

The check costs a second run of the linear stages: on an integrated laptop GPU they took 6.1
instead of 3.5 seconds, the whole registration 11.8 instead of 8.9 seconds. Use the brain mask of
the template, not a tight mask of a small region: the masked run needs enough of the image to find
the affine, and like a `fixed_mask`, a mask that keeps no voxel inside at a coarse level makes the
run fail. To use a mask in the linear stages always, give it as `fixed_mask` and switch it off
for the SyN stages ([Mask switches](recipes.md#mask-switches)).

## Cancelling a run

A {class}`~fastwarp.CancelToken` stops a run from another thread. The run stops at its next
iteration and raises {class}`~fastwarp.RegistrationCancelled`; no files are written. Cancelling
the token before the run starts also raises it.

```python
import threading

import ants
import fastwarp

fixed = ants.image_read(ants.get_ants_data("mni"))
moving = ants.image_read(ants.get_ants_data("ch2"))
token = fastwarp.CancelToken()
outcome = {}


def run():
    try:
        outcome["info"] = fastwarp.register_syn(fixed, moving, "out/cancel_", cancel=token)
    except fastwarp.RegistrationCancelled:
        outcome["cancelled"] = True


worker = threading.Thread(target=run)
worker.start()
threading.Timer(2.0, token.cancel).start()
worker.join()
print(outcome)
```

```{code-block} text
:class: fw-output
{'cancelled': True}
```

A token stays cancelled; use a new one for the next run. `token.cancelled` tells whether
`cancel()` has been called.

## Threads and repeat runs

While the engine runs, the call lets other Python threads run (it releases Python's global
interpreter lock). The image arrays given to a call are also read without the lock: do not change
them from another thread until the call returns. Two runs with the same inputs on the same GPU give the same transforms
(`tests/test_register.py::test_runs_are_deterministic`).

## The figure on the home page

The figure on the [home page](../index.md) shows a 7 T T1-weighted scan of subject C001 of the
public [SNSX dataset](https://openneuro.org/datasets/ds004470/versions/1.0.1) (CC0) registered
with the default settings onto the MNI ICBM 2009c template from
[TemplateFlow](https://www.templateflow.org). The middle and right panels alternate squares of
the template and of the subject's scan, before and after the registration; where the
registration is good, edges continue across the squares. For the display only, the subject's
intensities were matched to the template's. The script `docs/_scripts/make_figures.py` in the
repository downloads both files, checks them against the SHA-256 that the
[accuracy benchmark](../benchmarks.md) pins, and makes the figure:

```bash
uv run --no-sync python docs/_scripts/make_figures.py --cache ~/fastwarp-figures
```

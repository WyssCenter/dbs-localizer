# Changelog

## Unreleased

## 0.3.1 (2026-12-12)

- Fixed: a Rigid or Affine stage no longer stops the whole registration when an evaluation of
  Mattes mutual information has no usable sample, for example when a line-search trial step of a
  diverging stage maps every sample point outside the moving image. ITK throws in that case and
  antsRegistration 2.6.5 catches the exception, drops the stage and goes on with the next one
  from the transform before it; FastWarp now does the same on the CPU and the GPU and warns
  (`... was dropped: level 3 of 5 (shrink factors 4x4x4): mattes: all samples map outside the
  moving image buffer; ...`) instead of failing with that message. The `linear_stages` entries
  of the JSON summary, of the web results and of the Python result dictionaries have a new key
  `dropped`, and the stage's `metric` is `None`. For Rust callers, `LinearStageResult` has a
  new field `dropped` with the reason (breaking for struct literals), `final_metric` is `None`
  for a dropped stage, and `fastwarp_reg::metric::mi::is_no_valid_sample` tells this error
  apart.

- Fixed: on DirectX 12 with the FXC shader compiler (used when no `dxcompiler.dll` is found),
  joint label fusion on the GPU lost the flag that sends a centre with an unreliable weight solve
  to the CPU, so those centres got weights of 0 and could change labels. The flag is now written
  as 1.0 instead of the bit pattern of the integer 1, which FXC flushed to zero as a denormal.

- Fixed: the inversion of a SyN field could stop one step earlier or later on the GPU than on the
  CPU when its first error equalled the 0.1 voxel tolerance, which happens by construction with
  the default gradient step of 0.1; whether `f32` rounding put it just above decided the result,
  so masked SyN differed from the CPU reference on some GPUs and shader compilers. An error now
  has to exceed a tolerance by a relative margin of 1e-5 for the iteration to go on, on the CPU
  and the GPU alike. For Rust callers, `InvertParams::TOLERANCE_MARGIN`,
  `InvertParams::max_error_limit` and `InvertParams::mean_error_limit` are new.

- Fixed: N4 bias correction of the Rust API (`fastwarp_reg::n4` and `fastwarp_gpu::GpuN4`) could
  leave the brightest voxel out of the histogram of its sharpening step when rounding put its bin
  index just above the last bin, a rule copied from ITK. Whether it counted then depended on
  `f64` or `f32` rounding, so the GPU and the CPU differed by up to about 1e-4 of the intensity
  range and the GPU-against-CPU N4 test failed on some GPUs. That voxel now always counts fully in
  the last bin; the GPU now stays within about 2e-6 of the CPU. N4 output changes slightly.

- New: the accuracy benchmark's `report` also writes `results_rows.csv`, one row per machine,
  dataset and measure, ready to append to the documentation's results table.

- Fixed: the accuracy benchmark's command to install the pinned PyPI wheel
  (`uv pip install --no-config --require-hashes --no-deps --only-binary :all: -r
  benchmarks/fastwarp-pypi.txt`) failed with uv 0.13.7 because the repository's
  `constraint-dependencies` (`scipy>=1.15`) is not pinned; `--no-config` skips it and the
  `exclude-newer` cutoff, and the hashes are still required.

- Fixed: the accuracy benchmark's `summary.png` draws only the panels that have data.

- Fixed: the accuracy benchmark records the CPU name and the physical core count on Windows.

- Documentation: the Accuracy benchmark page, now "Speed and accuracy against ANTs", starts with a
  summary of the results per machine: FastWarp 0.3.0 against ANTs 2.6.5 on 50 registrations with
  a 1 mm grid on an NVIDIA RTX 4090, an NVIDIA RTX PRO 6000 Blackwell Server Edition (Linux GPU
  node) and an Intel Arc 140V integrated GPU (Windows laptop), with run details for each machine
  and a second ANTs run on each for the ANTs vs ANTs agreement. No accuracy metric differs
  significantly from ANTs, and a registration takes 1.6 to 8.8 s against 125.5 to 936.3 s. Every
  measure of every machine is in an interactive table with filters and sorting, read from
  `docs/_static/benchmarks/results.csv`; its machine column shortens GPU names by dropping (R),
  (TM), a memory size such as (16GB) and a trailing GPU. The page is much shorter, and the
  Performance page is merged into it as "Time per step", without the earlier measurements on
  non-public data.

- Documentation: corrections found in an audit of the documentation against the code. The CPU
  engine now appears wherever the GPU was named as required (README, installation, the
  normalization, linear, label-fusion and ANTs guides, and the Python docstrings), with the
  `engine`, `linear_check` and CPU-engine result keys. `antsApplyTransforms --compose` is
  replaced by the real option, `-o [field.nii.gz,1]`. The command-line page, the error page,
  the testing page, the environment page, the GPU table and the glossary are corrected or
  completed (for example the `fits` JSON keys, the `-r` and `-t` file types,
  `--compression-level`, exit status 6, `UnsupportedArgument`, `FASTWARP_BIN` and the wasm
  and installer CI jobs). `fastwarp ants-registration` now also names `.h5` among the start
  files it takes in its refusal text.

- Documentation: the recipes guide describes a research schedule for the masked affine stage of a
  brain-shift correction: shrink factors 4, 2, 1, smoothing 2, 1, 1 voxels and iterations
  `[250, 100, 0]`, with its `antsRegistration` arguments and the measured spread. It is a recipe
  you write yourself; the defaults do not change.

## 0.3.0 (2026-12-07)

- Changed: FastWarp needs NumPy 1.26 or later instead of 2.0, so it installs next to packages
  that keep NumPy below 2, such as TensorFlow 2.16 on Intel Macs. The release workflow now also
  tests the macOS x86_64 wheel on an Intel Mac runner, with NumPy 1.26.4 among others.

- Changed: the SyN stage of the recipe that `fastwarp.cohort_recipe` returns and that
  `register_syn` reports under `"recipe"` holds `channel_metrics` and `mi_bins`, also at their
  defaults (`"cc"` for every channel, 32 bins). Code that compares it with a recipe written for
  0.2.0 must add the two keys.

- Removed: `fastwarp._core.check_linear_stage`, an undocumented function of the private
  extension module.

- New: for Rust callers, `fastwarp_gpu::GpuLandmarkEval` evaluates a landmark field on a grid on the
  GPU. The tests require it to stay within 1e-5 mm of `LandmarkField::evaluate_grid`; it stayed
  within 2.2e-6 mm, also for fields whose terms cancel to one part in 49 000. It works in double-single arithmetic
  from tables of the Gaussian per axis; grids with sheared axes are evaluated on the CPU. On one
  Intel Arc 140V, 500 landmarks of 15 mm fill a 2 mm template grid in 0.016 s (CPU 0.031 s) and an
  oblique 512 × 512 plane in 0.021 s (CPU 0.055 s); with radii up to 50 mm the grid takes 0.048 to
  0.059 s and the plane 0.037 to 0.049 s.

- Fixed: the test `linear_moving_masks_and_histogram_matching_agree_with_ants` failed on some CI
  runners. antsRegistration with two threads did not repeat itself (ten runs of one case gave
  affines up to 0.5 mm apart); it now runs with one thread and gave the same result ten times.
  FastWarp gave the same result in 20 runs on one GPU, but its 32-bit arithmetic rounds a little
  differently on each GPU and driver, and the full rigid and affine runs of this test amplify that
  to up to 0.30 of the start offset (Vulkan, DX12 and WARP on one machine). The test now compares
  the effect of the masks and of histogram matching after five iterations, where all of them
  agreed with ANTs to 0.03% of that effect, and keeps a looser check on the full runs.

- New: for Rust callers, `fastwarp_reg::dense_field`. `invert_field` inverts a displacement field
  until the largest residual is below a tolerance in millimetres (default 0.01 mm, at most 200
  iterations), then gives the voxels still above it one Newton step, and reports the mean and
  largest residual, the voxels left above 0.1 mm and a residual map; `jacobian_determinant` and
  `jacobian_stats` measure `det(I + ∇u)` on the CPU, optionally inside a mask, with the folded and
  strongly compressed voxels and their volumes. `TransformChain::prepend` and
  `fastwarp_reg::transform::write_transform_file` (by file extension) are new.
  `field_ops::invert_displacement_field` keeps its behaviour.

- Changed: for Rust callers, `compose_field` moved from `fastwarp_cli::post` to
  `fastwarp_reg::dense_field`. The command line and `fastwarp.compose_field` are unchanged.

- New: for Rust callers, `fastwarp_reg::landmark` fits displacement fields to landmark pairs as
  WarpDrive does for manual refinement of a normalization: Gaussian radial basis functions with a
  radius per landmark and the analytic regulariser of Shusharina and Sharp (2012), fitted in
  `f64` by Cholesky or by a pseudo-inverse with WarpDrive's singular-value cutoff, with a report of
  the solver path, rank, dropped singular values and condition number. `LandmarkField` evaluates
  the field at points or on a grid, with WarpDrive's cutoff at four radii and in parallel;
  `interaction_grid` gives the grid WarpDrive edits. In a local measurement on one 8-thread
  laptop CPU, 500 landmarks fit and fill a 2 mm template grid in 0.07 to 0.24 s. No Python or command-line interface yet.

- New: moving-image masks in the rigid and affine stages. A rigid or affine stage that gets a
  moving mask counts a sample only when its transform maps the sample inside the mask, as
  `antsRegistration --masks [fixed,moving]` does. `fastwarp ants-registration -x [fixed,moving]` and
  `fastwarp.ants.registration(moving_mask=...)` no longer refuse a moving mask on a linear stage,
  and the `"moving_mask"` switch of a stage-list recipe is now allowed on rigid and affine stages.
  The CPU reference and the GPU agree. For Rust callers, `LinearRecipe` has a new field
  `moving_mask` (`with_moving_mask`); `PreparedSamples` and `MiInputs` have a new field
  `moving_mask` (a struct literal of `MiInputs` must now set it); `prepare_samples_masked` and
  `MiBinning::with_moving_mask` are new.

- New: histogram matching. The recipe key `"histogram_matching"` (`true` or `false`, default
  `false`) matches the histogram of each moving image to its fixed image after the intensities are
  winsorized and rescaled, as `antsRegistration --use-histogram-matching 1` (ITK's
  `HistogramMatchingImageFilter` with 256 levels and 12 match points). It is also set by
  `fastwarp ants-registration -u 1` and `fastwarp.ants.registration(use_legacy_histogram_matching=True)`,
  which were refused before. For Rust callers, `StagePlan` has a new field `histogram_matching`
  and `fastwarp_reg::preprocess` has `histogram_match_volume` and `histogram_match_values`.

- New: for Rust callers, `fastwarp_reg::transform::itk_mat::MatPrecision`, `format_mat_as` and
  `write_mat_file_as` write an ITK `.mat` file as `AffineTransform_float_3_3` (parameters rounded
  to `float32`), as `antsRegistration --float 1` does. No command-line or Python option uses it yet.

- Changed: `--moving-mask` of `fastwarp register`, `moving_mask=` of `register_syn` and a
  `"moving_mask"` switch now also restrict the rigid and affine stages, as `antsRegistration -x
  [fixed,moving]` given once applies to every stage; before, only the SyN stages used the moving
  mask. A recipe without a SyN stage no longer refuses a moving mask; one that switches it off in
  every stage still does.

- New: `linear_check_mask` on `register_syn` and `--linear-check-mask` on `fastwarp register`
  check the rigid and affine stages against a wrong match. When the moving scans reach far below
  the brain (neck, shoulders), the mutual information of the whole head can prefer a template that
  is too small and too high, with the brain off by 2 cm or more; `antsRegistration` with the same
  stages finds the same match. With the check, the linear stages run as usual and then again
  sampling only inside the mask (usually the template's brain mask), and the masked result is used
  when the two place the voxels of the mask more than 10 mm apart on average. The check is not part
  of ANTs and is off by default. Results report `linear_check` (`distance_mm` and `used_mask`). On
  40 subjects of the open LHSCPD dataset it corrected the 4 wrong matches of the default run (mean
  landmark error 23 to 28 mm before, 2.6 to 6.4 mm after), improved 2 more, and left the other 34
  unchanged; it kept every plain result on the first 20 subjects of SNSX. The linear stages take about twice
  as long. For Rust callers, `StagePlan` has a new field `linear_check` (`LinearCheck`) and
  `StagesOutput` one with what it found (`LinearCheckReport`).

- Changed: the browser demo needs less memory. A 1 mm registration of the sample now peaks at
  435 MiB of WebAssembly memory while the GPU works (747 MiB before) and at 836 MiB in all
  (1145 MiB before); the results are the same. The demo no longer keeps the decoded input images
  during the registration (it reads the moving image again for the warped image), an image that is
  already on the registration grid is not copied, the raw images are dropped once the start
  transform is computed, the displacement fields come back from the GPU in single precision, and
  the zip archive is allocated once. For Rust callers, `register_stages_owned_async`,
  `prepare_channels_owned` and `resample_isotropic_owned` take the images by value, and
  `Backend::download_displacement_field` brings a field back as a `DisplacementField`;
  `register_stages_async` holds less memory with the same results. In the demo's `run.json`,
  `timings_s` has `read_moving_again` instead of `warp`, as the demo no longer warps the moving
  image onto the registration grid.
- Fixed: after the browser closed the demo page during a run (phones do this when a tab needs too
  much memory), the page showed the note of an older unfinished run instead of the latest one, and
  did not record later runs: the page took the record of the stopped run for a run still going on in
  another tab. A page now asks its other open tabs whether they still run, starting a run
  removes the old note, so the note always describes the latest run that stopped, and leaving the
  page during a run no longer leaves a note. A run whose visible page does not answer counts as
  stopped at once; one last seen in a hidden tab only after two minutes without a heartbeat. The note at the
  top of the demo now says that the browser stopped the run, most likely because the device ran out
  of memory, suggests the 2 mm grid (and selects it after a 1 mm run) or a computer, and offers the
  report.
- New: an opt-in CPU engine for computers without a usable GPU. `engine="cpu"` on
  `register_syn`, `register_atlases`, `linear_session` and `fastwarp.ants.registration`,
  `--engine cpu` on `fastwarp register`, `linear`, `fits` and `bench`, or
  `FASTWARP_ENGINE=cpu` (also for `fastwarp ants-registration`) runs the `float64` reference
  engine on all host threads. It is much slower than the GPU (about 20 times on a 2 mm head on a
  laptop), and its results agree with the GPU's within tolerance, not bit for bit. `"auto"` uses
  the GPU and falls back to the CPU engine with a warning, before any work, when there is no
  usable GPU; the default stays `"gpu"`. Before a CPU run, an estimate of its memory is checked
  against the memory the computer has available: `HostMemoryError` (exit status 7) refuses a
  run that does not fit. Results record the engine (`engine`, and `adapter` reads
  `cpu (f64, N threads)`); `peak_gpu_bytes` and `memory_budget_bytes` are `None` on the CPU
  engine, and `fastwarp.ants.registration` results gain `fastwarp_engine` (`"gpu"` or `"cpu"`).
  The user guide has a new page on the CPU engine.
- Changed: an adapter name (`adapter=`, `--adapter`, `FASTWARP_GPU_ADAPTER`) that matches no GPU
  adapter raises the new `AdapterNotFoundError` (a subclass of `GpuUnavailableError`; exit status
  8 instead of 4) for every engine choice, also `"auto"`, and `gpu_available`, `fits_gpu` and
  `fastwarp.ants` with `fallback="ants"` no longer treat it as a missing GPU. The message lists
  the adapters found and suggests a close match ("did you mean ...?").
- Fixed: when the browser loses the GPU device during a run, the browser demo no longer says that
  GPU memory most likely ran out unless something points to it: an out-of-memory error caught during
  the run, a failed allocation of the WebAssembly module, or a planned GPU memory and WebAssembly
  memory of together at least half of the device's memory (`navigator.deviceMemory`, which Safari
  and Firefox do not report). Then the report's kind is `GpuMemory` and its `memory_evidence` says
  which test applied. Otherwise the kind is `GpuDeviceLost` and the page says that the browser or
  the GPU driver reset the GPU, which happens now and then on some phones and computers, and that
  running it again usually works (on the 1 mm grid, that the 2 mm grid helps if it happens again).
  The browser's own text stays in the message and the report. The GPU memory peak of the report now
  counts the run's own buffers only.
- New: programs that build their own registration loop on the Rust `WgpuBackend` can run their
  own WGSL compute kernels, such as a metric or a regulariser of their own, on the images and
  fields the backend holds, without a round trip through the host. `GpuImage::buffer` and
  `GpuField::buffer` return the device buffer (layout documented: `f32`, x fastest, a field as
  three planes x, y, z), `GpuField::grid` returns the grid, and
  `WgpuBackend::image_from_buffer` and `field_from_buffer` wrap a buffer the program created,
  after checking its size, its usages and its device. A wrapped buffer stays outside the backend's
  buffer pool and memory figures. The API reference describes the layout and the ownership rules.
- New: the accuracy benchmark (`benchmarks/accuracy`) compares Mattes MI in SyN with ANTs
  (`--recipe cohort-mi`), ANTsPy's default `ants.registration(fixed, moving)` and
  `antsRegistrationSyNQuick[s]` run by `fastwarp.ants` and by ANTsPy (`--recipe antspy-syn`,
  `synquick-s`), and a second ANTs run of a pair (`--engine ants_repeat`) to read the differences
  against. A multimodal check on IXI registers each subject's T2w with MI onto the MNI template and
  measures how far that warp is from the same subject's T1w warp with CC (`multimodal`). The IXI
  archives are hashed and extracted while they download, without being stored. `run
  --ants-version` refuses an `antsRegistration` of another version.
- New: the browser demo's diagnostic report holds what the engine knows: the GPU limits it saw,
  requested and was granted, the self-test result, and for a failed run the step it reached, the
  planned GPU memory, the GPU memory in use and the GPU's errors; after an internal error it holds
  the message and its place in FastWarp's source code, and the size of a failed allocation.
- New: `ci/web-faults.mjs` drives the browser demo in headless Chrome. On every pull request that
  changes the GPU code or the demo (`web.yml`) it starts the GPU, which compiles every kernel with
  Chrome's own shader compiler, and registers the sample; in `full.yml` it runs the demo with each
  fault of its new test parameters (`?fault=`, `?limits=`) and checks the error panel and the
  report.
- Fixed: on the GPU, the CC metric of SyN stages lost precision when the intensities carried an
  offset that is large next to their local contrast (a constant non-zero background, values in
  the hundreds or thousands): `float32` window sums cancelled, so windows were taken as flat or
  their correlation was off (images with a background of 1000 and contrast 1 gave a CC of -1.0
  instead of -0.82). When one value fills at least 1/16 of an image, such as a constant
  background, the CC kernels now subtract it from that image, which the CC does not depend on;
  the GPU then matches the CPU to about 1e-7 on such images. Other images, and images whose most
  frequent value is zero, as after the rescaling to [0, 1] with the background at the minimum,
  give the same results to the bit.
- New: SyN stages can use Mattes mutual information, for images of different contrast. A recipe
  names the metric of each SyN channel in `channel_metrics` (`"cc"` or `"mi"`, with `mi_bins`
  histogram bins, 5 to 32), and channels may mix the two as in `antsRegistration`.
  `fastwarp ants-registration` accepts `MI[fixed,moving,weight,bins]` (dense) in SyN stages, and
  `fastwarp.ants.registration` runs ANTsPy's default `syn_metric="mattes"`, so
  `registration(fixed, moving)` works, as well as `antsRegistrationSyNQuick[s]`, `[sr]` and
  `[so]`. The GPU checks the new kernels against the CPU when it starts; a device that fails the
  check runs everything else and refuses only SyN stages with MI, with the reason.
- New: when the browser demo cannot use WebGPU, it says why for the device it runs on (iOS
  version, Android version and GPU, browser), and when a run fails, makes no progress for three
  minutes or ended because the browser closed the page, it says so and offers a diagnostic report
  (browser, GPU and its WebGPU limits, image sizes, the step reached, the errors of the browser, the
  GPU and FastWarp; never images or file names) to send by e-mail or copy. The WebGPU box offers
  the same report for a device where the demo works. Nothing leaves the device unless the user sends
  it.
- New: `fastwarp.release_idle_gpus()` frees the GPU devices that a process keeps between
  registrations.
- Changed: images handed over from Python as `float32` are converted on all cores, so
  `joint_label_fusion` (and `register_syn`) start sooner, and `joint_label_fusion` no longer
  copies its results when they already have the returned type. Same results to the bit; on an
  RTX PRO 6000 with `mode="gpu"`, deep7t with 9 atlases 3.0 s to 1.8 s, a 1 mm brain with 5
  atlases 3.5 s to 3.2 s and with 20 atlases 8.9 s to 8.1 s.
- Changed: the field inversion of the SyN stage, which usually converges after one of its 20
  steps, no longer runs the remaining steps on the GPU for large grids: the GPU itself sets the
  size of their dispatches to zero once the inversion has converged. Registration is 3 to 6 %
  faster on an RTX PRO 6000 (more on GPUs where these steps weigh more), with the same files to the
  bit.
- Changed: `fastwarp.register_atlases` registers and resamples up to four atlases at the same
  time on one GPU, as many as fit its memory and the computer's free memory (one at a time on an
  integrated GPU or when the GPU reports no memory size), with the same files to the bit; the
  first failure, a cancel or an interrupt stops the atlases still running. On an RTX PRO 6000,
  deep7t with 9 atlases: 27.8 s to 12.5 s for the call, 31.9 s to 16.6 s for the whole Python
  process.
- Changed: joint label fusion on a dedicated GPU is 2.5 to 3.6 times faster with the same labels,
  offsets and intensities to the bit. The patch search kernel handles 64 neighbouring voxels of
  one atlas per workgroup and two candidate offsets per thread, the size of each dispatch follows
  the measured kernel time, the GPU mode cuts the image into blocks by the number of fused voxels
  and gathers the votes only around them, and the host steps around the kernels run in parallel.
  On an RTX PRO 6000, `mode="gpu"`: deep7t with 9 atlases 12.1 s to 3.4 s, a 1 mm brain with 5
  atlases 9.7 s to 3.4 s, with 20 atlases 23.2 s to 9.3 s.
- Changed: while a level of a linear stage runs on the GPU, a second thread smooths the images
  and draws the sample points of the next level (same results to the bit).
- Changed: the composite `.h5` files are written without building the whole file in memory
  first (the same bytes).
- Changed: a process keeps the GPU device of a finished registration (its idle buffers freed; four
  at most, by adapter and `FASTWARP_GPU_*` / `WGPU_*` settings) and reuses it for the next
  registration with the same settings, which saves the device creation, the kernel compilation and
  the known-answer check (about 0.2 s). `fastwarp bench` still times every run with a new device. With the two
  changes above, a 1 mm brain pair on an RTX PRO 6000 takes 2.1 to 3.5 s instead of 2.8 to 5.0 s
  (1.3 to 1.4 times faster), with the same files to the bit.
- Changed: the end of a registration is faster: the displacement fields are converted on several
  threads and the transform files are written in parallel. The files are the same to the bit.
- Changed: the linear stages prepare their sample points faster: at each level the affine stage
  reuses the points of the rigid stage (same seed, level grid and images, no fixed mask) and the
  jittered points are computed on all cores. The results are the same to the bit.
- New: a result viewer on the page *Try FastWarp in your browser*. After a run it shows the template
  and your image in three linked views (axial, coronal, sagittal, at the voxel
  proportions, left on the left; click or tap to place the cross, sliders and arrow keys for the
  slice, a full-screen button) and compares them as a blend, a flicker (paused with the system
  setting *reduce motion*) or as the edges of the template in yellow over the registered one, with a
  switch to the moving image before the registration. The crate `fastwarp-web` keeps 8-bit copies
  of the images for it until the next run and exposes `view_info` and `view_slice` to the worker.
- New: joint label fusion almost entirely on the GPU: `fastwarp.joint_label_fusion(...,
  mode="gpu")` adds to the GPU search the joint error matrix and an `f32` Cholesky solve per voxel
  (`jlf_weights.wgsl`; voxels whose solve is not reliable, and all with `nonnegative`, get the CPU
  `f64` weights) and the votes and intensities gathered per voxel in z slabs (`jlf_gather.wgsl`;
  16 label slots per voxel, more are voted on the CPU). On a 1 mm brain with 5 atlases on an
  integrated GPU: 40 s instead of 245 s on the CPU (51 to 68 s hybrid); with 20 atlases 243 s
  instead of 1065 s (305 to 330 s hybrid); the same labels as the hybrid mode; in the tests, with the default `alpha`, 99 % of the GPU
  weights within 1e-4 of the CPU's. More than 32 atlases run as hybrid. The default stays `mode="cpu"`. In Rust:
  `JlfDevice::Gpu` and `fastwarp_gpu::jlf::joint_fusion_gpu_with` (with the search's budgets);
  `GpuJlfSearch::stats` also gives the seconds spent in the search, weights and gather kernels, so
  `GpuJlfStats` no longer implements `Eq` (its timing fields are `f64`).
- New: `fastwarp.register_atlases(target, atlases, labels, out_dir)` registers each atlas to the
  target with `register_syn` and writes its images and labels on the target's grid
  (`atlasNN_Warped.nii.gz`, `atlasNN_WarpedLabels.nii.gz`), ready for `joint_label_fusion`.
- New: the patch search of joint label fusion on the GPU: `fastwarp.joint_label_fusion(...,
  mode="hybrid", adapter=...)` runs the search (a WGSL kernel, `jlf_search.wgsl`, in `f32`, over
  z slabs with a halo) on the GPU and the weights, votes and intensities on the CPU in `f64`. About
  10 times faster on a 1 mm brain with 5 atlases on an integrated GPU; near-tied patches can be
  ranked differently than on the CPU (0.025 % of the voxel-atlas pairs there). The default stays
  `mode="cpu"`. In Rust: `JlfOptions::device` (`JlfDevice::Cpu` / `Hybrid`), the `PatchSearch`
  trait with `CpuSearch` and `joint_fusion_with` in `fastwarp_reg::jlf`, and
  `fastwarp_gpu::jlf::{joint_fusion, joint_fusion_async, GpuJlfSearch}`.
- New: joint label fusion as ANTs' `antsJointFusion` (ANTs 2.6.5) computes it, on the CPU and in
  parallel, with results equal to `antsJointFusion` on one thread except where search scores tie:
  `fastwarp.joint_label_fusion`
  (labels, intensities, label posteriors and atlas voting weights; masks, exclusions, a search
  radius image, PC or MSQ search, non-negative weights), the command
  `fastwarp ants-joint-fusion` with the `antsJointFusion` arguments, and
  `fastwarp.ants.joint_label_fusion` with those of ANTsPy's `ants.joint_label_fusion`. The CPU
  reference is the module `jlf` of `fastwarp-reg`. Guide: *Label fusion*.
- New: *Try FastWarp in your browser*, a page of the documentation that runs the default
  registration of `fastwarp register` (centre of mass, Rigid, Affine, SyN) on the visitor's GPU
  through WebGPU, with nothing uploaded, on a 1 mm or 2 mm registration grid, and returns `0GenericAffine.mat`, `1Warp.nii.gz`,
  `1InverseWarp.nii.gz`, `Warped.nii.gz` (the moving image on the fixed image's grid),
  `run.json` and `README.txt` as one zip file. It comes from a new crate, `fastwarp-web` (not
  published), with the wasm-bindgen entry points `gpu_info`, `register` and `cancel`, progress
  per stage, level and iteration, a check of every stage's buffers against the browser's
  `maxBufferSize` and `maxStorageBufferBindingSize` before the run, messages that suggest the
  2 mm grid when the GPU runs out of memory or is lost, and a small zip writer. Read the Docs
  builds the module and fetches the sample images, checked against their SHA-256, with
  `docs/_scripts/build_web_demo.sh`. Native behaviour and output are unchanged.
- Changed (breaking for code that implements or calls the `Backend`, `LinearEngine` or `LinearMetric` traits): the public `Backend` trait of `fastwarp-reg` is async. Every operation on images and fields is an `async fn` (`name`, `field_grid` and `release_idle_buffers` stay synchronous), so an implementation must return futures for them (for example as `async fn`), and generic code that calls them must `.await` them or use the synchronous entry points `run_syn`, `run_syn_from`, `run_syn_cached`, `register`, `register_full` and `stages::register_stages`, which keep their signatures. The linear stages are async in the same way: `LinearEngine::prepare_level` / `prepare_level_borrowed` and `LinearMetric::value` / `value_and_derivative` are `async fn`s. The SyN loop and the rigid and affine stages are written once as async code: `run_syn_async`, `run_syn_from_async`, `run_syn_cached_async`, `register::register_async`, `register::register_full_async`, `stages::register_stages_async`, `stages::run_linear_stages_async`, `linear::run_linear_stage_cached_async`, `linear::run_linear_chain_cached_async`, `linear::run_rigid_registration_from_cancellable_async` and `optimizer::optimise_level_async`; the synchronous entry points drive them and fail with an error when a backend's or an engine's future does not complete at once. On a native backend every future is ready on its first poll, so native behaviour and output are unchanged. The synchronous methods that `CpuBackend` keeps for its parity tests are hidden from the documentation and not a stable API.
- Changed: the operations of `WgpuBackend` (its `Backend` and `LinearEngine` methods and the metric of a linear level, `GpuMiLevel`) await the async device layer (buffer allocation, error scopes, read-backs, waits) instead of blocking, so on wasm32 they no longer block. Its hidden synchronous duplicates of the `Backend` methods are removed: call the trait methods and await them (natively, `pollster::block_on` drives them). The hidden test helpers `WgpuBackend::smooth_field_gather` and `smoothing_is_tiled` are now `async fn`s. New async forms: `WgpuBackend::download_image_async`, `WgpuBackend::prepare_level_with_chunk_async`, `parity::check_all_async`, `check_mi_async` and `check_mi_chunked_async`; the synchronous ones keep their signatures. Native behaviour and output are unchanged. `WgpuBackend::new_async`, `from_context_async` and `from_shared_context_async` create it without blocking (the kernel compilation's error scopes and the known-answer self-test are awaited), so it can be created on wasm32; the synchronous constructors keep their signatures. New: `GpuContext::compile_async` and `SynKernels::new_async`.

- Internal: an async device layer in `fastwarp-gpu` for the browser, which cannot block on the GPU: `GpuContext::new_async` / `new_with_async`, `sync_async`, `scoped_async`, `timed_async`, `staging_buffer_async`, `read_bytes_async` / `read_f32_async` / `read_u32_async` (and the staged variants), `BufferPool::acquire_async`, `device::request_device_async` and `enumerate_async`. On native targets every future is ready on its first poll and the blocking functions are the same code driven to completion, so native behaviour and output are unchanged; on wasm32 the blocking functions return an error and the async ones await the browser (adapter and device requests, error scopes, buffer mapping, work done). The staging buffers of the WebGPU backend are taken out of their slot for a read-back instead of being locked during it, and a read-back whose future is dropped before it completes unmaps its staging buffer. The buffer pool is no longer locked while an allocation is awaited. Changed (breaking): the public `device::enumerate_async` returns `GpuResult<Vec<wgpu::Adapter>>` instead of `Vec<wgpu::Adapter>`: on wasm32 a refused adapter request is reported with the browser's reason in the no-adapter error instead of as an empty list, and the adapter granted for `WGPU_FORCE_FALLBACK_ADAPTER` is kept even when it does not report itself as a CPU adapter.

- Internal: every input and output of a registration can go through bytes in memory (for a browser without a file system): `NiftiFile::from_bytes` (gzip detected by its magic bytes), `WriterOptions::in_memory` with `to_bytes` and `write_nifti_to`, `Volume::from_nifti_bytes` and `to_nifti_bytes`, `parse_field_nifti` and `format_field_nifti`, `parse_nifti_grid`, `parse_transform`, and `stages::stage_output_files` / `visit_stage_outputs`; `write_stage_outputs` writes each file in turn through the visitor, so its memory use and the files written are unchanged.
- Internal: the engine crates `fastwarp-reg` and `fastwarp-gpu` build for `wasm32-unknown-unknown` (timing without `std::time::Instant`, the WebGPU backend on wasm32, a 32-bit safe size limit in the HDF5 reader), and the GPU kernels compile and pass their self-tests under the WebGPU default limits; native behaviour is unchanged.
- The SyN stage registers any number of channels (for example T1w + T2w + FGATIR), not 1 or 2.
  `register_syn`, `fits_gpu` and `cohort_recipe` take one or more images or channels; each channel
  weighs `1 / channels` by default (unchanged for one and two). `fastwarp register` takes
  `--channel FIXED MOVING` (repeatable) after the positional pair, and `fastwarp recipe` and
  `fastwarp fits` take any `--channels` of 1 or more. The ANTs compatibility mode takes any number
  of `CC` metrics in the SyN stage, and `fastwarp.ants.registration` one or more
  `multivariate_extras`. The GPU memory is the only limit: its plan adds the same 20 bytes per
  voxel for every further channel, which bounded the measured peak for one to four channels.
- Changed: `fastwarp register` no longer takes `--fixed2` and `--moving2`; `--fixed2 F2 --moving2 M2`
  becomes `--channel F2 M2`.
- Masks in the SyN stage (cost-function masking), so that a lesion or a resection cavity does not
  drive the deformation: `register_syn(fixed_mask=..., moving_mask=...)` and `fastwarp register
  --mask FIXED_MASK --moving-mask MOVING_MASK`, on any grid. As in ITK's SyN with ANTs'
  neighbourhood cross-correlation, every iteration resamples the fixed mask through the fixed-side
  and the moving mask through the moving-side transform (nearest neighbour), and the metric of
  every channel uses only the voxels inside both: window sums, value and gradient. The fixed mask
  also applies to the linear stages; the moving mask applies to the SyN stage only for now, and a
  recipe without a SyN stage refuses it. `fits_gpu` takes the masks for its memory plan (each
  level about 13 bytes per voxel more, plus 4 bytes per mask voxel). `fastwarp ants-registration`
  takes `-x [fixedMask,movingMask]` on the SyN stage and refuses a moving mask on a Rigid or
  Affine stage; `fastwarp.ants.registration` takes `mask` and `moving_mask` for the SyN types as
  ANTsPy applies them (the last stage, every stage with `mask_all_stages`) and refuses a moving
  mask that ANTsPy would give to a linear stage. A level with no voxel inside both masks fails
  with a clear error. Runs without masks are unchanged, bit for bit. With one mask, or with two
  or more levels, `antsRegistration` 2.6.5 reuses masks it warped earlier in the run; FastWarp
  does not, so masked results differ slightly from ANTs' there (see the differences listed under
  `fastwarp ants-registration`).
- Several SyN stages in one registration, for example a whole-brain SyN followed by a SyN that
  only a subcortical region of the template drives ("subcortical refine"). A stage-list recipe
  (`register_syn(recipe=...)`, `fastwarp register --recipe`) takes any number of `syn` stages
  after the linear stages; they must end with the same shrink factor. As in `antsRegistration`,
  each SyN stage starts from everything before it: its moving image and moving mask are sampled
  through its moving-side field, the earlier SyN field and the affine, with one interpolation of
  the image (a new GPU kernel, `k_warp_pre`; the existing kernels and results are unchanged, bit
  for bit). After each stage the fields are collapsed as `--collapse-output-transforms 1` does,
  so the outputs stay one affine and one warp per direction. Each stage of a stage list takes the
  mask switches `"fixed_mask"` and, on SyN stages, `"moving_mask"` (default `true`), which keep
  the call's masks out of single stages; a mask that every stage switches off is refused, and a
  `"moving_mask"` switch on a linear stage is an error. The result has `syn_stages`, the levels
  of each SyN stage, next to `levels` (all SyN levels, one stage after the other); the plan
  JSON of the ANTs compatibility mode now reports `syn_masks` as a list, one entry per SyN
  stage. `fastwarp ants-registration` takes several `-t SyN[...]` stages with the same CC images
  and one `-x` per stage, and refuses two different fixed-mask or moving-mask files across the
  SyN stages. The GPU capacity check plans each SyN stage on its own plus 12 bytes per voxel for
  the earlier field. Against ANTs 2.6.5, two SyN stages agree to an RMS of 5e-6 mm without
  masks; with masks the agreement is that of a masked single stage (see `docs/cli.md`).
  `fastwarp.ants` is unchanged: no ANTsPy type runs more than one SyN stage.
- Removed: `register_rigid`, `rigid_session` and `RigidSession`, deprecated in 0.2.0; use
  `LinearSession` for `RigidSession` and `linear_session(...)` for `rigid_session(...)`. For
  `register_rigid(fixed, moving, ...)`, use `with fastwarp.linear_session(fixed, moving,
  fixed_mask=..., winsorize=..., adapter=...) as s: s.register(stage=..., initial=...,
  out_prefix=..., cancel=...)`.

## 0.2.0 (2026-11-15)

- ANTs compatibility mode: `fastwarp ants-registration ARGS...` and
  `fastwarp ants-apply-transforms ARGS...` take the arguments of `antsRegistration` and
  `antsApplyTransforms` (ANTs 2.6.5), run the subset FastWarp supports and write the files ANTs
  writes under ANTs' names: `0GenericAffine.mat`, `1Warp.nii.gz`, `1InverseWarp.nii.gz` (or
  `0Warp.nii.gz` for SyN without `-r`), `Composite.h5` / `InverseComposite.h5` alone with `-a 1`,
  and the warped and inverse-warped images of `-o [prefix,warped,inverseWarped]` on the native
  grids. Supported: any Rigid / Affine stages with Mattes MI (regular sampling, 32 bins), then
  at most one SyN stage with one or two CC metrics; `-r [f,m,1]`, `Identity` or an affine file;
  fixed masks on linear stages; `-w`; `--random-seed` and `ANTS_RANDOM_SEED`; both stage-option
  orders and brackets split over shell words. Warped images and fields are `float64`, or
  `float32` with `--float 1`, as in ANTs. Everything that would change the result and is not
  supported (MI in SyN, dense or random MI sampling, `-z 0`, histogram matching, SyN masks,
  moving masks, other transforms, metrics and interpolators, ...) is refused with exit status 2
  and the reason, before the GPU is opened; `ants-apply-transforms` accepts `-z`, `--time-index`
  and `-u` with a transform output, which change nothing, with a warning.
  The compatibility mode is reached only through these subcommands, never by the program's name.
  The registration grid is the fixed image's smallest spacing; with an anisotropic fixed image the
  warp fields are resampled onto the fixed image's grid, where ANTs writes them, so the result
  differs a little more from ANTs' there (about 1 mm at the corners of the field of view in the
  tests, against 0.06 to 0.5 mm for an isotropic one). Stage options are assigned to stages as
  ANTs assigns them. Integer `-u` outputs of `ants-apply-transforms` wrap as in ANTs. The parsers
  are pure functions (`fastwarp_cli::ants::parse_registration` / `parse_apply`, and
  `resolve_seed` for `--random-seed` / `ANTS_RANDOM_SEED`) that return the plan, its recipe and
  its output files; the Python layer `fastwarp.ants` runs them through the same code. See
  `docs/cli.md`.

- Linear stages skip a level whose sample points leave Mattes mutual information undefined
  (no point on the fixed image, or one fixed value only; typical for a coarse level of a small
  image or a small mask) and continue with the finer levels, with a warning: on standard error
  in the command line (`register`, `linear`, `ants-registration`), and as a `UserWarning` in
  Python, also listed under `"warnings"` in the results of `register_syn` and
  `LinearSession.register` (the result of `fastwarp.ants.registration` keeps ANTsPy's keys).
  ANTs 2.6.5 drops the whole stage in that case without an error.
  When every level of a stage is skipped, the run fails and the message names the levels, their
  shrink factors, the candidate counts and the remedies.

- `fastwarp.ants`: ANTsPy's `ants.registration` and `ants.apply_transforms` (ANTsPy 0.6.3) with
  their arguments and results, for the part FastWarp supports. Each call builds the argument list
  ANTsPy builds (compared token for token in the tests) and runs it with the ANTs compatibility
  mode, the same code as `fastwarp ants-registration` / `ants-apply-transforms`, with the
  `ANTsImage`s handed over in memory. Runs `Rigid`, `Affine`, `AffineFast`, `BOLDAffine`,
  `QuickRigid`, `DenseRigid`, `BOLDRigid`, `SyNCC`, `SyNabp`, `antsRegistrationSyN[r|a|s|sr|so]`,
  `antsRegistrationSyNQuick[r|a]`, and `SyN`, `SyNRA`, `SyNOnly`, `SyNAggro`, `SyNLessAggro`,
  `ElasticSyN`, `SyNBold`, `SyNBoldAff` with `syn_metric="CC"`. ANTsPy's default `"SyN"` (Mattes
  mutual information in SyN), Translation, Similarity, BSplineSyN, GC, time-varying and other
  unsupported arguments (SyN masks, moving masks, histogram matching, other interpolators, ...)
  raise `fastwarp.ants.UnsupportedArgument` (a `ValueError`) before any work; arguments ANTsPy
  ignores for a type are ignored with a `UserWarning`; unknown keyword arguments raise
  `TypeError`. The result dict has ANTsPy's keys, warped images on the native grids with the
  fixed image's pixel type, and the transform lists in ANTsPy's order. Keyword-only additions:
  `iso_mm` (default: the fixed image's smallest spacing), `adapter`, `cancel` and
  `fallback="ants"`, which runs ANTsPy instead after a refusal, without a GPU or when the
  registration does not fit, with a warning and an `"engine"` key in the result. A raw argument
  list, `registration([...], None)`, runs as the subcommand does. `outprefix=""` makes a private
  temporary folder instead of ANTsPy's `tempfile.mktemp` name. ANTsPy is needed at call time
  only. See `docs/guide/ants.md`.

- Stage lists: `register_syn(recipe={"initial": ..., "stages": [...]})` runs any number of
  Rigid / Affine stages followed by at most one SyN stage (SyN alone is allowed), from the centres
  of mass (`"com"`, the default), the identity (`"identity"`), one affine from a `.mat` / `.txt`
  file (optionally inverted) or given parameters. Without a SyN stage the composites hold only the
  affine, as ANTs writes them. The capacity check (in `register_syn`, `fits_gpu(recipe=...)` and
  `fastwarp fits --recipe`) covers every stage: a linear-only chain is checked against the memory
  its sample buffers need, not the SyN stage's, and a chain with both is refused when the larger
  of the two phases does not fit. A relative path of the start file is read from the current
  folder in Python and from the recipe file's folder in `fastwarp register --recipe`. `None` for
  `initial` or `stages` means the default. The existing recipe form keeps working and gives
  bit-identical outputs. The result dict adds `initial_parameters`, `initial_center`,
  `linear_stages`, `deformable` and `files`.
- The recipe key `"winsorize"`: `[lower, upper]` quantiles (default `[0.005, 0.995]`, as before) or
  `None` for ANTs' plain rescale to [0, 1], what `antsRegistration` (and every ANTsPy call) does
  without `--winsorize-image-intensities`. `LinearSession(winsorize=None)` is unchanged: it uses
  the intensities without any rescale; `winsorize=(0.0, 1.0)` is ANTs' default preprocessing.
- `register_syn(outputs="split" | "both")` (`fastwarp register --outputs`) writes ANTs'
  non-composite files `0GenericAffine.mat`, `1Warp.nii.gz`, `1InverseWarp.nii.gz`; the fields are
  `float32` (ANTs writes `float64`).
- `apply_transforms(..., invert=[...])` and `compose_field(..., invert=[...])`, ANTsPy's
  `whichtoinvert` (one flag per transform), and `fastwarp apply` / `compose -t [file,1]`, as
  `antsApplyTransforms -t [file,1]`: a linear transform is replaced by its inverse in place.
  Inverting a displacement field raises `ValueError` (exit status 2) instead of ANTs' silent exit 1.
  `fastwarp apply` / `compose` and `compose_field` read and check the transforms before they load
  an image or create the output folder.
- A command line, `fastwarp` (also `python -m fastwarp`), for NIfTI files: `register`
  (`register_syn`), `linear` (one rigid or affine fit), `apply` (`apply_transforms`), `compose`
  (`compose_field`), `recipe` (the default recipe as JSON), `gpu-info`, `fits` and `bench` (timings
  on built-in synthetic volumes or on your images, with a description of the machine). Images are
  read as ITK and ANTsPy read them. Distinct exit status for invalid arguments (2), file errors (3),
  no usable GPU (4) and a grid too large for the GPU (5); `--json` for machine-readable output.
  An internal error prints one line and exits with status 1; Rust's panic message is shown only
  when `RUST_BACKTRACE` is set to a value other than 0. `register` and `linear` read their input images before they create
  the output folder. See `docs/cli.md`. The Python extension and the standalone program built from the new crate
  `fastwarp-cli` run the same code.
- Each GitHub release carries the standalone `fastwarp` program, which needs no Python, for Linux
  x86_64 and aarch64 (glibc 2.28 or later), macOS arm64 and x86_64 (macOS 11 or later) and Windows
  x86_64 (static C runtime), as `fastwarp-<target>.tar.gz` / `.zip` with a `.sha256` file each,
  and the installer scripts `fastwarp-installer.sh` (Linux, macOS) and `fastwarp-installer.ps1`
  (Windows). The installer of a release installs that release and holds the SHA-256 of its
  archives, so it refuses a download that does not match. It installs without administrator
  rights into `~/.local/bin` (Windows: `%LOCALAPPDATA%\Programs\fastwarp\bin`), adds that folder
  to PATH unless told not to (`--no-modify-path`, `-NoModifyPath`), and records what it did in a
  receipt next to the program; `--uninstall` (`-Uninstall`) undoes exactly that and leaves alone a
  `fastwarp` it did not install. Every release file has a GitHub build provenance attestation
  (`gh attestation verify`). See `docs/cli.md`.
- `fits_gpu` takes the moving image(s) as an optional second argument and checks the moving grid
  as `register_syn` does; without it a moving image larger than the fixed one could pass
  `fits_gpu` and still raise `GpuCapacityError`. `channels` defaults to the number of fixed
  images, and invalid arguments (image counts, `channels` other than 1 or 2, `iso_mm`) raise
  `ValueError` as in `register_syn` instead of returning a result.
- The benchmark (`benchmarks/accuracy`) now also measures speed in the same run, on the same
  public data: every registration records its Linear, SyN and total time for FastWarp and for
  ANTs (read from `antsRegistration --verbose 1`); `linear` times `linear_session` fits
  (rigid, affine, a rigid multi-start) against `antsRegistration` with the same stages, with
  their landmark errors; `post` times `compose_field` and `apply_transforms` against
  `antsApplyTransforms` on uncompressed outputs (`--gzip` adds `.nii.gz`). `report` tabulates
  the median and quartiles of each, per dataset and registration grid, with the machine and
  software they ran on (CPU, GPU and its driver name, OS, fastwarp and ANTs versions, the thread
  setting and core counts of each command). Both engines use all cores unless `--threads`
  caps both alike, and the benchmark no longer leaves `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS` set
  in the calling process.
- `docs/performance.md` explains how the speed is measured and how to reproduce it; the
  earlier figures, measured on non-public data, are labelled as such with what is known about
  them.
- An accuracy benchmark that reviewers can run (`benchmarks/accuracy`, `docs/benchmarks.md`):
  FastWarp and ANTs register the same pairs with the same recipe on public data with manual
  cortical, subcortical and deep-nuclei labels and anatomical fiducials; every download is checked
  against a pinned SHA-256. A `benchmark` dependency group adds SciPy and Matplotlib (already
  locked as ANTsPy dependencies). No results yet.
- README badges: CI, PyPI version, Python versions, licence, documentation.
- The documentation is reworked: the PyData Sphinx theme with light and dark modes, a user guide
  in short pages (how it works, images, normalization, output files and the direction each one
  maps, recipes with the type, unit and limits of every field, linear fits, resampling, GPU
  memory, limitations), troubleshooting, a glossary, reference pages for the API, the
  environment variables and the errors, and project pages for citing, security, the code of
  conduct and related projects. The README is shorter and links into it. The API reference moved
  from `api/index.html` to `api.html`.
- The docstrings of the public API are rewritten in NumPy style, with parameters, defaults,
  units, return values and the exceptions each function raises.
- `dir(fastwarp)` lists only the public API (`__all__`); the implementation moved to the private
  module `fastwarp._api`, and the public Python functions report `fastwarp` as their module.
- `LinearSession.register` creates the folder of `out_prefix`, as `register_syn` and
  `register_rigid` do.
- An `out_prefix` that ends in a path separator (`/`, and on Windows also `\`) names a folder, as
  in ANTs: `register_syn(..., out_prefix="out/sub/")` writes `out/sub/Composite.h5` (was
  `out/subComposite.h5`), and the folder `out/sub` is created. The same holds for
  `LinearSession.register` and the deprecated `register_rigid` (#28). A prefix of `.` or `..` is
  text too, as in ANTs (`.` gives `.Composite.h5`): use `./` for the current folder. Breaking for
  Rust callers of the engine crate `fastwarp-reg`: `transform::ants_io::with_suffix` (and so
  `write_outputs`, `write_linear_output` and `write_composite_pair` / `read_composite_pair`)
  appends the suffix to the prefix as text instead of to its file name, and `fastwarp_reg_syn
  --out` follows the same rule.
- `GpuCapacityError`, `GpuUnavailableError`, `RegistrationCancelled` and `RegistrationError`
  report `fastwarp` as their module (was `_core`, which cannot be imported), so they pickle and
  cross process boundaries, for example from a `concurrent.futures.ProcessPoolExecutor` worker.
  `gpu_info` reports `fastwarp` as well (#26).
- The GPU capacity check (`fits_gpu`, `fastwarp fits` and the check before `register_syn`) no
  longer underestimates small grids: it now counts the buffers the coarser SyN levels and the
  device self-test leave allocated, which the finest level's bytes per voxel missed (on a
  48 x 48 x 48 grid the check planned 18.6 MB for a run that peaked at 20.9 MB). Small grids near
  the budget can now be refused where they passed before; on a 1 mm head the figure grows by
  under 2%. Its error now reads "the SyN stage on the registration grid ... needs ... bytes".

### Deprecated

- `register_rigid`, `rigid_session` and `RigidSession` still work but emit a `DeprecationWarning`
  and will be removed in fastwarp 0.3.0; use `linear_session(...).register()`,
  `linear_session` and `LinearSession`. They are no longer in `fastwarp.__all__` or `dir(fastwarp)`.

## 0.1.0 (2026-11-12)

First public release.

- `register_syn`: ANTs-style registration on the GPU (centre of mass, Rigid, Affine, SyN) of one
  image pair, or of two channels such as T1w + T2w, onto a fixed image. It writes ANTs
  `Composite.h5`, `InverseComposite.h5` and `0GenericAffine.mat`, which `antsApplyTransforms`
  reads. The schedule is the built-in recipe (`cohort_recipe(channels)`) or one the caller passes
  as `recipe=`; the result reports the recipe that ran and the time of each phase. Images are
  ANTsPy images or `(array, spacing, origin, direction)` tuples in ITK (LPS) geometry, so ANTsPy
  is optional; the registration runs on an isotropic grid of `iso_mm` (default 1 mm), whose size
  `iso_grid_dims` reports.
- `linear_session` / `LinearSession`: rigid or affine fits on Mattes mutual information from any
  start, with an optional fixed-image mask and winsorizing. A session uploads the image pair once
  and keeps its smoothed copies between fits, so a multi-start search costs little more than one
  fit. `register_rigid` is a one-off rigid fit; `rigid_session` / `RigidSession` are aliases of
  `linear_session` / `LinearSession`.
- `compose_field` and `apply_transforms`: write a list of ANTs transform files (`.h5`, `.mat`,
  `.txt`, displacement fields) as one displacement field (`antsApplyTransforms --compose`;
  `compression_level=0` writes stored gzip, which ANTs reads back quickly), and resample images
  with the linear, nearest or Lanczos windowed-sinc interpolator, in parallel on the CPU.
- GPU checks before any work: `gpu_available`, `gpu_info`, `fits_gpu`, and a capacity check that
  raises `GpuCapacityError` when a registration would not fit the GPU's memory budget
  (`FASTWARP_GPU_MEMORY_BUDGET_MB` overrides it). Failures raise `GpuUnavailableError`,
  `GpuCapacityError` or `RegistrationError` (all `RuntimeError`), an internal panic included, so
  a caller can fall back to ANTs; a cancelled run raises `RegistrationCancelled`; invalid
  arguments raise `ValueError` before any work.
- `CancelToken` cancels a running registration from another thread; the GIL is released while
  the engine runs.
- Runs on Vulkan, Metal and DirectX 12 through wgpu; `FASTWARP_GPU_BACKEND` and
  `FASTWARP_GPU_ADAPTER` choose the API and the device. A hardware GPU is required: software
  adapters (lavapipe, WARP) are refused unless `FASTWARP_GPU_ALLOW_SOFTWARE=1`. The README lists
  every environment variable.
- The HDF5 transform reader rejects malformed or crafted files with an error instead of
  exhausting memory or aborting the process.
- Wheels for Linux (x86_64, aarch64; manylinux 2.28), macOS (arm64, x86_64) and Windows
  (x86_64): one `abi3` wheel per platform for Python 3.11 and later, with NumPy 2.0 or later.
- Apache-2.0; parts are ports of ITK and ANTs, and the sample-point generator derives from
  BSD-3-Clause Mersenne Twister code; all are listed in `NOTICE` and `docs/THIRD_PARTY_PORTS.md`.
- The engine was developed inside Wyss DBS Localizer under the name `dbsloc-gpureg`, which was
  never published. Code written against it imports `fastwarp` instead, with the same Python API,
  on Python 3.11 or later and NumPy 2.0 or later. The former `DBSLOC_*` environment variables are
  still read when the `FASTWARP_*` name is unset (a `FASTWARP_*` name set to an empty value
  wins). `ENGINE_SOURCE` (`"fastwarp-legacy 90c1df3"`) names the revision of that earlier
  standalone copy of the engine, not a revision of this repository.

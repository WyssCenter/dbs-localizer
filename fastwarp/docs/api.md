# API reference

Everything below except the sections [ANTsPy compatibility](#antspy-compatibility),
[Rust: GPU buffers](#rust-gpu-buffers),
[Rust: landmark displacement fields](#rust-landmark-displacement-fields) and
[Rust: dense fields, inversion and Jacobian](#rust-dense-fields-inversion-and-jacobian) is
imported from the package itself, `import fastwarp`, and listed in `fastwarp.__all__`; the first
of those is the module `fastwarp.ants`, the others are in the Rust crates `fastwarp-gpu` and
`fastwarp-reg`.
Modules whose names start with an underscore are private.

An *image* is an `ANTsImage` or a tuple `(array, spacing, origin, direction)` (see
[Images](guide/images.md)); a *reference grid* is an `ANTsImage` or a tuple
`(shape, spacing, origin, direction)`. Lengths are in millimetres and coordinates in
{term}`LPS`.

## Registration

Full normalization and linear fits on the GPU. Guides: [Normalization](guide/normalization.md),
[Linear fits](guide/linear.md).

```{eval-rst}
.. autoapifunction:: fastwarp.register_syn
```

```{eval-rst}
.. autoapidata:: fastwarp.OUTPUT_LAYOUTS
```

```{eval-rst}
.. autoapifunction:: fastwarp.linear_session
```

```{eval-rst}
.. autoapiclass:: fastwarp.LinearSession
   :members:
```

```{eval-rst}
.. autoapiclass:: fastwarp.CancelToken
   :members:
```

## Recipe

The registration schedule. Guide: [Recipes](guide/recipes.md).

```{eval-rst}
.. autoapifunction:: fastwarp.cohort_recipe
```

## Resampling

Applying ANTs transform files on the CPU. Guide: [Resampling](guide/resampling.md).

```{eval-rst}
.. autoapifunction:: fastwarp.apply_transforms
```

```{eval-rst}
.. autoapifunction:: fastwarp.compose_field
```

```{eval-rst}
.. autoapidata:: fastwarp.INTERPOLATORS
```

## Label fusion

Joint label fusion on the CPU, as `antsJointFusion` runs it. Guide:
[Label fusion](guide/label-fusion.md).

```{eval-rst}
.. autoapifunction:: fastwarp.joint_label_fusion
```

```{eval-rst}
.. autoapifunction:: fastwarp.register_atlases
```

## ANTsPy compatibility

The module `fastwarp.ants`: ANTsPy's `ants.registration`, `ants.apply_transforms` and
`ants.joint_label_fusion`. Guide: [ANTsPy compatibility](guide/ants.md).

```{eval-rst}
.. autoapifunction:: fastwarp.ants.registration
```

```{eval-rst}
.. autoapifunction:: fastwarp.ants.apply_transforms
```

```{eval-rst}
.. autoapifunction:: fastwarp.ants.joint_label_fusion
```

```{eval-rst}
.. autoapiexception:: fastwarp.ants.UnsupportedArgument
```

## GPU checks

Guide: [GPU and memory](guide/gpu.md).

```{eval-rst}
.. autoapifunction:: fastwarp.gpu_available
```

```{eval-rst}
.. autoapifunction:: fastwarp.gpu_info
```

```{eval-rst}
.. autoapifunction:: fastwarp.fits_gpu
```

```{eval-rst}
.. autoapifunction:: fastwarp.release_idle_gpus
```

```{eval-rst}
.. autoapifunction:: fastwarp.iso_grid_dims
```

## Exceptions

When each one is raised: [Errors](errors.md).

```{eval-rst}
.. autoapiexception:: fastwarp.GpuUnavailableError
```

```{eval-rst}
.. autoapiexception:: fastwarp.AdapterNotFoundError
```

```{eval-rst}
.. autoapiexception:: fastwarp.GpuCapacityError
```

```{eval-rst}
.. autoapiexception:: fastwarp.HostMemoryError
```

```{eval-rst}
.. autoapiexception:: fastwarp.RegistrationError
```

```{eval-rst}
.. autoapiexception:: fastwarp.RegistrationCancelled
```

## Package information

```{eval-rst}
.. py:data:: fastwarp.__version__
   :type: str

   The installed version of FastWarp, for example ``"0.1.0"``, read from the package metadata.
   It is ``"0+unknown"`` when FastWarp runs from a source tree that was not installed.
```

```{eval-rst}
.. autoapidata:: fastwarp.CITATION
```

```{eval-rst}
.. autoapidata:: fastwarp.ENGINE_SOURCE
```

## Rust: GPU buffers

The Rust crate `fastwarp-gpu` lets a program that builds its own registration loop on
`WgpuBackend` run its own WGSL compute kernels, such as a metric or a regulariser of its own, on
the images and fields the backend holds, without copying them to the host and back.

- `GpuImage::buffer()` and `GpuField::buffer()` return the `wgpu::Buffer` that holds the data;
  `GpuImage::grid()` and `GpuField::grid()` return its grid.
- `backend.context().device` and `backend.context().queue` are the device and queue of the
  backend. Create pipelines and buffers on that device and submit on that queue, so that the
  kernels run in order with the backend's own operations.
- `WgpuBackend::image_from_buffer` and `WgpuBackend::field_from_buffer` (and their `_async`
  forms, for wasm32) wrap a buffer that the program created as an image or a field, without a
  copy.

### Layout

| | `GpuImage` | `GpuField` |
| --- | --- | --- |
| Element type | `f32` (WGSL `array<f32>`) | `f32` (WGSL `array<f32>`) |
| Values | `n = grid.num_voxels()` intensities | `3 * n` displacement components in LPS millimetres |
| Components | one per voxel | three planes, not interleaved: x in `0..n`, y in `n..2n`, z in `2n..3n` |
| Voxel order | voxel `(i, j, k)` is element `i + nx * (j + ny * k)` (x fastest) | the same within each plane |
| Size | exactly `4 * n` bytes | exactly `12 * n` bytes |
| Usage | at least `STORAGE \| COPY_SRC \| COPY_DST` (`fastwarp_gpu::pool::STORAGE_USAGE`) | the same |

There is no header, padding or stride in the buffer. The grid (size, spacing, origin and
direction) is not stored on the device; it stays with the `GpuImage` or `GpuField` on the host.

### Wrapping a buffer

`image_from_buffer` and `field_from_buffer` check that the buffer has exactly the size the grid
needs, has the three usages, fits the largest storage binding of the device and can be bound on the
backend's device. A buffer that fails a check, or that was destroyed or created on another device of
the same `wgpu::Instance`, is refused with an error. Some rules are not checked and are up to the
program:

- Create the buffer with `backend.context().device`: wgpu cannot tell apart the buffers of a
  separate `wgpu::Instance`.
- Do not wrap a buffer that is mapped.
- Do not wrap the buffer of an image or field the backend made (from `buffer()`), and do not wrap
  one buffer as two images or fields.

### Ownership and memory

- A buffer the backend allocated belongs to the backend's buffer pool. When its image or field is
  dropped, it returns to the pool and is reused for other data, so a clone of it must not be used
  after that.
- A wrapped buffer belongs to its image or field and never enters the pool. Dropping the image or
  field drops its handle; wgpu frees the memory once the program's own clones are gone too.
- `WgpuBackend::allocated_bytes`, `peak_allocated_bytes` and the capacity plans of
  `fastwarp_gpu::capacity` count the pool only, so a program budgets for its wrapped buffers
  itself.
- Operations that work in place (`scale`, `axpy`) write into the buffer of the field they are
  given, wrapped or not. Operations that take a field by value (`smooth_field`, `invert`,
  `invert_pair`) may write into that field and return it, or return a pooled buffer and drop it.
  Results computed from a borrowed field or image, such as a composition or a warped image, are
  new pooled buffers.
- The CC metric subtracts the most frequent intensity of an image when the image is uploaded, for
  precision; it subtracts nothing from a wrapped image, and a kernel that overwrites an uploaded
  image does not change the value it subtracts. Either way the CC changes only by `f32` rounding.

### Example

A kernel that scales a field by 2 on the backend's device:

```rust
let field = backend.upload_field(&host_field).await?;
let device = &backend.context().device;
let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
    label: Some("scale"),
    source: wgpu::ShaderSource::Wgsl(
        "@group(0) @binding(0) var<storage, read_write> data: array<f32>;
         @compute @workgroup_size(64)
         fn main(@builtin(global_invocation_id) id: vec3<u32>) {
             if (id.x < arrayLength(&data)) { data[id.x] = data[id.x] * 2.0; }
         }"
        .into(),
    ),
});
let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
    label: Some("scale"),
    layout: None,
    module: &module,
    entry_point: Some("main"),
    compilation_options: Default::default(),
    cache: None,
});
let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
    label: Some("scale"),
    layout: &pipeline.get_bind_group_layout(0),
    entries: &[wgpu::BindGroupEntry { binding: 0, resource: field.buffer().as_entire_binding() }],
});
let mut encoder = device.create_command_encoder(&Default::default());
{
    let mut pass = encoder.begin_compute_pass(&Default::default());
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.dispatch_workgroups((3 * field.grid().num_voxels() as u32).div_ceil(64), 1, 1);
}
backend.context().queue.submit(Some(encoder.finish()));
```

The test `crates/fastwarp-gpu/tests/buffer_access.rs` runs this kernel, wraps buffers and checks
the refusals.

## Rust: landmark displacement fields

The module `fastwarp_reg::landmark` fits a smooth displacement field to landmark pairs and
evaluates it, as WarpDrive (Oxenford et al. 2024) does for manual refinement of a normalization.
Each landmark has a target `t`, a source `s` and a radius `ρ` in millimetres; the field
`u(x) = Σ c_l exp(−(‖x − t_l‖ / ρ_l)²)` asks that `u(t) ≈ s − t`. The stiffness `λ ≥ 0` weighs
the analytic regulariser of Shusharina and Sharp (2012), the integral of the product of the
Laplacians of two Gaussian kernels. There is no Python or command-line interface yet.

```rust
use fastwarp_reg::landmark::{interaction_grid, FitOptions, Landmark, LandmarkField};

let landmarks = [Landmark { target: [10.0, -12.0, 4.0], source: [11.5, -12.0, 4.0], radius: 15.0 }];
let (field, report) = LandmarkField::fit(&landmarks, &FitOptions::new(0.1))?;
let u = field.evaluate([12.0, -12.0, 4.0]);
let grid = interaction_grid(&template_grid, 2.0)?;
let values = field.evaluate_grid(&grid)?;
```

### Fit

- The coefficients solve `(GᵀG + λR) c = Gᵀ d` per axis, with `d = s − t` and
  `G_kj = exp(−(‖t_k − t_j‖ / ρ_k)²)`. `G` uses the radius of the row landmark `k`, while the field
  uses the radius of each kernel's own centre, as WarpDrive does: with unequal radii and `λ = 0`
  the field does not pass exactly through the landmarks. With equal radii and `λ = 0` it does.
- `R_ii = 15κ` and `R_ij = κ exp(−q/2) (q² − 10q + 15)` with `q = ‖t_i − t_j‖² / (ρ_i ρ_j)`,
  `κ = (π/2)^{3/2} / r̄` and `r̄` the mean radius.
- Everything is computed in `f64` (WarpDrive builds the system in `float32` and only solves it in
  `f64`, so its results differ by `float32` rounding).
- `Solver::Auto` (the default) uses a Cholesky factorisation when the matrix is positive definite,
  its condition number is below `1e5` and its smallest singular value is at least `1e3` times the
  cutoff. For this test the largest singular value is bounded from above by the largest absolute
  row sum and the smallest comes from an inverse iteration that must converge. Otherwise, and always with `Solver::PseudoInverse`, a
  pseudo-inverse that zeroes every singular value at or below the absolute cutoff
  `singular_value_cutoff` (default `1e-6`, the tolerance WarpDrive gives its SVD). Duplicate or
  nearly duplicate landmarks, common along a smudge path, therefore give a finite least-squares
  field; two landmarks at one target with different sources give the mean of their displacements.
- `SolverReport` gives the path, why Cholesky was not used, the rank, the dropped singular values,
  the largest and smallest singular value and the condition number (estimates on the Cholesky
  path, computed on the pseudo-inverse path).
- A fit takes `O(M³)` time and about `40 M²` bytes (10 MB for 500 landmarks, 1 GB for 5000);
  there is no limit on `M`.
- No landmarks give the zero field. A radius that is not positive, a position that is not finite,
  or a negative stiffness is refused.

### Evaluation

- A landmark adds nothing farther than `4ρ` from its target. The term it drops there is below
  `exp(−16) ≈ 1.13e-7` times its coefficient, under `float32` resolution;
  `LandmarkField::cutoff_error_bound` gives the bound for the whole field and
  `LandmarkField::evaluate_exact` the sum without the cutoff.
- `evaluate_grid` visits only the voxels within each landmark's reach, slice by slice in parallel.
  Along each row of the grid the kernel follows a multiplicative recurrence, so a voxel costs two
  multiplications instead of an exponential, for any grid direction. It agrees with the point
  evaluation to rounding (within 1e-12 mm in the tests), except that a voxel within rounding
  distance of a cutoff sphere may keep or drop that landmark's term (at most `exp(−16)` times its
  coefficient).
- `evaluate` and `evaluate_points` (parallel, with landmarks binned in space) give the same values
  at a point.
- `interaction_grid(field_grid, spacing)` is the grid WarpDrive shows and edits: the origin and
  direction of `field_grid`, an isotropic `spacing`, and `int(n · h / spacing)` voxels per axis.
- Positions are in one physical frame (LPS millimetres, as `Grid`). The field does not change
  under a translation, a rotation or a reflection of all positions, other than moving with them.

### Tests and speed

`crates/fastwarp-reg/tests/landmark.rs` and the unit tests of the module check the closed form of
one landmark, the design and regulariser matrices against hand-computed values, exact
interpolation with equal radii, the row-radius system with unequal radii, independence of the
landmark order, translations, rotations and reflections, the limits of the stiffness, the cutoff
bound, grid against point evaluation on straight, oblique, sheared and one-voxel-thick grids and
with landmarks outside the grid, duplicates, the
fallback from Cholesky to the pseudo-inverse and the agreement of the two. These are analytic and
synthetic cases; comparisons with WarpDrive's own output (run in 3D Slicer) are to follow.

The ignored test `refit_and_interaction_grid_meet_the_time_budget`
(`cargo test --release -p fastwarp-reg --test landmark -- --ignored --nocapture`) fits 500
landmarks and evaluates them on a 2 mm grid of a 1 mm MNI template (98 × 116 × 94 voxels), and
fails above 0.5 s. On one 8-thread laptop CPU this took 0.07 to 0.24 s with radii of 15 mm, 50 mm
and a mix of 5 to 50 mm, and with an oblique grid.

### On the GPU

`fastwarp_gpu::GpuLandmarkEval` evaluates a fitted field on a grid on the GPU and returns the same
`VectorField` as `LandmarkField::evaluate_grid`:

```rust
use fastwarp_gpu::{BackendSelect, GpuContext, GpuLandmarkEval};

let ctx = GpuContext::new(&BackendSelect::from_env()?)?;
let eval = GpuLandmarkEval::new(&ctx)?;
let values = eval.evaluate_grid(&ctx, &field, &grid)?;
```

- A fit can give coefficients far larger than the displacement (terms that largely cancel; with
  500 landmarks of 5 to 50 mm the sum of the absolute terms at a voxel reached 49 000 times the
  field there). The kernel therefore adds and multiplies in double-single arithmetic (pairs of
  `float32`) and evaluates no exponential: the host tabulates, per landmark and grid axis, the
  axis's share of the squared distance and of the Gaussian in `float64`, and the GPU multiplies
  the three factors. The error-free sums are written so that a shader compiler cannot simplify
  them away, which some compilers otherwise do.
- The tables need the grid's axes to be orthogonal. Small departures (directions rounded in a
  NIfTI header) enter through a short series; a grid whose cross term can exceed `1e-3` of `ρ²`
  within a landmark's support (a sheared grid) is evaluated on the CPU instead.
  `GpuLandmarkEval::runs_on_device(field, grid)` tells which.
- Grids larger than the device's storage binding limit run in slabs.

`crates/fastwarp-gpu/tests/landmark_gpu.rs` compares the GPU with the CPU on the 2 mm grid of a 1 mm
MNI template (98 × 116 × 94 voxels) with 500 landmarks of 15 mm (stiffness 0.1 and 0), 50 mm and
5 to 50 mm on a straight and an oblique grid, on an oblique 512 × 512 plane, on thin, nearly
orthogonal and sheared grids with landmarks outside, and on a 240 × 240 × 200 grid in slabs under the
WebGPU default limits; it fails above 1e-5 mm. On an Intel Arc 140V the largest difference was
2.2e-6 mm (Vulkan, DX12 and the WARP software adapter gave the same values).

The ignored test `gpu_grid_evaluation_meets_the_time_budget`
(`cargo test --release -p fastwarp-gpu --test landmark_gpu -- --ignored --nocapture`) prints the
medians of the CPU and the GPU for that grid and for an oblique 512 × 512 plane, the GPU times
including the tile lists, the upload and the readback, and fails when the fit plus the GPU grid
take longer than 0.1 s or the GPU plane longer than 33 ms with radii of 15 mm. On the Arc 140V
(fit 0.05 to 0.06 s on its CPU; ranges of two runs on a machine in other use):

| Radii | Grid, CPU | Grid, GPU | Plane, CPU | Plane, GPU |
|---|---|---|---|---|
| 15 mm | 0.030 to 0.031 s | 0.016 s | 0.056 to 0.059 s | 0.021 s |
| 50 mm | 0.16 to 0.21 s | 0.065 to 0.094 s | 0.17 to 0.25 s | 0.058 to 0.063 s |
| 5 to 50 mm | 0.087 to 0.114 s | 0.058 to 0.079 s | 0.13 to 0.18 s | 0.043 to 0.075 s |

With radii of 50 mm or a mix up to 50 mm, the fit plus the GPU grid (0.11 to 0.15 s) and the GPU
plane (43 to 75 ms) are above those targets.

## Rust: dense fields, inversion and Jacobian

The module `fastwarp_reg::dense_field` turns a transform chain into one displacement field,
inverts a displacement field with a report of how well it did, and measures where a field folds
the image. Everything runs on the CPU in `f64` (`VectorField`), except `compose_field`, which
returns the `float32` field that {func}`fastwarp.compose_field` writes. There is no Python or
command-line interface for the inversion and the Jacobian yet.

```rust
use fastwarp_reg::dense_field::{compose_field, invert_field, jacobian_stats, InversionOptions};
use fastwarp_reg::field_ops::VectorField;
use fastwarp_reg::transform::{write_transform_file, TransformElem};

let correction = VectorField::from_displacement_field(&compose_field(&correction_chain, &grid)?);
let (inverse, report) = invert_field(&correction, None, &InversionOptions::default())?;
let stats = jacobian_stats(&correction, Some(&brain_mask))?;
forward.push(TransformElem::DisplacementField(correction.to_displacement_field()?));
backward.prepend(TransformElem::DisplacementField(inverse.to_displacement_field()?));
write_transform_file(Path::new("forward.h5"), &forward)?;
write_transform_file(Path::new("backward.h5"), &backward)?;
```

- `compose_field(chain, reference)`: `T(x) − x` at every voxel of `reference`, as
  `antsApplyTransforms -o [field.nii.gz,1]` (moved here from the command-line crate).
- `invert_field(field, initial, options)`: the inverse `v` of `x ↦ x + u(x)`. The update is the
  fixed-point step of ITK's `InvertDisplacementFieldImageFilter`, but the residual
  `‖v(y) + u(y + v(y))‖` is measured in millimetres, the iteration stops when the largest residual
  is below `max_residual_mm` (default 0.01 mm) or after `max_iterations` (default 200), the mean
  residual is not a stopping rule, and the boundary is not set to zero. Voxels still above the
  tolerance then get one Newton step, kept where it lowers their residual. `InversionReport`
  gives the iterations, whether the tolerance was reached, the Newton counts, the mean and largest
  residual, the number of voxels above `failed_residual_mm` (default 0.1 mm, counted as not
  inverted) and the residual of every voxel as a volume. Where `y + v(y)` leaves the field's grid,
  `u` counts as zero, so such voxels show up in the residual.
  `fastwarp_reg::field_ops::invert_displacement_field` is unchanged: the filter as SyN runs it.
- `jacobian_determinant(field)`: `det(I + ∇u)` at every voxel, with central differences in
  physical coordinates (one-sided on the faces). The inversion and the Jacobian refuse a field with
  values that are not finite.
- `jacobian_stats(field, mask)`: the determinant's voxel count, minimum, maximum and mean over the
  voxels inside a mask (a mask on another grid is tested at each voxel centre), the voxels at or
  below 0 (folds) and below 0.2 (strong compression, folds included), and their volumes in mm³.
- `TransformChain::prepend` adds an element that is applied last (`push` adds one that is applied
  first). `write_transform_file` writes a chain by file extension: `.h5` for any chain that
  is not empty, `.mat` for affine transforms only, `.nii` / `.nii.gz` for exactly one displacement field.

The tests are in `crates/fastwarp-reg/tests/dense_field.rs`: smooth fields on straight and oblique
grids invert below 0.01 mm, a translation reports the voxels that leave the grid, the Newton step
lowers the residual of a short iteration, affine fields have the determinant of their matrix, a
synthetic fold is found and measured with and without masks, and chains round-trip through
`.h5`, `.nii.gz` and `.mat` files.

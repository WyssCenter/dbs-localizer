# SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
# SPDX-License-Identifier: Apache-2.0

"""Implementation of the public FastWarp API; import the names from ``fastwarp``."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from os import PathLike, fspath
from pathlib import Path
from typing import Any

import numpy as np

from ._core import (
    AdapterNotFoundError,
    CancelToken,
    GpuUnavailableError,
    RegistrationCancelled,
    gpu_info,
)
from ._core import LinearSession as _LinearSession
from ._core import ants_apply_transforms as _ants_apply_transforms
from ._core import ants_joint_fusion as _ants_joint_fusion
from ._core import apply_transforms as _apply_transforms
from ._core import cohort_recipe as _cohort_recipe
from ._core import compose_field as _compose_field
from ._core import fits_gpu as _fits_gpu
from ._core import register_syn as _register_syn
from ._core import registrations_at_once as _registrations_at_once
from ._core import settle_engine as _settle_engine

#: The citation of FastWarp as one line of text, for method sections and logs.
CITATION = (
    "Köhler RM, Payonk JP, Neumann WJ. FastWarp: the GPU registration engine of "
    "Wyss DBS Localizer. https://github.com/WyssCenter/fastwarp; 2026."
)


def _image_args(img: Any) -> tuple:
    """(flat x-fastest float64 data, size, spacing, origin, direction) in ITK (LPS) geometry.

    Accepts an ``ANTsImage`` (or anything with ``numpy()``, ``spacing``, ``origin``,
    ``direction``) or a tuple ``(array, spacing, origin, direction)`` with ``array[i, j, k]``
    the voxel at ITK index (i, j, k).
    """
    if isinstance(img, tuple):
        arr, spacing, origin, direction = img
    else:
        arr, spacing, origin, direction = img.numpy(), img.spacing, img.origin, img.direction
    arr = np.asarray(arr)
    if arr.dtype not in (np.float32, np.float64):
        arr = arr.astype(np.float32)
    if arr.ndim != 3:
        raise ValueError(f"expected a 3D image, got shape {arr.shape}")
    # A view for the x-fastest (Fortran-ordered) arrays ANTs returns; copied only otherwise.
    flat = arr.ravel(order="F")
    d = np.asarray(direction, dtype=np.float64).reshape(3, 3)
    return (
        flat,
        tuple(int(n) for n in arr.shape),
        tuple(float(s) for s in spacing),
        tuple(float(o) for o in origin),
        tuple(tuple(float(v) for v in row) for row in d),
    )


def _warn_skipped(result: dict[str, Any], stacklevel: int = 3) -> dict[str, Any]:
    """Emits each engine warning of ``result`` (a level skipped for lack of samples)."""
    for w in result.get("warnings", ()):
        warnings.warn(f"fastwarp: {w}", UserWarning, stacklevel=stacklevel)
    return result


def _as_list(x: Any) -> list[Any]:
    return x if isinstance(x, list) else [x]


def _prefix_folder(prefix: str) -> Path:
    return Path(prefix + "Composite.h5").parent


def _prepared_prefix(out_prefix: str | PathLike[str]) -> str:
    """``out_prefix`` as a string, a trailing separator kept, its folder created (checked before
    the registration runs)."""
    prefix = fspath(out_prefix)
    _prefix_folder(prefix).mkdir(parents=True, exist_ok=True)
    return prefix


#: The output layouts :func:`register_syn` writes, the values of its ``outputs`` argument.
OUTPUT_LAYOUTS = ("composite", "split", "both")


def register_syn(
    fixed: Any | list[Any],
    moving: Any | list[Any],
    out_prefix: str | PathLike[str],
    *,
    iso_mm: float = 1.0,
    write_warped: bool = False,
    adapter: str | None = None,
    cancel: CancelToken | None = None,
    recipe: Mapping[str, Any] | None = None,
    outputs: str = "composite",
    fixed_mask: Any | None = None,
    moving_mask: Any | None = None,
    engine: str | None = None,
    linear_check_mask: Any | None = None,
) -> dict[str, Any]:
    """Register ``moving`` onto ``fixed`` and write ANTs transform files.

    By default the registration runs a centre-of-mass start, a rigid and an affine stage (Mattes
    mutual information on the first image of each side), then a SyN stage (symmetric normalization,
    the deformable registration of ANTs; neighbourhood cross-correlation on every image), on an
    isotropic grid of ``iso_mm`` millimetres built from the first fixed image. A stage-list
    ``recipe`` can choose another start and other stages, and the recipe's ``channel_metrics``
    Mattes mutual information for SyN channels of different contrast.

    Parameters
    ----------
    fixed : ANTsImage, tuple or list
        The image to register onto, or a list of one or more images (for example a T1-weighted, a
        T2-weighted and a FGATIR scan). An image is an ``ANTsImage`` or a tuple
        ``(array, spacing, origin, direction)`` in ITK (LPS) geometry.
    moving : ANTsImage, tuple or list
        The image to register, or a list of as many images as ``fixed``. The further moving
        images must already be aligned to the first one.
    out_prefix : str or os.PathLike
        Prefix of the output files, joined to the file names as text, as in ANTs: ``"out/sub_"``
        gives ``out/sub_Composite.h5``. A string that ends in a path separator, such as
        ``"out/sub/"``, names a folder (a :class:`pathlib.Path` drops the trailing separator). The
        folder is created when it is missing.
    iso_mm : float, default 1.0
        Voxel size of the registration grid, in millimetres. Must be positive.
    write_warped : bool, default False
        Also write ``<out_prefix>_Warped.nii.gz``: the first moving image warped onto the
        registration grid.
    adapter : str, optional
        Use the GPU whose name contains this text (case-insensitive). By default the
        ``FASTWARP_GPU_ADAPTER`` environment variable applies, if set, and otherwise FastWarp
        chooses.
    cancel : CancelToken, optional
        A token that another thread can use to stop the run.
    recipe : dict, optional
        The registration schedule, in one of two forms. The cohort form
        ``{"rigid": {...}, "affine": {...}, "syn": {...}}`` takes the fields :func:`cohort_recipe`
        returns. The stage-list form ``{"initial": ..., "stages": [...]}`` names the start
        (``"com"``, the default; ``"identity"``; a ``pathlib.Path`` or ``{"path": ..., "invert":
        bool}`` to a file with one affine; or ``(parameters, center)``) and the stages (dicts with
        ``"transform"`` set to ``"rigid"``, ``"affine"`` or ``"syn"``: any number of linear stages,
        then any number of SyN stages, which must end with the same shrink factor). In a stage
        list, ``"fixed_mask": False`` or ``"moving_mask": False`` on a stage keeps that mask of
        the call out of that stage (both default to ``True``). Both forms take
        ``"winsorize"``: ``[lower, upper]`` quantiles (default ``[0.005, 0.995]``) or ``None`` for
        a plain rescale to [0, 1], and ``"histogram_matching"``: ``True`` matches the histogram of
        each moving image to its fixed image (ITK's histogram matching, as ``antsRegistration
        --use-histogram-matching 1``; default ``False``). A stage or field left out keeps its
        default. See :doc:`/guide/recipes`.
    outputs : {"composite", "split", "both"}, default "composite"
        Which transform files to write: the composites ``Composite.h5`` and
        ``InverseComposite.h5`` with ``0GenericAffine.mat``; ANTs' separate files
        ``0GenericAffine.mat``, ``1Warp.nii.gz`` and ``1InverseWarp.nii.gz``; or both. See
        :data:`OUTPUT_LAYOUTS`.
    fixed_mask : ANTsImage or tuple, optional
        A mask in the space of the fixed image, on any grid; its non-zero voxels are inside. Every
        stage uses only the parts of the images inside it, as ``antsRegistration --masks
        [fixedMask,...]`` given once, except the stages of a stage-list recipe that switch it off
        (``"fixed_mask": False``). Use it to leave out, for example, a lesion in the fixed image,
        or to restrict a last SyN stage to a region. See :doc:`/guide/normalization`.
    moving_mask : ANTsImage or tuple, optional
        A mask in the space of the moving image, on any grid; its non-zero voxels are inside. Every
        stage uses only the parts of the images inside it (except the stages of a stage-list recipe
        that switch it off with ``"moving_mask": False``), so that a lesion or a resection cavity
        outside the mask does not drive the registration. A rigid or affine stage counts a sample
        only when the transform maps it inside the mask.
    engine : {"gpu", "cpu", "auto"}, optional
        The engine. ``"gpu"`` needs a usable GPU. ``"cpu"`` runs the ``float64`` reference engine
        on all host threads: much slower than the GPU (minutes instead of seconds for a 1 mm head),
        with results that agree with the GPU's within tolerance, not bit for bit. ``"auto"`` uses
        the GPU, or the CPU engine with a ``UserWarning`` when there is no usable GPU. By default
        the ``FASTWARP_ENGINE`` environment variable applies, if set, and otherwise ``"gpu"``. See
        :doc:`/guide/cpu`.
    linear_check_mask : ANTsImage or tuple, optional
        A mask in the space of the fixed image, on any grid, usually the template's brain mask,
        that checks the rigid and affine stages (not part of ANTs). The linear stages run as
        usual, then again from the same start sampling only inside this mask (in place of
        ``fixed_mask``; a stage that switches ``"fixed_mask"`` off runs without a mask). When the
        two results place the voxels of the mask more than 10 mm apart on average, the masked
        result is used. Give it when the moving scans reach far below the brain (neck, shoulders):
        the mutual information of the whole head can then prefer a template that is too small and
        too high. See :doc:`/guide/normalization`.

    Returns
    -------
    dict
        Timings in seconds (``total_s``, ``resample_s``, ``preprocess_s``, ``linear_s``, ``syn_s``,
        ``warp_s``, ``write_s``), the engine that ran (``engine``: ``"gpu"`` or ``"cpu"``), the
        GPU with its graphics API and type, or ``"cpu (f64, N threads)"`` (``adapter``), the
        registration grid size (``grid``), one ``(level, grid_size, iterations, converged,
        energy)`` tuple per SyN level (``levels``: the levels of every SyN stage, one stage after
        the other; empty without SyN), the same tuples grouped by SyN stage (``syn_stages``: one
        list per SyN stage), the combined affine
        (``affine_parameters``, ``affine_center``), the start (``initial_parameters``,
        ``initial_center``), one dict per linear stage (``linear_stages``: ``transform``,
        ``iterations``, ``metric``, ``dropped``), what the check of
        ``linear_check_mask`` found (``linear_check``: ``distance_mm`` between the plain and the
        masked result, and ``used_mask``, whether the masked result was used; ``None`` without
        that mask), whether a SyN stage ran
        (``deformable``), the paths written (``files``), ``peak_gpu_bytes``,
        ``memory_budget_bytes`` (both ``None`` on the CPU engine), the full ``recipe`` that ran,
        and ``warnings``: one message per
        linear level that was skipped because its samples left the metric undefined, and one per
        linear stage that was dropped because an evaluation of the metric had no usable sample
        (each is also emitted as a ``UserWarning``).

    Raises
    ------
    ValueError
        An argument or the recipe is invalid, a mask is not a 3D image or has no voxel inside,
        or a mask is given that no stage would use (a linear-check mask for a recipe without a
        rigid or affine stage, or a mask that every stage switches off). Checked before the GPU
        is opened.
    GpuUnavailableError
        No usable GPU. Raised before any work, so the caller can run ANTs instead.
    AdapterNotFoundError
        ``adapter`` (or ``FASTWARP_GPU_ADAPTER``) matches no GPU adapter, whatever the
        engine (``"auto"`` does not fall back to the CPU for it). A subclass of
        ``GpuUnavailableError``; the message lists the adapters found and a close match.
    GpuCapacityError
        The stages of the recipe do not fit the GPU's memory. Raised before any work.
    HostMemoryError
        On the CPU engine, the registration needs more memory than the host has available (an
        estimate). Raised before any work.
    RegistrationCancelled
        ``cancel`` was cancelled. No files are written.
    RegistrationError
        The registration failed, for example on an image with NaN voxels, or because no voxel of a
        SyN level lies inside both masks.

    See Also
    --------
    fits_gpu : Check the GPU memory without registering.
    cohort_recipe : The default recipe.
    linear_session : Rigid or affine fits only.

    Notes
    -----
    The call releases Python's global interpreter lock while it runs, so other Python threads keep
    running; it also reads the image arrays without the lock, so they must not be changed until it
    returns. With the default outputs the files are ``<out_prefix>Composite.h5`` (warps the moving
    image onto the fixed image), ``<out_prefix>InverseComposite.h5`` (the inverse) and
    ``<out_prefix>0GenericAffine.mat`` (the affine part).
    """
    result = _register_syn(
        [_image_args(i) for i in _as_list(fixed)],
        [_image_args(i) for i in _as_list(moving)],
        _prepared_prefix(out_prefix),
        iso_mm=float(iso_mm),
        write_warped=write_warped,
        adapter=adapter,
        cancel=cancel,
        recipe=_recipe_arg(recipe),
        outputs=outputs,
        fixed_mask=None if fixed_mask is None else _image_args(fixed_mask),
        moving_mask=None if moving_mask is None else _image_args(moving_mask),
        engine=engine,
        linear_check_mask=None if linear_check_mask is None else _image_args(linear_check_mask),
    )
    return _warn_skipped(result)


def _as_dict(stage: Any) -> Any:
    return dict(stage) if isinstance(stage, Mapping) else stage


def _initial_arg(initial: Any) -> Any:
    if isinstance(initial, PathLike):
        return {"path": fspath(initial)}
    if isinstance(initial, Mapping):
        d = dict(initial)
        if isinstance(d.get("path"), PathLike):
            d["path"] = fspath(d["path"])
        return d
    if isinstance(initial, (tuple, list)) and len(initial) == 2:
        params, center = _initial((initial[0], initial[1]))
        return {"parameters": list(params), "center": list(center)}
    return initial


def _recipe_arg(recipe: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """``recipe`` as plain dicts and lists for the extension: mappings copied, the stage list
    made a list of dicts, a path start made ``{"path": str}``."""
    if recipe is None:
        return None
    out: dict[str, Any] = {}
    for k, v in recipe.items():
        if k == "stages" and isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
            out[k] = [_as_dict(stage) for stage in v]
        elif k == "initial":
            out[k] = _initial_arg(v)
        elif k == "winsorize" and isinstance(v, tuple):
            out[k] = list(v)
        else:
            out[k] = _as_dict(v)
    return out


def cohort_recipe(channels: int = 1) -> dict[str, dict[str, Any]]:
    """Return the default registration recipe in full, in the cohort form.

    The rigid and affine stages use Mattes mutual information with 32 histogram bins on 25 % of
    the voxels, sampled on a regular grid, and at most 1000, 500, 250 and 100 iterations on four
    levels. The SyN stage uses cross-correlation in a window of radius 4 voxels, a gradient step of
    0.1, an update-field variance of 3 voxels² and no total-field smoothing, with at most 100, 70,
    50 and 20 iterations. All stages shrink the images by 8, 4, 2 and 1 and smooth them with
    Gaussian sigmas of 3, 2, 1 and 0 voxels. It is the recipe of Wyss DBS Localizer.

    Parameters
    ----------
    channels : int, default 1
        Number of images per side, at least 1. The SyN stage weights each channel ``1 / channels``.

    Returns
    -------
    dict
        ``{"rigid": {...}, "affine": {...}, "syn": {...}}`` with every field present, in the form
        :func:`register_syn` takes as ``recipe``.

    Raises
    ------
    ValueError
        ``channels`` is less than 1.
    """
    return _cohort_recipe(channels)


def iso_grid_dims(img: Any, iso_mm: float = 1.0) -> tuple[int, int, int]:
    """Return the size of the registration grid that :func:`register_syn` builds.

    Along each axis the grid has ``floor((n - 1) * spacing / iso_mm) + 1`` voxels, where ``n`` and
    ``spacing`` are the image's size and spacing along that axis; an axis whose spacing already
    equals ``iso_mm`` keeps its size.

    Parameters
    ----------
    img : ANTsImage or tuple
        The fixed image, as an ``ANTsImage`` or a tuple ``(array, spacing, origin, direction)``.
    iso_mm : float, default 1.0
        Voxel size of the registration grid, in millimetres.

    Returns
    -------
    tuple of int
        Voxels along each of the three axes.
    """
    shape = img.shape if not isinstance(img, tuple) else np.shape(img[0])
    spacing = img.spacing if not isinstance(img, tuple) else img[1]
    out = []
    for n, sp in zip(shape, spacing, strict=True):
        if abs(sp - iso_mm) < 1e-6:
            out.append(int(n))
        else:
            out.append(max(int(np.floor((n - 1) * sp / iso_mm + 1e-9)) + 1, 1))
    return (out[0], out[1], out[2])


def fits_gpu(
    fixed: Any,
    moving: Any | None = None,
    *,
    iso_mm: float = 1.0,
    channels: int | None = None,
    adapter: str | None = None,
    recipe: Mapping[str, Any] | None = None,
    fixed_mask: Any | None = None,
    moving_mask: Any | None = None,
) -> bool:
    """Check whether :func:`register_syn` would fit the GPU's memory, without registering.

    Runs the same capacity check as :func:`register_syn`. Returns ``False`` when there is no usable
    GPU.

    Parameters
    ----------
    fixed : ANTsImage, tuple or list
        The fixed image, or a list of images, as :func:`register_syn` takes them. The first
        fixed image sets the registration grid.
    moving : ANTsImage, tuple or list, optional
        The moving image or images, as many as ``fixed``. The largest of their registration grids
        counts. Without it, the moving image is assumed to have the fixed image's grid, which
        undercounts when the moving image is larger; pass it for the exact answer.
    iso_mm : float, default 1.0
        Voxel size of the registration grid, in millimetres. Must be positive.
    channels : int, optional
        Number of channels, at least 1. Defaults to the number of fixed images. Give ``channels=3``
        to ask about three channels while passing one image.
    adapter : str, optional
        Check the GPU whose name contains this text.
    recipe : dict, optional
        The recipe, as :func:`register_syn` takes it; by default the default recipe. Each phase is
        checked on its own: a recipe without a SyN stage needs much less memory.
    fixed_mask, moving_mask : ANTsImage or tuple, optional
        The masks :func:`register_syn` would get; only their grid sizes count. They stay on their
        own grids on the GPU during the SyN stages that use them (the recipe's switches select
        those), and each level needs more memory with them. The rigid and affine stages upload
        the moving mask as one bit per voxel.

    Returns
    -------
    bool
        ``True`` when the registration fits, ``False`` when it does not or there is no GPU.

    Raises
    ------
    ValueError
        No fixed images, not as many moving images as fixed ones, ``channels`` below 1
        or not equal to the number of fixed images in a list, ``iso_mm`` not positive, an
        invalid recipe, a mask that is not 3D, or a mask that every stage switches off.
    AdapterNotFoundError
        ``adapter`` (or ``FASTWARP_GPU_ADAPTER``) matches no GPU adapter.

    See Also
    --------
    iso_grid_dims : The size of the registration grid.
    gpu_info : The GPU and its memory budget.
    """
    fixed_list = _as_list(fixed)
    if not fixed_list:
        raise ValueError("give at least one fixed image")
    moving_list = None if moving is None else _as_list(moving)
    if moving_list is not None and len(moving_list) != len(fixed_list):
        raise ValueError("give as many moving images as fixed images")
    if channels is None:
        channels = len(fixed_list)
    elif isinstance(fixed, list) and channels != len(fixed_list):
        raise ValueError(f"channels={channels} does not match {len(fixed_list)} fixed images")
    elif channels < 1:
        raise ValueError("channels must be at least 1")
    iso_mm = float(iso_mm)
    if not (math.isfinite(iso_mm) and iso_mm > 0.0):
        raise ValueError("iso_mm must be a positive number")
    fixed_img = fixed_list[0]
    moving_dims = None
    if moving_list is not None:
        grids = [iso_grid_dims(m, iso_mm) for m in moving_list]
        moving_dims = max(grids, key=lambda d: d[0] * d[1] * d[2])
    try:
        return _fits_gpu(
            iso_grid_dims(fixed_img, iso_mm),
            channels,
            adapter,
            moving_dims,
            _recipe_arg(recipe),
            None if fixed_mask is None else _mask_dims(fixed_mask),
            None if moving_mask is None else _mask_dims(moving_mask),
        )
    except AdapterNotFoundError:
        raise
    except GpuUnavailableError:
        return False


def _mask_dims(mask: Any) -> tuple[int, int, int]:
    """The grid size of a mask given as an ``ANTsImage`` or as a tuple
    ``(array, spacing, origin, direction)``."""
    shape = tuple(int(n) for n in (np.shape(mask[0]) if isinstance(mask, tuple) else mask.shape))
    if len(shape) != 3:
        raise ValueError(f"expected a 3D mask, got shape {shape}")
    return (shape[0], shape[1], shape[2])


def gpu_available(adapter: str | None = None) -> bool:
    """Return whether a usable GPU opens.

    Software adapters, which emulate a GPU on the CPU, count only when
    ``FASTWARP_GPU_ALLOW_SOFTWARE=1`` is set.

    Parameters
    ----------
    adapter : str, optional
        Check the GPU whose name contains this text.

    Returns
    -------
    bool
        ``True`` when :func:`gpu_info` would succeed.

    Raises
    ------
    AdapterNotFoundError
        ``adapter`` (or ``FASTWARP_GPU_ADAPTER``) matches no GPU adapter.
    """
    try:
        gpu_info(adapter)
    except AdapterNotFoundError:
        raise
    except GpuUnavailableError:
        return False
    return True


#: The interpolators :func:`apply_transforms` accepts, by their ANTs names.
INTERPOLATORS = ("linear", "nearestNeighbor", "lanczosWindowedSinc")


def _grid_args(ref: Any) -> tuple:
    """(size, spacing, origin, direction) of an ``ANTsImage`` or of a tuple
    ``(shape, spacing, origin, direction)``."""
    if isinstance(ref, tuple):
        shape, spacing, origin, direction = ref
    else:
        shape, spacing, origin, direction = ref.shape, ref.spacing, ref.origin, ref.direction
    if len(shape) != 3:
        raise ValueError(f"expected a 3D reference, got shape {tuple(shape)}")
    d = np.asarray(direction, dtype=np.float64).reshape(3, 3)
    return (
        tuple(int(n) for n in shape),
        tuple(float(v) for v in spacing),
        tuple(float(v) for v in origin),
        tuple(tuple(float(v) for v in row) for row in d),
    )


def _transform_paths(transforms: Any) -> list[str]:
    items = [transforms] if isinstance(transforms, (str, PathLike)) else list(transforms)
    for t in items:
        if not Path(t).is_file():
            raise FileNotFoundError(f"transform file {t} does not exist")
    return [str(t) for t in items]


def _invert_flags(invert: Any, count: int) -> list[bool] | None:
    """``invert`` as one ``bool`` per transform (``None`` stays ``None``: nothing inverted)."""
    if invert is None:
        return None
    if isinstance(invert, np.ndarray) and invert.ndim == 1 and invert.dtype == bool:
        invert = invert.tolist()
    if isinstance(invert, (bool, np.bool_)) or not isinstance(invert, Sequence):
        raise ValueError("invert must be a list with one bool per transform")
    flags = list(invert)
    if len(flags) != count:
        raise ValueError(f"invert has {len(flags)} flags for {count} transforms")
    if not all(isinstance(f, (bool, np.bool_)) for f in flags):
        raise ValueError("invert must hold bools (True inverts that transform)")
    return [bool(f) for f in flags]


def compose_field(
    transforms: str | PathLike[str] | list[str | PathLike[str]],
    reference: Any,
    out_path: str | PathLike[str],
    *,
    compression_level: int | None = None,
    invert: Sequence[bool] | None = None,
) -> Path:
    """Write a list of transforms as one displacement field on a reference grid.

    This is the file that ``antsApplyTransforms -o [field.nii.gz,1]`` writes: a NIfTI image of
    ``float32`` displacement vectors in LPS millimetres. It runs in parallel on the CPU and needs no
    GPU.

    Parameters
    ----------
    transforms : str, os.PathLike or list
        One transform file or a list of them, with the same meaning as the ``transformlist`` of
        ``ants.apply_transforms``: a point of the reference grid goes through the first file first.
        Files can be ``.h5``, ``.mat``, ``.txt``, ``.tfm``, ``.nii`` or ``.nii.gz``.
    reference : ANTsImage or tuple
        The output grid: an ``ANTsImage``, or a tuple ``(shape, spacing, origin, direction)``.
    out_path : str or os.PathLike
        The output file. ``.nii.gz`` is compressed with gzip on several threads; ``.nii`` is
        written uncompressed. The folder is created when it is missing, after the transforms have
        been read and the field computed.
    compression_level : int, optional
        Gzip level from 0 to 9; by default 1. Level 0 writes a valid gzip file without
        compressing it, which suits displacement fields because they barely compress.
    invert : list of bool, optional
        One flag per transform, as for :func:`apply_transforms`.

    Returns
    -------
    pathlib.Path
        The output path.

    Raises
    ------
    FileNotFoundError
        A transform file does not exist.
    ValueError
        ``compression_level`` is above 9, the transform list is empty, or ``invert`` is invalid.
    RegistrationError
        A transform file cannot be read, or the output cannot be written.
    """
    paths = _transform_paths(transforms)
    flags = _invert_flags(invert, len(paths))
    out = Path(out_path)
    _compose_field(
        paths,
        _grid_args(reference),
        str(out),
        compression_level=compression_level,
        invert=flags,
    )
    return out


def apply_transforms(
    moving: Any,
    reference: Any,
    transforms: str | PathLike[str] | list[str | PathLike[str]],
    *,
    interpolation: str = "linear",
    default_value: float = 0.0,
    invert: Sequence[bool] | None = None,
) -> Any:
    """Resample an image through a list of transforms, like ``antsApplyTransforms``.

    Runs in parallel on the CPU and needs no GPU.

    Parameters
    ----------
    moving : ANTsImage or tuple
        The image to resample.
    reference : ANTsImage or tuple
        The output grid: an ``ANTsImage``, or a tuple ``(shape, spacing, origin, direction)``.
    transforms : str, os.PathLike or list
        One transform file or a list of them, with the same meaning as the ``transformlist`` of
        ``ants.apply_transforms``. To warp a moving image onto the fixed image of a
        :func:`register_syn` run, pass its ``Composite.h5``.
    interpolation : str, default "linear"
        One of :data:`INTERPOLATORS`: ``"linear"``, ``"nearestNeighbor"`` (for label images) or
        ``"lanczosWindowedSinc"``.
    default_value : float, default 0.0
        Value of output voxels that map outside ``moving``.
    invert : list of bool, optional
        ANTsPy's ``whichtoinvert``: one ``bool`` per transform, ``True`` to use that transform's
        inverse in its place, as ``antsApplyTransforms -t [file,1]`` does. Only linear transforms
        (``.mat``, ``.txt``, composites of affines) can be inverted. ``None`` inverts nothing;
        unlike ANTsPy there is no automatic default.

    Returns
    -------
    ANTsImage or numpy.ndarray
        An ``ANTsImage`` like ``reference`` when ``reference`` is one, otherwise a ``float32``
        array of the reference's shape.

    Raises
    ------
    FileNotFoundError
        A transform file does not exist.
    ValueError
        ``interpolation`` is not supported, the transform list is empty, or ``invert`` does not
        hold one ``bool`` per transform or inverts a displacement field.
    RegistrationError
        A transform file cannot be read.
    """
    size, spacing, origin, direction = _grid_args(reference)
    paths = _transform_paths(transforms)
    flat = _apply_transforms(
        _image_args(moving),
        (size, spacing, origin, direction),
        paths,
        interpolation=interpolation,
        default_value=float(default_value),
        invert=_invert_flags(invert, len(paths)),
    )
    arr = flat.reshape(size, order="F")
    if hasattr(reference, "new_image_like"):
        return reference.new_image_like(arr)
    return arr


def _initial(initial: tuple[Any, Any] | None) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
    if initial is None:
        return None
    params, center = initial
    if np.size(params) != 12 or np.size(center) != 3:
        raise ValueError("initial must be (12 affine parameters, 3-element centre)")
    return (
        tuple(float(v) for v in np.asarray(params, dtype=np.float64).ravel()),
        tuple(float(v) for v in np.asarray(center, dtype=np.float64).ravel()),
    )


class LinearSession:
    """Rigid and affine fits of one image pair on the chosen engine (the GPU by default).

    Made by :func:`linear_session`. The two images are prepared once (converted, and winsorized
    when ``winsorize`` is given), and their smoothed copies are kept between fits. Several fits of
    the same pair, such as a search from several starting positions or a rigid fit followed by an
    affine one, then pay for this preparation only once.

    Use the session in a ``with`` block, or call :meth:`close`, to free the engine and the images.
    """

    def __init__(
        self,
        fixed: Any,
        moving: Any,
        *,
        fixed_mask: Any | None = None,
        winsorize: tuple[float, float] | None = None,
        adapter: str | None = None,
        engine: str | None = None,
    ) -> None:
        self._core = _LinearSession(
            _image_args(fixed),
            _image_args(moving),
            fixed_mask=None if fixed_mask is None else _image_args(fixed_mask),
            winsorize=None if winsorize is None else (float(winsorize[0]), float(winsorize[1])),
            adapter=adapter,
            engine=engine,
        )

    @property
    def adapter(self) -> str:
        """Name of the GPU the session uses, with its graphics API and type, or
        ``"cpu (f64, N threads)"`` on the CPU engine."""
        return self._core.adapter

    @property
    def engine(self) -> str:
        """The engine the session uses: ``"gpu"`` or ``"cpu"``."""
        return self._core.engine

    @property
    def com_initial(self) -> tuple[tuple[float, ...], tuple[float, float, float]]:
        """The start that ``initial=None`` uses: ``(parameters, center)``.

        An affine that translates the centre of intensity mass of the fixed image onto that of the
        moving image: 12 parameters (identity matrix, then the translation in millimetres) and its
        centre in LPS millimetres.
        """
        return self._core.com_initial

    def register(
        self,
        stage: Mapping[str, Any] | None = None,
        initial: tuple[Any, Any] | None = None,
        use_mask: bool = True,
        out_prefix: str | PathLike[str] | None = None,
        cancel: CancelToken | None = None,
        *,
        transform: str = "rigid",
        mask: Any | None = None,
    ) -> dict[str, Any]:
        """Run one rigid or affine fit and return its result.

        Parameters
        ----------
        stage : dict, optional
            The schedule: the fields of ``cohort_recipe()["rigid"]``. Fields left out keep their
            defaults.
        initial : tuple, optional
            The start, ``(parameters, center)`` of an affine that maps points of the fixed image to
            points of the moving image: 12 parameters (the 3 x 3 matrix row by row, then the
            translation in millimetres) and 3 centre coordinates in LPS millimetres. By default the
            centres of intensity mass (:attr:`com_initial`), as ``antsRegistration
            --initial-moving-transform [fixed,moving,1]``. The fit starts from the identity centred
            there and is combined with ``initial``.
        use_mask : bool, default True
            Sample the metric only inside the mask: ``mask`` if given, otherwise the session's
            ``fixed_mask``, if any.
        out_prefix : str or os.PathLike, optional
            Write the result as ``<out_prefix>0GenericAffine.mat``. A string ending in a path
            separator names a folder; the folder is created when it is missing.
        cancel : CancelToken, optional
            A token that another thread can use to stop the fit.
        transform : {"rigid", "affine"}, default "rigid"
            Rotation and translation, or also scaling and shearing.
        mask : ANTsImage or tuple, optional
            A fixed-image mask for this fit only, on any grid; its non-zero voxels are inside.

        Returns
        -------
        dict
            ``parameters`` and ``center`` (start and fit combined, what ``0GenericAffine.mat``
            holds), ``initial_parameters`` and ``initial_center``, ``metric`` (the final value
            of the negative mutual information, lower is better; ``None`` when the last level ran no
            iteration or the stage was dropped), ``iterations`` per level, ``total_s``,
            ``transform``, ``stage`` (the full schedule), ``adapter``, and ``warnings``: one
            message per level that was skipped because its samples left the metric undefined, and
            one when the stage was dropped because an evaluation of the metric had no usable
            sample (each is also emitted as a ``UserWarning``).

        Raises
        ------
        ValueError
            An argument or the stage is invalid, a ``mask`` is given with ``use_mask=False``, or the
            session is closed or busy with another fit.
        RegistrationCancelled
            ``cancel`` was cancelled.
        RegistrationError
            The fit failed, for example because the GPU ran out of memory.
        """
        result = self._core.register(
            stage=None if stage is None else dict(stage),
            initial=_initial(initial),
            use_mask=use_mask,
            out_prefix=None if out_prefix is None else _prepared_prefix(out_prefix),
            cancel=cancel,
            transform=transform,
            mask=None if mask is None else _image_args(mask),
        )
        return _warn_skipped(result)

    def close(self) -> None:
        """Free the GPU and the images. Using the session afterwards raises ``ValueError``."""
        self._core.close()

    def __enter__(self) -> LinearSession:
        return self

    def __exit__(self, *args: object) -> bool:
        self.close()
        return False


def linear_session(
    fixed: Any,
    moving: Any,
    *,
    fixed_mask: Any | None = None,
    winsorize: tuple[float, float] | None = None,
    adapter: str | None = None,
    engine: str | None = None,
) -> LinearSession:
    """Prepare an image pair for rigid and affine fits on the chosen engine.

    Opens the engine and prepares the images now; each :meth:`LinearSession.register` call then runs
    one fit. Unlike :func:`register_syn`, the session registers the images on their own grids,
    without resampling them, and changes their intensities only when ``winsorize`` is given.

    Parameters
    ----------
    fixed : ANTsImage or tuple
        The image to register onto.
    moving : ANTsImage or tuple
        The image to register.
    fixed_mask : ANTsImage or tuple, optional
        A mask on any grid whose non-zero voxels mark where the metric samples the fixed image, in
        every fit with ``use_mask=True`` that brings no mask of its own.
    winsorize : tuple of float, optional
        ``(lower, upper)`` quantiles, as ``antsRegistration --winsorize-image-intensities``:
        intensities below the lower or above the upper quantile are clipped to it, and the result
        is rescaled to [0, 1]. ``(0.0, 1.0)`` only rescales, which is what ``antsRegistration``
        does without that option. By default the intensities are used as they are; the result can
        then differ slightly from a run with ``(0.0, 1.0)``, because the GPU computes in 32-bit
        floating point.
    adapter : str, optional
        Use the GPU whose name contains this text.
    engine : {"gpu", "cpu", "auto"}, optional
        The engine. ``"gpu"`` needs a usable GPU. ``"cpu"`` runs the ``float64`` reference engine
        on all host threads: much slower than the GPU (minutes instead of seconds for a 1 mm head),
        with results that agree with the GPU's within tolerance, not bit for bit. ``"auto"`` uses
        the GPU, or the CPU engine with a ``UserWarning`` when there is no usable GPU. By default
        the ``FASTWARP_ENGINE`` environment variable applies, if set, and otherwise ``"gpu"``. See
        :doc:`/guide/cpu`.

    Returns
    -------
    LinearSession
        The prepared session; use it in a ``with`` block.

    Raises
    ------
    ValueError
        ``winsorize`` is not ``(lower, upper)`` with ``0 <= lower < upper <= 1``, or an image is
        not 3D.
    GpuUnavailableError
        No usable GPU.
    RegistrationError
        The images cannot be prepared, for example because they have NaN voxels.

    See Also
    --------
    register_syn : Full normalization, including the rigid and affine stages.
    """
    return LinearSession(
        fixed, moving, fixed_mask=fixed_mask, winsorize=winsorize, adapter=adapter, engine=engine
    )


_JLF_LABELS = "<labels>.nii"
_JLF_INTENSITY = "<intensity%d>.nii"
_JLF_POSTERIOR = "<posterior%d>.nii"
_JLF_WEIGHTS = "<weights%d>.nii"


def _exact_args(img: Any) -> tuple:
    """:func:`_image_args` with integer voxels as ``float64``, so labels stay exact."""
    if isinstance(img, tuple):
        arr, spacing, origin, direction = img
    else:
        arr, spacing, origin, direction = img.numpy(), img.spacing, img.origin, img.direction
    arr = np.asarray(arr)
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
    return _image_args((arr, spacing, origin, direction))


def _radius(value: Any, what: str) -> str:
    values = [value] if isinstance(value, (int, np.integer)) else list(value)
    if len(values) not in (1, 3) or not all(
        isinstance(v, (int, np.integer)) and not isinstance(v, bool) and v >= 0 for v in values
    ):
        raise ValueError(f"{what} must be a non-negative int or three of them")
    return "x".join(str(int(v)) for v in values)


def _modalities(img: Any) -> list[Any]:
    return list(img) if isinstance(img, list) else [img]


def joint_label_fusion(
    target: Any,
    atlases: Sequence[Any],
    labels: Sequence[Any] | None = None,
    *,
    mask: Any = None,
    alpha: float = 0.1,
    beta: float = 2.0,
    patch_radius: int | Sequence[int] = 2,
    search_radius: Any = 3,
    metric: str = "PC",
    nonnegative: bool = False,
    exclusions: Mapping[int, Any] | None = None,
    return_posteriors: bool = False,
    return_weights: bool = False,
    cancel: CancelToken | None = None,
    mode: str = "cpu",
    adapter: str | None = None,
) -> dict[str, Any]:
    """Fuse atlas labels and intensities onto a target image, as ``antsJointFusion`` does.

    Joint label fusion (Wang et al. 2013) weights the atlases at each voxel by how well their
    patches match the target's, taking into account that atlases make correlated errors. It runs
    the same code as ``fastwarp ants-joint-fusion`` on the CPU, in parallel, and needs no GPU;
    with ``mode="hybrid"`` the patch search, most of the work, runs on the GPU, with ``mode="gpu"``
    nearly everything.
    The atlases must already be registered to the target and resampled onto its grid (labels
    with ``"nearestNeighbor"``). Images are matched by voxel index, as in ANTs.

    Parameters
    ----------
    target : ANTsImage or tuple, or a list of them
        The target image, or one image per modality.
    atlases : list
        The atlas images (at least two), in atlas order. Each is an image, or a list with one
        image per modality; every atlas has the same modalities, as many as the target or more
        (with one target image, only each atlas's first modality guides the search and weights).
    labels : list, optional
        One label image per atlas for label fusion, with whole numbers from 0 to 4294967295 (other
        values raise ``ValueError``); without it only intensities are fused.
    mask : ANTsImage or tuple, optional
        Fuse only where the mask, truncated to an integer, is not 0.
    alpha : float, default 0.1
        Added to the diagonal of the joint error matrix (``-a``).
    beta : float, default 2.0
        Exponent of the patch difference products (``-b``). ``alpha`` and ``beta`` are
        rounded to ``float32``, as ``antsJointFusion`` reads them.
    patch_radius : int or 3 ints, default 2
        Patch radius in voxels (``-p``), at most 5.
    search_radius : int, 3 ints or image, default 3
        Search radius in voxels (``-s``), at most 10, or an image with an isotropic radius per
        voxel (0 skips the voxel).
    metric : {"PC", "MSQ"}, default "PC"
        Patch similarity of the search: Pearson correlation or mean squares (``-m``).
    nonnegative : bool, default False
        Non-negative least squares for the weights (``-c 1``).
    exclusions : dict, optional
        ``{label: image}``: the label cannot win where the image is not 0 (``-e``).
    return_posteriors : bool, default False
        Also return the posterior of each label but 0.
    return_weights : bool, default False
        Also return each atlas's voting weight.
    cancel : CancelToken, optional
        Stops the fusion between blocks of voxels.
    mode : {"cpu", "hybrid", "gpu"}, default "cpu"
        ``"gpu"`` runs the search, the weights (a ``float32`` solve, with a ``float64`` CPU solve
        where it is not reliable) and the votes and intensities on the GPU; results differ from
        ``"cpu"`` by ``float32`` rounding (see the guide). ``"hybrid"`` runs the patch search on the
        GPU in ``float32`` and the rest on the CPU. The
        search then picks the same patches as on the CPU except where two candidates score
        within ``float32`` rounding of each other (see the guide), so a few labels can differ.
    adapter : str, optional
        With ``mode="hybrid"`` or ``"gpu"``: use the GPU whose name contains this text (overrides
        ``FASTWARP_GPU_ADAPTER``). Refused with ``mode="cpu"``.

    Returns
    -------
    dict
        ``"labels"`` (the fused labels, ``uint32``, or ``None`` without ``labels``),
        ``"intensity"`` (one fused image per atlas modality), ``"label_set"`` (the labels found
        inside the mask), and with the flags ``"posteriors"`` (``{label: image}``) and
        ``"weights"`` (one image per atlas). Images are ``ANTsImage`` objects like the
        (first) target when it is one, otherwise arrays of its shape.

    Raises
    ------
    ValueError
        An invalid argument, or images of different sizes.
    RegistrationError
        The fusion failed.
    RegistrationCancelled
        ``cancel`` was set.
    GpuUnavailableError
        ``mode="hybrid"`` or ``"gpu"`` and no usable GPU.
    """
    if mode not in ("cpu", "hybrid", "gpu"):
        raise ValueError("mode must be 'cpu', 'hybrid' or 'gpu'")
    if adapter is not None and mode == "cpu":
        raise ValueError("adapter applies to mode='hybrid' or 'gpu' only")
    targets = _modalities(target)
    atlas_sets = [_modalities(a) for a in atlases]
    if len(atlas_sets) < 2:
        raise ValueError("joint_label_fusion needs at least 2 atlases")
    if labels is not None and len(labels) != len(atlas_sets):
        raise ValueError(f"{len(labels)} label images for {len(atlas_sets)} atlases")
    if str(metric).upper() not in ("PC", "MSQ"):
        raise ValueError("metric must be 'PC' or 'MSQ'")
    for name, value in (("alpha", alpha), ("beta", beta)):
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite number")
    images: list[tuple[str, tuple]] = []

    def name(key: str, img: Any, exact: bool = False) -> str:
        n = f"<{key}>.nii"
        images.append((n, _exact_args(img) if exact else _image_args(img)))
        return n

    def bracket(names: list[str]) -> str:
        return names[0] if len(names) == 1 else "[" + ",".join(names) + "]"

    argv = ["-d", "3", "-t", bracket([name(f"target_{i}", t) for i, t in enumerate(targets)])]
    for i in reversed(range(len(atlas_sets))):
        modalities = [name(f"atlas_{i}_{j}", a) for j, a in enumerate(atlas_sets[i])]
        argv += ["-g", f"[{','.join(modalities)}]"]
        if labels is not None:
            argv += ["-l", name(f"labels_{i}", labels[i], exact=True)]
    radius_given = isinstance(search_radius, (int, np.integer)) or (
        isinstance(search_radius, (list, tuple))
        and all(isinstance(v, (int, np.integer)) for v in search_radius)
    )
    if radius_given:
        search = _radius(search_radius, "search_radius")
    else:
        search = name("search_radius", search_radius, exact=True)
    argv += ["-a", repr(float(alpha)), "-b", repr(float(beta))]
    argv += ["-c", str(int(bool(nonnegative))), "-p", _radius(patch_radius, "patch_radius")]
    argv += ["-m", str(metric).upper(), "-s", search]
    if mask is not None:
        argv += ["-x", name("mask", mask, exact=True)]
    for label, excluded in (exclusions or {}).items():
        argv += ["-e", f"{int(label)}[{name(f'exclusion_{int(label)}', excluded, exact=True)}]"]
    outputs = [_JLF_LABELS, _JLF_INTENSITY]
    if return_posteriors or return_weights:
        outputs.append(_JLF_POSTERIOR if return_posteriors else "")
    if return_weights:
        outputs.append(_JLF_WEIGHTS)
    argv += ["-o", "[" + ",".join(outputs) + "]"]
    keep = [o for o in outputs if o]
    out = _ants_joint_fusion(
        argv, images=images, keep=keep, cancel=cancel, mode=mode, adapter=adapter
    )
    _warn_skipped(out)
    kept = out["kept"]
    reference = targets[0]

    def image(key: str, dtype: Any = np.float32) -> Any:
        data, size, *_ = kept[key]
        arr = np.asarray(data).reshape(tuple(size), order="F").astype(dtype, copy=False)
        if hasattr(reference, "new_image_like"):
            return reference.new_image_like(arr)
        return arr

    label_set = [int(v) for v in out["label_set"]]
    result: dict[str, Any] = {
        "labels": image(_JLF_LABELS, np.uint32) if _JLF_LABELS in kept else None,
        "intensity": [
            image(_JLF_INTENSITY.replace("%d", str(m + 1))) for m in range(len(atlas_sets[0]))
        ],
        "label_set": label_set,
    }
    if return_posteriors:
        result["posteriors"] = {
            v: image(_JLF_POSTERIOR.replace("%d", str(v))) for v in label_set if v != 0
        }
    if return_weights:
        result["weights"] = [
            image(_JLF_WEIGHTS.replace("%d", str(i + 1))) for i in range(len(atlas_sets))
        ]
    return result


def _first(img: Any) -> Any:
    return img[0] if isinstance(img, list) else img


def _warp_file(image: Any, reference: tuple, composite: str, path: str, labels: bool) -> None:
    argv = ["-d", "3", "-i", "<moving>.nii", "-r", "<fixed>.nii", "-o", path, "-t", composite]
    argv += ["-n", "NearestNeighbor" if labels else "Linear", "-u", "int" if labels else "float"]
    args = _exact_args(image) if labels else _image_args(image)
    _ants_apply_transforms(
        argv, images=[("<moving>.nii", args)], grids=[("<fixed>.nii", reference)], keep=[]
    )


def _settled_engine(
    engine: str | None, adapter: str | None, recipe: Any
) -> tuple[str | None, str | None]:
    """``(engine, adapter)`` settled once for a batch of registrations: ``"auto"`` (given or from
    ``FASTWARP_ENGINE``) becomes ``"gpu"``, or ``"cpu"`` without an adapter and with one warning
    when there is no usable GPU for ``recipe``."""
    name, why = _settle_engine(engine, adapter, _recipe_arg(recipe), 1)
    if why is None:
        return name, adapter if name == "gpu" else None
    warnings.warn(why, UserWarning, stacklevel=3)
    return name, None


_ATLASES_AT_ONCE = 4
_STOP_TIMEOUT_S = 30.0


def _atlases_at_once(
    target: Any,
    atlases: Sequence[Any],
    iso_mm: float,
    adapter: str | None,
    recipe: Any,
    engine: str | None,
) -> int:
    if len(atlases) < 2:
        return 1
    grids = [iso_grid_dims(_first(a), iso_mm) for a in atlases]
    moving = max(grids, key=lambda d: d[0] * d[1] * d[2])

    def voxels(img: Any) -> int:
        return math.prod(img.shape if not isinstance(img, tuple) else np.shape(img[0]))

    native = voxels(target) + max(voxels(_first(a)) for a in atlases)
    n = _registrations_at_once(
        iso_grid_dims(target, iso_mm),
        1,
        min(len(atlases), _ATLASES_AT_ONCE),
        adapter,
        moving,
        _recipe_arg(recipe),
        native,
        engine=engine,
    )
    return max(n, 1)


def _first_error(futures: Sequence[Any]) -> BaseException:
    errors = [
        (i, f.exception())
        for i, f in enumerate(futures, 1)
        if f.done() and not f.cancelled() and f.exception() is not None
    ]
    real = [(i, e) for i, e in errors if not isinstance(e, RegistrationCancelled)]
    first = (real or errors)[0][1]
    for i, e in real:
        if e is not first:
            first.add_note(f"atlas {i} also failed: {type(e).__name__}: {e}")
    return first


def register_atlases(
    target: Any,
    atlases: Sequence[Any],
    labels: Sequence[Any] | None,
    out_dir: str | PathLike[str],
    *,
    recipe: Mapping[str, Any] | None = None,
    iso_mm: float = 1.0,
    adapter: str | None = None,
    cancel: CancelToken | None = None,
    engine: str | None = None,
) -> dict[str, list[Path]]:
    """Register atlases to a target and warp their images and labels onto it, for
    :func:`joint_label_fusion`.

    Each atlas is registered to ``target`` with :func:`register_syn` (the default recipe unless
    ``recipe`` is given) on the GPU, or on the CPU engine with ``engine=``; its images are then
    resampled onto the target's grid with linear interpolation and its label image with nearest
    neighbour, as :func:`apply_transforms` does. Up to four atlases are registered and resampled at
    the same time, as many as fit the GPU's memory and the computer's free memory (one at a time
    on an integrated GPU, or when the GPU reports no memory size); the files are the same as when
    they run one after the other. The first failure, a cancelled ``cancel`` or an interrupt stops
    the atlases still running; the files of the atlases that had finished remain in ``out_dir``.
    Atlas ``i`` (from 1) writes ``atlasNN_Composite.h5`` (and the other files of
    :func:`register_syn`), ``atlasNN_Warped.nii.gz`` (one file per modality after the first:
    ``atlasNN_Warped2.nii.gz``, ...) and ``atlasNN_WarpedLabels.nii.gz`` in ``out_dir``.

    Parameters
    ----------
    target : ANTsImage or tuple
        The fixed image.
    atlases : list
        The atlas images; an atlas may be a list of modalities, the first of which is registered.
    labels : list or None
        One label image per atlas (whole numbers up to 2**24: the resampling returns ``float32``
        voxels, exact only up to 2**24), or ``None``.
    out_dir : str or os.PathLike
        The folder of the files; created when missing.
    recipe, iso_mm, adapter, cancel, engine
        As for :func:`register_syn`. On the CPU engine the atlases are registered one at a time,
        since each registration already uses every core.

    Returns
    -------
    dict
        ``"atlases"`` (the warped image files, one list per atlas), ``"labels"`` (the warped label
        files, empty without ``labels``) and ``"transforms"`` (each atlas's ``Composite.h5``).

    Raises
    ------
    ValueError
        ``labels`` does not hold one image per atlas, or a label is not a whole number from 0 to
        2**24.
    GpuUnavailableError
        No usable GPU for the registrations.
    """
    if labels is not None and len(labels) != len(atlases):
        raise ValueError(f"{len(labels)} label images for {len(atlases)} atlases")
    for lab in labels or ():
        arr = np.asarray(lab[0] if isinstance(lab, tuple) else lab.numpy())
        if arr.size and (arr.min() < 0 or arr.max() > 2**24 or np.any(arr != np.round(arr))):
            raise ValueError("label values must be whole numbers from 0 to 2**24")
    engine, adapter = _settled_engine(engine, adapter, recipe)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if isinstance(target, tuple):
        arr, spacing, origin, direction = target
        reference = _grid_args((np.asarray(arr).shape, spacing, origin, direction))
    else:
        reference = _grid_args(target)

    stop = CancelToken()
    if cancel is not None and cancel.cancelled:
        stop.cancel()

    def one(i: int, atlas: Any) -> tuple[list[Path], Path | None, Path]:
        prefix = out / f"atlas{i:02d}_"
        register_syn(
            target,
            _first(atlas),
            prefix,
            iso_mm=iso_mm,
            adapter=adapter,
            cancel=stop,
            recipe=recipe,
            engine=engine,
        )
        composite = f"{prefix}Composite.h5"

        def go_on() -> None:
            if stop.cancelled:
                raise RegistrationCancelled(f"register_atlases: atlas {i} cancelled")

        files = []
        for m, image in enumerate(_modalities(atlas)):
            go_on()
            path = Path(f"{prefix}Warped{'' if m == 0 else m + 1}.nii.gz")
            _warp_file(image, reference, composite, str(path), labels=False)
            files.append(path)
        label_path = None
        if labels is not None:
            go_on()
            label_path = Path(f"{prefix}WarpedLabels.nii.gz")
            _warp_file(labels[i - 1], reference, composite, str(label_path), labels=True)
        return files, label_path, Path(composite)

    workers = _atlases_at_once(target, atlases, iso_mm, adapter, recipe, engine)
    pool = ThreadPoolExecutor(max_workers=workers)
    futures = [pool.submit(one, i, atlas) for i, atlas in enumerate(atlases, 1)]
    failed = False
    try:
        pending = set(futures)
        while pending and not failed:
            finished, pending = wait(pending, timeout=0.05, return_when=FIRST_EXCEPTION)
            if cancel is not None and cancel.cancelled:
                stop.cancel()
            failed = any(f.exception() is not None for f in finished)
    except BaseException:
        stop.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        wait(futures, timeout=_STOP_TIMEOUT_S)
        raise
    if failed:
        stop.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        wait(futures, timeout=_STOP_TIMEOUT_S)
        raise _first_error(futures)
    pool.shutdown()
    done = [f.result() for f in futures]
    result: dict[str, list[Any]] = {"atlases": [], "labels": [], "transforms": []}
    for files, label_path, composite in done:
        result["atlases"].append(files)
        if label_path is not None:
            result["labels"].append(label_path)
        result["transforms"].append(composite)
    return result

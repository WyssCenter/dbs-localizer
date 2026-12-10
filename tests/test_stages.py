# SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
# SPDX-License-Identifier: Apache-2.0

"""register_syn with a stage-list recipe, configurable winsorizing and the output layouts."""

from __future__ import annotations

import hashlib
from pathlib import Path

import fastwarp as g
import numpy as np
import pytest
from test_register import SHIFT_MM, SPACING, mask_of, needs_gpu, phantom

LINEAR = {"iterations": [60, 30, 10], "shrink_factors": [4, 2, 1], "smoothing_sigmas": [2, 1, 0]}
SYN = {"iterations": [20, 10], "shrink_factors": [2, 1], "smoothing_sigmas": [1, 0]}
IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)


def _digest(prefix: Path, names=("Composite.h5", "InverseComposite.h5", "0GenericAffine.mat")):
    h = hashlib.sha256()
    for s in names:
        h.update(Path(f"{prefix}{s}").read_bytes())
    return h.hexdigest()


def _names(info) -> list[str]:
    return [Path(f).name for f in info["files"]]


@needs_gpu
def test_the_stage_list_form_of_the_cohort_is_the_default_bit_for_bit(tmp_path, baseline):
    a, b, c = baseline[0], tmp_path / "staged_", tmp_path / "echo_"
    cohort = g.cohort_recipe(1)
    staged = {
        "initial": "com",
        "stages": [
            {"transform": "rigid", **cohort["rigid"]},
            {"transform": "affine", **cohort["affine"]},
            {"transform": "syn", **cohort["syn"]},
        ],
        "winsorize": (0.005, 0.995),
    }
    info = g.register_syn(phantom(), phantom(SHIFT_MM), b, iso_mm=SPACING, recipe=staged)
    assert _digest(a) == _digest(b)
    assert info["recipe"]["initial"] == "com"
    assert [s["transform"] for s in info["recipe"]["stages"]] == ["rigid", "affine", "syn"]
    assert info["recipe"]["winsorize"] == [0.005, 0.995]
    g.register_syn(phantom(), phantom(SHIFT_MM), c, iso_mm=SPACING, recipe=info["recipe"])
    assert _digest(a) == _digest(c)
    assert [s["transform"] for s in info["linear_stages"]] == ["rigid", "affine"]
    assert info["deformable"] and len(info["levels"]) == 4


@needs_gpu
def test_winsorize_none_is_the_plain_rescale_and_is_reported(tmp_path):
    a, b = tmp_path / "default_", tmp_path / "plain_"
    recipe = {"rigid": LINEAR, "affine": LINEAR, "syn": SYN}
    info_a = g.register_syn(phantom(), phantom(SHIFT_MM), a, iso_mm=SPACING, recipe=recipe)
    info_b = g.register_syn(
        phantom(), phantom(SHIFT_MM), b, iso_mm=SPACING, recipe={**recipe, "winsorize": None}
    )
    assert "winsorize" not in info_a["recipe"]
    assert info_b["recipe"]["winsorize"] is None
    assert _digest(a) != _digest(b)
    assert np.allclose(info_b["affine_parameters"][9:], SHIFT_MM, atol=0.5)


@needs_gpu
def test_a_linear_only_chain_writes_linear_composites_and_the_affine(tmp_path):
    ants = pytest.importorskip("ants")
    recipe = {
        "stages": [
            {"transform": "rigid", **LINEAR},
            {"transform": "affine", **LINEAR},
            {"transform": "rigid", **LINEAR},
        ]
    }
    out = tmp_path / "lin_"
    info = g.register_syn(
        phantom(), phantom(SHIFT_MM), out, iso_mm=SPACING, recipe=recipe, write_warped=True
    )
    assert _names(info) == [
        "lin_Composite.h5",
        "lin_InverseComposite.h5",
        "lin_0GenericAffine.mat",
        "lin__Warped.nii.gz",
    ]
    assert not info["deformable"] and info["levels"] == [] and info["syn_s"] == 0.0
    assert [s["transform"] for s in info["linear_stages"]] == ["rigid", "affine", "rigid"]
    assert all(len(s["iterations"]) == 3 for s in info["linear_stages"])
    assert np.allclose(info["affine_parameters"][9:], SHIFT_MM, atol=0.5)
    fixed = ants.from_numpy(phantom()[0].astype("float32"), spacing=(SPACING,) * 3)
    moving = ants.from_numpy(phantom(SHIFT_MM)[0].astype("float32"), spacing=(SPACING,) * 3)
    for tx in ("Composite.h5", "0GenericAffine.mat"):
        mine = g.apply_transforms(moving, fixed, f"{out}{tx}")
        theirs = ants.apply_transforms(fixed=fixed, moving=moving, transformlist=[f"{out}{tx}"])
        assert np.abs(mine.numpy() - theirs.numpy()).max() < 1e-3
    back = g.apply_transforms(fixed, moving, f"{out}InverseComposite.h5")
    inverted = g.apply_transforms(fixed, moving, f"{out}0GenericAffine.mat", invert=[True])
    assert np.abs(back.numpy() - inverted.numpy()).max() < 1e-4
    inverted = g.apply_transforms(fixed, moving, f"{out}Composite.h5", invert=np.array([True]))
    assert np.abs(back.numpy() - inverted.numpy()).max() < 1e-4
    split = g.register_syn(
        phantom(),
        phantom(SHIFT_MM),
        tmp_path / "s_",
        iso_mm=SPACING,
        recipe=recipe,
        outputs="split",
    )
    assert _names(split) == ["s_0GenericAffine.mat"]


@needs_gpu
def test_a_syn_only_chain_from_the_identity_writes_ants_split_files(tmp_path):
    ants = pytest.importorskip("ants")
    out = tmp_path / "syn_"
    info = g.register_syn(
        phantom(),
        phantom((1.0, -1.0, 0.5)),
        out,
        iso_mm=SPACING,
        recipe={"initial": "identity", "stages": [{"transform": "syn", **SYN}]},
        outputs="both",
    )
    assert _names(info) == [
        "syn_Composite.h5",
        "syn_InverseComposite.h5",
        "syn_0GenericAffine.mat",
        "syn_1Warp.nii.gz",
        "syn_1InverseWarp.nii.gz",
    ]
    assert info["linear_stages"] == [] and info["deformable"]
    assert tuple(info["affine_parameters"]) == IDENTITY
    assert tuple(info["initial_parameters"]) == IDENTITY
    fixed = ants.from_numpy(phantom()[0].astype("float32"), spacing=(SPACING,) * 3)
    moving = ants.from_numpy(phantom((1.0, -1.0, 0.5))[0].astype("float32"), spacing=(SPACING,) * 3)
    split = [f"{out}1Warp.nii.gz", f"{out}0GenericAffine.mat"]
    theirs = ants.apply_transforms(fixed=fixed, moving=moving, transformlist=split)
    mine = g.apply_transforms(moving, fixed, f"{out}Composite.h5")
    assert np.abs(mine.numpy() - theirs.numpy()).max() < 1e-3
    inverse = [f"{out}0GenericAffine.mat", f"{out}1InverseWarp.nii.gz"]
    theirs = ants.apply_transforms(
        fixed=moving, moving=fixed, transformlist=inverse, whichtoinvert=[True, False]
    )
    mine = g.apply_transforms(fixed, moving, f"{out}InverseComposite.h5")
    assert np.abs(mine.numpy() - theirs.numpy()).max() < 1e-3


@needs_gpu
def test_a_start_from_a_file_or_parameters_is_used_as_given(tmp_path):
    first = g.register_syn(
        phantom(),
        phantom(SHIFT_MM),
        tmp_path / "a_",
        iso_mm=SPACING,
        recipe={"stages": [{"transform": "rigid", **LINEAR}]},
        outputs="split",
    )
    mat = tmp_path / "a_0GenericAffine.mat"
    syn_only = [{"transform": "syn", **SYN}]
    for initial in (mat, {"path": str(mat)}):
        info = g.register_syn(
            phantom(),
            phantom(SHIFT_MM),
            tmp_path / "b_",
            iso_mm=SPACING,
            recipe={"initial": initial, "stages": syn_only},
        )
        assert info["initial_parameters"] == first["affine_parameters"]
        assert info["recipe"]["initial"] == {"path": str(mat), "invert": False}
    info = g.register_syn(
        phantom(),
        phantom(SHIFT_MM),
        tmp_path / "c_",
        iso_mm=SPACING,
        recipe={"initial": {"path": mat, "invert": True}, "stages": syn_only},
    )
    m = np.asarray(first["affine_parameters"][:9]).reshape(3, 3)
    t = np.asarray(first["affine_parameters"][9:])
    assert np.allclose(np.reshape(info["initial_parameters"][:9], (3, 3)), np.linalg.inv(m))
    assert np.allclose(info["initial_parameters"][9:], -np.linalg.inv(m) @ t)
    params = [first["affine_parameters"], first["affine_center"]]
    info = g.register_syn(
        phantom(),
        phantom(SHIFT_MM),
        tmp_path / "d_",
        iso_mm=SPACING,
        recipe={"initial": params, "stages": [{"transform": "affine", **LINEAR}]},
    )
    assert info["initial_parameters"] == first["affine_parameters"]
    assert info["recipe"]["initial"]["center"] == list(first["affine_center"])


@needs_gpu
def test_the_capacity_check_follows_the_chain(tmp_path, monkeypatch):
    monkeypatch.setenv("FASTWARP_GPU_MEMORY_BUDGET_MB", "16")
    linear = {"stages": [{"transform": "rigid", **LINEAR}, {"transform": "affine", **LINEAR}]}
    with pytest.raises(g.GpuCapacityError):
        g.register_syn(phantom(), phantom(SHIFT_MM), tmp_path / "x_", iso_mm=SPACING)
    assert not g.fits_gpu(phantom(), phantom(SHIFT_MM), iso_mm=SPACING)
    assert g.fits_gpu(phantom(), phantom(SHIFT_MM), iso_mm=SPACING, recipe=linear)
    info = g.register_syn(
        phantom(), phantom(SHIFT_MM), tmp_path / "y_", iso_mm=SPACING, recipe=linear
    )
    assert not info["deformable"]
    syn_only = {"initial": "identity", "stages": [{"transform": "syn", **SYN}]}
    assert not g.fits_gpu(phantom(), iso_mm=SPACING, recipe=syn_only)


@pytest.mark.parametrize(
    ("recipe", "match"),
    [
        ({"stages": []}, "is empty"),
        ({"stages": [{"transform": "syn"}, {"transform": "rigid"}]}, "linear stage after a SyN"),
        (
            {"stages": [{"transform": "affine", "moving_mask": "no"}]},
            r"\['moving_mask'\]: expected true or false",
        ),
        ({"histogram_matching": 1}, r"recipe\['histogram_matching'\]: expected true or false"),
        ({"stages": [{"transform": "syn", "fixed_mask": "yes"}]}, "expected true or false"),
        (
            {
                "stages": [
                    {"transform": "syn", **SYN},
                    {"transform": "syn", **SYN, "shrink_factors": [4, 2]},
                ]
            },
            "same shrink factor",
        ),
        ({"stages": [{"transform": "translation"}]}, "'rigid', 'affine' or 'syn'"),
        ({"stages": [{"transform": "rigid", "cc_radius": 2}]}, "unknown key 'cc_radius'"),
        ({"stages": [{"transform": "affine", "bins": 64}]}, r"\['stages'\]\[0\]\['bins'\]"),
        ({"stages": "rigid,syn"}, "must be a list"),
        ({"rigid": {}, "initial": "com"}, "cannot be combined"),
        ({"initial": "middle"}, "recipe\\['initial'\\]"),
        ({"initial": Path("no/such/start.mat")}, "start.mat"),
        ({"initial": ((1.0,) * 5, (0.0, 0.0, 0.0))}, "12 affine parameters"),
        ({"winsorize": (0.9, 0.1)}, "recipe\\['winsorize'\\]"),
        ({"winsorize": "0.005,0.995"}, "recipe\\['winsorize'\\]"),
    ],
)
def test_a_bad_stage_list_is_refused_before_any_work(tmp_path, monkeypatch, recipe, match):
    monkeypatch.setenv("FASTWARP_GPU_ADAPTER", "no such adapter")
    with pytest.raises(ValueError, match=match):
        g.register_syn(phantom(), phantom(), tmp_path / "x_", iso_mm=SPACING, recipe=recipe)
    assert not list(tmp_path.iterdir())


FINE_AFFINE = {
    "transform": "affine",
    "iterations": [250, 100, 0],
    "convergence_threshold": 1e-6,
    "convergence_window": 10,
    "shrink_factors": [4, 2, 1],
    "smoothing_sigmas": [2, 1, 1],
    "sigma_units": "vox",
}
FINE_AFFINE_RECIPE = {
    "initial": "com",
    "stages": [
        {"transform": "rigid", "fixed_mask": False},
        {"transform": "affine", "fixed_mask": False},
        FINE_AFFINE,
    ],
    "histogram_matching": True,
}


def test_the_fine_affine_schedule_of_the_recipes_guide_is_accepted(tmp_path, monkeypatch):
    monkeypatch.setenv("FASTWARP_GPU_ADAPTER", "no such adapter")
    with pytest.raises(g.GpuUnavailableError):
        g.register_syn(
            phantom(), phantom(), tmp_path / "x_", iso_mm=SPACING, recipe=FINE_AFFINE_RECIPE
        )
    assert not list(tmp_path.iterdir())


@needs_gpu
def test_the_fine_affine_schedule_is_reported_as_written(tmp_path):
    fixed = phantom()
    info = g.register_syn(
        fixed,
        phantom(SHIFT_MM),
        tmp_path / "x_",
        iso_mm=SPACING,
        recipe=FINE_AFFINE_RECIPE,
        fixed_mask=mask_of(fixed, 3.0),
    )
    stage = info["recipe"]["stages"][-1]
    assert stage["iterations"] == [250, 100, 0]
    assert stage["shrink_factors"] == [4, 2, 1]
    assert stage["smoothing_sigmas"] == [2, 1, 1]
    assert info["recipe"]["histogram_matching"] is True
    assert not info["deformable"]
    last = info["linear_stages"][-1]
    assert last["iterations"][-1] == 0
    assert last["metric"] is None
    np.testing.assert_allclose(info["affine_parameters"][9:], SHIFT_MM, atol=0.5)


def test_none_keeps_the_default_start_and_stages(tmp_path, monkeypatch):
    monkeypatch.setenv("FASTWARP_GPU_ADAPTER", "no such adapter")
    for recipe in ({"initial": None, "stages": None}, {"initial": None}, {"stages": None}):
        with pytest.raises(g.GpuUnavailableError):
            g.register_syn(phantom(), phantom(), tmp_path / "x_", iso_mm=SPACING, recipe=recipe)
    singular = {"initial": ((0.0,) * 9 + (0.0,) * 3, (0.0, 0.0, 0.0))}
    with pytest.raises(ValueError, match=r"initial transform in recipe\['initial'\] is singular"):
        g.register_syn(phantom(), phantom(), tmp_path / "x_", iso_mm=SPACING, recipe=singular)


def test_a_bad_output_layout_is_refused_before_any_work(tmp_path, monkeypatch):
    monkeypatch.setenv("FASTWARP_GPU_ADAPTER", "no such adapter")
    with pytest.raises(ValueError, match="'composite', 'split' or 'both'"):
        g.register_syn(phantom(), phantom(), tmp_path / "x_", iso_mm=SPACING, outputs="tar")
    assert g.OUTPUT_LAYOUTS == ("composite", "split", "both")


def test_two_channels_need_a_syn_stage(tmp_path, monkeypatch):
    monkeypatch.setenv("FASTWARP_GPU_ADAPTER", "no such adapter")
    with pytest.raises(ValueError, match="no SyN stage"):
        g.register_syn(
            [phantom(), phantom()],
            [phantom(), phantom()],
            tmp_path / "x_",
            iso_mm=SPACING,
            recipe={"stages": [{"transform": "rigid"}]},
        )


def _ball(centre_mm, radius_mm, inside=True):
    img = phantom()
    shape = img[0].shape
    idx = np.indices(shape).astype(float) * SPACING
    d = np.sqrt(sum((idx[a] - centre_mm[a]) ** 2 for a in range(3)))
    m = (d < radius_mm) if inside else (d >= radius_mm)
    return (m.astype(np.float64),) + tuple(img[1:])


TWO_SYN = {
    "initial": "identity",
    "stages": [
        {"transform": "affine", **LINEAR},
        {"transform": "syn", **SYN, "fixed_mask": False},
        {
            "transform": "syn",
            "iterations": [8],
            "shrink_factors": [1],
            "smoothing_sigmas": [0],
            "cc_radius": 2,
        },
    ],
}


@needs_gpu
def test_two_syn_stages_with_mask_switches_run_and_report_each_stage(tmp_path):
    fixed, moving = phantom(), phantom(SHIFT_MM)
    centre = [SPACING * (n - 1) / 2 for n in fixed[0].shape]
    refine = _ball(centre, 10.0)
    whole = g.register_syn(fixed, moving, tmp_path / "w_", iso_mm=SPACING, recipe=TWO_SYN)
    assert len(whole["syn_stages"]) == 2
    assert [len(s) for s in whole["syn_stages"]] == [2, 1]
    assert whole["levels"] == whole["syn_stages"][0] + whole["syn_stages"][1]
    assert [lvl[0] for lvl in whole["levels"]] == [0, 1, 0]
    assert whole["syn_stages"][1][0][2] == 8
    stages = whole["recipe"]["stages"]
    assert [s["transform"] for s in stages] == ["affine", "syn", "syn"]
    assert [s["fixed_mask"] for s in stages] == [True, False, True]
    assert [s["moving_mask"] for s in stages] == [True, True, True]
    names = [Path(f).name for f in whole["files"]]
    assert names == ["w_Composite.h5", "w_InverseComposite.h5", "w_0GenericAffine.mat"]
    refined = g.register_syn(
        fixed, moving, tmp_path / "r_", iso_mm=SPACING, recipe=TWO_SYN, fixed_mask=refine
    )
    assert refined["affine_parameters"] != whole["affine_parameters"]
    assert _digest(tmp_path / "r_") != _digest(tmp_path / "w_")
    linear_off = {
        **TWO_SYN,
        "stages": [{**TWO_SYN["stages"][0], "fixed_mask": False}, *TWO_SYN["stages"][1:]],
    }
    last_only = g.register_syn(
        fixed, moving, tmp_path / "l_", iso_mm=SPACING, recipe=linear_off, fixed_mask=refine
    )
    assert last_only["affine_parameters"] == whole["affine_parameters"]
    assert _digest(tmp_path / "l_") != _digest(tmp_path / "w_")
    g.register_syn(
        fixed,
        moving,
        tmp_path / "a_",
        iso_mm=SPACING,
        recipe=last_only["recipe"],
        fixed_mask=refine,
    )
    assert _digest(tmp_path / "a_") == _digest(tmp_path / "l_")
    assert g.fits_gpu(fixed, moving, iso_mm=SPACING, recipe=TWO_SYN, fixed_mask=refine)


def test_a_mask_no_stage_uses_is_refused_before_any_work(tmp_path, monkeypatch):
    monkeypatch.setenv("FASTWARP_GPU_ADAPTER", "no such adapter")
    off = {"stages": [{"transform": "syn", **SYN, "fixed_mask": False, "moving_mask": False}]}
    for kw, match in (
        ({"fixed_mask": phantom()}, "every stage of the recipe switches it off"),
        ({"moving_mask": phantom()}, "every stage of the recipe switches it off"),
    ):
        with pytest.raises(ValueError, match=match):
            g.register_syn(phantom(), phantom(), tmp_path / "x_", iso_mm=SPACING, recipe=off, **kw)
        with pytest.raises(ValueError, match=match):
            g.fits_gpu(phantom(), iso_mm=SPACING, recipe=off, **kw)
    assert not list(tmp_path.iterdir())


@needs_gpu
def test_a_linear_check_mask_keeps_the_plain_result_where_both_runs_agree(tmp_path):
    fixed, moving = phantom(), phantom(SHIFT_MM)
    centre = [SPACING * (n - 1) / 2 for n in fixed[0].shape]
    brain = _ball(centre, 30.0)
    recipe = {
        "initial": "com",
        "stages": [
            {"transform": "rigid", **LINEAR},
            {"transform": "affine", **LINEAR},
            {"transform": "syn", **SYN},
        ],
    }

    def reg(name, **kw):
        return g.register_syn(fixed, moving, tmp_path / name, iso_mm=SPACING, recipe=recipe, **kw)

    plain = reg("p_")
    assert plain["linear_check"] is None
    checked = reg("c_", linear_check_mask=brain)
    check = checked["linear_check"]
    assert set(check) == {"distance_mm", "used_mask"}
    assert 0.0 < check["distance_mm"] < 10.0
    assert check["used_mask"] is False
    assert _digest(tmp_path / "c_") == _digest(tmp_path / "p_")
    assert checked["affine_parameters"] == plain["affine_parameters"]


def test_a_linear_check_mask_no_stage_uses_is_refused_before_any_work(tmp_path, monkeypatch):
    monkeypatch.setenv("FASTWARP_GPU_ADAPTER", "no such adapter")
    syn_only = {"stages": [{"transform": "syn", **SYN}]}
    linear_off = {
        "stages": [{"transform": "rigid", "fixed_mask": False}, {"transform": "syn", **SYN}]
    }
    empty = (np.zeros(phantom()[0].shape), *phantom()[1:])
    for recipe, mask, match in (
        (syn_only, phantom(), "needs a rigid or affine stage"),
        (linear_off, phantom(), "every linear stage of the recipe switches"),
        (None, empty, "linear-check mask has no voxel inside"),
    ):
        with pytest.raises(ValueError, match=match):
            g.register_syn(
                phantom(),
                phantom(),
                tmp_path / "x_",
                iso_mm=SPACING,
                recipe=recipe,
                linear_check_mask=mask,
            )
    assert not list(tmp_path.iterdir())

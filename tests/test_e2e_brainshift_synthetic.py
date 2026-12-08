# SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
# SPDX-License-Identifier: GPL-3.0-only

"""
End-to-end brain-shift correction (specs/18) on the synthetic head: preprocess, coreg and
normalize, then ``--stages brainshift,reconstruct`` with stand-in subcortical masks in a
fake Lead-DBS folder, and once more with the program's own masks (no Lead-DBS folder). The
synthetic CT has no brain shift, so the correction must stay close to the identity. Runs the
Rust ``dbsloc`` binary (``DBSLOC_BIN``); skips without ANTs or the binary.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from dbsloc_bin import dbsloc_or_skip
from scipy.io import savemat
from synthetic_head import EL_MODEL, _world, write_synthetic_dataset

from dbsloc.bundled_bin import which_ants_binary

_NEEDS = ("antsRegistration", "antsApplyTransforms", "N4BiasFieldCorrection")
_SPACE = "MNI152NLin2009bAsym"
_MAX_SHIFT_MM = 1.0
_MASK_GUARD_MM = 3.0
_SPAN_MM = 9.0

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        any(which_ants_binary(b) is None for b in _NEEDS),
        reason="ANTs binaries not bundled or on PATH",
    ),
]


def _masks(tpl: Path, lead: Path) -> None:
    img = nib.load(str(tpl))
    w = _world(img.shape, img.affine)
    out = lead / "templates" / "space" / _SPACE / "subcortical"
    out.mkdir(parents=True, exist_ok=True)
    for name, c, ax in [
        ("secondstepmask", (0.0, -15.0, -5.0), (35.0, 40.0, 30.0)),
        ("thirdstepmask", (0.0, -12.0, -5.0), (22.0, 16.0, 12.0)),
    ]:
        q = (w - np.asarray(c)) / np.asarray(ax)
        mask = ((q * q).sum(axis=-1) <= 1.0).astype(np.uint8)
        nib.Nifti1Image(mask, img.affine).to_filename(str(out / f"{name}.nii"))


def _run(root: Path, tpl: Path, stages: str, *extra: str) -> dict:
    env = dict(os.environ)
    env["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
    env["DBSLOC_OPEN_SCENE3D"] = "0"
    env["DBSLOC_NO_BRIDGE"] = "1"
    for k in ("DBSLOC_TEMPLATE_T1", "DBSLOC_LEADDBS_ATLASES_DIR", "DBSLOC_REG_BACKEND"):
        env.pop(k, None)
    cmd = [
        dbsloc_or_skip(),
        "run",
        str(root),
        "01",
        "--stages",
        stages,
        "--template",
        str(tpl),
        "--el-model",
        EL_MODEL,
        "--recon-method",
        "trac_core_native",
        "--norm-isotropic-mm",
        "full",
        "--no-checkreg",
        "--headless",
        "--no-index",
        *extra,
    ]
    p = subprocess.run(
        cmd, capture_output=True, text=True, env=env, timeout=1200, check=False
    )
    assert p.stdout.lstrip().startswith("{"), p.stdout + p.stderr
    return json.loads(p.stdout)


def _phantom_lead_shift(head, matrix: np.ndarray) -> dict[str, float]:
    out = {}
    for key, c0 in head.lead_heads_canonical().items():
        u_a = head.lead_dirs_canonical()[key] @ head.anchor_r.T
        h_a = head.canonical_to_anchor(c0)
        pts = np.array([h_a + t * u_a for t in np.linspace(0.0, _SPAN_MM, 7)])
        moved = pts @ matrix[:3, :3].T + matrix[:3, 3]
        out[key] = float(np.linalg.norm(moved - pts, axis=1).max())
    return out


def _check_shift(record_metric, prefix: str, rec: dict, head) -> None:
    m = np.asarray(rec["matrix_native_to_scrf_4x4"], dtype=np.float64)
    record_metric(f"{prefix}_mask_shift_max_mm", rec["shift_mm"]["max"])
    record_metric(f"{prefix}_mask_shift_mean_mm", rec["shift_mm"]["mean"])
    lead = _phantom_lead_shift(head, m)
    for key, value in lead.items():
        record_metric(f"{prefix}_lead_shift_max_mm_{key}", value)
    assert rec["shift_mm"]["max"] < _MASK_GUARD_MM, rec["shift_mm"]
    for key, value in lead.items():
        assert value < _MAX_SHIFT_MM, (key, lead)


def _results(out: dict) -> dict[str, str]:
    return {r["stage"]: r["result"] for r in out["results"]}


def test_brainshift_correction_on_the_synthetic_head(
    tmp_path: Path, record_metric
) -> None:
    tpl, head = write_synthetic_dataset(tmp_path)
    (tpl.parent / "template.json").write_text(
        json.dumps({"space": _SPACE}), encoding="utf-8"
    )
    lead = tmp_path / "leaddbs"
    _masks(tpl, lead)

    prepared = _results(_run(tmp_path, tpl, "preprocess,coreg,normalize"))
    for st in ("preprocess", "coreg", "normalize"):
        assert prepared.get(st, "").startswith("ok:"), (st, prepared)

    out = _run(
        tmp_path,
        tpl,
        "brainshift,reconstruct",
        "--leaddbs-atlases-dir",
        str(lead),
    )
    results = _results(out)
    assert results["brainshift"].startswith("ok:brainshift:coarse:"), results
    assert results["reconstruct"].startswith("ok:"), results

    sub = tmp_path / "derivatives" / "leaddbs" / "sub-01"
    bs = sub / "brainshift"
    xf = bs / "transformations"
    names = {
        d: xf / f"sub-01_from-anchorNative_to-anchorNativeBSC_desc-{d}.mat"
        for d in ("instore", "converted", "scrf")
    }
    for p in names.values():
        assert p.is_file(), p
    assert names["converted"].read_bytes() == names["scrf"].read_bytes()
    assert b"AffineTransform_float_3_3" in names["instore"].read_bytes()

    anat = bs / "anat"
    for pattern in (
        "*_space-anchorNative_rec-brainshift_desc-preproc_T1w.nii.gz",
        "*_space-anchorNative_rec-tonemapped_desc-preproc_CT.nii.gz",
        "*_space-anchorNative_rec-tonemappedbrainshift_desc-preproc_CT.nii.gz",
        "sub-01_space-anchorNative_desc-secondstepmask.nii.gz",
    ):
        hits = list(anat.glob(pattern))
        assert len(hits) == 1, (pattern, sorted(p.name for p in anat.iterdir()))
        data = np.asarray(nib.load(str(hits[0])).dataobj, dtype=np.float64)
        assert np.isfinite(data).all(), hits[0]
        assert data.any(), hits[0]
    assert next(sub.glob("coregistration/anat/*_rec-brainshift_desc-preproc_CT.nii.gz"))
    assert next(
        sub.glob(
            f"normalization/anat/*_space-{_SPACE}_rec-brainshift_desc-preproc_CT.nii.gz"
        )
    )
    assert not list(anat.glob(".partial-*"))
    assert not list(bs.glob(".partial-work-*"))

    rec = json.loads(
        (bs / "log" / "sub-01_desc-brainshiftmethod.json").read_text(encoding="utf-8")
    )
    assert rec["method"] == "Coarse mask (Schönecker 2008)"
    assert rec["mask"] == "coarse"
    assert rec["mask_source"] == "leaddbs"
    assert rec["postop_modality"] == "CT"
    assert rec["template_space"] == _SPACE
    assert rec["approval"] == 0
    assert rec["applied_mask"] == "coarse"
    record_metric("brainshift_ct_zero_fraction", rec["ct_check"]["zero_fraction"])
    for key in (
        "box",
        "schedule",
        "reg_backend",
        "shift_mm",
        "matrix_native_to_scrf_4x4",
    ):
        assert key in rec, key
    m = np.asarray(rec["matrix_native_to_scrf_4x4"], dtype=np.float64)
    assert m.shape == (4, 4)
    assert np.allclose(m[3], [0, 0, 0, 1])
    assert np.isfinite(m).all()
    _check_shift(record_metric, "brainshift", rec, head)

    reco = json.loads(
        (sub / "reconstruction" / "sub-01_desc-reconstruction.json").read_text(
            encoding="utf-8"
        )
    )
    keys = list(reco)
    assert keys.index("scrf") == keys.index("native") + 1, keys
    assert reco["meta"]["brainshift"]["active"] is True
    assert reco["meta"]["brainshift"]["mask"] == "coarse"
    assert reco["meta"]["brainshift"]["applied_mask"] == "coarse"
    for side, native in reco["native"].items():
        a = np.asarray(native["coords_mm"], dtype=np.float64)
        b = np.asarray(reco["scrf"][side]["coords_mm"], dtype=np.float64)
        assert a.shape == b.shape
        contact_shift = np.linalg.norm(a - b, axis=1).max()
        record_metric(f"brainshift_contact_shift_max_mm_{side}", contact_shift)
        assert contact_shift < _MAX_SHIFT_MM
        assert np.isfinite(np.asarray(reco["mni"][side]["coords_mm"])).all()

    methods = (sub / "log" / "sub-01_desc-methods.txt").read_text(encoding="utf-8")
    assert "Schönecker" in methods

    reco_path = sub / "reconstruction" / "sub-01_desc-reconstruction.json"
    first_mni = {s: np.asarray(v["coords_mm"]) for s, v in reco["mni"].items()}
    shift = np.eye(4)
    shift[0, 3] = 2.0
    savemat(str(names["scrf"]), {"mat": shift})
    again = _results(_run(tmp_path, tpl, "reconstruct"))
    assert again["reconstruct"].startswith("ok:"), again
    moved = json.loads(reco_path.read_text(encoding="utf-8"))
    assert moved["meta"]["brainshift"]["active"] is True
    for side, native in moved["native"].items():
        a = np.asarray(native["coords_mm"], dtype=np.float64)
        b = np.asarray(moved["scrf"][side]["coords_mm"], dtype=np.float64)
        assert np.allclose(b - a, [2.0, 0.0, 0.0], atol=1e-3), (side, b - a)
        d = np.linalg.norm(
            np.asarray(moved["mni"][side]["coords_mm"]) - first_mni[side], axis=1
        )
        record_metric(f"brainshift_moved_mni_mean_mm_{side}", d.mean())
        assert 1.2 < d.mean() < 3.0, (side, d)

    names["scrf"].unlink()
    off = _results(_run(tmp_path, tpl, "reconstruct"))
    assert off["reconstruct"].startswith("ok:"), off
    plain = json.loads(reco_path.read_text(encoding="utf-8"))
    assert "scrf" not in plain
    assert plain["meta"]["brainshift"]["active"] is False
    for side, mni in plain["mni"].items():
        d = np.linalg.norm(np.asarray(mni["coords_mm"]) - first_mni[side], axis=1)
        record_metric(f"brainshift_plain_mni_max_mm_{side}", d.max())
        assert d.max() < _MAX_SHIFT_MM + 0.5, (side, d)

    coarse_box = anat / "sub-01_space-anchorNative_desc-secondstepmask.nii.gz"
    stand_in = coarse_box.read_bytes()
    own = _results(_run(tmp_path, tpl, "brainshift", "--overwrite-approved"))
    assert own["brainshift"].startswith("ok:brainshift:coarse:"), own
    rec = json.loads(
        (bs / "log" / "sub-01_desc-brainshiftmethod.json").read_text(encoding="utf-8")
    )
    assert rec["mask_source"] == "dbsloc"
    record_metric("brainshift_own_ct_zero_fraction", rec["ct_check"]["zero_fraction"])
    assert len(rec["mask_sha256"]) == len(rec["mask_files"]) == 1
    own_mask = Path(rec["mask_files"][0])
    assert rec["mask_sha256"][0] == hashlib.sha256(own_mask.read_bytes()).hexdigest()
    _check_shift(record_metric, "brainshift_own", rec, head)
    assert coarse_box.read_bytes() != stand_in

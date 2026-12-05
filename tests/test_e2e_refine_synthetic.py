# SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
# SPDX-License-Identifier: GPL-3.0-only

"""
End-to-end Refine normalization (specs/19) on the synthetic head: preprocess, coreg and
normalize, then a saved refinement record applied with ``dbsloc norm refine`` and taken back
with ``--revert``. Runs the Rust ``dbsloc`` binary (``DBSLOC_BIN``); skips without ANTs or
the binary.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from dbsloc_bin import dbsloc_or_skip
from synthetic_head import EL_MODEL, write_synthetic_dataset

from dbsloc.bundled_bin import which_ants_binary

_NEEDS = ("antsRegistration", "antsApplyTransforms", "N4BiasFieldCorrection")
_SPACE = "MNI152NLin2009bAsym"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        any(which_ants_binary(b) is None for b in _NEEDS),
        reason="ANTs binaries not bundled or on PATH",
    ),
]


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "4")
    env["DBSLOC_OPEN_SCENE3D"] = "0"
    env["DBSLOC_NO_BRIDGE"] = "1"
    for k in ("DBSLOC_TEMPLATE_T1", "DBSLOC_LEADDBS_ATLASES_DIR", "DBSLOC_REG_BACKEND"):
        env.pop(k, None)
    return env


def _call(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [dbsloc_or_skip(), *args],
        capture_output=True,
        text=True,
        env=_env(),
        timeout=1200,
        check=False,
    )


def _normalize(root: Path, tpl: Path) -> dict[str, str]:
    p = _call(
        "run",
        str(root),
        "01",
        "--stages",
        "preprocess,coreg,normalize",
        "--template",
        str(tpl),
        "--el-model",
        EL_MODEL,
        "--norm-isotropic-mm",
        "full",
        "--no-checkreg",
        "--headless",
        "--no-index",
    )
    assert p.stdout.lstrip().startswith("{"), p.stdout + p.stderr
    return {r["stage"]: r["result"] for r in json.loads(p.stdout)["results"]}


def _refine(root: Path, *extra: str) -> dict:
    p = _call("norm", "refine", str(root), "01", *extra)
    assert p.returncode == 0, p.stdout + p.stderr
    return json.loads(p.stdout)


def test_refine_normalization_apply_and_revert(tmp_path: Path) -> None:
    tpl, _head = write_synthetic_dataset(tmp_path)
    (tpl.parent / "template.json").write_text(
        json.dumps({"space": _SPACE}), encoding="utf-8"
    )
    prepared = _normalize(tmp_path, tpl)
    for st in ("preprocess", "coreg", "normalize"):
        assert prepared.get(st, "").startswith("ok:"), (st, prepared)

    sub = tmp_path / "derivatives" / "leaddbs" / "sub-01"
    xf = sub / "normalization" / "transformations"
    plain = sorted(p for p in xf.glob("*.h5") if "desc-automatic" not in p.name)
    assert len(plain) == 2, sorted(p.name for p in xf.iterdir())
    original = {p.name: p.read_bytes() for p in plain}

    img = nib.load(str(tpl))
    centre = img.affine @ np.append((np.asarray(img.shape[:3]) - 1) / 2.0, 1.0)
    t = centre[:3]
    s = t + np.array([2.0, 0.0, 0.0])
    record = sub / "warpdrive" / "sub-01_desc-refinement.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(
        json.dumps(
            {
                "version": 1,
                "frame": "template",
                "corrections": [
                    {
                        "name": "shift",
                        "kind": "point",
                        "radius_mm": 20.0,
                        "source": [s.tolist()],
                        "target": [t.tolist()],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    applied = _refine(tmp_path)
    assert applied["state"] == "applied", applied
    assert applied["landmarks"] == 1, applied
    autos = sorted(xf.glob("*desc-automatic*.h5"))
    assert len(autos) == 2, sorted(p.name for p in xf.iterdir())
    for a in autos:
        twin = a.name.replace("_desc-automatic", "")
        assert a.read_bytes() == original[twin], a.name
        assert (xf / twin).read_bytes() != original[twin], twin
    assert not list(xf.glob(".partial-*"))

    saved = json.loads(record.read_text(encoding="utf-8"))
    assert saved["state"] == "applied"
    assert saved["space"] == _SPACE
    assert saved["applied"]["solver"]["landmarks"] == 1
    assert saved["applied"]["jacobian"]["folded_voxels"] == 0
    assert saved["applied"]["inverse_residual_mm"]["max"] < 0.5

    lock = json.loads((sub / "locks" / "refine.json").read_text(encoding="utf-8"))
    assert lock["approval"] is False
    log = json.loads(
        (sub / "normalization" / "log" / "sub-01_desc-normmethod.json").read_text(
            encoding="utf-8"
        )
    )
    assert log["refinement"]["state"] == "applied", log["refinement"]
    ct = next(sub.glob(f"normalization/anat/*_space-{_SPACE}_desc-preproc_CT.nii.gz"))
    assert np.isfinite(np.asarray(nib.load(str(ct)).dataobj, dtype=np.float64)).all()
    methods = (sub / "log" / "sub-01_desc-methods.txt").read_text(encoding="utf-8")
    assert "Oxenford" in methods

    reverted = _refine(tmp_path, "--revert")
    assert reverted["state"] == "reverted", reverted
    assert not list(xf.glob("*desc-automatic*.h5"))
    for name, data in original.items():
        assert (xf / name).read_bytes() == data, name
    back = json.loads(record.read_text(encoding="utf-8"))
    assert back["state"] == "reverted"
    assert back["applied"] is None
    assert len(back["corrections"]) == 1

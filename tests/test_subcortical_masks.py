# SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
# SPDX-License-Identifier: GPL-3.0-only

"""The shipped subcortical masks (specs/18 §3.3a) hold what scripts/build_subcortical_masks.py builds."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MASKS = (
    ROOT / "resources" / "templates" / "space" / "MNI152NLin2009bAsym" / "subcortical"
)


def test_the_shipped_masks_are_binary_on_the_half_millimetre_template_grid() -> None:
    expected = np.diag([0.5, 0.5, 0.5, 1.0])
    expected[:3, 3] = (-98.0, -134.0, -72.0)
    volumes = {}
    for name in ("coarse_mask.nii.gz", "fine_mask.nii.gz"):
        img = nib.load(str(MASKS / name))
        assert img.shape == (394, 466, 378)
        assert img.get_data_dtype() == np.uint8
        assert np.allclose(img.affine, expected)
        data = np.asarray(img.dataobj)
        assert set(np.unique(data).tolist()) == {0, 1}
        volumes[name] = float(data.sum()) * 0.125 / 1000.0
    assert 250.0 < volumes["coarse_mask.nii.gz"] < 400.0, volumes
    assert 35.0 < volumes["fine_mask.nii.gz"] < 75.0, volumes


@pytest.mark.slow
def test_the_generator_reproduces_the_shipped_masks(
    tmp_path: Path,
) -> None:
    env = dict(os.environ)
    if not env.get("DBSLOC_MASSP_DIR"):
        env["DBSLOC_MASSP_DIR"] = str(tmp_path / "massp")
    p = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "build_subcortical_masks.py"),
            "--check",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=1800,
        check=False,
    )
    if p.returncode != 0 and "error: download failed: " in p.stderr:
        pytest.skip(p.stderr.strip().splitlines()[-1])
    assert p.returncode == 0, p.stdout + p.stderr
    assert p.stdout.count("same content") == 2, p.stdout

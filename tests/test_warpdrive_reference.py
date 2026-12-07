# SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
# SPDX-License-Identifier: GPL-3.0-only

import importlib.util
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures" / "warpdrive"


def harness():
    spec = importlib.util.spec_from_file_location(
        "warpdrive_reference", REPO / "scripts" / "warpdrive_reference.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_every_case_has_a_fixture():
    h = harness()
    for case in h.CASES:
        assert (FIXTURES / case / "result.json").is_file(), case
    versions = json.loads((FIXTURES / "versions.json").read_text(encoding="utf-8"))
    assert versions["slicer_version"] and versions["slicernetstim_revision"]


@pytest.mark.slicer
@pytest.mark.slow
def test_reference_fields_reproduce(tmp_path):
    h = harness()
    slicer = h.find_slicer()
    if slicer is None or not Path(slicer).exists():
        pytest.skip("3D Slicer with SlicerNetstim not found (DBSLOC_SLICER_BIN)")
    data = h.run_case(Path(slicer), "rbf", tmp_path / "rbf", 600.0)
    want = json.loads((FIXTURES / "versions.json").read_text(encoding="utf-8"))
    assert data["versions"] == want, (
        "fixtures were made with another Slicer or SlicerNetstim; "
        "regenerate them with scripts/warpdrive_reference.py --fixtures"
    )
    fields = sorted((FIXTURES / "rbf").glob("*_field.nii.gz"))
    assert fields
    for ref in fields:
        a = np.asarray(nib.load(ref).dataobj, dtype=np.float64)
        b = np.asarray(nib.load(tmp_path / "rbf" / ref.name).dataobj, dtype=np.float64)
        assert a.shape == b.shape, ref.name
        scale = max(1.0, float(np.abs(a).max()))
        assert float(np.abs(a - b).max()) <= 1e-5 * scale, ref.name

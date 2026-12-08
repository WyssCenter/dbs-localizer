# SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
# SPDX-License-Identifier: GPL-3.0-only

"""Pytest: optional Lead-Tutor BIDS at ``HPDATA_LEADTUTOR`` (see ``test_lead_tutor_integration``)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest


def discover_bids_root(candidates: list[Path]) -> Path | None:
    """
    Return directory containing ``dataset_description.json``, trying each path
    and a ``LeadTutor/`` child (common after unzipping OSF).
    """
    for c in candidates:
        if c is None:
            continue
        c = c.expanduser().resolve()
        if not c.exists():
            continue
        for r in (c, c / "LeadTutor"):
            if (r / "dataset_description.json").is_file():
                return r
    return None


def lead_tutor_root_from_env() -> Path | None:
    """``HPDATA_LEADTUTOR``, or ``None`` when it is unset."""
    env = os.environ.get("HPDATA_LEADTUTOR", "").strip()
    if not env:
        return None
    return discover_bids_root([Path(env)])


@pytest.fixture
def lead_tutor_root() -> Path:
    root = lead_tutor_root_from_env()
    if root is None:
        pytest.skip(
            "Lead-Tutor BIDS not found. Set HPDATA_LEADTUTOR to the folder "
            "that contains dataset_description.json (e.g. .../LeadTutor/LeadTutor)."
        )
    return root


@pytest.fixture
def record_metric(request: pytest.FixtureRequest, record_property):
    def record(name: str, value: float) -> None:
        value = float(value)
        record_property(name, value)
        stored = value if math.isfinite(value) else None
        path = os.environ.get("DBSLOC_E2E_METRICS", "").strip()
        if path:
            line = json.dumps(
                {"test": request.node.nodeid, "name": name, "value": stored},
                allow_nan=False,
            )
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    return record


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "integration: needs local data (HPDATA_LEADTUTOR, Lead-Tutor BIDS)"
    )

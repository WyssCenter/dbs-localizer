# SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
# SPDX-License-Identifier: GPL-3.0-only

"""``crates/dbsloc-reconstruct/data/electrode_geometry.json`` matches the live derivation."""

from __future__ import annotations

import json

import pytest

from dbsloc.electrodes.layout import layout_from_spec
from dbsloc.electrodes.names import SIDES, contact_names, level_names, naming_rule
from dbsloc.electrodes.registry import get_elspec
from scripts import emit_electrode_geometry as emit


def test_embedded_geometry_is_not_stale() -> None:
    """
    The Rust reconstruct path embeds this file at compile time, so a catalogue or layout change
    that is not re-emitted would leave Rust computing contacts from stale geometry with nothing
    to signal it. Run ``uv run python scripts/emit_electrode_geometry.py`` to refresh.
    """
    assert emit.OUT_PATH.is_file(), f"{emit.OUT_PATH} missing; run the emitter"
    on_disk = emit.OUT_PATH.read_text(encoding="utf-8")
    assert on_disk == emit.render(emit.build_payload()), (
        f"{emit.OUT_PATH.name} is stale; re-run scripts/emit_electrode_geometry.py"
    )


def test_exported_geometry_agrees_with_the_python_model() -> None:
    """Field-by-field, so a silent shape or unit change in the emitter cannot slip through."""
    payload = json.loads(emit.OUT_PATH.read_text(encoding="utf-8"))
    assert payload["unsupported"] == []
    assert payload["models"], "no models exported"
    for row in payload["models"]:
        layout = layout_from_spec(get_elspec(row["elmodel"]))
        assert row["n_contacts"] == layout.n_contacts, row["elmodel"]
        assert row["contact_level"] == list(layout.contact_level), row["elmodel"]
        assert row["is_directed"] == layout.is_directed, row["elmodel"]
        assert row["lead_diameter_mm"] == pytest.approx(layout.lead_diameter_mm), row[
            "elmodel"
        ]
        assert row["eldist_mm"] == pytest.approx(layout.eldist_mm), row["elmodel"]
        assert row["level_z_mm"] == pytest.approx(list(layout.level_z_mm)), row[
            "elmodel"
        ]
        assert row["array_span_mm"] == pytest.approx(layout.array_span_mm), row[
            "elmodel"
        ]
        assert row["tail_level"] == layout.tail_level, row["elmodel"]
        assert row["segment_arc_deg"] == layout.segment_arc_deg, row["elmodel"]
        assert len(row["contact_xyz_mm"]) == layout.n_contacts, row["elmodel"]
        for got, want in zip(row["contact_xyz_mm"], layout.contact_xyz_mm, strict=True):
            assert got == pytest.approx(list(want)), row["elmodel"]
        spec = get_elspec(row["elmodel"])
        rule = naming_rule(spec)
        assert row["name_style"] == rule.style, row["elmodel"]
        for side in SIDES:
            assert row["name_start"][side] == rule.start(side), row["elmodel"]
            assert row["contact_names"][side] == list(contact_names(spec, side))
            assert row["level_names"][side] == list(level_names(spec, side))
        assert len(row["metal_parts"]) == len(layout.metal_parts), row["elmodel"]
        for got, want in zip(row["metal_parts"], layout.metal_parts, strict=True):
            assert got["kind"] == want.kind, row["elmodel"]
            assert got["material"] == want.material, row["elmodel"]
            assert got["source"] == want.source, row["elmodel"]
            for key in ("z0_mm", "z1_mm", "r_in_mm", "r_out_mm"):
                assert got[key] == pytest.approx(getattr(want, key)), row["elmodel"]
            assert got["arc0_deg"] == pytest.approx(list(want.arc0_deg))
            assert got["arc1_deg"] == pytest.approx(list(want.arc1_deg))
            assert ("knots" in got) == bool(want.knots), row["elmodel"]
            for gk, wk in zip(got.get("knots", []), want.knots, strict=True):
                assert gk == pytest.approx(list(wk)), row["elmodel"]


@pytest.mark.parametrize(
    ("name", "want"),
    [
        ("Abbott ActiveTip (6146-6149)", [0.0, 2.75, 4.75, 6.75]),
        ("Abbott ActiveTip (6142-6145)", [0.0, 3.75, 6.75, 9.75]),
        ("SmartFlow Cannula NGS-NC-06", [0.0, 6.5]),
    ],
)
def test_levels_after_a_tip_contact_follow_the_tip_length(
    name: str, want: list[float]
) -> None:
    layout = layout_from_spec(get_elspec(name))
    assert list(layout.level_z_mm) == pytest.approx(want)


def test_array_span_equals_last_level_depth_plus_end_half_lengths() -> None:
    payload = json.loads(emit.OUT_PATH.read_text(encoding="utf-8"))
    for row in payload["models"]:
        z = row["level_z_mm"]
        if len(z) < 2:
            continue
        cl = row["contact_length_mm"]
        first = row["tip_length_mm"] if row["tip_is_contact"] else cl
        assert row["array_span_mm"] == pytest.approx(
            z[-1] + 0.5 * first + 0.5 * cl, abs=1e-6
        ), row["elmodel"]

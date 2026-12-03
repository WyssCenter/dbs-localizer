# SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
# SPDX-License-Identifier: GPL-3.0-only

"""Metal parts of the directional leads (``specs/20`` §5) and the measurement that feeds them."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pytest

from dbsloc.electrodes.archetypes import load_catalogue, row_to_spec
from dbsloc.electrodes.layout import (
    SHAFT_END_FROM_APEX_MM,
    MetalPart,
    layout_from_spec,
)
from dbsloc.electrodes.registry import get_elspec, list_models
from scripts import emit_electrode_catalogue as emit_catalogue
from scripts import measure_marker_geometry as measure

DIRECTIONAL = (
    "medtronic_b33005",
    "medtronic_b33015",
    "boston_vercise_directed",
    "boston_vercise_cartesia_hx",
    "boston_vercise_cartesia_x",
    "abbott_directed_05",
    "abbott_directed_15",
    "aleva_directstim_directed",
)


def _parts(name: str) -> tuple[MetalPart, ...]:
    return layout_from_spec(get_elspec(name)).metal_parts


def _width(arc: tuple[float, float]) -> float:
    return arc[1] - arc[0]


def _apex_to_first_level(name: str) -> float:
    lay = layout_from_spec(get_elspec(name))
    if lay.tip_is_contact:
        return 0.5 * lay.tip_length_mm
    return lay.tip_length_mm + 0.5 * lay.contact_length_mm


def test_directional_models_have_parts_and_others_none() -> None:
    for elmodel, matfname in list_models():
        lay = layout_from_spec(get_elspec(elmodel))
        if lay.is_directed:
            assert matfname in DIRECTIONAL
            assert lay.metal_parts, elmodel
        else:
            assert lay.metal_parts == (), elmodel
    assert {m for _, m in list_models() if get_elspec(m).isdirected} == set(DIRECTIONAL)


@pytest.mark.parametrize("name", DIRECTIONAL)
def test_parts_are_well_formed(name: str) -> None:
    for p in _parts(name):
        assert p.kind in {"tip", "ring", "segment", "marker", "marker_piece", "shaft"}
        assert p.material == ("conductor" if p.kind == "shaft" else "ptir")
        assert 0.0 <= p.z0_mm < p.z1_mm
        assert 0.0 <= p.r_in_mm < p.r_out_mm
        for arc in (p.arc0_deg, p.arc1_deg):
            assert 0.0 <= _width(arc) <= 360.0
        assert 0.0 <= p.arc0_deg[0] < 360.0
        assert abs(p.arc1_deg[0] - p.arc0_deg[0]) <= 180.0
        full = (_width(p.arc0_deg), _width(p.arc1_deg)) == (360.0, 360.0)
        if p.kind in {"tip", "ring", "shaft"}:
            assert full and p.arc0_deg == (0.0, 360.0), (name, p)
        if p.kind in {"segment", "marker_piece"}:
            assert not full, (name, p)
        assert p.source, (name, p)
        if p.knots:
            assert len(p.knots) >= 3
            assert p.knots[0] == (p.z0_mm, *p.arc0_deg), (name, p)
            assert p.knots[-1] == (p.z1_mm, *p.arc1_deg), (name, p)
            assert all(a[0] < b[0] for a, b in itertools.pairwise(p.knots))
            for _, s, e in p.knots:
                assert 0.0 <= e - s <= 360.0 and abs(s - p.arc0_deg[0]) <= 180.0


@pytest.mark.parametrize("name", DIRECTIONAL)
def test_contact_parts_follow_the_catalogue(name: str) -> None:
    lay = layout_from_spec(get_elspec(name))
    z1 = _apex_to_first_level(name)
    contacts = lay.metal_parts[: lay.n_contacts]
    assert all(p.kind in {"tip", "ring", "segment"} for p in contacts)
    for i, p in enumerate(contacts):
        level = lay.contact_level[i]
        centre = z1 + lay.level_z_mm[level]
        assert 0.5 * (p.z0_mm + p.z1_mm) == pytest.approx(centre), (name, i)
        x, y, _ = lay.contact_xyz_mm[i]
        if p.kind == "segment":
            assert lay.segment_arc_deg is not None
            assert _width(p.arc0_deg) == pytest.approx(lay.segment_arc_deg)
            mid = math.radians(0.5 * (p.arc0_deg[0] + p.arc0_deg[1]))
            assert math.atan2(y, x) == pytest.approx(
                math.atan2(math.sin(mid), math.cos(mid)), abs=1e-9
            ), (name, i)
            assert p.z1_mm - p.z0_mm == pytest.approx(lay.contact_length_mm)
        elif p.kind == "tip":
            assert i == 0 and lay.tip_is_contact
            assert (p.z0_mm, p.z1_mm) == pytest.approx((0.0, lay.tip_length_mm))
    rest = lay.metal_parts[lay.n_contacts :]
    assert all(p.kind in {"marker", "marker_piece", "shaft"} for p in rest)
    assert rest[-1].kind == "shaft"


def test_outer_radius_is_the_manufacturers() -> None:
    for name in ("medtronic_b33005", "medtronic_b33015"):
        for p in _parts(name):
            if p.kind in {"ring", "segment", "marker_piece"}:
                assert p.r_out_mm == pytest.approx(0.68), name
        assert get_elspec(name).lead_diameter == pytest.approx(1.3)
    for name in DIRECTIONAL[2:]:
        r = 0.5 * get_elspec(name).lead_diameter
        for p in _parts(name):
            if p.kind in {"tip", "ring", "segment"}:
                assert p.r_out_mm == pytest.approx(r), name


def test_shaft_runs_from_the_proximal_level_to_25_mm() -> None:
    for name in DIRECTIONAL:
        lay = layout_from_spec(get_elspec(name))
        shaft = [p for p in lay.metal_parts if p.kind == "shaft"]
        assert len(shaft) == 1, name
        contacts = lay.metal_parts[: lay.n_contacts]
        assert shaft[0].z0_mm == pytest.approx(max(p.z1_mm for p in contacts)), name
        assert shaft[0].z1_mm == SHAFT_END_FROM_APEX_MM
        assert (shaft[0].r_in_mm, shaft[0].r_out_mm) == (0.20, 0.40)


def _markers(name: str) -> list[MetalPart]:
    return [p for p in _parts(name) if p.kind in {"marker", "marker_piece"}]


def test_sensight_marker_pieces() -> None:
    distal, proximal = _markers("medtronic_b33005")
    assert distal.kind == proximal.kind == "marker_piece"
    assert (distal.z0_mm, distal.z1_mm) == pytest.approx((12.0, 14.3))
    assert (proximal.z0_mm, proximal.z1_mm) == pytest.approx((14.5, 16.8))
    assert distal.arc0_deg[1] == distal.arc1_deg[1]
    assert proximal.arc0_deg[0] == proximal.arc1_deg[0]
    assert _width(distal.arc0_deg) > 60.0 > _width(distal.arc1_deg)
    assert _width(proximal.arc1_deg) > 60.0 > _width(proximal.arc0_deg)
    wide_distal = 0.5 * sum(distal.arc0_deg)
    wide_proximal = 0.5 * sum(proximal.arc1_deg)
    assert wide_distal == pytest.approx(210.0, abs=1.0)
    assert wide_proximal == pytest.approx(90.0, abs=1.0)
    for p in (distal, proximal):
        assert "sha256:" in p.source and "Medtronic_B33005" in p.source
        assert len(p.knots) >= 3


def test_b33015_markers_are_b33005_shifted_by_3_mm() -> None:
    a, b = _markers("medtronic_b33005"), _markers("medtronic_b33015")
    assert len(a) == len(b) == 2
    for p, q in zip(a, b, strict=True):
        assert q.z0_mm - p.z0_mm == pytest.approx(3.0)
        assert q.z1_mm - p.z1_mm == pytest.approx(3.0)
        assert (q.arc0_deg, q.arc1_deg) == (p.arc0_deg, p.arc1_deg)
        assert (q.r_in_mm, q.r_out_mm) == (p.r_in_mm, p.r_out_mm)


@pytest.mark.parametrize("name", DIRECTIONAL[2:7])
def test_band_markers_span_the_catalogue_marker_and_face_segment_a(name: str) -> None:
    spec = get_elspec(name)
    parts = _markers(name)
    assert parts and all(p.kind == "marker" for p in parts)
    assert spec.markerpos is not None and spec.markerlen is not None
    lo, hi = parts[0].z0_mm, parts[-1].z1_mm
    assert lo == pytest.approx(spec.markerpos - 0.5 * spec.markerlen)
    assert hi == pytest.approx(spec.markerpos + 0.5 * spec.markerlen)
    for p, q in itertools.pairwise(parts):
        assert q.z0_mm == pytest.approx(p.z1_mm)
    windows = [p for p in parts if _width(p.arc0_deg) < 360.0]
    assert windows, name
    for p in windows:
        assert p.arc0_deg == p.arc1_deg
        assert 0.5 * sum(p.arc0_deg) == pytest.approx(90.0, abs=1.0)


def test_aleva_has_contacts_and_shaft_but_no_marker() -> None:
    parts = _parts("aleva_directstim_directed")
    assert not _markers("aleva_directstim_directed")
    assert len(parts) == 13


def test_directional_row_without_metal_is_rejected() -> None:
    row = next(r for r in load_catalogue() if r["matfname"] == "medtronic_b33005")
    bad = dict(row, metal=None)
    with pytest.raises(ValueError, match="missing metal parts"):
        row_to_spec(bad)


def test_catalogue_emitter_requires_metal_for_every_directional_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    full = emit_catalogue._metal_by_matfname()
    short = {k: v for k, v in full.items() if k != "abbott_directed_15"}
    monkeypatch.setattr(emit_catalogue, "_metal_by_matfname", lambda: short)
    with pytest.raises(emit_catalogue.CatalogueError, match="directional"):
        emit_catalogue.build_rows()


def _write_mesh(stem: Path, pts: np.ndarray, tri: np.ndarray) -> None:
    node = [f"{len(pts)} 3 0 0"] + [
        f"{i} {x:.6f} {y:.6f} {z:.6f}" for i, (x, y, z) in enumerate(pts)
    ]
    face = [f"{len(tri)} 1"] + [
        f"{i} {a} {b} {c} -1" for i, (a, b, c) in enumerate(tri)
    ]
    stem.with_name(stem.name + ".1.node").write_text("\n".join(node) + "\n")
    stem.with_name(stem.name + ".1.face").write_text("\n".join(face) + "\n")


def _patch(
    sections: list[tuple[float, float, tuple[float, float], tuple[float, float]]],
    r_in: float,
    r_out: float,
    power: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Outer and inner wall of a cylinder patch, arc ends varying as ``t ** power`` in z."""
    pts: list[tuple[float, float, float]] = []
    tri: list[tuple[int, int, int]] = []
    for z0, z1, a0, a1 in sections:
        nz, na = 24, 120
        for r in (r_out, r_in):
            base = len(pts)
            for iz in range(nz + 1):
                t = iz / nz
                z = z0 + (z1 - z0) * t
                s = a0[0] + (a1[0] - a0[0]) * t**power
                e = a0[1] + (a1[1] - a0[1]) * t**power
                for ia in range(na + 1):
                    phi = math.radians(s + (e - s) * ia / na)
                    pts.append((r * math.cos(phi), r * math.sin(phi), z))
            for iz in range(nz):
                for ia in range(na):
                    p = base + iz * (na + 1) + ia
                    q = p + na + 1
                    tri += [(p, p + 1, q), (p + 1, q + 1, q)]
    return np.array(pts), np.array(tri)


def test_measurement_recovers_a_triangular_piece(tmp_path: Path) -> None:
    pts, tri = _patch([(12.0, 14.3, (160.0, 250.0), (230.0, 250.0))], 0.4, 0.65)
    _write_mesh(tmp_path / "con10", pts, tri)
    p2, t2 = measure.load_mesh(tmp_path / "con10")
    fits = measure.fit_sections(measure.sample_outer_surface(p2, t2))
    assert len(fits) == 1
    f = fits[0]
    assert (f.z0, f.z1) == pytest.approx((12.0, 14.3))
    assert f.arc0 == pytest.approx((160.0, 250.0), abs=1.0)
    assert f.arc1 == pytest.approx((230.0, 250.0), abs=1.0)


def test_measurement_splits_a_band_with_a_window(tmp_path: Path) -> None:
    full = (0.0, 360.0)
    win = (14.0, 166.0)
    pts, tri = _patch(
        [(9.5, 10.0, full, full), (10.0, 12.0, win, win), (12.0, 12.5, full, full)],
        0.3,
        0.65,
    )
    _write_mesh(tmp_path / "con9", pts, tri)
    p2, t2 = measure.load_mesh(tmp_path / "con9")
    fits = measure.fit_sections(measure.sample_outer_surface(p2, t2))
    assert [z for f in fits for z in (f.z0, f.z1)] == pytest.approx(
        [9.5, 10.0, 10.0, 12.0, 12.0, 12.5]
    )
    assert fits[0].arc0 == fits[2].arc1 == full
    assert fits[1].arc0 == pytest.approx(win, abs=1.0)
    assert fits[1].arc1 == pytest.approx(win, abs=1.0)


def test_measurement_reproduces_a_curved_edge_with_knots(tmp_path: Path) -> None:
    z0, z1, power = 12.0, 14.3, 2.0
    pts, tri = _patch([(z0, z1, (160.0, 255.0), (250.0, 255.0))], 0.4, 0.65, power)
    _write_mesh(tmp_path / "con10", pts, tri)
    p2, t2 = measure.load_mesh(tmp_path / "con10")
    (f,) = measure.fit_sections(measure.sample_outer_surface(p2, t2))
    assert 3 <= len(f.knots) <= measure.MAX_KNOTS
    assert f.knots[0] == (z0, *f.arc0) and f.knots[-1] == (z1, *f.arc1)
    assert f.rms_deg <= 1.0 and f.max_deg <= 2.0
    zc = np.arange(z0 + 0.5 * measure.BIN_MM, z1, measure.BIN_MM)
    kz = [k[0] for k in f.knots]
    model = np.interp(zc, kz, [k[1] for k in f.knots])
    truth = 160.0 + 90.0 * ((zc - z0) / (z1 - z0)) ** power
    assert float(np.sqrt(np.mean((model - truth) ** 2))) <= 1.0
    assert np.interp(zc, kz, [k[2] for k in f.knots]) == pytest.approx(255.0, abs=1.0)

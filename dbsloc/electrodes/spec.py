# SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
# SPDX-License-Identifier: GPL-3.0-only

"""`ElectrodeSpec` — `specs/09_electrode_models.md` §5; metal parts `specs/20` §5."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MetalPart:
    kind: str
    z0_mm: float
    z1_mm: float
    r_in_mm: float
    r_out_mm: float
    arc0_deg: tuple[float, float]
    arc1_deg: tuple[float, float]
    material: str
    source: str
    knots: tuple[tuple[float, float, float], ...] = ()


@dataclass(frozen=True, slots=True)
class MetalSource:
    outer_diameter_mm: float | None
    outer_diameter_source: str
    contact_r_in_mm: float
    contact_r_in_source: str
    tip_r_in_mm: float | None
    tip_r_in_source: str | None
    markers: tuple[MetalPart, ...]


@dataclass(frozen=True, slots=True)
class ElectrodeSpec:
    elmodel: str
    matfname: str
    lead_diameter: float
    tip_diameter: float
    tip_length: float
    tipiscontact: bool
    numContacts: int
    contact_length: float
    contact_diameter: float
    contact_spacing: float | list[float]
    eldist: float
    contact_span: float
    isdirected: bool
    forstimulation: bool
    isdio_supported: bool
    contactnames: tuple[str, ...]
    etagenames: tuple[tuple[str, ...], tuple[str, ...]]
    etageidx: tuple[tuple[int, ...], ...]
    markerpos: float | None
    markerlen: float | None
    tail_level: int
    segment_arc_deg: float | None
    metal: MetalSource | None = None


__all__ = ["ElectrodeSpec", "MetalPart", "MetalSource"]

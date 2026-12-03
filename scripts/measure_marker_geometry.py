# SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
# SPDX-License-Identifier: GPL-3.0-only

"""
Measure the metal parts of the directional leads on a Lead-DBS installation (``specs/20`` §5).

Development tool, not shipped. It reads the TetGen contact meshes of
``<leaddbs>/templates/electrode_models/<Model>/Contacts/`` (``conN.1.node``, ``conN.1.face``)
and writes only numbers into the catalogue source ``scripts/data/electrode_metal_parts.json``:
the inner radius of the contacts, the inner radius of a tip contact, and the axial range,
radial range and angular interval of every orientation-marker part, each with the mesh file
names and their SHA-256 as ``source``. No mesh or part of one is copied.

The outer surface of each marker mesh (triangles whose three vertices lie within
``OUTER_TOL_MM`` of the largest radius) is sampled and binned at 1° and 0.05 mm; per axial
bin the occupied angular interval is the complement of the largest empty run. Consecutive
full-circle bins and consecutive partial bins form one part each; the start and end of a
partial interval are piecewise linear in z: the intervals seen in the first and last bin at
the part's axial ends, plus knots at the centres of the worst-fitted bins until the model
misses no bin by more than 2° and by 1° RMS (at most 9 knots). A part that needs more than
its two ends gets a ``knots`` list ``[z_mm, start_deg, end_deg]``. Each part records the
error of its model over its bins (``fit_rms_deg``, ``fit_max_deg``); the script fails when
the RMS error exceeds ``FIT_RMS_LIMIT_DEG`` (1.5°) or the largest error
``FIT_MAX_LIMIT_DEG`` (3°). A
model with a manufacturer's outer diameter (SenSight, 1.36 mm) gets half of it as ``r_out``
of its marker parts too.

Usage: ``uv run python scripts/measure_marker_geometry.py --leaddbs <Lead-DBS folder>``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

OUT_PATH = Path(__file__).resolve().parent / "data" / "electrode_metal_parts.json"

BIN_DEG = 1.0
BIN_MM = 0.05
RADIUS_STEP_MM = 0.005
OUTER_TOL_MM = 0.02
SAMPLE_STEP_MM = 0.005
GAP_FILL_BINS = 2
RADIUS_AGREEMENT_MM = 0.01
FIT_RMS_LIMIT_DEG = 1.5
FIT_MAX_LIMIT_DEG = 3.0
KNOT_RMS_TARGET_DEG = 1.0
KNOT_MAX_TARGET_DEG = 2.0
MAX_KNOTS = 9

SENSIGHT_MANUAL = (
    "Medtronic SenSight B33005 / B33015 implant manual (2021): lead diameter 1.36 mm"
)


@dataclass(frozen=True, slots=True)
class ModelMeshes:
    folder: str
    contacts: tuple[str, ...]
    tip: str | None
    markers: tuple[tuple[str, str], ...]
    outer_diameter: tuple[float, str] | None = None


def _cons(a: int, b: int) -> tuple[str, ...]:
    return tuple(f"con{i}" for i in range(a, b + 1))


MODELS: dict[str, ModelMeshes] = {
    "medtronic_b33005": ModelMeshes(
        "Medtronic_B33005",
        _cons(1, 8),
        None,
        (("con10", "marker_piece"), ("con9", "marker_piece")),
        (1.36, SENSIGHT_MANUAL),
    ),
    "medtronic_b33015": ModelMeshes(
        "Medtronic_B33015",
        _cons(1, 8),
        None,
        (("con10", "marker_piece"), ("con9", "marker_piece")),
        (1.36, SENSIGHT_MANUAL),
    ),
    "boston_vercise_directed": ModelMeshes(
        "Boston_Vercise_Directed", _cons(2, 8), "con1", (("con9", "marker"),)
    ),
    "boston_vercise_cartesia_hx": ModelMeshes(
        "Boston_Scientific_Vercise_Cartesia_HX",
        _cons(0, 15),
        None,
        (("con16", "marker"),),
    ),
    "boston_vercise_cartesia_x": ModelMeshes(
        "Boston_Scientific_Vercise_Cartesia_X",
        _cons(0, 15),
        None,
        (("con16", "marker"),),
    ),
    "abbott_directed_05": ModelMeshes(
        "Abbott_Directed_05", _cons(1, 8), None, (("con9", "marker"),)
    ),
    "abbott_directed_15": ModelMeshes(
        "Abbott_Directed_15", _cons(1, 8), None, (("con9", "marker"),)
    ),
    "aleva_directstim_directed": ModelMeshes(
        "Aleva_directSTIM_Directed", _cons(1, 12), None, ()
    ),
}


def _data_lines(path: Path) -> list[list[str]]:
    out: list[list[str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = line.split("#", 1)[0].split()
        if cells:
            out.append(cells)
    return out


def load_mesh(stem: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (n, 3) and surface triangles (m, 3, 0-based) of one TetGen mesh."""
    node = _data_lines(stem.with_name(stem.name + ".1.node"))
    n = int(node[0][0])
    rows = node[1 : 1 + n]
    base = int(rows[0][0])
    pts = np.array([[float(v) for v in r[1:4]] for r in rows], dtype=float)
    face = _data_lines(stem.with_name(stem.name + ".1.face"))
    m = int(face[0][0])
    tri = np.array([[int(v) for v in r[1:4]] for r in face[1 : 1 + m]], dtype=int)
    return pts, tri - base


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mesh_source(root: Path, folder: str, stem: str) -> str:
    d = root / "templates" / "electrode_models" / folder / "Contacts"
    files = [f"{stem}.1.node", f"{stem}.1.face"]
    hashes = ", ".join(f"{f} sha256:{sha256(d / f)}" for f in files)
    return f"Lead-DBS templates/electrode_models/{folder}/Contacts/ {hashes}"


def radii(pts: np.ndarray) -> np.ndarray:
    return np.hypot(pts[:, 0], pts[:, 1])


def round_to(v: float, step: float) -> float:
    return round(round(v / step) * step, 6)


def sample_outer_surface(pts: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Points on the triangles of the outer cylindrical surface, about every 5 µm."""
    r = radii(pts)
    r_out = float(r.max())
    outer = tri[(r[tri] >= r_out - OUTER_TOL_MM).all(axis=1)]
    chunks: list[np.ndarray] = []
    for a, b, c in pts[outer]:
        edge = max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b))
        k = max(1, math.ceil(edge / SAMPLE_STEP_MM))
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        keep = (i + j) <= k
        u = (i[keep] / k)[:, None]
        v = (j[keep] / k)[:, None]
        chunks.append(a + (b - a) * u + (c - a) * v)
    if not chunks:
        raise ValueError("mesh has no outer surface")
    return np.concatenate(chunks)


def _row_interval(occ: np.ndarray) -> tuple[float, float] | None:
    """Occupied interval [start, end) in degrees of one axial bin, or None when empty."""
    n = occ.size
    if not occ.any():
        return None
    filled = occ.copy()
    empty = np.flatnonzero(~occ)
    if empty.size == 0:
        return (0.0, 360.0)
    runs: list[tuple[int, int]] = []
    start = empty[0]
    prev = empty[0]
    for e in empty[1:]:
        if e != prev + 1:
            runs.append((start, prev))
            start = e
        prev = e
    runs.append((start, prev))
    if len(runs) > 1 and runs[0][0] == 0 and runs[-1][1] == n - 1:
        runs[0] = (runs[-1][0] - n, runs[0][1])
        runs.pop()
    for s, e in runs:
        if e - s + 1 <= GAP_FILL_BINS:
            for b in range(s, e + 1):
                filled[b % n] = True
    if filled.all():
        return (0.0, 360.0)
    gaps = [(s, e) for s, e in runs if e - s + 1 > GAP_FILL_BINS]
    s, e = max(gaps, key=lambda g: g[1] - g[0])
    lo = (e + 1) % n
    hi = s % n
    start_deg = lo * BIN_DEG
    end_deg = hi * BIN_DEG
    if end_deg <= start_deg:
        end_deg += 360.0
    return (start_deg, end_deg)


@dataclass(frozen=True, slots=True)
class ArcFit:
    z0: float
    z1: float
    arc0: tuple[float, float]
    arc1: tuple[float, float]
    knots: tuple[tuple[float, float, float], ...]
    rms_deg: float
    max_deg: float


FULL: tuple[float, float] = (0.0, 360.0)
EDGE_EPS_MM = 1e-4
SLAB_HALF_MM = 0.005


def _interp(
    knots: list[tuple[float, float, float]], zz: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    kz = np.array([k[0] for k in knots])
    return (
        np.interp(zz, kz, np.array([k[1] for k in knots])),
        np.interp(zz, kz, np.array([k[2] for k in knots])),
    )


def _fit_partial(
    rows: list[tuple[float, tuple[float, float]]],
    z0: float,
    z1: float,
    end0: tuple[float, float],
    end1: tuple[float, float],
) -> ArcFit:
    """
    Piecewise-linear interval ends through knots taken from the rows.

    The ends are the intervals read just inside ``z0`` / ``z1`` (``end0``, ``end1``).
    While the model misses a row by more than the targets (``KNOT_RMS_TARGET_DEG`` RMS,
    ``KNOT_MAX_TARGET_DEG`` at most, over both ends of every row), the row with the largest
    error becomes a knot, up to ``MAX_KNOTS`` knots. A part whose two ends
    suffice keeps no knot list.
    """
    zc: list[float] = []
    starts: list[float] = []
    ends: list[float] = []
    for z, (s, e) in rows:
        if starts:
            k = 360.0 * round((starts[0] - s) / 360.0)
            s, e = s + k, e + k
        zc.append(z)
        starts.append(s)
        ends.append(e)
    zz = np.array(zc)
    st = np.array(starts)
    en = np.array(ends)

    def unwrapped(iv: tuple[float, float]) -> tuple[float, float]:
        k = 360.0 * round((starts[0] - iv[0]) / 360.0)
        return (iv[0] + k, iv[1] + k)

    a, b = unwrapped(end0), unwrapped(end1)
    shift = 360.0 * math.floor(a[0] / 360.0)
    st -= shift
    en -= shift
    knots: list[tuple[float, float, float]] = [
        (z0, float(a[0] - shift), float(a[1] - shift)),
        (z1, float(b[0] - shift), float(b[1] - shift)),
    ]

    def residuals() -> np.ndarray:
        ms_, me_ = _interp(knots, zz)
        return np.stack([np.abs(ms_ - st), np.abs(me_ - en)])

    while True:
        res = residuals()
        rms = float(np.sqrt(np.mean(res**2)))
        worst_err = float(res.max())
        if rms <= KNOT_RMS_TARGET_DEG and worst_err <= KNOT_MAX_TARGET_DEG:
            break
        if len(knots) >= MAX_KNOTS:
            break
        worst = int(np.argmax(res.max(axis=0)))
        knots.append((round(float(zz[worst]), 6), float(st[worst]), float(en[worst])))
        knots.sort(key=lambda k: k[0])
    arc0 = knots[0][1:]
    arc1 = knots[-1][1:]
    kept = tuple(knots) if len(knots) > 2 else ()
    return ArcFit(z0, z1, arc0, arc1, kept, rms, worst_err)


def _slab(occ_phi: np.ndarray, z: np.ndarray, zc: float) -> tuple[float, float] | None:
    """Occupied interval of the samples within ``SLAB_HALF_MM`` of depth ``zc``."""
    n_ang = round(360.0 / BIN_DEG)
    sel = np.abs(z - zc) < SLAB_HALF_MM
    occ = np.zeros(n_ang, dtype=bool)
    occ[np.minimum((occ_phi[sel] / BIN_DEG).astype(int), n_ang - 1)] = True
    return _row_interval(occ)


def fit_sections(samples: np.ndarray) -> list[ArcFit]:
    """
    Axial sections of an outer surface, each with a piecewise-linear interval.

    The surface is read every 0.05 mm at the bin centres, each from the samples of a slab
    ``2 * SLAB_HALF_MM`` thick, so a row is the interval at that depth rather than the union
    over the bin (which would shift a slanted edge by half a bin). Consecutive full-circle
    rows form one full-circle section, consecutive partial rows one partial section, so a
    band with a window (full ring, partial arc, full ring) gives three sections; section
    boundaries lie on bin edges. The ends of a partial section are read from slabs just
    inside its axial ends.
    """
    z_lo = round_to(float(samples[:, 2].min()), BIN_MM)
    z = samples[:, 2]
    phi = np.degrees(np.arctan2(samples[:, 1], samples[:, 0])) % 360.0
    n_rows = int(np.floor((float(z.max()) - z_lo) / BIN_MM - EDGE_EPS_MM / BIN_MM)) + 1
    groups: list[tuple[int, int, bool, list[tuple[float, tuple[float, float]]]]] = []
    for row in range(n_rows):
        zc = z_lo + (row + 0.5) * BIN_MM
        iv = _slab(phi, z, zc)
        if iv is None:
            continue
        full = iv == FULL
        if groups and groups[-1][2] == full and groups[-1][1] == row - 1:
            first, _, _, rows = groups[-1]
            groups[-1] = (first, row, full, [*rows, (zc, iv)])
        else:
            groups.append((row, row, full, [(zc, iv)]))
    out: list[ArcFit] = []
    for first, last, full, rows in groups:
        z0 = round_to(z_lo + first * BIN_MM, BIN_MM)
        z1 = round_to(z_lo + (last + 1) * BIN_MM, BIN_MM)
        if full:
            out.append(ArcFit(z0, z1, FULL, FULL, (), 0.0, 0.0))
            continue
        end0 = _slab(phi, z, z0 + SLAB_HALF_MM + EDGE_EPS_MM) or rows[0][1]
        end1 = _slab(phi, z, z1 - SLAB_HALF_MM - EDGE_EPS_MM) or rows[-1][1]
        out.append(_fit_partial(rows, z0, z1, end0, end1))
    return out


def measure_model(root: Path, matfname: str, m: ModelMeshes) -> dict[str, Any]:
    d = root / "templates" / "electrode_models" / m.folder / "Contacts"
    r_ins = {c: float(radii(load_mesh(d / c)[0]).min()) for c in m.contacts}
    ref = m.contacts[0]
    for c, v in r_ins.items():
        if abs(v - r_ins[ref]) > RADIUS_AGREEMENT_MM:
            raise ValueError(
                f"{matfname}: inner radius of {c} ({v:.3f} mm) differs from {ref} "
                f"({r_ins[ref]:.3f} mm) by more than {RADIUS_AGREEMENT_MM} mm"
            )
    entry: dict[str, Any] = {
        "outer_diameter_mm": None if m.outer_diameter is None else m.outer_diameter[0],
        "outer_diameter_source": (
            "catalogue lead_diameter"
            if m.outer_diameter is None
            else m.outer_diameter[1]
        ),
        "contact_r_in_mm": round_to(r_ins[ref], RADIUS_STEP_MM),
        "contact_r_in_source": "inner radius, " + mesh_source(root, m.folder, ref),
        "tip_r_in_mm": None,
        "tip_r_in_source": None,
        "markers": [],
    }
    if m.tip is not None:
        tip_pts, _ = load_mesh(d / m.tip)
        entry["tip_r_in_mm"] = round_to(float(radii(tip_pts).min()), RADIUS_STEP_MM)
        entry["tip_r_in_source"] = "inner radius, " + mesh_source(root, m.folder, m.tip)
    parts: list[dict[str, Any]] = []
    for stem, kind in m.markers:
        pts, tri = load_mesh(d / stem)
        r = radii(pts)
        source = mesh_source(root, m.folder, stem)
        r_out = round_to(float(r.max()), RADIUS_STEP_MM)
        if m.outer_diameter is not None:
            r_out = round_to(0.5 * m.outer_diameter[0], RADIUS_STEP_MM)
            source += f"; r_out: {m.outer_diameter[1]}"
        for fit in fit_sections(sample_outer_surface(pts, tri)):
            if fit.rms_deg > FIT_RMS_LIMIT_DEG or fit.max_deg > FIT_MAX_LIMIT_DEG:
                raise ValueError(
                    f"{matfname} {stem} z {fit.z0}-{fit.z1}: model error rms "
                    f"{fit.rms_deg:.2f} / max {fit.max_deg:.2f} deg exceeds "
                    f"{FIT_RMS_LIMIT_DEG} / {FIT_MAX_LIMIT_DEG} deg"
                )
            parts.append(
                {
                    "kind": kind,
                    "z0_mm": fit.z0,
                    "z1_mm": fit.z1,
                    "r_in_mm": round_to(float(r.min()), RADIUS_STEP_MM),
                    "r_out_mm": r_out,
                    "arc0_deg": list(fit.arc0),
                    "arc1_deg": list(fit.arc1),
                    **({"knots": [list(k) for k in fit.knots]} if fit.knots else {}),
                    "material": "ptir",
                    "source": source,
                    "fit_rms_deg": round(fit.rms_deg, 2),
                    "fit_max_deg": round(fit.max_deg, 2),
                }
            )
            print(
                f"{matfname} {stem}: z {fit.z0:.2f}-{fit.z1:.2f} mm, arc {fit.arc0} -> "
                f"{fit.arc1} deg, {len(fit.knots)} knots, model error rms {fit.rms_deg:.2f} / "
                f"max {fit.max_deg:.2f} deg"
            )
    entry["markers"] = sorted(parts, key=lambda p: p["z0_mm"])
    return entry


def build_payload(root: Path) -> dict[str, Any]:
    return {
        "schema": 1,
        "generator": "scripts/measure_marker_geometry.py",
        "method": (
            f"outer surface binned at {BIN_DEG:g} deg and {BIN_MM:g} mm; interval ends "
            "fitted linearly in z; radii rounded to "
            f"{RADIUS_STEP_MM:g} mm, z to {BIN_MM:g} mm, angles to {BIN_DEG:g} deg"
        ),
        "models": {k: measure_model(root, k, m) for k, m in sorted(MODELS.items())},
    }


def render(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leaddbs", type=Path, required=True, help="Lead-DBS folder")
    ap.add_argument("-o", "--out", type=Path, default=OUT_PATH)
    args = ap.parse_args()
    text = render(build_payload(args.leaddbs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

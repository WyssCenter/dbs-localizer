# SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
# SPDX-License-Identifier: GPL-3.0-only

"""
WarpDrive parity harness (specs/19_refine_normalization.md §15.1).

Runs WarpDrive (SlicerNetstim) inside 3D Slicer on synthetic inputs and writes what it
computes, so that the Rust tests can compare our refinement with it. Two modes:

* host mode, 'uv run python scripts/warpdrive_reference.py': finds Slicer, starts one
  Slicer process per case, waits for the case's result.json and, with --fixtures,
  copies the outputs into tests/fixtures/warpdrive/;
* Slicer mode, 'Slicer --python-script scripts/warpdrive_reference.py --case NAME
  --out DIR': runs one case with WarpDrive's own modules and writes its outputs.

The harness does not re-implement WarpDrive: the field comes from the compiled
FiducialRegistrationVariableRBF module, the bake from CompositeToGridTransform started
by WarpDrive's LeadDBSCall.applyChanges, the frame switch from the toolbar's
invertSourceTargetNodes, the resampling of drawn lines and smudge paths from the draw
and smudge effects, and the correction rules from AbstractPointerEffect.applyCorrection.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

CASES = ("rbf", "rbf_node", "grid", "curve", "session", "bake", "frame", "tools")
OPTIONAL_CASES = ("quicksyn", "snap", "replay")
NEEDS_MAIN_WINDOW = {"bake", "tools", "replay"}
REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures" / "warpdrive"
SEED = 20261207
STRAIGHT_LENGTHS = (
    0.4,
    0.7,
    0.99,
    1.0,
    1.2,
    1.49,
    1.51,
    1.6,
    2.0,
    2.5,
    3.4,
    3.49,
    3.51,
    3.9,
)
FLIP = (-1.0, -1.0, 1.0)
LAUNCHER = "Slicer.exe" if sys.platform == "win32" else "Slicer"


def f32(v: float) -> float:
    import numpy as np

    return float(np.float32(v))


def ring_pairs(centre, radius, amount, z):
    out = []
    for k in range(12):
        a = math.radians(30.0 * k)
        c, s = math.cos(a), math.sin(a)
        src = [centre[0] + radius * c, centre[1] + radius * s, z]
        tgt = [
            centre[0] + radius * (1.0 - amount) * c,
            centre[1] + radius * (1.0 - amount) * s,
            z,
        ]
        out.append((src, tgt))
    return out


def rbf_sets():
    import numpy as np

    rng = np.random.default_rng(SEED)
    sets = []

    def add(name, stiffness, pairs, note):
        sets.append(
            {
                "name": name,
                "stiffness": stiffness,
                "fixed": [[f32(v) for v in t] for t, _, _ in pairs],
                "moving": [[f32(v) for v in s] for _, s, _ in pairs],
                "radii": [f32(r) for _, _, r in pairs],
                "note": note,
            }
        )

    add("single", 0.1, [((1.5, -2.25, 3.0), (3.5, -3.25, 4.5), 15.0)], "one pair")
    ring = [(t, s, 15.0) for s, t in ring_pairs((-4.0, 2.0), 15.0, 0.25, 1.0)]
    add("ring12", 0.1, ring, "12-point shrink ring, amount 25 %")
    path = []
    n = 200
    dz = 20.0 / (n - 1)
    dth = math.sqrt(1.0 - dz * dz) / 18.0
    for k in range(n):
        th = k * dth
        s = (18.0 * math.cos(th), 18.0 * math.sin(th), -10.0 + dz * k)
        d = (1.5 * math.sin(th / 2.0), 1.0 * math.cos(th / 3.0), 0.5)
        path.append(((s[0] - d[0], s[1] - d[1], s[2] - d[2]), s, 15.0))
    add("path200", 0.1, path, "200-point smudge-like helix, 1 mm apart")

    def random_pairs(m, rmin, rmax):
        out = []
        for _ in range(m):
            tt = rng.uniform(-20.0, 20.0, 3)
            dd = rng.normal(size=3)
            dd = dd / np.linalg.norm(dd) * rng.uniform(1.0, 4.0)
            out.append((tuple(tt), tuple(tt + dd), float(rng.uniform(rmin, rmax))))
        return out

    mixed = random_pairs(20, 5.0, 50.0)
    for lam in (0.0, 0.1, 5.0):
        add(f"mixed20_l{lam:g}", lam, mixed, "20 pairs, radii 5-50 mm")
    corr = random_pairs(10, 10.0, 20.0)
    fixed = [tuple(rng.uniform(-20.0, 20.0, 3)) for _ in range(4)]
    add(
        "fixedmix",
        0.1,
        corr + [(p, p, 15.0) for p in fixed],
        "10 corrections and 4 fixed points",
    )
    base = random_pairs(6, 10.0, 20.0)
    dup = base + [base[0]]
    near_t = tuple(np.array(base[0][0]) + np.array([0.01, 0.0, 0.0]))
    near = base + [(near_t, tuple(np.array(near_t) + [0.0, 2.0, -1.0]), base[0][2])]
    for lam in (0.0, 0.1):
        add(f"dup_l{lam:g}", lam, dup, "exact duplicate pair")
        add(f"neardup_l{lam:g}", lam, near, "near duplicate 0.01 mm, other data")

    def svd_pair(name, gap, note):
        rho = 15.0
        delta = rho * math.sqrt(-math.log(1.0 - gap))
        a = (2.0, -1.0, 0.5)
        b = (a[0] + delta, a[1], a[2])
        d = (1.0, 0.5, -0.5)
        add(
            name,
            0.0,
            [
                (a, (a[0] + d[0], a[1] + d[1], a[2] + d[2]), rho),
                (b, (b[0] - d[0], b[1] - d[1], b[2] - d[2]), rho),
            ],
            note,
        )

    svd_pair("svd_window", 1.5e-3, "smallest singular value about 2.25e-6")
    svd_pair("svd_below", 6.325e-4, "smallest singular value about 4e-7")
    svd_pair("svd_above", 4.47e-3, "smallest singular value about 2e-5")
    return sets


def write_lps_image(path, size, spacing, origin_lps, direction_lps, array=None):
    import numpy as np
    import SimpleITK as sitk

    if array is None:
        img = sitk.Image([int(s) for s in size], sitk.sitkUInt8)
    else:
        img = sitk.GetImageFromArray(np.asarray(array, dtype=np.float32), isVector=True)
    img.SetSpacing([float(s) for s in spacing])
    img.SetOrigin([float(o) for o in origin_lps])
    img.SetDirection([float(v) for v in np.asarray(direction_lps).ravel()])
    sitk.WriteImage(img, str(path), True)


def grid_ras(size, spacing, origin_lps, direction_lps):
    import numpy as np
    import vtk

    f = np.diag(FLIP)
    d = f @ np.asarray(direction_lps, dtype=float)
    m = vtk.vtkMatrix4x4()
    for r in range(3):
        for c in range(3):
            m.SetElement(r, c, float(d[r, c]))
    return (
        np.asarray(size, dtype=float),
        f @ np.asarray(origin_lps, dtype=float),
        np.asarray(spacing, dtype=float),
        m,
    )


def interpolation_mode(node):
    import vtk

    fp = node.GetTransformFromParent()
    if not hasattr(fp, "GetInterpolationMode"):
        return None
    names = {
        vtk.VTK_NEAREST_INTERPOLATION: "nearest",
        vtk.VTK_LINEAR_INTERPOLATION: "linear",
        vtk.VTK_CUBIC_INTERPOLATION: "cubic",
    }
    return names.get(fp.GetInterpolationMode(), str(fp.GetInterpolationMode()))


def save_grid_node(node, path):
    import numpy as np
    import slicer
    from WarpDriveLib.Helpers import GridNodeHelper

    size, origin, spacing, dmat = GridNodeHelper.getGridDefinition(node)
    d = np.array([[dmat.GetElement(r, c) for c in range(3)] for r in range(3)])
    arr = np.array(slicer.util.arrayFromGridTransform(node), dtype=np.float64)
    f = np.diag(FLIP)
    write_lps_image(path, size, spacing, f @ origin, f @ d, arr * np.array(FLIP))
    return {
        "size": [int(v) for v in size],
        "spacing": [float(v) for v in spacing],
        "origin_lps": [float(v) for v in f @ origin],
        "interpolation_mode": interpolation_mode(node),
    }


def fiducial(points, name="harness"):
    import slicer
    import vtk

    node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", name)
    pts = vtk.vtkPoints()
    for p in points:
        pts.InsertNextPoint(*p)
    node.SetControlPointPositionsWorld(pts)
    return node


def positions(node):
    import vtk

    pts = vtk.vtkPoints()
    node.GetControlPointPositionsWorld(pts)
    return [list(pts.GetPoint(i)) for i in range(pts.GetNumberOfPoints())]


def through_node(points, transform):
    import slicer

    node = fiducial(points)
    node.ApplyTransform(transform)
    out = positions(node)
    slicer.mrmlScene.RemoveNode(node)
    return out


def case_rbf(out: Path):
    import numpy as np
    import SimpleITK as sitk
    import slicer

    size = (12, 12, 12)
    spacing = (5.0, 5.0, 5.0)
    origin = (-27.5, -27.5, -27.5)
    direction = np.eye(3)
    cases = []
    exe = slicer.modules.fiducialregistrationvariablerbf.path
    launcher = Path(sys.executable).parents[1] / Path(LAUNCHER).name
    for s in rbf_sets():
        name = s["name"]
        ref = out / f"{name}_reference.nii.gz"
        write_lps_image(ref, size, spacing, origin, direction)
        nrrd = out / f"{name}_field.nrrd"
        argv = [str(launcher), "--launch", exe]
        for p in s["fixed"]:
            argv += ["--fixedFiducials", ",".join(repr(v) for v in p)]
        for p in s["moving"]:
            argv += ["--movingFiducials", ",".join(repr(v) for v in p)]
        argv += ["--rbfradius", ",".join(repr(v) for v in s["radii"])]
        argv += ["--stiffness", repr(s["stiffness"])]
        argv += ["--outputDisplacementField", str(nrrd), str(ref)]
        t0 = time.perf_counter()
        run = subprocess.run(argv, check=False, capture_output=True, text=True)
        seconds = time.perf_counter() - t0
        if run.returncode != 0 or not nrrd.exists():
            raise RuntimeError(f"{name}: {run.returncode} {run.stdout} {run.stderr}")
        field = out / f"{name}_field.nii.gz"
        sitk.WriteImage(sitk.ReadImage(str(nrrd)), str(field), True)
        nrrd.unlink()
        ref.unlink()
        s["grid"] = {
            "size": list(size),
            "spacing": list(spacing),
            "origin_lps": list(origin),
        }
        s["field"] = field.name
        s["seconds"] = round(seconds, 3)
        cases.append(s)
    return {"invocation": "direct CLI, LPS points as text", "cases": cases}


def interaction_volume(size, origin_ras, spacing, dmat):
    import numpy as np
    from WarpDriveLib.Helpers import GridNodeHelper

    return GridNodeHelper.emptyVolume(
        np.asarray(size).astype(int), origin_ras, np.ones(3) * spacing, dmat
    )


def compute_warp(src, tgt, radii_text, stiffness, aux, output):
    import WarpDrive

    return WarpDrive.WarpDriveLogic().computeWarp(
        aux, output, src, tgt, radii_text, stiffness, wait_for_completion=True
    )


def sample_points(rng, lo_lps, extent, n, margin):
    import numpy as np

    lo = np.asarray(lo_lps, dtype=float)
    pts = []
    for _ in range(n):
        u = rng.uniform(-margin, 1.0 + margin, 3)
        q = lo + u * np.asarray(extent, dtype=float)
        pts.append([-float(q[0]), -float(q[1]), float(q[2])])
    return pts


def small_grid():
    import numpy as np

    return grid_ras((20, 20, 20), (2.0, 2.0, 2.0), (-19.0, -19.0, -19.0), np.eye(3))


def case_rbf_node(out: Path):
    import numpy as np
    import slicer

    size, origin, _spacing, dmat = small_grid()
    aux = interaction_volume(size, origin, 2.0, dmat)
    targets = [
        [1.234567891, -2.718281828, 3.141592653],
        [-6.022140761, 4.669201609, -1.414213562],
        [7.389056099, 0.577215664, 5.123456789],
        [-3.333333333, -7.777777777, 2.222222222],
    ]
    shifts = [[2.5, -1.25, 0.75], [-1.5, 2.0, 1.0], [0.5, 0.5, -2.0], [3.0, 0.0, 0.0]]
    sources = [[t[i] + d[i] for i in range(3)] for t, d in zip(targets, shifts)]
    radii = ["15.0", "15.0", "7.25", "12.5"]
    tgt = fiducial(targets, "target")
    src = fiducial(sources, "source")
    for i, r in enumerate(radii):
        tgt.SetNthControlPointDescription(i, r)
    tgt.SetNthControlPointSelected(3, False)
    src.SetNthControlPointSelected(3, False)
    selected = ",".join(r for i, r in enumerate(radii) if i != 3)
    output = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLGridTransformNode")
    t0 = time.perf_counter()
    compute_warp(src, tgt, selected, 0.1, aux, output)
    seconds = time.perf_counter() - t0
    grid = save_grid_node(output, out / "field.nii.gz")
    rng = np.random.default_rng(SEED + 1)
    pts = sample_points(rng, (-19.0, -19.0, -19.0), (38, 38, 38), 60, 0.05)
    pts += [list(t) for t in targets]
    return {
        "stiffness": 0.1,
        "targets_ras": targets,
        "sources_ras": sources,
        "radii_text": radii,
        "selected": [True, True, True, False],
        "field": "field.nii.gz",
        "grid": grid,
        "points_ras": pts,
        "from_parent_ras": through_node(pts, output.GetTransformFromParent()),
        "to_parent_ras": through_node(pts, output.GetTransformToParent()),
        "seconds": round(seconds, 3),
    }


def case_grid(out: Path):
    import numpy as np
    import slicer
    from WarpDriveLib.Helpers import GridNodeHelper
    from WarpDriveLib.Tools.SmudgeTool import SmudgeToolEffect

    size, origin, spacing, dmat = small_grid()
    node = GridNodeHelper.emptyGridTransform(size.astype(int), origin, spacing, dmat)
    arr = slicer.util.array(node.GetID())
    rng = np.random.default_rng(SEED + 2)
    kk, jj, ii = np.meshgrid(
        np.arange(arr.shape[0]),
        np.arange(arr.shape[1]),
        np.arange(arr.shape[2]),
        indexing="ij",
    )
    r2 = (ii - 10.0) ** 2 + (jj - 9.0) ** 2 + (kk - 11.0) ** 2
    bump = np.exp(-r2 / (2.0 * 3.0**2))
    arr[..., 0] = 2.5 * bump
    arr[..., 1] = -1.5 * bump
    arr[..., 2] = 1.0 * bump
    arr += rng.normal(scale=0.15, size=arr.shape)
    node.Modified()
    saved = save_grid_node(node, out / "field.nii.gz")
    lo = (-19.0, -19.0, -19.0)
    pts = sample_points(rng, lo, (38, 38, 38), 80, 0.0)
    pts += sample_points(rng, lo, (38, 38, 38), 20, 0.15)
    pts += [[19.0 - 2.0 * i, 19.0 - 2.0 * i, -19.0 + 2.0 * i] for i in range(0, 20, 3)]
    spheres = {}
    for r in (0, 1, 2, 7, 8):
        with np.errstate(all="ignore"):
            sph = SmudgeToolEffect.createSphere(None, r)
        spheres[str(r)] = [float(v) if np.isfinite(v) else None for v in sph.ravel()]
    return {
        "made_by": "GridNodeHelper.emptyGridTransform (the grid of the smudge tool)",
        "field": "field.nii.gz",
        "grid": saved,
        "points_ras": pts,
        "from_parent_ras": through_node(pts, node.GetTransformFromParent()),
        "to_parent_ras": through_node(pts, node.GetTransformToParent()),
        "spheres": spheres,
    }


def polylines():
    import numpy as np

    rng = np.random.default_rng(SEED + 3)
    out = {
        "straight": [
            [0.0, 0.0, 0.0],
            [1.3, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [6.1, 0.0, 0.0],
            [10.3, 0.0, 0.0],
        ],
        "zigzag": [[2.0 * i, 3.0 * (i % 2), 0.0] for i in range(8)],
        "short": [[0.0, 0.0, 0.0], [0.7, 0.0, 0.0]],
        "pair": [[0.0, 0.0, 0.0], [3.4, 0.0, 0.0]],
    }
    arc = []
    a = 0.0
    while a < math.pi / 2:
        arc.append([12.0 * math.cos(a), 12.0 * math.sin(a), 0.0])
        a += float(rng.uniform(0.02, 0.09))
    out["arc"] = arc
    p = np.zeros(3)
    mouse = [[0.0, 0.0, 0.0]]
    for _ in range(40):
        p = p + np.array([rng.uniform(0.3, 2.0), rng.uniform(-0.8, 0.8), 0.0])
        mouse.append([float(v) for v in p])
    out["mouse"] = mouse
    return out


def case_curve(out: Path):
    import slicer
    import vtk
    from WarpDriveLib.Effects.DrawEffect import AbstractDrawEffect
    from WarpDriveLib.Tools.DrawTool import DrawToolEffect
    from WarpDriveLib.Tools.SmudgeTool import SmudgeToolEffect

    probe = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsCurveNode")
    defaults = {
        "curve_type": probe.GetCurveTypeAsString(probe.GetCurveType()),
        "points_per_segment": probe.GetNumberOfPointsPerInterpolatingSegment(),
    }
    slicer.mrmlScene.RemoveNode(probe)
    cases = []
    for name, pts in polylines().items():
        smudge = SimpleNamespace(interactionPoints=vtk.vtkPoints())
        for p in pts:
            smudge.interactionPoints.InsertNextPoint(*p)
        SmudgeToolEffect.resamplePoints(smudge)
        ip = smudge.interactionPoints
        smudged = [list(ip.GetPoint(i)) for i in range(ip.GetNumberOfPoints())]
        drawn = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsCurveNode")
        effect = SimpleNamespace(drawnCurveNode=drawn)
        for p in pts:
            AbstractDrawEffect.addPoint(effect, p)
        effect.curveToFiducial = lambda c: DrawToolEffect.curveToFiducial(None, c)
        line = positions(drawn)
        sources = DrawToolEffect.getFiducialFromDrawing(effect, 1)
        following = {}
        for k in (2, 7, 23):
            node = DrawToolEffect.getFiducialFromDrawing(effect, 1, k)
            following[str(k)] = None if node is None else positions(node)
        cases.append(
            {
                "name": name,
                "input_ras": pts,
                "smudge_resampled": smudged,
                "drawn_line": line,
                "draw_sources": None if sources is None else positions(sources),
                "following": following,
            }
        )
    lengths = {}
    for length in STRAIGHT_LENGTHS:
        probe = SimpleNamespace(interactionPoints=vtk.vtkPoints())
        probe.interactionPoints.InsertNextPoint(0.0, 0.0, 0.0)
        probe.interactionPoints.InsertNextPoint(length, 0.0, 0.0)
        SmudgeToolEffect.resamplePoints(probe)
        ip = probe.interactionPoints
        lengths[repr(length)] = [
            ip.GetPoint(i)[0] for i in range(ip.GetNumberOfPoints())
        ]
    return {"defaults": defaults, "cases": cases, "straight_lengths": lengths}


def base_pair_definition():
    rot = math.radians(5.0)
    rz = [
        [math.cos(rot), -math.sin(rot), 0.0],
        [math.sin(rot), math.cos(rot), 0.0],
        [0.0, 0.0, 1.0],
    ]
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    return {
        "template": {
            "size": [30, 30, 30],
            "spacing": [1.6] * 3,
            "origin_lps": [-23.2] * 3,
            "direction_lps": eye,
        },
        "native": {"size": [28, 28, 28], "spacing": [1.75] * 3, "direction_lps": rz},
        "affine": [[0.03, 0.01, 0.0], [-0.01, 0.02, 0.01], [0.0, 0.01, -0.02]],
        "offset": [1.5, -1.0, 2.0],
        "waves": "f += (2 sin(2 pi y1 / 50), 1.5 sin(2 pi y2 / 45 + 0.3), "
        "sin(2 pi y0 / 55 + 0.7)), LPS mm",
    }


def base_displacement(points, d):
    import numpy as np

    y = np.asarray(points, dtype=float)
    f = y @ np.asarray(d["affine"]).T + np.asarray(d["offset"])
    f[..., 0] += 2.0 * np.sin(2 * math.pi * y[..., 1] / 50.0)
    f[..., 1] += 1.5 * np.sin(2 * math.pi * y[..., 2] / 45.0 + 0.3)
    f[..., 2] += 1.0 * np.sin(2 * math.pi * y[..., 0] / 55.0 + 0.7)
    return f


def grid_points(size, spacing, origin, direction):
    import numpy as np

    kk, jj, ii = np.meshgrid(*(np.arange(n) for n in size[::-1]), indexing="ij")
    idx = np.stack([ii, jj, kk], axis=-1).astype(float) * np.asarray(spacing)
    return idx @ np.asarray(direction).T + np.asarray(origin)


def write_base_pair(out: Path):
    import numpy as np

    d = base_pair_definition()
    t = d["template"]
    y = grid_points(t["size"], t["spacing"], t["origin_lps"], t["direction_lps"])
    fwd = base_displacement(y, d)
    n = d["native"]
    rz = np.asarray(n["direction_lps"])
    half = (np.asarray(n["size"]) - 1) / 2.0 * np.asarray(n["spacing"])
    n["origin_lps"] = [float(v) for v in np.asarray(d["offset"]) - rz @ half]
    x = grid_points(n["size"], n["spacing"], n["origin_lps"], rz)
    yy = x.copy()
    for _ in range(200):
        yy = x - base_displacement(yy, d)
    inv = yy - x
    tsz, tsp, tor, tdir = t["size"], t["spacing"], t["origin_lps"], t["direction_lps"]
    nsz, nsp, nor = n["size"], n["spacing"], n["origin_lps"]
    write_lps_image(out / "base_forward.nii.gz", tsz, tsp, tor, tdir, fwd)
    write_lps_image(out / "base_inverse.nii.gz", nsz, nsp, nor, rz, inv)
    write_lps_image(out / "template_ref.nii.gz", tsz, tsp, tor, tdir)
    write_lps_image(out / "native_ref.nii.gz", nsz, nsp, nor, rz)
    return d


def session_corrections():
    return [
        {
            "name": "point_1",
            "radius": "12.0",
            "pairs": [([4.0, 2.0, 0.0], [2.0, 3.0, -1.0])],
        },
        {
            "name": "Shrink_1",
            "radius": "10.0",
            "pairs": ring_pairs((-5.0, 2.0), 10.0, 0.25, 4.0),
        },
        {
            "name": "point_2",
            "radius": "15.0",
            "pairs": [([6.0, -4.0, 5.0], [4.5, -6.0, 3.0])],
        },
    ]


def session_lists():
    src, tgt, radii, names = [], [], [], []
    for c in session_corrections():
        for s, t in c["pairs"]:
            src.append(s)
            tgt.append(t)
            radii.append(c["radius"])
            names.append(c["name"])
    fixed = [-8.0, -6.0, 3.0]
    src.append(fixed)
    tgt.append(fixed)
    radii.append("15.0")
    names.append("fixed point_1")
    return src, tgt, radii, names


def case_bake(out: Path):
    import numpy as np
    import qt
    import slicer
    from WarpDriveLib.Helpers import GridNodeHelper, LeadDBSCall

    d = write_base_pair(out)
    for f in ("forward", "inverse"):
        shutil.copyfile(out / f"base_{f}.nii.gz", out / f"baked_{f}.nii.gz")
    forward_node = slicer.util.loadTransform(str(out / "base_forward.nii.gz"))
    size, origin, spacing, dmat = GridNodeHelper.getGridDefinition(forward_node)
    user = np.ones(3) * 2.0
    aux = GridNodeHelper.emptyVolume(
        (size * (spacing / user)).astype(int), origin, user, dmat
    )
    src, tgt, radii, names = session_lists()
    s_node, t_node = fiducial(src, "source"), fiducial(tgt, "target")
    for i, r in enumerate(radii):
        t_node.SetNthControlPointDescription(i, r)
    output = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLGridTransformNode")
    compute_warp(s_node, t_node, ",".join(radii), 0.1, aux, output)
    corr = save_grid_node(output, out / "correction.nii.gz")
    result = {
        "base": d,
        "stiffness": 0.1,
        "field_spacing": 2.0,
        "names": names,
        "sources_ras": src,
        "targets_ras": tgt,
        "radii_text": radii,
        "correction": corr,
        "loaded_forward_interpolation_mode": interpolation_mode(forward_node),
        "files": [
            "base_forward.nii.gz",
            "base_inverse.nii.gz",
            "correction.nii.gz",
            "baked_forward.nii.gz",
            "baked_inverse.nii.gz",
        ],
    }
    warpdrive_dir = out / "sub-harness" / "warpdrive"
    warpdrive_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    def finished(caller, event):
        status = caller.GetStatus()
        if status in (caller.CompletedWithErrors, caller.Cancelled):
            fail(
                out,
                f"inverse CompositeToGridTransform ended: {caller.GetStatusString()}",
            )
        if status != caller.Completed or "seconds" in result:
            return
        done = False
        try:
            result["seconds"] = round(time.perf_counter() - t0, 3)
            write_result(out, result)
            done = True
        finally:
            if not done:
                fail(out)

    LeadDBSCall.applyChanges(
        output.GetID(),
        str(out / "native_ref.nii.gz"),
        str(out / "template_ref.nii.gz"),
        str(out / "baked_forward.nii.gz"),
        str(out / "baked_inverse.nii.gz"),
        str(warpdrive_dir),
        False,
    )
    inverse_cli = slicer.mrmlScene.GetFirstNodeByName("inverseCompositeToGrid")
    if inverse_cli is None:
        raise RuntimeError("applyChanges created no inverse CompositeToGridTransform")
    inverse_cli.AddObserver("ModifiedEvent", finished)
    qt.QApplication.processEvents()


def case_frame(out: Path):
    import slicer
    from WarpDriveLib.Widgets.Toolbar import reducedToolbar

    d = write_base_pair(out)
    src, tgt, radii, names = session_lists()
    s_node, t_node = fiducial(src, "source"), fiducial(tgt, "target")
    inverse = slicer.util.loadTransform(str(out / "base_inverse.nii.gz"))
    reducedToolbar.invertSourceTargetNodes(None, s_node, t_node, inverse)
    native = {"sources_ras": positions(s_node), "targets_ras": positions(t_node)}
    forward = slicer.util.loadTransform(str(out / "base_forward.nii.gz"))
    reducedToolbar.invertSourceTargetNodes(None, s_node, t_node, forward)
    back = {"sources_ras": positions(s_node), "targets_ras": positions(t_node)}
    for f in ("template_ref", "native_ref"):
        (out / f"{f}.nii.gz").unlink()
    return {
        "base": d,
        "names": names,
        "radii_text": radii,
        "template": {"sources_ras": src, "targets_ras": tgt},
        "native": native,
        "back": back,
        "loaded_interpolation_modes": {
            "inverse": interpolation_mode(inverse),
            "forward": interpolation_mode(forward),
        },
        "files": ["base_forward.nii.gz", "base_inverse.nii.gz"],
    }


def case_session(out: Path):
    import slicer
    import WarpDrive
    from WarpDriveLib.Effects.PointerEffect import AbstractPointerEffect
    from WarpDriveLib.Helpers import GridNodeHelper

    size, origin, spacing, dmat = small_grid()
    n = size.astype(int)
    input_node = GridNodeHelper.emptyGridTransform(n, origin, spacing, dmat)
    logic = WarpDrive.WarpDriveLogic()
    param = logic.getParameterNode()
    logic.setDefaultParameters(param)
    sources = fiducial([], "SourceFiducial")
    targets = fiducial([], "TargetFiducial")
    output = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLGridTransformNode")
    GridNodeHelper.emptyGridTransform(n, origin, spacing, dmat, output)
    param.SetNodeReferenceID("InputNode", input_node.GetID())
    param.SetNodeReferenceID("SourceFiducial", sources.GetID())
    param.SetNodeReferenceID("TargetFiducial", targets.GetID())
    param.SetNodeReferenceID("OutputGridTransform", output.GetID())
    param.SetParameter("Spacing", "2.0")
    param.SetParameter("Stiffness", "0.1")
    effect = SimpleNamespace(parameterNode=param)
    effect.setFiducialNodeAs = lambda kind, frm, name, radius: (
        AbstractPointerEffect.setFiducialNodeAs(effect, kind, frm, name, radius)
    )
    effect.modifyPreviousCorrections = lambda s, t: (
        AbstractPointerEffect.modifyPreviousCorrections(effect, s, t)
    )
    smudge = [
        ([1.0 + 0.5 * k, -3.0, 2.0], [1.5 + 0.5 * k, -2.0, 2.0]) for k in range(9)
    ]
    steps = [
        ("point_1", "12.0", "0", [([4.0, 2.0, 0.0], [2.0, 3.0, -1.0])]),
        ("Shrink_1", "10.0", "0", ring_pairs((-5.0, 2.0), 10.0, 0.25, 4.0)),
        ("point_2", "15.0", "1", [([6.0, -4.0, 5.0], [4.5, -6.0, 3.0])]),
        ("smudge_1", "8.0", "0", smudge),
    ]
    log = []
    aux = interaction_volume(size, origin, 2.0, dmat)
    for name, radius, modifiable, pairs in steps:
        param.SetParameter("Radius", radius)
        param.SetParameter("ModifiableCorrections", modifiable)
        s_new = fiducial([p[0] for p in pairs], name)
        t_new = fiducial([p[1] for p in pairs], name)
        AbstractPointerEffect.applyCorrection(effect, s_new, t_new)
        count = targets.GetNumberOfControlPoints()
        radii = [targets.GetNthControlPointDescription(i) for i in range(count)]
        compute_warp(sources, targets, ",".join(radii), 0.1, aux, output)
        field = f"field_after_{name}.nii.gz"
        saved = save_grid_node(output, out / field)
        log.append(
            {
                "name": name,
                "radius_text": radius,
                "modifiable": modifiable == "1",
                "new_sources_ras": [p[0] for p in pairs],
                "new_targets_ras": [p[1] for p in pairs],
                "sources_ras": positions(sources),
                "targets_ras": positions(targets),
                "labels": [targets.GetNthControlPointLabel(i) for i in range(count)],
                "radii_text": radii,
                "field_after": field,
                "interpolation_mode": saved["interpolation_mode"],
            }
        )
    return {
        "grid": {"size": [20, 20, 20], "spacing": [2.0] * 3, "origin_lps": [-19.0] * 3},
        "stiffness": 0.1,
        "steps": log,
    }


TOOLS_MM_PER_PIXEL = 0.25


def tools_grid():
    import numpy as np

    return grid_ras((20, 20, 20), (2.0, 2.0, 2.0), (-19.0, -19.0, -19.0), np.eye(3))


def slice_matrix(widget):
    m = widget.mrmlSliceNode().GetSliceToRAS()
    return [[m.GetElement(r, c) for c in range(4)] for r in range(4)]


def ras_of(widget, xy):
    m = widget.mrmlSliceNode().GetXYToRAS()
    return list(m.MultiplyPoint((float(xy[0]), float(xy[1]), 0.0, 1.0))[:3])


def xy_of(widget, ras):
    import vtk

    m = vtk.vtkMatrix4x4()
    m.DeepCopy(widget.mrmlSliceNode().GetXYToRAS())
    m.Invert()
    x, y, _, _ = m.MultiplyPoint((float(ras[0]), float(ras[1]), float(ras[2]), 1.0))
    return round(x), round(y)


def set_view(name, orientation, offset):
    import slicer

    w = slicer.app.layoutManager().sliceWidget(name)
    node = w.mrmlSliceNode()
    node.SetOrientation(orientation)
    dims = node.GetDimensions()
    node.SetFieldOfView(
        dims[0] * TOOLS_MM_PER_PIXEL,
        dims[1] * TOOLS_MM_PER_PIXEL,
        node.GetFieldOfView()[2],
    )
    node.SetXYZOrigin(0.0, 0.0, 0.0)
    w.sliceLogic().SetSliceOffset(offset)
    slicer.app.processEvents()
    return w


def send(widget, event, xy, log):
    import vtk

    inter = widget.sliceView().interactorStyle().GetInteractor()
    inter.SetEventPosition(int(xy[0]), int(xy[1]))
    inter.InvokeEvent(getattr(vtk.vtkCommand, event))
    log.append(
        {"event": event, "xy": [int(xy[0]), int(xy[1])], "ras": ras_of(widget, xy)}
    )


def press_path(widget, xys, log):
    send(widget, "MouseMoveEvent", xys[0], log)
    send(widget, "LeftButtonPressEvent", xys[0], log)
    for xy in xys[1:]:
        send(widget, "MouseMoveEvent", xy, log)
    send(widget, "LeftButtonReleaseEvent", xys[-1], log)


def click(widget, xy, log):
    send(widget, "MouseMoveEvent", xy, log)
    send(widget, "LeftButtonPressEvent", xy, log)
    send(widget, "LeftButtonReleaseEvent", xy, log)


def pixel_line(widget, a_ras, step, count):
    x0, y0 = xy_of(widget, a_ras)
    return [(x0 + step[0] * k, y0 + step[1] * k) for k in range(count)]


def tool_button(ui, name):
    import qt

    buttons = [c for c in ui.toolsFrame.children() if isinstance(c, qt.QToolButton)]
    order = ["None", "Smudge", "Draw", "PointToPoint", "ShrinkExpand"]
    return buttons[order.index(name)]


def wait_update(param, before):
    import slicer

    deadline = CASE_SETTINGS["started"] + CASE_SETTINGS["timeout"] - 10.0
    seen = False
    while time.time() < deadline:
        slicer.app.processEvents()
        for n in slicer.util.getNodesByClass("vtkMRMLCommandLineModuleNode"):
            if n.GetID() in before:
                continue
            if n.GetStatus() in (n.CompletedWithErrors, n.Cancelled):
                raise RuntimeError(f"auto update ended: {n.GetStatusString()}")
            if n.GetStatus() == n.Completed:
                seen = True
        if seen and param.GetParameter("Running") == "false":
            pump(0.3)
            return
        time.sleep(0.02)
    raise RuntimeError("the auto update of WarpDrive did not finish")


def ellipsoid_model(name, centre, radii):
    import slicer
    import vtk

    sphere = vtk.vtkSphereSource()
    sphere.SetThetaResolution(48)
    sphere.SetPhiResolution(48)
    sphere.SetRadius(1.0)
    t = vtk.vtkTransform()
    t.Translate(*centre)
    t.Scale(*radii)
    f = vtk.vtkTransformPolyDataFilter()
    f.SetTransform(t)
    f.SetInputConnection(sphere.GetOutputPort())
    f.Update()
    model = slicer.modules.models.logic().AddModel(f.GetOutput())
    model.SetName(name)
    model.GetDisplayNode().SetVisibility(True)
    model.GetDisplayNode().SetVisibility2D(True)
    return model


def mesh_of(model_node):
    import vtk

    pd = model_node.GetPolyData()
    ids = vtk.vtkIdList()
    cells = []
    for c in range(pd.GetNumberOfCells()):
        pd.GetCellPoints(c, ids)
        cells.append([int(ids.GetId(k)) for k in range(ids.GetNumberOfIds())])
    return {
        "points_ras": [list(pd.GetPoint(i)) for i in range(pd.GetNumberOfPoints())],
        "cells": cells,
    }


def fiducial_state(param):
    s = param.GetNodeReference("SourceFiducial")
    t = param.GetNodeReference("TargetFiducial")
    n = t.GetNumberOfControlPoints()
    return {
        "sources_ras": positions(s),
        "targets_ras": positions(t),
        "labels": [t.GetNthControlPointLabel(i) for i in range(n)],
        "radii_text": [t.GetNthControlPointDescription(i) for i in range(n)],
        "selected": [bool(t.GetNthControlPointSelected(i)) for i in range(n)],
    }


def case_tools(out: Path):
    import qt
    import slicer
    import WarpDrive
    from WarpDriveLib.Helpers import GridNodeHelper
    from WarpDriveLib.Widgets.ToolWidget import AbstractToolWidget

    slicer.util.mainWindow().hide()
    size, origin, spacing, dmat = tools_grid()
    n = size.astype(int)
    input_node = GridNodeHelper.emptyGridTransform(n, origin, spacing, dmat)
    input_node.SetName("automatic")
    sources = fiducial([], "SourceFiducial")
    targets = fiducial([], "TargetFiducial")
    output = slicer.mrmlScene.AddNewNodeByClass(
        "vtkMRMLGridTransformNode", "correction"
    )
    GridNodeHelper.emptyGridTransform(n, origin, spacing, dmat, output)
    slicer.util.selectModule("WarpDrive")
    pump(1.0)
    widget = slicer.modules.WarpDriveWidget
    widget.ui.autoUpdateCheckBox.checked = True
    widget.ui.spacingSameAsInputCheckBox.checked = False
    logic = WarpDrive.WarpDriveLogic()
    param = logic.getParameterNode()
    logic.setDefaultParameters(param)
    param.SetNodeReferenceID("InputNode", input_node.GetID())
    param.SetNodeReferenceID("SourceFiducial", sources.GetID())
    param.SetNodeReferenceID("TargetFiducial", targets.GetID())
    param.SetNodeReferenceID("OutputGridTransform", output.GetID())
    param.SetParameter("Spacing", "2.0")
    param.SetParameter("Stiffness", "0.1")
    param.SetParameter("ModifiableCorrections", "0")
    pump(0.5)
    z_axial = 1.0
    red = set_view("Red", "Axial", z_axial)
    yellow = set_view("Yellow", "Sagittal", -3.0)
    green = set_view("Green", "Coronal", 2.0)
    views = {"Red": red, "Yellow": yellow, "Green": green}
    ellipsoid_model("structure_a", (10.0, 12.0, -9.0), (5.0, 3.5, 4.0))
    ellipsoid_model("structure_b", (-9.0, -11.0, -8.5), (4.0, 5.0, 4.5))
    pump(0.5)
    steps = []

    def run_step(name, tool, view, radius, act, params=None, offset=None):
        if offset is not None:
            views[view] = set_view(
                view, views[view].mrmlSliceNode().GetOrientation(), offset
            )
        param.SetParameter("Radius", radius)
        for k, v in (params or {}).items():
            param.SetParameter(k, v)
        pump(0.2)
        if tool is not None:
            button = tool_button(widget.ui, tool)
            if not button.checked:
                button.click()
            pump(0.3)
        before = cli_node_ids()
        log = []
        extra = act(views[view], log) or {}
        wait_update(param, before)
        field = f"field_after_{name}.nii.gz"
        saved = save_grid_node(output, out / field)
        entry = {
            "name": name,
            "tool": tool,
            "view": view,
            "slice_to_ras": slice_matrix(views[view]),
            "slice_offset": views[view].sliceLogic().GetSliceOffset(),
            "radius_text": param.GetParameter("Radius"),
            "params": params or {},
            "events": log,
            "field_after": field,
            "interpolation_mode": saved["interpolation_mode"],
        }
        entry.update(extra)
        entry.update(fiducial_state(param))
        steps.append(entry)

    def point(src, tgt):
        def act(w, log):
            click(w, xy_of(w, src), log)
            send(w, "MouseMoveEvent", xy_of(w, tgt), log)
            click(w, xy_of(w, tgt), log)

        return act

    def centre(c):
        def act(w, log):
            click(w, xy_of(w, c), log)

        return act

    def path(a, step, count):
        def act(w, log):
            press_path(w, pixel_line(w, a, step, count), log)

        return act

    def two_lines(a, sa, na, b, sb, nb):
        def act(w, log):
            press_path(w, pixel_line(w, a, sa, na), log)
            pump(0.2)
            press_path(w, pixel_line(w, b, sb, nb), log)

        return act

    def to_model(a, step, count):
        def act(w, log):
            press_path(w, pixel_line(w, a, step, count), log)
            first = log[1]["ras"]
            effect = next(
                e for e in AbstractToolWidget.toolEffect if e.sliceWidget is w
            )
            sliced, original = effect.sliceClosestModel(first)
            mesh = mesh_of(sliced) if sliced else None
            name = original.GetName() if original else None
            if sliced:
                slicer.mrmlScene.RemoveNode(sliced)
            return {"cut_mesh": mesh, "model": name}

        return act

    def fixed_point(p):
        def act(w, log):
            AbstractToolWidget.cleanEffects()
            tool_button(widget.ui, "None").click()
            pump(0.3)
            widget.correctionsManager.onAddButton()
            pump(0.3)
            click(w, xy_of(w, p), log)
            pump(0.3)

        return act

    run_step(
        "point_1",
        "PointToPoint",
        "Red",
        "12.00",
        point((4.0, 2.0, 0.0), (2.0, 3.0, 0.0)),
    )
    run_step(
        "Shrink_1",
        "ShrinkExpand",
        "Red",
        "5.00",
        centre((-9.0, 9.0, 0.0)),
        {"ShrinkExpandMode": "Shrink", "ShrinkExpandAmmount": "25"},
    )
    run_step(
        "point_2",
        "PointToPoint",
        "Yellow",
        "15.00",
        point((-3.0, -4.0, 5.0), (-3.0, -6.0, 3.0)),
        {"ModifiableCorrections": "1"},
    )
    param.SetParameter("ModifiableCorrections", "0")
    run_step(
        "Expand_1",
        "ShrinkExpand",
        "Green",
        "6.00",
        centre((8.0, 2.0, -10.0)),
        {"ShrinkExpandMode": "Expand", "ShrinkExpandAmmount": "40"},
    )
    run_step(
        "drawing_1",
        "Draw",
        "Red",
        "10.00",
        two_lines((-10.0, -8.0, 0.0), (0, 2), 13, (-8.5, -8.0, 0.0), (0, 2), 13),
        {"DrawMode": "To Following Line"},
        12.0,
    )
    run_step(
        "to_model",
        "Draw",
        "Red",
        "12.00",
        to_model((3.5, 10.5, 0.0), (0, 2), 7),
        {"DrawMode": "To Nearest Model"},
        -9.0,
    )
    run_step(
        "from_model",
        "Draw",
        "Red",
        "9.00",
        to_model((-14.5, -12.5, 0.0), (0, 2), 7),
        {"DrawMode": "From Nearest Model"},
        -9.0,
    )
    run_step(
        "fixed", None, "Red", "6.00", fixed_point((14.0, -14.0, 0.0)), None, z_axial
    )
    run_step("smudge_1", "Smudge", "Red", "8.00", path((1.0, -3.0, 0.0), (2, 0), 9))
    qt.QApplication.processEvents()
    return {
        "grid": {"size": [20, 20, 20], "spacing": [2.0] * 3, "origin_lps": [-19.0] * 3},
        "stiffness": 0.1,
        "field_spacing": 2.0,
        "mm_per_pixel": TOOLS_MM_PER_PIXEL,
        "steps": steps,
        "harness": harness_revision(),
    }


REPLAY_THALAMUS_RAS = (13.0, -18.0, 4.0)
REPLAY_ATLAS = "resources/atlases/leaddbs/DISTAL Minimal (Ewert 2017)"
REPLAY_LINK_BYTES = 1 << 20
REPLAY_MIN_FREE_BYTES = 6_000_000_000


def case_replay(out: Path):
    import numpy as np
    import qt
    import slicer
    from WarpDriveLib.Helpers import GridNodeHelper, LeadDBSCall

    spec = json.loads((out / "replay_input.json").read_text(encoding="utf-8"))
    forward_node = slicer.util.loadTransform(spec["forward"])
    size, origin, spacing, dmat = GridNodeHelper.getGridDefinition(forward_node)
    user = np.ones(3) * spec["field_spacing"]
    isize = (size * (spacing / user)).astype(int)
    aux = GridNodeHelper.emptyVolume(isize, origin, user, dmat)
    loaded_mode = interpolation_mode(forward_node)
    slicer.mrmlScene.RemoveNode(forward_node)
    src = slicer.util.loadMarkups(spec["source"])
    tgt = slicer.util.loadMarkups(spec["target"])
    n = tgt.GetNumberOfControlPoints()
    radii = [
        tgt.GetNthControlPointDescription(i)
        for i in range(n)
        if tgt.GetNthControlPointSelected(i)
    ]
    output = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLGridTransformNode")
    t0 = time.perf_counter()
    compute_warp(src, tgt, ",".join(radii), spec["stiffness"], aux, output)
    fit_seconds = time.perf_counter() - t0
    LeadDBSCall.saveSourceTarget(spec["markups_dir"], src, tgt)
    to_parent = output.GetTransformToParent()
    result = {
        "probe_to_parent_ras": [
            list(to_parent.TransformPoint(p)) for p in spec["probe_ras"]
        ],
        "sources_ras": positions(src),
        "targets_ras": positions(tgt),
        "labels": [tgt.GetNthControlPointLabel(i) for i in range(n)],
        "radii_text": radii,
        "fit_seconds": round(fit_seconds, 3),
        "interaction_grid": {
            "size": [int(v) for v in isize],
            "spacing": [float(v) for v in user],
        },
        "loaded_forward_interpolation_mode": loaded_mode,
    }
    warpdrive_dir = Path(spec["warpdrive_dir"])
    warpdrive_dir.mkdir(parents=True, exist_ok=True)
    t1 = time.perf_counter()

    def finished(caller, event):
        status = caller.GetStatus()
        if status in (caller.CompletedWithErrors, caller.Cancelled):
            fail(
                out,
                f"inverse CompositeToGridTransform ended: {caller.GetStatusString()}",
            )
        if status != caller.Completed or "bake_seconds" in result:
            return
        done = False
        try:
            result["bake_seconds"] = round(time.perf_counter() - t1, 3)
            write_result(out, result)
            done = True
        finally:
            if not done:
                fail(out)

    LeadDBSCall.applyChanges(
        output.GetID(),
        spec["native_ref"],
        spec["template_ref"],
        spec["forward"],
        spec["inverse"],
        str(warpdrive_dir),
        False,
    )
    inverse_cli = slicer.mrmlScene.GetFirstNodeByName("inverseCompositeToGrid")
    if inverse_cli is None:
        raise RuntimeError("applyChanges created no inverse CompositeToGridTransform")
    inverse_cli.AddObserver("ModifiedEvent", finished)
    qt.QApplication.processEvents()


def atlas_centroid_ras(path: Path):
    import nibabel as nib
    import numpy as np

    img = nib.load(str(path))
    data = np.asarray(img.dataobj, dtype=np.float32)
    ijk = np.argwhere(data > 0.5)
    if ijk.size == 0:
        raise RuntimeError(f"{path} holds no voxel above 0.5")
    w = data[data > 0.5][:, None]
    centre = (ijk * w).sum(axis=0) / w.sum()
    return [float(v) for v in img.affine[:3, :3] @ centre + img.affine[:3, 3]]


def replay_sites():
    atlas = REPO / REPLAY_ATLAS
    sites = []
    for hemi, sign in (("rh", 1.0), ("lh", -1.0)):
        for name in ("STN", "GPi"):
            sites.append(
                (f"{name}_{hemi}", atlas_centroid_ras(atlas / hemi / f"{name}.nii.gz"))
            )
        t = REPLAY_THALAMUS_RAS
        sites.append((f"thalamus_{hemi}", [sign * t[0], t[1], t[2]]))
    return sites


def replay_corrections(sites, sid: str):
    import zlib

    import numpy as np

    rng = np.random.default_rng([SEED, zlib.crc32(sid.encode("utf-8"))])
    out = []
    for k, (site, centre) in enumerate(sites):
        target = np.asarray(centre) + rng.uniform(-2.0, 2.0, 3)
        d = rng.normal(size=3)
        d = d / np.linalg.norm(d) * rng.uniform(1.0, 4.0)
        out.append(
            {
                "label": f"point_{k + 1}",
                "site": site,
                "radius": round(float(rng.uniform(10.0, 20.0)), 1),
                "source_ras": [float(v) for v in target + d],
                "target_ras": [float(v) for v in target],
            }
        )
    return out


def write_markups(path: Path, corrections, key: str):
    points = []
    for i, c in enumerate(corrections):
        p = c[key]
        points.append(
            {
                "id": str(i + 1),
                "label": c["label"],
                "description": f"{c['radius']:.1f}",
                "associatedNodeID": "",
                "position": [-p[0], -p[1], p[2]],
                "orientation": [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
                "selected": True,
                "locked": False,
                "visibility": True,
                "positionStatus": "defined",
            }
        )
    doc = {
        "@schema": "https://raw.githubusercontent.com/slicer/slicer/master/Modules/"
        "Loadable/Markups/Resources/Schema/markups-schema-v1.0.3.json#",
        "markups": [
            {
                "type": "Fiducial",
                "coordinateSystem": "LPS",
                "coordinateUnits": "mm",
                "locked": False,
                "fixedNumberOfControlPoints": False,
                "labelFormat": "%N-%d",
                "lastUsedControlPointNumber": len(points),
                "controlPoints": points,
                "measurements": [],
            }
        ],
    }
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")


def compress_dir(path: Path):
    if sys.platform == "win32":
        subprocess.run(
            ["compact", "/c", "/q", str(path)],
            check=False,
            capture_output=True,
            shell=True,
        )


def build_work(run_root: Path, work: Path, sid: str) -> Path:
    src = run_root / "derivatives" / "leaddbs" / f"sub-{sid}"
    dst = work / f"sub-{sid}"
    if dst.exists():
        shutil.rmtree(dst)
    for d in sorted(p for p in src.rglob("*") if p.is_dir()):
        (dst / d.relative_to(src)).mkdir(parents=True, exist_ok=True)
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.rglob("*"):
        if not f.is_file():
            continue
        target = dst / f.relative_to(src)
        if f.stat().st_size >= REPLAY_LINK_BYTES:
            os.link(f, target)
        else:
            shutil.copy2(f, target)
    method = dst / "normalization" / "log" / f"sub-{sid}_desc-normmethod.json"
    doc = json.loads(method.read_text(encoding="utf-8"))
    templates = []
    for t in doc["template"]:
        parts = Path(t).as_posix().split("/resources/", 1)
        if len(parts) != 2:
            raise RuntimeError(f"{method}: template {t} is not under resources/")
        templates.append(str(REPO / "resources" / parts[1]))
    doc["template"] = templates
    method.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return dst


def run_dbsloc(dbsloc: Path, args, log: Path) -> str:
    env = dict(os.environ)
    env["DBSLOC_REPO_ROOT"] = str(REPO)
    done = subprocess.run(
        [str(dbsloc), *args], capture_output=True, text=True, env=env, check=False
    )
    text = (done.stdout or "") + (done.stderr or "")
    with log.open("a", encoding="utf-8") as f:
        f.write(f"$ dbsloc {' '.join(args)}\n{text}\nexit {done.returncode}\n")
    if done.returncode != 0:
        raise RuntimeError(
            f"dbsloc {args[0]} {args[1]} failed ({done.returncode}):\n{text[-3000:]}"
        )
    return text


def anchor_image(sub_dir: Path) -> Path:
    for pattern in (
        "coregistration/anat/*_desc-precoreg_*.nii.gz",
        "preprocessing/anat/*_desc-preproc_T1w.nii.gz",
    ):
        found = sorted(sub_dir.glob(pattern))
        if found:
            return found[0]
    raise RuntimeError(f"no anchor image in {sub_dir}")


def dense_pair(sub_dir: Path):
    tdir = sub_dir / "normalization" / "transformations"
    fwd = sorted(tdir.glob("*_from-anchorNative_to-*_desc-ants.nii.gz"))
    inv = sorted(tdir.glob("*_to-anchorNative_desc-ants.nii.gz"))
    if len(fwd) != 1 or len(inv) != 1:
        raise RuntimeError(f"no single desc-ants pair in {tdir}")
    return fwd[0], inv[0]


class DenseField:
    def __init__(self, path: Path):
        import nibabel as nib
        import numpy as np

        img = nib.load(str(path))
        data = np.asarray(img.dataobj, dtype=np.float32)
        self.v = data.reshape(data.shape[:3] + (3,))
        if img.header.get_intent()[0] == "displacement vector":
            self.v = self.v * np.array([-1.0, -1.0, 1.0], dtype=np.float32)
        self.inv = np.linalg.inv(img.affine)

    def map_ras(self, points):
        import numpy as np

        out = []
        for p in points:
            ijk = self.inv[:3, :3] @ np.asarray(p, dtype=float) + self.inv[:3, 3]
            base = np.floor(ijk).astype(int)
            if (base < 0).any() or (base + 1 >= np.asarray(self.v.shape[:3])).any():
                raise RuntimeError(f"{p} lies outside the displacement field")
            frac = ijk - base
            v = np.zeros(3)
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        w = (
                            (frac[0] if dx else 1 - frac[0])
                            * (frac[1] if dy else 1 - frac[1])
                            * (frac[2] if dz else 1 - frac[2])
                        )
                        i, j, k = base[0] + dx, base[1] + dy, base[2] + dz
                        v += w * self.v[i, j, k].astype(float)
            q_lps = np.array([-p[0], -p[1], p[2]]) + v
            out.append([float(-q_lps[0]), float(-q_lps[1]), float(q_lps[2])])
        return out


def native_points(reco):
    out = {}
    for side, block in reco["native"].items():
        m = block["markers"]
        out[side] = {
            "head": m["head"],
            "tail": m["tail"],
            "x": m["x"],
            "y": m["y"],
            "contacts": block["coords_mm"],
        }
    return out


def map_sides(field: DenseField, sides):
    out = {}
    for side, pts_ in sides.items():
        keys = ["head", "tail", "x", "y"]
        mapped = field.map_ras([pts_[k] for k in keys] + list(pts_["contacts"]))
        out[side] = dict(zip(keys, mapped[:4], strict=True))
        out[side]["contacts"] = mapped[4:]
    return out


def template_points(reco):
    out = {}
    for side, block in reco["mni"].items():
        m = block["markers"]
        out[side] = {
            "head": m["head"],
            "tail": m["tail"],
            "x": m["x"],
            "y": m["y"],
            "contacts": block.get("coords_mm_warped") or block["coords_mm"],
            "contacts_from_markers": block["coords_mm"],
        }
    return out


def max_diff(a, b, keys=("head", "tail")):
    worst = {"markers": 0.0, "contacts": 0.0}
    for side in a:
        for k in keys:
            worst["markers"] = max(worst["markers"], math.dist(a[side][k], b[side][k]))
        for p, q in zip(a[side]["contacts"], b[side]["contacts"], strict=True):
            worst["contacts"] = max(worst["contacts"], math.dist(p, q))
    return worst


def contact_diffs(a, b):
    return [
        math.dist(p, q)
        for side in a
        for p, q in zip(a[side]["contacts"], b[side]["contacts"], strict=True)
    ]


def write_score_reco(root: Path, sid: str, reco, sides=None):
    reco = json.loads(json.dumps(reco))
    if sides is not None:
        for side, p in sides.items():
            block = reco["mni"][side]
            for k in ("head", "tail", "x", "y"):
                block["markers"][k] = p[k]
            block["coords_mm_warped"] = p["contacts"]
    d = root / "derivatives" / "leaddbs" / f"sub-{sid}" / "reconstruction"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"sub-{sid}_desc-reconstruction.json").write_text(
        json.dumps(reco, indent=1) + "\n", encoding="utf-8"
    )


def replay_subject(a, slicer: Path, sid: str, sites, log: Path):
    out = a.out / "subjects" / f"sub-{sid}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    work = a.out / "work" / "derivatives" / "leaddbs"
    work.mkdir(parents=True, exist_ok=True)
    compress_dir(a.out / "work")
    sub_dir = build_work(a.run_root, work, sid)
    reco_rel = Path("reconstruction") / f"sub-{sid}_desc-reconstruction.json"
    reco0 = json.loads((sub_dir / reco_rel).read_text(encoding="utf-8"))
    native = native_points(reco0)
    common = [str(a.run_root), sid, "--output-dir", str(work)]
    t0 = time.perf_counter()
    export_text = run_dbsloc(a.dbsloc, ["norm", "export-leaddbs", *common], log)
    export_seconds = time.perf_counter() - t0
    wd = a.out / "work" / f"wd-{sid}"
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    fwd, inv = dense_pair(sub_dir)
    wd_fwd, wd_inv = wd / fwd.name, wd / inv.name
    shutil.move(fwd, wd_fwd)
    shutil.move(inv, wd_inv)
    auto = map_sides(DenseField(wd_inv), native)
    auto_check = max_diff(auto, template_points(reco0))
    corrections = replay_corrections(sites, sid)
    for key, name in (("source_ras", "source.json"), ("target_ras", "target.json")):
        write_markups(wd / name, corrections, key)
    template_ref = REPO / TEMPLATE_REL
    native_ref = anchor_image(sub_dir)
    case_out = out / "slicer"
    case_out.mkdir(parents=True)
    spec = {
        "forward": str(wd_fwd),
        "inverse": str(wd_inv),
        "source": str(wd / "source.json"),
        "target": str(wd / "target.json"),
        "template_ref": str(template_ref),
        "native_ref": str(native_ref),
        "warpdrive_dir": str(wd / "warpdrive"),
        "markups_dir": str(wd / "saved"),
        "probe_ras": [p for side in auto.values() for p in side["contacts"]],
        "field_spacing": 2.0,
        "stiffness": 0.1,
    }
    (case_out / "replay_input.json").write_text(
        json.dumps(spec, indent=1), encoding="utf-8"
    )
    slicer_result = run_case(slicer, "replay", case_out, a.timeout, keep=True)
    warpdrive = map_sides(DenseField(wd_inv), native)
    saved = {n: (wd / "saved" / n).read_bytes() for n in ("source.json", "target.json")}
    shutil.rmtree(wd)
    wsub = sub_dir / "warpdrive"
    wsub.mkdir(parents=True, exist_ok=True)
    for name, data in saved.items():
        (wsub / name).write_bytes(data)
    (wsub / "info.json").write_text(
        json.dumps({"atlasNames": [], "inverseApplied": False}) + "\n", encoding="utf-8"
    )
    t1 = time.perf_counter()
    refine_text = run_dbsloc(a.dbsloc, ["norm", "refine", *common], log)
    refine_seconds = time.perf_counter() - t1
    for f in (sub_dir / "normalization" / "transformations").glob("*_desc-automatic_*"):
        f.unlink()
    reco1 = json.loads((sub_dir / reco_rel).read_text(encoding="utf-8"))
    ours = template_points(reco1)
    run_dbsloc(a.dbsloc, ["norm", "export-leaddbs", *common], log)
    _, inv2 = dense_pair(sub_dir)
    ours_dense = map_sides(DenseField(inv2), native)
    record = sub_dir / "warpdrive" / f"sub-{sid}_desc-refinement.json"
    shutil.copy2(record, out / record.name)
    shutil.copy2(sub_dir / reco_rel, out / "reconstruction_refined.json")
    shutil.rmtree(sub_dir)
    write_score_reco(a.out / "score_ours", sid, reco1)
    write_score_reco(a.out / "score_warpdrive", sid, reco1, warpdrive)
    write_score_reco(a.out / "score_automatic", sid, reco0)
    own = [
        math.dist(p, q)
        for p, q in zip(
            slicer_result["probe_to_parent_ras"],
            [p for side in warpdrive.values() for p in side["contacts"]],
            strict=True,
        )
    ]
    pipeline_vs_wd = contact_diffs(ours, warpdrive)
    dense_vs_wd = contact_diffs(ours_dense, warpdrive)
    shift = contact_diffs(template_points(reco0), ours)
    wd_shift = contact_diffs(template_points(reco0), warpdrive)
    summary = {
        "corrections": corrections,
        "automatic_mapping_check_mm": auto_check,
        "contacts_pipeline_vs_warpdrive_mm": pipeline_vs_wd,
        "contacts_dense_vs_warpdrive_mm": dense_vs_wd,
        "markers_pipeline_vs_warpdrive_mm": max_diff(ours, warpdrive),
        "markers_dense_vs_warpdrive_mm": max_diff(ours_dense, warpdrive),
        "contacts_moved_by_refinement_mm": shift,
        "contacts_moved_by_warpdrive_mm": wd_shift,
        "warpdrive_bake_vs_own_correction_mm": own,
        "export_seconds": round(export_seconds, 1),
        "refine_seconds": round(refine_seconds, 1),
        "slicer": {
            k: slicer_result.get(k)
            for k in (
                "interaction_grid",
                "fit_seconds",
                "bake_seconds",
                "wall_seconds",
                "loaded_forward_interpolation_mode",
            )
        },
        "landmarks_as_received_mm": max(
            math.dist(p, q)
            for p, q in zip(
                slicer_result["targets_ras"],
                [c["target_ras"] for c in corrections],
                strict=True,
            )
        ),
        "refine_output_tail": refine_text[-2000:],
        "export_output_tail": export_text[-2000:],
    }
    (out / "replay.json").write_text(
        json.dumps(summary, indent=1) + "\n", encoding="utf-8"
    )
    return summary


def replay_main(argv) -> int:
    p = argparse.ArgumentParser(description="Lead-Tutor replay, specs/19 §15.2 R9")
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--experts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--dbsloc",
        type=Path,
        default=REPO
        / "target"
        / "release"
        / ("dbsloc.exe" if sys.platform == "win32" else "dbsloc"),
    )
    p.add_argument("--slicer", type=Path, default=None)
    p.add_argument("--subjects", default="")
    p.add_argument("--timeout", type=float, default=1800.0)
    a = p.parse_args(argv)
    out = a.out.resolve()
    if out == REPO or REPO in out.parents:
        print(
            "warpdrive_reference: --out must lie outside the repository",
            file=sys.stderr,
        )
        return 2
    slicer = a.slicer or find_slicer()
    if slicer is None or not Path(slicer).exists():
        print(
            "warpdrive_reference: no Slicer with SlicerNetstim found", file=sys.stderr
        )
        return 2
    every = sorted(
        d.name.removeprefix("sub-")
        for d in (a.run_root / "derivatives" / "leaddbs").glob("sub-*")
        if d.is_dir()
    )
    wanted = [s for s in a.subjects.split(",") if s] or every
    a.out.mkdir(parents=True, exist_ok=True)
    sites = replay_sites()
    log = a.out / "dbsloc.log"
    for arm in ("automatic", "ours", "warpdrive"):
        shutil.rmtree(a.out / f"score_{arm}", ignore_errors=True)
    worst, moved = 0.0, math.inf
    for sid in wanted:
        free = shutil.disk_usage(a.out).free
        if free < REPLAY_MIN_FREE_BYTES:
            print(
                f"stopping: {free / 1e9:.2f} GB free before sub-{sid}", file=sys.stderr
            )
            return 1
        t0 = time.perf_counter()
        s = replay_subject(a, Path(slicer), sid, sites, log)
        worst = max(worst, *s["contacts_pipeline_vs_warpdrive_mm"])
        moved = min(
            moved,
            max(s["contacts_moved_by_refinement_mm"]),
            max(s["contacts_moved_by_warpdrive_mm"]),
        )
        print(
            f"sub-{sid}: contacts pipeline vs WarpDrive max "
            f"{max(s['contacts_pipeline_vs_warpdrive_mm']):.4f} mm, dense vs WarpDrive "
            f"{max(s['contacts_dense_vs_warpdrive_mm']):.4f} mm, automatic check "
            f"{s['automatic_mapping_check_mm']}, {time.perf_counter() - t0:.0f} s",
            flush=True,
        )
    cohort = REPO / "scripts" / "leadtutor_cohort.py"
    for arm in ("automatic", "ours", "warpdrive"):
        root = a.out / f"score_{arm}"
        subprocess.run(
            [
                sys.executable,
                str(cohort),
                "score",
                "--run-root",
                str(root),
                "--experts",
                str(a.experts),
            ],
            check=True,
        )
    done = subprocess.run(
        [
            sys.executable,
            str(cohort),
            "compare",
            "--from-scores",
            str(a.out / "score_warpdrive" / "scores.json"),
            str(a.out / "score_ours" / "scores.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    (a.out / "d9_warpdrive_vs_ours.txt").write_text(done.stdout, encoding="utf-8")
    print(done.stdout)
    print(
        f"R9: largest contact difference {worst:.4f} mm (bound 0.05 mm); "
        f"smallest largest shift of a subject {moved:.3f} mm"
    )
    return 0 if done.returncode == 0 and worst <= 0.05 and moved > 0.1 else 1


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


QUICKSYN_EXPECTED = {
    "stages[-1].transformParameters.transform": "SyN",
    "stages[-1].transformParameters.settings": [0.1, 3.0, 0.0],
    "stages[-1].metrics[0].type": "MI",
    "stages[-1].metrics[0].settings": [1.0, 32.0],
    "stages[-1].levels.steps[].convergence": [100.0, 100.0, 70.0, 50.0, 0.0],
    "stages[-1].levels.steps[].smoothingSigmas": [5.0, 3.0, 2.0, 1.0, 0.0],
    "stages[-1].levels.steps[].shrinkFactors": [10.0, 6.0, 4.0, 2.0, 1.0],
    "stages[-1].levels.convergenceThreshold": [6.0],
    "stages[-1].levels.convergenceWindowSize": [10.0],
    "stages[-1].levels.smoothingSigmasUnit": "vox",
    "generalSettings.histogramMatching": [0.0],
    "generalSettings.winsorizeImageIntensities": [0.005, 0.995],
    "generalSettings.computationPrecision": "float",
    "initialTransformSettings.initializationFeature": [1.0],
}

MISSING = object()


def preset_value(value, path: str):
    parts = path.split(".")
    for i, part in enumerate(parts):
        name, _, index = part.partition("[")
        if name:
            if not isinstance(value, dict) or name not in value:
                return MISSING
            value = value[name]
        if not index:
            continue
        if not isinstance(value, list):
            return MISSING
        if index == "]":
            rest = ".".join(parts[i + 1 :])
            items = [preset_value(v, rest) for v in value]
            return [None if v is MISSING else v for v in items]
        try:
            at = int(index[:-1])
        except ValueError:
            return MISSING
        if not -len(value) <= at < len(value):
            return MISSING
        value = value[at]
    return value


def as_numbers(value) -> list[float] | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, str):
        try:
            return [float(p) for p in re.split(r"[,x\s]+", value.strip("[] ")) if p]
        except ValueError:
            return None
    if isinstance(value, list):
        out = []
        for v in value:
            n = as_numbers(v)
            if n is None:
                return None
            out.extend(n)
        return out
    return None


def quicksyn_checks(preset) -> dict:
    checks = {}
    for path, want in QUICKSYN_EXPECTED.items():
        have = preset_value(preset, path)
        if have is MISSING:
            checks[path] = {"expected": want, "found": None, "ok": False}
            continue
        if isinstance(want, list):
            got = as_numbers(have)
            ok = got is not None and len(got) == len(want)
            ok = ok and all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(got, want))
        else:
            ok = have == want
        checks[path] = {"expected": want, "found": have, "ok": ok}
    checks["all_ok"] = all(c["ok"] for c in checks.values())
    return checks


def case_quicksyn(out: Path):
    import slicer

    try:
        import antsRegistration
    except ImportError as e:
        raise RuntimeError(
            "module antsRegistration is missing: install the SlicerANTs extension"
        ) from e
    preset = antsRegistration.PresetManager().getPresetParametersByName("QuickSyN")
    stages = preset.get("stages") or []
    em = slicer.app.extensionsManagerModel()
    meta = dict(em.extensionMetadata("SlicerANTs"))
    syn = plain(stages[-1]) if stages else None
    return {
        "preset": plain(preset),
        "syn_stage": syn,
        "expected": QUICKSYN_EXPECTED,
        "checks": quicksyn_checks(plain(preset)),
        "slicerants_revision": str(meta.get("revision", "")),
        "slicerants_archive": str(meta.get("archivename", "")),
        "module_file": str(Path(antsRegistration.__file__).resolve()),
    }


TEMPLATE_REL = "resources/templates/space/MNI152NLin2009bAsym/res-1mm/t1.nii.gz"
SNAP_RUNS = 3
SNAP_MODES = ("Last correction", "All corrections")
SNAP_OBSERVER_GRACE = 15.0
CASE_SETTINGS = {"timeout": 600.0, "started": 0.0}


def snap_definition():
    import numpy as np

    def rot(axis, deg):
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        i, j = [k for k in range(3) if k != axis]
        m = np.eye(3)
        m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
        return m

    a = rot(2, 3.0) @ rot(0, 2.0)
    return {
        "template": TEMPLATE_REL,
        "automatic_forward_lps": {
            "matrix": a.tolist(),
            "offset": [2.5, -1.5, 2.0],
            "rule": "subject point = matrix @ template point + offset, LPS mm",
        },
        "stiffness": 0.1,
        "corrections": [
            {
                "name": "point_1",
                "radius_text": "10.0",
                "targets_ras": [[12.0, -13.0, -7.0]],
            },
            {
                "name": "point_2",
                "radius_text": "15.0",
                "targets_ras": [[-14.0, 4.0, 2.0], [-18.0, -2.0, 6.0]],
            },
            {
                "name": "point_3",
                "radius_text": "40.0",
                "targets_ras": [[10.0, 14.0, 6.0]],
            },
        ],
    }


def snap_warp_definition():
    return {
        "grid": {
            "origin_ras": [-104.0, -140.0, -80.0],
            "spacing": 2.0,
            "size": [105, 141, 101],
        },
        "terms": [
            {
                "component": 0,
                "axis": 1,
                "amplitude": 1.5,
                "wavelength": 90.0,
                "phase": 0.0,
            },
            {
                "component": 1,
                "axis": 2,
                "amplitude": 1.2,
                "wavelength": 80.0,
                "phase": 0.5,
            },
            {
                "component": 2,
                "axis": 0,
                "amplitude": 1.0,
                "wavelength": 70.0,
                "phase": 1.0,
            },
        ],
        "rule": (
            "d(p)[component] += amplitude * sin(2 pi p[axis] / wavelength + phase), RAS mm, "
            "sampled on the grid nodes; the subject is read at the affine of p + d(p)"
        ),
    }


def snap_warp_node(w):
    import numpy as np
    import slicer
    import vtk
    from WarpDriveLib.Helpers import GridNodeHelper

    g = w["grid"]
    size = np.array(g["size"], dtype=int)
    origin = np.array(g["origin_ras"], dtype=float)
    spacing = np.array([g["spacing"]] * 3, dtype=float)
    node = GridNodeHelper.emptyGridTransform(size, origin, spacing, vtk.vtkMatrix4x4())
    arr = slicer.util.arrayFromGridTransform(node)
    kk, jj, ii = np.meshgrid(
        np.arange(size[2]), np.arange(size[1]), np.arange(size[0]), indexing="ij"
    )
    p = [
        origin[0] + spacing[0] * ii,
        origin[1] + spacing[1] * jj,
        origin[2] + spacing[2] * kk,
    ]
    arr[:] = 0.0
    for t in w["terms"]:
        phase = 2.0 * math.pi * p[t["axis"]] / t["wavelength"] + t["phase"]
        arr[..., t["component"]] += t["amplitude"] * np.sin(phase)
    slicer.util.arrayFromGridTransformModified(node)
    return node


def automatic_to_parent_ras(d):
    import numpy as np
    import vtk

    f = np.diag(FLIP)
    a = np.asarray(d["automatic_forward_lps"]["matrix"])
    b = np.asarray(d["automatic_forward_lps"]["offset"])
    m = np.eye(4)
    m[:3, :3] = f @ a @ f
    m[:3, 3] = f @ b
    inv = np.linalg.inv(m)
    out = vtk.vtkMatrix4x4()
    for r in range(4):
        for c in range(4):
            out.SetElement(r, c, float(inv[r, c]))
    return out


def snap_targets(d):
    pts, labels, radii = [], [], []
    for c in d["corrections"]:
        for p in c["targets_ras"]:
            pts.append(p)
            labels.append(c["name"])
            radii.append(c["radius_text"])
    return pts, labels, radii


def cli_node_ids():
    import slicer

    nodes = slicer.util.getNodesByClass("vtkMRMLCommandLineModuleNode")
    return {n.GetID() for n in nodes}


def wait_snap(param, before):
    import slicer

    timeout = CASE_SETTINGS["timeout"]
    deadline = CASE_SETTINGS["started"] + timeout - 10.0
    completed_at = None
    while time.time() < deadline:
        slicer.app.processEvents()
        if json.loads(param.GetParameter("SnapOptions")).get("SnapRun"):
            return
        for n in slicer.util.getNodesByClass("vtkMRMLCommandLineModuleNode"):
            if n.GetID() in before:
                continue
            if n.GetStatus() in (n.CompletedWithErrors, n.Cancelled):
                raise RuntimeError(f"Snap registration ended: {n.GetStatusString()}")
            if n.GetStatus() == n.Completed and completed_at is None:
                completed_at = time.time()
        if (
            completed_at is not None
            and time.time() - completed_at > SNAP_OBSERVER_GRACE
        ):
            raise RuntimeError(
                "WarpDrive's Snap observer did not record the result: the registration "
                f"completed {SNAP_OBSERVER_GRACE:.0f} s ago and SnapRun is still false"
            )
        time.sleep(0.05)
    raise RuntimeError(
        f"Snap did not finish within the host --timeout of {timeout:.0f} s "
        "(raise --timeout for this case)"
    )


def slicerants_version():
    import importlib.util

    spec = importlib.util.find_spec("antsRegistration")
    root = Path(spec.origin).resolve().parents[3] / "bin"
    exe = root / (
        "antsRegistration.exe" if sys.platform == "win32" else "antsRegistration"
    )
    try:
        done = subprocess.run(
            [str(exe), "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except OSError as e:
        return f"unavailable: {e}"
    text = (done.stdout or done.stderr).strip()
    first = text.splitlines()[0] if text else ""
    return first.removeprefix("ANTs Version:").strip() or f"exit {done.returncode}"


def harness_revision():
    import hashlib

    try:
        head = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
    except OSError:
        head = ""
    return {
        "git_head": head or None,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def pump(seconds):
    import slicer

    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        slicer.app.processEvents()
        time.sleep(0.05)


def case_snap(out: Path):
    import hashlib
    import importlib.util

    import slicer
    import WarpDrive

    if importlib.util.find_spec("antsRegistration") is None:
        raise RuntimeError(
            "module antsRegistration is missing: install the SlicerANTs extension"
        )
    d = snap_definition()
    path = REPO / TEMPLATE_REL
    template = slicer.util.loadVolume(str(path), {"name": "template", "show": False})
    subject = slicer.util.loadVolume(str(path), {"name": "subject", "show": False})
    to_parent = automatic_to_parent_ras(d)
    tnode = slicer.mrmlScene.AddNewNodeByClass(
        "vtkMRMLLinearTransformNode", "automatic"
    )
    tnode.SetMatrixTransformToParent(to_parent)
    subject.SetAndObserveTransformNodeID(tnode.GetID())
    pts, labels, radii = snap_targets(d)
    targets = fiducial(pts, "TargetFiducial")
    for i, (label, radius) in enumerate(zip(labels, radii)):
        targets.SetNthControlPointLabel(i, label)
        targets.SetNthControlPointDescription(i, radius)
    logic = WarpDrive.WarpDriveLogic()
    param = logic.getParameterNode()
    logic.setDefaultParameters(param)

    def run_modes():
        runs = []
        for mode in SNAP_MODES:
            for k in range(SNAP_RUNS):
                for i, p in enumerate(pts):
                    targets.SetNthControlPointPosition(i, *p)
                opts = json.loads(param.GetParameter("SnapOptions"))
                opts["SnapRun"] = False
                param.SetParameter("SnapOptions", json.dumps(opts))
                before = cli_node_ids()
                t0 = time.perf_counter()
                logic.runSnap(mode, subject.GetID(), template.GetID(), targets.GetID())
                wait_snap(param, before)
                seconds = round(time.perf_counter() - t0, 3)
                runs.append(
                    {
                        "mode": mode,
                        "run": k,
                        "seconds": seconds,
                        "labels": [
                            targets.GetNthControlPointLabel(i) for i in range(len(pts))
                        ],
                        "targets_ras": positions(targets),
                    }
                )
                pump(2.0)
        return runs

    runs = run_modes()
    warp = snap_warp_definition()
    tnode.SetAndObserveTransformNodeID(snap_warp_node(warp).GetID())
    warped_runs = run_modes()
    em = slicer.app.extensionsManagerModel()
    meta = dict(em.extensionMetadata("SlicerANTs"))
    return {
        "definition": d,
        "template_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "itk_threads": os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"),
        "initial_targets_ras": pts,
        "runs": runs,
        "warped": {"automatic_warp_ras": warp, "runs": warped_runs},
        "slicerants_revision": str(meta.get("revision", "")),
        "slicerants_archive": str(meta.get("archivename", "")),
        "slicerants_ants_version": slicerants_version(),
        "harness": harness_revision(),
    }


def versions():
    import slicer

    em = slicer.app.extensionsManagerModel()
    meta = dict(em.extensionMetadata("SlicerNetstim"))
    return {
        "slicer_version": slicer.app.applicationVersion,
        "slicer_revision": slicer.app.revision,
        "slicernetstim_revision": str(meta.get("revision", "")),
        "slicernetstim_archive": str(meta.get("archivename", "")),
    }


def write_result(out: Path, result):
    result["versions"] = versions()
    text = json.dumps(result, indent=1) + "\n"
    (out / "result.json").write_text(text, encoding="utf-8")


def slicer_main(argv):
    import qt
    import slicer

    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True, choices=CASES + OPTIONAL_CASES)
    p.add_argument("--out", required=True)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--started", type=float, default=None)
    a, _ = p.parse_known_args(argv)
    CASE_SETTINGS["timeout"] = a.timeout
    CASE_SETTINGS["started"] = a.started if a.started is not None else time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def run():
        done = False
        try:
            for m in ("fiducialregistrationvariablerbf", "compositetogridtransform"):
                if not hasattr(slicer.modules, m):
                    raise RuntimeError(f"module {m} is missing: install SlicerNetstim")
            result = globals()[f"case_{a.case}"](out)
            if result is not None:
                write_result(out, result)
            done = True
            if result is not None:
                os._exit(0)
        finally:
            if not done:
                fail(out)

    qt.QTimer.singleShot(0, run)


def fail(out: Path, message: str | None = None):
    import traceback

    text = message or traceback.format_exc()
    (out / "error.txt").write_text(text, encoding="utf-8")
    os._exit(3)


def find_slicer() -> Path | None:
    env = os.environ.get("DBSLOC_SLICER_BIN")
    if env:
        return Path(env)
    if sys.platform == "win32":
        root, exe = (
            Path(os.environ.get("LOCALAPPDATA", "")) / "slicer.org",
            "Slicer.exe",
        )
    elif sys.platform == "darwin":
        root, exe = Path("/Applications"), "Contents/MacOS/Slicer"
    else:
        root, exe = Path.home() / "slicer.org", "Slicer"
    found = []
    if root.is_dir():
        for d in root.iterdir():
            b = d / exe
            netstim = any(d.glob("**/SlicerNetstim/**/cli-modules"))
            if d.name.startswith("Slicer") and b.exists() and netstim:
                found.append(b)
    return max(found, key=slicer_version, default=None)


def slicer_version(exe: Path) -> tuple[int, ...]:
    parts = re.findall(
        r"\d+", exe.parent.name if exe.parent.name.startswith("Slicer") else ""
    )
    return tuple(int(p) for p in parts)


def kill_tree(proc):
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        cmd = ["taskkill", "/T", "/F", "/PID", str(proc.pid)]
        subprocess.run(cmd, capture_output=True, check=False)
    else:
        os.killpg(proc.pid, signal.SIGKILL)


def run_case(
    slicer: Path, case: str, out: Path, timeout: float, keep: bool = False
) -> dict:
    if not keep:
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
    argv = [str(slicer), "--no-splash", "--ignore-slicerrc"]
    if case not in NEEDS_MAIN_WINDOW:
        argv.append("--no-main-window")
    script = str(Path(__file__).resolve())
    argv += ["--python-script", script, "--case", case, "--out", str(out)]
    argv += ["--timeout", str(timeout), "--started", repr(time.time())]
    env = dict(os.environ)
    threads = str(max(1, (os.cpu_count() or 2) // 2))
    env.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", threads)
    t0 = time.perf_counter()
    log = (out / "slicer.log").open("wb")
    proc = subprocess.Popen(
        argv,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=sys.platform != "win32",
    )
    result = out / "result.json"
    error = out / "error.txt"
    try:
        while time.perf_counter() - t0 < timeout:
            if result.exists() or error.exists() or proc.poll() is not None:
                break
            time.sleep(0.5)
        end = time.perf_counter() + 20.0
        while proc.poll() is None and time.perf_counter() < end:
            time.sleep(0.5)
    finally:
        kill_tree(proc)
        log.close()
    if error.exists():
        text = error.read_text(encoding="utf-8")
        raise RuntimeError(f"case {case} failed in Slicer:\n{text}")
    if not result.exists():
        tail = (out / "slicer.log").read_text(encoding="utf-8", errors="replace")[
            -2000:
        ]
        raise RuntimeError(
            f"case {case} wrote no result within {timeout:.0f} s:\n{tail}"
        )
    data = json.loads(result.read_text(encoding="utf-8"))
    data["wall_seconds"] = round(time.perf_counter() - t0, 1)
    return data


def default_out() -> Path:
    env = os.environ.get("DBSLOC_WARPDRIVE_REF")
    if env:
        return Path(env)
    return REPO.parent / "LeadTutor" / "warpdrive_ref"


def copy_fixture(case: str, src: Path):
    dst = FIXTURES / case
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    skip = {"template_ref.nii.gz", "native_ref.nii.gz"}
    if case == "frame":
        skip |= {"base_forward.nii.gz", "base_inverse.nii.gz"}
    for f in sorted(src.iterdir()):
        wanted = f.suffix == ".json" or f.name.endswith(".nii.gz")
        if f.is_file() and f.name not in skip and wanted:
            shutil.copyfile(f, dst / f.name)


def host_main(argv) -> int:
    p = argparse.ArgumentParser(description="WarpDrive parity harness (spec 19 §15)")
    p.add_argument("--slicer", type=Path, default=None, help="Slicer executable")
    p.add_argument("--out", type=Path, default=None, help="output directory")
    p.add_argument("--cases", default=",".join(CASES), help="comma-separated cases")
    p.add_argument(
        "--fixtures", action="store_true", help="copy outputs to tests/fixtures"
    )
    p.add_argument("--timeout", type=float, default=600.0)
    a = p.parse_args(argv)
    slicer = a.slicer or find_slicer()
    if slicer is None or not Path(slicer).exists():
        msg = "no Slicer with SlicerNetstim found; set DBSLOC_SLICER_BIN"
        print(f"warpdrive_reference: {msg}", file=sys.stderr)
        return 2
    out = a.out or default_out()
    cases = [c for c in a.cases.split(",") if c]
    unknown = [c for c in cases if c not in CASES + OPTIONAL_CASES]
    if unknown:
        print(f"warpdrive_reference: unknown cases {unknown}", file=sys.stderr)
        return 2
    versions_seen = None
    for case in cases:
        data = run_case(Path(slicer), case, out / case, a.timeout)
        versions_seen = data["versions"]
        if a.fixtures:
            copy_fixture(case, out / case)
        print(f"{case}: {data['wall_seconds']} s", flush=True)
    if a.fixtures and versions_seen is not None:
        text = json.dumps(versions_seen, indent=1) + "\n"
        (FIXTURES / "versions.json").write_text(text, encoding="utf-8", newline="\n")
    return 0


def in_slicer() -> bool:
    try:
        import slicer
    except ImportError:
        return False
    return hasattr(slicer, "app")


if __name__ == "__main__":
    if in_slicer():
        slicer_main(sys.argv[1:])
    elif sys.argv[1:2] == ["replay"]:
        sys.exit(replay_main(sys.argv[2:]))
    else:
        sys.exit(host_main(sys.argv[1:]))

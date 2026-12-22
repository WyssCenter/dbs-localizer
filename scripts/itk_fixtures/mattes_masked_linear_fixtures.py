# SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
# SPDX-License-Identifier: Apache-2.0
"""Writes the ITK golden fixture of the masked Mattes mutual information test of the linear stages.

ITK's `MattesMutualInformationImageToImageMetricv4` (its default of 50 bins, dense sampling,
identity transforms), called through ANTsPy's `create_ants_metric` (ITK with `float` images),
evaluates a small fixed / moving pair on different, oblique grids without a mask and with a moving
mask on a grid of its own, as `antsRegistration --masks [fixed,moving]` attaches it. A fixed mask
is not part of the fixture: ANTsPy 0.6.3 attaches the `fixed_mask` of `create_ants_metric` as a
second moving mask, so its value would not be ITK's fixed-mask value. The fixed mask is written so
that the test can check that both masks together keep fewer samples than either alone. The inputs
are `float32` values on a grid of `1 / 4096`. The case is written as a text file of `key: values`
lines (volumes x-fastest) to `crates/fastwarp-reg/tests/data/mattes/linear_moving_mask.txt`. Run
from the repository root with the `ants` dependency group:

    UV_PYTHON=3.13 uv sync --locked --no-install-project --group ants
    uv run --no-sync python -I scripts/itk_fixtures/mattes_masked_linear_fixtures.py
"""

import math
from pathlib import Path

import ants
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "crates" / "fastwarp-reg" / "tests" / "data" / "mattes"
STEP = 1.0 / 4096.0


def rotation(axis, degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    r = np.eye(3)
    i, j = [a for a in range(3) if a != axis]
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


class Grid:
    def __init__(self, size, spacing, origin, direction):
        self.size = tuple(size)
        self.spacing = np.array(spacing, dtype=float)
        self.origin = np.array(origin, dtype=float)
        self.direction = np.array(direction, dtype=float)

    def points(self):
        k, j, i = np.meshgrid(*(np.arange(n) for n in self.size[::-1]), indexing="ij")
        index = np.stack([i, j, k], axis=-1).astype(float)
        return self.origin + (index * self.spacing) @ self.direction.T

    def image(self, values_zyx):
        img = ants.from_numpy(
            np.ascontiguousarray(values_zyx.transpose(2, 1, 0)).astype(np.float32),
            origin=self.origin.tolist(),
            spacing=self.spacing.tolist(),
            direction=self.direction,
        )
        return img

    def lines(self, role):
        return [
            f"{role}_size: {self.size[0]} {self.size[1]} {self.size[2]}",
            f"{role}_spacing: {values(self.spacing)}",
            f"{role}_origin: {values(self.origin)}",
            f"{role}_direction: {values(self.direction.ravel())}",
        ]


def quantise(v):
    return (np.round(np.asarray(v, dtype=np.float64) / STEP) * STEP).astype(np.float32)


def anatomy(p):
    blobs = [
        ((1.0, 0.5, -0.5), 4.0, 0.9),
        ((-3.0, 2.0, 1.5), 2.5, 0.6),
        ((3.5, -2.5, 0.0), 3.0, -0.5),
        ((0.0, -1.0, 3.0), 2.0, 0.4),
    ]
    v = 0.2 + 0.1 * np.sin(0.6 * p[..., 0]) * np.cos(0.4 * p[..., 1])
    for c, s, w in blobs:
        d2 = ((p - np.array(c)) ** 2).sum(-1)
        v = v + w * np.exp(-d2 / (2 * s * s))
    return v


def ellipsoid(p, centre, radii):
    q = (p - np.array(centre)) / np.array(radii)
    return ((q**2).sum(-1) < 1.0).astype(np.float32)


def values(a):
    return " ".join(f"{float(v):.17g}" for v in np.asarray(a, dtype=np.float64).ravel())


def main():
    fixed_grid = Grid((14, 13, 12), (1.0, 1.0, 1.0), (-6.5, -6.0, -5.5), rotation(2, 8.0))
    moving_grid = Grid(
        (15, 14, 12), (1.1, 0.95, 1.05), (-7.2, -6.1, -5.4), rotation(0, -6.0) @ rotation(1, 5.0)
    )
    mask_grid = Grid((10, 10, 9), (1.5, 1.4, 1.3), (-7.0, -6.5, -6.0), rotation(1, -10.0))

    fp = fixed_grid.points()
    mp = moving_grid.points()
    shift = np.array([0.6, -0.4, 0.3])
    rng = np.random.default_rng(5)
    fixed = quantise(anatomy(fp) + 0.01 * rng.standard_normal(fp.shape[:-1]))
    moving = quantise(
        1.3 * anatomy(mp - shift) ** 1.5 + 0.05 + 0.01 * rng.standard_normal(mp.shape[:-1])
    )
    fixed_mask = ellipsoid(fp, (-1.0, 0.0, 0.0), (4.5, 5.0, 4.5))
    moving_mask = ellipsoid(mask_grid.points(), (2.0, -0.5, 0.5), (4.5, 4.5, 3.5))

    fixed_img = fixed_grid.image(fixed)
    moving_img = moving_grid.image(moving)
    mmask_img = mask_grid.image(moving_mask)

    def metric(mm):
        m = ants.create_ants_metric(
            fixed_img,
            moving_img,
            metric_type="MattesMutualInformation",
            moving_mask=mm,
            sampling_strategy="none",
            sampling_percentage=1.0,
        )
        return m.get_value()

    lines = [
        "# ITK MattesMutualInformationImageToImageMetricv4 (float images) through ANTsPy "
        f"{ants.__version__}"
    ]
    lines += fixed_grid.lines("fixed")
    lines.append(f"fixed: {values(fixed)}")
    lines.append(f"fixed_mask: {values(fixed_mask)}")
    lines += moving_grid.lines("moving")
    lines.append(f"moving: {values(moving)}")
    lines += mask_grid.lines("moving_mask_grid")
    lines.append(f"moving_mask: {values(moving_mask)}")
    lines.append(f"value_none: {metric(None):.17g}")
    lines.append(f"value_moving: {metric(mmask_img):.17g}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "linear_moving_mask.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

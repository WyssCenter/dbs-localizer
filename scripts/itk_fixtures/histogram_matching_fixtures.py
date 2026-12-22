# SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
# SPDX-License-Identifier: Apache-2.0
"""Writes the ITK golden fixtures of the histogram matching tests.

ITK's `HistogramMatchingImageFilter`, called through ANTsPy's `histogram_match_image` (ITK
with `float` images, threshold at the mean intensity), maps a source volume onto the histogram
of a reference volume. One case uses the settings of `antsRegistration --use-histogram-matching
1` (256 histogram levels, 12 match points), one other settings. The inputs are `float32`
values on a grid of `1 / 4096` so that the `double` computation of FastWarp sees exactly the
values ITK saw. Each case is written as a text file of `key: values` lines (volumes x-fastest)
to `crates/fastwarp-reg/tests/data/histogram_matching/`. Run from the repository root with the
`ants` dependency group:

    UV_PYTHON=3.13 uv sync --locked --no-install-project --group ants
    uv run --no-sync python -I scripts/itk_fixtures/histogram_matching_fixtures.py
"""

from pathlib import Path

import ants
import numpy as np

OUT = (
    Path(__file__).resolve().parents[2]
    / "crates"
    / "fastwarp-reg"
    / "tests"
    / "data"
    / "histogram_matching"
)
STEP = 1.0 / 4096.0


def quantise(values):
    return (np.round(np.asarray(values, dtype=np.float64) / STEP) * STEP).astype(np.float32)


def coordinates(size):
    k, j, i = np.meshgrid(*(np.arange(n, dtype=np.float64) for n in size[::-1]), indexing="ij")
    return i, j, k


def head(size, centre, radius):
    i, j, k = coordinates(size)
    r = np.sqrt(
        ((i - centre[0]) / radius[0]) ** 2
        + ((j - centre[1]) / radius[1]) ** 2
        + ((k - centre[2]) / radius[2]) ** 2
    )
    return r


def pair(size, seed):
    rng = np.random.default_rng(seed)
    centre = [(n - 1) / 2 for n in size]
    radius = [0.42 * n for n in size]
    r = head(size, centre, radius)
    i, j, k = coordinates(size)
    tissue = 0.55 + 0.25 * np.sin(0.7 * i) * np.cos(0.5 * j) + 0.1 * np.cos(0.9 * k)
    reference = np.where(
        r < 1.0, tissue + 0.03 * rng.standard_normal(size[::-1]), 0.02 * rng.random(size[::-1])
    )
    source = np.where(
        r < 1.0,
        0.2 + 0.7 * np.clip(tissue, 0.0, None) ** 2.2 + 0.05 * rng.standard_normal(size[::-1]),
        0.05 * rng.random(size[::-1]),
    )
    return quantise(source), quantise(reference)


def values(a):
    return " ".join(f"{float(v):.9g}" for v in np.asarray(a, dtype=np.float64).ravel())


def write_case(name, size, seed, levels, points):
    source, reference = pair(size, seed)
    matched = ants.histogram_match_image(
        ants.from_numpy(source.transpose(2, 1, 0).copy()),
        ants.from_numpy(reference.transpose(2, 1, 0).copy()),
        number_of_histogram_bins=levels,
        number_of_match_points=points,
        use_threshold_at_mean_intensity=True,
    )
    out = matched.numpy().astype(np.float32).transpose(2, 1, 0)
    lines = [
        f"# ITK HistogramMatchingImageFilter (float images) through ANTsPy {ants.__version__}",
        f"size: {size[0]} {size[1]} {size[2]}",
        f"levels: {levels}",
        f"points: {points}",
        f"source: {values(source)}",
        f"reference: {values(reference)}",
        f"matched: {values(out)}",
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    write_case("ants_settings", (16, 16, 12), 7, 256, 12)
    write_case("few_points", (10, 9, 8), 11, 64, 5)


if __name__ == "__main__":
    main()

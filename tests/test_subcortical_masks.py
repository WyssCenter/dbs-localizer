# SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
# SPDX-License-Identifier: GPL-3.0-only

"""The shipped subcortical masks (specs/18 §3.3a) hold what scripts/build_subcortical_masks.py builds."""

from __future__ import annotations

import io
import os
import ssl
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from scripts import build_subcortical_masks as masks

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


URL = "https://ndownloader.figshare.com/files/1"


def http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(URL, code, "answer", {}, None)


class Response(io.BytesIO):
    def __init__(self, data: bytes, size: int, error: Exception | None = None):
        super().__init__(data)
        self.headers = {"Content-Length": str(size)}
        self.error = error

    def read(self, *args):
        if self.error is not None:
            raise self.error
        return super().read(*args)


def fake_network(monkeypatch, answers: list) -> list[float]:
    slept: list[float] = []

    class Opener:
        def open(self, url, timeout):
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_: Opener())
    monkeypatch.setattr(masks.time, "sleep", slept.append)
    return slept


@pytest.mark.parametrize(
    "error",
    [
        ConnectionResetError(104, "Connection reset by peer"),
        urllib.error.URLError("timed out"),
        http_error(503),
        http_error(429),
        Response(b"da", 4),
        Response(b"", 4, ConnectionResetError(104, "Connection reset by peer")),
    ],
)
def test_a_transient_download_error_is_retried(monkeypatch, error) -> None:
    answers = [error, http_error(500), Response(b"data", 4)]
    slept = fake_network(monkeypatch, answers)
    assert masks.download(URL) == b"data"
    assert slept == list(masks.RETRY_DELAYS_S[:2])
    assert answers == []


def test_a_download_gives_up_after_the_last_retry(monkeypatch) -> None:
    attempts = len(masks.RETRY_DELAYS_S) + 1
    answers: list = [ConnectionResetError(104, "reset")] * attempts
    slept = fake_network(monkeypatch, answers)
    with pytest.raises(SystemExit, match="^error: download failed: "):
        masks.download(URL)
    assert slept == list(masks.RETRY_DELAYS_S)
    assert answers == []


@pytest.mark.parametrize(
    "error",
    [
        http_error(404),
        masks.UnexpectedHost("elsewhere"),
        urllib.error.URLError(ssl.SSLCertVerificationError("self-signed")),
    ],
)
def test_a_permanent_download_error_is_not_retried(monkeypatch, error) -> None:
    slept = fake_network(monkeypatch, [error])
    with pytest.raises(SystemExit, match="^error: download failed: "):
        masks.download(URL)
    assert slept == []


def test_a_redirect_to_another_host_is_refused() -> None:
    request = urllib.request.Request(URL)
    with pytest.raises(masks.UnexpectedHost):
        masks.PinnedRedirects().redirect_request(
            request, None, 302, "Found", {}, "https://example.org/file"
        )


@pytest.mark.slow
def test_the_generator_reproduces_the_shipped_masks() -> None:
    p = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "build_subcortical_masks.py"),
            "--check",
        ],
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    download_failed = p.returncode != 0 and "error: download failed: " in p.stderr
    if download_failed and os.environ.get("DBSLOC_REQUIRE_MASSP") != "1":
        pytest.skip(p.stderr.strip().splitlines()[-1])
    assert p.returncode == 0, p.stdout + p.stderr
    assert p.stdout.count("same content") == 2, p.stdout

# SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
# SPDX-License-Identifier: GPL-3.0-only

"""Build the program's own subcortical masks for brain-shift correction (specs/18 §3.3a).

The coarse and the fine mask are unions of AHEAD / MASSP 2.0 structures (CC BY 4.0), dilated and
closed, joined with a part of the shipped template brain mask cut by an ellipsoid and limited by
axial planes. The margins and cut parameters were fitted once to the Dice coefficient against
Lead-DBS's masks (--fit) and are fixed below; no voxel of the Lead-DBS masks is used to build.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import http.client
import io
import os
import ssl
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage, optimize

ROOT = Path(__file__).resolve().parents[1]
SPACE = "MNI152NLin2009bAsym"
OUT_DIR = ROOT / "resources" / "templates" / "space" / SPACE / "subcortical"
OUTPUTS = {"coarse": "coarse_mask.nii.gz", "fine": "fine_mask.nii.gz"}
BRAIN_MASK = (
    ROOT / "resources" / "templates" / "space" / SPACE / "res-1mm" / "brainmask.nii.gz"
)
AHEAD_DIR = ROOT / "resources" / "atlases" / "ahead" / "structures_mni09b"
SHAPE = (394, 466, 378)
SPACING = 0.5
ORIGIN = (-98.0, -134.0, -72.0)
LEADDBS_FILES = {"coarse": "secondstepmask", "fine": "thirdstepmask"}

MASSP_ARTICLE = "doi:10.21942/uva.27291579.v2"
MASSP_URL = "https://ndownloader.figshare.com/files/{id}"
ALLOWED_HOSTS = ("figshare.com", "scw.cloud", "amazonaws.com")
MAX_DOWNLOAD = 16 * 1024 * 1024
RETRY_DELAYS_S = (2, 10, 30)
RETRY_STATUS = (408, 429)
MASSP_FILES = {
    "tha_hem-l": (
        50077743,
        "34ce4f03c9afc6d9bb30dc3331cd4d4149fb08effdf439b48b9f76dafcd0209b",
    ),
    "tha_hem-r": (
        50077749,
        "6ebc60ba7070dc1d8a5eba30e372afab3b797e06ac834c921b6e87eee11c6d9f",
    ),
    "put_hem-l": (
        50077788,
        "442646bcae88fcb52b55adafecb0700ae222092975668d8a0d022b0e128be572",
    ),
    "put_hem-r": (
        50077782,
        "d1e3c370a5aaad193652e31ec053238b4e77c78a17afa4f7d147718c572a1067",
    ),
    "cau_hem-l": (
        50077887,
        "eba71ce9116cca175137a850fdd984d0ace0620856ee9db8814ec755289772c1",
    ),
    "cau_hem-r": (
        50077881,
        "c559dd6a8e9e1ee63ab62ddebcf94304438eb050545910aea74507cae8e52291",
    ),
    "acc_hem-l": (
        50077911,
        "0ec54d3dc87beca0f036bb449e2338edffdec3f8701b99a0809a740b61b9fe5b",
    ),
    "acc_hem-r": (
        50077908,
        "9b91cbe64cc06912e38456afc9a0b648e2e179c79eed8cc1eb88afc25034bd0e",
    ),
}
AHEAD_STRUCTURES = ("gpe", "gpi", "stn", "rn", "sn")
PROBABILITY_THRESHOLD = 0.5

COARSE_STRUCTURES = ("tha", "put", "cau", "acc", "gpe", "gpi", "stn", "rn", "sn")
FINE_STRUCTURES = ("stn", "gpi", "gpe", "put")
PARAMETER_NAMES = (
    "dilation_mm",
    "closing_mm",
    "ellipsoid_y_mm",
    "ellipsoid_z_mm",
    "radius_x_mm",
    "radius_y_mm",
    "radius_z_mm",
    "tilt_deg",
    "z_min_mm",
    "z_max_mm",
)
PARAMETERS = {
    "coarse": (6.2, 2.1, -24.5, -8.0, 37.6, 34.8, 71.4, 3.0, -75.0, 26.0),
    "fine": (3.3, 1.4, -18.2, -8.4, 27.7, 17.4, 13.8, 0.0, -19.1, 1.4),
}
FIT_START = {
    "coarse": (7.2, 2.0, -23.3, -16.8, 30.5, 37.9, 52.0, 2.5, -80.0, 28.0),
    "fine": (8.4, 3.0, -20.0, -12.0, 14.0, 16.0, 8.0, 0.0, -19.0, 1.0),
}


def default_cache() -> Path:
    override = os.environ.get("DBSLOC_MASSP_DIR", "").strip()
    if override:
        return Path(override)
    if os.name == "nt" and os.environ.get("LOCALAPPDATA", "").strip():
        base = Path(os.environ["LOCALAPPDATA"]) / "dbsloc"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches" / "dbsloc"
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        base = (Path(xdg) if xdg else Path.home() / ".cache") / "dbsloc"
    return base / "cache" / "massp2"


def allowed(url: str) -> bool:
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and any(
        host == h or host.endswith("." + h) for h in ALLOWED_HOSTS
    )


class UnexpectedHost(urllib.error.URLError):
    pass


class PinnedRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not allowed(newurl):
            raise UnexpectedHost(f"redirect to an unexpected host: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def transient(e: Exception) -> bool:
    if isinstance(e, urllib.error.HTTPError):
        return e.code >= 500 or e.code in RETRY_STATUS
    reason = getattr(e, "reason", None)
    return not isinstance(e, UnexpectedHost) and not isinstance(
        reason, ssl.SSLCertVerificationError
    )


def download(url: str) -> bytes:
    opener = urllib.request.build_opener(PinnedRedirects)
    for delay in (*RETRY_DELAYS_S, None):
        print(f"downloading {url}", file=sys.stderr)
        try:
            with opener.open(url, timeout=120) as r:
                raw = r.read(MAX_DOWNLOAD + 1)
                size = r.headers.get("Content-Length")
            if size is not None and len(raw) < min(int(size), MAX_DOWNLOAD + 1):
                raise http.client.IncompleteRead(raw, int(size) - len(raw))
            break
        except (OSError, http.client.HTTPException) as e:
            if delay is None or not transient(e):
                raise SystemExit(f"error: download failed: {url}: {e}") from e
            print(f"retrying in {delay} s: {e}", file=sys.stderr)
            time.sleep(delay)
    if len(raw) > MAX_DOWNLOAD:
        raise SystemExit(
            f"error: download failed: {url}: larger than {MAX_DOWNLOAD} bytes"
        )
    return raw


def fetch_massp(cache: Path, offline: bool) -> dict[str, bytes]:
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for key, (file_id, sha) in MASSP_FILES.items():
        path = cache / f"proba_ahead-massp2_avg-{key}_decade-18to80_n97.nii.gz"
        try:
            raw = path.read_bytes() if path.is_file() else b""
        except OSError:
            raw = b""
        if hashlib.sha256(raw).hexdigest() != sha:
            if offline:
                raise SystemExit(
                    f"error: {path} missing or changed and --offline is set"
                )
            raw = download(MASSP_URL.format(id=file_id))
            got = hashlib.sha256(raw).hexdigest()
            if got != sha:
                raise SystemExit(f"error: {key}: sha256 {got} != pinned {sha}")
            fd, part = tempfile.mkstemp(dir=cache, suffix=".partial")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(raw)
                os.replace(part, path)
            except OSError:
                Path(part).unlink(missing_ok=True)
        out[key] = raw
    return out


def world_axes(step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, y, z = (
        ORIGIN[a] + SPACING * np.arange(0, SHAPE[a], step, dtype=np.float64)
        for a in range(3)
    )
    return x, y, z


def load_ahead_like(img: nib.Nifti1Image, label: str) -> np.ndarray:
    if img.shape != SHAPE:
        raise SystemExit(f"error: {label} has shape {img.shape}, expected {SHAPE}")
    expected = np.diag([SPACING, -SPACING, SPACING, 1.0])
    expected[:3, 3] = (ORIGIN[0], ORIGIN[1] + SPACING * (SHAPE[1] - 1), ORIGIN[2])
    if not np.allclose(img.affine, expected, atol=1e-4):
        raise SystemExit(f"error: {label} is not on the AHEAD MNI09b grid")
    data = np.asarray(img.dataobj, dtype=np.float32)[:, ::-1, :]
    return data >= PROBABILITY_THRESHOLD


def load_massp(raw: bytes, key: str) -> np.ndarray:
    img = nib.Nifti1Image.from_bytes(gzip.decompress(raw))
    return load_ahead_like(img, f"MASSP {key}")


def load_structures(massp: dict[str, bytes]) -> dict[str, np.ndarray]:
    out = {}
    for name in AHEAD_STRUCTURES:
        mask = np.zeros(SHAPE, dtype=bool)
        for hem in ("l", "r"):
            found = sorted(
                AHEAD_DIR.glob(f"atlas-{name}_hem-{hem}_mask-*_mni09b.nii.gz")
            )
            if len(found) != 1:
                raise SystemExit(
                    f"error: expected one AHEAD {name} {hem} mask in {AHEAD_DIR}"
                )
            mask |= load_ahead_like(
                nib.Nifti1Image.from_filename(str(found[0])), str(found[0])
            )
        out[name] = mask
    for name in ("tha", "put", "cau", "acc"):
        left = f"{name}_hem-l"
        right = f"{name}_hem-r"
        out[name] = load_massp(massp[left], left) | load_massp(massp[right], right)
    return out


def load_brain_mask() -> np.ndarray:
    img = nib.load(str(BRAIN_MASK))
    if not np.allclose(img.affine[:3, :3], np.diag(np.diag(img.affine[:3, :3]))):
        raise SystemExit(f"error: {BRAIN_MASK} is not axis-aligned")
    data = np.asarray(img.dataobj, dtype=np.float32)
    inv = np.linalg.inv(img.affine)
    scale = [inv[a, a] * SPACING for a in range(3)]
    offset = [inv[a, a] * ORIGIN[a] + inv[a, 3] for a in range(3)]
    sampled = ndimage.affine_transform(
        data,
        scale,
        offset=offset,
        output_shape=SHAPE,
        order=1,
        mode="constant",
        cval=0.0,
    )
    return sampled >= 0.5


class Model:
    def __init__(self, structures: dict[str, np.ndarray], brain: np.ndarray, step: int):
        self.step = step
        self.spacing = SPACING * step
        sl = (slice(None, None, step),) * 3
        self.brain = brain[sl]
        x, y, z = world_axes(step)
        self.x = x[:, None, None]
        self.y = y[None, :, None]
        self.z = z[None, None, :]
        self.distance = {}
        for kind, names in (("coarse", COARSE_STRUCTURES), ("fine", FINE_STRUCTURES)):
            union = np.zeros(self.brain.shape, dtype=bool)
            for name in names:
                union |= structures[name][sl]
            self.distance[kind] = ndimage.distance_transform_edt(
                ~union, sampling=self.spacing
            )

    def build(self, kind: str, p: tuple[float, ...]) -> np.ndarray:
        dil, close, cy, cz, ax, ay, az, tilt, zmin, zmax = p
        t = np.deg2rad(tilt)
        yy = self.y - cy
        zz = self.z - cz
        yr = np.cos(t) * yy + np.sin(t) * zz
        zr = -np.sin(t) * yy + np.cos(t) * zz
        ellipsoid = (self.x / ax) ** 2 + (yr / ay) ** 2 + (zr / az) ** 2 <= 1.0
        mask = (self.distance[kind] <= dil) | (ellipsoid & self.brain)
        if close > 0:
            grown = (
                ndimage.distance_transform_edt(~mask, sampling=self.spacing) <= close
            )
            mask |= ndimage.distance_transform_edt(grown, sampling=self.spacing) > close
        return mask & self.brain & (self.z >= zmin) & (self.z <= zmax)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    return (
        2.0
        * float(np.count_nonzero(a & b))
        / float(np.count_nonzero(a) + np.count_nonzero(b))
    )


def describe(mask: np.ndarray, step: int) -> str:
    x, y, z = world_axes(step)
    voxel_ml = (SPACING * step) ** 3 / 1000.0
    idx = np.nonzero(mask)
    lo = [float(ax[i.min()]) for ax, i in zip((x, y, z), idx)]
    hi = [float(ax[i.max()]) for ax, i in zip((x, y, z), idx)]
    centroid = [float(ax[i].mean()) for ax, i in zip((x, y, z), idx)]
    box_ml = float(np.prod([h - l + SPACING * step for l, h in zip(lo, hi)])) / 1000.0
    volume = float(idx[0].size) * voxel_ml
    return (
        f"volume {volume:.1f} ml, box "
        + ", ".join(f"{a:.1f}..{b:.1f}" for a, b in zip(lo, hi))
        + ", centroid ("
        + ", ".join(f"{c:.1f}" for c in centroid)
        + f") mm, fill {volume / box_ml:.2f}"
    )


def load_leaddbs(folder: Path, step: int) -> dict[str, np.ndarray]:
    out = {}
    for kind, stem in LEADDBS_FILES.items():
        found = [folder / f"{stem}{ext}" for ext in (".nii", ".nii.gz")]
        path = next((p for p in found if p.is_file()), None)
        if path is None:
            raise SystemExit(f"error: {stem}.nii[.gz] not found in {folder}")
        img = nib.load(str(path))
        expected = np.diag([SPACING, SPACING, SPACING, 1.0])
        expected[:3, 3] = ORIGIN
        if img.shape != SHAPE or not np.allclose(img.affine, expected, atol=1e-4):
            raise SystemExit(f"error: {path} is not on the expected 0.5 mm grid")
        out[kind] = (np.asarray(img.dataobj) != 0)[::step, ::step, ::step]
    return out


def nifti_bytes(mask: np.ndarray) -> bytes:
    affine = np.diag([SPACING, SPACING, SPACING, 1.0])
    affine[:3, 3] = ORIGIN
    hdr = nib.Nifti1Header()
    hdr.set_data_dtype(np.uint8)
    hdr.set_data_shape(SHAPE)
    hdr.set_zooms((SPACING, SPACING, SPACING))
    hdr.set_xyzt_units("mm")
    hdr.set_sform(affine, code=4)
    hdr.set_qform(affine, code=4)
    hdr.set_slope_inter(1.0, 0.0)
    hdr["descrip"] = b"dbsloc subcortical mask (specs/18 3.3a)"
    hdr.set_data_offset(352)
    buf = io.BytesIO()
    hdr.write_to(buf)
    if buf.tell() != 352:
        raise SystemExit(f"error: unexpected header size {buf.tell()}")
    buf.write(mask.astype(np.uint8).tobytes(order="F"))
    return buf.getvalue()


def gz_bytes(payload: bytes) -> bytes:
    out = io.BytesIO()
    with gzip.GzipFile(
        filename="", mode="wb", fileobj=out, compresslevel=9, mtime=0
    ) as gz:
        gz.write(payload)
    return out.getvalue()


def report(
    masks: dict[str, np.ndarray], step: int, leaddbs: dict[str, np.ndarray] | None
) -> None:
    for kind, mask in masks.items():
        print(f"{kind}: {describe(mask, step)}")
        if leaddbs is not None:
            print(
                f"  Lead-DBS: {describe(leaddbs[kind], step)}; "
                f"Dice {dice(mask, leaddbs[kind]):.3f}"
            )


def fit_loss(p: np.ndarray, model: Model, kind: str, target: np.ndarray) -> float:
    q = np.array(p, dtype=np.float64)
    q[1] = max(q[1], 0.0)
    q[4:7] = np.maximum(q[4:7], 0.5)
    return -dice(model.build(kind, tuple(q)), target)


def fit(model: Model, leaddbs: dict[str, np.ndarray], evaluations: int) -> None:
    for kind in ("coarse", "fine"):
        start = np.array(FIT_START[kind], dtype=np.float64)
        res = optimize.minimize(
            fit_loss,
            start,
            args=(model, kind, leaddbs[kind]),
            method="Nelder-Mead",
            options={"maxfev": evaluations, "xatol": 0.05, "fatol": 1e-4},
        )
        best = [round(float(v), 1) for v in res.x]
        best[1] = max(best[1], 0.0)
        print(f"{kind}: Dice {-res.fun:.4f} at", dict(zip(PARAMETER_NAMES, best)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--cache", type=Path, default=None, help="folder for the downloaded MASSP files"
    )
    ap.add_argument(
        "--offline", action="store_true", help="never download; fail on a missing file"
    )
    ap.add_argument(
        "--leaddbs",
        type=Path,
        default=None,
        help="Lead-DBS subcortical folder (templates/space/MNI152NLin2009bAsym/subcortical) for the report and --fit",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="compare the content of the shipped files with a fresh build instead of writing them",
    )
    ap.add_argument(
        "--fit",
        type=int,
        metavar="N",
        default=0,
        help="fit the parameters on the 1 mm grid with N evaluations per mask (needs --leaddbs)",
    )
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    massp = fetch_massp(args.cache or default_cache(), args.offline)
    structures = load_structures(massp)
    brain = load_brain_mask()
    if args.fit:
        if args.leaddbs is None:
            raise SystemExit("error: --fit needs --leaddbs")
        fit(Model(structures, brain, 2), load_leaddbs(args.leaddbs, 2), args.fit)
        return 0
    model = Model(structures, brain, 1)
    masks = {kind: model.build(kind, PARAMETERS[kind]) for kind in OUTPUTS}
    report(masks, 1, load_leaddbs(args.leaddbs, 1) if args.leaddbs else None)
    status = 0
    for kind, name in OUTPUTS.items():
        payload = nifti_bytes(masks[kind])
        digest = hashlib.sha256(payload).hexdigest()
        target = args.out / name
        if args.check:
            try:
                same = gzip.decompress(target.read_bytes()) == payload
            except OSError, EOFError, zlib.error:
                same = False
            word = "same content" if same else "DIFFERS"
            print(f"{target}: {word} (uncompressed sha256 {digest})")
            status |= 0 if same else 1
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(gz_bytes(payload))
            print(f"wrote {target} (uncompressed sha256 {digest})")
    return status


if __name__ == "__main__":
    raise SystemExit(main())

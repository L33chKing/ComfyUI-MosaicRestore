"""Model registry and lazy-download helpers.

We keep this module dependency-free (only ``urllib`` from the stdlib + ``folder_paths``
from ComfyUI) so it can be imported during ``__init__`` without forcing a
torch/ultralytics import. The actual restoration code in :mod:`.pipeline`
imports torch on demand.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("ComfyUI-MosaicRestore.registry")


# ---------------------------------------------------------------------------
# Storage location
# ---------------------------------------------------------------------------

def get_models_dir() -> str:
    """Return the directory where mosaic restore weights are cached.

    Uses ``ComfyUI/models/mosaic_restore`` when ComfyUI's ``folder_paths`` is
    available, otherwise falls back to a sibling ``models/`` dir under this
    custom-node folder. Both layouts are picked up by ``resolve_model_path``.
    """
    try:
        import folder_paths  # type: ignore  # provided by ComfyUI runtime
        base = folder_paths.models_dir
    except Exception:
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models_cache")
    target = os.path.join(base, "mosaic_restore")
    os.makedirs(target, exist_ok=True)
    return target


# ---------------------------------------------------------------------------
# Model entries
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelEntry:
    """Description of a downloadable model file."""

    name: str            # user-facing name shown in the node combo
    filename: str        # on-disk filename inside ``get_models_dir()``
    url: str             # primary download URL
    family: str          # 'detection' | 'restoration'
    backend: str         # 'yolo11' | 'basicvsrpp' | 'deepmosaics'
    sha256: Optional[str] = None  # optional integrity check
    description: str = ""


# All weights are hosted on the official lada HuggingFace repo. URLs use the
# ``resolve/main`` form so they redirect to the actual blob storage.
_HF_BASE = "https://huggingface.co/ladaapp/lada/resolve/main"

DETECTION_MODELS: dict[str, ModelEntry] = {
    "v3.1-fast": ModelEntry(
        name="v3.1-fast",
        filename="lada_mosaic_detection_model_v3.1_fast.pt",
        url=f"{_HF_BASE}/lada_mosaic_detection_model_v3.1_fast.pt",
        family="detection",
        backend="yolo11",
        sha256="25d62894c16bba00468f3bcc160360bb84726b2f92751b5e235578bf2f9b0820",
        description="Older fast YOLO detector.",
    ),
    "v3.1-accurate": ModelEntry(
        name="v3.1-accurate",
        filename="lada_mosaic_detection_model_v3.1_accurate.pt",
        url=f"{_HF_BASE}/lada_mosaic_detection_model_v3.1_accurate.pt",
        family="detection",
        backend="yolo11",
        sha256="2b6e5d6cd5a795a4dcc1205b817a7323a4bd3725cef1a7de3a172cb5689f0368",
        description="Older accurate YOLO detector.",
    ),
    "v4-fast": ModelEntry(
        name="v4-fast",
        filename="lada_mosaic_detection_model_v4_fast.pt",
        url=f"{_HF_BASE}/lada_mosaic_detection_model_v4_fast.pt",
        family="detection",
        backend="yolo11",
        sha256="9a6b660d1d3e3797d39515e08b0e72fcc59815f38279faa7a4ab374ab2c1e3b4",
        description="Default. Recommended fast YOLO detector.",
    ),
    "v4-accurate": ModelEntry(
        name="v4-accurate",
        filename="lada_mosaic_detection_model_v4_accurate.pt",
        url=f"{_HF_BASE}/lada_mosaic_detection_model_v4_accurate.pt",
        family="detection",
        backend="yolo11",
        sha256="c244d7e49d8f88e264b8dc15f91fb21f5908ad8fb6f300b7bc88462d0801bc1f",
        description="Slightly more accurate, slower.",
    ),
}

RESTORATION_MODELS: dict[str, ModelEntry] = {
    # ``generic_v1.2`` is the latest general-purpose restoration checkpoint
    # (78 MB inference-only weights). lada upstream also ships a ``_full`` 287 MB
    # variant — that file contains the same model weights bundled with the
    # training-time optimizer state, so we intentionally do not list it.
    "basicvsrpp-v1.2": ModelEntry(
        name="basicvsrpp-v1.2",
        filename="lada_mosaic_restoration_model_generic_v1.2.pth",
        url=f"{_HF_BASE}/lada_mosaic_restoration_model_generic_v1.2.pth",
        family="restoration",
        backend="basicvsrpp",
        sha256="d404152576ce64fb5b2f315c03062709dac4f5f8548934866cd01c823c8104ee",
        description="Default. Latest lada generic restoration model.",
    ),
    "basicvsrpp-v1.1": ModelEntry(
        name="basicvsrpp-v1.1",
        filename="lada_mosaic_restoration_model_generic_v1.1.pth",
        url=f"{_HF_BASE}/lada_mosaic_restoration_model_generic_v1.1.pth",
        family="restoration",
        backend="basicvsrpp",
        sha256="6ec6542dde73fbc2086d252a041b41881e3194eaa0bac964348e6f7e8aad007c",
        description="Older lada generic restoration model.",
    ),
    "basicvsrpp-bj-pov": ModelEntry(
        name="basicvsrpp-bj-pov",
        filename="lada_mosaic_restoration_model_bj_pov.pth",
        url=f"{_HF_BASE}/lada_mosaic_restoration_model_bj_pov.pth",
        family="restoration",
        backend="basicvsrpp",
        sha256="b79de6fcb1fcafd3ce7c954f4ac788be448ec2d82c6e688aaf18b8ba48fb5b47",
        description="Specialized lada restoration model for BJ/POV content.",
    ),
    "deepmosaics": ModelEntry(
        name="deepmosaics",
        filename="clean_youknow_video.pth",
        # Original DeepMosaics weight; mirrored by the lada project under the
        # ``lada-3rd-party`` HF repo. The Google Drive copy used by lada upstream
        # requires a confirm cookie, so we use the HF mirror.
        url="https://huggingface.co/ladaapp/lada-3rd-party/resolve/main/clean_youknow_video.pth",
        family="restoration",
        backend="deepmosaics",
        sha256="5643ca297c13920b8ffd39a0d85296e494683a69e5e8204d662653d24c582766",
        description="Legacy DeepMosaics model. Comparison baseline.",
    ),
}


def list_detection_model_names() -> list[str]:
    """Return detection model names in display order, default first."""
    order = ["v4-fast", "v4-accurate", "v3.1-fast", "v3.1-accurate"]
    return [n for n in order if n in DETECTION_MODELS] + [
        n for n in DETECTION_MODELS if n not in order
    ]


def list_restoration_model_names() -> list[str]:
    """Return restoration model names in display order, default first."""
    order = ["basicvsrpp-v1.2", "basicvsrpp-v1.1", "basicvsrpp-bj-pov", "deepmosaics"]
    return [n for n in order if n in RESTORATION_MODELS] + [
        n for n in RESTORATION_MODELS if n not in order
    ]


# ---------------------------------------------------------------------------
# Resolution + download
# ---------------------------------------------------------------------------

def _candidate_paths(filename: str) -> list[str]:
    """All on-disk locations we will look up before downloading.

    Order matters — we prefer the canonical ``mosaic_restore`` cache, then the
    custom-node fallback, then a few legacy lada-style locations a user might
    have copied weights into.
    """
    paths = [os.path.join(get_models_dir(), filename)]

    # Custom-node-local fallback (used when ComfyUI's folder_paths is missing).
    local = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "models_cache", "mosaic_restore", filename
    )
    if local not in paths:
        paths.append(local)

    # ComfyUI sometimes stores arbitrary weights under ``models/checkpoints``;
    # the user may have manually dropped a lada weight there.
    try:
        import folder_paths  # type: ignore

        for sub in ("checkpoints", "ultralytics", "yolo", "loras"):
            p = os.path.join(folder_paths.models_dir, sub, filename)
            if p not in paths:
                paths.append(p)
    except Exception:
        pass

    return paths


def _verify_sha256(path: str, expected: str) -> bool:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual.lower() != expected.lower():
        logger.warning(
            "SHA256 mismatch for %s: expected %s got %s — file will be removed and re-downloaded.",
            path,
            expected,
            actual,
        )
        return False
    return True


def _http_download(url: str, dst: str) -> None:
    """Download ``url`` to ``dst`` atomically.

    Writes to a sibling ``.part`` file then renames into place so a partial
    download cannot leave a corrupt model in the cache.
    """
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp_dir = os.path.dirname(dst)
    fd, tmp_path = tempfile.mkstemp(prefix=".dl-", suffix=".part", dir=tmp_dir)
    os.close(fd)

    headers = {"User-Agent": "ComfyUI-MosaicRestore/0.1 (+https://github.com/ladaapp/lada)"}
    req = urllib.request.Request(url, headers=headers)
    logger.info("Downloading %s -> %s", url, dst)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as out:
            total = resp.headers.get("Content-Length")
            total_int = int(total) if total and total.isdigit() else None
            shutil.copyfileobj(resp, out, length=1 << 20)
            if total_int is not None:
                got = os.path.getsize(tmp_path)
                if got != total_int:
                    raise IOError(
                        f"download truncated: expected {total_int} bytes, got {got}"
                    )
        os.replace(tmp_path, dst)
    except Exception:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


def resolve_model_path(entry: ModelEntry, *, allow_download: bool = True) -> str:
    """Return the local path for ``entry``, downloading if necessary.

    Raises:
        FileNotFoundError: if the file isn't on disk and downloading is
            disabled or fails.
    """
    for path in _candidate_paths(entry.filename):
        if os.path.exists(path) and os.path.getsize(path) > 0:
            if entry.sha256 and not _verify_sha256(path, entry.sha256):
                try:
                    os.remove(path)
                except OSError:
                    pass
                continue
            return path

    if not allow_download:
        raise FileNotFoundError(
            f"Model {entry.name} not found locally and downloading is disabled. "
            f"Searched: {_candidate_paths(entry.filename)}"
        )

    target = os.path.join(get_models_dir(), entry.filename)
    try:
        _http_download(entry.url, target)
    except (urllib.error.URLError, urllib.error.HTTPError, IOError) as e:
        raise FileNotFoundError(
            f"Failed to download {entry.name} from {entry.url}: {e}"
        ) from e

    if entry.sha256 and not _verify_sha256(target, entry.sha256):
        try:
            os.remove(target)
        except OSError:
            pass
        raise IOError(f"SHA256 mismatch after downloading {entry.name}")

    return target


def get_detection_entry(name: str) -> ModelEntry:
    if name not in DETECTION_MODELS:
        raise KeyError(f"Unknown detection model: {name}")
    return DETECTION_MODELS[name]


def get_restoration_entry(name: str) -> ModelEntry:
    if name not in RESTORATION_MODELS:
        raise KeyError(f"Unknown restoration model: {name}")
    return RESTORATION_MODELS[name]

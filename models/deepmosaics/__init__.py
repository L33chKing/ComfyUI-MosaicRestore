"""DeepMosaics BVDNet generator (vendored).

Trimmed port of ``HypoX64/DeepMosaics`` ``BVDNet`` and the pieces of
``model_util`` it needs (``SpectralNorm`` shim + ``ResnetBlockSpectralNorm``).
Inference helper :func:`restore_video_frames` is a thin reimplementation of
``lada/models/deepmosaics/inference.py`` operating on already-cropped 256×256
frames.
"""

from .net import BVDNet, define_G, load_deepmosaics_checkpoint
from .infer import restore_frames

__all__ = [
    "BVDNet",
    "define_G",
    "load_deepmosaics_checkpoint",
    "restore_frames",
]

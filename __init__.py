"""ComfyUI-MosaicRestore — lightweight mosaic-removal node based on lada.

Exposes a single node, ``MosaicRestore``, that takes a ComfyUI ``IMAGE`` tensor
(or a batch of images) and returns a tensor of the same shape with detected
mosaic regions restored.

The heavy lifting (YOLO detection, BasicVSR++ / DeepMosaics restoration) lives
in :mod:`.pipeline`. Model weights are downloaded lazily into
``ComfyUI/models/mosaic_restore/`` the first time a given model is selected.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("ComfyUI-MosaicRestore")

try:
    from .nodes import MosaicRestoreNode

    NODE_CLASS_MAPPINGS = {
        "MosaicRestore": MosaicRestoreNode,
    }
    NODE_DISPLAY_NAME_MAPPINGS = {
        "MosaicRestore": "Mosaic Restore",
    }
except Exception as exc:  # pragma: no cover - surface import errors in the UI
    # Don't take down the whole ComfyUI launch if a runtime dep is missing —
    # report the failure and expose an empty mapping so other custom nodes
    # continue to load.
    logger.exception("Failed to import MosaicRestore node: %s", exc)
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

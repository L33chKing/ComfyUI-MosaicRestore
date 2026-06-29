"""YOLO11 mosaic detector wrapper.

The lada team trained their detection models with the ``ultralytics`` package
(YOLO11 segmentation). We use the same package directly here — it's a
runtime-only dependency installed lazily on first use, and is already
required by many other ComfyUI custom nodes (Impact Pack, Was-NodeSuite,
etc.) so most users will already have it.

Public surface
--------------

- :class:`MosaicDetector` — wraps an ultralytics ``YOLO`` model and exposes
  :meth:`MosaicDetector.detect` which returns a list of ``(box, mask)``
  tuples for one image.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from typing import List, Tuple

import numpy as np
import torch

from .image_ops import Box, mask_to_box, yolo_mask_to_numpy

logger = logging.getLogger("ComfyUI-MosaicRestore.detector")


def _ensure_ultralytics() -> None:
    """Import ``ultralytics`` lazily, pip-installing it on first miss.

    We deliberately don't pin a version here — ultralytics is fairly stable
    across YOLO11 releases and the lada checkpoints work with any 8.x and
    later. If install fails the caller will see the original ImportError.
    """
    try:
        import ultralytics  # noqa: F401
        return
    except ImportError:
        pass

    logger.warning(
        "Installing 'ultralytics' (required for mosaic detection). This will run pip once."
    )
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade", "ultralytics"]
    try:
        subprocess.check_call(cmd)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            "Failed to install 'ultralytics'. Install it manually with:\n"
            f"    {' '.join(cmd)}"
        ) from e
    # Re-import to verify and to populate sys.modules.
    import ultralytics  # noqa: F401


class MosaicDetector:
    """Lightweight ultralytics-based mosaic segmenter.

    Args:
        model_path: Path to a lada YOLO11 segmentation checkpoint
            (``lada_mosaic_detection_model_v4_*.pt`` etc.).
        device: torch device to run the model on.
        conf: confidence threshold for accepted detections (lada uses 0.15).
        imgsz: model input size; YOLO11 was trained at 640.
        classes: optional list of class IDs to keep. lada uses class 0 for
            NSFW mosaics; passing ``[0]`` filters out face/head SFW mosaics.
        fp16: if True, run inference in half precision.
    """

    def __init__(
        self,
        model_path: str,
        device: torch.device,
        *,
        conf: float = 0.15,
        imgsz: int = 640,
        classes: list[int] | None = None,
        fp16: bool = False,
    ) -> None:
        _ensure_ultralytics()
        from ultralytics import YOLO  # imported lazily

        self.device = device
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.classes = list(classes) if classes else None
        self.fp16 = bool(fp16)

        # Load + warm up the YOLO model. Ultralytics handles the wrapping,
        # NMS, and mask decoding for us.
        self.model = YOLO(model_path)
        # Force the underlying torch model to the right device + dtype.
        try:
            self.model.to(self.device)
        except Exception:
            # Older ultralytics versions don't expose a top-level ``.to``.
            pass

    @torch.inference_mode()
    def detect_batch(
        self,
        frames_bgr: List[np.ndarray],
        *,
        max_batch: int = 16,
    ) -> List[List[Tuple[Box, np.ndarray]]]:
        """Run YOLO segmentation on a list of frames in batched GPU calls.

        Equivalent to ``[self.detect(f) for f in frames_bgr]`` but feeds
        ultralytics multiple frames per ``predict`` call, which is roughly an
        order of magnitude faster on CUDA for video-length inputs. Frames are
        chunked at ``max_batch`` to keep activation memory bounded; the lada
        v4_accurate detector at 640px and batch 16 fits well under 1 GB.

        Returns a list of detection lists, one per input frame, in input order.
        Empty inner lists mean "no mosaic detected on this frame".
        """
        if not frames_bgr:
            return []
        for f in frames_bgr:
            if f.dtype != np.uint8 or f.ndim != 3 or f.shape[2] != 3:
                raise ValueError(
                    "detect_batch() expects (H, W, 3) uint8 BGR images, got "
                    f"shape={f.shape} dtype={f.dtype}"
                )

        out_all: List[List[Tuple[Box, np.ndarray]]] = []
        for start in range(0, len(frames_bgr), max_batch):
            chunk = frames_bgr[start : start + max_batch]
            results = self.model.predict(
                source=list(chunk),
                conf=self.conf,
                imgsz=self.imgsz,
                classes=self.classes,
                device=self.device,
                half=self.fp16,
                verbose=False,
                save=False,
                stream=False,
            )
            # Ultralytics returns one Results per input image, in input order.
            for src_frame, r in zip(chunk, results):
                h, w = src_frame.shape[:2]
                per_frame: List[Tuple[Box, np.ndarray]] = []
                if r.masks is None or r.boxes is None:
                    out_all.append(per_frame)
                    continue
                mask_data = r.masks.data  # (N, H', W') tensor
                for i in range(mask_data.shape[0]):
                    mask = yolo_mask_to_numpy(mask_data[i], (h, w))
                    box = mask_to_box(mask)
                    if box is None:
                        continue
                    per_frame.append((box, mask))
                out_all.append(per_frame)
        return out_all

    @torch.inference_mode()
    def detect(self, image_bgr: np.ndarray) -> List[Tuple[Box, np.ndarray]]:
        """Run mosaic segmentation on a single image.

        Args:
            image_bgr: ``(H, W, 3)`` uint8 BGR image.

        Returns:
            List of ``(box, mask)`` tuples. ``box`` is ``(top, left, bottom, right)``
            inclusive coords in the original image. ``mask`` is a ``(H, W)``
            uint8 mask where 255 marks the segmented mosaic region. The list
            is empty if no mosaic is detected.
        """
        if image_bgr.dtype != np.uint8 or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError(
                f"detect() expects a (H, W, 3) uint8 BGR image, got shape={image_bgr.shape} "
                f"dtype={image_bgr.dtype}"
            )

        # First pass with class filter applied — matches lada's behaviour.
        results = self.model.predict(
            source=image_bgr,
            conf=self.conf,
            imgsz=self.imgsz,
            classes=self.classes,
            device=self.device,
            half=self.fp16,
            verbose=False,
            save=False,
        )
        if not results:
            return []

        out: List[Tuple[Box, np.ndarray]] = []
        h, w = image_bgr.shape[:2]
        for r in results:
            if r.masks is None or r.boxes is None:
                continue
            mask_data = r.masks.data  # (N, H, W) tensor at orig resolution
            for i in range(mask_data.shape[0]):
                mask = yolo_mask_to_numpy(mask_data[i], (h, w))
                box = mask_to_box(mask)
                if box is None:
                    continue
                out.append((box, mask))

        # Diagnostic: if the class filter wiped everything out, re-run without
        # it and log what raw classes / confidences the model is producing.
        # This is the typical failure mode for newer detectors that re-index
        # their classes (e.g. lada v4 vs v3).
        if not out and self.classes is not None:
            try:
                raw = self.model.predict(
                    source=image_bgr,
                    conf=max(0.01, self.conf * 0.5),
                    imgsz=self.imgsz,
                    classes=None,
                    device=self.device,
                    half=self.fp16,
                    verbose=False,
                    save=False,
                )
                summary: list[str] = []
                for r in raw:
                    if r.boxes is None:
                        continue
                    cls = r.boxes.cls.detach().cpu().tolist() if hasattr(r.boxes, "cls") else []
                    confs = r.boxes.conf.detach().cpu().tolist() if hasattr(r.boxes, "conf") else []
                    for c, p in zip(cls, confs):
                        summary.append(f"cls={int(c)} conf={p:.3f}")
                if summary:
                    logger.warning(
                        "No detections after class filter %s; raw detections (class-unfiltered, conf>=%.2f): %s",
                        self.classes,
                        max(0.01, self.conf * 0.5),
                        ", ".join(summary[:20]),
                    )
                else:
                    logger.info(
                        "No detections at all (class filter %s, conf=%.2f). The model may not be matching this image, "
                        "or this checkpoint may use a different image-size / preprocessing.",
                        self.classes,
                        self.conf,
                    )
            except Exception:
                logger.exception("Diagnostic re-detect (no class filter) failed.")
        return out

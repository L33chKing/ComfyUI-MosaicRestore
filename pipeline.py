"""End-to-end mosaic restoration pipeline.

Public surface
--------------

- :class:`RestorePipeline` — caches a detection model + restoration model
  pair, exposes :meth:`process_image` that takes a uint8 BGR image and
  returns the restored uint8 BGR image.

The pipeline is image-only (no video/temporal coupling). For each detected
mosaic it builds a 5-frame "video" of identical frames, runs the restoration
model, and blends the central restored frame back into the input. This is
the simplest sound mode for adapting a video-trained model to a still image.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import torch

from . import image_ops
from .registry import (
    ModelEntry,
    get_detection_entry,
    get_restoration_entry,
    resolve_model_path,
)

logger = logging.getLogger("ComfyUI-MosaicRestore.pipeline")

# Restoration models are trained on 256x256 crops.
RESTORE_CROP_SIZE = 256
# Number of replicated frames passed to the temporal restoration model.
# DeepMosaics needs exactly 5 (T = 2N+1 with N=2). BasicVSR++ accepts any
# T >= 2, but 5 keeps the two paths symmetrical and the cost is modest.
NUM_FRAMES = 5


# ---------------------------------------------------------------------------
# Pipeline state caching
# ---------------------------------------------------------------------------

@dataclass
class _DetectorCache:
    name: str
    device: torch.device
    fp16: bool
    detector: object  # MosaicDetector — typed loosely to avoid an import cycle


@dataclass
class _RestorerCache:
    name: str
    backend: str  # 'basicvsrpp' | 'deepmosaics'
    device: torch.device
    fp16: bool
    model: torch.nn.Module


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class RestorePipeline:
    """Persistent pipeline that lazily loads the detection + restoration models.

    Models are reloaded automatically when the user changes the
    ``detection_model`` / ``restoration_model`` selection or switches device.
    """

    def __init__(self) -> None:
        self._det: Optional[_DetectorCache] = None
        self._rst: Optional[_RestorerCache] = None

    # ------------------------------------------------------------------
    # Model management
    # ------------------------------------------------------------------

    def _ensure_detector(self, name: str, device: torch.device, fp16: bool, *, only_nsfw: bool):
        from .detector import MosaicDetector  # lazy import; pulls ultralytics

        classes = [0] if only_nsfw else None
        if (
            self._det is not None
            and self._det.name == name
            and self._det.device == device
            and self._det.fp16 == fp16
            and getattr(self._det.detector, "classes", None) == classes
        ):
            return self._det.detector

        entry = get_detection_entry(name)
        path = resolve_model_path(entry)
        logger.info("Loading mosaic detection model %s from %s", name, path)
        det = MosaicDetector(
            path,
            device,
            conf=0.15,
            classes=classes,
            fp16=fp16,
        )
        self._det = _DetectorCache(name=name, device=device, fp16=fp16, detector=det)
        return det

    def _ensure_restorer(self, name: str, device: torch.device, fp16: bool):
        if (
            self._rst is not None
            and self._rst.name == name
            and self._rst.device == device
            and self._rst.fp16 == fp16
        ):
            return self._rst

        entry: ModelEntry = get_restoration_entry(name)
        path = resolve_model_path(entry)
        logger.info("Loading mosaic restoration model %s (%s) from %s", name, entry.backend, path)

        if entry.backend == "basicvsrpp":
            from .models.basicvsrpp import (
                BasicVSRPlusPlusGanNet,
                load_basicvsrpp_checkpoint,
            )
            net = BasicVSRPlusPlusGanNet(mid_channels=64, num_blocks=15)
            load_basicvsrpp_checkpoint(net, path, device)
            if fp16:
                net = net.half()
            net.eval()
            self._rst = _RestorerCache(
                name=name, backend="basicvsrpp", device=device, fp16=fp16, model=net
            )
        elif entry.backend == "deepmosaics":
            from .models.deepmosaics import (
                define_G,
                load_deepmosaics_checkpoint,
            )
            net = define_G(N=2, n_blocks=4)
            load_deepmosaics_checkpoint(net, path, device)
            if fp16:
                net = net.half()
            net.eval()
            # Stash dtype so the inference helper picks it up.
            net.dtype = torch.float16 if fp16 else torch.float32
            self._rst = _RestorerCache(
                name=name, backend="deepmosaics", device=device, fp16=fp16, model=net
            )
        else:
            raise ValueError(f"Unsupported restoration backend: {entry.backend}")

        return self._rst

    def unload(self) -> None:
        """Drop cached models and free GPU memory."""
        self._det = None
        self._rst = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Restoration core
    # ------------------------------------------------------------------

    def _restore_crop(
        self, crop_bgr: np.ndarray, restorer: _RestorerCache
    ) -> np.ndarray:
        """Restore a single 256x256 BGR crop using the active restoration model."""
        if restorer.backend == "deepmosaics":
            from .models.deepmosaics import restore_frames

            stream = [crop_bgr] * NUM_FRAMES
            restored = restore_frames(restorer.model, stream, restorer.device, dtype=restorer.model.dtype)
            return restored[len(restored) // 2]

        if restorer.backend == "basicvsrpp":
            return self._restore_crop_basicvsrpp(crop_bgr, restorer)

        raise ValueError(f"Unsupported backend: {restorer.backend}")

    @torch.inference_mode()
    def _restore_crop_basicvsrpp(
        self, crop_bgr: np.ndarray, restorer: _RestorerCache
    ) -> np.ndarray:
        """Run the BasicVSR++ model on a 256x256 crop replicated to a T-frame video.

        The lada training pipeline normalizes inputs to [0, 1] in BGR order
        without any channel swap (see lada's ``data_preprocessor`` config:
        ``mean=[0,0,0], std=[255,255,255]``), and the GAN config uses default
        BGR/no-swap, so we keep the crop in BGR throughout.
        """
        device = restorer.device
        dtype = torch.float16 if restorer.fp16 else torch.float32

        # (T, H, W, 3) uint8 -> (1, T, 3, H, W) float in [0, 1]
        stream = np.stack([crop_bgr] * NUM_FRAMES, axis=0)
        t = torch.from_numpy(stream).to(device=device, dtype=dtype)
        t = t.permute(0, 3, 1, 2).div_(255.0).unsqueeze(0)

        out = restorer.model(t)
        # (1, T, 3, H, W) -> central frame as (H, W, 3) uint8 BGR
        center = out[0, NUM_FRAMES // 2].clamp_(0.0, 1.0).mul_(255.0).round_()
        center = center.to(dtype=torch.uint8).permute(1, 2, 0).cpu().numpy()
        return center

    # ------------------------------------------------------------------
    # Top-level entrypoint
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def process_image(
        self,
        image_bgr: np.ndarray,
        *,
        detection_model: str,
        restoration_model: str,
        device: torch.device,
        fp16: bool = True,
        detect_face_mosaics: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Detect and restore all mosaics in ``image_bgr``.

        Returns ``(restored, detection_mask)``. ``restored`` is a fresh uint8
        BGR image of the same shape. ``detection_mask`` is a uint8 ``(H, W)``
        mask where 255 marks any region the detector flagged (union over all
        detections). The input is not modified in place.
        """
        if image_bgr.dtype != np.uint8 or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("process_image expects a (H, W, 3) uint8 BGR image")

        # NSFW-only detection means class=[0]; if face mosaics should also
        # count, we keep all classes (matches lada's ``detect_face_mosaics`` flag).
        det = self._ensure_detector(
            detection_model, device, fp16, only_nsfw=not detect_face_mosaics
        )
        restorer = self._ensure_restorer(restoration_model, device, fp16)

        h, w = image_bgr.shape[:2]
        union_mask = np.zeros((h, w), dtype=np.uint8)

        detections = det.detect(image_bgr)
        if not detections:
            return image_bgr.copy(), union_mask

        out = image_bgr.copy()
        for box, mask in detections:
            np.maximum(union_mask, mask, out=union_mask)
            self._apply_one(out, box, mask, restorer)
        return out, union_mask

    # ------------------------------------------------------------------
    # Per-detection apply: crop -> resize -> restore -> resize back -> blend
    # ------------------------------------------------------------------

    def _apply_one(
        self,
        frame: np.ndarray,
        box: image_ops.Box,
        mask: np.ndarray,
        restorer: _RestorerCache,
    ) -> None:
        # 1. Expand and crop to 256x256 working canvas.
        cropped_img, cropped_mask, cropped_box, _scale = image_ops.crop_to_box(
            box,
            frame,
            mask,
            (RESTORE_CROP_SIZE, RESTORE_CROP_SIZE),
            max_box_expansion_factor=1.0,
            border_size=0.06,
        )
        orig_crop_shape = cropped_img.shape  # (h, w, 3)

        # 2. Resize so the longer side is RESTORE_CROP_SIZE, then pad to square.
        ch, cw = orig_crop_shape[:2]
        scale = min(RESTORE_CROP_SIZE / cw, RESTORE_CROP_SIZE / ch)
        new_h = max(1, int(round(ch * scale)))
        new_w = max(1, int(round(cw * scale)))
        crop_resized = image_ops.resize(
            cropped_img, (new_h, new_w), interpolation=cv2.INTER_LINEAR
        )
        mask_resized = image_ops.resize(
            cropped_mask, (new_h, new_w), interpolation=cv2.INTER_NEAREST
        )

        pad_mode = "reflect" if restorer.backend == "basicvsrpp" else "zero"
        crop_padded, pad = image_ops.pad_image(
            crop_resized, RESTORE_CROP_SIZE, RESTORE_CROP_SIZE, mode=pad_mode
        )
        mask_padded, _ = image_ops.pad_image(
            mask_resized, RESTORE_CROP_SIZE, RESTORE_CROP_SIZE, mode="zero"
        )

        # 3. Run the restoration model.
        restored_padded = self._restore_crop(crop_padded, restorer)

        # 4. Undo padding / resize so the output matches ``orig_crop_shape``.
        restored = image_ops.unpad_image(restored_padded, pad)
        restored = image_ops.resize(
            restored, orig_crop_shape[:2], interpolation=cv2.INTER_LINEAR
        )
        # Mask is also unpadded + back to original crop size for the blend.
        mask_back = image_ops.unpad_image(mask_padded, pad)
        mask_back = image_ops.resize(
            mask_back, orig_crop_shape[:2], interpolation=cv2.INTER_NEAREST
        )

        # 5. Soft alpha blend back into the frame at ``cropped_box``.
        m_t = torch.from_numpy(mask_back)
        blend_mask = image_ops.create_blend_mask(m_t.float() / 255.0)
        bm_np = blend_mask.numpy().astype(np.float32)
        # Ensure shape matches the ROI exactly.
        roi_h = cropped_box[2] - cropped_box[0] + 1
        roi_w = cropped_box[3] - cropped_box[1] + 1
        if (bm_np.shape[0], bm_np.shape[1]) != (roi_h, roi_w):
            bm_np = cv2.resize(bm_np, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)
        if restored.shape[:2] != (roi_h, roi_w):
            restored = cv2.resize(restored, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)

        image_ops.blend_into_frame(frame, restored, bm_np, cropped_box)

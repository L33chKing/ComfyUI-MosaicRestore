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
from typing import List, Optional, Tuple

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
# Number of replicated frames passed to the temporal restoration model when
# we only have a single still image to work with. DeepMosaics needs exactly 5
# (T = 2N+1 with N=2). BasicVSR++ accepts any T >= 2; 5 keeps the two paths
# symmetrical when the input is a single frame.
NUM_FRAMES = 5

# Chunk size for the video path. Matches lada's CLI default of 180 frames —
# the whole track goes through BasicVSR++ in one forward pass unless it's
# longer than this, in which case we split into back-to-back chunks (no
# overlap, mirroring lada). The model itself does bidirectional propagation
# inside each chunk.
DEFAULT_MAX_CLIP_LENGTH = 180

# Pan-augmented single-image TTA. When the input is a single still, we
# synthesize a tiny "video" by applying these (dx, dy) sub-pixel translations
# to the same 256x256 crop, run BasicVSR++ across all of them in one forward
# pass, un-shift each output, then average. The flow network now sees actual
# motion to lock onto, which dramatically beats feeding 5 identical frames.
# Shifts are intentionally small (1–2 px) to keep the mosaic centred and the
# reflect-padded borders harmless.
_SINGLE_IMAGE_PAN_SHIFTS: tuple[tuple[float, float], ...] = (
    (-2.0, -2.0),
    (-1.0,  0.0),
    ( 0.0,  0.0),
    ( 1.0,  0.0),
    ( 2.0,  2.0),
)

# IoU threshold for chaining per-frame detections into a temporal track.
# Lada's tracking (``Scene.belongs`` -> ``box_overlap``) only requires that
# the boxes intersect at all — no area-fraction threshold. We mirror that by
# using a near-zero IoU cut. A non-zero floor is kept to ignore detections
# that share a single corner pixel from float-rounding noise.
TRACK_IOU_THRESHOLD = 1e-3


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
        """Run BasicVSR++ on a single 256x256 crop using *pan-augmented TTA*.

        BasicVSR++ derives most of its quality from optical-flow-guided
        bidirectional propagation across distinct frames; feeding 5 identical
        copies of the crop (the obvious single-image fallback) gives the flow
        network zero motion to lock onto and the model degenerates into a
        weak single-image restorer.

        Instead we synthesize a tiny "video" by applying small sub-pixel
        translations from :data:`_SINGLE_IMAGE_PAN_SHIFTS` to the same crop.
        The flow network now sees real, consistent translation; the network
        output is then un-shifted and averaged. Reflect-padded warp at the
        edges means the mosaic centre always stays within the inferable region.

        Lada's training pipeline normalizes inputs to ``[0, 1]`` in BGR order
        without any channel swap (``mean=[0,0,0], std=[255,255,255]``), and
        the GAN config uses default BGR/no-swap, so we keep BGR throughout.
        """
        device = restorer.device
        dtype = torch.float16 if restorer.fp16 else torch.float32

        h, w = crop_bgr.shape[:2]
        shifted: list[np.ndarray] = []
        for dx, dy in _SINGLE_IMAGE_PAN_SHIFTS:
            if dx == 0.0 and dy == 0.0:
                shifted.append(crop_bgr)
                continue
            mat = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
            shifted.append(
                cv2.warpAffine(
                    crop_bgr,
                    mat,
                    (w, h),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REFLECT,
                )
            )

        # (T, H, W, 3) uint8 -> (1, T, 3, H, W) float in [0, 1]
        stream = np.stack(shifted, axis=0)
        t = torch.from_numpy(stream).to(device=device, dtype=dtype)
        t = t.permute(0, 3, 1, 2).div_(255.0).unsqueeze(0)

        out = restorer.model(t)  # (1, T, 3, H, W)
        out_np = (
            out[0].clamp_(0.0, 1.0).mul_(255.0).round_().to(dtype=torch.uint8)
            .permute(0, 2, 3, 1).cpu().numpy()
        )

        # Reverse each pan and accumulate. Identity shifts skip the warp to
        # avoid the small interpolation loss they would otherwise incur.
        accum = np.zeros((h, w, 3), dtype=np.float32)
        for i, (dx, dy) in enumerate(_SINGLE_IMAGE_PAN_SHIFTS):
            frame = out_np[i]
            if dx == 0.0 and dy == 0.0:
                accum += frame.astype(np.float32)
                continue
            mat = np.float32([[1.0, 0.0, -dx], [0.0, 1.0, -dy]])
            accum += cv2.warpAffine(
                frame,
                mat,
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REFLECT,
            ).astype(np.float32)

        accum /= len(_SINGLE_IMAGE_PAN_SHIFTS)
        return np.clip(accum, 0.0, 255.0).round().astype(np.uint8)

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
        """Single-frame still-image path: 5-replicate restore + blend."""
        crop_padded, mask_padded, meta = self._prepare_crop(
            frame, box, mask, restorer.backend
        )
        restored_padded = self._restore_crop(crop_padded, restorer)
        self._blend_back(frame, restored_padded, mask_padded, meta)

    def _prepare_crop(
        self,
        frame: np.ndarray,
        box: image_ops.Box,
        mask: np.ndarray,
        backend: str,
    ) -> Tuple[np.ndarray, np.ndarray, dict]:
        """Crop -> resize -> pad to ``RESTORE_CROP_SIZE``. Returns ``(crop_padded,
        mask_padded, meta)`` where ``meta`` carries everything :func:`_blend_back`
        needs to undo the geometry and composite the restored patch."""
        cropped_img, cropped_mask, cropped_box, _scale = image_ops.crop_to_box(
            box,
            frame,
            mask,
            (RESTORE_CROP_SIZE, RESTORE_CROP_SIZE),
            max_box_expansion_factor=1.0,
            border_size=0.06,
        )
        orig_crop_shape = cropped_img.shape  # (h, w, 3)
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
        pad_mode = "reflect" if backend == "basicvsrpp" else "zero"
        crop_padded, pad = image_ops.pad_image(
            crop_resized, RESTORE_CROP_SIZE, RESTORE_CROP_SIZE, mode=pad_mode
        )
        mask_padded, _ = image_ops.pad_image(
            mask_resized, RESTORE_CROP_SIZE, RESTORE_CROP_SIZE, mode="zero"
        )
        meta = {
            "cropped_box": cropped_box,
            "orig_crop_shape": orig_crop_shape,
            "pad": pad,
        }
        return crop_padded, mask_padded, meta

    def _blend_back(
        self,
        frame: np.ndarray,
        restored_padded: np.ndarray,
        mask_padded: np.ndarray,
        meta: dict,
    ) -> None:
        """Undo padding + resize from :func:`_prepare_crop` and blend the
        restored patch back into ``frame`` in place."""
        cropped_box = meta["cropped_box"]
        orig_crop_shape = meta["orig_crop_shape"]
        pad = meta["pad"]

        restored = image_ops.unpad_image(restored_padded, pad)
        restored = image_ops.resize(
            restored, orig_crop_shape[:2], interpolation=cv2.INTER_LINEAR
        )
        mask_back = image_ops.unpad_image(mask_padded, pad)
        mask_back = image_ops.resize(
            mask_back, orig_crop_shape[:2], interpolation=cv2.INTER_NEAREST
        )

        # cv2 box-filter blend mask (faster than the torch path; same numerics).
        bm_np = image_ops.create_blend_mask_np(mask_back.astype(np.float32) / 255.0)
        roi_h = cropped_box[2] - cropped_box[0] + 1
        roi_w = cropped_box[3] - cropped_box[1] + 1
        if (bm_np.shape[0], bm_np.shape[1]) != (roi_h, roi_w):
            bm_np = cv2.resize(bm_np, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)
        if restored.shape[:2] != (roi_h, roi_w):
            restored = cv2.resize(restored, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)

        image_ops.blend_into_frame(frame, restored, bm_np, cropped_box)

    # ------------------------------------------------------------------
    # Video / multi-frame restoration path
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def process_batch(
        self,
        frames_bgr: List[np.ndarray],
        *,
        detection_model: str,
        restoration_model: str,
        device: torch.device,
        fp16: bool = True,
        detect_face_mosaics: bool = False,
        max_clip_length: int = DEFAULT_MAX_CLIP_LENGTH,
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Restore a sequence of frames using true temporal context.

        - Detects per-frame independently (lada's behaviour).
        - Chains overlapping per-frame detections into temporal *tracks* via a
          greedy IoU match.
        - For BasicVSR++, breaks each track into chunks of up to
          ``max_clip_length`` frames and runs the whole chunk through the model
          in **one** forward pass — letting the network's bidirectional
          propagation work on real motion instead of replicated stills. This is
          the lada-paper-matching code path and the main quality lever.
        - For DeepMosaics, hands the whole track to ``restore_frames`` which
          slides the architectural T=5 window over the sequence internally.

        Returns ``(restored_frames, masks)`` — both lists of length
        ``len(frames_bgr)``. Each mask is a uint8 ``(H, W)`` union over all
        detections that landed on that frame.
        """
        if not frames_bgr:
            return [], []
        for f in frames_bgr:
            if f.dtype != np.uint8 or f.ndim != 3 or f.shape[2] != 3:
                raise ValueError(
                    "process_batch expects a list of (H, W, 3) uint8 BGR images"
                )

        det = self._ensure_detector(
            detection_model, device, fp16, only_nsfw=not detect_face_mosaics
        )
        restorer = self._ensure_restorer(restoration_model, device, fp16)

        # 1. Detection. Batched through one ``model.predict`` call per chunk so
        # ultralytics can amortise its Python overhead across the GPU run —
        # this is the main reason a 100-frame video can be ~10x faster than
        # detecting frame-by-frame.
        detections_per_frame = det.detect_batch(frames_bgr)

        # 2. Build the union masks now (independent of restoration).
        masks: List[np.ndarray] = []
        for f, dets in zip(frames_bgr, detections_per_frame):
            h, w = f.shape[:2]
            um = np.zeros((h, w), dtype=np.uint8)
            for _, m in dets:
                np.maximum(um, m, out=um)
            masks.append(um)

        # 3. Restoration target — copies; we mutate per detection.
        out_frames: List[np.ndarray] = [f.copy() for f in frames_bgr]

        # 4. Temporal grouping.
        tracks = _track_detections(detections_per_frame, iou_threshold=TRACK_IOU_THRESHOLD)
        if not tracks:
            return out_frames, masks

        # 5. Restore per track.
        for track in tracks:
            if restorer.backend == "basicvsrpp":
                self._restore_track_basicvsrpp(
                    track, out_frames, restorer, max_clip_length=max_clip_length
                )
            else:  # deepmosaics
                self._restore_track_deepmosaics(track, out_frames, restorer)

        return out_frames, masks

    def _prepare_clip(
        self,
        chunk: List[Tuple[int, image_ops.Box, np.ndarray]],
        out_frames: List[np.ndarray],
        backend: str,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[dict], List[int]]:
        """Lada-faithful crop + resize + pad for one *clip*.

        Mirrors ``lada.restorationpipeline.mosaic_detector.Clip.__init__``: each
        frame is cropped at its own detection box, then **every** crop is
        resized using the SAME ``(scale_h, scale_w)`` factor — computed from
        the maximum crop width / height across all frames in the clip. This is
        the key bit our previous per-frame scaling broke: it kept content at a
        consistent scale across the temporal sequence so BasicVSR++'s flow
        network sees actual motion instead of jitter.

        Returns ``(padded_crops, padded_masks, blend_metas, frame_indices)``.
        """
        # Pass 1: per-frame crop_to_box. We don't resize yet because the resize
        # factor depends on the chunk-wide max dimensions.
        cropped_imgs: List[np.ndarray] = []
        cropped_masks: List[np.ndarray] = []
        cropped_boxes: List[image_ops.Box] = []
        frame_indices: List[int] = []

        for f_idx, box, mask in chunk:
            cimg, cmask, cbox, _ = image_ops.crop_to_box(
                box,
                out_frames[f_idx],
                mask,
                (RESTORE_CROP_SIZE, RESTORE_CROP_SIZE),
                max_box_expansion_factor=1.0,
                border_size=0.06,
            )
            cropped_imgs.append(cimg)
            cropped_masks.append(cmask)
            cropped_boxes.append(cbox)
            frame_indices.append(f_idx)

        # Chunk-wide resize factor — matches lada's
        # ``self.get_max_width_height()`` -> ``scale = size/max``.
        max_h = max(ci.shape[0] for ci in cropped_imgs)
        max_w = max(ci.shape[1] for ci in cropped_imgs)
        scale_h = RESTORE_CROP_SIZE / max_h
        scale_w = RESTORE_CROP_SIZE / max_w

        pad_mode = "reflect" if backend == "basicvsrpp" else "zero"

        padded_crops: List[np.ndarray] = []
        padded_masks: List[np.ndarray] = []
        metas: List[dict] = []
        for cimg, cmask, cbox in zip(cropped_imgs, cropped_masks, cropped_boxes):
            crop_shape = cimg.shape  # (h, w, 3)
            new_h = max(1, int(crop_shape[0] * scale_h))
            new_w = max(1, int(crop_shape[1] * scale_w))
            cimg_resized = image_ops.resize(
                cimg, (new_h, new_w), interpolation=cv2.INTER_LINEAR
            )
            cmask_resized = image_ops.resize(
                cmask, (new_h, new_w), interpolation=cv2.INTER_NEAREST
            )
            crop_padded, pad = image_ops.pad_image(
                cimg_resized, RESTORE_CROP_SIZE, RESTORE_CROP_SIZE, mode=pad_mode
            )
            mask_padded, _ = image_ops.pad_image(
                cmask_resized, RESTORE_CROP_SIZE, RESTORE_CROP_SIZE, mode="zero"
            )
            padded_crops.append(crop_padded)
            padded_masks.append(mask_padded)
            metas.append(
                {
                    "cropped_box": cbox,
                    "orig_crop_shape": crop_shape,
                    "pad": pad,
                }
            )
        return padded_crops, padded_masks, metas, frame_indices

    def _restore_track_basicvsrpp(
        self,
        track: List[Tuple[int, image_ops.Box, np.ndarray]],
        out_frames: List[np.ndarray],
        restorer: _RestorerCache,
        *,
        max_clip_length: int,
    ) -> None:
        """Restore one temporal track with BasicVSR++ in ``max_clip_length`` chunks."""
        device = restorer.device
        dtype = torch.float16 if restorer.fp16 else torch.float32

        for start in range(0, len(track), max(1, max_clip_length)):
            chunk = track[start : start + max_clip_length]
            if not chunk:
                continue

            crops, mask_padded_list, metas, frame_indices = self._prepare_clip(
                chunk, out_frames, restorer.backend
            )

            # Special case: a length-1 clip can't benefit from BasicVSR++'s
            # propagation. Use the pan-augmented still path on that frame so
            # the network still gets real flow.
            if len(crops) == 1:
                restored_padded = self._restore_crop_basicvsrpp(crops[0], restorer)
                self._blend_back(
                    out_frames[frame_indices[0]], restored_padded, mask_padded_list[0], metas[0]
                )
                continue

            stream = np.stack(crops, axis=0)  # (T, H, W, 3) uint8 BGR
            t = torch.from_numpy(stream).to(device=device, dtype=dtype)
            t = t.permute(0, 3, 1, 2).div_(255.0).unsqueeze(0)  # (1, T, 3, H, W)
            out = restorer.model(t)
            restored_chunk = (
                out[0].clamp_(0.0, 1.0).mul_(255.0).round_().to(dtype=torch.uint8)
                .permute(0, 2, 3, 1).cpu().numpy()
            )
            for i, f_idx in enumerate(frame_indices):
                self._blend_back(
                    out_frames[f_idx], restored_chunk[i], mask_padded_list[i], metas[i]
                )

    def _restore_track_deepmosaics(
        self,
        track: List[Tuple[int, image_ops.Box, np.ndarray]],
        out_frames: List[np.ndarray],
        restorer: _RestorerCache,
    ) -> None:
        """Restore one temporal track with DeepMosaics.

        Per-frame crops are stacked into a T-length stream and passed to
        ``restore_frames``, which slides DeepMosaics' architectural 5-frame
        window over the stream and emits one restored frame per input. Uses
        the same lada-style shared-scale clip prep as the BasicVSR++ path.
        """
        from .models.deepmosaics import restore_frames

        if len(track) == 1:
            f_idx, box, mask = track[0]
            self._apply_one(out_frames[f_idx], box, mask, restorer)
            return

        crops, mask_padded_list, metas, frame_indices = self._prepare_clip(
            track, out_frames, restorer.backend
        )
        restored_stream = restore_frames(
            restorer.model, crops, restorer.device, dtype=restorer.model.dtype
        )
        for i, f_idx in enumerate(frame_indices):
            self._blend_back(
                out_frames[f_idx], restored_stream[i], mask_padded_list[i], metas[i]
            )


# ---------------------------------------------------------------------------
# Detection tracking helpers
# ---------------------------------------------------------------------------

def _box_iou(a: image_ops.Box, b: image_ops.Box) -> float:
    """IoU of two ``(top, left, bottom, right)`` inclusive boxes."""
    t = max(a[0], b[0])
    l = max(a[1], b[1])
    bb = min(a[2], b[2])
    rr = min(a[3], b[3])
    if t > bb or l > rr:
        return 0.0
    inter = (bb - t + 1) * (rr - l + 1)
    area_a = (a[2] - a[0] + 1) * (a[3] - a[1] + 1)
    area_b = (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
    union = area_a + area_b - inter
    return float(inter) / float(union) if union > 0 else 0.0


def _track_detections(
    detections_per_frame: List[List[Tuple[image_ops.Box, np.ndarray]]],
    *,
    iou_threshold: float = TRACK_IOU_THRESHOLD,
) -> List[List[Tuple[int, image_ops.Box, np.ndarray]]]:
    """Greedy IoU-based detection tracking across consecutive frames.

    Each returned track is a list of ``(frame_idx, box, mask)`` entries — a
    chain of detections that overlap from one frame to the next by at least
    ``iou_threshold``. A track ends the moment the chain breaks (no overlap
    in the next frame); subsequent overlapping detections start a new track.
    This matches lada's *clip* concept: a contiguous detected segment that
    BasicVSR++ can propagate through.
    """
    # Active tracks: dict {track_id: list of (frame_idx, box, mask)}.
    completed: List[List[Tuple[int, image_ops.Box, np.ndarray]]] = []
    active: List[List[Tuple[int, image_ops.Box, np.ndarray]]] = []

    for f_idx, dets in enumerate(detections_per_frame):
        # Match each detection greedily to the best-IoU active track that
        # was last seen in the immediately previous frame.
        prev_active = [tr for tr in active if tr and tr[-1][0] == f_idx - 1]
        used_active: set[int] = set()
        used_det: set[int] = set()

        # Build IoU pairs, greedy-match highest first.
        pairs: List[Tuple[float, int, int]] = []
        for a_idx, tr in enumerate(prev_active):
            last_box = tr[-1][1]
            for d_idx, (box, _mask) in enumerate(dets):
                iou = _box_iou(last_box, box)
                if iou >= iou_threshold:
                    pairs.append((iou, a_idx, d_idx))
        pairs.sort(reverse=True)
        for iou, a_idx, d_idx in pairs:
            if a_idx in used_active or d_idx in used_det:
                continue
            tr = prev_active[a_idx]
            box, mask = dets[d_idx]
            tr.append((f_idx, box, mask))
            used_active.add(a_idx)
            used_det.add(d_idx)

        # Unmatched detections become new tracks.
        for d_idx, (box, mask) in enumerate(dets):
            if d_idx in used_det:
                continue
            active.append([(f_idx, box, mask)])

        # Retire any active track whose last entry is no longer current.
        next_active: List[List[Tuple[int, image_ops.Box, np.ndarray]]] = []
        for tr in active:
            if tr[-1][0] == f_idx:
                next_active.append(tr)
            else:
                completed.append(tr)
        active = next_active

    completed.extend(active)
    return completed

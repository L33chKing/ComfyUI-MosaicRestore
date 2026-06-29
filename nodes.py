"""ComfyUI node definitions for mosaic restoration."""

from __future__ import annotations

import logging
from typing import List

import cv2
import numpy as np
import torch

from .pipeline import RestorePipeline
from .registry import (
    list_detection_model_names,
    list_restoration_model_names,
)

logger = logging.getLogger("ComfyUI-MosaicRestore.node")


# A single shared pipeline keeps the loaded YOLO + restoration models warm
# across consecutive node invocations within the same ComfyUI session. The
# pipeline transparently swaps models if the user picks different ones.
_PIPELINE = RestorePipeline()


def _select_device(preferred: str) -> torch.device:
    """Resolve the user's device choice into a concrete ``torch.device``.

    'auto' picks CUDA when available, then MPS (Apple Silicon), else CPU.
    Explicit choices ('cuda', 'mps', 'cpu') are honored unless unavailable,
    in which case we silently fall back to CPU with a warning.
    """
    if preferred == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if preferred == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        logger.warning("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    if preferred == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        logger.warning("MPS requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device("cpu")


def _comfy_image_to_bgr_list(image: torch.Tensor) -> List[np.ndarray]:
    """Convert a ComfyUI ``IMAGE`` tensor ``(B, H, W, 3)`` float[0,1] RGB
    into a list of ``(H, W, 3)`` uint8 BGR arrays."""
    if image.ndim != 4 or image.shape[-1] != 3:
        raise ValueError(
            f"Expected (B, H, W, 3) IMAGE tensor, got shape {tuple(image.shape)}"
        )
    arr = (
        image.detach()
        .cpu()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .numpy()
    )  # (B, H, W, 3) uint8 RGB
    # RGB -> BGR for the lada-trained models.
    out: List[np.ndarray] = [np.ascontiguousarray(arr[i, :, :, ::-1]) for i in range(arr.shape[0])]
    return out


def _bgr_list_to_comfy_image(frames: List[np.ndarray]) -> torch.Tensor:
    """Inverse of :func:`_comfy_image_to_bgr_list`."""
    if not frames:
        return torch.zeros((0, 0, 0, 3), dtype=torch.float32)
    rgb = np.stack([f[:, :, ::-1] for f in frames], axis=0)  # BHWC RGB uint8
    return torch.from_numpy(np.ascontiguousarray(rgb)).float() / 255.0


def _masks_to_comfy_mask(masks: List[np.ndarray]) -> torch.Tensor:
    """Stack a list of uint8 ``(H, W)`` masks into a ComfyUI ``MASK`` tensor.

    ComfyUI's mask convention is ``(B, H, W)`` float32 in ``[0, 1]``.
    """
    if not masks:
        return torch.zeros((0, 0, 0), dtype=torch.float32)
    stack = np.stack(masks, axis=0).astype(np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(stack))


def _overlay_detection_mask(frame_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Tint regions of ``frame_bgr`` red wherever ``mask > 0``.

    Returns a fresh uint8 BGR image of the same shape. The original frame is
    preserved in unmarked regions; marked regions are alpha-blended with pure
    red so the underlying image structure stays visible.
    """
    out = frame_bgr.copy()
    if mask.size == 0 or not np.any(mask):
        return out
    m = (mask > 0)
    red = np.zeros_like(frame_bgr)
    red[..., 2] = 255  # BGR -> red channel
    alpha = 0.55
    blended = (frame_bgr.astype(np.float32) * (1.0 - alpha) + red.astype(np.float32) * alpha)
    out[m] = np.clip(blended[m], 0, 255).astype(np.uint8)
    return out


def _diff_heatmap(src_bgr: np.ndarray, restored_bgr: np.ndarray) -> np.ndarray:
    """Build a heatmap visualizing per-pixel restoration changes.

    Computes absolute difference per channel, takes the max across channels
    (so even single-channel shifts show), normalizes for visibility, then
    applies the OpenCV ``JET`` colormap. Returns a uint8 BGR image.
    """
    if src_bgr.shape != restored_bgr.shape:
        # Shouldn't happen — pipeline preserves shape — but guard anyway.
        restored_bgr = cv2.resize(
            restored_bgr,
            (src_bgr.shape[1], src_bgr.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
    diff = np.abs(src_bgr.astype(np.int16) - restored_bgr.astype(np.int16))
    diff_max = diff.max(axis=2).astype(np.uint8)  # (H, W) per-pixel max abs delta
    # Stretch contrast so even subtle changes are visible. Cap at 64 so we
    # don't blow out tiny noise into full intensity.
    peak = max(8, int(diff_max.max()))
    scaled = np.clip(diff_max.astype(np.float32) * (255.0 / peak), 0, 255).astype(np.uint8)
    return cv2.applyColorMap(scaled, cv2.COLORMAP_JET)


def _build_debug_grid(
    src_bgr: np.ndarray,
    restored_bgr: np.ndarray,
    det_mask: np.ndarray,
) -> np.ndarray:
    """Compose a 2x2 grid: source / restored / detections / diff heatmap.

    Output dims match the input — each tile is half-height, half-width of the
    source. Keeps the ComfyUI batch shape stable when ``debug=True``.
    """
    h, w = src_bgr.shape[:2]
    th, tw = h // 2, w // 2
    if th < 2 or tw < 2:
        return restored_bgr  # too small for a meaningful grid

    src_t = cv2.resize(src_bgr, (tw, th), interpolation=cv2.INTER_AREA)
    out_t = cv2.resize(restored_bgr, (tw, th), interpolation=cv2.INTER_AREA)
    det_overlay = _overlay_detection_mask(src_bgr, det_mask)
    det_t = cv2.resize(det_overlay, (tw, th), interpolation=cv2.INTER_AREA)
    diff = _diff_heatmap(src_bgr, restored_bgr)
    diff_t = cv2.resize(diff, (tw, th), interpolation=cv2.INTER_AREA)

    grid = np.zeros((th * 2, tw * 2, 3), dtype=np.uint8)
    grid[:th, :tw] = src_t
    grid[:th, tw:tw * 2] = out_t
    grid[th:th * 2, :tw] = det_t
    grid[th:th * 2, tw:tw * 2] = diff_t

    # If integer halving lost a row/column vs the input, pad so the returned
    # image matches the input shape exactly. ComfyUI tolerates differing
    # per-batch sizes only via the batch's first frame, so keep it stable.
    if grid.shape[:2] != (h, w):
        pad_h = h - grid.shape[0]
        pad_w = w - grid.shape[1]
        if pad_h > 0 or pad_w > 0:
            grid = np.pad(
                grid,
                ((0, max(0, pad_h)), (0, max(0, pad_w)), (0, 0)),
                mode="edge",
            )
        if grid.shape[0] > h or grid.shape[1] > w:
            grid = grid[:h, :w]
    return grid


class MosaicRestoreNode:
    """ComfyUI node that detects and restores mosaic regions in images."""

    @classmethod
    def INPUT_TYPES(cls):  # noqa: N802 — ComfyUI naming convention
        return {
            "required": {
                "image": ("IMAGE",),
                "detection_model": (
                    list_detection_model_names(),
                    {"default": "v4-fast"},
                ),
                "restoration_model": (
                    list_restoration_model_names(),
                    {"default": "basicvsrpp-v1.2"},
                ),
                "device": (
                    ["auto", "cuda", "mps", "cpu"],
                    {"default": "auto"},
                ),
                "fp16": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Run detection + restoration in half precision. "
                            "Significantly faster on most GPUs at imperceptible quality cost. "
                            "Disable on CPU or if you observe NaN outputs."
                        ),
                    },
                ),
                "detect_face_mosaics": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "If enabled, also restore mosaics that the detector "
                            "classifies as faces/heads. Off by default to match "
                            "lada's NSFW-only behaviour."
                        ),
                    },
                ),
                "debug": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "When enabled the image output is replaced with a 2x2 "
                            "grid per frame: top-left = source, top-right = "
                            "restored output, bottom-left = detection regions "
                            "tinted red, bottom-right = absolute pixel-difference "
                            "heatmap of what the restoration model changed."
                        ),
                    },
                ),
                "keep_loaded": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "Keep the detection + restoration models resident in "
                            "VRAM between runs for faster subsequent invocations. "
                            "Disable to free GPU memory back to ComfyUI as soon as "
                            "the node finishes (useful when VRAM is tight or you "
                            "only run mosaic restoration once per workflow)."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "restore"
    CATEGORY = "image/restoration"
    DESCRIPTION = (
        "Detect and restore mosaic / pixelated regions in an image or image "
        "batch. Multi-frame input is auto-detected and run through BasicVSR++ "
        "with true temporal propagation (lada video mode); single frames use "
        "pan-augmented test-time augmentation so the flow network has real "
        "motion to lock onto. Models are auto-downloaded from HuggingFace on "
        "first use."
    )

    def restore(
        self,
        image: torch.Tensor,
        detection_model: str,
        restoration_model: str,
        device: str,
        fp16: bool,
        detect_face_mosaics: bool,
        debug: bool,
        keep_loaded: bool,
    ):
        torch_device = _select_device(device)
        # FP16 is meaningful only on GPU.
        effective_fp16 = bool(fp16) and torch_device.type in ("cuda",)

        # Ask ComfyUI to evict other models to make room for ours. Cooperative
        # pattern: declare we're about to load weights on ``torch_device``.
        try:
            import comfy.model_management as mm  # type: ignore

            if torch_device.type == "cuda":
                mm.free_memory(0, torch_device)
        except Exception:
            mm = None  # type: ignore

        bgr_inputs = _comfy_image_to_bgr_list(image)
        # Auto-detect: anything past a single frame is treated as video, so
        # BasicVSR++ runs with real temporal propagation instead of replicated
        # stills. This is the lada-paper-matching path.
        is_video = len(bgr_inputs) > 1

        restored_frames: List[np.ndarray]
        masks: List[np.ndarray]
        if is_video:
            try:
                # No user-facing cap on clip length: ``process_batch`` uses
                # lada's default of 180 internally, which is effectively "the
                # whole track" for any realistic ComfyUI input.
                restored_frames, masks = _PIPELINE.process_batch(
                    bgr_inputs,
                    detection_model=detection_model,
                    restoration_model=restoration_model,
                    device=torch_device,
                    fp16=effective_fp16,
                    detect_face_mosaics=detect_face_mosaics,
                )
            except Exception:
                logger.exception(
                    "Video-mode restoration failed; falling back to per-frame still mode."
                )
                restored_frames = []
                masks = []
                for idx, frame_bgr in enumerate(bgr_inputs):
                    try:
                        r, m = _PIPELINE.process_image(
                            frame_bgr,
                            detection_model=detection_model,
                            restoration_model=restoration_model,
                            device=torch_device,
                            fp16=effective_fp16,
                            detect_face_mosaics=detect_face_mosaics,
                        )
                    except Exception:
                        logger.exception("Still fallback failed for frame %d.", idx + 1)
                        r = frame_bgr
                        m = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
                    restored_frames.append(r)
                    masks.append(m)
        else:
            try:
                r, m = _PIPELINE.process_image(
                    bgr_inputs[0],
                    detection_model=detection_model,
                    restoration_model=restoration_model,
                    device=torch_device,
                    fp16=effective_fp16,
                    detect_face_mosaics=detect_face_mosaics,
                )
            except Exception:
                logger.exception("Single-image restoration failed; passing through.")
                r = bgr_inputs[0]
                m = np.zeros(bgr_inputs[0].shape[:2], dtype=np.uint8)
            restored_frames = [r]
            masks = [m]

        if debug:
            outputs = [
                _build_debug_grid(src, restored, mask)
                for src, restored, mask in zip(bgr_inputs, restored_frames, masks)
            ]
        else:
            outputs = restored_frames

        image_out = _bgr_list_to_comfy_image(outputs)
        mask_out = _masks_to_comfy_mask(masks)

        if not keep_loaded:
            # Drop the cached YOLO + restoration weights so ComfyUI's allocator
            # gets the VRAM back. ``soft_empty_cache`` then asks PyTorch to
            # release the freed blocks to the OS / pool.
            _PIPELINE.unload()
            if mm is not None:
                try:
                    mm.soft_empty_cache()
                except Exception:
                    logger.debug("soft_empty_cache failed", exc_info=True)

        return (image_out, mask_out)

"""Cropping, padding, resizing and blend-mask utilities used by the mosaic
restoration pipeline.

Adapted (and trimmed) from ``lada/utils/image_utils.py``,
``lada/utils/scene_utils.py`` and ``lada/utils/mask_utils.py`` — kept here as
pure NumPy / OpenCV / PyTorch helpers so the lada package itself does not need
to be installed.

Source images and masks throughout this module are NumPy ``uint8`` arrays in
``HWC`` layout (3 channels for images, 1 channel for masks).
"""

from __future__ import annotations

import math
from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


Box = Tuple[int, int, int, int]  # (top, left, bottom, right) — inclusive


# ---------------------------------------------------------------------------
# Cropping / padding
# ---------------------------------------------------------------------------

def crop_to_box(
    box: Box,
    img: np.ndarray,
    mask: np.ndarray,
    target_size: Tuple[int, int],
    *,
    max_box_expansion_factor: float = 1.0,
    border_size: float = 0.06,
) -> Tuple[np.ndarray, np.ndarray, Box, float]:
    """Crop ``img`` and ``mask`` around ``box``, expanding to fit ``target_size``.

    This is a faithful port of ``lada.utils.scene_utils.crop_to_box_v3`` minus
    the tensor-on-GPU branch (we run all geometry on CPU NumPy arrays — the
    crops are always tiny so it's not a bottleneck).

    Returns ``(cropped_img, cropped_mask, cropped_box, scale_factor)``.
    """
    target_w, target_h = target_size
    t, l, b, r = box
    width, height = r - l + 1, b - t + 1

    border_px = max(20, int(max(width, height) * border_size)) if border_size > 0 else 0
    t = max(0, t - border_px)
    l = max(0, l - border_px)
    b = min(img.shape[0] - 1, b + border_px)
    r = min(img.shape[1] - 1, r + border_px)
    width, height = r - l + 1, b - t + 1

    down_scale = min(target_w / width, target_h / height)
    if down_scale > 1.0:
        # Don't upscale yet — first try to expand the crop within the source frame.
        down_scale = 1.0

    missing_w = int((target_w - (width * down_scale)) / down_scale)
    missing_h = int((target_h - (height * down_scale)) / down_scale)

    avail_l = l
    avail_r = (img.shape[1] - 1) - r
    avail_t = t
    avail_b = (img.shape[0] - 1) - b

    budget_w = int(max_box_expansion_factor * width)
    budget_h = int(max_box_expansion_factor * height)

    expand_w_lr = min(avail_l, avail_r, missing_w // 2, budget_w)
    expand_w_l = min(
        avail_l - expand_w_lr,
        missing_w - expand_w_lr * 2,
        budget_w - expand_w_lr,
    )
    expand_w_r = min(
        avail_r - expand_w_lr,
        missing_w - expand_w_lr * 2 - expand_w_l,
        budget_w - expand_w_lr - expand_w_l,
    )

    expand_h_tb = min(avail_t, avail_b, missing_h // 2, budget_h)
    expand_h_t = min(
        avail_t - expand_h_tb,
        missing_h - expand_h_tb * 2,
        budget_h - expand_h_tb,
    )
    expand_h_b = min(
        avail_b - expand_h_tb,
        missing_h - expand_h_tb * 2 - expand_h_t,
        budget_h - expand_h_tb - expand_h_t,
    )

    l_new = l - math.floor(expand_w_lr / 2) - expand_w_l
    r_new = r + math.ceil(expand_w_lr / 2) + expand_w_r
    t_new = t - math.floor(expand_h_tb / 2) - expand_h_t
    b_new = b + math.ceil(expand_h_tb / 2) + expand_h_b

    cropped_img = img[t_new:b_new + 1, l_new:r_new + 1]
    cropped_mask = mask[t_new:b_new + 1, l_new:r_new + 1]

    width, height = r_new - l_new + 1, b_new - t_new + 1
    if down_scale <= 1.0:
        scale_factor = down_scale
    else:
        scale_factor = min(target_w / width, target_h / height)

    return cropped_img, cropped_mask, (t_new, l_new, b_new, r_new), scale_factor


def pad_image(img: np.ndarray, max_h: int, max_w: int, mode: str = "zero") -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Center-pad ``img`` to ``(max_h, max_w)``. Returns ``(padded, pad)``.

    ``pad`` is a 4-tuple ``(pad_h_top, pad_h_bottom, pad_w_left, pad_w_right)``
    suitable for :func:`unpad_image`.

    ``mode`` is either ``"zero"`` (constant 0 padding) or ``"reflect"``.
    """
    h, w = img.shape[:2]
    if h == max_h and w == max_w:
        return img, (0, 0, 0, 0)
    pad_h = max_h - h
    pad_w = max_w - w
    pad_h_t = math.ceil(pad_h / 2)
    pad_h_b = math.floor(pad_h / 2)
    pad_w_l = math.ceil(pad_w / 2)
    pad_w_r = math.floor(pad_w / 2)

    if img.ndim == 3:
        pad_widths = ((pad_h_t, pad_h_b), (pad_w_l, pad_w_r), (0, 0))
    else:
        pad_widths = ((pad_h_t, pad_h_b), (pad_w_l, pad_w_r))

    if mode == "zero":
        out = np.pad(img, pad_widths, mode="constant", constant_values=0)
    elif mode == "reflect":
        # np.pad reflect can't pad more than dim-1 at a time. Iterate to grow it
        # up gradually, mirroring lada's ``_torch_pad_reflect`` behaviour.
        out = img
        remaining = np.array([pad_h_t, pad_h_b, pad_w_l, pad_w_r], dtype=int)
        while np.any(remaining):
            limits = np.array(
                [
                    out.shape[0] - 1,
                    out.shape[0] - 1,
                    out.shape[1] - 1,
                    out.shape[1] - 1,
                ],
                dtype=int,
            )
            step = np.minimum(remaining, np.maximum(limits, 0))
            if not np.any(step):
                # Image is degenerate (1px in some dimension) — fall back to
                # zero padding for the leftover.
                step = remaining
                if out.ndim == 3:
                    pads = ((step[0], step[1]), (step[2], step[3]), (0, 0))
                else:
                    pads = ((step[0], step[1]), (step[2], step[3]))
                out = np.pad(out, pads, mode="constant", constant_values=0)
                break
            if out.ndim == 3:
                pads = ((step[0], step[1]), (step[2], step[3]), (0, 0))
            else:
                pads = ((step[0], step[1]), (step[2], step[3]))
            out = np.pad(out, pads, mode="reflect")
            remaining = remaining - step
    else:
        raise ValueError(f"unknown pad mode: {mode}")

    assert out.shape[:2] == (max_h, max_w)
    return out, (pad_h_t, pad_h_b, pad_w_l, pad_w_r)


def unpad_image(img: np.ndarray, pad: Tuple[int, int, int, int]) -> np.ndarray:
    pad_h_t, pad_h_b, pad_w_l, pad_w_r = pad
    h, w = img.shape[:2]
    return img[pad_h_t:h - pad_h_b, pad_w_l:w - pad_w_r]


def resize(
    img: np.ndarray,
    size: Tuple[int, int],
    *,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Resize ``img`` to ``size = (height, width)`` using OpenCV."""
    if img.shape[:2] == size:
        return img
    new_h, new_w = size
    return cv2.resize(img, (new_w, new_h), interpolation=interpolation)


# ---------------------------------------------------------------------------
# Blend mask
# ---------------------------------------------------------------------------

def create_blend_mask_np(crop_mask: np.ndarray, *, border_ratio: float = 0.05) -> np.ndarray:
    """All-numpy/cv2 version of :func:`create_blend_mask`.

    Produces a float32 ``[0, 1]`` blend mask of the same H×W as the input,
    matching the torch path bit-for-bit (same constants, same box-filter
    kernel, same reflect padding). The win is that ``cv2.boxFilter`` is
    SIMD-vectorised and skips the numpy↔torch round-trip we hit thousands of
    times in video mode.
    """
    if crop_mask.ndim == 3:
        crop_mask = crop_mask.squeeze()
    h, w = crop_mask.shape
    h_inner = int(h * (1.0 - border_ratio))
    w_inner = int(w * (1.0 - border_ratio))
    h_outer = h - h_inner
    w_outer = w - w_inner
    border_size = min(h_outer, w_outer)
    if border_size < 5:
        return np.ones((h, w), dtype=np.float32)
    blur_size = int(border_size)
    if blur_size % 2 == 0:
        blur_size += 1

    pad_top = h_outer // 2
    pad_bottom = h_outer - pad_top
    pad_left = w_outer // 2
    pad_right = w_outer - pad_left

    blend = np.zeros((h, w), dtype=np.float32)
    blend[pad_top : pad_top + h_inner, pad_left : pad_left + w_inner] = 1.0
    mask_bin = (crop_mask > 0).astype(np.float32)
    np.maximum(blend, mask_bin, out=blend)

    # cv2.boxFilter with BORDER_REFLECT_101 matches torch's ``mode='reflect'``
    # numerically for odd kernel sizes (both use Liang-Barsky reflection
    # without repeating the edge pixel). normalize=True does the 1/k**2.
    blend = cv2.boxFilter(
        blend,
        ddepth=-1,
        ksize=(blur_size, blur_size),
        borderType=cv2.BORDER_REFLECT_101,
        normalize=True,
    )
    return blend


def create_blend_mask(crop_mask: torch.Tensor, *, border_ratio: float = 0.05) -> torch.Tensor:
    """Build a soft alpha-blend mask from a hard binary crop mask.

    Returns a float tensor in ``[0, 1]`` of the same H×W as the input,
    matching the behaviour of ``lada.utils.mask_utils.create_blend_mask`` so
    the inner mask region is fully restored and the border feathers smoothly
    into the original image. Operates on the input's device.
    """
    mask = crop_mask.squeeze().float()
    h, w = mask.shape
    h_inner = int(h * (1.0 - border_ratio))
    w_inner = int(w * (1.0 - border_ratio))
    h_outer = h - h_inner
    w_outer = w - w_inner
    border_size = min(h_outer, w_outer)
    if border_size < 5:
        return torch.ones_like(mask)
    blur_size = int(border_size)
    if blur_size % 2 == 0:
        blur_size += 1
    inner = torch.ones((h_inner, w_inner), device=mask.device, dtype=mask.dtype)
    pad_top = h_outer // 2
    pad_bottom = h_outer - pad_top
    pad_left = w_outer // 2
    pad_right = w_outer - pad_left
    blend = F.pad(inner, (pad_left, pad_right, pad_top, pad_bottom), value=0.0)
    blend = torch.maximum((mask > 0).float(), blend)

    # Box-filter blur, matching lada's ``filter2D`` call.
    kernel = torch.full(
        (1, 1, blur_size, blur_size),
        1.0 / (blur_size * blur_size),
        device=blend.device,
        dtype=blend.dtype,
    )
    pad = blur_size // 2
    blend = F.pad(blend.unsqueeze(0).unsqueeze(0), (pad, pad, pad, pad), mode="reflect")
    blend = F.conv2d(blend, kernel).squeeze(0).squeeze(0)
    return blend


def blend_into_frame(
    frame: np.ndarray,
    restored: np.ndarray,
    blend_mask: np.ndarray,
    box: Box,
) -> None:
    """Composite ``restored`` into ``frame`` at ``box`` using ``blend_mask``.

    ``frame`` is modified **in place** with ``frame_roi = lerp(frame_roi, restored, blend_mask)``.
    All inputs must have matching spatial dims for the ROI.
    """
    t, l, b, r = box
    roi = frame[t:b + 1, l:r + 1, :].astype(np.float32)
    rest = restored.astype(np.float32)
    if blend_mask.ndim == 2:
        bm = blend_mask[..., None]
    else:
        bm = blend_mask
    out = roi + (rest - roi) * bm
    np.clip(out, 0.0, 255.0, out=out)
    frame[t:b + 1, l:r + 1, :] = out.astype(np.uint8)


# ---------------------------------------------------------------------------
# YOLO mask conversion
# ---------------------------------------------------------------------------

def yolo_mask_to_numpy(mask_tensor: torch.Tensor, target_shape: Tuple[int, int]) -> np.ndarray:
    """Convert an Ultralytics mask tensor to a uint8 ``(H, W)`` mask aligned
    to ``target_shape = (H, W)`` of the original image.

    Ultralytics returns 0/1 masks already at ``orig_shape`` resolution after
    ``Results`` post-processing, so we just need to scale to 0/255 and squeeze.
    """
    m = mask_tensor.detach().cpu().numpy()
    if m.ndim == 3:
        m = m[0]
    if m.shape != target_shape:
        m = cv2.resize(m, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
    m = (m > 0.5).astype(np.uint8) * 255
    return m


def mask_to_box(mask: np.ndarray) -> Box | None:
    """Compute the tight bounding box of a uint8 mask. Returns ``None`` if empty."""
    ys, xs = np.where(mask > 0)
    if ys.size == 0 or xs.size == 0:
        return None
    return int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())

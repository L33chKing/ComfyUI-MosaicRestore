"""DeepMosaics frame restoration helper.

Reimplementation of ``lada/models/deepmosaics/inference.py::restore_video_frames``
with all the original 5-frame-window logic intact, but operating on torch
tensors instead of numpy through the ``data`` helper module — easier to feed
from the ComfyUI image batch path.

Input/Output convention
-----------------------

- ``frames``: list of ``(H, W, 3)`` uint8 numpy arrays in **BGR** order (lada
  convention; we accept BGR because that's what the YOLO crop produces and
  what DeepMosaics was trained on internally).
- ``H == W == 256`` is required (DeepMosaics was trained on 256x256).
- Returns a list of restored uint8 BGR frames of the same shape.

For an image-only workflow we typically pass a 5-element list with the same
frame replicated, but the function works for any sequence length ``>= 1``.
"""

from __future__ import annotations

import numpy as np
import torch

from .net import BVDNet

# DeepMosaics paper hyperparameters — see lada upstream for the rationale:
#   N = 2  -> 2 frames before + 2 frames after the center frame.
#   T = 5  -> total temporal context = 2N+1.
#   S = 3  -> stride between sampled frames in the pool.
_N = 2
_T = 5
_S = 3
_INPUT_SIZE = 256


def _normalize(np_img: np.ndarray) -> np.ndarray:
    """[0, 255] uint8 -> [-1, 1] float32, scaling matches DeepMosaics' ``data.normalize``."""
    return np_img.astype(np.float32) / 255.0 * 2.0 - 1.0


def _denormalize(t: torch.Tensor) -> np.ndarray:
    """[-1, 1] float -> [0, 255] uint8 BGR. ``t`` is (3, H, W) on any device/dtype."""
    arr = ((t.detach().float().cpu().clamp_(-1.0, 1.0).numpy() + 1.0) * 0.5 * 255.0).round()
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr.transpose(1, 2, 0)  # CHW -> HWC


@torch.inference_mode()
def restore_frames(
    model: BVDNet,
    frames: list[np.ndarray],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> list[np.ndarray]:
    """Restore each frame in ``frames`` with DeepMosaics' 5-frame temporal window.

    Args:
        model: A loaded :class:`BVDNet` in eval mode.
        frames: ``(H, W, 3)`` uint8 BGR images, all the same shape (256x256).
        device: torch device for inference.
        dtype: ``torch.float16`` or ``torch.float32``.

    Returns:
        A list of restored uint8 BGR frames, one per input frame, same order.
    """
    if not frames:
        return []
    h, w = frames[0].shape[:2]
    if (h, w) != (_INPUT_SIZE, _INPUT_SIZE):
        raise ValueError(
            f"DeepMosaics expects {_INPUT_SIZE}x{_INPUT_SIZE} crops, got {h}x{w}"
        )

    LEFT = _N * _S
    POOL = LEFT * 2 + 1
    FRAME_POS = np.linspace(0, (_T - 1) * _S, _T, dtype=np.int64)

    img_pool: list[np.ndarray] = []
    previous = None  # (1, 3, H, W) tensor, the model's recurrent state

    out: list[np.ndarray] = []
    n = len(frames)

    for i in range(n):
        if i == 0:
            for j in range(POOL):
                img_pool.append(frames[np.clip(i + j - LEFT, 0, n - 1)])
        else:
            img_pool.pop(0)
            img_pool.append(frames[np.clip(i + LEFT, 0, n - 1)])

        # Build the 5-frame stream (BGR -> RGB by reversing the channel axis,
        # matching the ``[:,:,::-1]`` slice in lada's reference impl).
        stream_imgs = [img_pool[p][:, :, ::-1] for p in FRAME_POS]
        if previous is None:
            prev_np = stream_imgs[_N]  # central frame
            prev_norm = _normalize(prev_np).transpose(2, 0, 1)[None]  # (1, 3, H, W)
            previous = torch.from_numpy(np.ascontiguousarray(prev_norm)).to(device=device, dtype=dtype)

        stream = np.stack(stream_imgs, axis=0)  # (T, H, W, 3)
        stream = _normalize(stream)
        stream = stream.transpose(3, 0, 1, 2)[None]  # (1, 3, T, H, W)
        stream_t = torch.from_numpy(np.ascontiguousarray(stream)).to(device=device, dtype=dtype)

        pred = model(stream_t, previous)
        # ``pred`` is (1, 3, H, W) in [-1, 1]
        previous = pred  # carry forward for the next frame
        rgb = _denormalize(pred.squeeze(0))
        # Back to BGR for the output (callers expect the same channel order they sent in).
        bgr = rgb[:, :, ::-1].copy()
        out.append(bgr)

    return out

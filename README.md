# ComfyUI-MosaicRestore

A lightweight ComfyUI custom node that detects and restores mosaic / pixelated regions in images.

Based on the inference pipeline of [ladaapp/lada](https://github.com/ladaapp/lada).

## Features

- **Single image or batch** — accepts ComfyUI's standard `IMAGE` tensor `(B, H, W, 3)` and returns
  the same shape, plus a `MASK` output for the detected region.
- **Automatic mosaic detection** via YOLO11 segmentation models.
- **Pluggable restoration models** — BasicVSR++ (recommended, multiple variants) or DeepMosaics
  (legacy comparison baseline).
- **Auto-download** — the first time you select a model, it is fetched from HuggingFace into
  `ComfyUI/models/mosaic_restore/`. Nothing is bundled with the repo. SHA-256 verified.

## Installation

1. Drop this folder into `ComfyUI/custom_nodes/`.
2. Restart ComfyUI. The node will pip-install `ultralytics` on first import if it is missing.
3. Add the `Mosaic Restore` node and pick a detection + restoration model. The first run will
   download the requested weights.

## Node inputs

| Input                 | Type    | Default              | Notes                                                      |
| --------------------- | ------- | -------------------- | ---------------------------------------------------------- |
| `image`               | IMAGE   | —                    | Input image or batch.                                      |
| `detection_model`     | enum    | `v4-fast`            | YOLO11 segmentation model. See table below.                |
| `restoration_model`   | enum    | `basicvsrpp-v1.2`    | Restoration backend. See table below.                      |
| `device`              | enum    | `auto`               | `auto`/`cuda`/`mps`/`cpu`. Falls back to CPU on miss.      |
| `fp16`                | BOOLEAN | `true`               | Half precision on CUDA. Ignored on CPU.                    |
| `detect_face_mosaics` | BOOLEAN | `false`              | If true, also restore face/head mosaics (drops class=0 filter). |
| `debug`               | BOOLEAN | `false`              | Replace the image output with a 4-tile debug grid.         |
| `keep_loaded`         | BOOLEAN | `true`               | Keep weights in VRAM after the run for faster re-use.      |

## Node outputs

| Output  | Type  | Notes                                                                       |
| ------- | ----- | --------------------------------------------------------------------------- |
| `image` | IMAGE | Restored image batch (or the 4-tile debug grid when `debug` is enabled).    |
| `mask`  | MASK  | Union of all detection masks per image (1.0 inside mosaic regions, 0 else). |

## Models

Detection models (`detection_model`) — YOLO11 segmentation:

| Name              | Size  | Notes                                                |
| ----------------- | ----- | ---------------------------------------------------- |
| `v3.1-fast`       | ~6 MB | Older, fast.                                         |
| `v3.1-accurate`   | ~21 MB| Older, more accurate.                                |
| `v4-fast`         | ~6 MB | **Default.** Recommended balance of speed/accuracy.  |
| `v4-accurate`     | ~45 MB| Largest detector.                                    |

Restoration models (`restoration_model`):

| Name                    | Size   | Notes                                                  |
| ----------------------- | ------ | ------------------------------------------------------ |
| `basicvsrpp-v1.2`       | ~78 MB | **Default.** Best general-purpose quality.             |
| `basicvsrpp-v1.1`       | ~78 MB | Older lada generic model. Kept for A/B comparisons.    |
| `basicvsrpp-bj-pov`     | ~78 MB | Specialized lada model for BJ/POV content.             |
| `deepmosaics`           | ~278 MB| Legacy DeepMosaics model. Comparison baseline only — quality is well below the BasicVSR++ checkpoints. |

## How it works (per image)

1. **Detect** — YOLO11 segmentation produces a list of mosaic boxes + masks.
2. For each detection: **crop** a 256×256 patch around the box (with context border), resize, pad.
3. **Restore** the patch with the chosen model (BasicVSR++ uses 5 replicated frames as a
   pseudo-video sequence — image-only mode; DeepMosaics uses its 5-frame temporal window).
4. **Blend** the restored patch back into the original image using a soft mask.

## License

This project re-uses code from `ladaapp/lada` (AGPL-3.0) and DeepMosaics (GPL-3.0). The combined
work is therefore distributed under **AGPL-3.0**. See `LICENSE` for details.

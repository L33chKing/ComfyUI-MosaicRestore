"""Vendored model architectures used by ComfyUI-MosaicRestore.

The submodules are intentionally kept self-contained (no ``mmengine`` /
``mmagic`` / ``lada`` package imports) so this custom node ships without those
heavyweight dependencies. Code in here is derived from:

- ``ladaapp/lada`` (AGPL-3.0)
- ``open-mmlab/mmagic`` (Apache-2.0) — the BasicVSR++ generator architecture
- ``HypoX64/DeepMosaics`` (GPL-3.0) — the BVDNet generator architecture

Per the AGPL-3.0 obligations of lada, the combined source ships under
AGPL-3.0; see ``LICENSE`` at the repo root.
"""

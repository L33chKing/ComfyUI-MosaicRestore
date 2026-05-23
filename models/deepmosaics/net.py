"""DeepMosaics BVDNet generator architecture (vendored).

Port of:
- ``lada/models/deepmosaics/models/BVDNet.py`` — only the generator side
  (Encoder3d, Encoder2d, ResnetBlockSpectralNorm, UpBlock, BVDNet).
- The relevant slice of ``lada/models/deepmosaics/models/model_util.py``.

Discriminator and loss code is intentionally omitted — we only run inference.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.utils.spectral_norm as SpectralNorm

logger = logging.getLogger("ComfyUI-MosaicRestore.deepmosaics")


class ResnetBlockSpectralNorm(nn.Module):
    """Reflection-padded 3x3 -> activation -> reflection-padded 3x3 residual block,
    with spectral norm on every conv. Matches DeepMosaics' BVDNet block.
    """

    def __init__(self, dim: int, activation: nn.Module = None) -> None:
        super().__init__()
        if activation is None:
            activation = nn.LeakyReLU(0.2)
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(1),
            SpectralNorm(nn.Conv2d(dim, dim, kernel_size=3, padding=0)),
            activation,
            nn.ReflectionPad2d(1),
            SpectralNorm(nn.Conv2d(dim, dim, kernel_size=3, padding=0)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv_block(x)


class UpBlock(nn.Module):
    def __init__(self, in_channel: int, out_channel: int, kernel_size: int = 3, padding: int = 1) -> None:
        super().__init__()
        self.convup = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.ReflectionPad2d(padding),
            SpectralNorm(nn.Conv2d(in_channel, out_channel, kernel_size)),
            nn.LeakyReLU(0.2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convup(x)


class Encoder2d(nn.Module):
    def __init__(self, input_nc: int, ngf: int = 64, n_downsampling: int = 3, activation: nn.Module = None) -> None:
        super().__init__()
        if activation is None:
            activation = nn.LeakyReLU(0.2)
        layers = [
            nn.ReflectionPad2d(3),
            SpectralNorm(nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0)),
            activation,
        ]
        for i in range(n_downsampling):
            mult = 2 ** i
            layers += [
                nn.ReflectionPad2d(1),
                SpectralNorm(nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=0)),
                activation,
            ]
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class Encoder3d(nn.Module):
    def __init__(self, input_nc: int, ngf: int = 64, n_downsampling: int = 3, activation: nn.Module = None) -> None:
        super().__init__()
        if activation is None:
            activation = nn.LeakyReLU(0.2)
        layers = [
            SpectralNorm(nn.Conv3d(input_nc, ngf, kernel_size=3, padding=1)),
            activation,
        ]
        for i in range(n_downsampling):
            mult = 2 ** i
            layers += [
                SpectralNorm(nn.Conv3d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1)),
                activation,
            ]
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class BVDNet(nn.Module):
    """DeepMosaics BVDNet generator. Input is a 5-frame stream + 1 previous frame."""

    def __init__(
        self,
        N: int = 2,
        n_downsampling: int = 3,
        n_blocks: int = 4,
        input_nc: int = 3,
        output_nc: int = 3,
    ) -> None:
        super().__init__()
        ngf = 64
        activation: nn.Module = nn.LeakyReLU(0.2)
        self.N = N
        self.encoder3d = Encoder3d(input_nc, ngf, n_downsampling, activation)
        self.encoder2d = Encoder2d(input_nc, ngf, n_downsampling, activation)

        mult = 2 ** n_downsampling
        self.blocks = nn.Sequential(
            *[ResnetBlockSpectralNorm(ngf * mult, activation=activation) for _ in range(n_blocks)]
        )

        decoder_layers = []
        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)
            decoder_layers.append(UpBlock(ngf * mult, int(ngf * mult / 2)))
        decoder_layers += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0),
        ]
        self.decoder = nn.Sequential(*decoder_layers)
        self.limiter = nn.Tanh()

    def forward(self, stream: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        # ``stream`` is (B, C, T, H, W); the central frame becomes the residual shortcut.
        this_shortcut = stream[:, :, self.N]
        s = self.encoder3d(stream)
        # collapse the T dim — the 3d encoder reduces it to 1 via the strided convs.
        s = s.reshape(s.size(0), s.size(1), s.size(3), s.size(4))
        p = self.encoder2d(previous)
        x = s + p
        x = self.blocks(x)
        x = self.decoder(x)
        x = x + this_shortcut
        return self.limiter(x)


def define_G(N: int = 2, n_blocks: int = 4) -> BVDNet:
    """Construct an uninitialized BVDNet generator. Weights come from a
    checkpoint, never from ``init_weights`` — we don't need the random init
    here because we always load a state dict immediately after."""
    return BVDNet(N=N, n_blocks=n_blocks)


def load_deepmosaics_checkpoint(model: BVDNet, checkpoint_path: str, device: torch.device) -> None:
    """Load a DeepMosaics ``clean_youknow_video.pth`` checkpoint into ``model``.

    The original DeepMosaics checkpoints are flat state dicts, but they were
    saved from networks wrapped in ``nn.DataParallel`` — keys may or may not
    have a ``module.`` prefix. We strip it if present.
    """
    sd = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]

    # Handle DataParallel-saved checkpoints.
    if any(k.startswith("module.") for k in sd):
        sd = {k.removeprefix("module."): v for k, v in sd.items()}

    total_params = sum(1 for _ in model.state_dict().keys())
    matched = sum(1 for k in sd.keys() if k in model.state_dict())
    missing, unexpected = model.load_state_dict(sd, strict=False)
    logger.info(
        "DeepMosaics checkpoint: matched %d/%d params (missing=%d, unexpected=%d).",
        matched,
        total_params,
        len(missing),
        len(unexpected),
    )
    if missing:
        logger.warning(
            "DeepMosaics: %d missing keys — restoration output will be partially random. Sample: %s",
            len(missing),
            missing[:8],
        )
    if unexpected:
        logger.warning(
            "DeepMosaics: %d unexpected keys (ignored). Sample: %s",
            len(unexpected),
            unexpected[:8],
        )
    if matched == 0:
        raise RuntimeError(
            "DeepMosaics checkpoint matched 0 parameters — the file at "
            f"{checkpoint_path} is not a compatible BVDNet weight."
        )
    model.to(device).eval()

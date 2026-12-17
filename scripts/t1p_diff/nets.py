"""Network constructors and small training helpers shared by the U-Net training scripts."""

from __future__ import annotations

import torch
from dd_modules.unet import UNet

EMA_DECAY = 0.999
EMA_ALPHA = 0.001  # = 1 - EMA_DECAY, written out so the update is bit-identical to the original recipe
GRAD_CLIP = 1.0


def build_unet(in_channel: int, out_channel: int) -> UNet:
    """The 32-channel, 3-level U-Net (about 4M parameters) used by every deep model in this repository."""
    return UNet(
        image_size=192,
        in_channel=in_channel,
        inner_channel=32,
        out_channel=out_channel,
        res_blocks=2,
        attn_res=[4],
        dropout=0.1,
        channel_mults=[1, 2, 4],
        num_head_channels=32,
    )


def random_flip(flips: tuple[bool, bool], *tensors: torch.Tensor | None) -> list[torch.Tensor | None]:
    """Flip every tensor along the last axis and/or the second-to-last axis according to `flips`."""
    out = list(tensors)
    for axis, do_flip in zip((-1, -2), flips, strict=True):
        if do_flip:
            out = [t.flip(axis) if t is not None else None for t in out]
    return out


@torch.no_grad()
def ema_update(ema: torch.nn.Module, net: torch.nn.Module) -> None:
    """In-place exponential moving average of the weights."""
    for p_ema, p in zip(ema.parameters(), net.parameters(), strict=True):
        p_ema.mul_(EMA_DECAY).add_(p, alpha=EMA_ALPHA)

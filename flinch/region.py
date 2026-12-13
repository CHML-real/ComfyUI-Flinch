"""Map a ComfyUI pixel-space MASK onto the latent grid (no ComfyUI imports)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _resize(m: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """(N, H, W) -> (N, h, w), area-averaged when shrinking."""
    m = m.unsqueeze(1)
    if m.shape[-2] >= h and m.shape[-1] >= w:
        m = F.adaptive_avg_pool2d(m, (h, w))
    else:
        m = F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
    return m.squeeze(1)


def _frames_to_latent(m: torch.Tensor, t_lat: int) -> torch.Tensor:
    """(N, h, w) pixel frames -> (T, h, w) latent frames.

    Causal video VAEs (Wan, LTX, Hunyuan) keep the first frame alone and compress
    the rest by r = (N - 1) / (T - 1); each later latent frame averages its r frames.
    """
    n = m.shape[0]
    if n == 1:
        return m.expand(t_lat, *m.shape[1:])
    if n == t_lat:
        return m
    if t_lat == 1:
        return m.mean(0, keepdim=True)
    r = (n - 1) / (t_lat - 1)
    out = [m[0]]
    for t in range(1, t_lat):
        a = int(round((t - 1) * r)) + 1
        b = max(a + 1, int(round(t * r)) + 1)
        out.append(m[a:min(b, n)].mean(0))
    return torch.stack(out)


def region_weights(mask: torch.Tensor, x_shape: tuple[int, ...]) -> torch.Tensor:
    """Weights in [0, 1] broadcastable to a latent of shape ``x_shape``.

    ``mask`` is a ComfyUI MASK: (H, W) or (N, H, W) with values in [0, 1].
    Video latents (B, C, T, h, w) get (1, 1, T, h, w); image latents (B, C, h, w) get
    (1, 1, h, w), or (B, 1, h, w) when the mask has one entry per batch item.
    """
    m = mask.detach().to(torch.float32)
    if m.ndim == 2:
        m = m.unsqueeze(0)
    if m.ndim != 3:
        raise ValueError("mask must have shape (H, W) or (N, H, W)")
    h, w = x_shape[-2], x_shape[-1]
    m = _resize(m.clamp(0, 1), h, w)
    if len(x_shape) == 5:
        return _frames_to_latent(m, x_shape[2]).unsqueeze(0).unsqueeze(0)
    if len(x_shape) == 4:
        if m.shape[0] == x_shape[0] and m.shape[0] > 1:
            return m.unsqueeze(1)
        return m.mean(0, keepdim=True).unsqueeze(0)
    raise ValueError("region masks need an image (4D) or video (5D) latent")

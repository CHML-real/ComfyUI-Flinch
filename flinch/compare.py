"""Side-by-side comparison frames for A/B review (no ComfyUI imports)."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def _label_bar(text: str, width: int, height: int) -> torch.Tensor:
    bar = Image.new("RGB", (width, height), (16, 16, 16))
    draw = ImageDraw.Draw(bar)
    try:
        font = ImageFont.load_default(size=max(10, int(height * 0.6)))
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    draw.text((8, height // 2), text, fill=(235, 235, 235), font=font, anchor="lm")
    return torch.from_numpy(np.asarray(bar, dtype=np.float32) / 255.0)


def _fit(images: torch.Tensor, h: int, w: int) -> torch.Tensor:
    if images.shape[1:3] == (h, w):
        return images
    x = images.permute(0, 3, 1, 2)
    x = torch.nn.functional.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    return x.permute(0, 2, 3, 1)


def side_by_side(
    a: torch.Tensor,
    b: torch.Tensor,
    label_a: str = "A",
    label_b: str = "B",
    layout: str = "horizontal",
    bar_height: int = 28,
    gap: int = 4,
) -> torch.Tensor:
    """Stack two IMAGE batches (N, H, W, 3) frame by frame with a label above each.

    The shorter batch decides the frame count. ``b`` is resized to ``a``'s size if needed.
    """
    if a.ndim != 4 or b.ndim != 4:
        raise ValueError("expected IMAGE batches of shape (N, H, W, C)")
    n = min(a.shape[0], b.shape[0])
    a = a[:n, ..., :3].float()
    b = _fit(b[:n, ..., :3].float(), a.shape[1], a.shape[2])
    w = a.shape[2]
    if bar_height > 0:
        ta = _label_bar(label_a, w, bar_height).expand(n, -1, -1, -1)
        tb = _label_bar(label_b, w, bar_height).expand(n, -1, -1, -1)
        a = torch.cat([ta, a], dim=1)
        b = torch.cat([tb, b], dim=1)
    if layout == "horizontal":
        sep = torch.zeros(n, a.shape[1], gap, 3)
        return torch.cat([a, sep, b], dim=2).clamp(0, 1)
    if layout == "vertical":
        sep = torch.zeros(n, gap, w, 3)
        return torch.cat([a, sep, b], dim=1).clamp(0, 1)
    raise ValueError("layout must be 'horizontal' or 'vertical'")

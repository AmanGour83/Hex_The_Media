"""Perceptual budget map: where is it least visible to change pixels?"""
import torch
import torch.nn.functional as F


def texture_mask(x: torch.Tensor, k: int = 9, floor: float = 0.15, min_scale: float = 0.02) -> torch.Tensor:
    """Per-pixel budget in [floor, 1], shape (1, 1, H, W).

    Local standard deviation of luminance, normalised by its 95th percentile. Flat areas get
    about `floor`, strong texture and edges get 1. Reflect padding keeps the image border from
    lighting up. `min_scale` stops near-constant images from amplifying rounding noise.
    """
    g = x.mean(1, keepdim=True)
    pad = k // 2
    gp = F.pad(g, (pad,) * 4, mode="reflect")
    mu = F.avg_pool2d(gp, k, 1)
    var = F.avg_pool2d(gp * gp, k, 1) - mu * mu
    std = var.clamp_min(0).sqrt()
    scale = torch.quantile(std.flatten(), 0.95).clamp_min(min_scale)
    m = (std / scale).clamp(0, 1)
    m = floor + (1 - floor) * m
    return F.avg_pool2d(F.pad(m, (2,) * 4, mode="reflect"), 5, 1)

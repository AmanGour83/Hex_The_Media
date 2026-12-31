"""Transformations an attacker (or a platform) might apply.

Two families:
  * differentiable tensor transforms used INSIDE the optimisation loop (eot_transform), and
  * PIL cleaners used only at evaluation time (CLEANERS).
"""
import io
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from .config import Config


# ---------------------------------------------------------------- differentiable (training)
def gaussian_blur(x: torch.Tensor, ksize: int = 3, sigma: float = 1.0) -> torch.Tensor:
    """Separable Gaussian blur on a (B, C, H, W) tensor, differentiable."""
    r = ksize // 2
    coords = torch.arange(ksize, dtype=x.dtype, device=x.device) - r
    k1 = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    k1 = k1 / k1.sum()
    c = x.shape[1]
    kh = k1.view(1, 1, 1, ksize).repeat(c, 1, 1, 1)
    kv = k1.view(1, 1, ksize, 1).repeat(c, 1, 1, 1)
    y = F.pad(x, (r, r, r, r), mode="reflect")
    y = F.conv2d(y, kh, groups=c)
    return F.conv2d(y, kv, groups=c)


def _jpeg(y: torch.Tensor, quality: float) -> torch.Tensor:
    try:
        import kornia
    except ImportError as e:  # pragma: no cover
        raise ImportError("JPEG-aware training needs kornia: pip install kornia") from e
    q = torch.full((y.shape[0],), float(quality), device=y.device)
    return kornia.enhance.jpeg_codec_differentiable(y.clamp(0, 1), q)


def eot_transform(x: torch.Tensor, cfg: Config = None, use_jpeg: bool = True) -> torch.Tensor:
    """Random 'attacker' transform: resize round trip, blur, JPEG, noise (all differentiable)."""
    cfg = cfg or Config()
    h, w = x.shape[-2:]
    y = x
    if random.random() < 0.8:
        s = random.uniform(*cfg.resize_range)
        y = F.interpolate(y, size=(max(16, int(h * s)), max(16, int(w * s))),
                          mode="bilinear", align_corners=False)
        y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
    if random.random() < cfg.blur_prob:
        y = gaussian_blur(y, 3, random.uniform(0.1, 1.0))
    if use_jpeg and random.random() < cfg.jpeg_prob:
        y = _jpeg(y, random.uniform(*cfg.jpeg_quality))
    return (y + torch.randn_like(y) * cfg.noise_std).clamp(0, 1)


def make_eot(cfg: Config, use_jpeg: bool = True):
    return lambda x: eot_transform(x, cfg, use_jpeg=use_jpeg)


# ---------------------------------------------------------------- PIL cleaners (evaluation)
def jpeg_of(im: Image.Image, quality: int) -> Image.Image:
    b = io.BytesIO()
    im.save(b, "JPEG", quality=quality)
    b.seek(0)
    return Image.open(b).convert("RGB")


def down_up(im: Image.Image, f: float = 0.5) -> Image.Image:
    w, h = im.size
    return im.resize((int(w * f), int(h * f)), Image.BICUBIC).resize((w, h), Image.BICUBIC)


def blur(im: Image.Image, r: float = 1.0) -> Image.Image:
    return im.filter(ImageFilter.GaussianBlur(r))


def noise_median(im: Image.Image) -> Image.Image:
    a = np.asarray(im).astype(np.float32)
    a = a + np.random.RandomState(0).normal(0, 6, a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype("uint8")).filter(ImageFilter.MedianFilter(3))


def combo(im: Image.Image) -> Image.Image:
    return jpeg_of(blur(down_up(im, 0.5), 0.7), 40)


CLEANERS = {
    "none": lambda im: im,
    "jpeg75": lambda im: jpeg_of(im, 75),
    "jpeg50": lambda im: jpeg_of(im, 50),
    "jpeg30": lambda im: jpeg_of(im, 30),
    "down-up": down_up,
    "blur": blur,
    "noise-median": noise_median,
    "combo": combo,
}

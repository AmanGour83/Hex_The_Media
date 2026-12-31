"""CPU smoke tests: no GPU, no model downloads (a tiny stub network stands in for the VAE)."""
import random

import pytest
import torch

from hex.cleaners import CLEANERS, eot_transform, gaussian_blur
from hex.config import Config, load_config
from hex.imageio import load_square, pil_to_tensor, tensor_to_pil
from hex.mask import texture_mask
from hex.metrics import max_pixel_change
from hex.optimize import protect_tensor, seed_everything


def stub_encoder():
    torch.manual_seed(0)
    net = torch.nn.Conv2d(3, 4, 3, padding=1)
    for p in net.parameters():
        p.requires_grad_(False)
    return lambda x: net(x * 2 - 1)


def textured(h=64, w=64):
    torch.manual_seed(1)
    return torch.rand(1, 3, h, w) * 0.5 + 0.25


def test_mask_range_and_shape():
    m = texture_mask(textured(), floor=0.15)
    assert m.shape == (1, 1, 64, 64)
    assert m.min() >= 0.15 - 1e-6 and m.max() <= 1.0 + 1e-6


def test_mask_flat_image_has_no_bright_border():
    m = texture_mask(torch.full((1, 3, 64, 64), 0.5), floor=0.15)
    assert m.max() < 0.15 + 0.01      # flat image: everything stays near the floor, border included


def test_protect_respects_per_pixel_budget():
    seed_everything(0)
    x = textured()
    cfg = Config(eps=10, alpha=2, steps=3)
    xp = protect_tensor(x, stub_encoder(), cfg, eot_fn=None, log=None)
    budget = (cfg.eps / 255) * texture_mask(x, cfg.mask_kernel, cfg.mask_floor)
    assert (xp - x).abs().le(budget + 1e-6).all()
    assert xp.min() >= 0 and xp.max() <= 1
    assert max_pixel_change(xp, x) <= cfg.eps + 1e-3


def test_protect_is_deterministic_with_seed():
    cfg = Config(steps=2)
    x = textured()
    enc = stub_encoder()
    seed_everything(5); a = protect_tensor(x, enc, cfg, log=None)
    seed_everything(5); b = protect_tensor(x, enc, cfg, log=None)
    assert torch.equal(a, b)


def test_eot_keeps_shape_and_range():
    random.seed(0); torch.manual_seed(0)
    y = eot_transform(textured(), Config(), use_jpeg=False)
    assert y.shape == (1, 3, 64, 64) and y.min() >= 0 and y.max() <= 1


def test_gaussian_blur_preserves_shape_and_mean():
    x = textured()
    y = gaussian_blur(x, 3, 1.0)
    assert y.shape == x.shape
    assert abs(y.mean().item() - x.mean().item()) < 0.02


def test_load_square_and_roundtrip(tmp_path):
    from PIL import Image
    p = tmp_path / "wide.png"
    Image.new("RGB", (300, 200), (10, 120, 200)).save(p)
    im = load_square(p, 64)
    assert im.size == (64, 64)
    assert tensor_to_pil(pil_to_tensor(im)).tobytes() == im.tobytes()   # lossless 8-bit round trip


def test_pil_cleaners_keep_size():
    from PIL import Image
    im = Image.new("RGB", (64, 64), (100, 150, 200))
    for name, fn in CLEANERS.items():
        assert fn(im).size == (64, 64), name


def test_config_rejects_unknown_keys(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("eps: 8\nbogus: 1\n")
    with pytest.raises(ValueError):
        load_config(str(f))


def test_config_overrides():
    cfg = load_config(None, eps=6, steps=None)
    assert cfg.eps == 6 and cfg.steps == 200

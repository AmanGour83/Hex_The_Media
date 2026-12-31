"""The protection itself: masked, transform-aware PGD against an encoder."""
import math
import random

import numpy as np
import torch
import torch.nn.functional as F

from .config import Config
from .mask import texture_mask


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def protect_tensor(x: torch.Tensor, enc, cfg: Config = None, eot_fn=None, log_every: int = 40, log=print) -> torch.Tensor:
    """Return x + delta, with |delta| <= eps * mask at every pixel and x + delta in [0, 1].

    Minimises the distance between enc(transform(x + delta)) and the encoding of a flat gray
    image (a proxy that pushes the editor's latent away from the real image).
    """
    cfg = cfg or Config()
    eps, alpha = cfg.eps / 255, cfg.alpha / 255
    eps_map = eps * texture_mask(x, cfg.mask_kernel, cfg.mask_floor)
    with torch.no_grad():
        z_target = enc(torch.full_like(x, 0.5))
    delta = ((torch.rand_like(x) * 2 - 1) * eps_map).detach()
    delta = ((x + delta).clamp(0, 1) - x).detach()
    for i in range(cfg.steps):
        delta.requires_grad_(True)
        xa = (x + delta).clamp(0, 1)
        if eot_fn is not None:
            xa = eot_fn(xa)
        loss = F.mse_loss(enc(xa), z_target)
        (g,) = torch.autograd.grad(loss, delta)
        a = alpha * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * i / cfg.steps)))   # cosine decay
        with torch.no_grad():
            delta = torch.max(torch.min(delta - a * g.sign(), eps_map), -eps_map)
            delta = (x + delta).clamp(0, 1) - x
        if log and log_every and (i % log_every == 0 or i == cfg.steps - 1):
            log(f"step {i:3d}  loss {loss.item():.5f}")
    return (x + delta).detach()

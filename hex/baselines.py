"""Control images, so a result can be compared with 'what random noise would do'."""
import torch


def matched_random_noise(x: torch.Tensor, eps_255: float, mask: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """+/- eps noise shaped by the same mask as the real protection, but not optimised."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    signs = torch.randint(0, 2, x.shape, generator=g, device=x.device).float() * 2 - 1
    return (x + signs * (eps_255 / 255) * mask).clamp(0, 1)

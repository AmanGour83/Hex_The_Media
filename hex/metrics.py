"""Visibility and effect metrics."""
import torch

from .imageio import pil_to_tensor


def load_lpips(device: str = "cuda"):
    import lpips
    return lpips.LPIPS(net="alex").to(device)


def lpips_distance(lp, a: torch.Tensor, b: torch.Tensor) -> float:
    """LPIPS between two tensors in [0, 1]. Lower = look more alike."""
    with torch.no_grad():
        return lp(a * 2 - 1, b * 2 - 1).item()


def edit_lpips(lp, a_im, b_im, device: str = "cuda") -> float:
    """LPIPS between two PIL images (used to compare two AI edits)."""
    return lpips_distance(lp, pil_to_tensor(a_im, device), pil_to_tensor(b_im, device))


def max_pixel_change(a: torch.Tensor, b: torch.Tensor) -> float:
    """Largest per-pixel difference, in 0-255 units."""
    return (a - b).abs().max().item() * 255

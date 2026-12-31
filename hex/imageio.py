"""Image loading and tensor conversion helpers (no torchvision needed)."""
import numpy as np
import torch
from PIL import Image, ImageOps

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def load_square(path, res: int = 512) -> Image.Image:
    """Open an image, fix phone rotation, centre-crop to a square, resize to res x res."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return ImageOps.fit(im, (res, res), Image.LANCZOS)


def pil_to_tensor(im: Image.Image, device="cpu") -> torch.Tensor:
    """PIL RGB -> float tensor (1, 3, H, W) in [0, 1]."""
    a = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(device)


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    """Tensor (1, 3, H, W) in [0, 1] -> PIL image. Rounds (does not truncate) to 8 bit."""
    a = (t.detach().squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255)
    return Image.fromarray(a.astype("uint8"))

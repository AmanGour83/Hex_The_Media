"""Surrogate models: the networks the perturbation is optimised against."""
import torch


def require_cuda() -> str:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not found. On Kaggle: Session options -> Accelerator -> GPU. "
                           "On a laptop: install a CUDA build of PyTorch from pytorch.org.")
    return "cuda"


def load_vae_encoder(model_id: str, device: str = "cuda", dtype=torch.float32):
    """Frozen Stable Diffusion VAE encoder. Returns enc(x in [0,1]) -> latent mean.

    fp32 on purpose: fp16 gradients through the VAE can underflow to NaN.
    The Hugging Face token (if needed) is read from the HF_TOKEN environment variable.
    """
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=dtype).to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    def enc(x: torch.Tensor) -> torch.Tensor:
        return vae.encode(x * 2 - 1).latent_dist.mean

    return enc

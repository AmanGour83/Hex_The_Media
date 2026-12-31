"""The 'attacker': Stable Diffusion img2img used to try to edit an image."""
import torch


def load_img2img(model_id: str, device: str = "cuda"):
    from diffusers import StableDiffusionImg2ImgPipeline
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        model_id, torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False
    ).to(device)
    pipe.enable_attention_slicing()
    return pipe


def edit(pipe, prompt: str, im, seed: int, strength: float = 0.4, guidance: float = 7.5, device: str = "cuda"):
    g = torch.Generator(device).manual_seed(seed)
    return pipe(prompt, image=im, strength=strength, guidance_scale=guidance, generator=g).images[0]

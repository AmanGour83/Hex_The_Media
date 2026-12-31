"""Run configuration, loaded from YAML with optional command-line overrides."""
from dataclasses import dataclass, fields

import yaml


@dataclass
class Config:
    eps: float = 10.0            # per-pixel budget ceiling (0-255 units)
    alpha: float = 2.0           # initial PGD step size (0-255 units)
    steps: int = 200
    resolution: int = 512
    seed: int = 42
    model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    mask_kernel: int = 9
    mask_floor: float = 0.15
    resize_range: tuple = (0.6, 1.0)
    blur_prob: float = 0.5
    jpeg_prob: float = 0.8
    jpeg_quality: tuple = (50.0, 90.0)
    noise_std: float = 0.01


def load_config(path=None, **overrides) -> Config:
    """Load a YAML file (optional), then apply non-None overrides. Unknown keys are an error."""
    data = {}
    if path:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    data.update({k: v for k, v in overrides.items() if v is not None})
    unknown = set(data) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    for key in ("resize_range", "jpeg_quality"):
        if key in data:
            data[key] = tuple(data[key])
    return Config(**data)

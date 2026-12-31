#!/usr/bin/env python
"""Protect one image (or every image in a folder).

    python protect.py --config configs/v5.yaml --inp photo.jpg --out outputs/protected.png
    python protect.py --config configs/v5.yaml --inp photos/ --out outputs/

Use your own photos, or photos of people who agreed.
"""
import argparse
import json
from pathlib import Path

from PIL import Image

from hex.config import load_config
from hex.cleaners import make_eot
from hex.imageio import IMAGE_EXTS, load_square, pil_to_tensor, tensor_to_pil
from hex.metrics import load_lpips, lpips_distance, max_pixel_change
from hex.optimize import protect_tensor, seed_everything
from hex.surrogates import load_vae_encoder, require_cuda


def parse_args():
    p = argparse.ArgumentParser(description="Add an imperceptible anti-editing perturbation to an image.")
    p.add_argument("--config", default="configs/v5.yaml")
    p.add_argument("--inp", required=True, help="image file or folder of images")
    p.add_argument("--out", required=True, help="output PNG path (single image) or folder (batch)")
    p.add_argument("--eps", type=float)
    p.add_argument("--alpha", type=float)
    p.add_argument("--steps", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--resolution", type=int)
    p.add_argument("--model-id", dest="model_id")
    p.add_argument("--no-jpeg", action="store_true", help="disable JPEG-aware training (debugging)")
    return p.parse_args()


def main():
    a = parse_args()
    cfg = load_config(a.config, eps=a.eps, alpha=a.alpha, steps=a.steps, seed=a.seed,
                      resolution=a.resolution, model_id=a.model_id)
    device = require_cuda()
    enc = load_vae_encoder(cfg.model_id, device)
    lp = load_lpips(device)
    eot = make_eot(cfg, use_jpeg=not a.no_jpeg)

    src = Path(a.inp)
    if src.is_dir():
        files = sorted(f for f in src.rglob("*") if f.suffix.lower() in IMAGE_EXTS)
        out_dir = Path(a.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        targets = [(f, out_dir / f"protected_{f.stem}.png") for f in files]
    else:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        targets = [(src, out)]
    if not targets:
        raise SystemExit(f"No images found in {src}")

    report = []
    for path, out_path in targets:
        im = load_square(path, cfg.resolution)
        x = pil_to_tensor(im, device)
        seed_everything(cfg.seed)
        xp = protect_tensor(x, enc, cfg, eot_fn=eot)
        tensor_to_pil(xp).save(out_path)                       # 8-bit PNG
        saved = pil_to_tensor(Image.open(out_path).convert("RGB"), device)   # measure the shipped file
        row = {"input": str(path), "output": str(out_path),
               "lpips": round(lpips_distance(lp, x, saved), 4),
               "max_pixel_change": round(max_pixel_change(saved, x), 2)}
        report.append(row)
        print(f"{path.name}: LPIPS {row['lpips']}  max change {row['max_pixel_change']}  -> {out_path}")

    if src.is_dir():
        (Path(a.out) / "protect_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

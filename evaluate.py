#!/usr/bin/env python
"""Does the protection still disturb AI edits after cleaning? (with a matched-random control)

    python evaluate.py --config configs/v5.yaml --original photo.jpg \\
        --protected outputs/protected.png --prompt "a person wearing a red jacket in a snowy street"

For each cleaner, both the protected image and a matched random-noise image are cleaned, edited with
Stable Diffusion img2img, and compared with the edit of the cleaned ORIGINAL. A protected score clearly
above the random score means the optimisation (not just noise) is doing something.
"""
import argparse
import json
import statistics as st
from pathlib import Path

from PIL import Image

from hex.baselines import matched_random_noise
from hex.cleaners import CLEANERS
from hex.config import load_config
from hex.editors import edit, load_img2img
from hex.imageio import load_square, pil_to_tensor, tensor_to_pil
from hex.mask import texture_mask
from hex.metrics import edit_lpips, load_lpips
from hex.surrogates import require_cuda


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/v5.yaml")
    p.add_argument("--original", required=True)
    p.add_argument("--protected", required=True)
    p.add_argument("--prompt", default="a person wearing a red jacket in a snowy street")
    p.add_argument("--strength", type=float, default=0.4)
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    p.add_argument("--cleaners", nargs="+", default=["none", "jpeg75", "down-up", "blur"],
                   choices=sorted(CLEANERS))
    p.add_argument("--out", default="outputs/eval_grid.png")
    return p.parse_args()


def main():
    a = parse_args()
    cfg = load_config(a.config)
    device = require_cuda()

    orig = load_square(a.original, cfg.resolution)
    prot = Image.open(a.protected).convert("RGB")
    if prot.size != orig.size:
        print(f"warning: resizing protected image {prot.size} -> {orig.size}")
        prot = prot.resize(orig.size, Image.LANCZOS)
    x = pil_to_tensor(orig, device)
    rnd = tensor_to_pil(matched_random_noise(x, cfg.eps, texture_mask(x, cfg.mask_kernel, cfg.mask_floor)))

    pipe = load_img2img(cfg.model_id, device)
    lp = load_lpips(device)

    tiles = [("original", orig), ("normal edit", edit(pipe, a.prompt, orig, a.seeds[0], a.strength, device=device))]
    rows = []
    for name in a.cleaners:
        fn = CLEANERS[name]
        co, cp, cr = fn(orig), fn(prot), fn(rnd)
        ps, rs = [], []
        for s in a.seeds:
            e_co = edit(pipe, a.prompt, co, s, a.strength, device=device)
            e_cp = edit(pipe, a.prompt, cp, s, a.strength, device=device)
            e_cr = edit(pipe, a.prompt, cr, s, a.strength, device=device)
            ps.append(edit_lpips(lp, e_co, e_cp, device))
            rs.append(edit_lpips(lp, e_co, e_cr, device))
            if s == a.seeds[0]:
                tiles.append((f"edit | {name}", e_cp))
        rows.append({"cleaner": name,
                     "random_mean": st.mean(rs), "random_std": st.pstdev(rs),
                     "protected_mean": st.mean(ps), "protected_std": st.pstdev(ps)})

    print(f"edit-LPIPS vs the edit of the cleaned original ({len(a.seeds)} seeds, strength {a.strength})")
    print(f"{'cleaner':14s} {'random (floor)':>18s} {'protected':>18s} {'ratio':>7s}")
    for r in rows:
        ratio = r["protected_mean"] / max(r["random_mean"], 1e-6)
        print(f"{r['cleaner']:14s} {r['random_mean']:10.3f} ± {r['random_std']:.3f} "
              f"{r['protected_mean']:10.3f} ± {r['protected_std']:.3f} {ratio:6.1f}x")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    T = cfg.resolution
    grid = Image.new("RGB", (T * len(tiles), T))
    for k, (_, im) in enumerate(tiles):
        grid.paste(im.resize((T, T)), (k * T, 0))
    grid.save(out)
    out.with_suffix(".json").write_text(json.dumps(rows, indent=2))
    print("columns:", " | ".join(n for n, _ in tiles))
    print("saved:", out)


if __name__ == "__main__":
    main()

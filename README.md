# Hex the Media

Adversarial protection that makes photos (and, in Phase 2, video) harder for diffusion models to edit,
while looking unchanged to people.

> **Honest scope.** This raises the cost of an AI edit and distorts casual edits. It is **not** a lock.
> Protections of this kind are known to weaken against cleaning (heavy compression, purification) and against
> editing models they were not optimised for. Results below come from **one test photo** so far; multi-photo and
> cross-model tests are the next milestone. Research and educational use: only protect your own photos or photos of
> people who agreed.

## What it does (Phase 1, frozen baseline "v5")
`protect.py` adds a small perturbation that is optimised against the Stable Diffusion 1.5 VAE encoder, with:

1. **A texture mask.** The pixel budget is spent on edges and texture, not on flat areas where change is visible
   (per-pixel ceiling `eps` = 10/255, about 15 % of that in flat areas).
2. **Transforms in the loop.** Each optimisation step sees a random resize round trip, blur, differentiable JPEG
   (quality 50-90) and noise, so the pattern survives ordinary re-compression.
3. **Reproducibility.** Everything is seeded and configured from `configs/v5.yaml`.

`evaluate.py` is the red team: it cleans the image (JPEG, down-up, blur, ...), edits it with SD img2img, and compares
against a **matched random-noise control** so you can tell optimisation from plain noise.

## Install

PyTorch first, then the rest.

**Windows / Linux laptop (NVIDIA GPU)**
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
# install torch + torchvision for your CUDA version from https://pytorch.org
pip install -r requirements.txt
python -m pytest            # CPU tests, no GPU or downloads needed
```
Keep the project outside OneDrive (for example `C:\dev\hex_the_media`), and use Python 3.12.

**Kaggle notebook** (GPU on, Internet on)
```python
!git clone <your-repo-url> hex_the_media
%cd hex_the_media
!pip -q install -r requirements.txt
```

## Use
```bash
# protect one image (or a folder)
python protect.py --config configs/v5.yaml --inp photo.jpg --out outputs/protected.png

# red-team it
python evaluate.py --config configs/v5.yaml --original photo.jpg --protected outputs/protected.png \
    --cleaners none jpeg75 down-up blur jpeg30 combo
```
The first run downloads the Stable Diffusion 1.5 weights from Hugging Face. If a token is needed, set `HF_TOKEN`
as an environment variable (on Kaggle: Add-ons -> Secrets). Never put it in code.

## Results so far (one photo; see `docs/EXPERIMENT_LOG.md`)
Edit-LPIPS between an edit of the cleaned protected image and an edit of the cleaned original (higher = bigger
effect), 5 seeds, edit strength 0.4. The random column is the floor.

| Cleaner | matched random | v5 |
|---|---|---|
| none | 0.106 | 0.174 |
| down-up 0.5x | 0.025 | 0.144 |
| blur r=1.0 | 0.029 | 0.153 |
| noise + median | 0.027 | 0.110 |
| JPEG 30 | 0.043 | 0.089 |
| down-up + blur + JPEG 40 | 0.047 | 0.076 |

Visibility: LPIPS 0.036 against the original. Reading: clear effect under mild cleaning, weak under heavy cleaning.

## Roadmap
- [x] M1: baseline method, CLI, evaluation, tests
- [ ] Multi-photo test (the generalisation gate)
- [ ] Transfer test on SDXL (different VAE) and a face-identity metric
- [ ] Ensemble of surrogate models
- [ ] Key-seeded, error-corrected invisible watermark + provenance (C2PA)
- [ ] Phase 2: video (temporal consistency, H.264)
- [ ] Web service (on hold until the core is validated)

## Layout
```
configs/v5.yaml     frozen settings
hex/                mask, transforms, PGD, metrics, editors (the attacker), baselines
protect.py          CLI: protect an image or folder
evaluate.py         CLI: red-team evaluation with a random-noise control
tests/              CPU smoke tests (stub encoder, no downloads)
docs/               experiment log
```
Add a `LICENSE` file before publishing.

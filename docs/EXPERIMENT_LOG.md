# Experiment log (single test photo, SD 1.5, Kaggle GPU)

Metrics: **visibility** = LPIPS(original, protected), lower is better. **Effect** = edit-LPIPS between an edit
of the protected image and an edit of the original (higher = the edit changed more), compared with a matched
random-noise control. Differences below about 0.03 are within seed-to-seed noise on this photo.

## Versions
| Version | Change | Visibility LPIPS | Notes |
|---|---|---|---|
| v1 | PGD against the VAE encoder, eps 8, resize/blur/noise transforms | 0.254 | Maze-like texture clearly visible on flat background |
| v2 | eps 6, cosine step decay, round (not truncate) when saving | 0.205 | Max pixel change now exactly eps |
| v3 | Texture mask (per-pixel budget), eps ceiling 10 | 0.047 | Large visibility gain; mask moved changes onto edges |
| v4 | + differentiable JPEG (quality 50-90) in the loop | 0.032 | Held its effect at JPEG 50 where v3 did not |
| v5 | Mask border fix (reflect padding) | 0.036 | **Frozen baseline** |
| v6 | Broader transforms (JPEG 20-90, resize 0.4+) | 0.027 | No clear gain on heavy cleaners, weaker without cleaning (negative result) |
| v7 | Low-frequency (128x128) perturbation under the mask | 0.030 | Weaker everywhere; no-cleaning effect about equal to random noise (negative result; mask clamping likely confounds the idea) |

## v5, 5 seeds, edit strength 0.4
| Condition | edit-LPIPS |
|---|---|
| matched random noise | 0.106 +/- 0.019 |
| matched random + JPEG75 | 0.050 +/- 0.008 |
| v5 | 0.174 +/- 0.008 |
| v5 + JPEG75 | 0.172 +/- 0.019 |
| v5 + JPEG50 | 0.173 +/- 0.029 |

## Cleaners (floor = matched random noise through the same cleaner)
| Cleaner | floor | v5 | v6 | v7 |
|---|---|---|---|---|
| none | 0.106 | 0.174 | 0.143 | 0.110 |
| down-up 0.5x | 0.025 | 0.144 | 0.134 | 0.107 |
| blur r=1.0 | 0.029 | 0.153 | 0.145 | 0.118 |
| noise + median | 0.027 | 0.110 | 0.078 | 0.072 |
| JPEG 30 | 0.043 | 0.089 | 0.088 | 0.063 |
| down-up + blur + JPEG 40 | 0.047 | 0.076 | 0.087 | 0.080 |

## Caveats (keep these in any write-up)
- One photo, one prompt, one editing model (SD 1.5, the same family the perturbation targets).
- The first purification test used SD 1.5 img2img, which passes through the attacked encoder, so it was an easy
  test. Pixel-space cleaners (table above) are the fairer one.
- Edit-LPIPS measures how different two edits look, not whether the person is still recognisable. A face-identity
  metric is planned.
- Under heavy cleaning (JPEG 30, combined cleaners) the effect drops to roughly 1.6-2x the random floor and the
  edits look close to the normal edit.
- Run-to-run variation: PGD on a GPU is not bit-for-bit repeatable, so v5 was regenerated with slightly different
  JPEG-robustness numbers between runs (JPEG75: 0.153, then 0.172).

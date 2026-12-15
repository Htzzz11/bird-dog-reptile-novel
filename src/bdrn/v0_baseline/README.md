# V0 - Baselines

**Owner:** Tianzhi Hou

## Scope

- Reproduce the provided CLIP ViT-B/32 baseline.
- Implement a prior-only reference predictor.
- Write standard fold-validation and full-test output files.

## Code

| Module | What |
|---|---|
| `features.py` | encodes all train/test images and the subclass/superclass prompts once with frozen CLIP ViT-B/32 (`ViT-B-32-quickgelu`, `openai` weights) and caches them in `data/cache/` |
| `heads.py` | subclass logits → `p_sub`, `p_super` (block sums), logits and novelty scores, shared by both heads |
| `zeroshot.py` | zero-shot head: softmax over each fold's known subclass prompts; nothing is fitted |
| `linear.py` | linear probe: standardised multinomial logistic regression per fold, fitted on the fold's train images only, C by 3-fold CV log loss |
| `prior.py` | prior-only predictor: every image of a fold gets the same leaf distribution; scored directly, no output files |

Novelty scores written (higher = more novel), at both levels (`nov_super__*` and, per known
superclass k, `nov_sub__*`): `msp`, `entropy`, `energy`, `maxcos` (cosine to the text prompts) and,
for the linear probe only, `protocos` (cosine to the class-mean train feature).

The OpenAI weights were trained with QuickGELU, so the model must be `ViT-B-32-quickgelu`; plain
`ViT-B-32` loads the same weights without an error but gives slightly wrong features. The cache
records the model and the loaders refuse a cache built with another one.

## How to run

    uv run python -m bdrn.v0_baseline.features                      # ~1.5 min on an M4; downloads ~600 MB of weights once
    uv run python -m bdrn.v0_baseline.zeroshot --template ensemble  # photo | description | ensemble; ~1 s
    uv run python -m bdrn.v0_baseline.linear                        # ~12 s
    uv run python scripts/score.py outputs/<model>/<run> --temperature both
    uv run python -m bdrn.v0_baseline.prior                         # prior-only rows; ~2 s

Each head writes `fold0_val.npz` … `fold5_val.npz`, `full_test.npz` and `meta.json` to
`outputs/<model>/<date>_<commit>/` and validates the run. There are no config files
(`configs/v0_baseline/`): every setting is in the code and recorded in `meta.json`.

**Reusing the features (V2/V4):** `features.image_features(names)` returns the cached (N, 512)
L2-normalised embeddings in the order of `names`; `features.text_features(template)` returns the
prompt embeddings and CLIP's logit scale.

## Locked runs

| Model | Run | Commit |
|---|---|---|
| `clip_b32_linear` (**V0 report row**) | `2026-12-15_5292b00` | `5292b00` |
| `clip_b32_zeroshot_ensemble` | `2026-12-15_c27747a` | `c27747a` |
| `clip_b32_zeroshot_photo` | `2026-12-15_c27747a` | `c27747a` |
| `clip_b32_zeroshot_description` | `2026-12-15_c27747a` | `c27747a` |

Outputs on the shared Drive: `bdrn/outputs/<model>/<run>/`. Scores:
`results/tables/scores/<model>__<run>.csv`; prior-only rows: `results/tables/scores/prior_only__folds.csv`.

## Findings (6 folds)

Best setup per model under the baseline-implied mix (21% seen, 51% novel subclass, 28% novel
superclass), Platt scaling leave-one-fold-out, temperature on:

| Model | Novelty (super / sub) | CE super | CE sub | Super acc | Sub acc | Sub seen | AUROC super / sub |
|---|---|---|---|---|---|---|---|
| `clip_b32_linear` | maxcos / energy | 0.073 | 0.327 | 97.5 | 87.0 | 57.1 | 99.8 / 85.9 |
| `clip_b32_zeroshot_ensemble` | maxcos / maxcos | 0.064 | 0.481 | 97.7 | 83.2 | 33.1 | 99.8 / 76.8 |
| `clip_b32_zeroshot_photo` | energy / maxcos | 0.076 | 0.475 | 97.3 | 83.5 | 36.0 | 99.7 / 77.9 |
| `clip_b32_zeroshot_description` | maxcos / maxcos | 0.067 | 0.508 | 97.8 | 82.2 | 27.1 | 99.7 / 73.8 |
| `prior_baseline` (knows the mix) | – | 1.092 | 1.289 | 36.0 | 79.0 | 0.0 | – |
| `prior_val` (other folds' val mix) | – | 1.216 | 1.304 | 28.0 | 79.0 | 0.0 | – |
| `prior_uniform` (every valid leaf equal) | – | 1.569 | 2.893 | 36.0 | 0.5 | 2.5 | – |
| Official CLIP B/32 baseline (test set) | – | 1.36 | 4.44 | 80.4 | 13.1 | 60.8 | – |

- The prior-only rows give every image of a fold the same leaf distribution, built from three group
  masses (seen / novel subclass / novel superclass) spread equally over the fold's valid leaves.
  Knowing only the mix (`prior_baseline`) already beats the official baseline's cross-entropy at
  both levels (1.09 vs 1.36, 1.29 vs 4.44), and always guessing "novel subclass" gives 79% subclass
  accuracy under this mix; the linear probe's CE is about four times lower than that floor.
- The superclass level is nearly solved on the folds; the text-prompt cosine (`maxcos`) is the best
  novel-superclass score in every model. The folds' novel superclass is a whole known animal group,
  so this AUROC is optimistic for the real test set.
- Training the linear probe cuts subclass CE by about a third against zero-shot and raises
  novel-subclass AUROC from about 77 to 86.
- Plain `photo` prompts beat the `description` text that seems to have generated the images;
  averaging both (`ensemble`) gives the best zero-shot superclass CE.
- Seen subclass accuracy is low because the novelty calibration is fitted on fold val sets that are
  84–88% novel subclass; correcting for the test prior is V5.

## Status

- [x] CLIP B/32 baseline (zero-shot and linear probe)
- [x] Prior-only baseline
- [x] Shared output validation
- [x] Fold results
- [ ] Runs uploaded to the shared Drive
- [ ] Leaderboard submission
- [ ] Locked report row

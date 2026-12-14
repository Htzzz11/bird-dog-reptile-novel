# Bird, Dog, Reptile, or Novel? Open-set classification under label shift

COMS 4776 (NNDL) Fall 2026 course project, Option 3. Team: Tianzhi Hou, Kien Giang, Joseph Zou.

## Task
- ~6.6k labelled 64x64 training images, superclasses bird / dog / reptile, each with subclasses.
- Predict a superclass in {bird, dog, reptile, novel} and a subclass in {training subclasses, novel}.
- The test set contains novel subclasses and a novel superclass, and its class frequencies differ from training.
- Metrics: accuracy (overall / seen / unseen) and categorical cross-entropy at both levels, so the probabilities need to be calibrated.

Baseline (CLIP ViT-B/32):

| CE super | CE sub | Super acc | Seen | Unseen | Sub acc | Seen | Unseen |
|---|---|---|---|---|---|---|---|
| 1.36 | 4.44 | 80.42 | 99.14 | 32.91 | 13.10* | 60.75 | 0.24 |

*printed as "1310" in the spec. This implies about 79% of test images are from an unseen subclass and about 28% from an unseen superclass.

## Plan (from the proposal)
Every model outputs one distribution over leaves: training subclasses, "novel subclass of k" for each superclass k, and "novel superclass". Both required outputs are marginals of it, and hard labels are decoded top-down.

| Version | Owner | Scope |
|---|---|---|
| **V0** | Tianzhi | CLIP B/32 baseline and prior-only predictor |
| **V1** | Kien | CNN from scratch and fine-tuned ResNet-50, with max-softmax novelty |
| **V2** | Joseph | Frozen and partially fine-tuned CLIP/DINOv2 features, Mahalanobis distance, and k-NN distance |
| **V3** | Kien | MC dropout, deep ensembles, predictive uncertainty, and temperature scaling |
| **V4** | Joseph | Open-vocabulary CLIP prompts using permitted external text |
| **V5** | Tianzhi | Validation-derived, non-transductive prior correction and final ensembling |

Test images must be predicted independently. V5 must not aggregate statistics across the hidden test set unless the course staff explicitly changes that rule.

Validation: folds that hold out some subclasses per superclass plus one whole superclass as pseudo-novel, with class priors resampled from a Dirichlet (novel fraction up to 0.8).

## Deadlines
- Final report (4–6 pages, NeurIPS style) + code: **2026-12-18, 11:59 pm**

## Layout
- `data/` competition data (git-ignored)
- `src/bdrn/shared/` common loaders, folds, metrics, calibration, hierarchy, and output utilities
- `src/bdrn/v0_baseline/` Tianzhi's baseline implementations
- `src/bdrn/v1_supervised/` Kien's supervised models
- `src/bdrn/v2_features/` Joseph's pretrained-feature methods
- `src/bdrn/v3_uncertainty/` Kien's uncertainty methods
- `src/bdrn/v4_open_vocabulary/` Joseph's open-vocabulary experiments
- `src/bdrn/v5_prior_correction/` Tianzhi's prior correction and ensemble
- `configs/` version-specific experiment configurations
- `notebooks/` owner-specific exploration only
- `scripts/` shared evaluation, submission, and report-generation entry points
- `results/` generated tables and figures; large model outputs stay on the shared Drive
- `report/` LaTeX report source, generated tables, and figures

See [`docs/ownership.md`](docs/ownership.md) for the branch workflow, directory rules, and completion checklist.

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

- **V0** CLIP B/32 baseline and a prior-only predictor
- **V1** CNN from scratch and a fine-tuned ResNet-50 (augmentation, weight decay, dropout, early stopping), with max-softmax novelty
- **V2** frozen vs partially fine-tuned CLIP / DINOv2 features, with Mahalanobis and k-NN novelty at each level
- **V3** deep ensembles / MC dropout, mutual-information novelty, temperature scaling
- **V4** open-vocabulary CLIP prompts (if external text is allowed)
- **V5** transductive EM estimate of the test priors over all leaves

Validation: folds that hold out some subclasses per superclass plus one whole superclass as pseudo-novel, with class priors resampled from a Dirichlet (novel fraction up to 0.8).

## Deadlines
- Final report (4–6 pages, NeurIPS style) + code: **2026-12-14, 2:00 pm**

## Layout
- `data/` competition data (git-ignored)
- `src/` code
- `notebooks/` exploration
- `results/` metrics and plots

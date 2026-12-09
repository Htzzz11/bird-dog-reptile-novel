# Version ownership and workflow

## Ownership

| Version | Owner | Primary deliverable |
|---|---|---|
| V0 | Tianzhi Hou | CLIP B/32 and prior-only baselines |
| V1 | Kien Giang | CNN and fine-tuned ResNet-50 |
| V2 | Joseph Zou | CLIP/DINOv2 features, Mahalanobis, and k-NN |
| V3 | Kien Giang | MC dropout and deep ensembles |
| V4 | Joseph Zou | Open-vocabulary CLIP prompts |
| V5 | Tianzhi Hou | Non-transductive prior correction and final ensemble |

Shared infrastructure is reviewed by the whole team and lives under `src/bdrn/shared/`. Version folders must import shared behavior instead of copying loaders, folds, metrics, calibration code, or output writers.

## Branches

Use short-lived branches and merge them through pull requests:

- `tianzhi-v0-v5`
- `kien-v1-v3`
- `joseph-v2-v4`

Large changes can use narrower branches such as `joseph-v2-clip-features` or `kien-v1-resnet`. Finished code belongs on `main`; the branches are not permanent storage for a method.

## Required experiment contract

Every version must:

1. Use the shared folds and the no-leakage rules in `docs/interface.md`.
2. Predict each test image independently.
3. Write the standard NPZ arrays described in `docs/interface.md`.
4. Record the owner, git commit, seed, backbone, hyperparameters, folds, and novelty scores in `meta.json`.
5. Store large outputs on the shared Drive under `bdrn/outputs/<model>/<date_commit>/`.
6. Generate report numbers from saved outputs through shared scripts rather than copying values by hand.

## Official comparison metrics

All versions are compared with the same scoring code and must report superclass and subclass categorical cross-entropy plus overall, seen, and unseen accuracy. Novelty AUROC and calibration error are useful diagnostics but do not replace the official metrics.

## Completion checklist

- [ ] V0 locked outputs and report row
- [ ] V1 locked outputs and report row
- [ ] V2 locked outputs and report row
- [ ] V3 locked outputs and report row
- [ ] V4 locked outputs and report row
- [ ] V5 locked outputs and report row
- [ ] Final ensemble locked
- [ ] Tables regenerated from locked outputs
- [ ] Report commit and output run IDs recorded

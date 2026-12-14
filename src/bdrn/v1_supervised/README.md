# V1 - Supervised models

**Owner:** Kien Giang

## Scope

- Train a CNN from scratch.
- Fine-tune an ImageNet-pretrained ResNet-50.
- Compare augmentation, weight decay, dropout, and early stopping.
- Use maximum softmax probability as the initial novelty score.

## Code

| Module | What |
|---|---|
| `data.py` | loads `train.npz`/`test.npz`, fold subsets from `splits/folds.json`, 10% early-stopping hold-out of each fold's train, label remapping, augmentation |
| `models.py` | `SmallCNN` (4 stages, 64 px), torchvision ResNet-18/50; two heads (superclass, subclass) after a dropout layer |
| `train.py` | CLI: trains per fold / `full`, early stopping, temperature scaling, writes `<fold>_val.npz` / `full_test.npz`, `meta.json`, checkpoints; optional MC-dropout outputs |
| `outputs.py` | novelty scores, temperature fitting, NPZ validation and writing (interface section 4) |
| `evaluate.py` | provisional scorer: leave-one-fold-out Platt scaling, leaf composition, competition metrics and novelty AUROC |

Novelty scores written (higher = more novel): `nov_super__{msp, entropy, maxlogit, energy, sub_msp,
sub_entropy, sub_energy}` and `nov_sub__{msp, entropy, maxlogit, energy}` (per superclass k, from
the subclass distribution conditioned on k).

How to run: `notebooks/kien/v1_v3_colab.ipynb` (T4), or see `configs/v1_supervised/README.md`.

## Status

- [x] CNN training pipeline
- [x] ResNet-50 fine-tuning
- [x] Regularization ablation configs
- [x] Standard output files (validated on write)
- [ ] Fold results (needs a GPU run on the real data)
- [ ] Locked report row

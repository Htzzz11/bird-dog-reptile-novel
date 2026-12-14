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

How to run: `notebooks/kien/v1_v3_colab.ipynb` (Colab GPU), or see `configs/v1_supervised/README.md`.
Report tables: `python -m bdrn.v1_supervised.report_tables` turns the evaluator CSVs in
`results/tables/` into `report/tables/v1_v3_main.tex`, `v1_ablations.tex` and `v3_mc_samples.tex`.

## Locked run

- Run ID `2026-12-14_kien`, code at commit `c5a518d` (branch `kien-v1-v3`; the commit only re-saved
  the notebook from Colab, so the code equals `a18e841`). A100, seed 0.
- Outputs on the shared Drive: `bdrn/outputs/<model>/2026-12-14_kien/` for `cnn_scratch`,
  `cnn_scratch_mc20`, `resnet50_ft`, `resnet50_ft_mc{5,20,50}`, the ablations `resnet50_ft_{no_aug,
  basic_aug,no_wd,no_dropout,no_es}`; ensemble members `resnet50_ft/2026-12-14_kien_s{1..4}`.
- Fold scores: `results/tables/v1_v3_main.csv` and `v1_ablations.csv` (all novelty-score pairs).

## Findings (6 folds, natural fold priors)

- Closed-set heads are strong (ResNet-50: 100% superclass, 96.5% subclass on seen images); novelty
  detection is the bottleneck.
- Max-softmax is a weak novel-superclass score for the fine-tuned ResNet-50 (AUROC 66); energy
  scores reach 94 and cut superclass CE from 0.68 to 0.36.
- Removing weight decay, dropout or early stopping changes every metric by at most 0.04 CE.
  Removing augmentation costs 0.9 points of seen subclass accuracy but slightly improves
  novel-superclass AUROC (96.0 vs 94.1); single seeds, see notebook section 7 for seed spread.

## Status

- [x] CNN training pipeline
- [x] ResNet-50 fine-tuning
- [x] Regularization ablation configs
- [x] Standard output files (validated on write)
- [x] Fold results (run `2026-12-14_kien`)
- [x] Report tables generated (`report/tables/v1_*.tex`)
- [ ] Seed spread (notebook section 7) and report text

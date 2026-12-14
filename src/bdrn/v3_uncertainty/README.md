# V3 - Predictive uncertainty

**Owner:** Kien Giang

## Scope

- Add Monte Carlo dropout to eligible supervised models.
- Train deep ensembles with independent seeds.
- Compare predictive entropy, mutual information, and related uncertainty scores.
- Apply temperature scaling.

## Code

| Module | What |
|---|---|
| `mc_dropout.py` | T stochastic passes from a V1 checkpoint (dropout on, BatchNorm frozen, each image on its own) |
| `ensemble.py` | averages M seeded V1 runs from their output files; adds mutual information, variation ratio and member-averaged scores |

Temperature scaling (`bdrn.v1_supervised.outputs.fit_temperature`) fits one T per head on the
seen hold-out of each fold's train set; with S samples it fits the averaged probability. It can move
to `bdrn.shared` once the shared calibration module exists.

## Locked run

Run `2026-12-14_kien` (see `src/bdrn/v1_supervised/README.md`). MC dropout: `resnet50_ft_mc{5,20,50}`
and `cnn_scratch_mc20`; deep ensemble of 5 seeds: `resnet50_ft_ens5`. Scores in
`results/tables/v1_v3_main.csv`, `v3_ensemble.csv` and `v3_mc_samples.csv`.

## Findings (6 folds, natural fold priors)

- The 5-seed ensemble is the best V1/V3 model: with member-averaged energy scores (`avg_energy`)
  superclass CE 0.28, subclass CE 0.18, novel-superclass AUROC 95.6.
- Mutual information beats max-softmax as a novelty score (ResNet-50 superclass AUROC 66 to 80 with
  MC dropout, 84 with the ensemble) but stays well below energy.
- MC dropout (dropout only before the heads) barely changes the predictions: energy scores are
  identical for T = 5, 20 and 50; MI's AUROC rises only from 77 to 80.
- For ensembles use the `avg_*` energy and max-logit scores: the plain `energy`/`maxlogit` of an
  ensemble come from averaged log-probabilities, not logits, and measure member disagreement.
- The averaged ensemble probabilities are not re-temperature-scaled after averaging.

## Status

- [x] MC dropout
- [x] Deep ensemble
- [x] Uncertainty scores (entropy, MI, variation ratio, energy)
- [x] Temperature scaling
- [x] Standard output files
- [x] Fold results (run `2026-12-14_kien`)
- [x] Report tables generated (`report/tables/v1_v3_main.tex`, `v3_mc_samples.tex`)
- [x] Report section draft (`report/sections/v1_v3.tex`)
- [ ] Team review and merge

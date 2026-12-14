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

## Status

- [x] MC dropout
- [x] Deep ensemble
- [x] Uncertainty scores (entropy, MI, variation ratio, energy)
- [x] Temperature scaling
- [x] Standard output files
- [ ] Fold results (needs a GPU run on the real data)
- [ ] Locked report row and ablation table

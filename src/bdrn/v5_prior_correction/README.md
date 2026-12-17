# V5 - Prior correction and final ensemble

**Owner:** Tianzhi Hou

## Scope

- Select or estimate prior settings from the validation-fold simulations.
- Correct leaf probabilities without aggregating hidden test images.
- Compare raw, calibrated, and prior-corrected probabilities.
- Build the final ensemble from standard saved outputs.

The confirmed independent-prediction rule excludes transductive EM over the complete test set unless course staff explicitly changes that rule.

## Status

- [x] Validation-derived prior procedure (`correction.py`)
- [x] Prior-correction ablation (`run.py`; results in `results/tables/v5/`)
- [x] Calibration integration
- [x] Ensemble selection (`ensemble.py`, members in `configs/v5_prior_correction/ensemble.json`)
- [x] Standard output files
- [ ] Locked report row and final ensemble (ensemble run `2026-12-16_eed9d76`; report row pending)

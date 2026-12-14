# V3 configurations

Owner: Kien Giang.

- **MC dropout**: `mc_samples` in the V1 configs (20 by default) writes `<model>_mc20/<run>/`
  straight after training. Other T values from the saved checkpoints:
  `python -m bdrn.v3_uncertainty.mc_dropout --source <run> --samples 5|10|50 ...`
- **Deep ensemble**: train the V1 config with `--set seed=1`, `seed=2`, ... into separate runs, then
  `python -m bdrn.v3_uncertainty.ensemble --members <run_s0> <run_s1> ... --model resnet50_ft_ens5`.
- **Temperature scaling**: `calibrate: true` fits one temperature per head on the 10% of each
  fold's train images held back for early stopping (seen classes only; no val/test labels).
- Uncertainty scores written: MSP, entropy, max-logit, energy, and with S > 1 samples mutual
  information (BALD) and variation ratio; `nov_*__avg_*` in ensembles are member averages.

# Shared infrastructure

Common code belongs here:

- data loading and preprocessing;
- fixed open-set folds;
- official metrics and diagnostic metrics;
- hierarchy and leaf-probability composition;
- Platt and temperature calibration;
- standard NPZ output validation and writing; and
- run metadata validation.

Version folders must import these utilities instead of maintaining private copies.

## Modules

| Module | Use it for |
|---|---|
| `data.py` | `load_split(fold, split)`, `fold_info(fold)`, `split_names(...)` (row order of output files), `targets(...)`, `sub_to_super()` |
| `outputs.py` | `new_run_dir(model)`, `write_output(...)`, `write_meta(...)`; check a run with `uv run python -m bdrn.shared.outputs validate <run_dir>` |
| `leaf.py` | `compose(p_super, p_sub, g0, gk, s2s)` → 91 leaves, `marginals(P)`, `decode(P)` |
| `metrics.py` | Official metrics, `evaluate(...)` under raw / baseline-implied / Dirichlet label shift, AUROC, ECE |

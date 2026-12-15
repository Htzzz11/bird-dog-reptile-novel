# Shared scripts

Place team-wide command-line entry points here:

- validate standard model-output files;
- calculate official and diagnostic metrics;
- create leaderboard submissions; and
- generate LaTeX tables and report figures from locked outputs.

Version-specific model logic belongs under `src/bdrn/v0_*` through `src/bdrn/v5_*`.

## Available

| Script | What |
|---|---|
| `score.py` | `uv run python scripts/score.py outputs/<model>/<run> [--pairs msp:energy] [--temperature off\|on\|both]`: validates the run, calibrates leave-one-fold-out, scores under the natural, baseline-implied and Dirichlet label-shift mixes, writes `results/tables/scores/<model>__<run>.csv` |

Validate a run on its own with `uv run python -m bdrn.shared.outputs validate outputs/<model>/<run>`.

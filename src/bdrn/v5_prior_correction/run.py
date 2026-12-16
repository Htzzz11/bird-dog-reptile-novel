"""V5 prior-correction ablation for one run and calibration config.

    uv run python -m bdrn.v5_prior_correction.run outputs/<model>/<run> --pairs maxcos:energy --temperature on

Rows written to ``results/tables/v5/<model>__<run>__<super>-<sub>-<T>.csv`` (same columns as the
scorer, scenarios val / baseline_mix / dirichlet):

- ``A_none``: calibrated leaves, no correction;
- ``B_fold_lofo``: the grid prior chosen on the other folds, for each fold (honest estimate);
- ``B_fold_all``: the grid prior chosen on all folds (the one used for the test file), in-sample;
- ``C_baseline_mix``: pi_t = 21/51/28, alpha = 1.

The chosen B prior (on all folds) is saved next to the CSV as JSON, for ``make_submission.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from bdrn.shared import data as dm
from bdrn.shared import metrics as mm
from bdrn.shared.calibration import CalConfig, lofo_leaves
from bdrn.shared.outputs import load_run
from bdrn.shared.scoring import score_fold_leaves
from bdrn.v5_prior_correction import correction as pc


def out_dir() -> Path:
    return dm.repo_root() / "results" / "tables" / "v5"


def ablation(run_dir, super_score: str, sub_score: str, temperature: bool, n_draws=mm.N_DRAWS, seed=0,
             priors: list[pc.Prior] | None = None) -> tuple[pd.DataFrame, dict]:
    folds, _ = load_run(run_dir)
    s2s = dm.sub_to_super()
    leaves = lofo_leaves(folds, CalConfig(super_score, sub_score, temperature), s2s)
    pv = pc.calibration_masses(folds)
    priors = priors if priors is not None else pc.grid()

    table = pc.sweep(folds, leaves, s2s, priors, n_draws, seed)
    best_all = priors[pc.select(table)]
    lofo = {f: priors[i] for f, i in pc.lofo_choice(table).items()}

    variants = {
        "A_none": {f.fold: leaves[f.fold] for f in folds},
        "B_fold_lofo": {f.fold: lofo[f.fold].apply(leaves[f.fold], pv[f.fold]) for f in folds},
        "B_fold_all": {f.fold: best_all.apply(leaves[f.fold], pv[f.fold]) for f in folds},
        "C_baseline_mix": {f.fold: pc.BASELINE.apply(leaves[f.fold], pv[f.fold]) for f in folds},
    }
    run_dir = Path(run_dir)
    head = {"model": run_dir.parent.name, "run": run_dir.name, "super_score": super_score,
            "sub_score": sub_score, "temperature": temperature}
    rows = []
    for name, lv in variants.items():
        rows += [{**head, "correction": name, **r} for r in score_fold_leaves(folds, lv, s2s, n_draws, seed)]
    chosen = {
        "B_fold_all": {"pi_t": list(best_all.pi_t), "alpha": best_all.alpha},
        "B_fold_lofo": {str(f): {"pi_t": list(p.pi_t), "alpha": p.alpha} for f, p in lofo.items()},
        "pi_v_all_folds": pc.group_masses(folds).round(4).tolist(),
        "groups": list(pc.GROUPS),
        "grid_size": len(priors),
        "objective": "mean ce_super + ce_sub over Dirichlet draws",
    }
    return pd.DataFrame(rows), chosen


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--pairs", required=True, help="super:sub novelty scores")
    ap.add_argument("--temperature", choices=["off", "on"], default="off")
    ap.add_argument("--draws", type=int, default=mm.N_DRAWS)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    s, b = a.pairs.split(":", 1)
    t = a.temperature == "on"
    df, chosen = ablation(a.run, s, b, t, a.draws)
    od = a.out or out_dir()
    od.mkdir(parents=True, exist_ok=True)
    stem = f"{a.run.parent.name}__{a.run.name}__{s}-{b}-{'T' if t else 'noT'}"
    df.to_csv(od / f"{stem}.csv", index=False, float_format="%.4f")
    (od / f"{stem}.json").write_text(json.dumps(chosen, indent=2) + "\n")
    cols = ["correction", "scenario", "ce_super", "ce_sub", "acc_super", "acc_super_seen", "acc_super_unseen",
            "acc_sub", "acc_sub_seen", "acc_sub_unseen"]
    with pd.option_context("display.width", 250, "display.precision", 3):
        print(df[cols].to_string(index=False))
    print(json.dumps({"csv": str(od / f"{stem}.csv"), "B_fold_all": chosen["B_fold_all"],
                      "pi_v": chosen["pi_v_all_folds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

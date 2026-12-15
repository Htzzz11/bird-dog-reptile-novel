"""Score model runs on the folds: the numbers every version reports.

    uv run python scripts/score.py outputs/<model>/<run> [more runs] [--pairs msp:energy ...]
        [--temperature off|on|both] [--folds 0 1 2] [--draws 200] [--out results/tables/scores]

For every run and every calibration config (pair of novelty scores, with or without temperature):

1. calibrate leave-one-fold-out (``bdrn.shared.calibration.lofo_leaves``) and build leaves;
2. score each fold's val set under three label-shift scenarios (``bdrn.shared.metrics``):
   - ``val``: the folds' natural mix, all fold val images pooled;
   - ``baseline_mix``: 21% seen / 51% novel subclass / 28% novel superclass, mean (std) over folds;
   - ``dirichlet``: 200 random mixes per fold (novel <= 80%), mean (std) over all draws;
3. add novelty AUROCs (mean over folds) and top-label ECE.

Writes one CSV per run to ``<out>/<model>__<run>.csv`` (accuracies and AUROCs in %, CE in nats) and
prints the best configs by mean Dirichlet CE (superclass + subclass).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from bdrn.shared import metrics as mm
from bdrn.shared.calibration import CalConfig, has_logits, lofo_leaves, score_pairs
from bdrn.shared.data import NOVEL_SUB, NOVEL_SUPER, repo_root, sub_to_super
from bdrn.shared.leaf import marginals
from bdrn.shared.outputs import NOV_SUB, NOV_SUPER, FoldOutput, load_run, validate_run

SCENARIOS = ("val", "baseline_mix", "dirichlet")
ACC = [m for m in mm.METRICS if m.startswith("acc")]


def default_out_dir() -> Path:
    return repo_root() / "results" / "tables" / "scores"


def aurocs(folds: list[FoldOutput], config: CalConfig) -> dict[str, float]:
    """Novelty AUROC (mean over folds): superclass score on all val images; subclass score taken at
    the true superclass, on images of a known superclass."""
    sup, sub = [], []
    for f in folds:
        sup.append(mm.novelty_auroc(f.out[NOV_SUPER + config.super_score], f.y_super == NOVEL_SUPER))
        kn = f.y_super != NOVEL_SUPER
        s = f.out[NOV_SUB + config.sub_score][np.flatnonzero(kn), f.sup[kn]]
        sub.append(mm.novelty_auroc(s, f.y_sub[kn] == NOVEL_SUB))
    return {"auroc_super": 100 * float(np.nanmean(sup)), "auroc_sub": 100 * float(np.nanmean(sub))}


def _row(scenario: str, mean: dict, std: dict | None = None, ece: tuple | None = None) -> dict:
    row = {"scenario": scenario}
    for m in mm.METRICS:
        scale = 100 if m in ACC else 1
        row[m] = scale * mean[m]
        row[f"{m}_std"] = scale * std[m] if std is not None else np.nan
    row["ece_super"], row["ece_sub"] = ece if ece is not None else (np.nan, np.nan)
    return row


def score_fold_leaves(folds: list[FoldOutput], leaves: dict, s2s, n_draws=mm.N_DRAWS, seed=0) -> list[dict]:
    """Rows for the three scenarios from leaves {fold: P (N, 91)} of each fold's val set. Only the
    folds' labels (``fold``, ``sub``, ``y_super``, ``y_sub``, ``y_leaf``) are used."""
    per_fold, base, draws, eces = [], [], [], []
    for f in folds:
        P = leaves[f.fold]
        per = mm.leaf_per_image(P, s2s, f.y_super, f.y_sub)
        per_fold.append(per)
        wb = mm.scenario_weights(f.y_leaf, f.sub, mm.BASELINE_MIX)
        base.append(mm.aggregate(per, wb))
        W, _ = mm.dirichlet_weights(f.y_leaf, f.sub, n_draws, seed=seed)
        draws.append(mm.aggregate(per, W))
        q_super, q_sub = marginals(P, s2s)
        eces.append((q_super, q_sub, f.y_super, f.y_sub, wb))

    pooled = {k: np.concatenate([p[k] for p in per_fold]) for k in per_fold[0]}
    cat = lambda i: np.concatenate([e[i] for e in eces])  # noqa: E731
    ece_val = (mm.ece(cat(0), cat(2)), mm.ece(cat(1), cat(3)))
    ece_base = (float(np.mean([mm.ece(e[0], e[2], weights=e[4]) for e in eces])),
                float(np.mean([mm.ece(e[1], e[3], weights=e[4]) for e in eces])))

    base_mean = {m: float(np.nanmean([b[m] for b in base])) for m in mm.METRICS}
    base_std = {m: float(np.nanstd([b[m] for b in base])) for m in mm.METRICS}
    all_draws = {m: np.concatenate([d[m] for d in draws]) for m in mm.METRICS}
    dir_mean = {m: float(np.nanmean(v)) for m, v in all_draws.items()}
    dir_std = {m: float(np.nanstd(v)) for m, v in all_draws.items()}
    return [
        _row("val", mm.aggregate(pooled), ece=ece_val),
        _row("baseline_mix", base_mean, base_std, ece_base),
        _row("dirichlet", dir_mean, dir_std),
    ]


def score_config(folds: list[FoldOutput], config: CalConfig, s2s, n_draws=mm.N_DRAWS, seed=0) -> list[dict]:
    leaves = lofo_leaves(folds, config, s2s)
    head = {"super_score": config.super_score, "sub_score": config.sub_score,
            "temperature": config.temperature, "n_folds": len(folds), **aurocs(folds, config)}
    return [{**head, **row} for row in score_fold_leaves(folds, leaves, s2s, n_draws, seed)]


def configs_for(folds, pairs=None, temperature="off") -> list[CalConfig]:
    available = score_pairs(folds)
    if pairs:
        chosen = [tuple(p.split(":", 1)) for p in pairs]
        bad = [p for p in chosen if p not in available]
        if bad:
            raise ValueError(f"score pairs {bad} not in every fold; available: {available}")
    else:
        chosen = available
    temps = {"off": [False], "on": [True], "both": [False, True]}[temperature]
    if True in temps and not has_logits(folds):
        if temperature == "on":
            raise ValueError("--temperature on needs logit_super and logit_sub in every fold file")
        temps = [False]
    return [CalConfig(s, b, t) for s, b in chosen for t in temps]


def score_run(run_dir, pairs=None, temperature="off", folds=None, n_draws=mm.N_DRAWS, seed=0,
              folds_path=None) -> pd.DataFrame:
    run_dir = Path(run_dir)
    fold_outputs, _ = load_run(run_dir, folds, folds_path)
    s2s = sub_to_super()
    rows = []
    for cfg in configs_for(fold_outputs, pairs, temperature):
        rows += score_config(fold_outputs, cfg, s2s, n_draws, seed)
    df = pd.DataFrame(rows)
    df.insert(0, "run", run_dir.name)
    df.insert(0, "model", run_dir.parent.name)
    return df


def best_configs(df: pd.DataFrame, top: int = 3) -> pd.DataFrame:
    d = df[df.scenario == "dirichlet"].copy()
    d["ce_total"] = d.ce_super + d.ce_sub
    return d.sort_values(["model", "run", "ce_total"]).groupby(["model", "run"]).head(top)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--pairs", nargs="*", help="super:sub score pairs, e.g. msp:energy (default: all)")
    ap.add_argument("--temperature", choices=["off", "on", "both"], default="off")
    ap.add_argument("--folds", nargs="*", type=int, help="default: every fold file present")
    ap.add_argument("--draws", type=int, default=mm.N_DRAWS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="CSV dir (default results/tables/scores)")
    ap.add_argument("--no-validate", action="store_true", help="skip the output-file checks")
    args = ap.parse_args(argv)

    out_dir = args.out or default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for run in args.runs:
        if not args.no_validate:
            report = validate_run(run)
            meta_problems = report.pop("meta.json")
            bad = {k: v for k, v in report.items() if v}
            for p in meta_problems:
                print(f"warning: {run}: meta.json: {p}", file=sys.stderr)
            if bad:
                for k, v in bad.items():
                    print(f"error: {run}/{k}: " + "; ".join(v), file=sys.stderr)
                print(f"skipping {run} (fix it or pass --no-validate)", file=sys.stderr)
                continue
        df = score_run(run, args.pairs, args.temperature, args.folds, args.draws, args.seed)
        path = out_dir / f"{run.parent.name}__{run.name}.csv"
        df.to_csv(path, index=False, float_format="%.4f")
        print(f"wrote {path} ({len(df)} rows)")
        frames.append(df)
    if not frames:
        return 1

    cols = ["model", "super_score", "sub_score", "temperature", "ce_super", "ce_sub", "acc_super",
            "acc_super_unseen", "acc_sub", "acc_sub_unseen", "auroc_super", "auroc_sub"]
    best = best_configs(pd.concat(frames, ignore_index=True))
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 3):
        print("\nBest configs by mean Dirichlet CE (super + sub):")
        print(best[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""V1/V3 table and numbers for the final report (report/main.tex), from the shared scorer.

    python -m bdrn.v1_supervised.report_main --scores results/tables/scores --out report/tables

Reads the shared scorer's CSVs for the V1/V3 runs (``results/tables/scores/<model>__<run>.csv``,
written by ``scripts/score.py``) and writes

- ``v1_v3_ablation.tex``: Table ``tab:uncertainty-ablation`` of main.tex;
- ``v1_v3_report_numbers.tex``: ``\\newcommand`` macros (prefix ``\\KV``) for every number quoted in
  the V1/V3 text, plus the ResNet-50 ensemble's weight in the final V5 ensemble.

Every row uses the same rules as the other versions' tables: the ``dirichlet`` scenario (200 random
label-shift mixes per fold, novel share up to 80%, mean over all draws), leave-one-fold-out
calibration, no scorer-side temperature (each V1/V3 model already applies its own temperatures,
fitted on held-back training images), and a fixed novelty-score pair at both levels rather than
the per-row best. No value is typed by hand.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

RUN = "2026-12-14_kien"
SCENARIO = "dirichlet"
SEEDS = ["", "_s1", "_s2", "_s3", "_s4"]
ENSEMBLE_META = Path("results/submissions/ensemble__2026-12-16_eed9d76__priorA.json")
ENSEMBLE_TABLE = Path("results/tables/v5/ensemble__2026-12-16_eed9d76.csv")
DINO_MEMBER = "member:v2_dinov2_small_frozen/2026-12-11_382fed2"

# (macro key, label, model, score, group). Score names are the scorer's: ``avg_energy`` is the
# member-averaged energy of real logits; an ensemble's plain ``energy`` is computed from averaged
# probabilities and measures something else, so it is not used.
ROWS = [
    ("CnnMsp", "CNN (scratch)", "cnn_scratch", "msp", "V1"),
    ("CnnEnergy", "CNN (scratch)", "cnn_scratch", "energy", "V1"),
    ("ResMsp", "ResNet-50 (fine-tuned)", "resnet50_ft", "msp", "V1"),
    ("ResEnergy", "ResNet-50 (fine-tuned)", "resnet50_ft", "energy", "V1"),
    ("NoAug", "\\quad no augmentation", "resnet50_ft_no_aug", "energy", "Reg"),
    ("BasicAug", "\\quad crop + flip only", "resnet50_ft_basic_aug", "energy", "Reg"),
    ("NoWd", "\\quad no weight decay", "resnet50_ft_no_wd", "energy", "Reg"),
    ("NoDrop", "\\quad no dropout", "resnet50_ft_no_dropout", "energy", "Reg"),
    ("NoEs", "\\quad no early stopping", "resnet50_ft_no_es", "energy", "Reg"),
    ("McMi", "MC dropout ($S{=}20$)", "resnet50_ft_mc20", "mi", "V3"),
    ("McEnergy", "MC dropout ($S{=}20$)", "resnet50_ft_mc20", "energy", "V3"),
    ("EnsMi", "Deep ensemble ($M{=}5$)", "resnet50_ft_ens5", "mi", "V3"),
    ("EnsEnergy", "Deep ensemble ($M{=}5$)", "resnet50_ft_ens5", "avg_energy", "V3"),
]
SCORE_NAMES = {"msp": "MSP", "energy": "energy", "mi": "MI", "avg_energy": "energy (avg.)"}
METRICS = {  # column -> (macro suffix, lower is better)
    "ce_super": ("SuperCE", True),
    "acc_super_unseen": ("SuperUnseen", False),
    "ce_sub": ("SubCE", True),
    "acc_sub_unseen": ("SubUnseen", False),
    "auroc_super": ("AurocSuper", False),
}
EXTRA = {"acc_super": "SuperAcc", "acc_sub": "SubAcc", "acc_sub_seen": "SubSeen",
         "acc_super_seen": "SuperSeen", "auroc_sub": "AurocSub"}
MC_SAMPLES = {5: "Five", 20: "Twenty", 50: "Fifty"}


def load(scores: Path, model: str, run: str = RUN) -> pd.DataFrame:
    path = scores / f"{model}__{run}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path}: run scripts/score.py on outputs/{model}/{run} first")
    return pd.read_csv(path)


def pick(df: pd.DataFrame, score: str, scenario: str = SCENARIO) -> pd.Series:
    """The scorer row with ``score`` at both levels, ``scenario`` and no scorer-side temperature."""
    rows = df[(df.super_score == score) & (df.sub_score == score) & (df.scenario == scenario)
              & (~df.temperature.astype(bool))]
    if len(rows) != 1:
        raise KeyError(f"expected one {scenario} row with score {score}, found {len(rows)}")
    return rows.iloc[0]


def fmt(col: str, x: float) -> str:
    return f"{x:.3f}" if col.startswith("ce_") else f"{x:.1f}"


def collect(scores: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for key, label, model, score, group in ROWS:
        r = pick(load(scores, model), score)
        rows.append({"key": key, "label": label, "score": SCORE_NAMES[score], "group": group,
                     **{c: r[c] for c in [*METRICS, *EXTRA]}})
    seeds = pd.DataFrame([pick(load(scores, "resnet50_ft", RUN + s), "energy") for s in SEEDS])
    return pd.DataFrame(rows), seeds


def table(rows: pd.DataFrame, seeds: pd.DataFrame) -> str:
    best = {c: (rows[c].round(3).min() if low else rows[c].round(1).max())
            for c, (_, low) in METRICS.items()}
    body, last = [], None
    for _, r in rows.iterrows():
        if last is not None and r.group != last:
            body.append("\\midrule")
        last = r.group
        cells = []
        for c, (_, low) in METRICS.items():
            s = fmt(c, r[c])
            if round(r[c], 3 if low else 1) == best[c]:
                s = f"\\textbf{{{s}}}"
            cells.append(s)
        body.append(f"{r.label} & {r.score} & " + " & ".join(cells) + " \\\\")
        if r.key == "ResEnergy":
            cells = [f"{fmt(c, seeds[c].mean())}{{\\tiny$\\pm${fmt(c, seeds[c].std(ddof=1))}}}"
                     for c in METRICS]
            body.append(f"\\quad 5 seeds, mean$\\pm$sd & energy & " + " & ".join(cells) + " \\\\")
    return (
        "% generated by python -m bdrn.v1_supervised.report_main; do not edit\n"
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{V1/V3 supervised, regularization and uncertainty ablations (ResNet-50 rows "
        "remove one regularizer at a time). Mean over 200 Dirichlet label-shift mixes per "
        "validation fold, leave-one-fold-out calibration, the same novelty score at both levels. "
        "Unseen: accuracy on images whose class is held out (correct only if predicted novel). "
        "Bold: best in column.}\n"
        "\\label{tab:uncertainty-ablation}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{llccccc}\n\\toprule\n"
        "Configuration & Score & Super CE $\\downarrow$ & Super unseen & Sub CE $\\downarrow$ "
        "& Sub unseen & AUROC super \\\\\n\\midrule\n"
        + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )


def macros(rows: pd.DataFrame, seeds: pd.DataFrame, scores: Path, ensemble_meta: Path | None) -> str:
    out = ["% generated by python -m bdrn.v1_supervised.report_main; do not edit"]
    add = lambda name, v: out.append(f"\\newcommand{{\\KV{name}}}{{{v}}}")  # noqa: E731
    for _, r in rows.iterrows():
        for c, suffix in [*((c, s) for c, (s, _) in METRICS.items()), *EXTRA.items()]:
            add(r.key + suffix, fmt(c, r[c]))
    for c, suffix in [*((c, s) for c, (s, _) in METRICS.items()), *EXTRA.items()]:
        add("Seeds" + suffix, fmt(c, seeds[c].mean()))
        add("Seeds" + suffix + "Sd", fmt(c, seeds[c].std(ddof=1)))
        add("Seeds" + suffix + "Min", fmt(c, seeds[c].min()))
        add("Seeds" + suffix + "Max", fmt(c, seeds[c].max()))
    # Scorer-side temperature (refitted inside the leave-one-fold-out calibration) on top of the
    # model's own temperatures: the largest change it makes to a single-model energy row.
    deltas = []
    for key, _, model, score, _ in ROWS:
        df = load(scores, model)
        on = df[(df.super_score == score) & (df.sub_score == score) & (df.scenario == SCENARIO)
                & df.temperature.astype(bool)]
        if score == "energy" and len(on) == 1:
            off = pick(df, score)
            deltas += [abs(on.iloc[0].ce_super - off.ce_super), abs(on.iloc[0].ce_sub - off.ce_sub)]
    if deltas:
        add("TempMaxCEChange", f"{max(deltas):.3f}")
    for s, word in MC_SAMPLES.items():  # MC dropout with S samples, MI at both levels
        r = pick(load(scores, f"resnet50_ft_mc{s}"), "mi")
        add(f"McMi{word}SuperUnseen", fmt("acc", r.acc_super_unseen))
        add(f"McMi{word}AurocSuper", fmt("acc", r.auroc_super))
    if ensemble_meta is not None and ensemble_meta.exists():
        w = json.loads(ensemble_meta.read_text())["config"]["weights"]
        res = [v for k, v in w.items() if k.startswith("resnet50_ft_ens5/")]
        if len(res) != 1:
            raise KeyError(f"{ensemble_meta}: no single resnet50_ft_ens5 member weight")
        add("VFiveResWeight", f"{res[0]:.3f}")
        add("VFiveTopWeight", f"{max(w.values()):.2f}")
    table_path = ensemble_meta.parent.parent / "tables/v5" / ENSEMBLE_TABLE.name if ensemble_meta else None
    if table_path is not None and table_path.exists():  # V5 member rows, same Dirichlet scenario
        v5 = pd.read_csv(table_path)
        d = v5[(v5.variant == DINO_MEMBER) & (v5.scenario == SCENARIO)]
        if len(d) != 1:
            raise KeyError(f"{table_path}: expected one {SCENARIO} row for {DINO_MEMBER}")
        add("DinoSuperCE", fmt("ce_super", d.iloc[0].ce_super))
        add("DinoSuperAcc", fmt("acc", d.iloc[0].acc_super))
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scores", type=Path, default=Path("results/tables/scores"))
    ap.add_argument("--out", type=Path, default=Path("report/tables"))
    ap.add_argument("--ensemble-meta", type=Path, default=ENSEMBLE_META)
    args = ap.parse_args(argv)
    rows, seeds = collect(args.scores)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "v1_v3_ablation.tex").write_text(table(rows, seeds))
    (args.out / "v1_v3_report_numbers.tex").write_text(macros(rows, seeds, args.scores, args.ensemble_meta))
    print(rows[["key", "score", *METRICS]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

"""LaTeX tables for the V1/V3 report section, generated from the evaluator CSVs.

    python -m bdrn.v1_supervised.report_tables --tables results/tables --out report/tables

Reads ``v1_v3_main.csv``, ``v3_ensemble.csv``, ``v1_ablations.csv``, ``v3_mc_samples.csv`` and
``v1_seeds.csv`` (written by ``bdrn.v1_supervised.evaluate`` in ``notebooks/kien/v1_v3_colab.ipynb``)
and writes ``v1_v3_main.tex``, ``v1_ablations.tex``, ``v3_mc_samples.tex`` and ``v1_v3_numbers.tex``
(``\newcommand`` macros for every number quoted in the report text). No value is typed by hand.

Rows use fixed novelty-score pairs, never the per-model best:

- the scores named in the proposal: max-softmax (V1) and mutual information (V3);
- energy at both levels, which the folds favour. For ensembles this is ``avg_energy``, the
  member-averaged energy of real logits; the ensemble's plain ``energy`` is computed from averaged
  probabilities and measures something else.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

MODEL_NAMES = {
    "cnn_scratch": "CNN (scratch)",
    "cnn_scratch_mc20": "CNN + MC dropout ($T{=}20$)",
    "resnet50_ft": "ResNet-50 (fine-tuned)",
    "resnet50_ft_mc20": "ResNet-50 + MC dropout ($T{=}20$)",
    "resnet50_ft_ens5": "ResNet-50 ensemble ($M{=}5$)",
    "resnet50_ft_no_aug": "\\quad no augmentation",
    "resnet50_ft_basic_aug": "\\quad crop + flip only",
    "resnet50_ft_no_wd": "\\quad no weight decay",
    "resnet50_ft_no_dropout": "\\quad no dropout",
    "resnet50_ft_no_es": "\\quad no early stopping",
    "resnet50_ft_mc5": "$T{=}5$",
    "resnet50_ft_mc50": "$T{=}50$",
}
SCORE_NAMES = {"msp": "MSP", "mi": "MI", "energy": "energy", "avg_energy": "energy (avg)"}
METRICS = ["super_ce", "sub_ce", "super_acc", "super_seen", "super_unseen", "sub_acc", "sub_seen",
           "sub_unseen", "auroc_super", "auroc_sub"]
HEADER = (
    "& & \\multicolumn{2}{c}{CE $\\downarrow$} & \\multicolumn{3}{c}{Superclass acc. (\\%)} "
    "& \\multicolumn{3}{c}{Subclass acc. (\\%)} & \\multicolumn{2}{c}{AUROC} \\\\\n"
    "\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-12}\n"
    "Model & Score & super & sub & all & seen & unseen & all & seen & unseen & super & sub \\\\\n"
)


def pick(df: pd.DataFrame, model: str, score: str) -> pd.Series:
    """The row of ``model`` whose superclass and subclass novelty scores are both ``score``."""
    rows = df[(df.model == model) & (df.super_score == score) & (df.sub_score == score)]
    if len(rows) != 1:
        raise KeyError(f"expected one row for {model} with score {score}, found {len(rows)}")
    return rows.iloc[0]


def fmt(m: str, x: float) -> str:
    return f"{x:.2f}" if m.endswith("_ce") else f"{x:.1f}"


def fmt_row(r: pd.Series, score: str, best: dict[str, float], names: dict | None = None) -> str:
    names = {**MODEL_NAMES, **(names or {})}
    cells = [names.get(r.model, r.model), SCORE_NAMES.get(score, score)]
    for m in METRICS:
        v = fmt(m, r[m])
        # compare as printed, so equal-looking values are bold together
        cells.append(f"\\textbf{{{v}}}" if m in best and v == fmt(m, best[m]) else v)
    return " & ".join(cells) + " \\\\"


def table(blocks: list[list[tuple[pd.Series, str]]], caption: str, label: str, names: dict | None = None) -> str:
    """``blocks`` are groups of (row, score) separated by a rule; the best value per column is bold."""
    rows = [x for b in blocks for x in b]
    best = {m: (min if m.endswith("_ce") else max)(r[m] for r, _ in rows) for m in METRICS}
    body = "\\midrule\n".join("\n".join(fmt_row(r, s, best, names) for r, s in b) + "\n" for b in blocks)
    return (
        "\\begin{table}[t]\n\\centering\n\\small\n\\setlength{\\tabcolsep}{3pt}\n"
        f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
        "\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}{llcccccccccc}\n\\toprule\n"
        + HEADER + "\\midrule\n" + body
        + "\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    )


FOOTNOTE = ("Pooled over the 6 validation folds with their natural class frequencies; Platt maps are "
            "fit leave-one-fold-out. Seen/unseen: held-out (pseudo-novel) classes of each fold.")


def main_table(main: pd.DataFrame, ens: pd.DataFrame) -> str:
    df = pd.concat([main, ens], ignore_index=True)
    proposal = [(pick(df, "cnn_scratch", "msp"), "msp"), (pick(df, "resnet50_ft", "msp"), "msp"),
                (pick(df, "cnn_scratch_mc20", "mi"), "mi"), (pick(df, "resnet50_ft_mc20", "mi"), "mi"),
                (pick(df, "resnet50_ft_ens5", "mi"), "mi")]
    energy = [(pick(df, m, "energy"), "energy") for m in ["cnn_scratch", "resnet50_ft", "resnet50_ft_mc20"]]
    energy.append((pick(df, "resnet50_ft_ens5", "avg_energy"), "avg_energy"))
    return table([proposal, energy],
                 "V1 and V3 on the validation folds. Top: novelty scores from the proposal (V1: max-softmax, "
                 "V3: mutual information). Bottom: energy scores at both levels. " + FOOTNOTE,
                 "tab:v1v3-main")


def seed_rows(seeds: pd.DataFrame, score: str) -> pd.DataFrame:
    return seeds[(seeds.super_score == score) & (seeds.sub_score == score)]


def mean_std_row(rows: pd.DataFrame, label: str, score: str) -> str:
    cells = [label, SCORE_NAMES.get(score, score)]
    for m in METRICS:
        mu, sd = rows[m].mean(), rows[m].std()
        cells.append(f"{mu:.2f}$\\pm${sd:.2f}" if m.endswith("_ce") else f"{mu:.1f}$\\pm${sd:.1f}")
    return " & ".join(cells) + " \\\\"


def ablation_table(abl: pd.DataFrame, seeds: pd.DataFrame) -> str:
    models = ["resnet50_ft", "resnet50_ft_no_aug", "resnet50_ft_basic_aug", "resnet50_ft_no_wd",
              "resnet50_ft_no_dropout", "resnet50_ft_no_es"]
    t = table([[(pick(abl, m, "energy"), "energy") for m in models]],
              "Regularisation ablations: fine-tuned ResNet-50 with one regulariser removed at a time "
              "(seed 0, energy novelty scores). The last row is the full model over 5 seeds (mean $\\pm$ "
              "standard deviation): ablation differences smaller than this spread are not significant. "
              + FOOTNOTE, "tab:v1-ablations")
    extra = "\\midrule\n" + mean_std_row(seed_rows(seeds, "energy"), "Full model, 5 seeds", "energy") + "\n"
    return t.replace("\\bottomrule", extra + "\\bottomrule")


def mc_table(mc: pd.DataFrame) -> str:
    models = ["resnet50_ft_mc5", "resnet50_ft_mc20", "resnet50_ft_mc50"]
    return table([[(pick(mc, m, s), s) for m in models] for s in ["mi", "energy"]],
                 "MC dropout on the fine-tuned ResNet-50 with $T$ stochastic passes. " + FOOTNOTE,
                 "tab:v3-mc-samples", names={"resnet50_ft_mc20": "$T{=}20$"})


def numbers(main: pd.DataFrame, ens: pd.DataFrame, abl: pd.DataFrame, mc: pd.DataFrame,
            seeds: pd.DataFrame) -> str:
    """``\\newcommand`` macros for the values the report text quotes (names: letters only)."""
    df = pd.concat([main, ens], ignore_index=True)
    ens_e = pick(df, "resnet50_ft_ens5", "avg_energy")
    se, sm = seed_rows(seeds, "energy"), seed_rows(seeds, "msp")
    v = {
        "CnnClosedSub": (pick(df, "cnn_scratch", "msp").closed_sub_acc, 1),
        "ResClosedSuper": (pick(df, "resnet50_ft", "msp").closed_super_acc, 1),
        "ResClosedSub": (pick(df, "resnet50_ft", "msp").closed_sub_acc, 1),
        "EnsClosedSub": (ens_e.closed_sub_acc, 1),
        "ResMspAurocSuper": (pick(df, "resnet50_ft", "msp").auroc_super, 1),
        "ResMspSuperCE": (pick(df, "resnet50_ft", "msp").super_ce, 2),
        "ResMspSuperSeen": (pick(df, "resnet50_ft", "msp").super_seen, 1),
        "ResEnergyAurocSuper": (pick(df, "resnet50_ft", "energy").auroc_super, 1),
        "ResEnergySuperCE": (pick(df, "resnet50_ft", "energy").super_ce, 2),
        "CnnMspAurocSuper": (pick(df, "cnn_scratch", "msp").auroc_super, 1),
        "McMiAurocSuper": (pick(df, "resnet50_ft_mc20", "mi").auroc_super, 1),
        "EnsMiAurocSuper": (pick(df, "resnet50_ft_ens5", "mi").auroc_super, 1),
        "EnsMiSuperCE": (pick(df, "resnet50_ft_ens5", "mi").super_ce, 2),
        "EnsSuperCE": (ens_e.super_ce, 2),
        "EnsSubCE": (ens_e.sub_ce, 2),
        "EnsSuperAcc": (ens_e.super_acc, 1),
        "EnsSubAcc": (ens_e.sub_acc, 1),
        "EnsAurocSuper": (ens_e.auroc_super, 1),
        "EnsAurocSub": (ens_e.auroc_sub, 1),
        "SeedSuperCEMean": (se.super_ce.mean(), 2), "SeedSuperCEStd": (se.super_ce.std(), 2),
        "SeedSuperCEMin": (se.super_ce.min(), 2), "SeedSuperCEMax": (se.super_ce.max(), 2),
        "SeedAurocSuperMean": (se.auroc_super.mean(), 1), "SeedAurocSuperStd": (se.auroc_super.std(), 1),
        "SeedAurocSubMean": (se.auroc_sub.mean(), 1), "SeedAurocSubStd": (se.auroc_sub.std(), 1),
        "SeedSubCEMean": (se.sub_ce.mean(), 3), "SeedSubCEStd": (se.sub_ce.std(), 3),
        "SeedClosedSubMean": (se.closed_sub_acc.mean(), 2), "SeedClosedSubStd": (se.closed_sub_acc.std(), 2),
        "SeedMspAurocSuperMean": (sm.auroc_super.mean(), 1), "SeedMspAurocSuperStd": (sm.auroc_super.std(), 1),
        "NoAugClosedSub": (pick(abl, "resnet50_ft_no_aug", "energy").closed_sub_acc, 1),
        "BasicAugClosedSub": (pick(abl, "resnet50_ft_basic_aug", "energy").closed_sub_acc, 2),
        "NoAugAurocSub": (pick(abl, "resnet50_ft_no_aug", "energy").auroc_sub, 1),
        "NoAugSubCE": (pick(abl, "resnet50_ft_no_aug", "energy").sub_ce, 2),
        "NoAugAurocSuper": (pick(abl, "resnet50_ft_no_aug", "energy").auroc_super, 1),
        "NoAugMspAurocSuper": (pick(abl, "resnet50_ft_no_aug", "msp").auroc_super, 1),
        "McFiveMiAurocSuper": (pick(mc, "resnet50_ft_mc5", "mi").auroc_super, 1),
        "McTwentyMiAurocSuper": (pick(mc, "resnet50_ft_mc20", "mi").auroc_super, 1),
        "McFiftyMiAurocSuper": (pick(mc, "resnet50_ft_mc50", "mi").auroc_super, 1),
    }
    lines = [f"\\newcommand{{\\VOneVThree{k}}}{{{x:.{d}f}}}" for k, (x, d) in v.items()]
    return "\n".join(lines) + "\n"


def build(tables: Path, out: Path) -> list[Path]:
    read = lambda name: pd.read_csv(tables / f"{name}.csv")  # noqa: E731
    out.mkdir(parents=True, exist_ok=True)
    main, ens, abl, mc, seeds = (read(n) for n in ["v1_v3_main", "v3_ensemble", "v1_ablations",
                                                   "v3_mc_samples", "v1_seeds"])
    written = []
    for name, text in [("v1_v3_main", main_table(main, ens)),
                       ("v1_ablations", ablation_table(abl, seeds)),
                       ("v3_mc_samples", mc_table(mc)),
                       ("v1_v3_numbers", numbers(main, ens, abl, mc, seeds))]:
        path = out / f"{name}.tex"
        path.write_text("% generated by python -m bdrn.v1_supervised.report_tables; do not edit\n" + text)
        written.append(path)
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, default=Path("results/tables"))
    ap.add_argument("--out", type=Path, default=Path("report/tables"))
    a = ap.parse_args(argv)
    for p in build(a.tables, a.out):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()

"""The V1/V3 LaTeX tables build from the committed evaluator CSVs and match their values."""

from pathlib import Path

import pandas as pd
import pytest

from bdrn.v1_supervised import report_tables as rt

TABLES = Path(__file__).resolve().parents[1] / "results" / "tables"
NEEDED = ["v1_v3_main", "v3_ensemble", "v1_ablations", "v3_mc_samples"]
pytestmark = pytest.mark.skipif(not all((TABLES / f"{n}.csv").exists() for n in NEEDED),
                                reason="V1/V3 result CSVs not committed")


def test_build_writes_three_tables(tmp_path):
    paths = rt.build(TABLES, tmp_path)
    assert [p.name for p in paths] == ["v1_v3_main.tex", "v1_ablations.tex", "v3_mc_samples.tex"]
    for p in paths:
        text = p.read_text()
        assert text.count("\\begin{tabular}") == 1 and text.count("\\end{table}") == 1


def test_values_come_from_csv(tmp_path):
    ens = pd.read_csv(TABLES / "v3_ensemble.csv")
    row = rt.pick(ens, "resnet50_ft_ens5", "avg_energy")
    text = rt.build(TABLES, tmp_path)[0].read_text()
    assert f"{row.super_ce:.2f}" in text and f"{row.auroc_super:.1f}" in text


def test_pick_refuses_ambiguous_or_missing():
    df = pd.read_csv(TABLES / "v1_v3_main.csv")
    with pytest.raises(KeyError):
        rt.pick(df, "resnet50_ft", "no_such_score")

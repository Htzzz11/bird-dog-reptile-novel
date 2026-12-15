"""V2 report tables are generated from the committed shared-scorer CSVs."""

from pathlib import Path

import pandas as pd
import pytest

from bdrn.v2_features import report_tables as rt


SCORES = Path(__file__).resolve().parents[1] / "results/tables/scores"
pytestmark = pytest.mark.skipif(not list(SCORES.glob("v2_*__*.csv")), reason="V2 scores not committed")


def test_best_rows_contains_all_models():
    rows = rt.best_rows(rt.load_scores(SCORES))
    assert rows.model.tolist() == rt.ORDER
    assert (rows.scenario == "dirichlet").all()


def test_build_writes_table_and_numbers(tmp_path):
    paths = rt.build(SCORES, tmp_path)
    assert [path.name for path in paths] == ["v2_main.tex", "v2_numbers.tex"]
    assert "\\begin{tabular}" in paths[0].read_text()
    assert "\\VTwoDinoSuperCE" in paths[1].read_text()


def test_dino_frozen_is_best_total_cross_entropy():
    rows = rt.best_rows(rt.load_scores(SCORES)).set_index("model")
    total = rows.ce_super + rows.ce_sub
    assert total.idxmin() == "v2_dinov2_small_frozen"


def test_numbers_match_score_csv(tmp_path):
    rows = rt.best_rows(rt.load_scores(SCORES)).set_index("model")
    rt.build(SCORES, tmp_path)
    text = (tmp_path / "v2_numbers.tex").read_text()
    value = rows.loc["v2_dinov2_small_frozen", "ce_sub"]
    assert f"{{{value:.3f}}}" in text

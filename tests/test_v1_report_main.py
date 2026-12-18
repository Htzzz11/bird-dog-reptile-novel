import re
from pathlib import Path

import pandas as pd
import pytest

from bdrn.v1_supervised import report_main as rm

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "results/tables/scores"
META = ROOT / rm.ENSEMBLE_META

pytestmark = pytest.mark.skipif(not (SCORES / "resnet50_ft__2026-12-14_kien.csv").exists(),
                                reason="shared-scorer CSVs for the V1/V3 runs not present")


def test_rows_come_from_the_dirichlet_no_temperature_row():
    rows, seeds = rm.collect(SCORES)
    df = pd.read_csv(SCORES / "resnet50_ft__2026-12-14_kien.csv")
    ref = df[(df.super_score == "energy") & (df.sub_score == "energy") & (df.scenario == "dirichlet")
             & (~df.temperature.astype(bool))].iloc[0]
    got = rows.set_index("key").loc["ResEnergy"]
    assert got.ce_super == ref.ce_super and got.acc_super_unseen == ref.acc_super_unseen
    assert len(seeds) == 5 and seeds.ce_super.iloc[0] == ref.ce_super


def test_pick_refuses_missing_scores():
    df = pd.read_csv(SCORES / "resnet50_ft__2026-12-14_kien.csv")
    with pytest.raises(KeyError):
        rm.pick(df, "mi")  # a single model has no mutual information


def test_main_writes_table_and_unique_macros(tmp_path):
    rm.main(["--scores", str(SCORES), "--out", str(tmp_path), "--ensemble-meta", str(META)])
    tex = (tmp_path / "v1_v3_ablation.tex").read_text()
    assert "\\label{tab:uncertainty-ablation}" in tex and tex.count("\\\\\n") >= len(rm.ROWS) + 2
    names = re.findall(r"\\newcommand\{(\\[A-Za-z]+)\}", (tmp_path / "v1_v3_report_numbers.tex").read_text())
    assert len(names) == len(set(names)) and all(n.startswith("\\KV") for n in names)
    assert "\\KVVFiveResWeight" in names and "\\KVSeedsSuperCESd" in names

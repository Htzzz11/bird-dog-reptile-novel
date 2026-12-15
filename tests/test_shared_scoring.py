import pandas as pd
import pytest
from conftest import make_model_run

from bdrn.shared import scoring as sc


@pytest.fixture
def run_dir(synthetic, tmp_path):
    d = tmp_path / "outputs" / "fake_model" / "2026-12-15_abc"
    d.mkdir(parents=True)
    return make_model_run(d, synthetic["folds_path"])


def test_score_run_shape_and_ranges(run_dir):
    df = sc.score_run(run_dir, n_draws=20)
    assert len(df) == 4 * 3  # 4 score pairs x 3 scenarios
    assert set(df.scenario) == set(sc.SCENARIOS)
    assert (df.model == "fake_model").all() and (df.run == "2026-12-15_abc").all()
    for m in ["acc_super", "acc_sub", "auroc_super", "auroc_sub"]:
        assert df[m].between(0, 100).all()
    assert (df[["ce_super", "ce_sub"]] > 0).all().all()
    val = df[df.scenario == "val"]
    assert val.ce_super_std.isna().all()


def test_informative_scores_win(run_dir):
    df = sc.score_run(run_dir, n_draws=20)
    d = df[df.scenario == "dirichlet"].set_index(["super_score", "sub_score"])
    assert d.loc[("good", "good"), "ce_super"] < d.loc[("noise", "good"), "ce_super"]
    assert d.loc[("good", "good"), "ce_sub"] < d.loc[("good", "noise"), "ce_sub"]
    assert d.loc[("good", "good"), "auroc_super"] > 80 > d.loc[("noise", "noise"), "auroc_super"]
    best = sc.best_configs(df, top=1)
    assert (best.super_score.iloc[0], best.sub_score.iloc[0]) == ("good", "good")


def test_pairs_temperature_and_folds(run_dir):
    df = sc.score_run(run_dir, pairs=["good:good"], temperature="both", folds=[0, 1, 2], n_draws=10)
    assert len(df) == 2 * 3 and set(df.temperature) == {False, True} and (df.n_folds == 3).all()
    with pytest.raises(ValueError):
        sc.score_run(run_dir, pairs=["good:missing"], n_draws=10)


def test_cli_writes_csv(run_dir, tmp_path, capsys):
    out = tmp_path / "tables"
    assert sc.main([str(run_dir), "--draws", "10", "--out", str(out)]) == 0
    csv = out / "fake_model__2026-12-15_abc.csv"
    assert len(pd.read_csv(csv)) == 12
    assert "Best configs" in capsys.readouterr().out


def test_cli_skips_invalid_run(run_dir, tmp_path, capsys):
    (run_dir / "fold0_val.npz").write_bytes(b"not an npz")
    assert sc.main([str(run_dir), "--draws", "10", "--out", str(tmp_path / "t")]) == 1
    assert "skipping" in capsys.readouterr().err

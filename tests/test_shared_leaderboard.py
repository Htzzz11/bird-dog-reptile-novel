import pandas as pd
import pytest

from bdrn.shared import leaderboard as lb

ROWS = [
    # superclass all/seen/unseen built from a 30% novel-superclass mix,
    # subclass all/seen/unseen from a 20% seen-subclass mix
    dict(key="baseline", name="Baseline", super_seen=99.0, super_unseen=30.0, sub_seen=60.0, sub_unseen=1.0),
    dict(key="v0_linear", name="V0", super_seen=96.0, super_unseen=70.0, sub_seen=84.0, sub_unseen=76.0),
    dict(key="v5_ens_a", name="A", super_seen=97.0, super_unseen=90.0, sub_seen=78.0, sub_unseen=95.0),
    dict(key="v5_ens_c", name="C", super_seen=98.0, super_unseen=76.0, sub_seen=77.0, sub_unseen=95.0),
]


@pytest.fixture
def csv(tmp_path):
    df = pd.DataFrame(ROWS)
    df["super_acc"] = 0.7 * df.super_seen + 0.3 * df.super_unseen
    df["sub_acc"] = 0.2 * df.sub_seen + 0.8 * df.sub_unseen
    path = tmp_path / "leaderboard.csv"
    df.to_csv(path, index=False)
    return path


def test_implied_mix_recovers_the_test_shares(csv):
    mix = lb.implied_mix(lb.load(csv))
    assert mix.novel_super.tolist() == pytest.approx([0.3] * 4)
    assert mix.seen.tolist() == pytest.approx([0.2] * 4)
    assert mix.novel_sub.tolist() == pytest.approx([0.5] * 4)


def test_main_writes_table_and_unique_macros(csv, tmp_path):
    lb.main(["--csv", str(csv), "--out", str(tmp_path / "out")])
    tex = (tmp_path / "out" / "leaderboard.tex").read_text()
    assert "\\label{tab:leaderboard}" in tex and "\\textbf{95.00}" in tex  # A's unseen sub ties C
    names = [l.split("}")[0] for l in (tmp_path / "out" / "leaderboard_numbers.tex").read_text().splitlines()
             if l.startswith("\\newcommand")]
    assert len(names) == len(set(names))
    assert "\\newcommand{\\LBTestMixNovelSuper" in "\n".join(names)


def test_load_rejects_bad_rows(csv, tmp_path):
    df = pd.read_csv(csv)
    bad = tmp_path / "bad.csv"
    pd.concat([df, df.iloc[[0]]]).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        lb.load(bad)
    df.loc[0, "super_acc"] = 101
    df.to_csv(bad, index=False)
    with pytest.raises(ValueError, match="percentages"):
        lb.load(bad)

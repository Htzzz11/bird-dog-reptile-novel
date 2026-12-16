import json

import numpy as np
import pandas as pd
import pytest
from conftest import make_model_run

from bdrn.shared import data as dm
from bdrn.shared import submission as sb


@pytest.fixture
def run(synthetic, tmp_path):
    return make_model_run(tmp_path / "outputs" / "fake" / "run", synthetic["folds_path"])


def test_make_writes_checked_file(synthetic, run, tmp_path):
    out = tmp_path / "subs"
    path = sb.make(run, "good", "good", temperature=True, out_dir=out, n_expected=10)
    df = pd.read_csv(path)
    assert list(df.columns) == sb.COLUMNS and len(df) == 10
    assert sb.check(df, n_expected=10) == []
    assert df.image.tolist() == [f"{i}.jpg" for i in range(10)]  # sorted by image number
    rec = json.loads(path.with_suffix(".json").read_text())
    assert rec["config"] == {"super_score": "good", "sub_score": "good", "temperature": True,
                             "calibrated_on_folds": "all fold files in the run", "prior_correction": None}
    assert rec["predicted_mix"]["rows"] == 10 and rec["leaderboard"]["submitted"] is None

    with pytest.raises(sb.SubmissionError, match="exists"):
        sb.make(run, "good", "good", temperature=True, out_dir=out, n_expected=10)
    with pytest.raises(sb.SubmissionError, match="score pair"):
        sb.make(run, "good", "missing", out_dir=out, n_expected=10)


def test_build_labels_are_consistent(synthetic, run):
    df, P = sb.build(run, "good", "good")
    assert P.shape == (10, dm.N_LEAF)
    s2s = dm.sub_to_super()
    sup, sub = df.superclass_index.to_numpy(), df.subclass_index.to_numpy()
    assert ((sup != 3) | (sub == 87)).all()
    known = sub < 87
    assert (s2s[sub[known]] == sup[known]).all()


def _good(n=10):
    s2s = dm.sub_to_super()
    sub = np.arange(n) % 87
    return pd.DataFrame({"image": [f"{i}.jpg" for i in range(n)], "superclass_index": s2s[sub],
                         "subclass_index": sub})


def test_check_catches_problems(synthetic):
    assert sb.check(_good(), n_expected=10) == []
    assert "columns" in sb.check(_good().rename(columns={"image": "img"}))[0]
    assert any("rows" in e for e in sb.check(_good().iloc[:9], n_expected=10))
    dup = _good()
    dup.loc[1, "image"] = "0.jpg"
    assert any("duplicate" in e for e in sb.check(dup, n_expected=10))
    bad = _good()
    bad.loc[0, ["superclass_index", "subclass_index"]] = [3, 5]
    assert any("superclass 3" in e for e in sb.check(bad, n_expected=10))
    wrong = _good()
    wrong.loc[0, "superclass_index"] = (wrong.loc[0, "superclass_index"] + 1) % 3
    assert any("different superclass" in e for e in sb.check(wrong, n_expected=10))
    rng = _good()
    rng.loc[0, "subclass_index"] = 88
    assert any("outside" in e for e in sb.check(rng, n_expected=10))
    floats = _good().astype({"subclass_index": float})
    assert any("integers" in e for e in sb.check(floats, n_expected=10))


def test_prior_option(synthetic, run, tmp_path):
    from bdrn.v5_prior_correction import correction as pc

    out = tmp_path / "subs"
    a = sb.make(run, "good", "good", out_dir=out, n_expected=10)
    c = sb.make(run, "good", "good", out_dir=out, n_expected=10, prior="baseline")
    x = sb.make(run, "good", "good", out_dir=out, n_expected=10, prior=([0.6, 0.3, 0.1], 0.5))
    assert c.name.endswith("__priorC.csv") and x.name.endswith("__prior-0.6-0.3-0.1-a0.5.csv")
    rec = json.loads(c.with_suffix(".json").read_text())
    assert rec["config"]["prior_correction"]["pi_t"] == list(pc.BASELINE.pi_t)
    assert sb.check(pd.read_csv(c), n_expected=10) == []

    # the correction is applied to the leaves before decoding
    _, Pa = sb.build(run, "good", "good")
    _, Pc = sb.build(run, "good", "good", prior="baseline")
    folds, _ = sb.load_run(run)
    np.testing.assert_allclose(Pc, pc.BASELINE.apply(Pa, pc.group_masses(folds)))
    assert a != c

    with pytest.raises(sb.SubmissionError, match="target mix"):
        sb.resolve_prior(([0.5, 0.5, 0.5], 1.0))
    assert sb.resolve_prior("none") is None and sb.resolve_prior(None) is None

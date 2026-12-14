import json

import numpy as np
import pytest

from bdrn.shared import data as dm
from bdrn.shared import outputs as om


def valid_arrays(fold, folds_path):
    """Uniform predictions over the fold's known classes, in the right order."""
    split = "test" if fold == "full" else "val"
    image = dm.split_names(fold, split, folds_path)
    info = dm.fold_info(fold, folds_path)
    n = len(image)
    p_super = np.tile(info.super_mask / info.super_mask.sum(), (n, 1))
    p_sub = np.tile(info.sub_mask / info.sub_mask.sum(), (n, 1))
    nov_sub = np.tile(info.super_mask.astype(float), (n, 1)) * 0.5
    return dict(image=image, p_super=p_super, p_sub=p_sub, logit_super=np.log(p_super + 1e-9),
                nov_super__msp=-p_super.max(1), nov_sub__msp=nov_sub)


def as_saved(arrays):
    """What load_output returns after write_output (dtype casts)."""
    return {k: (np.asarray(v, dtype=str) if k == "image" else np.asarray(v, dtype=np.float32))
            for k, v in arrays.items()}


def test_valid_output_roundtrip(synthetic, tmp_path):
    fp = synthetic["folds_path"]
    a = valid_arrays(0, fp)
    path = om.write_output(tmp_path / "fold0_val.npz", **a)
    assert om.validate_output(path, folds_path=fp) == []
    out = om.load_output(path)
    assert out["p_sub"].dtype == np.float32 and om.novelty_names(out) == (["msp"], ["msp"])


def test_refuses_overwrite_and_unknown_kwargs(synthetic, tmp_path):
    a = valid_arrays(0, synthetic["folds_path"])
    om.write_output(tmp_path / "fold0_val.npz", **a)
    with pytest.raises(om.OutputError):
        om.write_output(tmp_path / "fold0_val.npz", **a)
    with pytest.raises(om.OutputError):
        om.write_output(tmp_path / "fold1_val.npz", **a, novelty_msp=a["nov_super__msp"])


def _mutations(info):
    unknown_sub = int(np.flatnonzero(~info.sub_mask)[0])
    unknown_super = int(np.flatnonzero(~info.super_mask)[0])

    def leak_sub(a):
        a["p_sub"] = a["p_sub"] * 0.5
        a["p_sub"][:, unknown_sub] = 0.5
    def leak_nov(a):
        a["nov_sub__msp"][:, unknown_super] = 1.0
    def bad_rows(a):
        a["p_super"] = a["p_super"] * 0.9
    def nan(a):
        a["nov_super__msp"][0] = np.nan
    def reorder(a):
        a["image"] = a["image"][::-1].copy()
    def no_nov_sub(a):
        del a["nov_sub__msp"]
    def wrong_shape(a):
        a["nov_sub__msp"] = a["nov_sub__msp"][:, :2]
    def extra(a):
        a["probs"] = a["p_super"]

    return {"untrained subclass": (leak_sub, "did not train on"), "nov_sub column": (leak_nov, "untrained"),
            "row sums": (bad_rows, "sum to 1"), "nan": (nan, "nov_super__msp"),
            "order": (reorder, "order differs"), "missing score": (no_nov_sub, "nov_sub__"),
            "shape": (wrong_shape, ", 3)"), "extra": (extra, "unknown arrays")}


@pytest.mark.parametrize("case", ["untrained subclass", "nov_sub column", "row sums", "nan", "order",
                                  "missing score", "shape", "extra"])
def test_validator_catches(synthetic, case):
    fp = synthetic["folds_path"]
    a = valid_arrays(2, fp)
    mutate, msg = _mutations(dm.fold_info(2, fp))[case]
    mutate(a)
    errs = om.validate_arrays(as_saved(a), 2, fp)
    assert errs and any(msg in e for e in errs), errs


def test_float64_rejected(synthetic):
    fp = synthetic["folds_path"]
    out = as_saved(valid_arrays(0, fp))
    out["p_super"] = out["p_super"].astype(np.float64)
    assert any("float32" in e for e in om.validate_arrays(out, 0, fp))


def make_run(run, fp, folds=range(6), test=True, **meta_overrides):
    for f in folds:
        om.write_output(run / om.output_filename(f), **valid_arrays(f, fp))
    if test:
        om.write_output(run / "full_test.npz", **valid_arrays("full", fp))
    meta = dict(model="dummy", owner="test", backbone="none", hyperparameters={"a": 1}, seed=0,
                folds=list(folds), novelty_scores=["msp"], note="unit test")
    meta.update(meta_overrides)
    om.write_meta(run, **meta)


def test_validate_run(synthetic, tmp_path):
    fp = synthetic["folds_path"]
    run = om.new_run_dir("dummy", root=tmp_path, date="2026-12-13")
    make_run(run, fp)
    report = om.validate_run(run, fp)
    assert set(report) == {f"fold{f}_val.npz" for f in range(6)} | {"full_test.npz", "meta.json"}
    assert all(v == [] for v in report.values()), report
    meta = json.loads((run / "meta.json").read_text())
    assert meta["git_commit"] and "created" in meta


def test_validate_run_problems(synthetic, tmp_path):
    fp = synthetic["folds_path"]
    run = tmp_path / "r1"
    run.mkdir()
    make_run(run, fp, folds=[0, 1])
    errs = om.validate_run(run, fp)["meta.json"]
    assert any("folds 0, 1, 2" in e for e in errs)

    run2 = tmp_path / "r2"
    run2.mkdir()
    for f in (0, 1, 2):
        om.write_output(run2 / om.output_filename(f), **valid_arrays(f, fp))
    (run2 / "meta.json").write_text(json.dumps({"model": "x", "folds": [0, 1, 2, 3]}))
    errs = om.validate_run(run2, fp)["meta.json"]
    assert any("missing" in e for e in errs) and any("!= files present" in e for e in errs)


def test_meta_requires_fields(tmp_path):
    with pytest.raises(om.OutputError):
        om.write_meta(tmp_path, model="x")


def test_new_run_dir_never_reuses(tmp_path):
    a = om.new_run_dir("m", root=tmp_path, date="2026-12-13")
    b = om.new_run_dir("m", root=tmp_path, date="2026-12-13")
    assert a != b and b.name == a.name + "-2"
    with pytest.raises(om.OutputError):
        om.new_run_dir("Bad Name", root=tmp_path)


def test_filenames():
    assert om.fold_of_filename("fold3_val.npz") == 3
    assert om.fold_of_filename("full_test.npz") == "full"
    assert om.output_filename("full") == "full_test.npz"
    with pytest.raises(om.OutputError):
        om.fold_of_filename("fold6_val.npz")


def test_cli(synthetic, tmp_path, monkeypatch, capsys):
    fp = synthetic["folds_path"]
    run = tmp_path / "run"
    run.mkdir()
    make_run(run, fp)
    # The CLI uses the default folds path, so point fold_info at the synthetic folds.
    real = dm.fold_info
    monkeypatch.setattr(om, "fold_info", lambda f, p=None: real(f, fp))
    monkeypatch.setattr(om, "split_names", lambda f, s, p=None: dm.split_names(f, s, fp))
    assert om.main(["validate", str(run)]) == 0
    assert "all valid" in capsys.readouterr().out
    (run / "meta.json").unlink()
    assert om.main(["validate", str(run)]) == 1

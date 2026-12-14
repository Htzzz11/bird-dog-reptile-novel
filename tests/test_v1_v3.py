"""End-to-end V1/V3 pipeline on tiny synthetic data: train -> output files -> MC dropout -> ensemble -> eval."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bdrn import folds as fm  # noqa: E402
from bdrn.v1_supervised import evaluate, train  # noqa: E402
from bdrn.v1_supervised.data import N_SUBS, LabelMap  # noqa: E402
from bdrn.v1_supervised.outputs import fit_temperature, scores  # noqa: E402
from bdrn.v3_uncertainty import ensemble, mc_dropout  # noqa: E402


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """87 subclasses x 10 images, colours by superclass so a tiny CNN learns something."""
    root = tmp_path_factory.mktemp("bdrn")
    rng = np.random.default_rng(0)
    parent = np.repeat(np.arange(3), 29)[rng.permutation(87)]
    sub = np.repeat(np.arange(87), 10)
    sup = parent[sub]
    n = len(sub)
    imgs = rng.integers(0, 60, size=(n, 64, 64, 3), dtype=np.uint8)
    for i in range(n):
        imgs[i, :, :, sup[i]] += 150
        imgs[i, : 8 + sub[i] % 29, :8, :] = 255
    names = np.array([f"{i}.jpg" for i in range(n)])
    data = root / "prepared"
    data.mkdir()
    np.savez_compressed(data / "train.npz", images=imgs, image=names, super=sup, sub=sub)
    np.savez_compressed(data / "test.npz", images=imgs[:40], image=np.array([f"{i}.jpg" for i in range(40)]))
    f = fm.make_folds(names, sup, sub, seed=1)
    fj = root / "folds.json"
    fj.write_text(fm.dumps(f))
    return root, data, fj


CFG = ["epochs=2", "batch_size=64", "num_workers=0", "mc_samples=3", "augment=\"basic\"", "patience=1"]


def test_temperature_recovers_scale():
    rng = np.random.default_rng(0)
    true = rng.normal(size=(4000, 5)) * 2
    y = np.array([rng.choice(5, p=np.exp(r) / np.exp(r).sum()) for r in true])
    assert abs(fit_temperature(true * 3, y) - 3) < 0.4


def test_scores_shapes_and_zero_columns():
    lm = LabelMap([1, 2], list(range(0, 87, 2)))
    s2s = np.arange(87) % 3
    lm = LabelMap([1, 2], [c for c in range(87) if s2s[c] != 0])
    rng = np.random.default_rng(0)
    out = scores(rng.normal(size=(4, 7, 2)), rng.normal(size=(4, 7, len(lm.subs))), lm, s2s)
    assert out["p_super"][:, 0].max() == 0 and np.allclose(out["p_sub"].sum(1), 1, atol=1e-5)
    assert out["p_sub"][:, s2s == 0].max() == 0
    assert (out["nov_sub__msp"][:, 0] == 0).all() and "nov_super__mi" in out
    assert (out["nov_super__mi"] >= -1e-6).all()


def test_pipeline(world, tmp_path):
    root, data, fj = world
    out = tmp_path / "outputs"
    cfg = train.load_config(None, CFG)
    runs = []
    for seed in (0, 1):
        cfg_s = {**cfg, "seed": seed}
        d = train.run(cfg_s, data, out, ["0", "1", "2", "full"], f"r{seed}", fj)
        runs.append(d)
    d = runs[0]
    for name in ("fold0_val", "fold1_val", "fold2_val", "full_test"):
        with np.load(d / f"{name}.npz") as z:
            assert z["p_sub"].shape[1] == N_SUBS and np.allclose(z["p_super"].sum(1), 1, atol=1e-4)
        assert (out / "cnn_scratch_mc3" / "r0" / f"{name}.npz").exists()
    meta = json.loads((d / "meta.json").read_text())
    assert set(meta["folds"]) == {"fold0", "fold1", "fold2", "full"} and len(meta["sub_to_super"]) == 87
    with pytest.raises(FileExistsError):
        train.run(cfg, data, out, ["0"], "r0", fj)

    mc = mc_dropout.run(d, data, out, samples=4, folds=["fold0", "fold1"], run_name="mc4", folds_path=fj)
    assert (mc / "fold1_val.npz").exists()

    ens = ensemble.combine(runs, out, "cnn_ens2", "e", np.array(meta["sub_to_super"]))
    with np.load(ens / "fold0_val.npz") as z:
        assert "nov_super__mi" in z.files and "nov_super__avg_msp" in z.files

    train_p = evaluate.load_prepared(data, "train")
    folds = fm.load_folds(fj)
    s2s = evaluate.sub_to_super(train_p)
    for r in (d, ens):
        df = evaluate.evaluate_run(r, train_p, folds, s2s, pairs=[("msp", "msp"), ("sub_entropy", "entropy")])
        assert len(df) == 2 and np.isfinite(df[["super_ce", "sub_ce", "super_acc", "sub_acc"]].values).all()

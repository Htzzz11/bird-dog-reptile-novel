"""Fold properties on synthetic labels shaped like the real data, plus checks on the committed file."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from bdrn import folds as fm

SUBS_PER_SUPER = 29


def synthetic_labels(seed=0):
    """87 subclasses (indices shuffled across supers, as in the real mapping), sizes 50/100/51."""
    rng = np.random.default_rng(seed)
    parent = rng.permutation(np.repeat(np.arange(3), SUBS_PER_SUPER))
    sizes = rng.choice([50, 100, 51], size=87)
    sub = rng.permutation(np.repeat(np.arange(87), sizes))
    sup = parent[sub]
    names = [f"{i}.jpg" for i in range(len(sub))]
    return names, sup, sub


@pytest.fixture(scope="module")
def data():
    names, sup, sub = synthetic_labels()
    return names, sup, sub, fm.make_folds(names, sup, sub, seed=fm.SEED)


def label_maps(names, sup, sub):
    return dict(zip(names, sup.tolist())), dict(zip(names, sub.tolist()))


def subs_of(sup, sub, s):
    return set(np.unique(sub[sup == s]).tolist())


def test_structure(data):
    names, sup, sub, obj = data
    assert set(obj) == {"version", "seed", "folds", "full"} and obj["seed"] == fm.SEED
    assert [e["fold"] for e in obj["folds"]] == list(range(6))
    for e in obj["folds"]:
        f = e["fold"]
        assert tuple(e) == fm.FOLD_KEYS
        assert e["held_out_super"] == f % 3
        assert e["known_supers"] == [s for s in range(3) if s != f % 3]
        assert len(e["held_out_subs"]) == 18 and len(e["known_subs"]) == 40
        for s in e["known_supers"]:
            assert len(subs_of(sup, sub, s) & set(e["held_out_subs"])) == 9
            assert len(subs_of(sup, sub, s) & set(e["known_subs"])) == 20
        assert set(e["held_out_subs"]).isdisjoint(e["known_subs"])
        assert set(e["held_out_subs"]).isdisjoint(subs_of(sup, sub, f % 3))
        for key in ("held_out_subs", "known_subs", "train", "val"):
            assert e[key] == sorted(e[key], key=fm.name_key if key in ("train", "val") else None)


def test_train_val_partition(data):
    names, *_, obj = data
    for e in obj["folds"]:
        assert len(e["train"]) == len(set(e["train"])) and len(e["val"]) == len(set(e["val"]))
        assert set(e["train"]).isdisjoint(e["val"])
        assert set(e["train"]) | set(e["val"]) == set(names)


def test_no_novel_in_train(data):
    names, sup, sub, obj = data
    sup_of, sub_of = label_maps(names, sup, sub)
    for e in obj["folds"]:
        held = set(e["held_out_subs"])
        assert all(sup_of[n] != e["held_out_super"] for n in e["train"])
        assert all(sub_of[n] not in held for n in e["train"])
        assert {sub_of[n] for n in e["train"]} == set(e["known_subs"])
        # every held-out image is in val
        novel = {n for n in names if sup_of[n] == e["held_out_super"] or sub_of[n] in held}
        assert novel <= set(e["val"])


def test_stratified_80_20(data):
    names, sup, sub, obj = data
    _, sub_of = label_maps(names, sup, sub)
    size = Counter(sub.tolist())
    for e in obj["folds"]:
        tr = Counter(sub_of[n] for n in e["train"])
        va = Counter(sub_of[n] for n in e["val"])
        for c in e["known_subs"]:
            assert tr[c] == round(0.8 * size[c]) and tr[c] + va[c] == size[c]


def test_coverage_and_pair_disjointness(data):
    names, sup, sub, obj = data
    held = {e["fold"]: set(e["held_out_subs"]) for e in obj["folds"]}
    for s in range(3):
        known_in = [f for f in range(6) if f % 3 != s]
        assert len(known_in) == 4
        assert set().union(*(held[f] for f in known_in)) & subs_of(sup, sub, s) == subs_of(sup, sub, s)
    for f in range(3):
        assert held[f].isdisjoint(held[f + 3])


def test_full(data):
    names, *_, obj = data
    full = obj["full"]
    assert full["train"] == names and full["val"] == []
    assert full["known_supers"] == [0, 1, 2] and full["known_subs"] == list(range(87))


def test_numeric_sort():
    assert fm.sort_names(["10.jpg", "2.jpg", "0.jpg"]) == ["0.jpg", "2.jpg", "10.jpg"]


def test_deterministic_and_seed_dependent():
    names, sup, sub = synthetic_labels()
    a = fm.dumps(fm.make_folds(names, sup, sub, seed=fm.SEED))
    b = fm.dumps(fm.make_folds(names, sup, sub, seed=fm.SEED))
    c = fm.dumps(fm.make_folds(names, sup, sub, seed=fm.SEED + 1))
    assert a == b and a != c


def test_dumps_round_trip(data):
    *_, obj = data
    assert json.loads(fm.dumps(obj)) == obj


def test_many_seeds_keep_properties():
    names, sup, sub = synthetic_labels(seed=1)
    for seed in range(20):
        held = {e["fold"]: set(e["held_out_subs"]) for e in fm.make_folds(names, sup, sub, seed)["folds"]}
        for s in range(3):
            cover = set().union(*(held[f] for f in range(6) if f % 3 != s))
            assert subs_of(sup, sub, s) <= cover
        assert all(held[f].isdisjoint(held[f + 3]) for f in range(3))


def test_cli(tmp_path):
    names, sup, sub = synthetic_labels()
    with open(tmp_path / "train_data.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "superclass_index", "subclass_index", "description"])
        w.writerows([n, a, b, "x, y"] for n, a, b in zip(names, sup, sub))
    out = tmp_path / "splits" / "folds.json"
    fm.main(["--data-dir", str(tmp_path), "--out", str(out)])
    assert fm.load_folds(out) == fm.make_folds(names, sup, sub, seed=fm.SEED)


COMMITTED = Path(__file__).resolve().parents[1] / "splits" / "folds.json"


@pytest.mark.skipif(not COMMITTED.is_file(), reason="splits/folds.json not generated yet")
def test_committed_file():
    """Label-free checks on the committed folds (no access to the raw data needed)."""
    obj = fm.load_folds(COMMITTED)
    assert obj["seed"] == fm.SEED and obj["version"] == fm.VERSION
    everything = obj["full"]["train"]
    assert len(everything) == len(set(everything)) == 6288 and obj["full"]["val"] == []
    held = {}
    for e in obj["folds"]:
        assert tuple(e) == fm.FOLD_KEYS and e["held_out_super"] == e["fold"] % 3
        assert set(e["train"]).isdisjoint(e["val"])
        assert sorted(e["train"] + e["val"], key=fm.name_key) == everything
        assert len(e["held_out_subs"]) == 18 and len(e["known_subs"]) == 40
        held[e["fold"]] = set(e["held_out_subs"])
    assert all(held[f].isdisjoint(held[f + 3]) for f in range(3))
    # each of the 87 subclasses is held out at least once (as a held-out subclass, not superclass)
    assert set().union(*held.values()) == set(range(87))

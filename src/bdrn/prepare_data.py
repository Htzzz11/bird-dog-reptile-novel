"""Pack the raw competition images into two compressed npz files (docs/interface.md, section 2).

    uv run python -m bdrn.prepare_data [--data-dir DIR] [--out-dir DIR]

Writes ``train.npz`` and ``test.npz`` with

- ``images``     uint8 (N, 64, 64, 3), RGB
- ``image``      str (N,), file names (train: ``train_data.csv`` order; test: numeric order)
- ``super``/``sub`` int64 (N,)  (train only)
- ``super_names`` str (4,), ``sub_names`` str (88,), indexed by class index (both files)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

def _default_data_dir() -> Path:
    """``<repo root>/data`` when run from a checkout, else ``./data``."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent / "data"
    return Path("data")


DEFAULT_DATA_DIR = _default_data_dir()
IMAGE_SIZE = 64
N_TRAIN = 6288
N_TEST = 11180


def read_class_names(path: Path) -> np.ndarray:
    """Read an ``index,class`` mapping CSV into a str array where entry i is the name of class i."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    idx = [int(r["index"]) for r in rows]
    assert idx == list(range(len(rows))), f"{path.name}: indices must be 0..{len(rows) - 1} in order"
    return np.array([r["class"] for r in rows], dtype=str)


def load_image(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        assert im.mode == "RGB", f"{path.name}: mode {im.mode}, expected RGB"
        assert im.size == (IMAGE_SIZE, IMAGE_SIZE), f"{path.name}: size {im.size}"
        arr = np.asarray(im, dtype=np.uint8)
    assert arr.shape == (IMAGE_SIZE, IMAGE_SIZE, 3), f"{path.name}: shape {arr.shape}"
    return arr


def load_images(folder: Path, names: list[str]) -> np.ndarray:
    out = np.empty((len(names), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    for i, name in enumerate(names):
        out[i] = load_image(folder / name)
    return out


def numeric_key(name: str) -> int:
    stem, ext = name.rsplit(".", 1)
    assert ext == "jpg" and stem.isdigit(), f"unexpected file name {name!r}"
    return int(stem)


def list_test_images(folder: Path) -> list[str]:
    """Test file names sorted numerically (0.jpg, 1.jpg, ..., 10.jpg), not lexicographically."""
    names = sorted((p.name for p in folder.iterdir() if p.suffix == ".jpg"), key=numeric_key)
    assert [numeric_key(n) for n in names] == list(range(len(names))), (
        "test images must be named 0.jpg .. N-1.jpg with no gaps"
    )
    return names


def read_train_csv(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    names = [r["image"] for r in rows]
    sup = np.array([int(r["superclass_index"]) for r in rows], dtype=np.int64)
    sub = np.array([int(r["subclass_index"]) for r in rows], dtype=np.int64)
    assert len(set(names)) == len(names), "duplicate image names in train_data.csv"
    return names, sup, sub


def prepare(
    data_dir: Path,
    out_dir: Path,
    expect_train: int | None = None,
    expect_test: int | None = None,
) -> tuple[Path, Path]:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    super_names = read_class_names(data_dir / "superclass_mapping.csv")
    sub_names = read_class_names(data_dir / "subclass_mapping.csv")

    # ---- train ----
    names, sup, sub = read_train_csv(data_dir / "train_data.csv")
    train_dir = data_dir / "train_images"
    missing = [n for n in names if not (train_dir / n).is_file()]
    assert not missing, f"{len(missing)} CSV rows have no file, e.g. {missing[:5]}"
    if expect_train is not None:
        assert len(names) == expect_train, f"{len(names)} train rows, expected {expect_train}"
    # Novel indices (last row of each mapping) must not appear in training labels.
    assert sup.min() >= 0 and sup.max() < len(super_names) - 1, "superclass index out of range"
    assert sub.min() >= 0 and sub.max() < len(sub_names) - 1, "subclass index out of range"
    for s in np.unique(sub):
        assert len(np.unique(sup[sub == s])) == 1, f"subclass {s} appears under several superclasses"

    train_images = load_images(train_dir, names)
    n = len(names)
    assert train_images.shape == (n, IMAGE_SIZE, IMAGE_SIZE, 3) and train_images.dtype == np.uint8

    # ---- test ----
    test_names = list_test_images(data_dir / "test_images")
    if expect_test is not None:
        assert len(test_names) == expect_test, f"{len(test_names)} test images, expected {expect_test}"
    test_images = load_images(data_dir / "test_images", test_names)
    assert test_images.shape == (len(test_names), IMAGE_SIZE, IMAGE_SIZE, 3)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path, test_path = out_dir / "train.npz", out_dir / "test.npz"
    np.savez_compressed(
        train_path,
        images=train_images,
        image=np.array(names, dtype=str),
        super=sup,
        sub=sub,
        super_names=super_names,
        sub_names=sub_names,
    )
    np.savez_compressed(
        test_path,
        images=test_images,
        image=np.array(test_names, dtype=str),
        super_names=super_names,
        sub_names=sub_names,
    )
    return train_path, test_path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: <data-dir>/prepared")
    ap.add_argument("--expect-train", type=int, default=N_TRAIN, help="0 disables the count check")
    ap.add_argument("--expect-test", type=int, default=N_TEST, help="0 disables the count check")
    args = ap.parse_args(argv)
    out_dir = args.out_dir or args.data_dir / "prepared"
    paths = prepare(args.data_dir, out_dir, args.expect_train or None, args.expect_test or None)
    for p in paths:
        with np.load(p) as z:
            shapes = ", ".join(f"{k} {z[k].dtype}{z[k].shape}" for k in z.files)
        print(f"{p}  ({p.stat().st_size / 2**20:.1f} MiB): {shapes}")


if __name__ == "__main__":
    main()

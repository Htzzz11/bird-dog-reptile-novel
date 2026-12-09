"""prepare_data round trip on a tiny generated fixture (no real data needed)."""

import csv

import numpy as np
import pytest
from PIL import Image

from bdrn import prepare_data as pdm

N_TRAIN, N_TEST = 5, 12  # 12 test images, so lexicographic order ("10.jpg" < "2.jpg") would differ


def color(i: int) -> tuple[int, int, int]:
    return (20 * i % 256, 255 - 15 * i % 256, 100)


def write_jpg(path, i, mode="RGB", size=(64, 64)):
    Image.new("RGB", size, color(i)).convert(mode).save(path, quality=95)


@pytest.fixture
def raw(tmp_path):
    d = tmp_path / "raw"
    (d / "train_images").mkdir(parents=True)
    (d / "test_images").mkdir()
    with open(d / "superclass_mapping.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "class"])
        w.writerows([[0, "bird"], [1, "dog"], [2, "reptile"], [3, "novel"]])
    sub_names = ["robin", "Scotch terrier, Scottish terrier, Scottie", "gecko", "novel"]
    with open(d / "subclass_mapping.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "class"])
        w.writerows(enumerate(sub_names))
    # train CSV deliberately not in numeric order: the npz must keep CSV order
    order = [3, 0, 4, 1, 2]
    labels = {0: (0, 0), 1: (1, 1), 2: (2, 2), 3: (0, 0), 4: (1, 1)}
    with open(d / "train_data.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "superclass_index", "subclass_index", "description"])
        for i in order:
            w.writerow([f"{i}.jpg", *labels[i], "a photo, with a comma"])
    for i in range(N_TRAIN):
        write_jpg(d / "train_images" / f"{i}.jpg", i)
    for i in range(N_TEST):
        write_jpg(d / "test_images" / f"{i}.jpg", i)
    (d / "test_images" / ".DS_Store").write_text("junk")  # non-jpg files are ignored
    return d, order, labels, sub_names


def assert_color(img, i):
    assert np.abs(img.reshape(-1, 3).mean(0) - np.array(color(i))).max() < 3


def test_round_trip(raw, tmp_path):
    d, order, labels, sub_names = raw
    train_p, test_p = pdm.prepare(d, tmp_path / "out", expect_train=N_TRAIN, expect_test=N_TEST)

    with np.load(train_p) as z:
        assert set(z.files) == {"images", "image", "super", "sub", "super_names", "sub_names"}
        assert z["images"].shape == (N_TRAIN, 64, 64, 3) and z["images"].dtype == np.uint8
        assert z["image"].tolist() == [f"{i}.jpg" for i in order]
        assert z["super"].dtype == np.int64 and z["sub"].dtype == np.int64
        assert z["super"].tolist() == [labels[i][0] for i in order]
        assert z["sub"].tolist() == [labels[i][1] for i in order]
        for row, i in enumerate(order):
            assert_color(z["images"][row], i)
        assert z["super_names"].tolist() == ["bird", "dog", "reptile", "novel"]
        assert z["sub_names"].tolist() == sub_names

    with np.load(test_p) as z:  # loads without allow_pickle: no object arrays
        assert set(z.files) == {"images", "image", "super_names", "sub_names"}
        assert z["images"].shape == (N_TEST, 64, 64, 3) and z["images"].dtype == np.uint8
        assert z["image"].tolist() == [f"{i}.jpg" for i in range(N_TEST)]  # numeric order
        for i in range(N_TEST):
            assert_color(z["images"][i], i)
        assert z["sub_names"].tolist() == sub_names


def test_cli_default_out_dir(raw):
    d, *_ = raw
    pdm.main(["--data-dir", str(d), "--expect-train", "0", "--expect-test", "0"])
    assert (d / "prepared" / "train.npz").is_file() and (d / "prepared" / "test.npz").is_file()


def test_missing_file_fails(raw, tmp_path):
    d, *_ = raw
    (d / "train_images" / "4.jpg").unlink()
    with pytest.raises(AssertionError, match="no file"):
        pdm.prepare(d, tmp_path / "out")


@pytest.mark.parametrize("mode,size", [("L", (64, 64)), ("RGB", (32, 32))])
def test_bad_image_fails(raw, tmp_path, mode, size):
    d, *_ = raw
    write_jpg(d / "test_images" / "7.jpg", 7, mode=mode, size=size)
    with pytest.raises(AssertionError):
        pdm.prepare(d, tmp_path / "out")


def test_count_check(raw, tmp_path):
    d, *_ = raw
    with pytest.raises(AssertionError, match="expected"):
        pdm.prepare(d, tmp_path / "out", expect_test=N_TEST + 1)


def test_test_name_gap_fails(raw, tmp_path):
    d, *_ = raw
    (d / "test_images" / "5.jpg").unlink()
    with pytest.raises(AssertionError, match="gaps"):
        pdm.prepare(d, tmp_path / "out")

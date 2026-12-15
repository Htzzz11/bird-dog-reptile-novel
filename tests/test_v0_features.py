import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bdrn.v0_baseline import features as fe  # noqa: E402


class FakeTokenizer:
    def __call__(self, texts):
        return torch.tensor([[len(t), sum(map(ord, t)) % 97, 1.0] for t in texts], dtype=torch.float32)


class FakeModel:
    """encode_image: mean colour + a constant; encode_text: a fixed function of the string."""

    logit_scale = torch.tensor(np.log(100.0))

    def encode_image(self, x):
        return torch.cat([x.mean(dim=(2, 3)), torch.ones(len(x), 1)], dim=1)

    def encode_text(self, tok):
        return tok + 0.5


def fake_preprocess(im):
    return torch.from_numpy(np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0)


@pytest.fixture
def bundle():
    return FakeModel(), fake_preprocess, FakeTokenizer()


@pytest.fixture
def cache(synthetic, tmp_path, monkeypatch):
    monkeypatch.setenv("BDRN_CACHE", str(tmp_path / "cache"))
    return tmp_path / "cache"


def test_prompts(synthetic):
    p = fe.sub_prompts("description")
    assert len(p) == 87
    sup = ["bird", "dog", "reptile"][synthetic["s2s"][5]]
    assert p[5].startswith(f"nature photograph of a {sup}, specifically a s5,")
    assert fe.super_prompts("photo") == ["a photo of a bird.", "a photo of a dog.", "a photo of a reptile."]


def test_encode_images_normalised_and_batched(synthetic, bundle):
    model, pre, _ = bundle
    imgs = synthetic["images"][:7]
    a = fe.encode_images(imgs, model, pre, "cpu", batch_size=3, progress=False)
    b = fe.encode_images(imgs, model, pre, "cpu", batch_size=100, progress=False)
    assert a.shape == (7, 4) and a.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_build_and_load(synthetic, cache, bundle):
    paths = fe.build_cache("cpu", model_bundle=bundle, progress=False)
    assert all(p.is_file() for p in paths.values())

    names = synthetic["names"]
    pick = names[[5, 0, 9]]
    f = fe.image_features(pick)
    full = fe.image_features(names, kind="train")
    np.testing.assert_array_equal(f, full[[5, 0, 9]])

    sub, sup, scale = fe.text_features("description")
    assert sub.shape == (87, 3) and sup.shape == (3, 3) and scale == pytest.approx(100.0)
    with pytest.raises(KeyError):
        fe.text_features("nope")
    with pytest.raises(KeyError):
        fe.image_features(["missing.jpg"])

    # existing files are kept unless forced
    mtime = paths["train"].stat().st_mtime_ns
    fe.build_cache("cpu", model_bundle=bundle, progress=False)
    assert paths["train"].stat().st_mtime_ns == mtime


def test_wrong_model_refused(synthetic, cache, bundle):
    paths = fe.build_cache("cpu", model_bundle=bundle, progress=False)
    with np.load(paths["text"]) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["model"] = np.array("ViT-B-32")
    np.savez(paths["text"], **arrays)
    with pytest.raises(ValueError, match="quickgelu"):
        fe.text_features()

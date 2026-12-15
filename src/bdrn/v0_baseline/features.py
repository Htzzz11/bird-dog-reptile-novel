"""Frozen CLIP ViT-B/32 features, encoded once and cached for V0 (and reusable by V2/V4).

    uv run python -m bdrn.v0_baseline.features            # writes data/cache/clip_b32_*.npz
    uv run python -m bdrn.v0_baseline.features --force    # re-encode

Files (in ``$BDRN_CACHE``, else ``<repo>/data/cache``, git-ignored):

- ``clip_b32_train.npz`` / ``clip_b32_test.npz``: ``image`` (N,) names in the order of the prepared
  npz, ``feat`` (N, 512) float32, L2-normalised image embeddings.
- ``clip_b32_text.npz``: for every prompt template ``t``, ``sub__t`` (87, 512) and ``super__t``
  (3, 512) L2-normalised text embeddings, plus the prompts themselves (``sub_prompts__t``, ...).

Every file also stores ``model``, ``pretrained``, ``open_clip`` and ``logit_scale``. The OpenAI
weights were trained with QuickGELU, so the model is ``ViT-B-32-quickgelu``; plain ``ViT-B-32`` with
``openai`` weights gives slightly wrong features.

Images are 64x64; the model's own preprocess upsamples them to 224 (bicubic) and normalises.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from bdrn.shared import data as dm

MODEL = "ViT-B-32-quickgelu"
PRETRAINED = "openai"
PREFIX = "clip_b32"

# ``description`` copies the text in train_data.csv that seems to have generated the images.
TEMPLATES = {
    "description": (
        "nature photograph of a {super}, specifically a {sub}, centered composition, photorealistic, 8k, "
        "the animal is fully visible within frame and not cut off"
    ),
    "photo": "a photo of a {sub}, a type of {super}.",
}
SUPER_TEMPLATES = {
    "description": (
        "nature photograph of a {super}, centered composition, photorealistic, 8k, "
        "the animal is fully visible within frame and not cut off"
    ),
    "photo": "a photo of a {super}.",
}


def cache_dir() -> Path:
    env = os.environ.get("BDRN_CACHE")
    return Path(env) if env else dm.repo_root() / "data" / "cache"


def cache_path(kind: str) -> Path:
    """kind: 'train', 'test' or 'text'."""
    return cache_dir() / f"{PREFIX}_{kind}.npz"


def default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(device: str | None = None):
    """(model, preprocess, tokenizer) in eval mode on ``device``."""
    import open_clip

    device = device or default_device()
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED, device=device)
    model.eval()
    return model, preprocess, open_clip.get_tokenizer(MODEL)


# ---------------------------------------------------------------- prompts


def sub_prompts(template: str) -> list[str]:
    """87 prompts, one per known subclass, indexed by official subclass index."""
    super_names, sub_names = dm.class_names()
    s2s = dm.sub_to_super()
    t = TEMPLATES[template]
    return [t.format(super=super_names[s2s[c]], sub=sub_names[c]) for c in range(dm.N_SUB)]


def super_prompts(template: str) -> list[str]:
    super_names, _ = dm.class_names()
    t = SUPER_TEMPLATES[template]
    return [t.format(super=super_names[k]) for k in range(dm.N_SUPER)]


# ---------------------------------------------------------------- encoding


def _normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def encode_images(images: np.ndarray, model, preprocess, device: str, batch_size: int = 256,
                  progress: bool = True) -> np.ndarray:
    """(N, D) float32 L2-normalised embeddings of uint8 images (N, H, W, 3)."""
    import torch
    from PIL import Image
    from tqdm import tqdm

    out = []
    starts = range(0, len(images), batch_size)
    for s in tqdm(starts, desc="images", disable=not progress):
        x = torch.stack([preprocess(Image.fromarray(im)) for im in images[s:s + batch_size]]).to(device)
        with torch.no_grad():
            out.append(model.encode_image(x).float().cpu().numpy())
    d = out[0].shape[1] if out else 0
    return _normalise(np.concatenate(out) if out else np.zeros((0, d)))


def encode_text(texts: list[str], model, tokenizer, device: str, batch_size: int = 256) -> np.ndarray:
    import torch

    out = []
    for s in range(0, len(texts), batch_size):
        tok = tokenizer(texts[s:s + batch_size]).to(device)
        with torch.no_grad():
            out.append(model.encode_text(tok).float().cpu().numpy())
    return _normalise(np.concatenate(out))


def _meta(model) -> dict:
    import open_clip

    scale = getattr(model, "logit_scale", None)
    scale = float(scale.exp().item()) if scale is not None else 100.0
    return dict(model=MODEL, pretrained=PRETRAINED, open_clip=open_clip.__version__, logit_scale=scale)


def build_cache(device: str | None = None, force: bool = False, batch_size: int = 256,
                progress: bool = True, model_bundle=None) -> dict[str, Path]:
    """Encode train/test images and all prompt templates; skip files that exist unless ``force``.
    ``model_bundle`` = (model, preprocess, tokenizer) overrides loading CLIP (used by tests)."""
    device = device or default_device()
    paths = {k: cache_path(k) for k in ("train", "test", "text")}
    todo = [k for k, p in paths.items() if force or not p.is_file()]
    if not todo:
        return paths
    model, preprocess, tokenizer = model_bundle or load_model(device)
    meta = _meta(model)
    cache_dir().mkdir(parents=True, exist_ok=True)

    for kind in ("train", "test"):
        if kind in todo:
            names, images = dm.all_images(kind)
            feat = encode_images(images, model, preprocess, device, batch_size, progress)
            _save(paths[kind], image=names, feat=feat, **meta)
    if "text" in todo:
        arrays = {}
        for t in TEMPLATES:
            sp, kp = sub_prompts(t), super_prompts(t)
            arrays[f"sub__{t}"] = encode_text(sp, model, tokenizer, device)
            arrays[f"super__{t}"] = encode_text(kp, model, tokenizer, device)
            arrays[f"sub_prompts__{t}"] = np.array(sp)
            arrays[f"super_prompts__{t}"] = np.array(kp)
        _save(paths["text"], **arrays, **meta)
    return paths


def _save(path: Path, **arrays) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **{k: np.asarray(v) for k, v in arrays.items()})
    tmp.replace(path)


# ---------------------------------------------------------------- loading


def _check_model(z, path: Path) -> None:
    if str(z["model"]) != MODEL or str(z["pretrained"]) != PRETRAINED:
        raise ValueError(f"{path}: cached with {z['model']}/{z['pretrained']}, expected {MODEL}/{PRETRAINED}; "
                         "rebuild with --force")


def image_features(names, kind: str | None = None) -> np.ndarray:
    """(len(names), D) cached features in the order of ``names``. ``kind`` ('train'/'test') defaults
    to 'test' when every name is a test image, else 'train'."""
    names = np.asarray(names, dtype=str)
    kinds = [kind] if kind else ["train", "test"]
    for k in kinds:
        path = cache_path(k)
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run `uv run python -m bdrn.v0_baseline.features`")
        with np.load(path) as z:
            _check_model(z, path)
            row = {n: i for i, n in enumerate(z["image"].astype(str).tolist())}
            if all(n in row for n in names):
                return z["feat"][np.fromiter((row[n] for n in names), dtype=np.int64, count=len(names))]
    missing = [n for n in names if n not in row][:3]
    raise KeyError(f"images not in the {'/'.join(kinds)} feature cache, e.g. {missing}")


def text_features(template: str = "description") -> tuple[np.ndarray, np.ndarray, float]:
    """(sub (87, D), super (3, D), logit_scale) for a prompt template."""
    path = cache_path("text")
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `uv run python -m bdrn.v0_baseline.features`")
    with np.load(path) as z:
        _check_model(z, path)
        if f"sub__{template}" not in z.files:
            raise KeyError(f"template {template!r} not cached; have {sorted(TEMPLATES)}; rebuild with --force")
        return z[f"sub__{template}"], z[f"super__{template}"], float(z["logit_scale"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default=None, help="cuda / mps / cpu (default: best available)")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--force", action="store_true", help="re-encode even if the cache exists")
    a = ap.parse_args(argv)
    paths = build_cache(a.device, a.force, a.batch_size)
    summary = {}
    for k, p in paths.items():
        with np.load(p) as z:
            summary[k] = {f: list(z[f].shape) for f in z.files if z[f].ndim}
    print(json.dumps({k: str(p) for k, p in paths.items()}, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

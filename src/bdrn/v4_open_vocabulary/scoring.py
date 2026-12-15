"""Zero-shot probabilities and open-vocabulary novelty margins."""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from bdrn.shared.data import FoldInfo, N_SUB, N_SUPER
from bdrn.v4_open_vocabulary.cache import TextBank


def masked_softmax(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if logits.ndim != 2 or logits.shape[1] != len(mask):
        raise ValueError("logits and mask dimensions differ")
    if not np.any(mask):
        raise ValueError("softmax needs at least one known class")
    selected = logits[:, mask].astype(np.float64)
    selected -= selected.max(axis=1, keepdims=True)
    selected = np.exp(selected)
    selected /= selected.sum(axis=1, keepdims=True)
    output = np.zeros_like(logits, dtype=np.float32)
    output[:, mask] = selected.astype(np.float32)
    return output


def logmeanexp(values: np.ndarray, axis: int = 1) -> np.ndarray:
    if values.shape[axis] == 0:
        raise ValueError("logmeanexp received an empty candidate set")
    return logsumexp(values, axis=axis) - np.log(values.shape[axis])


def _conditional_msp(p_sub: np.ndarray, known: np.ndarray, parents: np.ndarray) -> np.ndarray:
    result = np.zeros((len(p_sub), N_SUPER), dtype=np.float32)
    for super_index in range(N_SUPER):
        columns = known & (parents == super_index)
        if not np.any(columns):
            continue
        conditional = p_sub[:, columns]
        conditional /= np.maximum(conditional.sum(axis=1, keepdims=True), 1e-12)
        result[:, super_index] = -conditional.max(axis=1)
    return result


def score_open_vocabulary(
    image_features: np.ndarray,
    bank: TextBank,
    info: FoldInfo,
    sub_to_super: np.ndarray,
    logit_scale: float,
) -> dict[str, np.ndarray]:
    image_features = np.asarray(image_features, dtype=np.float32)
    if image_features.ndim != 2 or image_features.shape[1] != bank.super_features.shape[1]:
        raise ValueError("image and text feature dimensions differ")
    norms = np.linalg.norm(image_features, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("image features must be finite and nonzero")
    image_features = image_features / norms

    super_logits_raw = logit_scale * image_features @ bank.super_features.T
    sub_logits_raw = logit_scale * image_features @ bank.sub_features.T
    novel_super_logits = logit_scale * image_features @ bank.novel_super_features.T
    novel_sub_logits = [logit_scale * image_features @ features.T
                        for features in bank.novel_sub_features]

    p_super = masked_softmax(super_logits_raw, info.super_mask)
    p_sub = masked_softmax(sub_logits_raw, info.sub_mask)
    logit_super = np.zeros((len(image_features), N_SUPER), dtype=np.float32)
    logit_sub = np.zeros((len(image_features), N_SUB), dtype=np.float32)
    logit_super[:, info.super_mask] = super_logits_raw[:, info.super_mask]
    logit_sub[:, info.sub_mask] = sub_logits_raw[:, info.sub_mask]

    known_super = super_logits_raw[:, info.super_mask]
    super_max = novel_super_logits.max(axis=1) - known_super.max(axis=1)
    super_lme = logmeanexp(novel_super_logits) - logmeanexp(known_super)
    sub_max = np.zeros((len(image_features), N_SUPER), dtype=np.float32)
    sub_lme = np.zeros((len(image_features), N_SUPER), dtype=np.float32)
    for super_index in info.known_supers:
        columns = info.sub_mask & (sub_to_super == super_index)
        known_logits = sub_logits_raw[:, columns]
        sub_max[:, super_index] = novel_sub_logits[super_index].max(axis=1) - known_logits.max(axis=1)
        sub_lme[:, super_index] = (
            logmeanexp(novel_sub_logits[super_index]) - logmeanexp(known_logits)
        )

    return {
        "p_super": p_super,
        "p_sub": p_sub,
        "logit_super": logit_super,
        "logit_sub": logit_sub,
        "nov_super__prompt_max_margin": super_max.astype(np.float32),
        "nov_super__prompt_lme_margin": super_lme.astype(np.float32),
        "nov_super__zeroshot_msp": (-p_super.max(axis=1)).astype(np.float32),
        "nov_sub__prompt_max_margin": sub_max,
        "nov_sub__prompt_lme_margin": sub_lme,
        "nov_sub__zeroshot_msp": _conditional_msp(p_sub, info.sub_mask, sub_to_super),
    }

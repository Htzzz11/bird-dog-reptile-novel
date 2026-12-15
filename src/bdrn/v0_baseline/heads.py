"""Output arrays shared by the V0 heads: from subclass logits (and optional similarity matrices) to
``p_super``, ``p_sub``, logits and novelty scores in the shape ``bdrn.shared.outputs`` expects.

- ``p_sub`` = softmax of the logits over the fold's known subclasses (0 elsewhere).
- ``p_super[:, k]`` = sum of ``p_sub`` over the known subclasses of k; ``logit_super[:, k]`` =
  logsumexp of their logits, so ``softmax(logit_super) == p_super`` and temperature scaling stays
  consistent.

Novelty scores (raw, higher = more novel), superclass level / subclass level within each known k:

- ``msp``: minus the max of p_super / of p(c | k);
- ``entropy``: entropy of p_super / of p(c | k);
- ``energy``: minus logsumexp of the logits over all known subclasses / over those of k;
- for every similarity matrix ``name`` (N, 87), e.g. cosine to prompts: minus its max over all
  known subclasses / over those of k.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp, softmax

from bdrn.shared import data as dm

BASE_SCORES = ("msp", "entropy", "energy")


def _entropy(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(1)


def build_arrays(logit_sub: np.ndarray, info: dm.FoldInfo, s2s: np.ndarray,
                 sims: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """logit_sub: (N, 87), only the fold's known columns are used. sims: {name: (N, 87)}."""
    sims = sims or {}
    n = len(logit_sub)
    known = info.sub_mask
    lg = np.zeros((n, dm.N_SUB))
    lg[:, known] = np.asarray(logit_sub, dtype=np.float64)[:, known]
    p_sub = np.zeros((n, dm.N_SUB))
    p_sub[:, known] = softmax(lg[:, known], axis=1)

    names = list(BASE_SCORES) + list(sims)
    p_super = np.zeros((n, dm.N_SUPER))
    logit_super = np.zeros((n, dm.N_SUPER))
    nov_sub = {s: np.zeros((n, dm.N_SUPER)) for s in names}
    for k in info.known_supers:
        cols = np.flatnonzero(known & (s2s == k))
        p_super[:, k] = p_sub[:, cols].sum(1)
        logit_super[:, k] = logsumexp(lg[:, cols], axis=1)
        cond = softmax(lg[:, cols], axis=1)
        nov_sub["msp"][:, k] = -cond.max(1)
        nov_sub["entropy"][:, k] = _entropy(cond)
        nov_sub["energy"][:, k] = -logit_super[:, k]
        for s, m in sims.items():
            nov_sub[s][:, k] = -m[:, cols].max(1)

    out = dict(p_super=p_super, p_sub=p_sub, logit_super=logit_super, logit_sub=lg)
    sup_known = p_super[:, info.super_mask]
    out["nov_super__msp"] = -sup_known.max(1)
    out["nov_super__entropy"] = _entropy(sup_known)
    out["nov_super__energy"] = -logsumexp(lg[:, known], axis=1)
    for s, m in sims.items():
        out[f"nov_super__{s}"] = -m[:, known].max(1)
    out.update({f"nov_sub__{s}": v for s, v in nov_sub.items()})
    return out

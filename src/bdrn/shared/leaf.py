"""Leaf probability model (proposal eq. 1-2) and top-down decoding.

Leaf layout (docs/interface.md, section 1): 0-86 known subclass, 87+k novel subclass of
superclass k (k = 0 bird, 1 dog, 2 reptile), 90 novel superclass.

    p(nu_0 | x) = g0
    p(nu_k | x) = (1 - g0) * p(k|x) * gk
    p(c    | x) = (1 - g0) * p(k|x) * (1 - gk) * p(c|k,x),   c in S_k,
    p(c|k,x)    = p_sub[c] / sum_{c' in S_k} p_sub[c']

p_super and p_sub are the closed-set outputs of a model (zero columns for classes the fold did not
train on). g0 = calibrated p(novel superclass | x), gk = calibrated p(novel subclass | x, k).

If a superclass k has p(k|x) > 0 but no subclass mass at all (a model whose two heads disagree),
the mass (1-g0) p(k|x) (1-gk) has no known leaf to go to; it is sent to nu_k so rows still sum to 1.

    P = compose(p_super, p_sub, g0, gk, s2s)
    q_super, q_sub = marginals(P, s2s)    # (N, 4), (N, 88): the official outputs
    sup_hat, sub_hat = decode(P, s2s)
"""

from __future__ import annotations

import numpy as np

from bdrn.shared.data import N_LEAF, N_SUB, N_SUPER, NOVEL_SUB, NOVEL_SUPER, NOVEL_SUPER_LEAF

ROW_TOL = 1e-4


def _check_rows(name: str, p: np.ndarray, width: int) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != width:
        raise ValueError(f"{name}: expected shape (N, {width}), got {p.shape}")
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError(f"{name}: must be finite and non-negative")
    s = p.sum(1)
    if np.abs(s - 1).max() > ROW_TOL:
        raise ValueError(f"{name}: rows must sum to 1 (worst row sums to {s[np.argmax(np.abs(s - 1))]:.6f})")
    return p / s[:, None]


def _check_s2s(s2s: np.ndarray) -> np.ndarray:
    s2s = np.asarray(s2s, dtype=np.int64)
    if s2s.shape != (N_SUB,) or s2s.min() < 0 or s2s.max() >= N_SUPER:
        raise ValueError(f"sub_to_super must be (87,) with values in 0..2, got shape {s2s.shape}")
    return s2s


def block_sums(p_sub: np.ndarray, s2s: np.ndarray) -> np.ndarray:
    """(N, 87) -> (N, 3): sum of subclass probabilities under each superclass."""
    p_sub = np.asarray(p_sub, dtype=np.float64)
    onehot = np.eye(N_SUPER)[_check_s2s(s2s)]  # (87, 3)
    return p_sub @ onehot


def compose(p_super, p_sub, g0, gk, s2s) -> np.ndarray:
    """Return P (N, 91), float64, rows summing to 1.

    p_super (N, 3), p_sub (N, 87): closed-set probabilities, rows summing to 1.
    g0 (N,): p(novel superclass | x).  gk (N, 3): p(novel subclass | x, k).  s2s (87,): parent map.
    """
    s2s = _check_s2s(s2s)
    p_super = _check_rows("p_super", p_super, N_SUPER)
    p_sub = _check_rows("p_sub", p_sub, N_SUB)
    n = len(p_super)
    g0 = np.clip(np.asarray(g0, dtype=np.float64).reshape(-1), 0.0, 1.0)
    gk = np.clip(np.asarray(gk, dtype=np.float64), 0.0, 1.0)
    if len(p_sub) != n or g0.shape != (n,) or gk.shape != (n, N_SUPER):
        raise ValueError(f"inconsistent shapes: p_super {p_super.shape}, p_sub {p_sub.shape}, "
                         f"g0 {g0.shape}, gk {gk.shape}")

    known_mass = (1.0 - g0)[:, None] * p_super  # (N, 3): (1-g0) p(k|x)
    blocks = block_sums(p_sub, s2s)  # (N, 3)
    empty = blocks <= 0.0  # superclass with no subclass mass: route all of it to nu_k
    gk_eff = np.where(empty, 1.0, gk)
    cond = p_sub / np.where(empty, 1.0, blocks)[:, s2s]  # p(c|k,x), 0 inside empty blocks

    P = np.empty((n, N_LEAF), dtype=np.float64)
    P[:, :N_SUB] = (known_mass * (1.0 - gk_eff))[:, s2s] * cond
    P[:, N_SUB : N_SUB + N_SUPER] = known_mass * gk_eff
    P[:, NOVEL_SUPER_LEAF] = g0
    return P


def marginals(P, s2s) -> tuple[np.ndarray, np.ndarray]:
    """Official outputs from leaves: q_super (N, 4) over {bird, dog, reptile, novel},
    q_sub (N, 88) over {87 known subclasses, novel}."""
    P = np.asarray(P, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != N_LEAF:
        raise ValueError(f"P: expected shape (N, {N_LEAF}), got {P.shape}")
    q_super = np.empty((len(P), N_SUPER + 1))
    q_super[:, :N_SUPER] = block_sums(P[:, :N_SUB], s2s) + P[:, N_SUB : N_SUB + N_SUPER]
    q_super[:, NOVEL_SUPER] = P[:, NOVEL_SUPER_LEAF]
    q_sub = np.empty((len(P), N_SUB + 1))
    q_sub[:, :N_SUB] = P[:, :N_SUB]
    q_sub[:, NOVEL_SUB] = P[:, N_SUB:].sum(1)
    return q_super, q_sub


def decode(P, s2s) -> tuple[np.ndarray, np.ndarray]:
    """Top-down hard labels: superclass = argmax q_super; if novel, subclass = 87; otherwise the best
    leaf among the subclasses of that superclass and its novel-subclass leaf (which maps to 87).
    The subclass therefore always agrees with the superclass."""
    s2s = _check_s2s(s2s)
    P = np.asarray(P, dtype=np.float64)
    q_super, _ = marginals(P, s2s)
    sup_hat = q_super.argmax(1)

    # Score every leaf under its own superclass; mask leaves outside the chosen superclass.
    leaf_super = np.concatenate([s2s, np.arange(N_SUPER), [NOVEL_SUPER]])  # (91,)
    inside = leaf_super[None, :] == sup_hat[:, None]
    best = np.where(inside, P, -np.inf).argmax(1)
    sub_hat = np.where(best < N_SUB, best, NOVEL_SUB)
    sub_hat[sup_hat == NOVEL_SUPER] = NOVEL_SUB
    return sup_hat.astype(np.int64), sub_hat.astype(np.int64)


__all__ = ["block_sums", "compose", "marginals", "decode"]

import numpy as np
import pytest

from bdrn.shared.leaf import block_sums, compose, decode, marginals

# Interleaved parents, like the real mapping (subclass index does not encode its superclass).
S2S = np.arange(87) % 3


def rand_rows(rng, n, k, zero_cols=()):
    p = rng.random((n, k))
    p[:, list(zero_cols)] = 0
    return p / p.sum(1, keepdims=True)


def random_inputs(rng, n=50, held_super=None, held_subs=()):
    zero_sup = [] if held_super is None else [held_super]
    zero_sub = list(held_subs) + ([] if held_super is None else np.flatnonzero(S2S == held_super).tolist())
    return (
        rand_rows(rng, n, 3, zero_sup),
        rand_rows(rng, n, 87, zero_sub),
        rng.random(n),
        rng.random((n, 3)),
    )


def test_rows_sum_to_one_and_nonnegative():
    rng = np.random.default_rng(0)
    P = compose(*random_inputs(rng), S2S)
    assert P.shape == (50, 91)
    assert (P >= 0).all()
    np.testing.assert_allclose(P.sum(1), 1, atol=1e-12)


def test_marginals_match_equations():
    rng = np.random.default_rng(1)
    ps, pc, g0, gk = random_inputs(rng)
    q_super, q_sub = marginals(compose(ps, pc, g0, gk, S2S), S2S)
    np.testing.assert_allclose(q_super[:, :3], (1 - g0)[:, None] * ps, atol=1e-12)
    np.testing.assert_allclose(q_super[:, 3], g0, atol=1e-12)
    np.testing.assert_allclose(q_sub[:, 87], g0 + ((1 - g0)[:, None] * ps * gk).sum(1), atol=1e-12)
    np.testing.assert_allclose(q_super.sum(1), 1, atol=1e-12)
    np.testing.assert_allclose(q_sub.sum(1), 1, atol=1e-12)


def test_hand_computed_example():
    ps = np.array([[0.5, 0.5, 0.0]])
    pc = np.zeros((1, 87))
    pc[0, 0], pc[0, 3] = 0.3, 0.1  # superclass 0
    pc[0, 1] = 0.6  # superclass 1
    P = compose(ps, pc, np.array([0.2]), np.array([[0.5, 0.25, 0.9]]), S2S)[0]
    assert P[90] == pytest.approx(0.2)
    assert P[87] == pytest.approx(0.8 * 0.5 * 0.5)
    assert P[88] == pytest.approx(0.8 * 0.5 * 0.25)
    assert P[89] == pytest.approx(0.0)
    assert P[0] == pytest.approx(0.8 * 0.5 * 0.5 * 0.75)
    assert P[3] == pytest.approx(0.8 * 0.5 * 0.5 * 0.25)
    assert P[1] == pytest.approx(0.8 * 0.5 * 0.75)


def test_untrained_classes_stay_zero():
    rng = np.random.default_rng(2)
    held = [0, 3, 6, 1]  # subclasses 0,3,6 of super 0 and 1 of super 1
    ps, pc, g0, gk = random_inputs(rng, held_super=2, held_subs=held)
    P = compose(ps, pc, g0, gk, S2S)
    assert np.all(P[:, held] == 0)
    assert np.all(P[:, np.flatnonzero(S2S == 2)] == 0)
    assert np.all(P[:, 89] == 0)  # novel sub of an untrained superclass


def test_empty_block_routes_to_novel_sub():
    ps = np.array([[0.4, 0.6, 0.0]])
    pc = np.zeros((1, 87))
    pc[0, 1] = 1.0  # all subclass mass under superclass 1; superclass 0 has none
    P = compose(ps, pc, np.array([0.0]), np.zeros((1, 3)), S2S)[0]
    assert P[87] == pytest.approx(0.4)
    assert P[1] == pytest.approx(0.6)
    assert P.sum() == pytest.approx(1.0)


def test_decode_is_consistent():
    rng = np.random.default_rng(3)
    P = compose(*random_inputs(rng, n=500), S2S)
    sup_hat, sub_hat = decode(P, S2S)
    q_super, _ = marginals(P, S2S)
    np.testing.assert_array_equal(sup_hat, q_super.argmax(1))
    known = sub_hat < 87
    np.testing.assert_array_equal(S2S[sub_hat[known]], sup_hat[known])
    assert np.all(sub_hat[sup_hat == 3] == 87)


def test_decode_examples():
    P = np.zeros((3, 91))
    P[0, [0, 3, 87, 1]] = [0.3, 0.2, 0.1, 0.4]  # super 0 wins (0.6); best leaf in it: sub 0
    P[1, [0, 87, 1]] = [0.2, 0.35, 0.45]  # super 0 wins (0.55); its novel leaf beats sub 0 -> 87
    P[2, [90, 1, 4]] = [0.4, 0.3, 0.3]  # super 1 wins (0.6) over novel (0.4) -> sub 1 or 4
    sup_hat, sub_hat = decode(P, S2S)
    np.testing.assert_array_equal(sup_hat, [0, 0, 1])
    np.testing.assert_array_equal(sub_hat, [0, 87, 1])


def test_block_sums():
    pc = np.zeros((1, 87))
    pc[0, [0, 1, 2, 3]] = 0.25
    np.testing.assert_allclose(block_sums(pc, S2S), [[0.5, 0.25, 0.25]])


@pytest.mark.parametrize(
    "bad",
    [
        dict(ps=np.array([[0.5, 0.4, 0.0]])),  # row does not sum to 1
        dict(ps=np.array([[1.2, -0.2, 0.0]])),  # negative
        dict(ps=np.ones((1, 4)) / 4),  # wrong width
        dict(gk=np.zeros((1, 2))),  # wrong gk shape
    ],
)
def test_rejects_bad_inputs(bad):
    pc = np.full((1, 87), 1 / 87)
    args = dict(ps=np.array([[0.5, 0.5, 0.0]]), pc=pc, g0=np.zeros(1), gk=np.zeros((1, 3)))
    args.update(bad)
    with pytest.raises(ValueError):
        compose(args["ps"], args["pc"], args["g0"], args["gk"], S2S)

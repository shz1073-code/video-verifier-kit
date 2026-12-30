"""Generalized Inclusion-PG contracts, including direct ordered-tuple integration."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

import video_verifier_kit as kit

P = np.array([.42, .22, .14, .10, .07, .05])
R = np.array([.25, .5, .75, 1., .25, 0.])
S = np.eye(6) - P
K = S @ S.T


@pytest.mark.parametrize('tau', [.7, 1., 1.25, 1.5, 2., 3.])
@pytest.mark.parametrize('shift', [-1., 0., .37, 1.25])
def test_ordered_tuples_and_detached_weights(tau: float, shift: float) -> None:
    pi = kit.tilted_proposal(P, tau)
    feat = S @ np.random.default_rng(77).normal(size=(6, 9))
    gram = feat @ feat.T
    audit = kit.exhaustive_generalized_inclusion_audit(
        P, R, gram, 4, proposal_probs=pi, shift=shift,
    )
    assert audit['num_tuples'] == 1296
    assert audit['bias_norm'] < 1e-14
    assert audit['analytical_vs_enum_error'] < 1e-12
    assert audit['same_group_mean_bias_norm'] > 1e-3
    actions = np.array(list(itertools.product(range(6), repeat=4)))
    mass = pi[actions].prod(1)
    for mode in ('equal', 'first'):
        w = kit.tilted_inclusion_pg_weights(
            P, R[actions], actions, proposal_probs=pi, shift=shift, distribute=mode,
        )
        grad = np.einsum('ij,ijk->ik', w, feat[actions])
        err = grad - (P * R) @ feat
        assert np.linalg.norm(mass @ err) < 1e-14
        assert abs(mass @ (err ** 2).sum(1) - audit['analytical_mse']) < 1e-12


def test_oracle_quadratic_and_offset_equivariance() -> None:
    pi = np.array([.05, .2, .05, .55, .13, .02])
    gram = S @ np.diag([1, 2, 3, 4, 5, 10]) @ S.T
    for r in (R, np.eye(6)[4], R - .9):
        logit = kit.optimal_inclusion_shift(P, r, 8, proposal_probs=pi)
        oracle = kit.optimal_inclusion_shift(P, r, 8, proposal_probs=pi, gram=gram)
        explicit = kit.optimal_inclusion_shift(P, r, 8, proposal_probs=pi, gram=K)
        assert logit == pytest.approx(explicit)
        assert kit.optimal_inclusion_shift(
            P, r + 10, 8, proposal_probs=pi, gram=gram,
        ) == pytest.approx(oracle + 10)
        q = kit.single_inclusion_prob(pi, 8)
        ratio = kit.pairwise_inclusion_prob(pi, 8) / np.outer(q, q) - 1
        matrix = np.outer(P, P) * ratio * gram
        assert oracle == pytest.approx((matrix @ r).sum() / matrix.sum())
        risks = [kit.exact_generalized_inclusion_mse(
            P, r, gram, 8, proposal_probs=pi, shift=b,
        ) for b in (oracle, logit, 0., P @ r)]
        assert risks[0] < min(risks[1:])
        assert risks[1] - risks[0] == pytest.approx(matrix.sum() * (logit - oracle) ** 2)


def test_batched_dispatch_and_legacy_compatibility() -> None:
    p = np.stack([P, P[::-1]])
    pi = kit.tilted_proposal(p, 1.5)
    a = np.array([[1, 1, 2, 5], [3, 3, 3, 0]])
    r = np.stack([R, R - .75])
    obs = np.take_along_axis(r, a, axis=1)
    b = kit.optimal_inclusion_shift(p, r, 4, proposal_probs=pi)
    gram = np.stack([K, K[::-1, ::-1]])
    risk = kit.exact_generalized_inclusion_mse(p, r, gram, 4, proposal_probs=pi, shift=b)
    for i in range(2):
        assert risk[i] == pytest.approx(kit.exact_generalized_inclusion_mse(
            p[i], r[i], gram[i], 4, proposal_probs=pi[i], shift=b[i],
        ))
        assert kit.exact_generalized_inclusion_mse(p[i], r[i], gram[i], 4) == pytest.approx(
            kit.exact_inclusion_pg_mse(p[i], r[i], gram[i], 4),
        )
    for mode in ('equal', 'first'):
        weights = kit.shifted_inclusion_pg_weights(
            p, obs, a, proposal_probs=pi, shift=b, distribution=mode,
        )
        adv = kit.compute_advantages(
            'shifted_inclusion_pg', obs, probs=p, actions=a, shift=b[:, None],
            distribution=mode, proposal_probs=pi,
        )
        np.testing.assert_allclose(adv, 4 * weights)
        np.testing.assert_allclose(
            kit.shifted_inclusion_pg_weights(p, obs, a, distribution=mode),
            kit.inclusion_pg_weights(p, obs, a, distribution=mode),
        )


def test_sparse_and_graded_boundaries() -> None:
    for r in (np.eye(6)[1], R + 2):
        b = kit.optimal_inclusion_shift(P, r, 4)
        mse = kit.exact_generalized_inclusion_mse(P, r, K, 4, shift=b)
        vanilla = kit.exact_inclusion_pg_mse(P, r, K, 4)
        assert mse < vanilla
        if r.min() > 0:
            rloo = kit.stochastic_reward_boundary_audit(P, r, np.zeros(6), K, 4)
            assert mse < rloo['rloo_total_mse'] < vanilla
    assert kit.optimal_inclusion_shift(P, R, 4, gram=np.zeros_like(K)) == 0
    assert kit.optimal_inclusion_shift(np.ones(1), np.ones(1), 4) == 0
    assert kit.exact_generalized_inclusion_mse(P, R, K, 1) == pytest.approx(
        P @ (R ** 2 * np.diag(K)) - (P * R) @ K @ (P * R),
    )


def test_tail_stability_and_temperature_tradeoff() -> None:
    p = np.array([1 - 2e-12, 1e-12, 1e-12])
    pi = kit.tilted_proposal(p, 2)
    assert pi[1] / pi[0] == pytest.approx(np.sqrt(p[1] / p[0]), rel=1e-13)
    w = kit.tilted_inclusion_pg_weights(p, np.ones(2), np.array([1, 1]), proposal_probs=pi)
    assert w.sum() == pytest.approx(p[1] / (2 * pi[1] - pi[1] ** 2), rel=1e-13)
    cold = kit.tilted_proposal(p, .5)
    w = kit.tilted_inclusion_pg_weights(p, np.ones(2), np.array([1, 1]), proposal_probs=cold)
    assert w.sum() > 1e11
    for label in (0, 5):
        r = np.eye(6)[label]
        hot = kit.exact_generalized_inclusion_mse(
            P, r, K, 8, proposal_probs=kit.tilted_proposal(P, 3),
        )
        assert (hot > kit.exact_inclusion_pg_mse(P, r, K, 8)) == (label == 0)
    uniform = np.ones(6) / 6
    np.testing.assert_allclose(kit.tilted_proposal(uniform, 3), uniform)


@pytest.mark.parametrize('tau', [0, -1, np.nan, np.inf, 1e-8])
def test_bad_temperature(tau: float) -> None:
    with pytest.raises(ValueError):
        kit.tilted_proposal(P, tau)


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError, match='support'):
        kit.optimal_inclusion_shift(P, R, 4, proposal_probs=np.eye(6)[0])
    with pytest.raises(ValueError):
        kit.exact_generalized_inclusion_mse(P, R, K, 4, shift=np.nan)
    with pytest.raises(ValueError):
        kit.exhaustive_generalized_inclusion_audit(P, R, np.eye(6), 4)
    with pytest.raises(ValueError):
        kit.exhaustive_generalized_inclusion_audit(P, R, K, 6)
    with pytest.raises(ValueError):
        kit.compute_advantages('shifted_inclusion_pg', R)
    for a in ([0, 6], [1., 2.], [0, -1]):
        with pytest.raises(ValueError):
            kit.shifted_inclusion_pg_weights(P, R[:2], np.array(a))
    with pytest.raises(ValueError):
        kit.shifted_inclusion_pg_weights(P, R[:2], np.array([0, 1]), shift=R[:2])


def test_logit_shift_can_hurt_with_a_single_trainable_logit() -> None:
    gram = np.outer(S[:, 1], S[:, 1])
    reward = np.eye(6)[0]
    b = kit.optimal_inclusion_shift(P, reward, 4)
    theta = kit.optimal_inclusion_shift(P, reward, 4, gram=gram)
    assert b > 2 * theta > 0
    zero = kit.exact_inclusion_pg_mse(P, reward, gram, 4)
    assert kit.exact_generalized_inclusion_mse(P, reward, gram, 4, shift=b) > zero
    assert kit.exact_generalized_inclusion_mse(P, reward, gram, 4, shift=theta) < zero


def test_adaptive_bias_matches_conditional_mean_formula() -> None:
    pi = kit.tilted_proposal(P, 1.5)
    q = kit.single_inclusion_prob(pi, 4)
    correction = pi * (1 - pi) ** 3 * (R - pi @ R) / q
    expected = np.linalg.norm((P * correction) @ S)
    audit = kit.exhaustive_generalized_inclusion_audit(P, R, K, 4, proposal_probs=pi)
    assert expected > 0
    assert audit['same_group_mean_bias_norm'] == pytest.approx(expected, abs=1e-14)


def test_peak_roundoff_and_subnormal_proposal() -> None:
    p = np.array([.5, .5])
    gram = np.array([[.5, -.5], [-.5, .5]])
    for g in (1, 2, 4):
        risk = kit.exact_generalized_inclusion_mse(
            p, [1, 0], gram, g, proposal_probs=np.array([1., 1e-20]),
        )
        assert risk == pytest.approx(.125 * 1e-20 ** g, rel=1e-12, abs=0)
    with pytest.raises(FloatingPointError):
        kit.exact_generalized_inclusion_mse(p, [0, 1], gram, 2, proposal_probs=[1., 1e-320])

"""Pure NumPy checks for exact PL and ranked threshold estimators."""
from __future__ import annotations

import itertools
import json
import math
from time import perf_counter

import numpy as np
import pytest

import video_verifier_kit as v
from video_verifier_kit.cli import main

P = np.array([.48, .22, .13, .09, .05, .03])
REWARDS = (np.eye(6)[3], np.array([.25, .75, .5, 1., .75, 0.]))


@pytest.mark.parametrize('g', [1, 2, 3, 4, 5])
@pytest.mark.parametrize('tau', [1., 1.5])
def test_ordered_reference(g: int, tau: float) -> None:
    pi = v.tilted_proposal(P, tau)
    a = np.array(list(itertools.permutations(range(6), g)))
    assert len(a) == math.perm(6, g)
    prob = np.ones(len(a))
    rows = np.arange(len(a))
    remain = np.broadcast_to(pi, (len(a), 6)).copy()
    for col in a.T:
        prob *= remain[rows, col] / remain.sum(1)
        remain[rows, col] = 0
    ind = (remain == 0).astype(float)
    q, pair = v.wor_inclusion_probs(pi, g)
    np.testing.assert_allclose(prob @ ind, q, atol=1e-14, rtol=0.)
    np.testing.assert_allclose(ind.T @ (prob[:, None] * ind), pair, atol=1e-14, rtol=0.)
    scores = (np.eye(6) - P) @ np.random.default_rng(31).normal(size=(6, 9))
    gram = scores @ scores.T
    for r in REWARDS:
        opt = v.optimal_wor_shift(P, r, g, gram=gram, proposal_probs=pi)
        logit = v.optimal_wor_shift(P, r, g, proposal_probs=pi)
        best = v.exact_wor_ht_mse(P, r, gram, g, proposal_probs=pi, shift=opt)
        for b in (0., -.4, logit, opt):
            w = v.wor_ht_pg_weights(P, r[a], a, shift=b, proposal_probs=pi)
            e = (w[..., None] * scores[a]).sum(1) - (P * r) @ scores
            assert np.linalg.norm(prob @ e) < 1e-14
            risk = v.exact_wor_ht_mse(P, r, gram, g, proposal_probs=pi, shift=b)
            assert abs(prob @ (e ** 2).sum(1) - risk) < 1e-12
            assert best <= risk + 1e-14


def test_census_and_extreme_policies() -> None:
    p = np.stack([P, P[::-1]])
    r = np.stack(REWARDS)
    score = np.eye(6) - p[:, None, :]
    gram = score @ score.transpose(0, 2, 1)
    pi = v.tilted_proposal(p, 1.5)
    q, pair = v.wor_inclusion_probs(pi, 6)
    assert (pair == 1).all() and (q == 1).all()
    assert (v.optimal_wor_shift(p, r, 6) == 0).all()
    b = np.array([.25, -.5])
    assert (v.exact_wor_ht_mse(p, r, gram, 6, proposal_probs=pi, shift=b) == 0).all()
    a, t = v.gumbel_topk_sample(pi, 6, np.random.default_rng(5))
    assert np.isneginf(t).all()
    sampled = np.take_along_axis(r, a, axis=-1)
    for w in (v.wor_ht_pg_weights(p, sampled, a, proposal_probs=pi, shift=b),
              v.gumbel_topk_rb_weights(p, sampled, a, t, proposal_probs=pi)):
        err = np.take_along_axis(w, a.argsort(1), axis=-1) - p * r
        np.testing.assert_allclose(err @ np.eye(6) - err.sum(1, keepdims=True) * p, 0, atol=1e-15)
    q, joint = v.wor_inclusion_probs(np.array([1., 1e-24, 2e-24]), 2)
    np.testing.assert_allclose(q, [1., 1 / 3, 2 / 3])
    assert joint[1, 2] == pytest.approx(4e-48, rel=1e-12, abs=0.)
    q, pair = v.wor_inclusion_probs(np.full(12, 1 / 12), 7)
    np.testing.assert_allclose(q, 7 / 12)
    np.testing.assert_allclose(pair[0, 1], 7 * 6 / (12 * 11))


def test_conditional_truncation_against_full_vector() -> None:
    n = 100000
    g = 4
    keys = np.log(P) + np.random.default_rng(92).gumbel(size=(n, 6))
    order = np.argsort(-keys, axis=1)
    a, t = v.gumbel_topk_sample(np.broadcast_to(P, keys.shape), g, np.random.default_rng(92))
    np.testing.assert_array_equal(a, order[:, :g])
    ordered = np.take_along_axis(keys, order, axis=1)
    np.testing.assert_allclose(t, ordered[:, g], atol=1e-14)
    mass = P[order[:, g:]].sum(1)
    cutoff = np.exp(-ordered[:, g - 1])
    # Exponential memorylessness is exact upper truncation in Gumbel coordinates.
    draw = np.random.default_rng(11).exponential(size=n)
    truncated = -np.log(cutoff + draw / mass)
    assert np.all(truncated < ordered[:, g - 1])
    residual = mass * (np.exp(-t) - cutoff)
    for subset in (np.ones(n, dtype=bool), a[:, 0] == 0, a[:, 0] != 0):
        assert abs(residual[subset].mean() - 1) < .015
        for x in (-3., -2., -1., 0.):
            assert abs((t[subset] < x).mean() - (truncated[subset] < x).mean()) < .01


@pytest.mark.parametrize('tau', [1., 1.5])
def test_threshold_and_loo_unbiased(tau: float) -> None:
    n = 100000
    pi = v.tilted_proposal(P, tau)
    a, t = v.gumbel_topk_sample(np.broadcast_to(pi, (n, 6)), 4, np.random.default_rng(42))
    for r in REWARDS:
        for b in (0., .25, 'loo_optimal'):
            w = v.gumbel_topk_rb_weights(P, r[a], a, t, proposal_probs=pi, baseline=b)
            err = np.zeros((n, 6))
            err[np.arange(n)[:, None], a] = w
            err -= P * r
            err -= err.sum(1, keepdims=True) * P
            assert np.all(abs(err.mean(0)) < 3 * err.std(0, ddof=1) / np.sqrt(n))


def test_peer_correction_exact_expectation() -> None:
    # Uniform PL, G=2. Integrate the threshold analytically using E[1/q]=K/G.
    p = np.full(4, .25)
    r = np.array([0., 1., 1., 0.])
    a = np.array(list(itertools.permutations(range(4), 2)))
    kappa = np.log(.25 / np.log(2))
    w = v.gumbel_topk_rb_weights(p, r[a], a, kappa)
    naive = .5 * (r[a] - r[a[:, ::-1]])
    scores = (np.eye(4) - p)[a]
    target = p * (r - r.mean())
    np.testing.assert_allclose((w[..., None] * scores).sum(1).mean(0), target)
    np.testing.assert_allclose((naive[..., None] * scores).sum(1).mean(0), target * 4 / 3)


def test_large_vocab_selected_entries_only() -> None:
    p = np.full(50000, 1 / 50000)
    a, t = v.gumbel_topk_sample(p, 16, np.random.default_rng(28))
    assert len(set(a)) == 16
    selected = np.full_like(p, np.nan)
    selected[a] = p[a]
    start = perf_counter()
    for _ in range(100):
        w = v.gumbel_topk_rb_weights(selected, a % 2, a, t)
    print('ms per weight call', (perf_counter() - start) * 10)
    assert np.isfinite(w).all()
    with pytest.raises(ValueError, match='12'):
        v.wor_inclusion_probs(p, 4)


def test_validation_and_singleton() -> None:
    for g in (0, 7, True):
        with pytest.raises(ValueError):
            v.wor_inclusion_probs(P, g)
    for bad in ([1., 0.], [.2, .3], [np.nan, 1.]):
        with pytest.raises(ValueError):
            v.wor_inclusion_probs(np.array(bad), 1)
    for a in ([0, 0], [-1, 1], [1., 2.], [0, 6]):
        with pytest.raises(ValueError):
            v.wor_ht_pg_weights(P, np.ones(2), np.array(a))
    with pytest.raises(ValueError):
        v.gumbel_topk_rb_weights(P, np.ones(2), np.arange(2), np.nan)
    with pytest.raises(ValueError):
        v.gumbel_topk_rb_weights(P, np.ones(2), np.arange(2), 0., baseline='sample_mean')
    assert v.gumbel_topk_rb_weights(np.ones(1), np.ones(1), np.arange(1), -np.inf)[0] == 1.


def test_wor_cli(capsys: pytest.CaptureFixture[str]) -> None:
    main(['wor-demo'])
    data = json.loads(capsys.readouterr().out)
    assert sum(data['inclusion']) == pytest.approx(4)
    assert data['shifted_wor_ht_mse'] < data['wor_ht_mse']
    assert data['gumbel_loo_mc_mse'] > 0


def test_representable_subnormal_tail_risk() -> None:
    p = np.array([1., 1e-310])
    score = np.eye(2) - p
    risk = v.exact_wor_ht_mse(p, np.array([0., 1.]), score @ score.T, 1)
    assert risk == pytest.approx(2e-310, rel=1e-10, abs=0.)

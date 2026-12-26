"""Tests for exact-oracle gated policy-gradient estimators and SN-RLOO phase transition."""
from __future__ import annotations

import numpy as np

from video_verifier_kit.pg_estimators import (
    exact_discrete_pg_audit,
    naive_gate_decomp_advantages,
    rloo_advantages,
    sn_rloo_advantages,
)


def test_naive_gate_decomposition_equals_rloo_identically() -> None:
    rng = np.random.default_rng(7)
    gates = (rng.random((16, 8)) > 0.4).astype(np.float64)
    qualities = rng.uniform(0.1, 2.0, size=(16, 8))
    a_rloo = rloo_advantages(gates * qualities)
    a_decomp = naive_gate_decomp_advantages(gates, qualities)
    assert np.max(np.abs(a_rloo - a_decomp)) < 1e-12


def test_sn_rloo_unbiased_and_group_size_phase_transition() -> None:
    probs = np.array([0.7, 0.2, 0.1], dtype=np.float64)
    rewards = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    # Small group G=3: strictly unbiased, denominator noise increases variance vs RLOO
    a3 = exact_discrete_pg_audit(probs, rewards, group_size=3)['estimators']
    assert a3['rloo']['bias_norm'] < 1e-12
    assert a3['sn_rloo']['bias_norm'] < 1e-12
    assert a3['sn_rloo']['variance'] > a3['rloo']['variance']

    # Standard RLVR group G=8: strictly unbiased and cuts variance by >50% vs RLOO!
    a8 = exact_discrete_pg_audit(probs, rewards, group_size=8)['estimators']
    assert a8['rloo']['bias_norm'] < 1e-12
    assert a8['sn_rloo']['bias_norm'] < 1e-12
    assert a8['grpo']['bias_norm'] > 0.05
    reduction = 1.0 - (a8['sn_rloo']['variance'] / a8['rloo']['variance'])
    assert reduction > 0.50
    assert a8['opt_logit']['variance'] <= a8['sn_rloo']['variance'] + 1e-12


def test_sn_rloo_batched_api() -> None:
    probs = np.array([[0.7, 0.2, 0.1], [0.2, 0.5, 0.3]], dtype=np.float64)
    actions = np.array([[0, 0, 1, 2], [1, 2, 0, 1]], dtype=np.int64)
    rewards = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0]], dtype=np.float64)
    adv = sn_rloo_advantages(rewards, probs, actions)
    assert adv.shape == (2, 4)
    assert np.isfinite(adv).all()

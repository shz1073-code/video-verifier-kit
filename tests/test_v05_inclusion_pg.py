"""Exhaustive tests for Inclusion-PG, Online-EB-CovShrink-SN, and generalized rubric."""
from __future__ import annotations

import numpy as np
import pytest

from video_verifier_kit.inclusion_pg import (
    exact_inclusion_pg_mse,
    exhaustive_inclusion_audit,
    inclusion_pg_weights,
    online_eb_covshrink_sn,
    pairwise_cov_ratio,
    pairwise_inclusion_prob,
    single_inclusion_prob,
    stochastic_reward_boundary_audit,
    tiny_prob_regime_audit,
)
from video_verifier_kit.pg_estimators import compute_advantages, score_norm_sq
from video_verifier_kit.rubric import (
    brier_score,
    expected_calibration_error,
    expected_rubric_from_logits,
    swap_audit,
)


def test_exhaustive_6_to_4_single_and_multi_positive_exact_parity_and_dominance() -> None:
    """Enumerate all 6^4 = 1,296 tuples to verify <1e-12 exact bias/MSE and dominance."""
    probs = np.array([0.42, 0.22, 0.14, 0.10, 0.07, 0.05], dtype=np.float64)
    scores = np.eye(6, dtype=np.float64) - probs[None, :]
    gram_logit = scores @ scores.T

    # 1. Single-positive reward: exact parity + strict dominance over RLOO, SN-RLOO, OracleGamma
    r_single = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    audit_single = exhaustive_inclusion_audit(probs, r_single, gram_logit, group_size=4)
    assert audit_single['num_tuples'] == 1296
    est_s = audit_single['estimators']
    assert est_s['inclusion_pg']['bias_norm'] < 1e-13
    assert audit_single['analytical_vs_enum_error'] < 1e-12
    assert est_s['inclusion_pg']['mse'] < est_s['rloo']['mse']
    assert est_s['inclusion_pg']['mse'] < est_s['sn_rloo']['mse']
    assert est_s['inclusion_pg']['mse'] < est_s['oracle_gamma_sn']['mse']
    assert est_s['inclusion_pg']['mse'] < est_s['oracle_gamma_rloo']['mse']

    # 2. Multi-positive reward with general full-parameter PSD score Gram matrix (non-logit)
    rng = np.random.default_rng(20261229)
    raw_feat = rng.normal(size=(6, 12))
    # Enforce zero expected score E[s_a] = 0 so baseline estimators are strictly unbiased
    centered_feat = raw_feat - (probs @ raw_feat)[None, :]
    gram_general = centered_feat @ centered_feat.T
    r_multi = np.array([1.0, 0.65, 0.25, 0.0, 0.0, 0.0], dtype=np.float64)
    audit_multi = exhaustive_inclusion_audit(probs, r_multi, gram_general, group_size=4)
    assert audit_multi['num_tuples'] == 1296
    est_m = audit_multi['estimators']
    assert est_m['inclusion_pg']['bias_norm'] < 1e-13
    assert audit_multi['analytical_vs_enum_error'] < 1e-12
    assert exact_inclusion_pg_mse(probs, r_multi, gram_general, 4) == pytest.approx(
        est_m['inclusion_pg']['mse'], abs=1e-12,
    )


def test_log1p_expm1_stability_at_1e_minus_12_and_peak_split_score_norm() -> None:
    # Single and pairwise inclusion probabilities at p = 1e-12 must avoid float cancellation
    p_tiny = np.array([1.0 - 2e-12, 1e-12, 1e-12], dtype=np.float64)
    q = single_inclusion_prob(p_tiny, group_size=8)
    assert q[1] == pytest.approx(8e-12, rel=1e-10)
    assert q[2] == pytest.approx(8e-12, rel=1e-10)
    assert q[0] == pytest.approx(1.0, abs=1e-15)

    q_pair = pairwise_inclusion_prob(p_tiny, group_size=8)
    # Exact leading order for G=8: G*(G-1)*p_a*p_b = 56 * 1e-24
    assert q_pair[1, 2] == pytest.approx(56e-24, rel=1e-9)
    cov_r = pairwise_cov_ratio(p_tiny, group_size=8)
    # Exact leading order: q_ab / (q_a * q_b) - 1 -> -1/G = -0.125
    assert cov_r[1, 2] == pytest.approx(-0.125, rel=1e-9)

    # Peak-splitting score_norm_sq must remain strictly >= 0 even at p = [1 - 1e-15, 1e-15]
    p_ext = np.array([1.0 - 1e-15, 1e-15], dtype=np.float64)
    norms = score_norm_sq(p_ext, np.array([0, 1], dtype=np.int64))
    assert np.all(norms >= 0.0)
    assert norms[0] == pytest.approx(2e-30, rel=1e-6)
    assert norms[1] == pytest.approx(2.0, rel=1e-12)

    # Validation guards reject non-simplex probs and NaN rewards
    with pytest.raises(ValueError):
        score_norm_sq(np.array([0.8, 0.8]), np.array([0, 1]))
    with pytest.raises(ValueError):
        compute_advantages('rloo', np.array([1.0, np.nan]))

    # Unified compute_advantages('inclusion_pg', ...) matches group-scaled weights & equal/first
    probs = np.array([0.6, 0.3, 0.1], dtype=np.float64)
    actions = np.array([0, 0, 1, 2], dtype=np.int64)
    rewards = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    w_eq = inclusion_pg_weights(probs, rewards, actions, distribution='equal')
    w_first = inclusion_pg_weights(probs, rewards, actions, distribution='first')
    adv_inc = compute_advantages('inclusion_pg', rewards, probs=probs, actions=actions)
    assert np.isclose(w_eq.sum(), w_first.sum(), atol=1e-15)
    assert np.allclose(adv_inc, 4.0 * w_eq, atol=1e-15)
    assert w_first[0] > 0.0 and w_first[1] == 0.0


def test_online_eb_covshrink_sn_lopo_prequential_and_failure_boundaries() -> None:
    rng = np.random.default_rng(20261229)
    batch_size = 64
    num_actions = 5
    group_size = 6
    probs = rng.dirichlet(np.array([2.5, 0.8, 0.5, 0.3, 0.2]), size=batch_size)
    action_rewards = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    actions = np.stack([
        rng.choice(num_actions, size=group_size, p=probs[i]) for i in range(batch_size)
    ])
    rewards = action_rewards[actions]

    res_lopo = online_eb_covshrink_sn(probs, rewards, actions, mode='lopo', prior_strength=1.0)
    res_preq = online_eb_covshrink_sn(
        probs, rewards, actions, mode='prequential', prior_strength=1.0,
    )
    assert res_lopo['advantages'].shape == (batch_size, group_size)
    assert res_preq['advantages'].shape == (batch_size, group_size)
    assert np.all((res_lopo['gammas'] >= 0.0) & (res_lopo['gammas'] <= 1.0))
    assert np.all((res_preq['gammas'] >= 0.0) & (res_preq['gammas'] <= 1.0))
    # First prompt in prequential mode has zero past data => falls back strictly to prior_gamma=0.5
    assert res_preq['gammas'][0] == pytest.approx(0.5)

    # Small batch triggers honest small-batch estimation-variance boundary warning
    small = online_eb_covshrink_sn(probs[:4], rewards[:4], actions[:4], mode='lopo')
    assert small['small_batch_warning'] is True
    assert 'Var' in small['boundary_note'] or 'gamma' in small['boundary_note']

    # Failure boundary 1: dense constant shift + noisy rewards causes Inclusion-PG to lose to RLOO
    p_b = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float64)
    s_b = np.eye(4, dtype=np.float64) - p_b[None, :]
    gram_b = s_b @ s_b.T
    mu_dense = np.array([10.5, 10.0, 10.0, 10.0], dtype=np.float64)
    sd_noisy = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    b_audit = stochastic_reward_boundary_audit(p_b, mu_dense, sd_noisy, gram_b, group_size=6)
    assert b_audit['inclusion_loses_to_rloo'] is True
    assert b_audit['inclusion_pg_noise_mse'] > 0.0

    # Failure boundary 2: tiny p_y open-ended space vs dense p_y space
    tiny_audit = tiny_prob_regime_audit(1e-9, group_size=8)
    assert tiny_audit['vanishing_gain_regime'] is True
    assert tiny_audit['q_over_gp'] == pytest.approx(1.0, abs=1e-7)
    dense_audit = tiny_prob_regime_audit(0.5, group_size=8)
    assert dense_audit['vanishing_gain_regime'] is False
    assert float(dense_audit['variance_reduction_pct']) > 95.0


def test_generalized_rubric_ece_brier_and_swap_audit_normalization() -> None:
    # Arbitrary (K=3, M=5) logits with custom level_values and temperature scaling
    logits = np.array([
        [0.0, 0.0, 0.0, 2.0, 4.0],
        [4.0, 2.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 3.0, 0.0, 0.0],
    ], dtype=np.float64)
    out_default = expected_rubric_from_logits(logits, temperature=1.0)
    assert len(out_default['expected_axes']) == 3
    assert out_default['p_clean_reason'] is None
    assert out_default['expected_axes'][0] > out_default['expected_axes'][2]
    assert out_default['expected_axes'][2] > out_default['expected_axes'][1]

    # Higher temperature increases entropy and softens scores toward midpoint
    out_hot = expected_rubric_from_logits(logits, temperature=3.0)
    assert out_hot['score_entropy'] > out_default['score_entropy']
    assert out_hot['expected_axes'][0] < out_default['expected_axes'][0]

    # Custom level_values [1..5]
    out_custom = expected_rubric_from_logits(logits, level_values=[1.0, 2.0, 3.0, 4.0, 5.0])
    assert 1.0 <= out_custom['expected_total'] <= 5.0
    assert out_custom['expected_axes'][0] > 4.0

    # Perfect calibration => ECE == 0, Brier matches analytical mean((p - y)^2)
    probs_cal = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.8, 0.8, 0.8, 0.8, 0.8])
    labels_cal = np.array([1, 0, 0, 0, 0, 1, 1, 1, 1, 0])
    assert expected_calibration_error(probs_cal, labels_cal, n_bins=5) == pytest.approx(0.0)
    assert brier_score(probs_cal, labels_cal) == pytest.approx(0.16)

    # Overconfident wrong predictions => high ECE and Brier
    assert expected_calibration_error(np.array([0.95, 0.95]), np.array([0, 0])) == pytest.approx(
        0.95,
    )

    # swap_audit normalizes whitespace and casing cleanly
    sw = swap_audit({'choice': ' a ', 'margin': 0.2}, {'choice': 'b\n', 'margin': -0.2})
    assert sw['stable'] is True and sw['winner'] == 1
    with pytest.raises(ValueError):
        swap_audit({'choice': 'X', 'margin': 0.0}, {'choice': 'A', 'margin': 0.0})


def test_public_exports_inclusion_demo_cli_and_lazy_cv2_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins
    import json
    import subprocess
    import sys

    import video_verifier_kit
    from video_verifier_kit.physical import _require_cv2

    assert video_verifier_kit.__version__ == '0.5.0'
    for sym in (
        'inclusion_pg', 'pg_estimators', 'rubric', 'compute_advantages',
        'exhaustive_inclusion_audit', 'online_eb_covshrink_sn', 'brier_score',
        'expected_calibration_error',
    ):
        assert hasattr(video_verifier_kit, sym)

    out = json.loads(subprocess.check_output(
        [sys.executable, '-m', 'video_verifier_kit', 'inclusion-demo'], text=True,
    ))
    assert out['exhaustive_6_to_4_audit']['num_tuples'] == 1296
    assert out['exhaustive_6_to_4_audit']['analytical_vs_enum_error'] < 1e-12
    assert out['honest_failure_boundaries']['dense_noisy_rewards']['inclusion_loses_to_rloo']
    assert out['honest_failure_boundaries']['tiny_prob_open_ended']['vanishing_gain_regime']

    real_import = builtins.__import__

    def _block_cv2(name: str, *args: object, **kwargs: object) -> object:
        if name == 'cv2':
            raise ImportError('simulated missing cv2')
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', _block_cv2)
    with pytest.raises(ImportError, match=r"video-verifier-kit\[video\]"):
        _require_cv2()

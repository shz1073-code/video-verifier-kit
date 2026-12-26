"""Unit tests for v0.3.0 verifier_risk (Theorem B, DR-GradInfluence, Gini-CovShrink)."""
from __future__ import annotations

import numpy as np

from video_verifier_kit import verifier_risk as vr


def test_theorem_b_and_stable_large_vocab_score_norm() -> None:
    rng = np.random.default_rng(13)
    probs = np.array([0.45, 0.25, 0.20, 0.10], dtype=np.float64)
    scores = rng.normal(size=(4, 5))
    scores -= probs @ scores
    act = np.array([0, 1, 2, 3], dtype=np.int64)
    mu = np.array([0.1, -0.05, 0.2, -0.08])
    sd = np.array([0.2, 0.3, 0.15, 0.25])
    cov = np.diag(sd ** 2)
    signs = ((np.arange(16)[:, None] >> np.arange(4)) & 1) * 2.0 - 1.0
    eps_samples = mu[None, :] + signs * sd[None, :]

    for method in ('REINFORCE', 'RLOO', 'SN-RLOO', 'CovShrink-SN', 'Dr.GRPO'):
        a_mat = vr.linear_group_influence(probs, act, method, scores=scores, gamma=0.3)
        th_b = vr.exact_verifier_gradient_risk(a_mat, mu, cov)
        emp = float(np.mean(np.sum((eps_samples @ a_mat.T) ** 2, axis=1)))
        assert np.isclose(emp, th_b['total_mse'], atol=1e-12)

    # Large-vocab O(V) stability check (V=50,000 without V x V matrix)
    big = rng.dirichlet(np.ones(50000))
    sn = vr.score_norm_sq_stable(big)
    assert sn.shape == (50000,) and np.isfinite(sn).all()
    assert np.isclose(float(np.dot(big, sn)), float(vr.gini_impurity(big)), atol=1e-12)


def test_dr_grad_influence_dominance_and_edge_saturation() -> None:
    rng = np.random.default_rng(29)
    n = 100
    a_norms = rng.lognormal(0.0, 1.0, size=n)
    sigmas = rng.uniform(0.05, 0.50, size=n)
    bud = 20.0
    r_unif = np.full(n, bud / n)
    r_unc = vr.optimal_audit_probs(np.ones(n), sigmas, bud, rho_min=0.01)
    r_opt = vr.optimal_audit_probs(a_norms, sigmas, bud, rho_min=0.01)
    assert np.isclose(r_opt.sum(), bud, atol=1e-9)
    assert vr.dr_correction_variance(a_norms, sigmas, r_opt) < vr.dr_correction_variance(
        a_norms, sigmas, r_unc
    )
    assert vr.dr_correction_variance(a_norms, sigmas, r_opt) < vr.dr_correction_variance(
        a_norms, sigmas, r_unif
    )

    # Zero-weight saturation edge case
    r_edge = vr.optimal_audit_probs(np.array([0.0, 1.0]), np.array([1.0, 1.0]), budget=1.5)
    assert np.isfinite(r_edge).all()
    assert np.allclose(r_edge, np.array([0.5, 1.0]), atol=1e-12)


def test_ab_ba_clopper_pearson_and_gini_bins() -> None:
    d_true = np.array([0.2, -0.4, 0.9])
    b_true = np.array([6.0, 6.0, 6.0])
    p_ab = 1.0 / (1.0 + np.exp(-(d_true + b_true)))
    p_ba = 1.0 / (1.0 + np.exp(-(-d_true + b_true)))
    dec = vr.ab_ba_log_odds_decomposition(p_ab, 1.0 - p_ab, p_ba, 1.0 - p_ba)
    assert np.allclose(dec['content_d'], d_true, atol=1e-6)
    assert np.allclose(dec['position_bias_b'], b_true, atol=1e-6)
    assert np.isclose(vr.clopper_pearson_upper(0, 12, 0.05), 1.0 - 0.05 ** (1.0 / 12.0))
    bg = vr.fit_gini_bin_gammas(
        np.array([0.01, 0.10, 0.30, 0.60]),
        np.array([10.0, 10.0, 10.0, 10.0]),
        np.array([0.5, 2.0, 5.0, 8.0]),
    )
    assert np.allclose(bg, np.array([0.05, 0.20, 0.50, 0.80]))

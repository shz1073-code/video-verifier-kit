"""Verifier-induced policy-gradient error, DR-GradInfluence, and Gini-CovShrink helpers."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

DEFAULT_GINI_EDGES = (0.05, 0.20, 0.45)


def gini_impurity(probs: np.ndarray) -> np.ndarray:
    """Exact expected softmax logit score norm E[||e_a - pi||_2^2] = 1 - ||pi||_2^2."""
    p = np.asarray(probs, dtype=np.float64)
    return np.clip(1.0 - np.sum(p * p, axis=-1), 0.0, 1.0)


def score_norm_sq_stable(probs: np.ndarray) -> np.ndarray:
    """O(V) numerically stable ||e_a - pi||_2^2 avoiding V x V allocation."""
    p = np.asarray(probs, dtype=np.float64)
    idx = np.argmax(p, axis=-1, keepdims=True)
    peak = np.take_along_axis(p, idx, axis=-1)
    masked = p.copy()
    np.put_along_axis(masked, idx, 0.0, axis=-1)
    tail = np.sum(masked * masked, axis=-1, keepdims=True)
    vals = np.maximum(1.0 - 2.0 * p + peak * peak + tail, 0.0)
    np.put_along_axis(vals, idx, (1.0 - peak) ** 2 + tail, axis=-1)
    return vals


def cov_shrink_gamma(a_quad: float, d_lin: float) -> float:
    """Constrained covariance-aware shrinkage gamma* = clip(d / a, 0, 1)."""
    if a_quad <= 1e-15:
        return 0.0
    return float(np.clip(d_lin / a_quad, 0.0, 1.0))


def fit_gini_bin_gammas(
    gini_train: np.ndarray,
    a_train: np.ndarray,
    d_train: np.ndarray,
    edges: tuple[float, ...] = DEFAULT_GINI_EDGES,
) -> np.ndarray:
    """Fit per-Gini-bin shrinkage coefficients strictly on pilot/training data."""
    bins = np.digitize(gini_train, np.asarray(edges, dtype=np.float64))
    n_bins = len(edges) + 1
    fallback = cov_shrink_gamma(float(a_train.sum()), float(d_train.sum()))
    out = np.empty(n_bins, dtype=np.float64)
    for b in range(n_bins):
        mask = bins == b
        denom = float(a_train[mask].sum())
        out[b] = cov_shrink_gamma(denom, float(d_train[mask].sum())) if mask.any() else fallback
    return out


def lookup_gini_gammas(
    gini_vals: np.ndarray,
    bin_gammas: np.ndarray,
    edges: tuple[float, ...] = DEFAULT_GINI_EDGES,
) -> np.ndarray:
    return bin_gammas[np.digitize(gini_vals, np.asarray(edges, dtype=np.float64))]


def score_matrix(probs: np.ndarray) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 1 or not np.isclose(p.sum(), 1.0, atol=1e-9) or (p < 0).any():
        raise ValueError('expected valid probability vector')
    return np.eye(len(p), dtype=np.float64) - p[None, :]


def linear_group_influence(
    probs: np.ndarray,
    actions: np.ndarray,
    method: str,
    scores: np.ndarray | None = None,
    gamma: float = 1.0,
) -> np.ndarray:
    """Exact reward-to-gradient influence matrix A [D, G] such that g_hat = A @ R."""
    p = np.asarray(probs, dtype=np.float64)
    act = np.asarray(actions, dtype=np.int64)
    g_size = len(act)
    if g_size < 2:
        raise ValueError('group size must be >= 2')
    s_all = score_matrix(p) if scores is None else np.asarray(scores, dtype=np.float64)
    s_grp = s_all[act]
    eye = np.eye(g_size, dtype=np.float64)

    if method == 'REINFORCE':
        coeff = eye / g_size
    elif method in ('RLOO', 'CovShrink-RLOO'):
        scale = 1.0 if method == 'RLOO' else float(gamma)
        coeff = (eye - scale * (1.0 - eye) / (g_size - 1)) / g_size
    elif method in ('SN-RLOO', 'CovShrink-SN'):
        scale = 1.0 if method == 'SN-RLOO' else float(gamma)
        w = score_norm_sq_stable(p)[act]
        b_mat = np.zeros((g_size, g_size), dtype=np.float64)
        for i in range(g_size):
            mask = np.ones(g_size, dtype=bool)
            mask[i] = False
            denom = float(w[mask].sum())
            if denom > 0.0:
                b_mat[i, mask] = w[mask] / denom
        coeff = (eye - scale * b_mat) / g_size
    elif method == 'Dr.GRPO':
        coeff = (eye - np.full((g_size, g_size), 1.0 / g_size)) / g_size
    else:
        raise ValueError(f'unsupported reward-linear method: {method}')
    return s_grp.T @ coeff


def exact_verifier_gradient_risk(
    influence: np.ndarray,
    bias_vec: np.ndarray,
    cov_mat: np.ndarray,
) -> dict[str, float]:
    """Theorem B: E[||A eps||^2 | group] = ||A mu_eps||^2 + tr(A Sigma_eps A^T)."""
    a_mat = np.asarray(influence, dtype=np.float64)
    mu = np.asarray(bias_vec, dtype=np.float64)
    sig = np.asarray(cov_mat, dtype=np.float64)
    bias_sq = float(np.sum((a_mat @ mu) ** 2))
    var_term = float(np.trace(a_mat @ sig @ a_mat.T))
    return {'bias_sq': bias_sq, 'variance': var_term, 'total_mse': bias_sq + var_term}


def optimal_audit_probs(
    influence_norms: np.ndarray,
    error_scales: np.ndarray,
    budget: float,
    rho_min: float = 0.02,
) -> np.ndarray:
    """Water-filling allocation rho_i* = clip(c * ||A_i|| * sigma_i, rho_min, 1)."""
    a_norm = np.asarray(influence_norms, dtype=np.float64)
    sigma = np.asarray(error_scales, dtype=np.float64)
    if a_norm.ndim != 1 or sigma.ndim != 1 or len(a_norm) == 0 or len(sigma) != len(a_norm):
        raise ValueError('matching non-empty 1D arrays required')
    if not (np.isfinite(a_norm).all() and np.isfinite(sigma).all()):
        raise ValueError('influence_norms and error_scales must be finite')
    if (a_norm < 0.0).any() or (sigma < 0.0).any():
        raise ValueError('influence_norms and error_scales must be non-negative')
    if not math.isfinite(float(budget)) or not math.isfinite(float(rho_min)) or rho_min < 0.0:
        raise ValueError('budget must be finite and rho_min must be finite and >= 0')
    n = len(a_norm)
    if budget <= 0.0 or budget > n + 1e-12:
        raise ValueError('budget must lie in (0, N]')
    if budget >= n - 1e-12:
        return np.ones(n, dtype=np.float64)
    floor = min(float(rho_min), float(budget) / n)
    weights = a_norm * sigma
    pos_mask = weights > 1e-15
    if not pos_mask.any():
        return np.full(n, float(budget) / n, dtype=np.float64)

    max_pos_sum = float(pos_mask.sum()) + float((~pos_mask).sum()) * floor
    if max_pos_sum <= budget + 1e-12:
        out = np.where(pos_mask, 1.0, floor)
        n_zero = int((~pos_mask).sum())
        if n_zero > 0:
            residual = max(0.0, float(budget) - float(pos_mask.sum()))
            out[~pos_mask] = min(1.0, residual / n_zero)
        return out

    lo = 0.0
    hi = 1.0 / max(float(weights[pos_mask].min()), 1e-15)
    while float(np.clip(hi * weights, floor, 1.0).sum()) < budget:
        hi *= 2.0
    for _ in range(96):
        mid = 0.5 * (lo + hi)
        if float(np.clip(mid * weights, floor, 1.0).sum()) < budget:
            lo = mid
        else:
            hi = mid
    return np.clip(0.5 * (lo + hi) * weights, floor, 1.0)


def dr_correction_variance(
    influence_norms: np.ndarray,
    true_errors: np.ndarray,
    audit_probs: np.ndarray,
) -> float:
    """Exact conditional gradient MSE of DR selective correction."""
    a_norm = np.asarray(influence_norms, dtype=np.float64)
    err = np.asarray(true_errors, dtype=np.float64)
    rho = np.asarray(audit_probs, dtype=np.float64)
    if (rho <= 0.0).any() or (rho > 1.0 + 1e-12).any():
        raise ValueError('audit probabilities must lie in (0, 1]')
    return float(np.sum((a_norm ** 2) * ((1.0 - rho) / rho) * (err ** 2)))


def dr_corrected_rewards(
    cheap_q: np.ndarray,
    true_r: np.ndarray,
    audit_probs: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample Bernoulli(rho_i) audits and return strictly unbiased DR corrected rewards."""
    q = np.asarray(cheap_q, dtype=np.float64)
    r = np.asarray(true_r, dtype=np.float64)
    rho = np.asarray(audit_probs, dtype=np.float64)
    if q.ndim != 1 or len(q) == 0 or r.shape != q.shape or rho.shape != q.shape:
        raise ValueError('matching non-empty 1D arrays required')
    if not (np.isfinite(q).all() and np.isfinite(r).all() and np.isfinite(rho).all()):
        raise ValueError('dr_corrected_rewards inputs must be finite')
    if (rho <= 0.0).any() or (rho > 1.0).any():
        raise ValueError('audit probabilities must lie in (0, 1]')
    audited = (rng.random(len(q)) < rho).astype(np.float64)
    return q + (audited / rho) * (r - q), audited


def ab_ba_log_odds_decomposition(
    p_ab_a: np.ndarray,
    p_ab_b: np.ndarray,
    p_ba_a: np.ndarray,
    p_ba_b: np.ndarray,
    eps: float = 1e-9,
) -> dict[str, Any]:
    """Decompose AB/BA pairwise log-odds into content d and positional bias b."""
    l_ab = np.log(np.clip(p_ab_a, eps, 1.0) / np.clip(p_ab_b, eps, 1.0))
    l_ba = np.log(np.clip(p_ba_a, eps, 1.0) / np.clip(p_ba_b, eps, 1.0))
    content = 0.5 * (l_ab - l_ba)
    pos_bias = 0.5 * (l_ab + l_ba)
    return {
        'content_d': content,
        'position_bias_b': pos_bias,
        'median_abs_content': float(np.median(np.abs(content))),
        'median_abs_bias': float(np.median(np.abs(pos_bias))),
        'bias_to_content_ratio': float(
            np.median(np.abs(pos_bias)) / max(np.median(np.abs(content)), 1e-12)
        ),
    }


def clopper_pearson_upper(k_fail: int, n_total: int, delta: float = 0.05) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound in exact log-space."""
    if (
        n_total <= 0
        or not 0 <= k_fail <= n_total
        or not math.isfinite(float(delta))
        or not 0.0 < delta < 1.0
    ):
        raise ValueError('invalid binomial parameters')
    if k_fail == n_total:
        return 1.0
    if k_fail == 0:
        return float(1.0 - (delta ** (1.0 / n_total)))

    log_n_fact = math.lgamma(n_total + 1)
    i_arr = np.arange(k_fail + 1, dtype=np.float64)
    log_comb = np.array(
        [log_n_fact - math.lgamma(i + 1) - math.lgamma(n_total - i + 1) for i in range(k_fail + 1)],
        dtype=np.float64,
    )
    log_delta = math.log(delta)

    def log_cdf(p: float) -> float:
        if p <= 0.0:
            return 0.0
        if p >= 1.0:
            return -math.inf
        terms = log_comb + i_arr * math.log(p) + (n_total - i_arr) * math.log1p(-p)
        m = float(np.max(terms))
        return m + math.log(float(np.sum(np.exp(terms - m))))

    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if log_cdf(mid) > log_delta:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

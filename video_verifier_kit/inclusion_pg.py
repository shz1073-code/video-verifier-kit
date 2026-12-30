"""Inclusion-PG for sparse and graded rewards, shifted baselines and tilted proposals.

Pure NumPy implementation providing:
  - Log1p/expm1 numerically stable single and pairwise group inclusion probabilities q_a, q_ab.
  - Strictly unbiased Inclusion-PG detached weights for single- and multi-positive rewards.
  - Exact analytical full-parameter Inclusion-PG MSE and exhaustive K^G enumeration audits.
  - Cross-fitted LOPO & prequential Online-EB-CovShrink-SN with small-batch variance diagnostics.
  - Explicit failure-boundary audits (noisy stochastic rewards & tiny-p_y open-ended spaces).
"""
from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from video_verifier_kit.verifier_risk import DEFAULT_GINI_EDGES, score_norm_sq_stable


def _validate_simplex(probs: np.ndarray) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim < 1 or p.shape[-1] < 1 or not np.isfinite(p).all():
        raise ValueError('probs must be a finite array with at least one action')
    if (p < -1e-12).any():
        raise ValueError('probs must be non-negative')
    p = np.maximum(p, 0.0)
    sums = p.sum(axis=-1)
    if not np.allclose(sums, 1.0, atol=1e-6, rtol=0.0):
        raise ValueError('probs must sum to 1 along the last axis')
    return p


def _validate_score_gram(score_gram: np.ndarray, num_actions: int) -> np.ndarray:
    gram = np.asarray(score_gram, dtype=np.float64)
    if gram.shape != (num_actions, num_actions) or not np.isfinite(gram).all():
        raise ValueError(f'score_gram must be a finite ({num_actions}, {num_actions}) matrix')
    if not np.allclose(gram, gram.T, atol=1e-9, rtol=1e-7):
        raise ValueError('score_gram must be symmetric')
    return gram


def single_inclusion_prob(probs: np.ndarray, group_size: int) -> np.ndarray:
    """Numerically stable q_a = 1 - (1 - p_a)^G = -expm1(G * log1p(-p_a)).

    Accurate to full float64 precision even for tiny probabilities such as p_a = 1e-12.
    """
    if type(group_size) is not int or group_size < 1:
        raise ValueError('group_size must be a positive integer')
    p = np.asarray(probs, dtype=np.float64)
    if not np.isfinite(p).all() or (p < -1e-12).any() or (p > 1.0 + 1e-12).any():
        raise ValueError('probs must lie in [0, 1]')
    p_clip = np.clip(p, 0.0, 1.0)
    out = np.empty_like(p_clip, dtype=np.float64)
    zero = p_clip <= 0.0
    one = p_clip >= 1.0
    mid = ~(zero | one)
    out[zero] = 0.0
    out[one] = 1.0
    if mid.any():
        out[mid] = -np.expm1(float(group_size) * np.log1p(-p_clip[mid]))
    return np.clip(out, 0.0, 1.0)


def _pairwise_survival_gap(p: np.ndarray, group_size: int) -> np.ndarray:
    """Compute (1 - p_a)^G (1 - p_b)^G - (1 - p_a - p_b)^G stably without cancellation."""
    k = len(p)
    g = float(group_size)
    gap = np.zeros((k, k), dtype=np.float64)
    for a in range(k):
        pa = float(p[a])
        if pa <= 0.0 or pa >= 1.0:
            continue
        log1m_a = math.log1p(-pa)
        for b in range(a + 1, k):
            pb = float(p[b])
            if pb <= 0.0 or pb >= 1.0:
                continue
            log_v_g = g * (log1m_a + math.log1p(-pb))
            u = 1.0 - pa - pb
            if u <= 0.0:
                val = math.exp(log_v_g)
            else:
                v = (1.0 - pa) * (1.0 - pb)
                ratio = (pa * pb) / v
                val = math.exp(log_v_g) * (-math.expm1(g * math.log1p(-ratio)))
            gap[a, b] = val
            gap[b, a] = val
    return gap


def pairwise_inclusion_prob(probs: np.ndarray, group_size: int) -> np.ndarray:
    """Numerically stable pairwise inclusion matrix q_ab = P(N_a > 0 and N_b > 0)."""
    p = _validate_simplex(probs)
    if p.ndim != 1:
        raise ValueError('pairwise_inclusion_prob expects a 1D probability vector')
    q = single_inclusion_prob(p, group_size)
    gap = _pairwise_survival_gap(p, group_size)
    q_mat = np.outer(q, q) - gap
    np.fill_diagonal(q_mat, q)
    return np.clip(q_mat, 0.0, 1.0)


def pairwise_cov_ratio(probs: np.ndarray, group_size: int) -> np.ndarray:
    """Cancellation-free covariance ratio q_ab / (q_a * q_b) - 1 for all action pairs."""
    p = _validate_simplex(probs)
    if p.ndim != 1:
        raise ValueError('pairwise_cov_ratio expects a 1D probability vector')
    q = single_inclusion_prob(p, group_size)
    gap = _pairwise_survival_gap(p, group_size)
    k = len(p)
    out = np.zeros((k, k), dtype=np.float64)
    g = float(group_size)
    for a in range(k):
        if q[a] <= 0.0:
            continue
        # 1 - q_a = (1 - p_a)^G computed via exp(G * log1p(-p_a)) to avoid 1 - q_a cancellation
        surv_a = 0.0 if p[a] >= 1.0 else math.exp(g * math.log1p(-float(p[a])))
        out[a, a] = surv_a / float(q[a])
        for b in range(a + 1, k):
            if q[b] <= 0.0:
                continue
            val = -float(gap[a, b]) / float(q[a] * q[b])
            out[a, b] = val
            out[b, a] = val
    return out


def inclusion_pg_weights(
    probs: np.ndarray,
    rewards: np.ndarray,
    actions: np.ndarray,
    *,
    distribution: str = 'equal',
    scale_by_group_size: bool = False,
) -> np.ndarray:
    """Strictly unbiased detached Inclusion-PG weights for single- or multi-positive rewards.

    For each unique action `a` present in a group of size G, total assigned weight equals
    1[N_a > 0] * (p_a / q_a) * R_a (sum-form gradient: sum_i w_i * grad log pi(a_i)).
    Pass `scale_by_group_size=True` for mean-form advantage APIs: (1/G) sum_i A_i * grad log pi.
    """
    if distribution not in ('equal', 'first'):
        raise ValueError(f'unsupported distribution mode: {distribution}')
    p = _validate_simplex(probs)
    r = np.asarray(rewards, dtype=np.float64)
    a = np.asarray(actions, dtype=np.int64)
    if not np.isfinite(r).all():
        raise ValueError('rewards must be finite')
    if a.ndim < 1 or r.shape != a.shape:
        raise ValueError('rewards and actions must have identical shape (..., G)')
    num_actions = p.shape[-1]
    group_size = a.shape[-1]
    if group_size < 1:
        raise ValueError('group_size must be >= 1')
    if (a < 0).any() or (a >= num_actions).any():
        raise ValueError('actions out of range [0, K)')

    batch_shape = a.shape[:-1]
    if p.ndim == 1:
        p_flat = np.broadcast_to(p, (*batch_shape, num_actions)).reshape(-1, num_actions)
    else:
        if p.shape[:-1] != batch_shape:
            raise ValueError('probs leading shape must match actions leading shape')
        p_flat = p.reshape(-1, num_actions)

    a_flat = a.reshape(-1, group_size)
    r_flat = r.reshape(-1, group_size)
    q_flat = single_inclusion_prob(p_flat, group_size)
    w_flat = np.zeros_like(r_flat, dtype=np.float64)

    scale = float(group_size) if scale_by_group_size else 1.0
    for row_idx in range(len(a_flat)):
        acts = a_flat[row_idx]
        rews = r_flat[row_idx]
        p_row = p_flat[row_idx]
        q_row = q_flat[row_idx]
        counts = np.bincount(acts, minlength=num_actions)
        if distribution == 'equal':
            for j in range(group_size):
                act = int(acts[j])
                qa = float(q_row[act])
                if qa > 0.0 and rews[j] != 0.0:
                    w_flat[row_idx, j] = (
                        scale * (float(p_row[act]) / qa) * (float(rews[j]) / float(counts[act]))
                    )
        else:
            seen: set[int] = set()
            for j in range(group_size):
                act = int(acts[j])
                if act in seen:
                    continue
                seen.add(act)
                qa = float(q_row[act])
                if qa > 0.0 and rews[j] != 0.0:
                    w_flat[row_idx, j] = scale * (float(p_row[act]) / qa) * float(rews[j])
    return w_flat.reshape(r.shape)


def _policy(probs: np.ndarray) -> np.ndarray:
    """Normalize roundoff in stored probabilities without silently dropping support."""
    p = _validate_simplex(probs)
    if np.any(np.asarray(probs) < 0):
        raise ValueError('negative probability')
    return p / p.sum(axis=-1, keepdims=True)


def tilted_proposal(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Return softmax(log(p) / temperature) along the action axis, preserving zeros."""
    p = _policy(probs)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be positive and finite')
    if temperature == 1:
        return p
    with np.errstate(divide='ignore', under='ignore', over='ignore'):
        logits = np.log(p)
        mass = np.exp((logits - logits.max(axis=-1, keepdims=True)) / temperature)
        pi = mass / mass.sum(axis=-1, keepdims=True)
    if np.any((p > 0) & (pi == 0)):
        raise ValueError('temperature causes proposal support underflow')
    return pi


def _proposal(p: np.ndarray, proposal_probs: np.ndarray | None) -> np.ndarray:
    if proposal_probs is None:
        return p
    pi = _policy(proposal_probs)
    if pi.shape[-1] != p.shape[-1]:
        raise ValueError('proposal must match target action count')
    pi = np.broadcast_to(pi, p.shape)
    if np.any((pi == 0) & (p > 0)):
        raise ValueError('proposal must cover target support')
    return pi


def _state_shift(shift: float | np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    b = np.asarray(shift, dtype=np.float64)
    if not np.isfinite(b).all() or b.shape not in ((), shape, (*shape, 1)):
        raise ValueError('shift must be finite and scalar or per state')
    return b.reshape((*shape, 1)) if b.ndim else b


def shifted_inclusion_pg_weights(
    probs: np.ndarray,
    rewards: np.ndarray,
    actions: np.ndarray,
    *,
    proposal_probs: np.ndarray | None = None,
    shift: float | np.ndarray = 0.0,
    distribution: str = 'equal',
    scale_by_group_size: bool = False,
) -> np.ndarray:
    """Detached sum-form weights for sampled rewards (..., G) and policies (..., K).

    Use the actual iid sampling proposal. The shift must be independent of the group
    conditional on the state. Duplicate actions must have identical deterministic rewards.
    """
    a = np.asarray(actions)
    r = np.asarray(rewards, dtype=np.float64)
    if a.ndim < 1 or not np.issubdtype(a.dtype, np.integer) or a.shape != r.shape:
        raise ValueError('expected integer actions and sampled rewards of shape (..., G)')
    p = _policy(probs)
    k, g = p.shape[-1], a.shape[-1]
    if g < 1 or np.any((a < 0) | (a >= k)) or not np.isfinite(r).all():
        raise ValueError('invalid group size, action index or reward')
    p = np.broadcast_to(p, (*a.shape[:-1], k))
    pi = _proposal(p, proposal_probs)
    q = single_inclusion_prob(pi, g)
    qa = np.take_along_axis(q, a, axis=-1)
    if np.any(qa == 0):
        raise ValueError('sampled action outside proposal support')
    b = _state_shift(shift, a.shape[:-1])
    with np.errstate(over='raise', invalid='raise'):
        weights = (np.take_along_axis(p, a, axis=-1) / qa) * (r - b)
    rows = np.arange(a.size // g)[:, None]
    acts = a.reshape(-1, g)
    if distribution == 'equal':
        counts = np.zeros((len(rows), k), dtype=np.int64)
        np.add.at(counts, (rows, acts), 1)
        weights /= counts[rows, acts].reshape(a.shape)
    elif distribution == 'first':
        first = np.full((len(rows), k), g)
        np.minimum.at(first, (rows, acts), np.arange(g))
        weights *= (first[rows, acts] == np.arange(g)).reshape(a.shape)
    else:
        raise ValueError(f'unsupported distribution mode: {distribution}')
    with np.errstate(over='raise'):
        return weights * g if scale_by_group_size else weights


def tilted_inclusion_pg_weights(
    probs: np.ndarray,
    rewards: np.ndarray,
    actions: np.ndarray,
    *,
    proposal_probs: np.ndarray | None = None,
    shift: float | np.ndarray = 0.0,
    distribute: str = 'equal',
) -> np.ndarray:
    """Sum-form shifted weights with the supplied proposal, without ratio clipping."""
    return shifted_inclusion_pg_weights(
        probs, rewards, actions, proposal_probs=proposal_probs, shift=shift,
        distribution=distribute,
    )


def _complement(prob: np.ndarray) -> np.ndarray:
    # Subtraction loses the tail when the largest probability rounds to one.
    peak = prob > .5
    tail = np.where(peak, 0., prob).sum(axis=-1, keepdims=True)
    return np.where(peak, tail, 1 - prob)


def _risk_matrix(
    probs: np.ndarray,
    rewards: np.ndarray,
    group_size: int,
    proposal_probs: np.ndarray | None,
    gram: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build M = diag(p) (K elementwise Cov(I/q)) diag(p), optionally batched."""
    p = _policy(probs)
    r = np.asarray(rewards, dtype=np.float64)
    if r.shape != p.shape or not np.isfinite(r).all():
        raise ValueError('expected finite per-action rewards matching probs')
    pi = _proposal(p, proposal_probs)
    q = single_inclusion_prob(pi, group_size)
    k = p.shape[-1]
    if gram is None:
        scores = np.eye(k) - p[..., None, :]
        diagonal = np.arange(k)
        scores[..., diagonal, diagonal] = _complement(p)
        kernel = scores @ scores.swapaxes(-1, -2)
    else:
        kernel = np.asarray(gram, dtype=np.float64)
        if kernel.shape != (*p.shape, k) or not np.isfinite(kernel).all():
            raise ValueError('expected a finite score Gram of shape (..., K, K)')
        if not np.allclose(kernel, kernel.swapaxes(-1, -2), atol=1e-9, rtol=1e-7):
            raise ValueError('score Gram must be symmetric')

    # Factor pi_i*pi_j out of the survival gap before dividing by q_i*q_j.
    # x = pi_i*pi_j / ((1-pi_i)*(1-pi_j)), with the limiting ratio G at x=0.
    if np.any((pi > 0) & (pi < np.finfo(float).tiny)):
        pi, p, q = (v.astype(np.longdouble) for v in (pi, p, q))
    with np.errstate(divide='ignore'):
        complement = _complement(pi)
        log_surv = np.where(pi > .5, np.log(complement), np.log1p(-pi))
        # Each off-diagonal ratio is <= 1. The diagonal is overwritten below.
        num = pi[..., :, None]
        den = np.maximum(num, complement[..., None, :])
        fractions = np.divide(num, den, out=np.zeros_like(den), where=den > 0)
        x = fractions * fractions.swapaxes(-1, -2)
        gap = -np.expm1(group_size * np.log1p(-x))
    factor = np.divide(gap, x, out=np.full_like(x, group_size), where=x > 0)
    prev = np.exp((group_size - 1) * log_surv) if group_size > 1 else np.ones_like(pi)
    with np.errstate(over='raise'):
        ratio = np.divide(p, q, out=np.zeros_like(p), where=q > 0)
    v = ratio * pi * prev
    matrix = -factor * v[..., :, None] * v[..., None, :]
    i = np.arange(k)
    matrix[..., i, i] = p * ratio * np.exp(group_size * log_surv)
    with np.errstate(over='raise', invalid='raise'):
        return matrix * kernel, r


def exact_generalized_inclusion_mse(
    probs: np.ndarray,
    rewards: np.ndarray,
    gram: np.ndarray,
    group_size: int,
    *,
    proposal_probs: np.ndarray | None = None,
    shift: float | np.ndarray = 0.0,
) -> float | np.ndarray:
    """Exact per-state MSE for all-action rewards and a target score Gram (K p = 0)."""
    m, r = _risk_matrix(probs, rewards, group_size, proposal_probs, gram)
    d = r - _state_shift(shift, r.shape[:-1])
    risk = np.maximum(np.einsum('...i,...ij,...j->...', d, m, d), 0.0)
    if not np.isfinite(risk).all() or np.any(risk > np.finfo(float).max):
        raise FloatingPointError('risk outside float64 range')
    return float(risk) if risk.ndim == 0 else risk.astype(float, copy=False)


def optimal_inclusion_shift(
    probs: np.ndarray,
    rewards: np.ndarray,
    group_size: int,
    *,
    proposal_probs: np.ndarray | None = None,
    gram: np.ndarray | None = None,
) -> float | np.ndarray:
    """Minimize the quadratic per state using all K rewards and no sampled groups.

    Default to logit scores. Supply the parameter score Gram for the oracle.
    If all scores vanish, every shift ties and we return zero.
    """
    m, r = _risk_matrix(probs, rewards, group_size, proposal_probs, gram)
    weights = m.sum(axis=-1)
    a = weights.sum(axis=-1)
    b = (weights * r).sum(axis=-1)
    result = np.divide(b, a, out=np.zeros_like(a), where=a > 0)
    if not np.isfinite(result).all():
        raise FloatingPointError('non-finite optimal shift')
    return float(result) if result.ndim == 0 else result.astype(float, copy=False)


def exhaustive_generalized_inclusion_audit(
    probs: np.ndarray,
    rewards: np.ndarray,
    gram: np.ndarray,
    group_size: int,
    *,
    proposal_probs: np.ndarray | None = None,
    shift: float = 0.0,
) -> dict[str, float | int]:
    """Enumerate ordered tuples. Also measure bias from using the same group's mean."""
    p = _policy(probs)
    if p.ndim != 1 or type(group_size) is not int or group_size < 1:
        raise ValueError('expected one state and positive integer group_size')
    k = len(p)
    if group_size > 16384 or k ** group_size > 16384:
        raise ValueError('exhaustive audit limited to K**G <= 16384')
    kernel = _validate_score_gram(gram, k)
    if np.max(np.abs(kernel @ p)) > 1e-10 * max(1.0, np.max(np.abs(kernel))):
        raise ValueError('expected target score Gram satisfying K p = 0')
    pi = _proposal(p, proposal_probs)
    analytical = exact_generalized_inclusion_mse(
        p, rewards, kernel, group_size, proposal_probs=pi, shift=shift,
    )
    # Extended precision for the independent enumeration, including tuple probabilities.
    p = p.astype(np.longdouble)
    p /= p.sum()
    pi = pi.astype(np.longdouble)
    pi /= pi.sum()
    r = np.asarray(rewards, dtype=np.longdouble)
    acts = np.array(list(itertools.product(range(k), repeat=group_size)))
    mass = pi[acts].prod(axis=1)
    present = np.zeros((len(acts), k), dtype=bool)
    present[np.arange(len(acts))[:, None], acts] = True
    with np.errstate(divide='ignore'):
        q = -np.expm1(group_size * np.log1p(-pi))
    base = present * np.divide(p, q, out=np.zeros_like(p), where=q > 0)
    # p*(r-b) and p*r represent the same target gradient since K p = 0.
    diff = base * (r - shift) - p * (r - shift)
    bias = mass @ diff
    mse = mass @ np.sum((diff @ kernel) * diff, axis=1)
    adaptive = mass @ (base * (r - r[acts].mean(axis=1, keepdims=True))) - p * r
    adaptive -= adaptive.sum() * p
    return {
        'num_tuples': len(acts),
        'max_coeff_bias': float(np.max(np.abs(bias))),
        'bias_norm': math.sqrt(max(0.0, float(bias @ kernel @ bias))),
        'same_group_mean_bias_norm': math.sqrt(max(0.0, float(adaptive @ kernel @ adaptive))),
        'enumerated_mse': float(mse),
        'analytical_mse': float(analytical),
        'analytical_vs_enum_error': float(abs(mse - analytical)),
    }


def exact_inclusion_pg_mse(
    probs: np.ndarray,
    rewards: np.ndarray,
    score_gram: np.ndarray,
    group_size: int,
) -> float:
    """Exact analytical full-parameter MSE of Inclusion-PG for deterministic rewards.

    Single-positive:  w_y^2 * p_y^2 * K_yy * (1 - q_y) / q_y
    Multi-positive:   sum_{a,b} w_a * w_b * p_a * p_b * K_ab * (q_ab / (q_a * q_b) - 1)
    """
    p = _validate_simplex(probs)
    if p.ndim != 1:
        raise ValueError('probs must be 1D')
    w = np.asarray(rewards, dtype=np.float64)
    if w.shape != p.shape or not np.isfinite(w).all():
        raise ValueError('rewards must be a finite 1D array matching probs')
    gram = _validate_score_gram(score_gram, len(p))
    if type(group_size) is not int or group_size < 1:
        raise ValueError('group_size must be a positive integer')

    active = np.flatnonzero((p > 0.0) & (w != 0.0))
    if len(active) == 0:
        return 0.0
    if len(active) == 1:
        y = int(active[0])
        py = float(p[y])
        qy = float(single_inclusion_prob(np.array([py]), group_size)[0])
        surv_y = 0.0 if py >= 1.0 else math.exp(float(group_size) * math.log1p(-py))
        val = (float(w[y]) ** 2) * (py ** 2) * float(gram[y, y]) * (surv_y / qy)
        return float(max(0.0, val))

    cov_ratio = pairwise_cov_ratio(p, group_size)
    pw = p * w
    mse = float(np.sum(np.outer(pw, pw) * gram * cov_ratio))
    return float(max(0.0, mse))


def online_eb_covshrink_sn(
    probs: np.ndarray,
    rewards: np.ndarray,
    actions: np.ndarray,
    gini_edges: tuple[float, ...] = DEFAULT_GINI_EDGES,
    *,
    mode: str = 'lopo',
    prior_strength: float = 1.0,
    prior_gamma: float = 0.5,
    scores: np.ndarray | None = None,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Cross-fitted leave-one-prompt-out (LOPO) or prequential Online-EB-CovShrink-SN.

    Fits Gini-binned empirical-Bayes baseline shrinkage gamma_b strictly out-of-sample so the
    resulting advantage A_i = R_i - gamma_hat * b_{SN,-i} remains strictly unbiased.

    Honest boundary: when batch size B or per-bin sample count is small, estimation variance
    Var(gamma_hat) * E[||h||^2] degrades MSE relative to oracle gamma*; empirical-Bayes shrinkage
    (`prior_strength > 0`) damps this variance at the cost of gentle shrinkage toward the global
    pooled ratio.
    """
    if mode not in ('lopo', 'prequential'):
        raise ValueError(f'unsupported mode: {mode}')
    if not (math.isfinite(prior_strength) and prior_strength >= 0.0):
        raise ValueError('prior_strength must be finite and >= 0')
    if not (math.isfinite(prior_gamma) and 0.0 <= prior_gamma <= 1.0):
        raise ValueError('prior_gamma must lie in [0, 1]')

    p = _validate_simplex(probs)
    r = np.asarray(rewards, dtype=np.float64)
    a = np.asarray(actions, dtype=np.int64)
    if p.ndim != 2 or r.ndim != 2 or a.ndim != 2:
        raise ValueError('probs (B, K), rewards (B, G), actions (B, G) must be 2D')
    if not np.isfinite(r).all():
        raise ValueError('rewards must be finite')
    b_size, num_actions = p.shape
    if r.shape != a.shape or r.shape[0] != b_size:
        raise ValueError('mismatched batch or group shapes')
    g_size = r.shape[1]
    if g_size < 2:
        raise ValueError('group_size must be >= 2 for SN-RLOO baseline')
    if (a < 0).any() or (a >= num_actions).any():
        raise ValueError('actions out of range [0, K)')

    gini = np.clip(1.0 - np.sum(p * p, axis=-1), 0.0, 1.0)
    bins = np.digitize(gini, np.asarray(gini_edges, dtype=np.float64))
    n_bins = len(gini_edges) + 1

    # Compute SN-RLOO leave-one-out baselines and sufficient statistics (a_m, d_m)
    w_all = score_norm_sq_stable(p)
    w_picked = np.take_along_axis(w_all, a, axis=-1)
    w_sum_loo = w_picked.sum(axis=-1, keepdims=True) - w_picked
    wr_sum_loo = (w_picked * r).sum(axis=-1, keepdims=True) - w_picked * r
    b_sn = np.where(w_sum_loo > eps, wr_sum_loo / np.maximum(w_sum_loo, eps), 0.0)

    a_quad = np.zeros(b_size, dtype=np.float64)
    d_lin = np.zeros(b_size, dtype=np.float64)
    eye = np.eye(num_actions, dtype=np.float64)
    for m in range(b_size):
        s_mat = (eye - p[m][None, :]) if scores is None else np.asarray(scores[m], dtype=np.float64)
        sc = s_mat[a[m]]
        g0 = (r[m][:, None] * sc).mean(axis=0)
        h_vec = (b_sn[m][:, None] * sc).mean(axis=0)
        a_quad[m] = float(np.dot(h_vec, h_vec))
        d_lin[m] = float(np.dot(g0, h_vec))

    gammas = np.zeros(b_size, dtype=np.float64)
    bin_counts = np.bincount(bins, minlength=n_bins)

    if mode == 'lopo':
        total_a = float(a_quad.sum())
        total_d = float(d_lin.sum())
        bin_a = np.bincount(bins, weights=a_quad, minlength=n_bins)
        bin_d = np.bincount(bins, weights=d_lin, minlength=n_bins)
        for m in range(b_size):
            bm = int(bins[m])
            rem_all_a = total_a - float(a_quad[m])
            rem_all_d = total_d - float(d_lin[m])
            g_global = (
                float(np.clip(
                    (rem_all_d + prior_strength * prior_gamma) / (rem_all_a + prior_strength),
                    0.0, 1.0,
                ))
                if (rem_all_a + prior_strength) > eps else prior_gamma
            )
            rem_bin_a = float(bin_a[bm]) - float(a_quad[m])
            rem_bin_d = float(bin_d[bm]) - float(d_lin[m])
            denom = rem_bin_a + prior_strength
            gammas[m] = (
                float(np.clip((rem_bin_d + prior_strength * g_global) / denom, 0.0, 1.0))
                if denom > eps else g_global
            )
    else:
        run_all_a = 0.0
        run_all_d = 0.0
        run_bin_a = np.zeros(n_bins, dtype=np.float64)
        run_bin_d = np.zeros(n_bins, dtype=np.float64)
        for m in range(b_size):
            bm = int(bins[m])
            g_global = (
                float(np.clip(
                    (run_all_d + prior_strength * prior_gamma) / (run_all_a + prior_strength),
                    0.0, 1.0,
                ))
                if (run_all_a + prior_strength) > eps else prior_gamma
            )
            denom = float(run_bin_a[bm]) + prior_strength
            gammas[m] = (
                float(np.clip((float(run_bin_d[bm]) + prior_strength * g_global) / denom, 0.0, 1.0))
                if denom > eps else g_global
            )
            run_all_a += float(a_quad[m])
            run_all_d += float(d_lin[m])
            run_bin_a[bm] += float(a_quad[m])
            run_bin_d[bm] += float(d_lin[m])

    advantages = r - gammas[:, None] * b_sn
    occupied = bin_counts[bin_counts > 0]
    small_batch = bool(b_size < 16 or (len(occupied) > 0 and int(occupied.min()) < 4))
    return {
        'advantages': advantages,
        'gammas': gammas,
        'gini': gini,
        'bins': bins,
        'a_quad': a_quad,
        'd_lin': d_lin,
        'bin_counts': bin_counts,
        'mode': mode,
        'small_batch_warning': small_batch,
        'boundary_note': (
            'Estimation variance adds E[(gamma_hat - gamma*)^2] * E[||h||^2] to MSE; '
            'small batches benefit from higher prior_strength or direct Inclusion-PG on '
            'sparse deterministic rewards.'
        ),
    }


def exhaustive_inclusion_audit(
    probs: np.ndarray,
    rewards: np.ndarray,
    score_gram: np.ndarray,
    group_size: int,
    *,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Enumerate all K^G tuples (K^G <= 16384) to verify exact bias and full-parameter MSE.

    Compares Inclusion-PG (enumerated & closed-form analytical) against REINFORCE, RLOO,
    SN-RLOO, OracleGamma-SN, and OracleGamma-RLOO under any symmetric PSD score Gram matrix.
    """
    p = _validate_simplex(probs)
    if p.ndim != 1:
        raise ValueError('probs must be 1D')
    k = len(p)
    w = np.asarray(rewards, dtype=np.float64)
    if w.shape != (k,) or not np.isfinite(w).all():
        raise ValueError('rewards must be finite 1D array of length K')
    gram = _validate_score_gram(score_gram, k)
    if type(group_size) is not int or group_size < 2:
        raise ValueError('group_size must be an integer >= 2')
    if k ** group_size > 16384:
        raise ValueError(f'exhaustive audit limited to K**G <= 16384, got {k ** group_size}')

    q = single_inclusion_prob(p, group_size)
    target_coeff = p * w  # True gradient is sum_a (p_a * R_a) * s_a
    diag_gram = np.maximum(np.diag(gram), 0.0)
    names = ('inclusion_pg', 'reinforce', 'rloo', 'sn_rloo')
    mean_coeff = {name: np.zeros(k, dtype=np.float64) for name in names}
    mse_acc = {name: 0.0 for name in names}
    a_sn = d_sn = a_rloo = d_rloo = 0.0

    for tup in itertools.product(range(k), repeat=group_size):
        act = np.asarray(tup, dtype=np.int64)
        prob_tup = float(np.prod(p[act]))
        if prob_tup == 0.0:
            continue
        rew = w[act]
        counts = np.bincount(act, minlength=k)
        present = counts > 0

        # Coefficients c_a such that g_hat = sum_a c_a * s_a
        c_inc = np.where(present & (q > 0.0), (p * w) / np.where(q > 0.0, q, 1.0), 0.0)
        c_rf = np.bincount(act, weights=rew, minlength=k) / float(group_size)

        tot_r = float(rew.sum())
        b_rloo = (tot_r - rew) / float(group_size - 1)
        h_rloo = np.bincount(act, weights=b_rloo, minlength=k) / float(group_size)
        c_rloo = c_rf - h_rloo

        wa = diag_gram[act]
        w_sum = float(wa.sum()) - wa
        wr_sum = float(np.dot(wa, rew)) - wa * rew
        b_sn = np.where(w_sum > eps, wr_sum / np.maximum(w_sum, eps), 0.0)
        h_sn = np.bincount(act, weights=b_sn, minlength=k) / float(group_size)
        c_sn = c_rf - h_sn

        coeffs = {
            'inclusion_pg': c_inc,
            'reinforce': c_rf,
            'rloo': c_rloo,
            'sn_rloo': c_sn,
        }
        for name, vec in coeffs.items():
            mean_coeff[name] += prob_tup * vec
            diff = vec - target_coeff
            mse_acc[name] += prob_tup * float(diff @ gram @ diff)

        a_sn += prob_tup * float(h_sn @ gram @ h_sn)
        d_sn += prob_tup * float((c_rf - target_coeff) @ gram @ h_sn)
        a_rloo += prob_tup * float(h_rloo @ gram @ h_rloo)
        d_rloo += prob_tup * float((c_rf - target_coeff) @ gram @ h_rloo)

    gamma_sn = float(np.clip(d_sn / a_sn, 0.0, 1.0)) if a_sn > 1e-15 else 0.0
    mse_oracle_sn = max(0.0, mse_acc['reinforce'] - 2.0 * gamma_sn * d_sn + (gamma_sn ** 2) * a_sn)
    gamma_rloo = float(np.clip(d_rloo / a_rloo, 0.0, 1.0)) if a_rloo > 1e-15 else 0.0
    mse_oracle_rloo = max(
        0.0, mse_acc['reinforce'] - 2.0 * gamma_rloo * d_rloo + (gamma_rloo ** 2) * a_rloo,
    )

    ana_mse = exact_inclusion_pg_mse(p, w, gram, group_size)
    estimators: dict[str, dict[str, float]] = {}
    for name in names:
        bias_vec = mean_coeff[name] - target_coeff
        bias_sq = max(0.0, float(bias_vec @ gram @ bias_vec))
        mse = max(0.0, mse_acc[name])
        estimators[name] = {
            'bias_norm': float(math.sqrt(bias_sq)),
            'variance': float(max(0.0, mse - bias_sq)),
            'mse': float(mse),
        }
    estimators['oracle_gamma_sn'] = {
        'bias_norm': 0.0,
        'variance': float(mse_oracle_sn),
        'mse': float(mse_oracle_sn),
        'gamma_star': gamma_sn,
    }
    estimators['oracle_gamma_rloo'] = {
        'bias_norm': 0.0,
        'variance': float(mse_oracle_rloo),
        'mse': float(mse_oracle_rloo),
        'gamma_star': gamma_rloo,
    }
    return {
        'num_tuples': int(k ** group_size),
        'analytical_inclusion_pg_mse': ana_mse,
        'analytical_vs_enum_error': abs(ana_mse - estimators['inclusion_pg']['mse']),
        'estimators': estimators,
    }


def stochastic_reward_boundary_audit(
    probs: np.ndarray,
    reward_means: np.ndarray,
    reward_stds: np.ndarray,
    score_gram: np.ndarray,
    group_size: int,
) -> dict[str, Any]:
    """Quantify failure boundary where stochastic reward noise degrades Inclusion-PG vs RLOO.

    Computes exact signal MSE + stochastic reward noise MSE for Inclusion-PG (equal distribution)
    and REINFORCE, demonstrating when dense reward noise or constant offsets erode Inclusion-PG.
    """
    p = _validate_simplex(probs)
    mu = np.asarray(reward_means, dtype=np.float64)
    sd = np.asarray(reward_stds, dtype=np.float64)
    if p.ndim != 1 or mu.shape != p.shape or sd.shape != p.shape:
        raise ValueError('probs, reward_means, and reward_stds must be matching 1D arrays')
    if not (np.isfinite(mu).all() and np.isfinite(sd).all()) or (sd < 0.0).any():
        raise ValueError('reward_means must be finite and reward_stds non-negative')
    gram = _validate_score_gram(score_gram, len(p))
    if type(group_size) is not int or group_size < 2:
        raise ValueError('group_size must be >= 2')

    q = single_inclusion_prob(p, group_size)
    sig_inc = exact_inclusion_pg_mse(p, mu, gram, group_size)
    diag_k = np.maximum(np.diag(gram), 0.0)

    # Exact E[1[N_a > 0] / N_a] for N_a ~ Binomial(G, p_a)
    noise_inc = 0.0
    for a in range(len(p)):
        pa = float(p[a])
        if pa <= 0.0 or sd[a] == 0.0 or q[a] <= 0.0:
            continue
        inv_n_exp = 0.0
        if pa >= 1.0:
            inv_n_exp = 1.0 / float(group_size)
        else:
            log_p = math.log(pa)
            log_q = math.log1p(-pa)
            lg_g = math.lgamma(group_size + 1)
            for m in range(1, group_size + 1):
                lp = (
                    lg_g - math.lgamma(m + 1) - math.lgamma(group_size - m + 1)
                    + m * log_p + (group_size - m) * log_q
                )
                inv_n_exp += math.exp(lp) / float(m)
        noise_inc += ((pa / float(q[a])) ** 2) * (float(sd[a]) ** 2) * float(diag_k[a]) * inv_n_exp

    # Exact REINFORCE MSE = (1/G) * (E[||R s||^2] - ||E[R s]||^2) + (1/G) E[sigma_A^2 ||s_A||^2]
    target = p * mu
    sig_rf = max(0.0, (float(np.sum(p * (mu ** 2) * diag_k)) - float(target @ gram @ target))) / (
        float(group_size)
    )
    noise_rf = float(np.sum(p * (sd ** 2) * diag_k)) / float(group_size)

    # Exact RLOO MSE (shift-invariant; includes swapped-pair ||grad J||^2 / (G*(G-1)) term)
    mean_r = float(np.dot(p, mu))
    centered = mu - mean_r
    c_target = p * centered
    grad_sq = max(0.0, float(c_target @ gram @ c_target))
    var_r_total = float(np.dot(p, centered ** 2) + np.dot(p, sd ** 2))
    e_norm_sq = float(np.dot(p, diag_k))
    rloo_mse = (
        max(0.0, float(np.sum(p * (centered ** 2) * diag_k)) - grad_sq)
        + float(np.sum(p * (sd ** 2) * diag_k))
        + (var_r_total * e_norm_sq + grad_sq) / float(group_size - 1)
    ) / float(group_size)

    inc_total = sig_inc + noise_inc
    rf_total = sig_rf + noise_rf
    return {
        'inclusion_pg_signal_mse': float(sig_inc),
        'inclusion_pg_noise_mse': float(noise_inc),
        'inclusion_pg_total_mse': float(inc_total),
        'reinforce_total_mse': float(rf_total),
        'rloo_total_mse': float(rloo_mse),
        'inclusion_loses_to_rloo': bool(inc_total > rloo_mse),
        'boundary_note': (
            'Inclusion-PG relies on sparse zero-reward non-targets; dense constant shifts or '
            'high reward noise on non-target actions inflate MSE relative to baseline-subtracted '
            'RLOO/SN-RLOO.'
        ),
    }


def tiny_prob_regime_audit(p_y: float, group_size: int) -> dict[str, float | bool | str]:
    """Quantify open-ended tiny-p_y boundary where q_y ~= G * p_y and gain vanishes."""
    py = float(p_y)
    if not (math.isfinite(py) and 0.0 < py < 1.0):
        raise ValueError('p_y must lie in open (0, 1)')
    if type(group_size) is not int or group_size < 2:
        raise ValueError('group_size must be >= 2')

    qy = float(single_inclusion_prob(np.array([py]), group_size)[0])
    # Ratio MSE(Inclusion-PG) / MSE(REINFORCE) = G * p_y * (1 - p_y)^(G - 1) / q_y
    ratio = (float(group_size) * py * math.exp((group_size - 1) * math.log1p(-py))) / qy
    reduction_pct = max(0.0, (1.0 - ratio) * 100.0)
    return {
        'p_y': py,
        'group_size': float(group_size),
        'q_y': qy,
        'gp_y': float(group_size) * py,
        'q_over_gp': qy / (float(group_size) * py),
        'mse_ratio_vs_reinforce': float(ratio),
        'variance_reduction_pct': float(reduction_pct),
        'vanishing_gain_regime': bool(reduction_pct < 1.0),
        'boundary_note': (
            'In open-ended sequence spaces where p_y << 1/G, q_y ~= G * p_y so Inclusion-PG '
            'gracefully reduces to REINFORCE with O(G * p_y) variance reduction.'
        ),
    }

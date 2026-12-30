"""Exact-oracle gated policy-gradient estimators, closed-form SN-RLOO, and unified dispatcher."""
from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from video_verifier_kit.inclusion_pg import inclusion_pg_weights, shifted_inclusion_pg_weights


def _validate_probs(probs: np.ndarray) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim < 1 or p.shape[-1] < 1 or not np.isfinite(p).all():
        raise ValueError('probs must be a finite array with at least one action')
    if (p < -1e-12).any():
        raise ValueError('probs must be non-negative')
    p = np.maximum(p, 0.0)
    if not np.allclose(p.sum(axis=-1), 1.0, atol=1e-6, rtol=0.0):
        raise ValueError('probs must sum to 1 along the last axis')
    return p


def _validate_rewards(rewards: np.ndarray, *, min_group: int = 1) -> np.ndarray:
    r = np.asarray(rewards, dtype=np.float64)
    if r.ndim < 1 or r.shape[-1] < min_group or not np.isfinite(r).all():
        raise ValueError(f'rewards must be finite with group size >= {min_group}')
    return r


def _validate_actions_and_broadcast_probs(
    probs: np.ndarray,
    actions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    p = _validate_probs(probs)
    a = np.asarray(actions)
    if a.ndim < 1 or not np.issubdtype(a.dtype, np.integer):
        raise ValueError('actions must be a non-empty integer array')
    a_int = a.astype(np.int64, copy=False)
    num_actions = p.shape[-1]
    if (a_int < 0).any() or (a_int >= num_actions).any():
        raise ValueError('actions out of range [0, K)')
    if p.ndim == 1:
        p_bcast = np.broadcast_to(p, (*a_int.shape[:-1], num_actions))
    else:
        try:
            batch_shape = np.broadcast_shapes(p.shape[:-1], a_int.shape[:-1])
        except ValueError as exc:
            raise ValueError('incompatible probs and actions batch shapes') from exc
        p_bcast = np.broadcast_to(p, (*batch_shape, num_actions))
        a_int = np.broadcast_to(a_int, (*batch_shape, a_int.shape[-1]))
    return p_bcast, a_int


def _peak_split_all_norms(p: np.ndarray) -> np.ndarray:
    """Numerically stable ||e_a - pi||_2^2 for all actions, guaranteed >= 0 even at 1 - 1e-15."""
    idx = np.argmax(p, axis=-1, keepdims=True)
    peak = np.take_along_axis(p, idx, axis=-1)
    masked = p.copy()
    np.put_along_axis(masked, idx, 0.0, axis=-1)
    tail = np.sum(masked * masked, axis=-1, keepdims=True)
    rest = np.sum(masked, axis=-1, keepdims=True)
    one_minus_peak = np.where(peak > 0.5, rest, 1.0 - peak)
    # For non-peak actions p_a <= 0.5, so (1 - 2*p_a), peak^2, and tail are all non-negative
    vals = np.maximum((1.0 - 2.0 * p) + peak * peak + tail, 0.0)
    peak_val = one_minus_peak * one_minus_peak + tail
    np.put_along_axis(vals, idx, peak_val, axis=-1)
    return vals


def score_norm_sq(probs: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Peak-splitting numerically stable squared logit score norm ||e_a - pi||_2^2 >= 0."""
    p_bcast, a_bcast = _validate_actions_and_broadcast_probs(probs, actions)
    all_norms = _peak_split_all_norms(p_bcast)
    return np.take_along_axis(all_norms, a_bcast, axis=-1)


def grpo_advantages(rewards: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Standard group std-normalized GRPO advantages along the last axis."""
    r = _validate_rewards(rewards, min_group=1)
    mu = r.mean(axis=-1, keepdims=True)
    sd = r.std(axis=-1, keepdims=True)
    return np.where(sd > eps, (r - mu) / (sd + eps), 0.0)


def dr_grpo_advantages(rewards: np.ndarray) -> np.ndarray:
    """Variance-free mean-centered Dr.GRPO advantages along the last axis."""
    r = _validate_rewards(rewards, min_group=1)
    return r - r.mean(axis=-1, keepdims=True)


def rloo_advantages(rewards: np.ndarray) -> np.ndarray:
    """Strictly unbiased Leave-One-Out (RLOO) baseline advantages along the last axis."""
    r = _validate_rewards(rewards, min_group=2)
    g = r.shape[-1]
    total = r.sum(axis=-1, keepdims=True)
    loo_mean = (total - r) / float(g - 1)
    return r - loo_mean


def naive_gate_decomp_advantages(gates: np.ndarray, qualities: np.ndarray) -> np.ndarray:
    """Leave-one-out gate/quality decomposition (algebraically identical to RLOO on g * s)."""
    g = _validate_rewards(gates, min_group=2)
    s = _validate_rewards(qualities, min_group=2)
    if g.shape != s.shape:
        raise ValueError('gates and qualities must have identical shape')
    r = g * s
    n = r.shape[-1]
    p_loo = (g.sum(axis=-1, keepdims=True) - g) / float(n - 1)
    pass_cnt_loo = g.sum(axis=-1, keepdims=True) - g
    pass_sum_loo = r.sum(axis=-1, keepdims=True) - r
    mu_loo = np.where(pass_cnt_loo > 0.0, pass_sum_loo / np.maximum(pass_cnt_loo, 1.0), 0.0)
    return mu_loo * (g - p_loo) + g * (s - mu_loo)


def sn_rloo_advantages(
    rewards: np.ndarray,
    probs: np.ndarray,
    actions: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Closed-form strictly unbiased Score-Norm Optimal LOO (SN-RLOO) advantages.

    Weights each leave-one-out reward by its exact peak-split softmax score norm squared
    ||e_{a_j} - pi||_2^2 with zero extra backward passes.
    """
    r = _validate_rewards(rewards, min_group=2)
    w = score_norm_sq(probs, actions)
    if w.shape != r.shape:
        try:
            r, w = np.broadcast_arrays(r, w)
        except ValueError as exc:
            raise ValueError('rewards shape incompatible with probs/actions') from exc
    w_sum = w.sum(axis=-1, keepdims=True) - w
    wr_sum = (w * r).sum(axis=-1, keepdims=True) - w * r
    baseline = np.where(w_sum > eps, wr_sum / np.maximum(w_sum, eps), 0.0)
    return r - baseline


def compute_advantages(
    method: str,
    rewards: np.ndarray,
    *,
    probs: np.ndarray | None = None,
    actions: np.ndarray | None = None,
    gates: np.ndarray | None = None,
    qualities: np.ndarray | None = None,
    eps: float = 1e-8,
    distribution: str = 'equal',
    shift: float | np.ndarray = 0.0,
    proposal_probs: np.ndarray | None = None,
) -> np.ndarray:
    """Unified advantage dispatcher supporting all group PG methods including 'inclusion_pg'.

    All returned advantages follow the mean-form convention: g_hat = (1/G) sum_i A_i * score(a_i).
    """
    key = method.strip().lower().replace('-', '_').replace('.', '_')
    if key == 'reinforce':
        return _validate_rewards(rewards, min_group=1).copy()
    if key == 'grpo':
        return grpo_advantages(rewards, eps=eps)
    if key == 'dr_grpo':
        return dr_grpo_advantages(rewards)
    if key == 'rloo':
        return rloo_advantages(rewards)
    if key == 'naive_gate_decomp':
        if gates is None or qualities is None:
            raise ValueError('naive_gate_decomp requires gates and qualities')
        return naive_gate_decomp_advantages(gates, qualities)
    if key == 'sn_rloo':
        if probs is None or actions is None:
            raise ValueError('sn_rloo requires probs and actions')
        return sn_rloo_advantages(rewards, probs, actions, eps=min(eps, 1e-12))
    if key in ('shifted_inclusion_pg', 'tilted_inclusion_pg'):
        if probs is None or actions is None:
            raise ValueError(f'{key} requires probs and actions')
        return shifted_inclusion_pg_weights(
            probs, rewards, actions, proposal_probs=proposal_probs, shift=shift,
            distribution=distribution, scale_by_group_size=True,
        )
    if key == 'inclusion_pg':
        if probs is None or actions is None:
            raise ValueError('inclusion_pg requires probs and actions')
        return inclusion_pg_weights(
            probs, rewards, actions, distribution=distribution, scale_by_group_size=True,
        )
    raise ValueError(f'unsupported advantage method: {method}')


def opt_logit_baseline(probs: np.ndarray, action_rewards: np.ndarray) -> float:
    """Exact theoretical variance-minimizing baseline under the logit-space score norm."""
    p = _validate_probs(probs)
    if p.ndim != 1:
        raise ValueError('opt_logit_baseline expects 1D probs')
    r = _validate_rewards(action_rewards, min_group=1)
    if r.shape != p.shape:
        raise ValueError('action_rewards shape must match probs')
    norms = score_norm_sq(p, np.arange(len(p)))
    denom = float(np.sum(p * norms))
    return float(np.sum(p * r * norms) / denom) if denom > 0.0 else 0.0


def exact_discrete_pg_audit(
    probs: np.ndarray,
    action_rewards: np.ndarray,
    group_size: int,
) -> dict[str, Any]:
    """Enumerate all K^G tuples to compute exact mean, bias, and trace variance vs oracle."""
    p = _validate_probs(probs)
    if p.ndim != 1:
        raise ValueError('exact_discrete_pg_audit expects 1D probs')
    r = _validate_rewards(action_rewards, min_group=1)
    if r.shape != p.shape:
        raise ValueError('action_rewards shape must match probs')
    if type(group_size) is not int or group_size < 2:
        raise ValueError('group_size must be an integer >= 2')
    k = len(p)
    if k ** group_size > 100_000:
        raise ValueError('exact enumeration limited to K**G <= 100000')
    eye = np.eye(k, dtype=np.float64)
    scores = eye - p[None, :]
    oracle = np.sum((p * r)[:, None] * scores, axis=0)

    b_opt = opt_logit_baseline(p, r)
    means = {name: np.zeros(k, dtype=np.float64) for name in (
        'reinforce', 'grpo', 'dr_grpo', 'rloo', 'sn_rloo', 'opt_logit', 'inclusion_pg',
    )}
    sq_norms = {name: 0.0 for name in means}

    for tup in itertools.product(range(k), repeat=group_size):
        act = np.asarray(tup, dtype=np.int64)
        prob_tup = float(np.prod(p[act]))
        rew = r[act]
        sc = scores[act]
        ests = {
            'reinforce': (rew[:, None] * sc).mean(axis=0),
            'grpo': (grpo_advantages(rew)[:, None] * sc).mean(axis=0),
            'dr_grpo': (dr_grpo_advantages(rew)[:, None] * sc).mean(axis=0),
            'rloo': (rloo_advantages(rew)[:, None] * sc).mean(axis=0),
            'sn_rloo': (sn_rloo_advantages(rew, p, act)[:, None] * sc).mean(axis=0),
            'opt_logit': (((rew - b_opt)[:, None]) * sc).mean(axis=0),
            'inclusion_pg': (
                compute_advantages('inclusion_pg', rew, probs=p, actions=act)[:, None] * sc
            ).mean(axis=0),
        }
        for name, vec in ests.items():
            means[name] += prob_tup * vec
            sq_norms[name] += prob_tup * float(np.dot(vec, vec))

    out: dict[str, Any] = {'oracle_norm': float(np.linalg.norm(oracle)), 'estimators': {}}
    for name, mean_vec in means.items():
        bias_vec = mean_vec - oracle
        bias_sq = float(np.dot(bias_vec, bias_vec))
        var = max(0.0, sq_norms[name] - float(np.dot(mean_vec, mean_vec)))
        out['estimators'][name] = {
            'bias_norm': float(np.sqrt(bias_sq)),
            'variance': float(var),
            'mse': float(var + bias_sq),
        }
    return out

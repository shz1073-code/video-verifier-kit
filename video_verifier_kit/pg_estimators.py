"""Exact-oracle gated policy-gradient estimators and closed-form SN-RLOO."""
from __future__ import annotations

import itertools
from typing import Any

import numpy as np


def score_norm_sq(probs: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Closed-form squared logit score norm ||e_a - pi||_2^2 = 1 - 2*pi_a + ||pi||_2^2."""
    p = np.asarray(probs, dtype=np.float64)
    a = np.asarray(actions, dtype=np.int64)
    if p.ndim == 1:
        p_norm2 = float(np.dot(p, p))
        return 1.0 - 2.0 * p[a] + p_norm2
    p_norm2 = np.sum(p * p, axis=-1, keepdims=True)
    picked = np.take_along_axis(p, a, axis=-1)
    return 1.0 - 2.0 * picked + p_norm2


def grpo_advantages(rewards: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Standard group std-normalized GRPO advantages along the last axis."""
    r = np.asarray(rewards, dtype=np.float64)
    mu = r.mean(axis=-1, keepdims=True)
    sd = r.std(axis=-1, keepdims=True)
    return np.where(sd > eps, (r - mu) / (sd + eps), 0.0)


def dr_grpo_advantages(rewards: np.ndarray) -> np.ndarray:
    """Variance-free mean-centered Dr.GRPO advantages along the last axis."""
    r = np.asarray(rewards, dtype=np.float64)
    return r - r.mean(axis=-1, keepdims=True)


def rloo_advantages(rewards: np.ndarray) -> np.ndarray:
    """Strictly unbiased Leave-One-Out (RLOO) baseline advantages along the last axis."""
    r = np.asarray(rewards, dtype=np.float64)
    g = r.shape[-1]
    if g < 2:
        raise ValueError('group size must be >= 2')
    total = r.sum(axis=-1, keepdims=True)
    loo_mean = (total - r) / float(g - 1)
    return r - loo_mean


def naive_gate_decomp_advantages(gates: np.ndarray, qualities: np.ndarray) -> np.ndarray:
    """Leave-one-out gate/quality decomposition (algebraically identical to RLOO on g * s)."""
    g = np.asarray(gates, dtype=np.float64)
    s = np.asarray(qualities, dtype=np.float64)
    r = g * s
    n = r.shape[-1]
    if n < 2:
        raise ValueError('group size must be >= 2')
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

    Weights each leave-one-out reward by its exact closed-form softmax score norm squared
    ||e_{a_j} - pi||_2^2 = 1 - 2*pi_{a_j} + ||pi||_2^2 with zero extra backward passes.
    """
    r = np.asarray(rewards, dtype=np.float64)
    if r.shape[-1] < 2:
        raise ValueError('group size must be >= 2')
    w = score_norm_sq(probs, actions)
    w_sum = w.sum(axis=-1, keepdims=True) - w
    wr_sum = (w * r).sum(axis=-1, keepdims=True) - w * r
    baseline = np.where(w_sum > eps, wr_sum / np.maximum(w_sum, eps), 0.0)
    return r - baseline


def opt_logit_baseline(probs: np.ndarray, action_rewards: np.ndarray) -> float:
    """Exact theoretical variance-minimizing baseline under the logit-space score norm."""
    p = np.asarray(probs, dtype=np.float64)
    r = np.asarray(action_rewards, dtype=np.float64)
    norms = score_norm_sq(p, np.arange(len(p)))
    denom = float(np.sum(p * norms))
    return float(np.sum(p * r * norms) / denom) if denom > 0.0 else 0.0


def exact_discrete_pg_audit(
    probs: np.ndarray,
    action_rewards: np.ndarray,
    group_size: int,
) -> dict[str, Any]:
    """Enumerate all K^G tuples to compute exact mean, bias, and trace variance vs oracle."""
    p = np.asarray(probs, dtype=np.float64)
    r = np.asarray(action_rewards, dtype=np.float64)
    k = len(p)
    if k ** group_size > 100_000:
        raise ValueError('exact enumeration limited to K**G <= 100000')
    eye = np.eye(k, dtype=np.float64)
    scores = eye - p[None, :]
    oracle = np.sum((p * r)[:, None] * scores, axis=0)

    b_opt = opt_logit_baseline(p, r)
    means = {name: np.zeros(k, dtype=np.float64) for name in (
        'reinforce', 'grpo', 'dr_grpo', 'rloo', 'sn_rloo', 'opt_logit'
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

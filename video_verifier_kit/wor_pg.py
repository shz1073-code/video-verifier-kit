"""Plackett-Luce subset integration and ranked Gumbel threshold score weights."""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np

from video_verifier_kit.inclusion_pg import _complement, _policy, _proposal, _state_shift


def _size(k: int, g: int) -> None:
    if type(g) is not int or not 1 <= g <= k:
        raise ValueError('require integer 1 <= group_size <= K')


def _support(pi: np.ndarray) -> None:
    if np.any(pi <= 0):
        raise ValueError('proposal must have full support')


@lru_cache(maxsize=80)
def _level(k: int, g: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Indices for all incoming edges at depth g of the subset lattice."""
    parents = {s: i for i, s in enumerate(combinations(range(k), g - 1))}
    sets = list(combinations(range(k), g))
    prev = [[parents[s[:i] + s[i + 1:]] for i in range(g)] for s in sets]
    mask = np.ones((len(parents), k))
    for s, j in parents.items():
        mask[j, list(s)] = 0.
    return np.array(prev), np.array(sets), mask


def _law(pi: np.ndarray, g: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = pi.shape[-1]
    _size(k, g)
    _support(pi)
    if k > 12:
        raise ValueError('exact WOR requires K <= 12, use Gumbel weights for larger K')
    if g == k:
        return np.ones((*pi.shape[:-1], 1)), np.ones((1, k)), np.ones_like(pi)
    mass = np.ones((*pi.shape[:-1], 1))
    for j in range(1, g + 1):
        prev, add, mask = _level(k, j)
        # Sum the unchosen probabilities directly, even if the head rounds to 1.
        remaining = pi @ mask.T
        mass = (mass[..., prev] * (pi[..., add] / remaining[..., prev])).sum(-1)
    mass /= mass.sum(-1, keepdims=True)
    indicators = 1. - _level(k, g + 1)[2]
    q = mass @ indicators
    if np.any(q <= 0):
        raise FloatingPointError('WOR marginal underflow')
    return mass, indicators, q


def wor_inclusion_probs(
    proposal_probs: np.ndarray, group_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact (..., K) and (..., K, K) inclusions via positive subset DP, K <= 12."""
    mass, ind, q = _law(_policy(proposal_probs), group_size)
    pair = ind.T @ (mass[..., None] * ind)
    i = np.arange(q.shape[-1])
    pair[..., i, i] = q
    return q, pair


def _risk(
    probs: np.ndarray, rewards: np.ndarray, gram: np.ndarray | None,
    group_size: int, proposal_probs: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    p = _policy(probs)
    r = np.asarray(rewards, dtype=float)
    if r.shape != p.shape or not np.isfinite(r).all():
        raise ValueError('expected finite all-action rewards matching probs')
    mass, ind, q = _law(_proposal(p, proposal_probs), group_size)
    k = p.shape[-1]
    if gram is None:
        score = np.eye(k) - p[..., None, :]
        i = np.arange(k)
        score[..., i, i] = _complement(p)
        kernel = score @ score.swapaxes(-1, -2)
    else:
        kernel = np.asarray(gram, dtype=float)
        if kernel.shape != (*p.shape, k) or not np.isfinite(kernel).all():
            raise ValueError('invalid score Gram')
        if not np.allclose(kernel, kernel.swapaxes(-1, -2), atol=1e-9, rtol=1e-7):
            raise ValueError('expected symmetric score Gram')
    # Form centered products directly. Never subtract two near-unit joint moments.
    with np.errstate(over='raise', invalid='raise'):
        miss = mass @ (1 - ind)
        # Cancel target and inclusion probabilities first in the subnormal tail.
        hit = (p / q) * miss if np.any(q < np.finfo(float).tiny) else p * (miss / q)
        err = np.where(ind, hit[..., None, :], -p[..., None, :])
        weighted = err * np.sqrt(mass)[..., None]
        return (weighted.swapaxes(-1, -2) @ weighted) * kernel, r


def exact_wor_ht_mse(
    probs: np.ndarray, rewards: np.ndarray, gram: np.ndarray, group_size: int, *,
    proposal_probs: np.ndarray | None = None, shift: float | np.ndarray = 0.,
) -> float | np.ndarray:
    """Full-parameter risk for a score Gram (Gram @ p = 0) and all-action rewards."""
    m, r = _risk(probs, rewards, gram, group_size, proposal_probs)
    d = r - _state_shift(shift, r.shape[:-1])
    risk = np.maximum(np.einsum('...i,...ij,...j->...', d, m, d), 0.)
    if not np.isfinite(risk).all():
        raise FloatingPointError('non-finite risk')
    return float(risk) if risk.ndim == 0 else risk


def optimal_wor_shift(
    probs: np.ndarray, rewards: np.ndarray, group_size: int, *,
    proposal_probs: np.ndarray | None = None, gram: np.ndarray | None = None,
) -> float | np.ndarray:
    """Minimize exact risk in logit or supplied score space. Break flat ties at zero."""
    m, r = _risk(probs, rewards, gram, group_size, proposal_probs)
    v = m.sum(-2)
    a = v.sum(-1)
    b = (v * r).sum(-1)
    shift = np.divide(b, a, out=np.zeros_like(a), where=a > 0)
    return float(shift) if shift.ndim == 0 else shift


def _slots(rewards: np.ndarray, actions: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(actions)
    r = np.asarray(rewards, dtype=float)
    if a.ndim < 1 or a.dtype.kind not in 'iu' or np.any(a < 0) or np.any(a >= k):
        raise ValueError('expected integer action IDs in [0,K)')
    if r.shape != a.shape or not np.isfinite(r).all():
        raise ValueError('expected finite sampled rewards matching actions')
    g = a.shape[-1]
    _size(k, g)
    if g <= 12:
        duplicate = np.any(np.diff(np.sort(a, axis=-1), axis=-1) == 0)
    else:
        duplicate = any(len(set(row)) != g for row in a.reshape(-1, g))
    if duplicate:
        raise ValueError('WOR actions must be distinct')
    return a, r


def _gather(p: np.ndarray, a: np.ndarray) -> np.ndarray:
    if p.ndim == 1:
        return p[a]
    if p.shape[:-1] != a.shape[:-1]:
        raise ValueError('expected matching batch dimensions or one shared policy')
    return np.take_along_axis(p, a, axis=-1)


def wor_ht_pg_weights(
    probs: np.ndarray, rewards: np.ndarray, actions: np.ndarray, *,
    proposal_probs: np.ndarray | None = None, shift: float | np.ndarray = 0.,
) -> np.ndarray:
    """Detached sum-form HT weights for sampled rewards of shape (..., G)."""
    p = _policy(probs)
    a, r = _slots(rewards, actions, p.shape[-1])
    _, _, q = _law(_proposal(p, proposal_probs), a.shape[-1])
    with np.errstate(over='raise', invalid='raise'):
        return _gather(p / q, a) * (r - _state_shift(shift, a.shape[:-1]))


def gumbel_topk_sample(
    proposal_probs: np.ndarray, group_size: int, rng: np.random.Generator,
) -> tuple[np.ndarray, float | np.ndarray]:
    """Full-vector PL sampler, descending rank and first excluded key (-inf if G=K)."""
    pi = _policy(proposal_probs)
    _support(pi)
    g = group_size
    k = pi.shape[-1]
    _size(k, g)
    keys = np.log(pi) + rng.gumbel(size=pi.shape)
    ids = np.argpartition(-keys, min(g, k - 1), axis=-1)[..., :g + 1]
    ranked = np.argsort(-np.take_along_axis(keys, ids, axis=-1), axis=-1)
    ids = np.take_along_axis(ids, ranked, axis=-1)
    threshold = np.full(pi.shape[:-1], -np.inf)
    if g < k:
        threshold = np.take_along_axis(keys, ids[..., g:], axis=-1)[..., 0]
    return ids[..., :g], float(threshold) if threshold.ndim == 0 else threshold


def _peer_sum(x: np.ndarray) -> np.ndarray:
    """Exclusive prefix and suffix sums, retaining small peers of dominant entries."""
    zero = np.zeros_like(x[..., :1])
    left = np.concatenate((zero, np.cumsum(x[..., :-1], axis=-1)), axis=-1)
    right = np.concatenate((np.cumsum(x[..., :0:-1], axis=-1)[..., ::-1], zero), axis=-1)
    return left + right


def gumbel_topk_rb_weights(
    probs: np.ndarray, rewards: np.ndarray, actions: np.ndarray, kappa: float | np.ndarray, *,
    proposal_probs: np.ndarray | None = None, baseline: str | float | np.ndarray = 'loo_optimal',
) -> np.ndarray:
    """O(G) detached weights from ranked actions, sampled rewards and first excluded key.

    Pass normalized arrays on the same scale as the keys. Only selected entries are
    read. 'loo_optimal' minimizes a peer surrogate and includes the PL selection
    correction. See docs/WOR_GUMBEL_PG.md for the proof and the ordering requirement.
    """
    p = np.asarray(probs)
    pi = p if proposal_probs is None else np.asarray(proposal_probs)
    if not p.ndim or not pi.ndim or p.shape[-1] != pi.shape[-1]:
        raise ValueError('expected policy and proposal with same support size')
    k = p.shape[-1]
    a, r = _slots(rewards, actions, k)
    target = _gather(p, a).astype(float)
    prop = _gather(pi, a).astype(float)
    for v in (target, prop):
        if not np.isfinite(v).all() or np.any((v < 0) | (v > 1)):
            raise ValueError('invalid sampled probabilities')
    _support(prop)
    t = np.broadcast_to(np.asarray(kappa, dtype=float), a.shape[:-1])[..., None]
    census = a.shape[-1] == k
    if not (np.isneginf(t).all() if census else np.isfinite(t).all()):
        raise ValueError('expected finite threshold unless G=K, then -inf')
    with np.errstate(over='ignore', under='ignore'):
        z = np.log(prop) - t
        rate = np.exp(z)
        q = -np.expm1(-rate)
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        # For tiny rates, cancel the proposal on the log scale before exponentiation.
        ratio = target / np.where(q > 1e-15, q, 1.)
        small = (q <= 1e-15) & (target > 0)
        ratio[small] = np.exp(np.log(target[small]) - z[small])
        if not isinstance(baseline, str):
            return ratio * (r - _state_shift(baseline, a.shape[:-1]))
        if baseline != 'loo_optimal':
            raise ValueError("baseline must be numeric or 'loo_optimal'")
        if a.shape[-1] == 1:
            return ratio * r
        # Weighted peer squared loss for the own-logit derivative, importance adjusted.
        weight = (target / prop) * (1 - target) ** 2
        den = _peer_sum(weight)
        b = np.divide(_peer_sum(weight * r), den, out=np.zeros_like(den), where=den > 0)
        # B(U) is the peer baseline of the last selected item. The correction
        # cancels the change of peer distribution when a particular item is removed.
        return ratio * (r - b) + target * (b - b[..., -1:])

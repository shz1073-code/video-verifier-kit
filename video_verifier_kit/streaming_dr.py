"""Fixed-size 1-per-block PPS streaming doubly-robust gradient correction (pure NumPy)."""
from __future__ import annotations

from typing import Callable

import numpy as np


def pps_block_probs(scores: np.ndarray, floor: float = 0.02) -> np.ndarray:
    """Exact KKT probability-proportional-to-size block distribution p_i = max(floor, c * s_i)."""
    s = np.asarray(scores, dtype=np.float64)
    if (s.ndim != 1 or len(s) == 0 or np.any(s < 0.0) or not np.isfinite(s).all()
            or not np.isfinite(floor) or floor < 0.0 or floor * len(s) > 1.0 + 1e-12):
        raise ValueError('invalid PPS scores or floor')
    if floor * len(s) >= 1.0 - 1e-12:
        return np.full(len(s), 1.0 / len(s), dtype=np.float64)
    s_max = float(s.max())
    if s_max <= 0.0:
        return np.full(len(s), 1.0 / len(s), dtype=np.float64)
    s_norm = s / s_max
    p = np.full(len(s), floor, dtype=np.float64)
    free = np.ones(len(s), dtype=bool)
    while free.any():
        rem_mass = 1.0 - floor * int((~free).sum())
        free_sum = float(s_norm[free].sum())
        if free_sum <= 0.0 or not np.isfinite(rem_mass / free_sum):
            p[free] = rem_mass / int(free.sum())
            break
        scaled = s_norm[free] * (rem_mass / free_sum)
        if not np.isfinite(scaled).all():
            p[free] = rem_mass / int(free.sum())
            break
        p[free] = scaled
        low = free & (p < floor)
        if not low.any():
            break
        free[low] = False
        p[low] = floor
    if not np.isclose(p.sum(), 1.0, atol=1e-12, rtol=0.0):
        raise ArithmeticError('PPS normalization failed')
    return p


def dr_block_correction(
    cheap_grads: np.ndarray,
    true_grad_i: np.ndarray,
    chosen_idx: int,
    propensity: float,
) -> np.ndarray:
    """Strictly unbiased 1-per-block Horvitz-Thompson DR estimator: sum g_cheap + D_I / p_I."""
    c = np.asarray(cheap_grads, dtype=np.float64)
    t = np.asarray(true_grad_i, dtype=np.float64)
    if not (0.0 < propensity <= 1.0) or not (0 <= chosen_idx < len(c)):
        raise ValueError('invalid chosen_idx or propensity')
    return c.sum(axis=0) + (t - c[chosen_idx]) / float(propensity)


def exact_block_dr_mse(discrepancy_gram: np.ndarray, probs: np.ndarray) -> float:
    """Exact finite-block MSE: sum_i ||D_i||^2 / p_i - ||sum_i D_i||^2 (full cross-clip Gram)."""
    g = np.asarray(discrepancy_gram, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    if (g.shape != (len(p), len(p)) or (p <= 0.0).any()
            or not np.isclose(p.sum(), 1.0, atol=1e-12, rtol=0.0)):
        raise ValueError('invalid discrepancy Gram or block distribution')
    energy = float(np.sum(np.diag(g) / p))
    mse = energy - float(g.sum())
    if not np.isfinite(mse) or mse < -1e-10 * (1.0 + energy):
        raise ArithmeticError('indefinite discrepancy Gram matrix')
    return float(max(mse, 0.0))


class UniqueBudgetLedger:
    """Enforces disjoint pilot + sequential 1-per-block unique-label queries."""

    def __init__(
        self,
        pilot_indices: np.ndarray,
        blocks: list[np.ndarray],
        reveal: Callable[[int], int],
    ) -> None:
        self._reveal = reveal
        pilot_arr = np.asarray(pilot_indices, dtype=np.int64)
        if pilot_arr.ndim != 1:
            raise ValueError('pilot_indices must be a 1D array')
        self.blocks = [np.asarray(b, dtype=np.int64) for b in blocks]
        self.pilot_count = len(pilot_arr)
        self.budget = self.pilot_count + len(self.blocks)
        self.indices: list[int] = [int(i) for i in pilot_arr]
        self.seen: set[int] = set(self.indices)
        if len(self.seen) != self.pilot_count:
            raise ValueError('duplicate index in pilot')
        covered: set[int] = set(self.seen)
        for block in self.blocks:
            if block.ndim != 1 or len(block) == 0:
                raise ValueError('each block must be a non-empty 1D array')
            b_items = [int(x) for x in block]
            b_set = set(b_items)
            if len(b_set) != len(b_items):
                raise ValueError('duplicate index within block')
            if b_set & covered:
                raise ValueError('pilot and blocks must be pairwise disjoint')
            covered.update(b_set)

    def query(self, idx: int) -> int:
        idx_int = int(idx)
        step = len(self.indices) - self.pilot_count
        if (step >= len(self.blocks) or len(self.seen) >= self.budget
                or idx_int in self.seen or idx_int not in self.blocks[step]):
            raise ValueError('out-of-budget, out-of-order, or duplicate query')
        value = self._reveal(idx_int)
        self.seen.add(idx_int)
        self.indices.append(idx_int)
        return value

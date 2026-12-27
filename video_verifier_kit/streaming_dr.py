"""Fixed-size 1-per-block PPS streaming doubly-robust gradient correction (pure NumPy)."""
from __future__ import annotations

from typing import Callable

import numpy as np


def pps_block_probs(scores: np.ndarray, floor: float = 0.02) -> np.ndarray:
    """Exact KKT probability-proportional-to-size block distribution p_i = max(floor, c * s_i)."""
    s = np.asarray(scores, dtype=np.float64)
    if (s.ndim != 1 or len(s) == 0 or np.any(s < 0.0) or not np.isfinite(s).all()
            or floor < 0.0 or floor * len(s) >= 1.0):
        raise ValueError('invalid PPS scores or floor')
    if not s.any():
        return np.full(len(s), 1.0 / len(s), dtype=np.float64)
    p = np.full(len(s), floor, dtype=np.float64)
    free = np.ones(len(s), dtype=bool)
    while True:
        rem_mass = 1.0 - floor * int((~free).sum())
        p[free] = s[free] * (rem_mass / float(s[free].sum()))
        low = p < floor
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
        self.blocks = [np.asarray(b, dtype=np.int64) for b in blocks]
        self.pilot_count = len(pilot_indices)
        self.budget = self.pilot_count + len(self.blocks)
        self.indices: list[int] = [int(i) for i in pilot_indices]
        self.seen: set[int] = set(self.indices)
        if len(self.seen) != self.pilot_count:
            raise ValueError('duplicate index in pilot')

    def query(self, idx: int) -> int:
        step = len(self.indices) - self.pilot_count
        if (step >= len(self.blocks) or len(self.seen) >= self.budget
                or idx in self.seen or idx not in self.blocks[step]):
            raise ValueError('out-of-budget, out-of-order, or duplicate query')
        self.seen.add(int(idx))
        self.indices.append(int(idx))
        return self._reveal(int(idx))

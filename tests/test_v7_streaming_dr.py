"""Unit tests for finite-block PPS streaming DR correction and exact block MSE (v0.4.0)."""
from __future__ import annotations

import numpy as np
import pytest

from video_verifier_kit.streaming_dr import (
    UniqueBudgetLedger,
    dr_block_correction,
    exact_block_dr_mse,
    pps_block_probs,
)


def test_pps_kkt_floor_and_zero_fallback() -> None:
    p = pps_block_probs(np.array([0.0, 1e-6, 1.0, 4.0, 5.0, 10.0]), floor=0.02)
    assert np.isclose(p.sum(), 1.0, atol=1e-12)
    assert p.min() >= 0.02 - 1e-12
    assert p[0] == pytest.approx(0.02)
    u = pps_block_probs(np.zeros(6), floor=0.02)
    assert np.allclose(u, 1.0 / 6.0)


def test_exact_block_dr_unbiasedness_and_mse_matches_monte_carlo() -> None:
    rng = np.random.default_rng(20261227)
    cheap = rng.normal(size=(6, 8))
    scales = np.array([0.1, 0.2, 0.5, 1.2, 2.0, 3.0])[:, None]
    true_g = cheap + rng.normal(scale=scales, size=(6, 8))
    disc = true_g - cheap
    gram = disc @ disc.T
    scores = np.linalg.norm(disc, axis=1)
    p_pps = pps_block_probs(scores, floor=0.02)
    p_uni = np.full(6, 1.0 / 6.0)

    exact_pps = exact_block_dr_mse(gram, p_pps)
    exact_uni = exact_block_dr_mse(gram, p_uni)
    assert exact_pps < exact_uni

    draws = rng.choice(6, size=60000, p=p_pps)
    ests = np.stack([dr_block_correction(cheap, true_g[i], int(i), float(p_pps[i])) for i in draws])
    target = true_g.sum(axis=0)
    assert np.linalg.norm(ests.mean(axis=0) - target) < 0.08
    mc_mse = float(np.mean(np.sum((ests - target) ** 2, axis=1)))
    assert abs(mc_mse - exact_pps) / exact_pps < 0.02


def test_unique_budget_ledger_blocks_duplicates_and_overflow() -> None:
    pilot = np.array([0, 1])
    blocks = [np.array([2, 3]), np.array([4, 5])]
    ledger = UniqueBudgetLedger(pilot, blocks, lambda i: i * 10)
    assert ledger.query(3) == 30
    with pytest.raises(ValueError):
        ledger.query(3)
    with pytest.raises(ValueError):
        ledger.query(0)
    assert ledger.query(5) == 50
    with pytest.raises(ValueError):
        ledger.query(4)

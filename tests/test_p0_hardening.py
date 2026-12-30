"""P0 hardening tests for cli, calibrator, verifier_risk, streaming_dr, physical, and stress."""
from __future__ import annotations

from math import comb
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from video_verifier_kit.calibrator import (
    bce_loss_and_grad,
    bt_margin_loss_and_grad,
    evaluate_arm_vs_baseline,
    exact_mcnemar,
    fit_verifier_calibrator,
)
from video_verifier_kit.cli import audit_video_file
from video_verifier_kit.physical import check_physical, run_funnel, to_grayscale
from video_verifier_kit.rubric import MockPixelJudge
from video_verifier_kit.streaming_dr import UniqueBudgetLedger, pps_block_probs
from video_verifier_kit.stress import (
    apply_degradation,
    build_synthetic_benchmark,
    make_synthetic_clip,
)
from video_verifier_kit.verifier_risk import (
    clopper_pearson_upper,
    dr_corrected_rewards,
    optimal_audit_probs,
)


def test_audit_video_file_bounded_seek_and_stream_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cv2 = pytest.importorskip('cv2')
    clip = make_synthetic_clip(seed=17, n_frames=40, size=64)
    vid_path = tmp_path / 'long.avi'
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*'MJPG'), 12.0, (64, 64))
    for frame in clip:
        writer.write(frame)
    writer.release()

    with pytest.raises(ValueError, match='max_frames must be >= 3'):
        audit_video_file(vid_path, max_frames=2)

    res = audit_video_file(vid_path, max_frames=8)
    assert res['decoded_frames'] <= 8
    assert res['audited_frames'] == 8
    assert res['total_frames'] == 40
    assert res['l0_status'] == 'PASS'

    # Force streaming fallback when CAP_PROP_FRAME_COUNT returns 0
    real_capture = cv2.VideoCapture

    class _NoCountCapture:
        def __init__(self, path_str: str) -> None:
            self._cap = real_capture(path_str)

        def isOpened(self) -> bool:
            return bool(self._cap.isOpened())

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 0.0
            return float(self._cap.get(prop))

        def set(self, prop: int, val: float) -> bool:
            return bool(self._cap.set(prop, val))

        def read(self) -> tuple[bool, Any]:
            return self._cap.read()

        def grab(self) -> bool:
            return bool(self._cap.grab())

        def release(self) -> None:
            self._cap.release()

    monkeypatch.setattr(cv2, 'VideoCapture', _NoCountCapture)
    fallback = audit_video_file(vid_path, max_frames=8)
    assert 3 <= fallback['audited_frames'] <= 8
    assert fallback['total_frames'] == 40
    assert fallback['l0_status'] == 'PASS'


def test_calibrator_logspace_mcnemar_and_input_guards() -> None:
    assert exact_mcnemar(0, 4) == pytest.approx(0.125)
    assert exact_mcnemar(1, 3) == pytest.approx(0.625)
    assert 0.0 <= exact_mcnemar(0, 5000) < 1e-100
    assert 0.004 < exact_mcnemar(2400, 2600) < 0.006
    assert exact_mcnemar(2500, 2500) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        exact_mcnemar(-1, 5)

    x = np.ones((4, 3), dtype=np.float64)
    y = np.array([1.0, 0.0, 1.0, 0.0])
    p = np.zeros(4, dtype=np.float64)
    with pytest.raises(ValueError, match='sample_weights'):
        bce_loss_and_grad(p, x, y, np.zeros(4), l2_reg=0.1)
    with pytest.raises(ValueError, match='pair weights'):
        bt_margin_loss_and_grad(p, x, [(0, 1, 0.0), (2, 3, 0.0)])


def test_calibrator_video_split_guards() -> None:
    pytest.importorskip('cv2')
    rows = build_synthetic_benchmark(n_mine=2, n_eval=2, n_frames=8, size=64)
    judge = MockPixelJudge()
    for row in rows:
        row['funnel'] = run_funnel(row['frames'], row['prompt'], judge)
    mine = [r for r in rows if r['split'] == 'mine']
    ev = [r for r in rows if r['split'] == 'eval']

    with pytest.raises(ValueError, match='mine_rows cannot be empty'):
        fit_verifier_calibrator([], ev)
    only_clean = [r for r in mine if r['tag'] == 'clean']
    with pytest.raises(ValueError, match='both clean and degraded'):
        fit_verifier_calibrator(only_clean, ev)

    verdicts = {
        str(r['trajectory_id']): {'reward': 0.5, 'admit': True, 'calls': 1, 'components': {}}
        for r in ev
    }
    with pytest.raises(ValueError, match='eval_rows cannot be empty'):
        evaluate_arm_vs_baseline([], verdicts, verdicts)
    no_clean = [r for r in ev if r['tag'] != 'clean']
    with pytest.raises(ValueError, match='missing clean'):
        evaluate_arm_vs_baseline(no_clean, verdicts, verdicts)
    only_ev_clean = [r for r in ev if r['tag'] == 'clean']
    with pytest.raises(ValueError, match='missing degraded'):
        evaluate_arm_vs_baseline(only_ev_clean, verdicts, verdicts)


def test_verifier_risk_logspace_clopper_pearson_and_validations() -> None:
    # Exact small-N parity: binomial CDF at upper bound must equal delta
    u_small = clopper_pearson_upper(2, 10, delta=0.05)
    cdf_val = sum(comb(10, i) * (u_small ** i) * ((1.0 - u_small) ** (10 - i)) for i in range(3))
    assert cdf_val == pytest.approx(0.05, abs=1e-9)

    # Large n_total=5000 never raises OverflowError
    u_5k_mid = clopper_pearson_upper(2500, 5000, delta=0.05)
    assert 0.510 < u_5k_mid < 0.515
    u_5k_rare = clopper_pearson_upper(25, 5000, delta=0.05)
    assert 0.0065 < u_5k_rare < 0.0075

    # optimal_audit_probs validations
    with pytest.raises(ValueError):
        optimal_audit_probs(np.array([-1.0, 1.0]), np.array([1.0, 1.0]), budget=1.0)
    with pytest.raises(ValueError):
        optimal_audit_probs(np.array([np.nan, 1.0]), np.array([1.0, 1.0]), budget=1.0)
    with pytest.raises(ValueError):
        optimal_audit_probs(np.array([1.0, 1.0]), np.array([1.0, np.inf]), budget=1.0)
    with pytest.raises(ValueError):
        optimal_audit_probs(np.array([1.0, 1.0]), np.array([1.0, 1.0]), budget=1.0, rho_min=-0.01)

    # dr_corrected_rewards validates 0 < rho <= 1
    rng = np.random.default_rng(7)
    with pytest.raises(ValueError, match='audit probabilities'):
        dr_corrected_rewards(np.array([0.5, 0.5]), np.array([1.0, 0.0]), np.array([0.0, 0.5]), rng)
    with pytest.raises(ValueError, match='audit probabilities'):
        dr_corrected_rewards(np.array([0.5, 0.5]), np.array([1.0, 0.0]), np.array([1.2, 0.5]), rng)
    with pytest.raises(ValueError, match='finite'):
        dr_corrected_rewards(
            np.array([0.5, 0.5]), np.array([1.0, 0.0]), np.array([np.nan, 0.5]), rng,
        )


def test_streaming_dr_pps_boundary_subnormal_and_ledger_atomicity() -> None:
    # Exact boundary floor * N == 1.0 and 1.0 + 5e-13
    p_eq = pps_block_probs(np.array([1.0, 2.0, 3.0, 4.0]), floor=0.25)
    assert np.allclose(p_eq, 0.25)
    p_eps = pps_block_probs(np.array([1.0, 2.0, 3.0, 4.0]), floor=0.25 + 1e-13)
    assert np.allclose(p_eps, 0.25)
    with pytest.raises(ValueError):
        pps_block_probs(np.array([1.0, 2.0]), floor=0.6)

    # Subnormal and huge scores stay finite and properly normalized
    p_sub = pps_block_probs(np.array([1e-320, 2e-320, 3e-320]), floor=0.05)
    assert np.isclose(p_sub.sum(), 1.0, atol=1e-12)
    assert np.allclose(p_sub, np.array([1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0]), atol=1e-6)
    p_big = pps_block_probs(np.array([1e308, 1e308, 1e308]), floor=0.05)
    assert np.allclose(p_big, 1.0 / 3.0, atol=1e-12)

    # UniqueBudgetLedger validates disjointness & non-empty blocks
    with pytest.raises(ValueError, match='non-empty'):
        UniqueBudgetLedger(np.array([0]), [np.array([], dtype=np.int64)], lambda i: i)
    with pytest.raises(ValueError, match='disjoint'):
        UniqueBudgetLedger(np.array([0, 1]), [np.array([1, 2])], lambda i: i)
    with pytest.raises(ValueError, match='disjoint'):
        UniqueBudgetLedger(np.array([0]), [np.array([1, 2]), np.array([2, 3])], lambda i: i)

    # Failed reveal must NOT corrupt ledger state; subsequent retry succeeds
    attempts = {'count': 0}

    def flaky_reveal(idx: int) -> int:
        attempts['count'] += 1
        if attempts['count'] == 1:
            raise RuntimeError('oracle timeout')
        return idx * 7

    ledger = UniqueBudgetLedger(np.array([0]), [np.array([1, 2])], flaky_reveal)
    with pytest.raises(RuntimeError, match='oracle timeout'):
        ledger.query(2)
    assert 2 not in ledger.seen
    assert ledger.indices == [0]
    assert ledger.query(2) == 14
    assert 2 in ledger.seen


def test_physical_color_order_overshoot_blank_noop_and_nonsquare_splice() -> None:
    cv2 = pytest.importorskip('cv2')
    # color_order distinguishes BGR vs RGB luminance cleanly
    pure_first_ch = np.zeros((4, 16, 16, 3), dtype=np.uint8)
    pure_first_ch[:, :, :, 0] = 255
    gray_bgr = to_grayscale(pure_first_ch, color_order='bgr')
    gray_rgb = to_grayscale(pure_first_ch, color_order='rgb')
    assert int(gray_bgr.mean()) < 40  # Blue channel luminance ~29
    assert int(gray_rgb.mean()) > 65  # Red channel luminance ~76
    with pytest.raises(ValueError, match='unsupported color_order'):
        to_grayscale(pure_first_ch, color_order='yuv')

    # Low-IQR clip (flat background + small moving dot) must have regularized finite overshoot
    low_iqr = np.full((8, 64, 64, 3), 120, dtype=np.uint8)
    for t in range(8):
        low_iqr[t, 10 + t:14 + t, 10 + t:14 + t, :] = 220
    phys_low = check_physical(low_iqr, color_order='rgb')
    assert np.isfinite(phys_low['metrics']['overshoot'])
    assert phys_low['metrics']['overshoot'] < 100.0

    # Configurable max_blank_fraction (default 0.0 rejects single black frame; 0.1 allows 1/16)
    clean = make_synthetic_clip(seed=5, n_frames=16, size=64)
    one_black = clean.copy()
    one_black[0] = 0
    assert 'blank' in check_physical(one_black)['alerts']
    assert 'blank' not in check_physical(one_black, rules={'max_blank_fraction': 0.1})['alerts']

    # Reject no-op run_funnel(use_l0=False, use_l1=False, judge=None)
    with pytest.raises(ValueError, match='at least one verification tier'):
        run_funnel(clean, 'prompt', None, use_l0=False, use_l1=False)

    # Non-square hard_cut_splice (landscape and portrait) succeeds and triggers L0 cut
    for h, w in [(96, 160), (160, 96)]:
        rect = np.stack([cv2.resize(f, (w, h)) for f in clean], axis=0)
        spliced = apply_degradation(rect, 'hard_cut_splice', seed=5)
        assert spliced.shape == (16, h, w, 3)
        res = check_physical(spliced)
        assert res['status'] == 'REJECT'
        assert 'cut' in res['alerts']

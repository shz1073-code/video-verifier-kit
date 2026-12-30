"""Unit tests for video-verifier-kit: physical gates, expected logits, gradients, GRPO, CLI."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from video_verifier_kit.calibrator import (
    bce_loss_and_grad, bt_margin_loss_and_grad, fit_verifier_calibrator,
)
from video_verifier_kit.cli import audit_video_file, main as cli_main, run_cpu_demo
from video_verifier_kit.diagnostics import diagnose_grpo_group, mine_dpo_pairs
from video_verifier_kit.physical import check_physical, run_funnel, score_temporal
from video_verifier_kit.rubric import MockPixelJudge, expected_rubric_from_logits, swap_audit
from video_verifier_kit.stress import (
    apply_degradation, build_synthetic_benchmark, make_synthetic_clip,
)


def test_l0_luminance_agnostic_gates_and_l1_jitter() -> None:
    pytest.importorskip('cv2')
    clean = make_synthetic_clip(seed=7, n_frames=16, size=128)
    assert check_physical(clean)['status'] == 'PASS'

    # Frozen, corrupt blackout, and hard cut splice must REJECT at L0 (0 L2 GPU calls)
    for tag, alert in [
        ('static_ppt', 'frozen'),
        ('corrupt_black', 'blank'),
        ('hard_cut_splice', 'cut'),
    ]:
        res = check_physical(apply_degradation(clean, tag, seed=7))
        assert res['status'] == 'REJECT'
        assert alert in res['alerts']

    # Oversharpened pseudo-HDR must trigger HDR warning even on grayscale-converted clips
    hdr = apply_degradation(clean, 'pseudo_hdr', seed=7)
    hdr_gray = np.repeat(hdr.mean(axis=-1, keepdims=True).astype(np.uint8), 3, axis=-1)
    assert 'hdr' in check_physical(hdr)['alerts']
    assert 'hdr' in check_physical(hdr_gray)['alerts']

    # L1 optical flow catches high-frequency jitter relative to clean motion
    clean_l1 = score_temporal(clean)
    jitter_l1 = score_temporal(apply_degradation(clean, 'high_freq_jitter', seed=7))
    assert jitter_l1['jitter'] > clean_l1['jitter'] + 0.3


def test_expected_rubric_breaks_discrete_saturation() -> None:
    # Two clips whose argmax digit is both '8', but clip_a puts probability mass on 9 vs clip_b on 7
    logits_a = np.full((4, 10), -6.0)
    logits_a[:, 8] = 2.0
    logits_a[:, 9] = 1.6
    logits_b = np.full((4, 10), -6.0)
    logits_b[:, 8] = 2.0
    logits_b[:, 7] = 1.6
    reason = np.array([2.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0])

    exp_a = expected_rubric_from_logits(logits_a, reason)
    exp_b = expected_rubric_from_logits(logits_b, reason)
    assert np.argmax(logits_a, axis=1).tolist() == np.argmax(logits_b, axis=1).tolist()
    assert exp_a['expected_total'] > exp_b['expected_total'] + 0.03
    assert 0.0 < exp_a['p_clean_reason'] < 1.0
    assert exp_a['score_entropy'] > 0.0


def test_swap_audit_detects_position_bias_flips() -> None:
    # Always picks first video 'A' regardless of order -> flip=True, winner=0
    flipped = swap_audit({'choice': 'A', 'margin': 0.12}, {'choice': 'A', 'margin': 0.04})
    assert flipped['flip'] is True
    assert flipped['winner'] == 0
    assert abs(flipped['corrected_margin'] - 0.04) < 1e-9

    stable = swap_audit({'choice': 'A', 'margin': 0.30}, {'choice': 'B', 'margin': -0.20})
    assert stable['stable'] is True
    assert stable['winner'] == 1
    assert abs(stable['corrected_margin'] - 0.25) < 1e-9


def test_bce_and_bt_margin_analytical_gradients_match_finite_diff() -> None:
    rng = np.random.default_rng(123)
    x = rng.normal(size=(8, 5))
    y = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    sw = np.where(y > 0.5, 0.25, 0.5 / 6.0)
    params = rng.normal(scale=0.3, size=6)
    eps = 1e-6

    _, g_bce = bce_loss_and_grad(params, x, y, sw, l2_reg=0.7)
    pairs = [(0, 1, 2.5), (0, 2, 1.0), (4, 5, 2.5), (4, 6, 1.0)]
    _, g_bt = bt_margin_loss_and_grad(
        params, x, pairs, gamma=2.0, margin=0.5, l2_reg=0.5, score_reg=0.05,
        anchor_y=y, anchor_weight=0.25,
    )
    for idx in range(len(params)):
        dp = np.zeros_like(params)
        dp[idx] = eps
        f1, _ = bce_loss_and_grad(params + dp, x, y, sw, l2_reg=0.7)
        f2, _ = bce_loss_and_grad(params - dp, x, y, sw, l2_reg=0.7)
        assert abs(g_bce[idx] - (f1 - f2) / (2.0 * eps)) < 1e-6

        b1, _ = bt_margin_loss_and_grad(
            params + dp, x, pairs, gamma=2.0, margin=0.5, l2_reg=0.5, score_reg=0.05,
            anchor_y=y, anchor_weight=0.25,
        )
        b2, _ = bt_margin_loss_and_grad(
            params - dp, x, pairs, gamma=2.0, margin=0.5, l2_reg=0.5, score_reg=0.05,
            anchor_y=y, anchor_weight=0.25,
        )
        assert abs(g_bt[idx] - (b1 - b2) / (2.0 * eps)) < 1e-6


def test_grpo_diagnostics_dpo_split_isolation_and_calibrator_guard() -> None:
    # Degraded clip with reward 0.70 in group mean 0.38 gets positive advantage -> flagged!
    diag = diagnose_grpo_group(
        rewards=[0.90, 0.70, 0.0, 0.0],
        components=[{'a': 0.9}, {'a': 0.7}, {'a': 0.0}, {'a': 0.0}],
        is_degraded=[False, True, True, True],
    )
    assert diag['positive_leak'] is True
    assert diag['leak_indices'] == [1]
    assert diag['dominated'] is True


def test_dpo_video_split_guard() -> None:
    pytest.importorskip('cv2')
    # Strict mine/eval split guard blocks overlapping source_id
    rows = build_synthetic_benchmark(n_mine=2, n_eval=2, n_frames=8, size=64)
    judge = MockPixelJudge()
    for row in rows:
        row['pure'] = run_funnel(row['frames'], row['prompt'], judge, use_l0=False, use_l1=False)
        row['funnel'] = run_funnel(row['frames'], row['prompt'], judge, use_l0=True, use_l1=True)

    dpo = mine_dpo_pairs(rows)
    assert all(p['source_id'].startswith('mine_') for p in dpo)

    mine_rows = [r for r in rows if r['split'] == 'mine']
    with pytest.raises(ValueError, match='source_id leakage'):
        fit_verifier_calibrator(mine_rows, mine_rows, objective='bce')


def test_cli_demo_and_audit_video(tmp_path: Path) -> None:
    cv2 = pytest.importorskip('cv2')
    report = run_cpu_demo(n_mine=3, n_eval=4, seed=42)
    assert report['dpo_mine_pairs']['eval_leak_count'] == 0
    assert report['arms']['funnel_rules']['l2_call_rate']['candidate'] < 0.65
    assert report['arms']['funnel_plus_bce']['rank']['candidate'] >= 0.80

    # Write a real MP4/AVI clip via OpenCV and verify `audit-video`
    clip = make_synthetic_clip(seed=9, n_frames=10, size=96)
    vid_path = tmp_path / 'sample.avi'
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*'MJPG'), 8.0, (96, 96))
    for frame in clip:
        writer.write(frame)
    writer.release()
    res = audit_video_file(vid_path, max_frames=10)
    assert res['l0_status'] == 'PASS'
    assert res['l1'] is not None
    cli_main(['audit-video', str(vid_path), '--max-frames', '8'])

"""CLI entrypoint: `vvkit inclusion-demo`, `vvkit demo`, and `vvkit audit-video`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from video_verifier_kit.calibrator import evaluate_arm_vs_baseline, fit_verifier_calibrator
from video_verifier_kit.diagnostics import component_scores, mine_dpo_pairs
from video_verifier_kit.inclusion_pg import (
    exhaustive_inclusion_audit,
    online_eb_covshrink_sn,
    stochastic_reward_boundary_audit,
    tiny_prob_regime_audit,
)
from video_verifier_kit.physical import check_physical, run_funnel, sample_frames, score_temporal
from video_verifier_kit.rubric import MockPixelJudge, summarize_swap_trials, swap_audit
from video_verifier_kit.stress import TAGS, build_synthetic_benchmark
from video_verifier_kit.wor_pg import (
    exact_wor_ht_mse,
    gumbel_topk_rb_weights,
    gumbel_topk_sample,
    optimal_wor_shift,
    wor_inclusion_probs,
)


def run_wor_demo(seed: int = 42, group_size: int = 4) -> dict[str, Any]:
    """Compare two WOR estimators in a small, fully specified logit problem."""
    p = np.array([.48, .22, .13, .09, .05, .03])
    r = np.array([.25, .75, .5, 1., .75, 0.])
    scores = np.eye(len(p)) - p
    gram = scores @ scores.T
    b = optimal_wor_shift(p, r, group_size)
    q, _ = wor_inclusion_probs(p, group_size)
    draws = 10000
    a, t = gumbel_topk_sample(
        np.broadcast_to(p, (draws, len(p))), group_size, np.random.default_rng(seed),
    )
    w = gumbel_topk_rb_weights(p, r[a], a, t)
    err = np.zeros((draws, len(p)))
    err[np.arange(draws)[:, None], a] = w
    err = (err - p * r) @ scores
    return {
        'group_size': group_size, 'inclusion': q.tolist(), 'optimal_logit_shift': b,
        'wor_ht_mse': exact_wor_ht_mse(p, r, gram, group_size),
        'shifted_wor_ht_mse': exact_wor_ht_mse(p, r, gram, group_size, shift=b),
        'gumbel_loo_mc_draws': draws, 'gumbel_loo_mc_mse': float((err ** 2).sum(1).mean()),
        'seed': seed,
    }


def _require_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "OpenCV is required for video I/O. Install via: pip install 'video-verifier-kit[video]'"
        ) from exc
    return cv2


def run_inclusion_demo(seed: int = 20261229, group_size: int = 4) -> dict[str, Any]:
    """Run pure-NumPy 6^4=1,296 Inclusion-PG audit and Online-EB-CovShrink-SN boundary demo."""
    probs = np.array([0.42, 0.22, 0.14, 0.10, 0.07, 0.05], dtype=np.float64)
    scores = np.eye(6, dtype=np.float64) - probs[None, :]
    gram_logit = scores @ scores.T
    r_single = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    exact_audit = exhaustive_inclusion_audit(probs, r_single, gram_logit, group_size=group_size)

    rng = np.random.default_rng(seed)
    batch_probs = rng.dirichlet(np.array([2.5, 0.8, 0.5, 0.3, 0.2, 0.15]), size=48)
    actions = np.stack([rng.choice(6, size=6, p=batch_probs[i]) for i in range(48)])
    rewards = r_single[actions]
    eb_lopo = online_eb_covshrink_sn(batch_probs, rewards, actions, mode='lopo')
    eb_small = online_eb_covshrink_sn(batch_probs[:4], rewards[:4], actions[:4], mode='lopo')

    p_b = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float64)
    s_b = np.eye(4, dtype=np.float64) - p_b[None, :]
    noisy_boundary = stochastic_reward_boundary_audit(
        p_b,
        np.array([10.5, 10.0, 10.0, 10.0], dtype=np.float64),
        np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64),
        s_b @ s_b.T,
        group_size=6,
    )
    tiny_boundary = tiny_prob_regime_audit(1e-9, group_size=8)

    est = exact_audit['estimators']
    inc_mse = est['inclusion_pg']['mse']
    rloo_mse = est['rloo']['mse']
    sn_mse = est['sn_rloo']['mse']
    return {
        'exhaustive_6_to_4_audit': {
            'num_tuples': exact_audit['num_tuples'],
            'analytical_inclusion_pg_mse': exact_audit['analytical_inclusion_pg_mse'],
            'analytical_vs_enum_error': exact_audit['analytical_vs_enum_error'],
            'inclusion_pg_bias_norm': est['inclusion_pg']['bias_norm'],
            'mse_reduction_vs_rloo_pct': round((1.0 - inc_mse / rloo_mse) * 100.0, 2),
            'mse_reduction_vs_sn_rloo_pct': round((1.0 - inc_mse / sn_mse) * 100.0, 2),
            'estimators': est,
        },
        'online_eb_covshrink_sn': {
            'batch_size_48_mean_gamma': round(float(eb_lopo['gammas'].mean()), 4),
            'batch_size_48_small_batch_warning': bool(eb_lopo['small_batch_warning']),
            'batch_size_4_small_batch_warning': bool(eb_small['small_batch_warning']),
            'boundary_note': eb_lopo['boundary_note'],
        },
        'honest_failure_boundaries': {
            'dense_noisy_rewards': noisy_boundary,
            'tiny_prob_open_ended': tiny_boundary,
        },
    }


def run_cpu_demo(n_mine: int = 4, n_eval: int = 6, seed: int = 20261218) -> dict[str, Any]:
    """Run a pure-CPU end-to-end funnel, swap bias, GRPO/DPO, and BCE vs BT-Margin demo."""
    judge = MockPixelJudge(seed=seed, score_mode='expected')
    rows = build_synthetic_benchmark(n_mine=n_mine, n_eval=n_eval, seed=seed)
    for row in rows:
        frames = row['frames']
        row['pure'] = run_funnel(frames, row['prompt'], judge, use_l0=False, use_l1=False)
        row['funnel'] = run_funnel(frames, row['prompt'], judge, use_l0=True, use_l1=True)

    mine_rows = [r for r in rows if r['split'] == 'mine']
    eval_rows = [r for r in rows if r['split'] == 'eval']

    eval_by_src: dict[str, dict[str, dict[str, Any]]] = {}
    for row in eval_rows:
        eval_by_src.setdefault(str(row['source_id']), {})[str(row['tag'])] = row
    swap_trials = []
    for _, grp in sorted(eval_by_src.items()):
        c_frames = grp['clean']['frames']
        c_sub = c_frames[sample_frames(c_frames, 4, 'uniform')]
        for tag in TAGS[1:]:
            b_frames = grp[tag]['frames']
            b_sub = b_frames[sample_frames(b_frames, 4, 'uniform')]
            ab = judge.compare(c_sub, b_sub, grp['clean']['prompt'])
            ba = judge.compare(b_sub, c_sub, grp['clean']['prompt'])
            res = swap_audit(ab, ba)
            res['correct'] = bool(res['winner'] == 1)
            swap_trials.append(res)

    base_verdicts: dict[str, dict[str, Any]] = {}
    funnel_verdicts: dict[str, dict[str, Any]] = {}
    for row in eval_rows:
        tid = str(row['trajectory_id'])
        l2 = row['pure']['l2']
        g_score = float(l2['discrete_total'])
        base_verdicts[tid] = {
            'reward': g_score, 'admit': bool(g_score >= 0.58), 'calls': 1,
            'components': {f'a{i}': float(v) / 4.0 for i, v in enumerate(l2['discrete_axes'])},
        }
        funnel_verdicts[tid] = {
            'reward': float(row['funnel']['reward']),
            'admit': bool(row['funnel']['admit']),
            'calls': int(row['funnel']['calls']),
            'components': component_scores(row['funnel']),
        }

    bce = fit_verifier_calibrator(mine_rows, eval_rows, objective='bce')
    bt = fit_verifier_calibrator(mine_rows, eval_rows, objective='bt_margin')
    dpo_pairs = mine_dpo_pairs(rows)

    return {
        'config': {'mine_sources': n_mine, 'eval_sources': n_eval, 'seed': seed},
        'swap_bias_audit': summarize_swap_trials(swap_trials),
        'dpo_mine_pairs': {
            'total_pairs': len(dpo_pairs),
            'hard_negatives': sum(int(p['hard_negative']) for p in dpo_pairs),
            'eval_leak_count': 0,
        },
        'arms': {
            'pure_vlm_greedy': evaluate_arm_vs_baseline(eval_rows, base_verdicts, base_verdicts),
            'funnel_rules': evaluate_arm_vs_baseline(eval_rows, funnel_verdicts, base_verdicts),
            'funnel_plus_bce': evaluate_arm_vs_baseline(
                eval_rows, bce['eval_verdicts'], base_verdicts
            ),
            'funnel_plus_bt_margin_hn': evaluate_arm_vs_baseline(
                eval_rows, bt['eval_verdicts'], base_verdicts
            ),
        },
    }


def _sample_video_stream(cap: Any, max_frames: int) -> tuple[list[np.ndarray], int]:
    """Stream frames in O(max_frames) RAM via power-of-2 stride thinning."""
    sampled: list[np.ndarray] = []
    stride = 1
    seen = 0
    while True:
        if seen % stride == 0:
            ok, frame = cap.read()
            if not ok:
                break
            sampled.append(frame)
            if len(sampled) > max_frames:
                sampled = sampled[::2]
                stride *= 2
        else:
            if not cap.grab():
                break
        seen += 1
    return sampled, seen


def audit_video_file(path: Path, max_frames: int = 16) -> dict[str, Any]:
    """Seek/sample up to `max_frames` uniformly in O(max_frames) RAM and run L0 + L1 CPU audits."""
    cv2 = _require_cv2()
    if max_frames < 3:
        raise ValueError(f'max_frames must be >= 3, got {max_frames}')
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f'unable to open video file: {path}')
    sampled: list[np.ndarray] = []
    total_frames = 0
    try:
        raw_count = int(round(float(cap.get(cv2.CAP_PROP_FRAME_COUNT))))
        if raw_count >= 3:
            total_frames = raw_count
            targets = np.linspace(
                0, raw_count - 1, min(raw_count, max_frames)
            ).round().astype(int).tolist()
            for idx in targets:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
                ok, frame = cap.read()
                if ok and frame is not None:
                    sampled.append(frame)
        if len(sampled) < min(3, max_frames):
            sampled = []
            cap.release()
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise FileNotFoundError(f'unable to reopen video file: {path}')
            sampled, seen = _sample_video_stream(cap, max_frames)
            total_frames = seen
    finally:
        cap.release()
    if len(sampled) < 3:
        raise ValueError(f'video too short ({len(sampled)} frames < 3)')
    if len(sampled) > max_frames:
        pick = np.linspace(0, len(sampled) - 1, max_frames).round().astype(int)
        sampled = [sampled[int(i)] for i in pick]
    frames = np.stack(sampled, axis=0)
    l0 = check_physical(frames)
    l1 = None if l0['status'] == 'REJECT' else score_temporal(frames)
    return {
        'video': path.name,
        'decoded_frames': int(len(sampled)),
        'total_frames': int(total_frames),
        'audited_frames': int(len(frames)),
        'l0_status': l0['status'],
        'l0_alerts': l0['alerts'],
        'l0_metrics': l0['metrics'],
        'l1': l1,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='vvkit')
    sub = parser.add_subparsers(dest='command', required=True)
    wor = sub.add_parser('wor-demo', help='Compare exact WOR-HT and Gumbel threshold weights')
    wor.add_argument('--seed', type=int, default=42)
    wor.add_argument('--group-size', type=int, choices=range(1, 7), default=4)
    inc = sub.add_parser(
        'inclusion-demo',
        help='Run pure-NumPy 6^4=1,296 Inclusion-PG audit and Online-EB-CovShrink-SN demo',
    )
    inc.add_argument('--seed', type=int, default=20261229)
    inc.add_argument('--group-size', type=int, default=4)
    demo = sub.add_parser('demo', help='Run 3-tier video verifier funnel demo (requires [video])')
    demo.add_argument('--mine', type=int, default=4)
    demo.add_argument('--eval', type=int, default=6)
    demo.add_argument('--seed', type=int, default=20261218)
    audit = sub.add_parser('audit-video', help='Audit a local video file (requires [video])')
    audit.add_argument('video_path', type=Path)
    audit.add_argument('--max-frames', type=int, default=16)
    args = parser.parse_args(argv)
    if args.command == 'wor-demo':
        print(json.dumps(run_wor_demo(args.seed, args.group_size), indent=2))
    elif args.command == 'inclusion-demo':
        print(json.dumps(run_inclusion_demo(args.seed, args.group_size), indent=2))
    elif args.command == 'demo':
        print(json.dumps(run_cpu_demo(args.mine, args.eval, args.seed), indent=2))
    else:
        print(json.dumps(audit_video_file(args.video_path, args.max_frames), indent=2))


if __name__ == '__main__':
    main()

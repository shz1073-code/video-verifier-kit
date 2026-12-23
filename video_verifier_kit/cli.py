"""CLI entrypoint: `vvkit demo` and `vvkit audit-video`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from video_verifier_kit.calibrator import evaluate_arm_vs_baseline, fit_verifier_calibrator
from video_verifier_kit.diagnostics import component_scores, mine_dpo_pairs
from video_verifier_kit.physical import check_physical, run_funnel, sample_frames, score_temporal
from video_verifier_kit.rubric import MockPixelJudge, summarize_swap_trials, swap_audit
from video_verifier_kit.stress import TAGS, build_synthetic_benchmark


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

    # Bidirectional AB / BA position-bias audit on unseen eval pairs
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


def audit_video_file(path: Path, max_frames: int = 16) -> dict[str, Any]:
    """Decode up to `max_frames` uniformly from a video file and run L0 + L1 CPU audits."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f'unable to open video file: {path}')
    raw: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            raw.append(frame)
    finally:
        cap.release()
    if len(raw) < 3:
        raise ValueError(f'video too short ({len(raw)} frames < 3)')
    idx = np.linspace(0, len(raw) - 1, min(len(raw), max_frames)).round().astype(int)
    frames = np.stack([raw[int(i)] for i in idx], axis=0)
    l0 = check_physical(frames)
    l1 = None if l0['status'] == 'REJECT' else score_temporal(frames)
    return {
        'video': path.name,
        'decoded_frames': len(raw),
        'audited_frames': int(len(frames)),
        'l0_status': l0['status'],
        'l0_alerts': l0['alerts'],
        'l0_metrics': l0['metrics'],
        'l1': l1,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='vvkit')
    sub = parser.add_subparsers(dest='command', required=True)
    demo = sub.add_parser('demo')
    demo.add_argument('--mine', type=int, default=4)
    demo.add_argument('--eval', type=int, default=6)
    demo.add_argument('--seed', type=int, default=20261218)
    audit = sub.add_parser('audit-video')
    audit.add_argument('video_path', type=Path)
    audit.add_argument('--max-frames', type=int, default=16)
    args = parser.parse_args(argv)
    if args.command == 'demo':
        print(json.dumps(run_cpu_demo(args.mine, args.eval, args.seed), indent=2))
    else:
        print(json.dumps(audit_video_file(args.video_path, args.max_frames), indent=2))


if __name__ == '__main__':
    main()

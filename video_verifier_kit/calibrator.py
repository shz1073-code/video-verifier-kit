"""Strict mine->eval verifier calibration: Pointwise-BCE vs BT-Margin-HN + Bootstrap/McNemar."""
from __future__ import annotations

from collections import defaultdict
import math
import random
from statistics import mean
from typing import Any, Callable

import numpy as np

from video_verifier_kit.diagnostics import diagnose_grpo_group

FEATURE_NAMES: tuple[str, ...] = (
    'l0_log_mad', 'l0_frozen_frac', 'l0_clipped', 'l0_hp_p95', 'l0_hf_ratio',
    'l0_overshoot', 'l0_cut_signal', 'l0_hdr_warn', 'l1_effective', 'l1_smoothness',
    'l1_jitter', 'l1_consistency', 'l2_quality', 'l2_motion', 'l2_consistency',
    'l2_instruction', 'l2_entropy', 'l2_p_clean',
)


def extract_features(funnel_res: dict[str, Any]) -> np.ndarray:
    """Extract 18 label-blind L0+L1+L2 features for a non-rejected funnel trajectory."""
    l0 = (funnel_res.get('l0') or {}).get('metrics') or {}
    alerts = set((funnel_res.get('l0') or {}).get('alerts') or [])
    l1 = funnel_res.get('l1') or {}
    l2 = funnel_res.get('l2') or {}
    cut_sig = min(1.0, float(l0.get('cut_ratio', 0.0)) / 10.0) * float(l0.get('hist_jump', 0.0))
    return np.asarray([
        np.log1p(max(0.0, float(l0.get('mad', 0.0)))),
        float(l0.get('frozen_fraction', 0.0)),
        float(l0.get('clipped', 0.0)),
        float(l0.get('hp_p95', 0.0)) / 50.0,
        float(l0.get('hf_ratio', 0.0)),
        float(l0.get('overshoot', 0.0)),
        cut_sig,
        1.0 if 'hdr' in alerts else 0.0,
        float(l1.get('effective', 0.0)),
        float(l1.get('smoothness', 0.0)),
        float(l1.get('jitter', 0.0)),
        float(l1.get('consistency', 0.0)),
        float(l2.get('quality', 0.0)),
        float(l2.get('motion', 0.0)),
        float(l2.get('consistency', 0.0)),
        float(l2.get('instruction', 0.0)),
        float(l2.get('score_entropy', 0.0)),
        float(l2.get('p_clean_reason', 0.0)),
    ], dtype=np.float64)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -40.0, 40.0)
    return np.where(zc >= 0.0, 1.0 / (1.0 + np.exp(-zc)), np.exp(zc) / (1.0 + np.exp(zc)))


def fit_scaler(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    return mu, sd


def bce_loss_and_grad(
    params: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    sample_weights: np.ndarray,
    l2_reg: float,
) -> tuple[float, np.ndarray]:
    """Class-balanced Pointwise Binary Cross-Entropy with exact analytical gradient."""
    if len(x) == 0:
        raise ValueError('empty feature matrix')
    if (sample_weights < 0.0).any() or float(sample_weights.sum()) <= 0.0:
        raise ValueError('sample_weights must be non-negative with positive sum')
    w, b = params[:-1], params[-1]
    logits = x @ w + b
    probs = _sigmoid(logits)
    ce = np.maximum(logits, 0.0) - logits * y + np.log1p(np.exp(-np.abs(logits)))
    w_sum = float(sample_weights.sum())
    loss = float((sample_weights * ce).sum() / w_sum + 0.5 * l2_reg * float(w @ w))
    diff = sample_weights * (probs - y) / w_sum
    gw = x.T @ diff + l2_reg * w
    gb = float(diff.sum())
    return loss, np.append(gw, gb)


def bt_margin_loss_and_grad(
    params: np.ndarray,
    x: np.ndarray,
    pairs: list[tuple[int, int, float]],
    *,
    gamma: float = 2.0,
    margin: float = 0.5,
    l2_reg: float = 0.5,
    score_reg: float = 0.05,
    anchor_y: np.ndarray | None = None,
    anchor_weight: float = 0.25,
) -> tuple[float, np.ndarray]:
    """Hard-Negative Weighted Bradley-Terry Pairwise Margin + Score Reg + Light BCE Anchor."""
    n = len(x)
    if n == 0:
        raise ValueError('empty feature matrix')
    w, b = params[:-1], params[-1]
    scores = x @ w + b
    grad_s = np.zeros(n, dtype=np.float64)
    pair_loss = 0.0
    if pairs:
        if any(wt < 0.0 or not math.isfinite(wt) for _, _, wt in pairs):
            raise ValueError('pair weights must be finite and non-negative')
        w_sum = sum(wt for _, _, wt in pairs)
        if w_sum <= 0.0:
            raise ValueError('pair weights must sum to a positive value')
        for ip, im, wt in pairs:
            if wt == 0.0:
                continue
            u = gamma * (scores[ip] - scores[im] - margin)
            sp = float(np.log1p(np.exp(-abs(u))) + max(-u, 0.0))
            pair_loss += wt * sp / w_sum
            sig_neg = float(_sigmoid(np.asarray([-u]))[0])
            coeff = -gamma * wt * sig_neg / w_sum
            grad_s[ip] += coeff
            grad_s[im] -= coeff

    reg_s = 0.5 * score_reg * float(np.mean(scores ** 2))
    grad_s += (score_reg / n) * scores

    anc_loss = 0.0
    if anchor_y is not None and anchor_weight > 0.0:
        pos = max(float((anchor_y > 0.5).sum()), 1.0)
        neg = max(float((anchor_y <= 0.5).sum()), 1.0)
        sw = np.where(anchor_y > 0.5, 0.5 / pos, 0.5 / neg)
        probs = _sigmoid(scores)
        ce = np.maximum(scores, 0.0) - scores * anchor_y + np.log1p(np.exp(-np.abs(scores)))
        anc_loss = anchor_weight * float((sw * ce).sum())
        grad_s += anchor_weight * sw * (probs - anchor_y)

    loss = float(pair_loss + reg_s + anc_loss + 0.5 * l2_reg * float(w @ w))
    gw = x.T @ grad_s + l2_reg * w
    gb = float(grad_s.sum())
    return loss, np.append(gw, gb)


def _optimize_adam(
    fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
    dim: int,
    steps: int = 500,
    lr: float = 0.05,
) -> np.ndarray:
    params = np.zeros(dim, dtype=np.float64)
    m = np.zeros(dim, dtype=np.float64)
    v = np.zeros(dim, dtype=np.float64)
    for t in range(1, steps + 1):
        _, g = fn(params)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * (g * g)
        mh = m / (1.0 - 0.9 ** t)
        vh = v / (1.0 - 0.999 ** t)
        params = params - lr * mh / (np.sqrt(vh) + 1e-8)
    return params


def _build_mine_pairs(
    rows: list[dict[str, Any]],
    appearance_floor: float = 0.50,
    hard_weight: float = 2.5,
) -> list[tuple[int, int, float]]:
    by_src: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        by_src[str(row['source_id'])].append(idx)
    pairs: list[tuple[int, int, float]] = []
    for idxs in by_src.values():
        pos = [i for i in idxs if rows[i]['tag'] == 'clean']
        neg = [i for i in idxs if rows[i]['tag'] != 'clean']
        for ip in pos:
            for im in neg:
                l2 = rows[im]['funnel'].get('l2') or {}
                l0_a = (rows[im]['funnel'].get('l0') or {}).get('alerts') or []
                l1_a = (rows[im]['funnel'].get('l1') or {}).get('alerts') or []
                is_hard = float(l2.get('quality', 0.0)) >= appearance_floor and bool(l0_a or l1_a)
                pairs.append((ip, im, hard_weight if is_hard else 1.0))
    return pairs


def fit_verifier_calibrator(
    mine_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    objective: str = 'bce',
    appearance_floor: float = 0.50,
    reg_grid: tuple[float, ...] = (0.25, 0.75, 1.5, 3.0),
) -> dict[str, Any]:
    """Fit scaler, L2 reg (LOSO-CV), and linear head ONLY on mine_rows; score eval_rows once."""
    if not mine_rows:
        raise ValueError('mine_rows cannot be empty')
    if not reg_grid:
        raise ValueError('reg_grid cannot be empty')
    mine_srcs = {str(r['source_id']) for r in mine_rows}
    eval_srcs = {str(r['source_id']) for r in eval_rows}
    if mine_srcs & eval_srcs:
        raise ValueError('source_id leakage between mine and eval splits')

    active = [r for r in mine_rows if (r['funnel'].get('l0') or {}).get('status') != 'REJECT']
    if not active:
        raise ValueError('no non-rejected mine rows available for fitting')
    x_raw = np.stack([extract_features(r['funnel']) for r in active])
    y_mine = np.asarray([1.0 if r['tag'] == 'clean' else 0.0 for r in active], dtype=np.float64)
    if not (y_mine > 0.5).any() or not (y_mine <= 0.5).any():
        raise ValueError('mine split must contain both clean and degraded active rows')
    srcs = [str(r['source_id']) for r in active]
    unique_srcs = sorted(set(srcs))

    def _train(sub_rows: list[dict[str, Any]], sx: np.ndarray, sy: np.ndarray, reg: float) -> tuple:
        mu, sd = fit_scaler(sx)
        xz = (sx - mu) / sd
        pos_n = max(float((sy > 0.5).sum()), 1.0)
        neg_n = max(float((sy <= 0.5).sum()), 1.0)
        sw = np.where(sy > 0.5, 0.5 / pos_n, 0.5 / neg_n)
        if objective == 'bce':
            params = _optimize_adam(lambda p: bce_loss_and_grad(p, xz, sy, sw, reg),
                                    xz.shape[1] + 1)
        elif objective == 'bt_margin':
            pairs = _build_mine_pairs(sub_rows, appearance_floor=appearance_floor)
            params = _optimize_adam(
                lambda p: bt_margin_loss_and_grad(
                    p, xz, pairs, gamma=2.0, margin=0.5, l2_reg=reg, score_reg=0.05,
                    anchor_y=sy, anchor_weight=0.25,
                ),
                xz.shape[1] + 1,
            )
        else:
            raise ValueError(f'unknown objective: {objective}')
        return mu, sd, params

    best_reg, best_cv = reg_grid[0], -1.0
    if len(unique_srcs) >= 2:
        for reg in reg_grid:
            wins: list[int] = []
            acc: list[int] = []
            for hold in unique_srcs:
                tr = [i for i, s in enumerate(srcs) if s != hold]
                va = [i for i, s in enumerate(srcs) if s == hold]
                if not tr or not (y_mine[tr] > 0.5).any() or not (y_mine[tr] <= 0.5).any():
                    continue
                mu, sd, params = _train([active[i] for i in tr], x_raw[tr], y_mine[tr], reg)
                va_scores = _sigmoid(((x_raw[va] - mu) / sd) @ params[:-1] + params[-1])
                va_y = y_mine[va]
                for sv, yv in zip(va_scores, va_y):
                    acc.append(int((float(sv) >= 0.5) == (yv > 0.5)))
                for ps in [float(s) for s, yv in zip(va_scores, va_y) if yv > 0.5]:
                    for ns in [float(s) for s, yv in zip(va_scores, va_y) if yv <= 0.5]:
                        wins.append(int(ps > ns))
            cv_score = 0.5 * (mean(wins) if wins else 0.0) + 0.5 * (mean(acc) if acc else 0.0)
            if cv_score > best_cv:
                best_cv, best_reg = cv_score, reg

    mu, sd, params = _train(active, x_raw, y_mine, best_reg)
    eval_verdicts: dict[str, dict[str, Any]] = {}
    for row in eval_rows:
        f = row['funnel']
        tid = str(row['trajectory_id'])
        if (f.get('l0') or {}).get('status') == 'REJECT':
            eval_verdicts[tid] = {
                'reward': 0.0, 'admit': False, 'calls': 0, 'components': {'gate': 0.0},
            }
            continue
        xz = (extract_features(f) - mu) / sd
        logit = float(xz @ params[:-1] + params[-1])
        prob = float(_sigmoid(np.asarray([logit]))[0])
        contribs = {name: float(xz[j] * params[j]) for j, name in enumerate(FEATURE_NAMES)}
        eval_verdicts[tid] = {
            'reward': prob, 'admit': bool(prob >= 0.5), 'calls': int(f['calls']),
            'logit': logit, 'components': contribs,
        }
    return {
        'objective': objective,
        'selected_l2_reg': best_reg,
        'mine_loso_cv': best_cv,
        'top_weights': sorted(
            [(name, float(params[j])) for j, name in enumerate(FEATURE_NAMES)],
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )[:6],
        'eval_verdicts': eval_verdicts,
    }


def exact_mcnemar(base_only: int, cand_only: int) -> float:
    """Two-sided exact binomial McNemar p-value computed in exact log-space."""
    if min(base_only, cand_only) < 0:
        raise ValueError('negative discordant count')
    n = base_only + cand_only
    if n == 0:
        return 1.0
    k = min(base_only, cand_only)
    log_n_fact = math.lgamma(n + 1)
    log_half_n = n * math.log(2.0)
    log_terms = [
        log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_half_n
        for i in range(k + 1)
    ]
    max_log = max(log_terms)
    log_tail = max_log + math.log(sum(math.exp(t - max_log) for t in log_terms))
    log_p = math.log(2.0) + log_tail
    if log_p >= 0.0:
        return 1.0
    return min(1.0, math.exp(log_p))


def paired_cluster_bootstrap(
    paired_values: list[tuple[float, float]],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired cluster Bootstrap 95% CI on `(baseline, candidate)` source-level metrics."""
    if not paired_values:
        raise ValueError('paired_values cannot be empty')
    rng = random.Random(seed)
    n = len(paired_values)
    obs_base = mean(a for a, _ in paired_values)
    obs_cand = mean(b for _, b in paired_values)
    deltas = []
    for _ in range(n_resamples):
        sample = [paired_values[rng.randrange(n)] for _ in range(n)]
        deltas.append(mean(b - a for a, b in sample))
    deltas.sort()
    lo = deltas[int(0.025 * (n_resamples - 1))]
    hi = deltas[int(0.975 * (n_resamples - 1))]
    return {
        'baseline': float(obs_base),
        'candidate': float(obs_cand),
        'delta': float(obs_cand - obs_base),
        'ci_low': float(lo),
        'ci_high': float(hi),
    }


def evaluate_arm_vs_baseline(
    eval_rows: list[dict[str, Any]],
    cand_verdicts: dict[str, dict[str, Any]],
    base_verdicts: dict[str, dict[str, Any]],
    *,
    max_leak: float = 0.10,
    min_clean: float = 0.75,
) -> dict[str, Any]:
    """Evaluate a verifier arm on unseen eval groups with Bootstrap CI, McNemar, GRPO, and Gate."""
    if not eval_rows:
        raise ValueError('eval_rows cannot be empty')
    groups: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in eval_rows:
        groups[str(row['source_id'])][str(row['tag'])] = row

    rank_pairs: list[tuple[float, float]] = []
    top_pairs: list[tuple[float, float]] = []
    clean_pairs: list[tuple[float, float]] = []
    leak_pairs: list[tuple[float, float]] = []
    call_pairs: list[tuple[float, float]] = []
    grpo_leaks = 0
    grpo_total = 0

    for src_id, grp in sorted(groups.items()):
        if 'clean' not in grp:
            raise ValueError(f'eval group {src_id} missing clean trajectory')
        ref_id = str(grp['clean']['trajectory_id'])
        bad_ids = [str(r['trajectory_id']) for t, r in sorted(grp.items()) if t != 'clean']
        if not bad_ids:
            raise ValueError(f'eval group {src_id} missing degraded trajectories')
        all_ids = [ref_id, *bad_ids]

        diag = diagnose_grpo_group(
            [cand_verdicts[tid]['reward'] for tid in all_ids],
            [cand_verdicts[tid].get('components', {}) for tid in all_ids],
            [False, *[True] * len(bad_ids)],
        )
        grpo_leaks += len(diag['leak_indices'])
        grpo_total += len(bad_ids)

        def _extract(vmap: dict[str, dict[str, Any]]) -> tuple[float, float, float, float, float]:
            ref = vmap[ref_id]
            bads = [vmap[tid] for tid in bad_ids]
            wins = [ref['reward'] > b['reward'] for b in bads]
            return (
                mean(wins),
                float(all(wins)),
                float(ref['admit']),
                mean(float(b['admit']) for b in bads),
                mean(float(vmap[tid]['calls']) for tid in all_ids),
            )

        b_vals = _extract(base_verdicts)
        c_vals = _extract(cand_verdicts)
        rank_pairs.append((b_vals[0], c_vals[0]))
        top_pairs.append((b_vals[1], c_vals[1]))
        clean_pairs.append((b_vals[2], c_vals[2]))
        leak_pairs.append((b_vals[3], c_vals[3]))
        call_pairs.append((b_vals[4], c_vals[4]))

    top_base_only = sum(int(a == 1.0 and b == 0.0) for a, b in top_pairs)
    top_cand_only = sum(int(a == 0.0 and b == 1.0) for a, b in top_pairs)
    rank_stats = paired_cluster_bootstrap(rank_pairs)
    clean_stats = paired_cluster_bootstrap(clean_pairs)
    leak_stats = paired_cluster_bootstrap(leak_pairs)
    call_stats = paired_cluster_bootstrap(call_pairs)
    top_stats = paired_cluster_bootstrap(top_pairs)
    top_stats['mcnemar_p'] = exact_mcnemar(top_base_only, top_cand_only)

    passed = (leak_stats['candidate'] <= max_leak) and (clean_stats['candidate'] >= min_clean)
    return {
        'rank': rank_stats,
        'top1': top_stats,
        'clean_retention': clean_stats,
        'degraded_leak': leak_stats,
        'l2_call_rate': call_stats,
        'grpo_degraded_pos_adv': grpo_leaks,
        'grpo_degraded_total': grpo_total,
        'release_gate': 'PASS' if passed else 'BLOCK',
    }

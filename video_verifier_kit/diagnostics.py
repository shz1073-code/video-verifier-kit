"""Post-training GRPO advantage diagnostics and strict split-isolated DPO hard-negative mining."""
from __future__ import annotations

from typing import Any

import numpy as np

from video_verifier_kit.rubric import AXES


def component_scores(funnel_result: dict[str, Any]) -> dict[str, float]:
    """Decompose a funnel verdict into additive reward terms summing to the emitted reward."""
    scores = dict.fromkeys((*AXES, 'effective', 'smoothness', 'appearance'), 0.0)
    if not funnel_result.get('calls') and funnel_result.get('l1') is None:
        if funnel_result.get('reward'):
            scores['gate'] = float(funnel_result['reward'])
        return scores
    motion = funnel_result.get('l1')
    semantic = funnel_result.get('l2')
    weight = float(funnel_result['l0']['coefficient']) if funnel_result.get('l0') else 1.0
    if motion is not None:
        weight *= 1.0 - 0.65 * float(motion['jitter'])
        amount = weight * (0.35 if semantic is not None else 1.0)
        scores.update(
            effective=amount * 0.35 * float(motion['effective']),
            smoothness=amount * 0.40 * float(motion['smoothness']),
            appearance=amount * 0.25 * float(motion['consistency']),
        )
    if semantic is not None:
        factor = weight * (0.65 if motion is not None else 1.0) / 4.0
        for axis in AXES:
            scores[axis] = factor * float(semantic[axis])
    return scores


def diagnose_grpo_group(
    rewards: list[float],
    components: list[dict[str, float]],
    is_degraded: list[bool],
    *,
    collapse_eps: float = 1e-4,
    dominance_threshold: float = 0.70,
) -> dict[str, Any]:
    """Audit one GRPO candidate group for variance collapse, dim dominance, and bad pos-adv."""
    if len(rewards) < 2 or len(components) != len(rewards) or len(is_degraded) != len(rewards):
        raise ValueError('group rewards, components, and is_degraded must share length >= 2')
    arr = np.asarray(rewards, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError('non-finite rewards detected')
    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    collapsed = sd <= collapse_eps
    adv = np.zeros(len(arr), dtype=np.float64) if collapsed else (arr - mu) / (sd + 1e-8)

    keys = sorted(set().union(*components)) if components else []
    variances = {k: float(np.var([float(c.get(k, 0.0)) for c in components])) for k in keys}
    total_var = sum(variances.values())
    top_dim = max(keys, key=lambda k: variances[k]) if total_var > 0.0 else None
    share = (variances[top_dim] / total_var) if top_dim is not None else 0.0
    leaks = [
        idx for idx, (a, bad) in enumerate(zip(adv, is_degraded))
        if bad and float(a) > 1e-8
    ]
    return {
        'mean': mu,
        'std': sd,
        'rewards': [float(v) for v in arr],
        'advantages': [float(v) for v in adv],
        'collapse': bool(collapsed),
        'variances': variances,
        'top_dimension': top_dim,
        'dominance_share': float(share),
        'dominated': bool(share >= dominance_threshold and total_var > 0.0),
        'leak_indices': leaks,
        'positive_leak': bool(leaks),
    }


def mine_dpo_pairs(
    rows: list[dict[str, Any]],
    *,
    min_margin: float = 0.10,
    appearance_floor: float = 0.50,
) -> list[dict[str, Any]]:
    """Mine strict split-isolated (`split == 'mine'`) DPO preference pairs with hard-neg tags."""
    by_group: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if row.get('split') != 'mine':
            continue
        key = (str(row['source_id']), str(row.get('prompt', '')))
        by_group.setdefault(key, []).append(row)

    pairs: list[dict[str, Any]] = []
    for (source_id, prompt), group in sorted(by_group.items()):
        cleans = [r for r in group if r.get('tag') == 'clean']
        if len(cleans) != 1:
            continue
        win = cleans[0]
        if not win['funnel']['admit']:
            continue
        for lose in group:
            if lose is win:
                continue
            gap = float(win['funnel']['reward']) - float(lose['funnel']['reward'])
            if gap < min_margin or gap <= 0.0:
                continue
            alerts: list[str] = []
            for tier in ('l0', 'l1'):
                layer = lose['funnel'].get(tier)
                if layer:
                    alerts.extend(layer.get('alerts') or [])
            pure_l2 = (lose.get('pure') or {}).get('l2') or lose['funnel'].get('l2') or {}
            appearance = float(pure_l2.get('quality', 0.0))
            pairs.append({
                'source_id': source_id,
                'prompt': prompt,
                'win_id': str(win['trajectory_id']),
                'lose_id': str(lose['trajectory_id']),
                'lose_tag': str(lose['tag']),
                'margin': gap,
                'alerts': alerts,
                'appearance_score': appearance,
                'hard_negative': bool(alerts and appearance >= appearance_floor),
                'destination': 'review_only',
            })
    return pairs

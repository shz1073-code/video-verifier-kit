"""Label-blind VLM judge protocol, expected-logit de-saturation, calibration, and AB/BA audit."""
from __future__ import annotations

from hashlib import sha256
import math
import random
from typing import Any, Protocol

import numpy as np

AXES: tuple[str, ...] = ('quality', 'motion', 'consistency', 'instruction')
REASONS: tuple[str, ...] = (
    'continuous',
    'frozen',
    'oversharpened or clipped',
    'shake or flicker',
    'abrupt scene change',
    'missing or black frames',
    'other inconsistency',
)
RUBRIC_PROMPT = (
    'Review one ordered sequence. Task: {prompt}\n'
    'Score four axes independently, 0 worst to 9 best: visual clarity and aesthetics;\n'
    'plausible smooth motion (penalize repeated stills and shaking); same subject and setting;\n'
    'instruction adherence. Then identify the main issue: A no clear defect, B frozen,\n'
    'C oversharpened/clipped, D shaking/flickering, E hard scene cut, F blackout, G other.\n'
    'Reply with four single digits then one letter separated by spaces. No prose.'
)
PAIR_PROMPT = (
    'Choose the better of two ordered videos for this task: {prompt}\n'
    'Evaluate detail, plausible movement, subject continuity and adherence. Avoid freezing,\n'
    'clipping, cuts, flicker and blackout. Reply A for first, B for second or T for tie.'
)


class VideoJudge(Protocol):
    """Minimal label-blind judge interface: only ordered pixels and task prompt enter."""

    name: str

    def score(self, frames: np.ndarray, prompt: str) -> dict[str, Any]: ...

    def compare(
        self, first: np.ndarray, second: np.ndarray, prompt: str
    ) -> dict[str, Any]: ...


def build_rubric(values: list[float], reason_idx: int) -> dict[str, Any]:
    if (
        len(values) != 4
        or not all(0.0 <= v <= 1.0 for v in values)
        or not 0 <= reason_idx < len(REASONS)
    ):
        raise ValueError('invalid rubric scores or reason index')
    return {
        **dict(zip(AXES, values)),
        'total': float(sum(values) / 4.0),
        'attribution': REASONS[reason_idx],
    }


def expected_rubric_from_logits(
    digit_logits: np.ndarray,
    reason_logits: np.ndarray | None = None,
    *,
    level_values: np.ndarray | list[float] | tuple[float, ...] | None = None,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Zero-extra-cost softmax expectation over arbitrary (K, M) rubric logits plus entropy.

    Backward compatible with (4, 10) digit_logits + (7,) reason_logits calls while supporting
    arbitrary axis counts K >= 1, level counts M >= 2, custom level_values, and temperature.
    """
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError('temperature must be finite and > 0')

    logits = np.asarray(digit_logits, dtype=np.float64)
    if (
        logits.ndim != 2
        or logits.shape[0] < 1
        or logits.shape[1] < 2
        or not np.isfinite(logits).all()
    ):
        raise ValueError('expected finite 2D (K, M) digit_logits array with K >= 1, M >= 2')

    _, n_levels = logits.shape
    if level_values is None:
        grid = np.linspace(0.0, 1.0, n_levels, dtype=np.float64)
    else:
        grid = np.asarray(level_values, dtype=np.float64)
        if grid.shape != (n_levels,) or not np.isfinite(grid).all():
            raise ValueError(f'expected finite ({n_levels},) level_values array')

    scaled = logits / temp
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs = probs / probs.sum(axis=1, keepdims=True)
    expected = (probs * grid[None, :]).sum(axis=1)
    lo_bound = float(grid.min())
    hi_bound = float(grid.max())
    expected = np.clip(expected, lo_bound, hi_bound)
    entropy = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1)

    p_clean_reason: float | None = None
    if reason_logits is not None:
        r_logits = np.asarray(reason_logits, dtype=np.float64)
        if r_logits.ndim != 1 or len(r_logits) < 1 or not np.isfinite(r_logits).all():
            raise ValueError('expected finite non-empty 1D reason_logits array')
        r_scaled = r_logits / temp
        r_shift = r_scaled - r_scaled.max()
        r_probs = np.exp(r_shift)
        r_probs = r_probs / r_probs.sum()
        p_clean_reason = float(r_probs[0])

    return {
        'expected_axes': [float(v) for v in expected],
        'expected_total': float(np.clip(expected.mean(), lo_bound, hi_bound)),
        'score_entropy': float(entropy.mean()),
        'p_clean_reason': p_clean_reason,
    }


def _validate_binary_calibration_inputs(
    probs: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if p.ndim != 1 or y.ndim != 1 or len(p) == 0 or len(p) != len(y):
        raise ValueError('probs and labels must be non-empty 1D arrays of matching length')
    if not (np.isfinite(p).all() and np.isfinite(y).all()):
        raise ValueError('probs and labels must be finite')
    if (p < 0.0).any() or (p > 1.0).any():
        raise ValueError('probs must lie in [0, 1]')
    if not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError('labels must be binary {0, 1}')
    return p, y


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Mean squared probability calibration error: mean((probs - labels)^2)."""
    p, y = _validate_binary_calibration_inputs(probs, labels)
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Equal-width Expected Calibration Error (ECE) over [0, 1]."""
    if type(n_bins) is not int or n_bins < 1:
        raise ValueError('n_bins must be a positive integer')
    p, y = _validate_binary_calibration_inputs(probs, labels)
    bin_ids = np.minimum((p * n_bins).astype(np.int64), n_bins - 1)
    n = float(len(p))
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        count = int(mask.sum())
        if count > 0:
            conf = float(p[mask].mean())
            acc = float(y[mask].mean())
            ece += (count / n) * abs(acc - conf)
    return float(ece)


def _normalize_choice(raw: Any) -> str:
    choice = str(raw).strip().upper()
    if choice not in ('A', 'B', 'T'):
        raise ValueError(f'invalid pairwise choice: {raw!r}')
    return choice


def swap_audit(first_pass: dict[str, Any], second_pass: dict[str, Any]) -> dict[str, Any]:
    """Canonicalize bidirectional AB / BA pairwise judge outputs to measure position bias."""
    sign = {'A': 1, 'T': 0, 'B': -1}
    ab = sign[_normalize_choice(first_pass['choice'])]
    ba = -sign[_normalize_choice(second_pass['choice'])]
    return {
        'ab': first_pass,
        'ba': second_pass,
        'flip': bool(ab * ba == -1),
        'consistent': bool(ab == ba),
        'winner': int(np.sign(ab + ba)),
        'stable': bool(ab == ba and ab != 0),
        'corrected_margin': float((first_pass['margin'] - second_pass['margin']) / 2.0),
    }


def summarize_swap_trials(trials: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate flip rate, consistency, stability, first-position win bias, and accuracy."""
    if not trials:
        raise ValueError('expected at least one swap trial')
    n = float(len(trials))
    first_wins = sum(
        int(_normalize_choice(t[order]['choice']) == 'A')
        for t in trials for order in ('ab', 'ba')
    ) / (2.0 * n)
    return {
        'trials': float(len(trials)),
        'pair_accuracy': sum(float(bool(t.get('correct', False))) for t in trials) / n,
        'flip_rate': sum(float(bool(t['flip'])) for t in trials) / n,
        'consistency_rate': sum(float(bool(t['consistent'])) for t in trials) / n,
        'stable_rate': sum(float(bool(t['stable'])) for t in trials) / n,
        'tie_rate': sum(float(t['winner'] == 0) for t in trials) / n,
        'first_position_win_rate': float(first_wins),
    }


class MockPixelJudge:
    """Deterministic CPU pixel judge modeling VLM high-contrast bias and position bias."""

    name = 'deterministic_pixel_mock'

    def __init__(
        self,
        seed: int = 20261218,
        noise: float = 0.04,
        position_bias: float = 0.06,
        score_mode: str = 'expected',
    ) -> None:
        self.seed = seed
        self.noise = noise
        self.position_bias = position_bias
        self.score_mode = score_mode

    def score(self, frames: np.ndarray, prompt: str) -> dict[str, Any]:
        key = sha256(frames.tobytes() + prompt.encode('utf-8')).digest()
        rng = random.Random(self.seed + int.from_bytes(key[:8], 'big'))
        gray = frames.mean(axis=-1)
        contrast = float(np.mean(gray.std(axis=(1, 2))))
        delta = np.abs(np.diff(gray, axis=0)).mean(axis=(1, 2))
        raw_vals = [
            0.52 + contrast / 155.0,
            0.25 + float(delta.mean()) / 18.0,
            1.0 - float(delta.mean()) / 90.0,
            0.82 - float(delta.max()) / 200.0,
        ]
        reason = (
            5 if float(gray.mean(axis=(1, 2)).min()) < 3.0
            else 1 if float(delta.max()) < 0.25
            else 4 if float(delta.max()) > 50.0
            else 3 if float(delta.mean()) > 22.0
            else 2 if contrast > 72.0
            else 0
        )
        clipped = [
            min(1.0, max(0.0, float(v) + rng.uniform(-self.noise, self.noise)))
            for v in raw_vals
        ]
        # Construct peaked logits around each axis so greedy vs expected behavior is testable
        grid = np.arange(10, dtype=np.float64) / 9.0
        digit_logits = np.stack([
            -12.0 * (grid - val) ** 2 for val in clipped
        ])
        reason_logits = np.full(len(REASONS), -2.5, dtype=np.float64)
        reason_logits[reason] = 1.5
        exp = expected_rubric_from_logits(digit_logits, reason_logits)
        discrete_axes = [float(np.argmax(digit_logits[i])) / 9.0 for i in range(4)]
        active = exp['expected_axes'] if self.score_mode == 'expected' else discrete_axes
        out = build_rubric(active, reason)
        out.update(
            discrete_axes=discrete_axes,
            discrete_total=float(sum(discrete_axes) / 4.0),
            expected_axes=exp['expected_axes'],
            expected_total=float(exp['expected_total']),
            score_entropy=float(exp['score_entropy']),
            p_clean_reason=float(exp['p_clean_reason']),
            score_mode=self.score_mode,
        )
        return out

    def compare(
        self, first: np.ndarray, second: np.ndarray, prompt: str
    ) -> dict[str, Any]:
        delta = float(self.score(first, prompt)['total'] - self.score(second, prompt)['total'])
        margin = delta + self.position_bias
        choice = 'A' if margin > 0.0 else 'B' if margin < 0.0 else 'T'
        return {'choice': choice, 'margin': float(margin)}

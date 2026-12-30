"""Three-tier CPU-first video quality funnel: L0 physical gate, L1 optical flow, L2 VLM hook."""
from __future__ import annotations

from typing import Any

import numpy as np

from video_verifier_kit.rubric import VideoJudge

DEFAULT_PHYSICAL_RULES: dict[str, float] = {
    'mad': 0.2,
    'frozen': 0.85,
    'low': 0.45,
    'black': 4.0,
    'white': 251.0,
    'max_blank_fraction': 0.0,
    'noise': 215.0,
    'cut_mad': 38.0,
    'cut_ratio': 3.0,
    'cut_ratio_strong': 4.5,
    'hist_jump': 0.35,
    'min_corr': 0.35,
    'clipped': 0.16,
    'halo_clipped': 0.004,
    'hp_p95': 15.0,
    'hf_ratio': 0.95,
    'saturation': 246.0,
    'sharp': 65.0,
    'penalty': 0.55,
}


def _require_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "OpenCV is required for video I/O. Install via: pip install 'video-verifier-kit[video]'"
        ) from exc
    return cv2


def _resolve_color_order(color_order: str) -> str:
    order = color_order.lower()
    if order not in ('bgr', 'rgb'):
        raise ValueError(f'unsupported color_order: {color_order}')
    return order


def to_grayscale(frames: np.ndarray, color_order: str = 'bgr') -> np.ndarray:
    """Validate `(T, H, W, 3)` uint8 BGR/RGB video frames and convert to uint8 grayscale."""
    cv2 = _require_cv2()
    order = _resolve_color_order(color_order)
    if frames.ndim != 4 or frames.shape[-1] != 3 or len(frames) < 3 or frames.dtype != np.uint8:
        raise ValueError('expected uint8 frames with shape (T>=3, H, W, 3)')
    code = cv2.COLOR_BGR2GRAY if order == 'bgr' else cv2.COLOR_RGB2GRAY
    return np.stack([cv2.cvtColor(frame, code) for frame in frames])


def sample_frames(
    frames: np.ndarray,
    budget: int,
    policy: str = 'uniform',
    color_order: str = 'bgr',
) -> list[int]:
    """Select `budget` chronological frame indices uniformly or around peak pixel transitions."""
    n = len(frames)
    if not 2 <= budget <= n:
        raise ValueError('frame budget must satisfy 2 <= budget <= len(frames)')
    if policy == 'uniform':
        return np.linspace(0, n - 1, budget).round().astype(int).tolist()
    if policy != 'adaptive':
        raise ValueError(f'unknown sampling policy: {policy}')
    gray = to_grayscale(frames, color_order=color_order).astype(np.float32)
    changes = np.abs(np.diff(gray, axis=0))
    salience = changes.mean((1, 2)) + changes.std((1, 2))
    selected = {0, n - 1}
    for idx in np.argsort(-salience, kind='stable'):
        for cand in (int(idx) + 1, int(idx)):
            if len(selected) < budget:
                selected.add(cand)
    return sorted(selected)


def check_physical(
    frames: np.ndarray,
    rules: dict[str, float] | None = None,
    color_order: str = 'bgr',
) -> dict[str, Any]:
    """L0 CPU physical gate: rejects frozen/blank/noise/cuts and penalizes HDR ringing."""
    cv2 = _require_cv2()
    order = _resolve_color_order(color_order)
    cfg = {**DEFAULT_PHYSICAL_RULES, **(rules or {})}
    gray = to_grayscale(frames, color_order=order)
    gray_f = gray.astype(np.float32)
    mad = np.abs(np.diff(gray_f, axis=0)).mean((1, 2))
    hsv_code = cv2.COLOR_BGR2HSV if order == 'bgr' else cv2.COLOR_RGB2HSV
    sat = np.stack([cv2.cvtColor(f, hsv_code)[:, :, 1] for f in frames])
    edges = [float(cv2.Laplacian(f, cv2.CV_32F).std()) for f in gray]
    blur = np.stack([cv2.GaussianBlur(g, (5, 5), 1.1) for g in gray_f])
    hp_p95 = float(np.percentile(np.abs(gray_f - blur), 95))
    std_mean = float(gray_f.std((1, 2)).mean())
    hf_ratio = float(np.mean(edges) / (std_mean + 1e-6))
    iqr = float(np.percentile(gray_f, 75) - np.percentile(gray_f, 25))
    if iqr < 1e-3:
        overshoot = 0.0 if hp_p95 <= 1e-6 else float(hp_p95 / max(std_mean, 1.0))
    else:
        overshoot = float(hp_p95 / (iqr + 1e-6))

    flat = gray_f.reshape(len(gray_f), -1)
    flat = flat - flat.mean(1, keepdims=True)
    norms = np.linalg.norm(flat, axis=1).clip(1e-6)
    min_corr = float(((flat[1:] * flat[:-1]).sum(1) / (norms[1:] * norms[:-1])).min())
    hist = np.stack([np.histogram(g, 32, (0, 256))[0] / g.size for g in gray])
    jump = np.abs(np.diff(hist, axis=0)).sum(1) / 2.0

    metrics = {
        'mad': float(mad.mean()),
        'frozen_fraction': float((mad < cfg['mad']).mean()),
        'black_fraction': float((gray.mean((1, 2)) < cfg['black']).mean()),
        'white_fraction': float((gray.mean((1, 2)) > cfg['white']).mean()),
        'saturation_p95': float(np.percentile(sat, 95)),
        'clipped': float(((gray < 3) | (gray > 252)).mean()),
        'laplace_max': float(max(edges)),
        'hp_p95': hp_p95,
        'hf_ratio': hf_ratio,
        'overshoot': overshoot,
        'min_corr': min_corr,
        'cut_mad': float(mad.max()),
        'hist_jump': float(jump.max()),
        'cut_ratio': float(mad.max() / (float(np.median(mad)) + 1.0)),
    }
    reject: list[str] = []
    warn: list[str] = []
    if metrics['frozen_fraction'] >= cfg['frozen'] or metrics['mad'] < cfg['mad']:
        reject.append('frozen')
    if (
        metrics['black_fraction'] > cfg['max_blank_fraction']
        or metrics['white_fraction'] > cfg['max_blank_fraction']
    ):
        reject.append('blank')
    if max(edges) > cfg['noise']:
        reject.append('noise')
    strong_cut = (
        metrics['cut_ratio'] > cfg['cut_ratio_strong']
        and metrics['hist_jump'] > cfg['hist_jump']
        and metrics['min_corr'] < cfg['min_corr']
    )
    if (metrics['cut_mad'] > cfg['cut_mad'] and metrics['cut_ratio'] > cfg['cut_ratio']) or (
        strong_cut
    ):
        reject.append('cut')
    halo_hdr = (
        metrics['clipped'] > cfg['halo_clipped']
        and metrics['hp_p95'] > cfg['hp_p95']
        and metrics['hf_ratio'] > cfg['hf_ratio']
    )
    if (
        metrics['clipped'] > cfg['clipped']
        or (metrics['saturation_p95'] > cfg['saturation'] and max(edges) > cfg['sharp'])
        or halo_hdr
    ):
        warn.append('hdr')
    if metrics['frozen_fraction'] > cfg['low'] and 'frozen' not in reject:
        warn.append('low_activity')
    status = 'REJECT' if reject else 'PENALIZE' if warn else 'PASS'
    coeff = 0.0 if reject else cfg['penalty'] if warn else 1.0
    return {'metrics': metrics, 'alerts': reject + warn, 'status': status, 'coefficient': coeff}


def score_temporal(frames: np.ndarray, color_order: str = 'bgr') -> dict[str, Any]:
    """L1 CPU dense Farneback optical flow scorer: motion magnitude, reversals, flicker, jitter."""
    cv2 = _require_cv2()
    imgs = [
        cv2.resize(x, (96, 96), interpolation=cv2.INTER_AREA)
        for x in to_grayscale(frames, color_order=color_order)
    ]
    fields = np.stack([
        cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        if not np.array_equal(a, b) else np.zeros((*a.shape, 2), np.float32)
        for a, b in zip(imgs, imgs[1:])
    ])
    mags = np.linalg.norm(fields, axis=-1)
    speeds = np.percentile(mags, 95, axis=(1, 2))
    mask = mags >= np.maximum(0.15, speeds[:, None, None])
    vel = (fields * mask[..., None]).sum((1, 2)) / np.maximum(1, mask.sum((1, 2)))[:, None]
    denom = np.linalg.norm(vel[1:], axis=1) * np.linalg.norm(vel[:-1], axis=1)
    cosine = (vel[1:] * vel[:-1]).sum(1) / np.maximum(denom, 1e-6)
    reverse = float(np.mean((denom > 0.20) & (cosine < -0.5)))
    accel = float(np.mean(np.linalg.norm(np.diff(vel, axis=0), axis=1)))
    flicker = float(np.median(np.abs(np.diff([float(g.mean()) for g in imgs]))))
    jitter = min(1.0, 0.7 * reverse + 0.3 * min(1.0, accel / 6.0) + 0.45 * min(1.0, flicker / 18.0))
    dynamic = float(np.mean(speeds))
    smooth = 1.0 - jitter
    hist = np.stack([np.histogram(g, 32, (0, 256))[0] / g.size for g in imgs])
    consistency = float(np.minimum(hist[1:], hist[:-1]).sum(1).mean())
    effective = min(1.0, dynamic / 0.8) * smooth
    return {
        'dynamic': dynamic,
        'effective': effective,
        'smoothness': smooth,
        'jitter': jitter,
        'reversal': reverse,
        'acceleration': accel,
        'flicker': flicker,
        'consistency': consistency,
        'alerts': ['jitter'] if jitter > 0.55 else [],
    }


def run_funnel(
    frames: np.ndarray,
    prompt: str,
    judge: VideoJudge | None,
    *,
    budget: int = 4,
    sampling: str = 'uniform',
    threshold: float = 0.58,
    use_l0: bool = True,
    use_l1: bool = True,
    physical_rules: dict[str, float] | None = None,
    color_order: str = 'bgr',
) -> dict[str, Any]:
    """Run the 3-tier verification funnel, short-circuiting L2 GPU calls on L0 REJECT."""
    if not use_l0 and not use_l1 and judge is None:
        raise ValueError('at least one verification tier (L0, L1, or L2 judge) must be enabled')
    gate = check_physical(frames, physical_rules, color_order=color_order) if use_l0 else None
    if gate is not None and gate['status'] == 'REJECT':
        return {
            'l0': gate, 'l1': None, 'l2': None, 'calls': 0,
            'reward': 0.0, 'admit': False, 'indices': [],
        }
    motion = score_temporal(frames, color_order=color_order) if use_l1 else None
    indices = sample_frames(frames, min(budget, len(frames)), sampling, color_order=color_order)
    semantic = judge.score(frames[indices], prompt) if judge is not None else None
    reward = float(semantic['total']) if semantic is not None else 1.0
    if motion is not None:
        signal = (
            0.35 * motion['effective'] + 0.40 * motion['smoothness']
            + 0.25 * motion['consistency']
        )
        base = (0.65 * reward + 0.35 * signal) if semantic is not None else signal
        reward = base * (1.0 - 0.65 * motion['jitter'])
    if gate is not None:
        reward *= float(gate['coefficient'])
    return {
        'l0': gate,
        'l1': motion,
        'l2': semantic,
        'calls': int(semantic is not None),
        'reward': float(reward),
        'admit': bool(reward >= threshold),
        'indices': indices,
    }

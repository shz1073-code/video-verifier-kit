"""Procedural video stress-test generator and pluggable T2V/I2V diffusion adapter interface."""
from __future__ import annotations

from typing import Any, Protocol

import numpy as np

TAGS: tuple[str, ...] = (
    'clean',
    'static_ppt',
    'pseudo_hdr',
    'high_freq_jitter',
    'hard_cut_splice',
    'corrupt_black',
)


def _require_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "OpenCV is required for video I/O. Install via: pip install 'video-verifier-kit[video]'"
        ) from exc
    return cv2


class VideoGenerator(Protocol):
    """Pluggable interface for T2V/I2V diffusion models (Wan, CogVideoX, Hunyuan, etc.)."""

    name: str

    def generate(self, prompt: str, seed: int) -> np.ndarray: ...


def make_synthetic_clip(seed: int, n_frames: int = 16, size: int = 128) -> np.ndarray:
    """Create a smooth textured moving video clip `(T, H, W, 3)` uint8 BGR for CPU benchmarks."""
    cv2 = _require_cv2()
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    grain = rng.normal(0.0, 5.5, size=(size, size)).astype(np.float32)
    pattern = 8.0 * np.sin(xx * 0.9 + seed) * np.cos(yy * 0.8) + grain
    base_b = 75.0 + 24.0 * np.sin(xx / 18.0 + seed) + 18.0 * np.cos(yy / 22.0) + pattern
    base_g = 95.0 + 22.0 * np.cos(xx / 16.0 - seed * 0.5) + 18.0 * np.sin(yy / 19.0) + pattern
    base_r = 85.0 + 20.0 * np.sin((xx + yy) / 24.0 + seed * 0.3) + pattern
    bg = np.stack([base_b, base_g, base_r], axis=-1).clip(35, 200).astype(np.uint8)

    dx = float(rng.choice([-1.0, 1.0]) * rng.uniform(2.5, 4.2))
    dy = float(rng.uniform(-1.4, 1.4))
    cx0 = size * (0.28 if dx > 0 else 0.72)
    cy0 = size * rng.uniform(0.35, 0.65)
    radius = int(size * 0.14)
    color = tuple(int(c) for c in rng.integers(80, 210, size=3))

    frames: list[np.ndarray] = []
    for t in range(n_frames):
        frame = np.roll(bg, shift=(t, t * 2), axis=(0, 1)).copy()
        cx = int(np.clip(cx0 + dx * t, radius + 2, size - radius - 3))
        cy = int(np.clip(cy0 + dy * t, radius + 2, size - radius - 3))
        cv2.circle(frame, (cx, cy), radius, color, -1, lineType=cv2.LINE_AA)
        cv2.rectangle(
            frame, (max(4, cx - radius), max(4, cy - 6)),
            (min(size - 5, cx + radius), min(size - 5, cy + 6)), (180, 190, 210), 1,
        )
        frames.append(frame)
    return np.stack(frames, axis=0)


def apply_degradation(frames: np.ndarray, tag: str, seed: int = 0) -> np.ndarray:
    """Apply one of five controlled video-generation failure modes without mutating input."""
    out = frames.copy()
    rng = np.random.default_rng(seed + 997)
    if tag == 'clean':
        return out
    if tag == 'static_ppt':
        out[:] = out[0:1]
        return out
    if tag == 'pseudo_hdr':
        cv2 = _require_cv2()
        proc = []
        for f in out:
            hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.5, 0, 255)
            bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
            bgr = np.clip((bgr - 128.0) * 2.4 + 128.0, 0, 255).astype(np.uint8)
            blur = cv2.GaussianBlur(bgr, (5, 5), 1.0)
            sharp = cv2.addWeighted(bgr, 3.2, blur, -2.2, 0)
            proc.append(sharp)
        return np.stack(proc, axis=0)
    if tag == 'high_freq_jitter':
        proc = []
        for idx, f in enumerate(out):
            sign = 1 if idx % 2 == 0 else -1
            dx = sign * int(rng.integers(3, 6))
            dy = -sign * int(rng.integers(2, 5))
            shifted = np.roll(f, shift=(dy, dx), axis=(0, 1)).astype(np.float32)
            flicker = sign * float(rng.uniform(16.0, 26.0))
            proc.append(np.clip(shifted + flicker, 0, 255).astype(np.uint8))
        return np.stack(proc, axis=0)
    if tag == 'hard_cut_splice':
        cv2 = _require_cv2()
        mid = len(out) // 2
        h, w = out.shape[1], out.shape[2]
        base_size = max(h, w, 16)
        other = make_synthetic_clip(seed + 5000, n_frames=len(out), size=base_size)
        if other.shape[1] != h or other.shape[2] != w:
            other = np.stack([
                cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in other
            ], axis=0)
        other = (255 - other).astype(np.uint8)
        out[mid:] = other[mid:]
        return out
    if tag == 'corrupt_black':
        out[len(out) // 2] = 0
        return out
    raise ValueError(f'unknown degradation tag: {tag}')


def build_synthetic_benchmark(
    n_mine: int = 4,
    n_eval: int = 6,
    *,
    n_frames: int = 16,
    size: int = 128,
    seed: int = 20261218,
) -> list[dict[str, Any]]:
    """Build strictly separated `mine` and `eval` video groups across all 6 stress tags."""
    rows: list[dict[str, Any]] = []
    prompts = [
        'A colored sphere glides smoothly across a textured surface. Fixed camera.',
        'One moving subject crosses the frame continuously without cuts or flicker.',
    ]
    total = n_mine + n_eval
    for idx in range(total):
        split = 'mine' if idx < n_mine else 'eval'
        src_id = f'{split}_src_{idx:02d}'
        prompt = prompts[idx % len(prompts)]
        clean = make_synthetic_clip(seed + idx * 31, n_frames=n_frames, size=size)
        for tag in TAGS:
            frames = apply_degradation(clean, tag, seed=seed + idx * 31)
            rows.append({
                'split': split,
                'source_id': src_id,
                'trajectory_id': f'{src_id}__{tag}',
                'tag': tag,
                'prompt': prompt,
                'frames': frames,
            })
    return rows

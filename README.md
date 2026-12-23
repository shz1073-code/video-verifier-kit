# video-verifier-kit

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![CI](https://github.com/shz1073-code/video-verifier-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/shz1073-code/video-verifier-kit/actions)

**CPU-first 3-tier video verifier funnel, zero-cost expected-logit VLM de-saturation, pairwise position-bias auditing, and GRPO/DPO reward diagnostics.**

<p align="center">
  <img src="assets/video_verifier_v2_benchmark.png" alt="Video Verifier 5-Arm Ablation and Mixed-Gate GRPO Geometry" width="100%">
</p>

## Why This Exists

Running a Vision-Language Model directly as a video quality verifier or RL reward model runs into four concrete failure modes we hit on real hardware (`Qwen3.5-4B`, RTX 4090):

1. **Discrete greedy score saturation**: constrained `0..9` rubric decoding assigns identical full scores (`9 9 9 9`) to **52/72** clips, dragging pairwise clean win rate down to **8.3%**. Reading the exact softmax expectation $E[s_k] = \sum_{d=0}^{9} \frac{d}{9} P(d)$ from the **same** forward pass removes saturation (`52/72 -> 0/72`) and lifts pure-VLM rank win rate **8.3% -> 35.0%** (`46.7%` with transition-salient adaptive sampling) with zero extra GPU tokens.
2. **Pairwise judge position bias**: bidirectional AB/BA swapping on `Qwen3.5-4B` flipped decisions **51.7%** (uniform) to **66.7%** (adaptive) of the time, with **0.0%** stable directional calls.
3. **Wasted GPU budget on obvious physical defects**: frozen slides, blackouts, and hard scene cuts do not need a VLM. A lightweight CPU physical gate (`L0`) + dense Farneback optical-flow scorer (`L1`) cuts L2 GPU calls by **52.8%** (`597.8 ms -> 330.3 ms/video`).
4. **Reward-scale distortion in mixed hard-gated GRPO**: when `L0` hard-rejects obvious failures to `reward = 0.0`, those zeros pull down the GRPO group mean $\mu_G$. Under pairwise `BT-Margin-HN`, non-rejected degraded clips (e.g., oversharpened pseudo-HDR) sit above $\mu_G$ and receive **positive** group advantage (`18/60` leaks) despite matching **90.0%** ranking accuracy and **1.7%** admission leak. Anchoring negative probabilities near `0` with class-balanced `Pointwise-BCE` cuts degraded positive-advantage leaks by **55%** (`18/60 -> 8/60`).

---

## Verified Benchmark (`Qwen3.5-4B`, 12 Unseen Sources / 72 Eval Clips)

Measured under strict `mine` (6 sources, LOSO-CV) -> `eval` (12 unseen sources, 5 unseen rig groups) split isolation, with 1,000x paired source-level Bootstrap CIs and exact two-sided McNemar tests:

| Verifier Arm | Pairwise Clean Win | Group Top-1 (`p`) | Clean Retention | Degraded Leak | `pseudo_hdr` Block | L2 GPU Calls | GRPO Bad Pos-Adv | Gate (`leak<=10%, clean>=75%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Pure VLM (Greedy) | 8.3% | 0.0% | 58.3% | 75.0% | 8.3% | 100.0% | 35 / 60 | `BLOCK` |
| Pure VLM (Expected-Logit, 0-train) | 35.0% *(adapt. 46.7%)* | 0.0% | 58.3% | 75.0% | 8.3% | 100.0% | 39 / 60 | `BLOCK` |
| 3-Tier Funnel (Rules v2) | 86.7% | 66.7% (`0.0078`) | 50.0% | 10.0% | 50.0% | **47.2%** | 15 / 60 | `BLOCK` |
| **Funnel + Pointwise-BCE** *(mine-only)* | **90.0%** | **83.3%** (`0.00195`) | **83.3%** | **1.7%** | **91.7%** | **47.2%** | **8 / 60** | **`PASS`** |
| **Funnel + BT-Margin-HN** *(mine-only)* | **90.0%** | **83.3%** (`0.00195`) | **83.3%** | **1.7%** | **91.7%** | **47.2%** | 18 / 60 | **`PASS`** |

*Scope note: this controlled benchmark tests five deterministic physical/temporal failure modes (`static_ppt`, `pseudo_hdr`, `high_freq_jitter`, `hard_cut_splice`, `corrupt_black`) injected into real recordings. Extending to semantic hallucination or prompt-following in live T2V/I2V diffusion outputs requires plugging your generator into `VideoGenerator` and pairing `L2` semantic scores with blind human GSB labels.*

---

## Try It in 10 Seconds (Pure CPU)

Only `numpy` and `opencv-python-headless` are required. The built-in CPU demo reproduces the 3-tier funnel, AB/BA position-bias swap audit, strict `mine`-only DPO mining, and the `Pointwise-BCE` vs. `BT-Margin-HN` GRPO reward-leakage gap right on a laptop:

```bash
git clone https://github.com/shz1073-code/video-verifier-kit.git
cd video-verifier-kit
pip install -e ".[dev]"

# 1. End-to-end CPU funnel, swap bias, GRPO/DPO diagnostics, and BCE vs BT-Margin ablation
vvkit demo --mine 3 --eval 4

# 2. Audit any local MP4/AVI/MOV file through L0 physical + L1 optical-flow checks
vvkit audit-video path/to/generated.mp4 --max-frames 16

# 3. Run unit tests (including analytical vs finite-diff gradient checks)
pytest tests -q
```

---

## Python API

### Expected-Logit De-Saturation & Bidirectional Swap Audit

```python
import numpy as np
from video_verifier_kit import expected_rubric_from_logits, swap_audit

# Zero extra GPU tokens: pass raw (4, 10) digit logits + (7,) defect-reason logits from generate()
out = expected_rubric_from_logits(digit_logits, reason_logits)
# -> {'expected_axes': [...], 'expected_total': 0.842, 'score_entropy': 0.61, 'p_clean_reason': 0.89}

# Measure pairwise VLM order sensitivity across AB and BA passes
audit = swap_audit(ab_pass, ba_pass)
# -> {'flip': True/False, 'consistent': ..., 'winner': -1|0|1, 'corrected_margin': ...}
```

### 3-Tier Funnel & GRPO Group Diagnostics

```python
from video_verifier_kit import MockPixelJudge, component_scores, diagnose_grpo_group, run_funnel

judge = MockPixelJudge()  # Or plug in any custom VideoJudge (Qwen/vLLM/GPT-4o/Gemini)
verdict = run_funnel(frames, prompt="A red ball rolls smoothly across a wooden desk.", judge=judge)

diag = diagnose_grpo_group(
    rewards=[v["reward"] for v in group_verdicts],
    components=[component_scores(v) for v in group_verdicts],
    is_degraded=[False, True, True, True],
)
# Flags zero-variance collapse, single-dimension dominance (>=70% var), and degraded A_i > 0 leaks
```

---

## Modules

| Module | Responsibility |
|---|---|
| `video_verifier_kit.physical` | `L0` luminance-agnostic physical/cut/HDR gate, `L1` Farneback optical flow jitter scorer, uniform/adaptive frame sampling, `run_funnel()` |
| `video_verifier_kit.rubric` | Label-blind `VideoJudge` protocol, `expected_rubric_from_logits()`, bidirectional `swap_audit()`, deterministic `MockPixelJudge` |
| `video_verifier_kit.diagnostics` | Additive `component_scores()`, `diagnose_grpo_group()`, strict `mine`-only `mine_dpo_pairs()` hard-negative miner |
| `video_verifier_kit.calibrator` | Pure-NumPy `bce_loss_and_grad`, `bt_margin_loss_and_grad`, strict `mine -> eval` LOSO-CV calibrator, cluster Bootstrap CI & exact McNemar |
| `video_verifier_kit.stress` | Procedural textured video clips, 5 controlled degradations, pluggable `VideoGenerator` protocol |

## Related AI Infra Repositories

- **[vllm-multimodal-drift-lab](https://github.com/shz1073-code/vllm-multimodal-drift-lab)** — Hybrid KV-cache/linear-state capacity planner, async OpenAI SSE TTFT/TPOT/Goodput benchmarker, and 2x2 vLLM multimodal drift audit.
- **[agent-eval-harness](https://github.com/shz1073-code/agent-eval-harness)** — Zero-dependency eval & execution infra: SHA-256 verified `RunLedger`/`ReleaseGate`, contamination firewall, and SQLite WAL `LeaseQueue`.
- **[interventional-x](https://github.com/shz1073-code/interventional-x)** — End-to-end multimodal fluoroscopy video understanding and medical agent system where this verifier was developed.

## License

Apache License 2.0 — see [LICENSE](LICENSE).

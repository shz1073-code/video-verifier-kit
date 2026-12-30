# video-verifier-kit

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![CI](https://github.com/shz1073-code/video-verifier-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/shz1073-code/video-verifier-kit/actions)

> **Can I trust the reward signal & gradient I am optimizing?**

`video-verifier-kit` (`vvkit`) is a pure-NumPy verifier calibration, unbiased policy-gradient variance-reduction, and streaming doubly-robust auditing toolkit — with an optional `[video]` extra (`opencv-python-headless`) for CPU-first 3-tier video verification.

## Policy gradients without replacement · v0.7.0

![LoRA gradient error by estimator, reward and group size](assets/v10_wor_gumbel_pg.png)

On 192 Qwen3.5-4B development clips, four iid draws covered only 1.99 distinct
actions on average. Sampling four distinct actions reduced weighted sparse
gradient MSE by **79.8% versus shifted iid** and **89.6% versus RLOO**
with the WOR logit shift.

| Full-parameter MSE at G = 4 | Weighted sparse | Dense ordinal proxy |
|---|---:|---:|
| RLOO | 13.735 | 23.165 |
| OracleGamma-SN | 9.642 | 9.055 |
| Shifted-Inclusion (iid) | 7.079 | 4.744 |
| Gumbel-RB (mean ± MC SE) | 3.126 ± 0.022 | 2.674 ± 0.023 |
| WOR-HT (zero shift) | 1.502 | 2.957 |
| WOR-HT (logit shift) | **1.428** | **1.286** |
| WOR-HT (parameter oracle) | 1.312 | 0.896 |

The frozen 2.98M-parameter LoRA Gram gives exact risks except for Gumbel-RB
(4,096 draws per clip). Exact WOR integration supports K ≤ 12. The logit shift
needs all rewards. Ranked Gumbel weighting uses sampled rewards and O(G) work
after sampling. At G = 2, its weighted sparse MSE rose to **51.58** vs **16.29**
for shifted iid. On this grid Gumbel beat shifted iid only at G = 4 and 5.

The top-G indicators sum to G. A shared threshold cannot make them independent.
A 100,000-draw check found peak absolute coordinate bias estimates of 167.52
standard errors for naïve leave-one-out and 1.574 for the ranked correction.
Run `vvkit wor-demo` and see the [proof and usage guide](docs/WOR_GUMBEL_PG.md).

## Shifted and tilted Inclusion-PG · v0.6.0

![Exact gradient MSE by estimator and proposal temperature](assets/v9_generalized_inclusion_pg.png)

On 192 Qwen3.5-4B development clips, we used the frozen 2.98M-parameter LoRA score
Gram to calculate mean squared gradient error (MSE) exactly. Lower is better.
All rows use groups of 16. Only the last row samples off-policy.

| Estimator | V8 weighted sparse | Binary sparse | Dense graded |
|---|---:|---:|---:|
| RLOO | 2.7243 | 5.3952 | 4.8724 |
| SN-RLOO | 2.8712 | 4.1548 | 3.6271 |
| OracleGamma-SN | 2.2279 | 1.6757 | 1.5565 |
| Inclusion-PG, no shift | 1.1271 | 0.6789 | 1.7720 |
| Shifted-Inclusion-PG, logit optimum | **0.8802** | **0.5248** | **0.4808** |
| Shifted-Inclusion-PG, parameter oracle | 0.8485 | 0.5110 | 0.4453 |
| Tilted-Inclusion-PG, logit shift, τ = 2 | 0.2769 | 0.1985 | 0.1917 |

The logit shift cut weighted sparse MSE **60.5% vs OracleGamma-SN** and dense MSE
**90.1% vs RLOO**. It needs all action rewards but no pilot groups or parameter Gram.
The graded rewards use the ordinal proxy `max(0, 1 − |action − label| / 4)` on anonymous
classes. These are gradient errors, with no claim of clinical validity or training gains.

The logit shift lost to zero on 34 of 192 binary states. On flat states (maximum
probability below 0.4), dense MSE rose from 0.344 at τ = 1.5 to 0.399 at τ = 3.
A shift fitted on the same group can introduce bias. See the
[derivation and NumPy example](docs/GENERALIZED_INCLUSION_PG.md).

<p align="center">
  <img src="assets/v8_inclusion_pg_dominance.png" alt="Rao-Blackwellized Inclusion-PG Exact Score-Gram Dominance and Online GPU RLVR" width="100%">
</p>

## Verified RTX 4090 Empirical Results (`v0.5.0`, [full report](docs/V8_INCLUSION_PG.md))

On single-positive deterministic verifier rewards (exact $6^4 = 1,296$ enumeration parity `< 5e-16` bias, `< 2.3e-13` MSE error), zero-pilot **`Inclusion-PG`** weakly dominates every unbiased zero-on-miss baseline — including infeasible state-oracle `OracleGamma-SN` — on real 2.98M-parameter `Qwen3.5-4B` Rank-8 LoRA and real H1 heads:

| Benchmark | $G$ | RLOO | SN-RLOO | Gini-CovShrink-SN (pilot) | OracleGamma-SN (infeasible) | **Inclusion-PG (zero-pilot)** | vs. Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
| Real H1 (5-seed dev) | 4 / 16 | 40.19 / 7.89 | 44.99 / 5.55 | 23.38 / 4.46 | 21.87 / 3.82 | **18.19 / 1.81** | **`-16.8% / -52.6%`** |
| Real 2.98M `Qwen3.5-4B` LoRA | 4 / 16 | 13.73 / 2.72 | 16.08 / 2.87 | 9.76 / 2.29 | 9.64 / 2.23 | **8.40 / 1.13** | **`-12.9% / -49.4%`** |

- **Controlled online GPU RLVR (`G=4`)**: on H1 (5 seeds, 25 epochs), `Inclusion-PG` achieves `0.4856 ± 0.0056` dev Macro-F1 (**2.3x lower cross-seed SD** than `Gini-CovShrink-SN` `0.4841 ± 0.0130`, `cos = 0.9807`); on 2.98M `Qwen3.5-4B` LoRA (single seed 42, 60 updates, exact V7-2C schedule), it reaches `0.3206` dev Macro-F1 (`+5.44 pp` vs. SFT, rig 95% CI `[+2.68, +7.40 pp]`; vs. pilot-based `Gini-CovShrink-SN` `0.3395`, `Global-CovShrink-SN` `0.2571` with higher train objective `0.1837` / tighter `max_kl 0.2387`, `SN-RLOO` `0.2973`, `RLOO` `0.2733`), with highest step-1 probe cosine `0.8352` and 4-checkpoint mean probe cosine `0.6903` (single-seed trajectory variance applies) — using **zero offline pilot**.
- **Honest negative boundary (`Online-EB-CovShrink-SN`, `B=16`, seed 42)**: small-batch leave-prompt-out (`10.93` LoRA / `30.47` H1 seed-42 at `G=4`) and prequential (`10.45` / `25.82`) empirical-Bayes shrinkage suffer estimation variance and lose to fixed `Gini-CovShrink-SN` (`9.76` LoRA seed-42 / `23.38` H1 5-seed mean) and `Inclusion-PG` (`8.40` / `18.19`).

## Additional modules

1. **Rao-Blackwellized `Inclusion-PG` & `Online-EB-CovShrink-SN` (`video_verifier_kit.inclusion_pg`)**: strictly unbiased detached weights for sparse deterministic RLVR rewards (`1[N_a > 0] * (p_a / q_a) * R_a` using cancellation-free `log1p`/`expm1`), exact analytical full-parameter MSE matching exhaustive $6^4 = 1,296$ enumeration to `<1e-12`, cross-fitted LOPO/prequential `Online-EB-CovShrink-SN`, and explicit honest failure-boundary audits (`stochastic_reward_boundary_audit`, `tiny_prob_regime_audit`).
2. **Unified Policy-Gradient Dispatcher & Exact Oracles (`video_verifier_kit.pg_estimators`)**: `compute_advantages(method, ...)` across `reinforce`, `grpo`, `dr_grpo`, `rloo`, `naive_gate_decomp`, `sn_rloo` (peak-split numerically stable `score_norm_sq`), and `inclusion_pg`, plus exact $K^G$ enumeration via `exact_discrete_pg_audit()`.
3. **Generalized Rubric De-Saturation & Calibration (`video_verifier_kit.rubric`, `calibrator`)**: zero-extra-token softmax expected scores for arbitrary `(K, M)` rubric logits (`level_values`, `temperature`), `brier_score`, `expected_calibration_error`, bidirectional AB/BA `swap_audit`, and strict `mine -> eval` Pointwise-BCE vs. BT-Margin calibration.
4. **Verifier-Gradient Risk & Unique-Budget Streaming DR (`video_verifier_kit.verifier_risk`, `streaming_dr`)**: exact verifier-to-gradient error propagation (`exact_verifier_gradient_risk`), KKT floored PPS block allocation (`pps_block_probs`), strictly unbiased Horvitz-Thompson DR correction (`dr_block_correction`, `-60.47%` MSE vs. uniform), and `UniqueBudgetLedger`.
5. **Optional 3-Tier Video Funnel (`video_verifier_kit.physical`, `stress`, requires `[video]`)**: L0 luminance-agnostic physical/cut/HDR gate + L1 Farneback optical-flow jitter scorer + L2 label-blind `VideoJudge` hook (cuts GPU VLM calls by `52.8%`).

Full derivations and v0.2–v0.4 empirical tables (including `SN-RLOO`, `Qwen3.5-4B` 2.98M-param Rank-8 LoRA Gram results, and 5-arm verifier benchmarks) live in [docs/THEORY_NOTES.md](docs/THEORY_NOTES.md).

---

## Install & 15-Second Quickstart

Core reward/PG/calibration/DR modules depend **only on `numpy`**:

```bash
# Pure-NumPy install (zero OpenCV required)
pip install -e .
vvkit inclusion-demo

# Optional OpenCV video I/O & 3-tier video funnel demo
pip install -e ".[video]"
vvkit demo --mine 3 --eval 4
vvkit audit-video path/to/generated.mp4 --max-frames 16
```

---

## Python API Examples

### Unbiased `Inclusion-PG`, `SN-RLOO`, and Exhaustive Enumeration

For graded rewards and off-policy sampling, see
[Shifted and tilted Inclusion-PG](docs/GENERALIZED_INCLUSION_PG.md) for the optimal shift,
the same-group bias counterexample, and a NumPy example.

```python
import numpy as np
from video_verifier_kit import compute_advantages, exhaustive_inclusion_audit

probs = np.array([0.42, 0.22, 0.14, 0.10, 0.07, 0.05])
scores = np.eye(6) - probs[None, :]
audit = exhaustive_inclusion_audit(probs, np.array([1.0, 0, 0, 0, 0, 0]), scores @ scores.T, 4)
print(audit["estimators"]["inclusion_pg"]["mse"], audit["estimators"]["rloo"]["mse"])

adv = compute_advantages("inclusion_pg", rewards, probs=probs, actions=actions)
```

### Generalized `(K, M)` Rubric De-Saturation & Calibration

```python
from video_verifier_kit import brier_score, expected_calibration_error, expected_rubric_from_logits, swap_audit

out = expected_rubric_from_logits(digit_logits, level_values=[1.0, 2.0, 3.0, 4.0, 5.0], temperature=1.2)
ece = expected_calibration_error(pred_probs, gold_labels, n_bins=10)
brier = brier_score(pred_probs, gold_labels)
swap = swap_audit(ab_pass, ba_pass)
```

### Streaming Unique-Budget Doubly Robust Auditing

```python
from video_verifier_kit import dr_block_correction, exact_block_dr_mse, pps_block_probs

probs = pps_block_probs(influence_norms * error_scales, floor=0.02)
g_hat = dr_block_correction(cheap_grads, true_grad_i, chosen_idx=i, propensity=probs[i])
mse = exact_block_dr_mse(discrepancy_gram, probs)
```

---

## Modules

| Module | Dependencies | Responsibility |
|---|---|---|
| `video_verifier_kit.inclusion_pg` | `numpy` | `Inclusion-PG`, `Online-EB-CovShrink-SN`, exact $K^G$ audit, failure-boundary audits |
| `video_verifier_kit.pg_estimators` | `numpy` | Unified `compute_advantages()`, `sn_rloo_advantages()`, peak-split `score_norm_sq()` |
| `video_verifier_kit.rubric` | `numpy` | Arbitrary `(K, M)` `expected_rubric_from_logits()`, `brier_score`, ECE, `swap_audit` |
| `video_verifier_kit.verifier_risk` | `numpy` | Verifier-gradient error propagation, `DR-GradInfluence`, Clopper-Pearson UCB, Gini shrinkage |
| `video_verifier_kit.streaming_dr` | `numpy` | KKT floored PPS allocation, Horvitz-Thompson DR block correction, `UniqueBudgetLedger` |
| `video_verifier_kit.calibrator` | `numpy` | Strict `mine -> eval` LOSO-CV Pointwise-BCE vs. BT-Margin, cluster Bootstrap, McNemar |
| `video_verifier_kit.diagnostics` | `numpy` | GRPO group advantage collapse/leak diagnostics, strict `mine`-only DPO pair mining |
| `video_verifier_kit.physical` & `stress` | `numpy` + `[video]` | Optional L0 physical/cut/HDR gate, L1 optical flow, synthetic stress benchmark |

## Companion Repositories

- **[vllm-multimodal-drift-lab](https://github.com/shz1073-code/vllm-multimodal-drift-lab)** — Causal serving-drift dissection, confidence-bounded stability routing, HF-config KV planner, and async SSE benchmarker.
- **[agent-eval-harness](https://github.com/shz1073-code/agent-eval-harness)** — Zero-dependency Python stdlib eval, anytime-valid sequential release gates, judge calibration, and replay debugging.
- **[Interventional-X](https://github.com/shz1073-code/interventional-x)** — Flagship multimodal medical video & agent case study proving all three companion libraries under stress.

## License

Apache License 2.0 — see [LICENSE](LICENSE).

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
| `video_verifier_kit.pg_estimators` | Closed-form strictly unbiased **`sn_rloo_advantages`** (Score-Norm Optimal LOO), `rloo_advantages`, `dr_grpo_advantages`, `grpo_advantages`, and `exact_discrete_pg_audit()` |
| `video_verifier_kit.verifier_risk` | Exact linear-group verifier-gradient error propagation (`linear_group_influence`, `exact_verifier_gradient_risk`), doubly-robust water-filling **`optimal_audit_probs`** (`DR-GradInfluence`), AB/BA log-odds decomposition, Clopper-Pearson UCB, $O(V)$ `score_norm_sq_stable`, and `Gini-CovShrink-SN` helpers |
| `video_verifier_kit.streaming_dr` | Fixed-size 1-per-block KKT floored PPS allocator (`pps_block_probs`), strictly unbiased Horvitz-Thompson DR block correction (`dr_block_correction`), exact cross-clip finite-block MSE (`exact_block_dr_mse`), and `UniqueBudgetLedger` |
| `video_verifier_kit.calibrator` | Pure-NumPy `bce_loss_and_grad`, `bt_margin_loss_and_grad`, strict `mine -> eval` LOSO-CV calibrator, cluster Bootstrap CI & exact McNemar |
| `video_verifier_kit.stress` | Procedural textured video clips, 5 controlled degradations, pluggable `VideoGenerator` protocol |

---

## Exact-Oracle Gated Policy-Gradient Study (`v0.2.0`: `SN-RLOO`)

When optimizing gated RLVR rewards $r(x, a) = g(x, a)\,s(x, a)$, our exact full-parameter policy-gradient oracle audit across 5 seeds (`256` MC draws per batch) exposes three concrete properties implemented in `video_verifier_kit.pg_estimators`:

<p align="center">
  <img src="assets/gated_pg_oracle_sn_rloo.png" alt="Exact Full-Parameter Oracle Gradient Variance and 5-Seed SN-RLOO Results" width="100%">
</p>

1. **Standard `GRPO-StdNorm` severely distorts imbalanced gated gradients**: full-parameter cosine similarity drops to **0.575** (~55° bias, relative bias `2.97x`), minority-class gradient share collapses **78.6% -> 44.5% (`-34.1 pp`)**, and MSE reaches `4.96` (`103.6x` higher than `SN-RLOO`).
2. **Algebraic collapse of naive LOO gate decomposition**: decomposing pass probability and conditional quality with leave-one-out averages reduces identically to plain `RLOO` (`max_abs_diff < 1e-12`).
3. **Closed-form Score-Norm Optimal LOO (`SN-RLOO`)**: weighting leave-one-out rewards by the exact softmax logit score norm squared $\|e_{a_j} - \pi\|_2^2 = 1 - 2\pi_{a_j} + \|\pi\|_2^2$ requires **zero extra backward passes**, stays **strictly unbiased**, captures **99.9%** of exact full-network optimal baseline geometry (`0.02093 vs 0.02091`), cuts gradient variance by **`-33.9%` at `G=16`** (`-41.1%` at pass rate `p=0.6, G=8`), and delivers the highest confound-free 5-seed test Macro-F1 (**`43.92% +/- 0.87%`**, `+1.51 pp` over SFT, **`-58%` seed SD** vs `RLOO`) — while transparently exhibiting a group-size phase transition where tiny `G <= 4` suffers denominator noise (`+14.7%` at `G=3` vs `-54.4%` at `G=8`).

```python
from video_verifier_kit import exact_discrete_pg_audit, sn_rloo_advantages

# Strictly unbiased, zero extra backward pass (uses only softmax probs & sampled actions)
adv = sn_rloo_advantages(rewards, probs, actions)

# Exact K^G tuple enumeration against analytical policy gradient oracle
audit = exact_discrete_pg_audit(probs=[0.7, 0.2, 0.1], action_rewards=[1.0, 0.0, 0.0], group_size=8)
# -> sn_rloo bias_norm == 0.0, variance reduced -54.4% vs plain RLOO
```

## Verifier Gradient Alignment, `DR-GradInfluence` & Covariance-Aware LOO (`v0.3.0`)

Building on `v0.2.0`, `video_verifier_kit.verifier_risk` adds exact verifier-gradient error propagation and covariance-aware LOO shrinkage:

<p align="center">
  <img src="assets/v6_p3_verifier_grad_and_qwen32l.png" alt="Verifier Gradient Alignment, DR-GradInfluence, and Qwen3.5-4B 32-Layer Probe" width="100%">
</p>

1. **Identical pairwise ranking (`90.0%`) can still induce divergent policy updates**: on real `Qwen3.5-4B` verifier trajectories (`12` eval sources / `5` rigs), `Full-BCE` (`8/60` above-mean degraded rewards) and `Full-BT-Margin` (`18/60`) match on pairwise win rate (`90.0%`) and Top-1 (`83.3%`), yet `Full-BT-Margin` drops initial expected gradient cosine from **`+0.8164` to `+0.5674`** and cuts coupled 5-seed selector true utility by **`-6.13 pp`** (`49.88%` vs `43.75%`). *Honest control*: `Physical-Only-BCE` (L0+L1 only, zero VLM features in the reward model) reaches `+0.8497` cosine / `49.96%` utility, confirming no incremental VLM benefit on low-level synthetic corruptions.
2. **Influence-weighted doubly-robust auditing (`DR-GradInfluence`)**: weighting Bernoulli audit probabilities by exact gradient-influence norm times error scale ($\rho_i^* = \mathrm{clip}(c\|A_i\|_2\hat\sigma_i, \rho_{\min}, 1)$) cuts conditional audit-induced gradient MSE by **`-10.7%` to `-19.4%`** vs uniform auditing and **`-13.1%` to `-23.3%`** vs uncertainty-only auditing across 10%–50% expected per-occurrence audit rates (*note: on a repeatedly sampled 72-trajectory finite pool, all three 20%-per-occurrence DR policies audited 71–72/72 unique trajectories and reached similar selector utility ~`62.1–62.3%`, so this demonstrates per-occurrence MSE reduction rather than unique-label savings*).
3. **Covariance-aware LOO shrinkage & exploratory `Gini-CovShrink-SN`**: exact finite-group variance decomposition (`assets/v6_p1_covshrink_and_seq_oracle.png`) shows that `SN-RLOO`'s small-$G$ regression is driven by doubled shared-sample peer covariance; conditioning train-fitted shrinkage on observable policy Gini impurity (`1 - ||pi||_2^2`) reduces exact full-H1 dev variance across all $G \in \{2,3,4,8,16\}$ (`-19.6%` vs `SN-RLOO` at `G=16`, exploratory post-hoc bin selection).

<p align="center">
  <img src="assets/v6_p1_covshrink_and_seq_oracle.png" alt="Covariance-Aware LOO Shrinkage and Autoregressive Sequence Oracles" width="100%">
</p>

## Real 2.98M-Param LoRA Gram & Strict Unique-Budget Streaming DR (`v0.4.0`)

`video_verifier_kit.streaming_dr` adds finite-block 1-per-block PPS doubly-robust gradient correction (`pps_block_probs`, `dr_block_correction`, `exact_block_dr_mse`, `UniqueBudgetLedger`), validated on real `Qwen3.5-4B` Rank-8 LoRA and 10-seed streaming experiments:

<p align="center">
  <img src="assets/v7_lora_rlvr_and_unique_dr.png" alt="V7-2 Exact 2.98M-Param Qwen3.5-4B LoRA Gram Variance and Strict Unique-Budget Streaming DR" width="100%">
</p>

1. **Prospective `Gini-CovShrink-SN` transfer on real `Qwen3.5-4B` Rank-8 LoRA (`2,981,888` params, exact 6×6 score Gram `|pi^T G pi| <= 8.02e-13`)**: across `192` stratified dev clips spanning 7 unseen rigs, strictly train-fitted `Gini-CovShrink-SN` (fixed v6 edges `[0.05, 0.20, 0.45]`) reduces parameter-space MSE by **`-52.1%` (`G=2`) to `-20.3%` (`G=16`)** vs `SN-Logit` and **`-52.1%` to `-16.0%`** vs `RLOO` with strictly negative rig and video 95% CIs at every `G`, corroborated by live 64-clip online probe cosines (`Global 0.808`, `Gini 0.719` vs `RLOO 0.695`, `SN-RLOO 0.588`).
2. **Strict unique-label-budget streaming `DR-GradInfluence` (`478/2,394 = 19.97%`, 10 stream seeds, expected-correctness gradient simulation)**: `DR-GradInfluence` cuts exact finite-block Horvitz-Thompson correction MSE by **`-60.47%` vs `DR-Uniform` (`95% CI [56.62%, 63.82%]`)** and **`-57.06%` vs `DR-Uncertainty` (`95% CI [54.74%, 59.38%]`)**, capturing **`84.7%`** of infeasible `Oracle-PPS-floor` (`339.9`) and recovering `+4.26 pp` Macro-F1 over `Cheap-Only` (`24.83% -> 29.09%`), while direct supervised `Budget-Matched-SFT` (`35.27%`) remains superior when full multi-class CE labels are available.

```python
import numpy as np
from video_verifier_kit import dr_block_correction, exact_block_dr_mse, pps_block_probs

probs = pps_block_probs(influence_norms * error_scales, floor=0.02)
g_hat = dr_block_correction(cheap_grads, true_grad_i, chosen_idx=i, propensity=probs[i])
mse = exact_block_dr_mse(discrepancy_gram, probs)  # sum ||D_i||^2 / p_i - ||sum D_i||^2
```

## Related AI Infra Repositories

- **[vllm-multimodal-drift-lab](https://github.com/shz1073-code/vllm-multimodal-drift-lab)** — Hybrid KV-cache/linear-state capacity planner, async OpenAI SSE TTFT/TPOT/Goodput benchmarker, and 2x2 vLLM multimodal drift audit.
- **[agent-eval-harness](https://github.com/shz1073-code/agent-eval-harness)** — Zero-dependency eval & execution infra: SHA-256 verified `RunLedger`/`ReleaseGate`, contamination firewall, and SQLite WAL `LeaseQueue`.
- **[interventional-x](https://github.com/shz1073-code/interventional-x)** — End-to-end multimodal fluoroscopy video understanding and medical agent system where this verifier was developed.

## License

Apache License 2.0 — see [LICENSE](LICENSE).

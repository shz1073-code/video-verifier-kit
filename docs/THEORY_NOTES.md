# Theory & Empirical Benchmark Notes (v0.2–v0.4 Archive)

This document preserves the detailed derivations and empirical benchmark tables behind `video-verifier-kit`'s estimators and verifier calibration studies.

## 1. Exact-Oracle Gated Policy-Gradient Study (`v0.2.0`: `SN-RLOO`)

When optimizing gated RLVR rewards $r(x, a) = g(x, a)\,s(x, a)$, our exact full-parameter policy-gradient oracle audit across 5 seeds (`256` MC draws per batch) exposes three concrete properties implemented in `video_verifier_kit.pg_estimators`:

<p align="center">
  <img src="../assets/gated_pg_oracle_sn_rloo.png" alt="Exact Full-Parameter Oracle Gradient Variance and 5-Seed SN-RLOO Results" width="100%">
</p>

1. **Standard `GRPO-StdNorm` distorts imbalanced gated gradients**: full-parameter cosine similarity drops to **0.575** (~55° bias, relative bias `2.97x`), minority-class gradient share collapses **78.6% -> 44.5% (`-34.1 pp`)**, and MSE reaches `4.96` (`103.6x` higher than `SN-RLOO`).
2. **Algebraic collapse of naive LOO gate decomposition**: decomposing pass probability and conditional quality with leave-one-out averages reduces identically to plain `RLOO` (`max_abs_diff < 1e-12`).
3. **Closed-form Score-Norm Optimal LOO (`SN-RLOO`)**: weighting leave-one-out rewards by the exact softmax logit score norm squared $\|e_{a_j} - \pi\|_2^2 = 1 - 2\pi_{a_j} + \|\pi\|_2^2$ requires **zero extra backward passes**, stays **strictly unbiased**, captures **99.9%** of exact full-network optimal baseline geometry (`0.02093 vs 0.02091`), cuts gradient variance by **`-33.9%` at `G=16`** (`-41.1%` at pass rate `p=0.6, G=8`), and achieves `43.92% +/- 0.87%` 5-seed locked test Macro-F1 (`+1.51 pp` over SFT, `-58%` seed SD vs `RLOO`), while exhibiting a group-size phase transition at small `G <= 4` (`+14.7%` at `G=3` vs `-54.4%` at `G=8`).

## 2. Verifier Gradient Alignment, `DR-GradInfluence` & Covariance-Aware LOO (`v0.3.0`)

<p align="center">
  <img src="../assets/v6_p3_verifier_grad_and_qwen32l.png" alt="Verifier Gradient Alignment, DR-GradInfluence, and Qwen3.5-4B 32-Layer Probe" width="100%">
</p>

1. **Identical pairwise ranking (`90.0%`) can still induce divergent policy updates**: on real `Qwen3.5-4B` verifier trajectories (`12` eval sources / `5` rigs), `Full-BCE` (`8/60` above-mean degraded rewards) and `Full-BT-Margin` (`18/60`) match on pairwise win rate (`90.0%`) and Top-1 (`83.3%`), yet `Full-BT-Margin` drops initial expected gradient cosine from **`+0.8164` to `+0.5674`** and cuts coupled 5-seed selector true utility by **`-6.13 pp`** (`49.88%` vs `43.75%`). *Honest control*: `Physical-Only-BCE` (L0+L1 only, zero VLM features) reaches `+0.8497` cosine / `49.96%` utility, confirming no incremental VLM benefit on low-level synthetic corruptions.
2. **Influence-weighted doubly-robust auditing (`DR-GradInfluence`)**: weighting Bernoulli audit probabilities by exact gradient-influence norm times error scale ($\rho_i^* = \mathrm{clip}(c\|A_i\|_2\hat\sigma_i, \rho_{\min}, 1)$) cuts conditional audit-induced gradient MSE by **`-10.7%` to `-19.4%`** vs uniform auditing and **`-13.1%` to `-23.3%`** vs uncertainty-only auditing across 10%–50% expected per-occurrence audit rates (*note: on a repeatedly sampled 72-trajectory finite pool, all three 20%-per-occurrence DR policies audited 71–72/72 unique trajectories and reached similar selector utility ~`62.1–62.3%`*).
3. **Covariance-aware LOO shrinkage & `Gini-CovShrink-SN`**: exact finite-group variance decomposition (`assets/v6_p1_covshrink_and_seq_oracle.png`) shows that `SN-RLOO`'s small-$G$ regression is driven by doubled shared-sample peer covariance; conditioning train-fitted shrinkage on observable policy Gini impurity (`1 - ||pi||_2^2`) reduces exact full-H1 dev variance across all $G \in \{2,3,4,8,16\}$ (`-19.6%` vs `SN-RLOO` at `G=16`).

<p align="center">
  <img src="../assets/v6_p1_covshrink_and_seq_oracle.png" alt="Covariance-Aware LOO Shrinkage and Autoregressive Sequence Oracles" width="100%">
</p>

## 3. Real 2.98M-Param LoRA Gram & Strict Unique-Budget Streaming DR (`v0.4.0`)

<p align="center">
  <img src="../assets/v7_lora_rlvr_and_unique_dr.png" alt="Exact 2.98M-Param Qwen3.5-4B LoRA Gram Variance and Strict Unique-Budget Streaming DR" width="100%">
</p>

1. **Prospective `Gini-CovShrink-SN` transfer on real `Qwen3.5-4B` Rank-8 LoRA (`2,981,888` params, exact 6x6 score Gram `|pi^T G pi| <= 8.02e-13`)**: across `192` stratified dev clips spanning 7 unseen rigs, strictly train-fitted `Gini-CovShrink-SN` (fixed edges `[0.05, 0.20, 0.45]`) reduces parameter-space MSE by **`-52.1%` (`G=2`) to `-20.3%` (`G=16`)** vs `SN-Logit` and **`-52.1%` to `-16.0%`** vs `RLOO` with strictly negative rig and video 95% CIs at every `G`, corroborated by live 64-clip online probe cosines (`Global 0.808`, `Gini 0.719` vs `RLOO 0.695`, `SN-RLOO 0.588`).
2. **Strict unique-label-budget streaming `DR-GradInfluence` (`478/2,394 = 19.97%`, 10 stream seeds, expected-correctness gradient simulation)**: `DR-GradInfluence` cuts exact finite-block Horvitz-Thompson correction MSE by **`-60.47%` vs `DR-Uniform` (`95% CI [56.62%, 63.82%]`)** and **`-57.06%` vs `DR-Uncertainty` (`95% CI [54.74%, 59.38%]`)**, capturing **`84.7%`** of infeasible `Oracle-PPS-floor` (`339.9`) and recovering `+4.26 pp` Macro-F1 over `Cheap-Only` (`24.83% -> 29.09%`), while direct supervised `Budget-Matched-SFT` (`35.27%`) remains superior when full multi-class CE labels are available.

## 4. 5-Arm Video Verifier Benchmark (`Qwen3.5-4B`, 12 Unseen Sources / 72 Eval Clips)

| Verifier Arm | Pairwise Clean Win | Group Top-1 (`p`) | Clean Retention | Degraded Leak | `pseudo_hdr` Block | L2 GPU Calls | GRPO Bad Pos-Adv | Gate (`leak<=10%, clean>=75%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Pure VLM (Greedy) | 8.3% | 0.0% | 58.3% | 75.0% | 8.3% | 100.0% | 35 / 60 | `BLOCK` |
| Pure VLM (Expected-Logit, 0-train) | 35.0% *(adapt. 46.7%)* | 0.0% | 58.3% | 75.0% | 8.3% | 100.0% | 39 / 60 | `BLOCK` |
| 3-Tier Funnel (Rules v2) | 86.7% | 66.7% (`0.0078`) | 50.0% | 10.0% | 50.0% | **47.2%** | 15 / 60 | `BLOCK` |
| **Funnel + Pointwise-BCE** *(mine-only)* | **90.0%** | **83.3%** (`0.00195`) | **83.3%** | **1.7%** | **91.7%** | **47.2%** | **8 / 60** | **`PASS`** |
| **Funnel + BT-Margin-HN** *(mine-only)* | **90.0%** | **83.3%** (`0.00195`) | **83.3%** | **1.7%** | **91.7%** | **47.2%** | 18 / 60 | **`PASS`** |

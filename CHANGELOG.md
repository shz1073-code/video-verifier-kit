# Changelog

## 0.4.0 (2026-12-27)
- Added `video_verifier_kit.streaming_dr`: pure-NumPy KKT floored PPS block allocation (`pps_block_probs`), strictly unbiased 1-per-block Horvitz-Thompson DR correction (`dr_block_correction`), exact cross-clip finite-block MSE formula (`exact_block_dr_mse`), and `UniqueBudgetLedger` (with 60k-draw Monte Carlo tests in `tests/test_v7_streaming_dr.py`).
- Added V7 real `Qwen3.5-4B` 2.98M-parameter Rank-8 LoRA exact 6×6 score Gram & unique-budget streaming DR results (`assets/v7_lora_rlvr_and_unique_dr.png`):
  - Prospective `Gini-CovShrink-SN` cuts real 2.98M-parameter LoRA gradient MSE by `-52.1%` (`G=2`) to `-20.3%` (`G=16`) vs `SN-Logit` and `-52.1%` to `-16.0%` vs `RLOO` with strictly negative rig and video 95% CIs across all `G in {2,3,4,8,16}`.
  - Under a strict 478/2,394 (`19.97%`) unique-label streaming budget across 10 independent stream seeds (expected-correctness gradient simulation), `DR-GradInfluence` cuts exact finite-block correction MSE `-60.47%` vs `DR-Uniform` (`CI [56.62%, 63.82%]`) and `-57.06%` vs `DR-Uncertainty` (`CI [54.74%, 59.38%]`), capturing `84.7%` of `Oracle-PPS-floor`.

## 0.3.0 (2026-12-26)
- Added `video_verifier_kit.verifier_risk`: exact linear-group verifier-gradient error propagation (`linear_group_influence`, `exact_verifier_gradient_risk`), doubly-robust water-filling **Gradient-Influence Selective Auditing (`optimal_audit_probs`, `dr_correction_variance`, `dr_corrected_rewards`)**, additive AB/BA log-odds decomposition (`ab_ba_log_odds_decomposition`), exact Clopper-Pearson UCBs (`clopper_pearson_upper`), $O(V)$ large-vocab `score_norm_sq_stable`, and exploratory `Gini-CovShrink-SN` helpers (`gini_impurity`, `fit_gini_bin_gammas`, `lookup_gini_gammas`).
- Documented the real `Qwen3.5-4B` verifier-gradient alignment study (`assets/v6_p3_verifier_grad_and_qwen32l.png`) and exact finite-group LOO covariance decomposition (`assets/v6_p1_covshrink_and_seq_oracle.png`), including full physical-only control and repeated-occurrence budget disclosures.
- Added unit tests in `tests/test_v6_verifier_risk.py` (including zero-weight budget saturation edge case and 50k-vocab $O(V)$ score-norm checks).

## 0.2.0 (2026-12-26)
- Added `video_verifier_kit.pg_estimators`: closed-form strictly unbiased **Score-Norm Optimal LOO (`sn_rloo_advantages`)**, `rloo_advantages`, `dr_grpo_advantages`, `grpo_advantages`, `naive_gate_decomp_advantages`, `opt_logit_baseline`, and `exact_discrete_pg_audit()`.
- Documented 5-seed exact full-parameter oracle gradient geometry (`assets/gated_pg_oracle_sn_rloo.png`): `GRPO-StdNorm` 0.575 cosine / `-34.1 pp` minority share collapse, algebraic collapse of naive LOO gate decomposition to RLOO, exact `G=3` vs `G=8` phase transition, and `SN-RLOO` `-33.9%` variance (`G=16`) / `-41.1%` (`p=0.6, G=8`) / `43.92% ± 0.87%` locked test F1 (`-58%` seed SD).
- Added exact tuple-enumeration regression tests (`tests/test_pg_estimators.py`).

## 0.1.0 (2026-12-23)
- Initial open-source release of `video-verifier-kit` (`vvkit`).
- Added 3-tier CPU-first video verification funnel (`L0` luminance-agnostic physical/cut/HDR gate, `L1` dense Farneback optical-flow temporal dynamics, `L2` label-blind `VideoJudge` protocol).
- Added zero-extra-forward-pass `expected_rubric_from_logits()` to eliminate discrete greedy VLM score saturation.
- Added bidirectional AB/BA `swap_audit()` and `summarize_swap_trials()` for pairwise judge position-bias auditing.
- Added GRPO group advantage diagnostics (`diagnose_grpo_group`) and strict `mine`-only DPO hard-negative pair mining (`mine_dpo_pairs`).
- Added pure-NumPy strict `mine -> eval` LOSO-CV calibrator comparing `Pointwise-BCE` vs `BT-Margin-HN`, with paired cluster Bootstrap 95% CIs and exact two-sided McNemar tests.
- Added 1-command pure-CPU `vvkit demo` and local file `vvkit audit-video`.

# Changelog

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

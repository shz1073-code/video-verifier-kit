# Changelog

## 0.1.0 (2026-12-23)
- Initial open-source release of `video-verifier-kit` (`vvkit`).
- Added 3-tier CPU-first video verification funnel (`L0` luminance-agnostic physical/cut/HDR gate, `L1` dense Farneback optical-flow temporal dynamics, `L2` label-blind `VideoJudge` protocol).
- Added zero-extra-forward-pass `expected_rubric_from_logits()` to eliminate discrete greedy VLM score saturation.
- Added bidirectional AB/BA `swap_audit()` and `summarize_swap_trials()` for pairwise judge position-bias auditing.
- Added GRPO group advantage diagnostics (`diagnose_grpo_group`) and strict `mine`-only DPO hard-negative pair mining (`mine_dpo_pairs`).
- Added pure-NumPy strict `mine -> eval` LOSO-CV calibrator comparing `Pointwise-BCE` vs `BT-Margin-HN`, with paired cluster Bootstrap 95% CIs and exact two-sided McNemar tests.
- Added 1-command pure-CPU `vvkit demo` and local file `vvkit audit-video`.

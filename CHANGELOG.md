# Changelog

## 0.7.0 (2026-12-30)

- Added Plackett–Luce inclusion probabilities, exact WOR-HT gradient risk and two optimal shifts for K ≤ 12.
- Added ranked Gumbel sampling and corrected leave-one-out weights for larger supports.
- Added `vvkit wor-demo`, exhaustive tests and the NumPy-only CI check.

## 0.6.0 (2026-12-30)

- Added Shifted-Inclusion-PG and Tilted-Inclusion-PG for deterministic, graded rewards and known sampling proposals.
- Added exact gradient MSE, logit and parameter optimal shifts, and ordered-tuple audits of same-group bias.
- Preserved small survival probabilities for sharply peaked proposals. Unrepresentable risks raise a numerical error.
- Added the generalized inclusion tests to the NumPy-only CI job.

## 0.5.0 (2026-12-29)
- **Rao-Blackwellized `Inclusion-PG` & `Online-EB-CovShrink-SN` (`video_verifier_kit.inclusion_pg`)**:
  - Added numerically stable (`log1p`/`expm1`) single & pairwise inclusion probabilities, strictly unbiased `inclusion_pg_weights`, exact analytical `exact_inclusion_pg_mse`, exhaustive $K^G$ `exhaustive_inclusion_audit`, cross-fitted LOPO/prequential `online_eb_covshrink_sn`, and explicit failure-boundary audits (`stochastic_reward_boundary_audit`, `tiny_prob_regime_audit`).
  - Added pure-NumPy `vvkit inclusion-demo` CLI subcommand running the exhaustive $6^4 = 1,296$ audit and honest boundary comparison.
- **Generalized PG Dispatcher & Rubric Calibration**:
  - Added unified `compute_advantages()` dispatcher and peak-splitting `score_norm_sq()` in `pg_estimators.py`.
  - Generalized `expected_rubric_from_logits()` to arbitrary `(K, M)` dimensions, custom `level_values`, and `temperature`, plus added `brier_score()` and `expected_calibration_error()` in `rubric.py`.
- **Clean Pure-NumPy Core Packaging**:
  - Made `opencv-python-headless` an optional `[video]` extra with lazy guarded imports across `physical.py`, `stress.py`, and `cli.py` so `import video_verifier_kit` and `vvkit inclusion-demo` run with only `numpy`.
  - Added PEP 561 `video_verifier_kit/py.typed`, `video_verifier_kit/__main__.py`, unified `__init__.py` exports, and moved dense v0.2–v0.4 derivations to `docs/THEORY_NOTES.md`.

## 0.4.0 (2026-12-27)
- Added `video_verifier_kit.streaming_dr`: KKT floored PPS block allocation (`pps_block_probs`), strictly unbiased Horvitz-Thompson DR correction (`dr_block_correction`), exact block MSE (`exact_block_dr_mse`), and `UniqueBudgetLedger`.

## 0.3.0 (2026-12-26)
- Added `video_verifier_kit.verifier_risk`: verifier-gradient error propagation, `DR-GradInfluence`, AB/BA log-odds decomposition, Clopper-Pearson UCBs, $O(V)$ `score_norm_sq_stable`, and `Gini-CovShrink-SN`.

## 0.2.0 (2026-12-26)
- Added `video_verifier_kit.pg_estimators`: closed-form strictly unbiased `sn_rloo_advantages` and `exact_discrete_pg_audit()`.

## 0.1.0 (2026-12-23)
- Initial release: 3-tier CPU-first video verification funnel, expected-logit de-saturation, AB/BA swap bias audit, GRPO/DPO diagnostics, and strict `mine -> eval` calibrator.

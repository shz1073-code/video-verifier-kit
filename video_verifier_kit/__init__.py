"""CPU-first 3-tier video verifier funnel, expected-logit scoring, and GRPO/DPO diagnostics."""
from __future__ import annotations

from video_verifier_kit.calibrator import (
    FEATURE_NAMES, bce_loss_and_grad, bt_margin_loss_and_grad, evaluate_arm_vs_baseline,
    exact_mcnemar, extract_features, fit_verifier_calibrator, paired_cluster_bootstrap,
)
from video_verifier_kit.diagnostics import component_scores, diagnose_grpo_group, mine_dpo_pairs
from video_verifier_kit.pg_estimators import (
    dr_grpo_advantages, exact_discrete_pg_audit, grpo_advantages,
    naive_gate_decomp_advantages, opt_logit_baseline, rloo_advantages,
    score_norm_sq, sn_rloo_advantages,
)
from video_verifier_kit.physical import (
    DEFAULT_PHYSICAL_RULES, check_physical, run_funnel, sample_frames, score_temporal,
)
from video_verifier_kit.rubric import (
    AXES, REASONS, MockPixelJudge, VideoJudge, expected_rubric_from_logits,
    summarize_swap_trials, swap_audit,
)
from video_verifier_kit.streaming_dr import (
    UniqueBudgetLedger, dr_block_correction, exact_block_dr_mse, pps_block_probs,
)
from video_verifier_kit.stress import (
    TAGS, VideoGenerator, apply_degradation, build_synthetic_benchmark, make_synthetic_clip,
)
from video_verifier_kit.verifier_risk import (
    DEFAULT_GINI_EDGES, ab_ba_log_odds_decomposition, clopper_pearson_upper, cov_shrink_gamma,
    dr_corrected_rewards, dr_correction_variance, exact_verifier_gradient_risk,
    fit_gini_bin_gammas, gini_impurity, linear_group_influence, lookup_gini_gammas,
    optimal_audit_probs, score_norm_sq_stable,
)

__all__ = [
    'AXES', 'DEFAULT_GINI_EDGES', 'DEFAULT_PHYSICAL_RULES', 'FEATURE_NAMES', 'MockPixelJudge',
    'REASONS', 'TAGS', 'UniqueBudgetLedger', 'VideoGenerator', 'VideoJudge',
    'ab_ba_log_odds_decomposition', 'apply_degradation', 'bce_loss_and_grad',
    'bt_margin_loss_and_grad', 'build_synthetic_benchmark', 'check_physical',
    'clopper_pearson_upper', 'component_scores', 'cov_shrink_gamma', 'diagnose_grpo_group',
    'dr_block_correction', 'dr_corrected_rewards', 'dr_correction_variance',
    'dr_grpo_advantages', 'evaluate_arm_vs_baseline', 'exact_block_dr_mse',
    'exact_discrete_pg_audit', 'exact_mcnemar', 'exact_verifier_gradient_risk',
    'expected_rubric_from_logits', 'extract_features', 'fit_gini_bin_gammas',
    'fit_verifier_calibrator', 'gini_impurity', 'grpo_advantages', 'linear_group_influence',
    'lookup_gini_gammas', 'make_synthetic_clip', 'mine_dpo_pairs',
    'naive_gate_decomp_advantages', 'opt_logit_baseline', 'optimal_audit_probs',
    'paired_cluster_bootstrap', 'pps_block_probs', 'rloo_advantages', 'run_funnel',
    'sample_frames', 'score_norm_sq', 'score_norm_sq_stable', 'score_temporal',
    'sn_rloo_advantages', 'summarize_swap_trials', 'swap_audit',
]

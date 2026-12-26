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
from video_verifier_kit.stress import (
    TAGS, VideoGenerator, apply_degradation, build_synthetic_benchmark, make_synthetic_clip,
)

__all__ = [
    'AXES', 'DEFAULT_PHYSICAL_RULES', 'FEATURE_NAMES', 'MockPixelJudge', 'REASONS', 'TAGS',
    'VideoGenerator', 'VideoJudge', 'apply_degradation', 'bce_loss_and_grad',
    'bt_margin_loss_and_grad', 'build_synthetic_benchmark', 'check_physical', 'component_scores',
    'diagnose_grpo_group', 'dr_grpo_advantages', 'evaluate_arm_vs_baseline',
    'exact_discrete_pg_audit', 'exact_mcnemar', 'expected_rubric_from_logits',
    'extract_features', 'fit_verifier_calibrator', 'grpo_advantages',
    'make_synthetic_clip', 'mine_dpo_pairs', 'naive_gate_decomp_advantages',
    'opt_logit_baseline', 'paired_cluster_bootstrap', 'rloo_advantages', 'run_funnel',
    'sample_frames', 'score_norm_sq', 'score_temporal', 'sn_rloo_advantages',
    'summarize_swap_trials', 'swap_audit',
]

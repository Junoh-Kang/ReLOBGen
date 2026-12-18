"""Post-training metric computation and external evaluation adapters."""

from relobgen.evaluation.lob_bench import evaluate_lob_bench
from relobgen.evaluation.rollout_metrics import (
    ReferenceTrajectory,
    RolloutEvaluationResult,
    evaluate_rollouts,
)
from relobgen.evaluation.teacher_forced import calc_sequence_losses

__all__ = [
    "ReferenceTrajectory",
    "RolloutEvaluationResult",
    "calc_sequence_losses",
    "evaluate_lob_bench",
    "evaluate_rollouts",
]

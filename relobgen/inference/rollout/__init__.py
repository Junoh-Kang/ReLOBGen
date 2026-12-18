"""Shared rollout initialization and orchestration.

Persistence stays in ``rollout.artifact`` so importing the inference runtime
does not import evaluation and form a package-level cycle.
"""

from relobgen.inference.rollout.engine import run_rollouts
from relobgen.inference.rollout.initialization import initialize_start_state

__all__ = [
    "initialize_start_state",
    "run_rollouts",
]

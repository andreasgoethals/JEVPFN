"""B2: frozen text embeddings and decision + embedding combinations.

The plan iterates over EVERY registered embedder (`registry.embedders()`); a new embedder
module enters B2 without editing this file or the campaign planner.
"""

from __future__ import annotations

from decisionlift.evaluations.common import spec
from decisionlift.evaluations.common.spec import EvaluationSpec


def plan() -> dict:
    """Registered components plus the B2 arms of the campaign plan (configs only)."""
    from decisionlift.evaluations.common.campaign import benchmark_plan

    arms = [arm for arm in benchmark_plan() if arm["phase"] == "B2"]
    return {**EVALUATION.components(), "arms": arms}


EVALUATION = EvaluationSpec(
    name="B2",
    group="B",
    test_folds=spec.benchmark_test_folds,
    title="B2: frozen text embeddings and decision + embedding combinations",
    selects=(spec.DATASETS, spec.ZERO_SHOT_DECISION, spec.ZERO_SHOT_EMBEDDERS, spec.PREDICTORS),
    entry_points=("decisionlift.evaluations.common.campaign",),
    order=22,
    planner=lambda: plan(),
)

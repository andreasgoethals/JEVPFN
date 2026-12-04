"""B5: amount of labelled data (training-size curves).
"""

from __future__ import annotations

from decisionlift.evaluations.common import spec
from decisionlift.evaluations.common.spec import EvaluationSpec


def plan() -> dict:
    """Registered components plus the B5 arms of the campaign plan (configs only)."""
    from decisionlift.evaluations.common.campaign import benchmark_plan

    arms = [arm for arm in benchmark_plan() if arm["phase"] == "B5"]
    return {**EVALUATION.components(), "arms": arms}


EVALUATION = EvaluationSpec(
    name="B5",
    group="B",
    test_folds=spec.benchmark_test_folds,
    title="B5: amount of labelled data (training-size curves)",
    selects=(spec.DATASETS, spec.ZERO_SHOT_DECISION, spec.PREDICTORS),
    entry_points=("decisionlift.evaluations.common.campaign",),
    order=25,
    planner=lambda: plan(),
)

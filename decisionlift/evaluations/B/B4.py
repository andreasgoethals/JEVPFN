"""B4: native-text systems.
"""

from __future__ import annotations

from decisionlift.evaluations.common import spec
from decisionlift.evaluations.common.spec import EvaluationSpec


def plan() -> dict:
    """Registered components plus the B4 arms of the campaign plan (configs only)."""
    from decisionlift.evaluations.common.campaign import benchmark_plan

    arms = [arm for arm in benchmark_plan() if arm["phase"] == "B4"]
    return {**EVALUATION.components(), "arms": arms}


EVALUATION = EvaluationSpec(
    name="B4",
    group="B",
    test_folds=spec.benchmark_test_folds,
    title="B4: native-text systems",
    selects=(spec.DATASETS, spec.NATIVE),
    entry_points=("decisionlift.evaluations.common.campaign",),
    order=24,
    planner=lambda: plan(),
)

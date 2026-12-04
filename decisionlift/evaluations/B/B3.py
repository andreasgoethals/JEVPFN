"""B3: label-trained alternatives (label-trained encoders and label-trained classifiers).

The plan iterates over EVERY registered label-trained encoder (`registry.encoders()`), each
fitted inside every outer training partition through its `fit` interface (TAR today; an
adapted decision model later), plus a label-trained classifier on every registered embedder.
"""

from __future__ import annotations

from decisionlift.evaluations.common import spec
from decisionlift.evaluations.common.spec import EvaluationSpec


def plan() -> dict:
    """Registered components plus the B3 arms of the campaign plan (configs only)."""
    from decisionlift.evaluations.common.campaign import benchmark_plan

    arms = [arm for arm in benchmark_plan() if arm["phase"] == "B3"]
    return {**EVALUATION.components(), "arms": arms}


EVALUATION = EvaluationSpec(
    name="B3",
    group="B",
    test_folds=spec.benchmark_test_folds,
    title="B3: label-trained alternatives (TAR and label-trained classifiers)",
    selects=(spec.DATASETS, spec.ZERO_SHOT_DECISION, spec.ZERO_SHOT_EMBEDDERS, spec.LABEL_TRAINED,
             spec.PREDICTORS),
    entry_points=("decisionlift.evaluations.common.campaign",),
    order=23,
    planner=lambda: plan(),
)

"""A1: decision outputs and context, over every registered decision model and dataset.
"""

from __future__ import annotations

from decisionlift.evaluations.A.score_exports import checked_export, convert_a1
from decisionlift.evaluations.common import spec
from decisionlift.evaluations.common.spec import EvaluationSpec

EVALUATION = EvaluationSpec(
    name="A1",
    score_export=checked_export(convert_a1),
    group="A",
    title="A1: decision outputs and context",
    selects=(spec.DATASETS, spec.ZERO_SHOT_DECISION),
    entry_points=("decisionlift.evaluations.A.comparison_shards",),
    order=11,
)

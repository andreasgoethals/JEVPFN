"""A3: decision and encoder geometry, over every registered decision model and embedder.
"""

from __future__ import annotations

from decisionlift.evaluations.A.score_exports import checked_export, convert_a3
from decisionlift.evaluations.common import spec
from decisionlift.evaluations.common.spec import EvaluationSpec

EVALUATION = EvaluationSpec(
    name="A3",
    score_export=checked_export(convert_a3),
    group="A",
    title="A3: decision and encoder geometry",
    selects=(spec.DATASETS, spec.ZERO_SHOT_DECISION, spec.ZERO_SHOT_EMBEDDERS),
    entry_points=("decisionlift.evaluations.A.geometry_study",),
    order=13,
)

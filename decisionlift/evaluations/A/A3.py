"""A3: decision and encoder geometry, over every registered decision model and embedder.
"""

from __future__ import annotations

from itertools import combinations

from decisionlift.core.utils.config import load_yaml
from decisionlift.evaluations.A.score_exports import checked_export, convert_a3
from decisionlift.evaluations.common import spec
from decisionlift.evaluations.common.spec import EvaluationSpec


def record_owners(component):
    """Unordered encoder references live in the left encoder's record; decisions own their scores."""
    encoders = load_yaml("A3")["encoders"]
    if component not in encoders:
        return (component,)
    if len(encoders) == 1:  # Its decision comparisons are the only available geometry evidence.
        from decisionlift.evaluations.common.cohorts import decision_roster

        return tuple(decision_roster())
    return tuple(dict.fromkeys(left for left, right in combinations(encoders, 2) if component in (left, right)))


EVALUATION = EvaluationSpec(
    name="A3",
    score_export=checked_export(convert_a3),
    group="A",
    title="A3: decision and encoder geometry",
    selects=(spec.DATASETS, spec.ZERO_SHOT_DECISION, spec.ZERO_SHOT_EMBEDDERS),
    entry_points=("decisionlift.evaluations.A.geometry_study", "decisionlift.evaluations.A.geometry_export"),
    record_owners=record_owners,
    order=13,
)

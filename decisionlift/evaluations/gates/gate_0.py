"""Gate 0: qualification before feature creation.

Static registry checks (`gates.checks`) cover every registered dataset, decision model and
embedder; the native Experiment 0 review each added provider needs before production
extraction is produced by the entry point. Gate 0 has no versioned config of its own.
"""

from __future__ import annotations

from decisionlift.evaluations.common import spec
from decisionlift.evaluations.common.spec import EvaluationSpec
from decisionlift.evaluations.gates import checks


def checks_plan() -> dict:
    return {"problems": checks.run(("datasets", "decision", "embedders"))}


EVALUATION = EvaluationSpec(
    name="0",
    group="gates",
    title="0: qualification before feature creation",
    selects=(spec.DATASETS, spec.DECISION, spec.EMBEDDERS),
    entry_points=("decisionlift.platform.vsc.experiment_zero",),
    order=0,
    config=None,
    planner=checks_plan,
)

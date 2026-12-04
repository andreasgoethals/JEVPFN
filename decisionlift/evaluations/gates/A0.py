"""Gate A0: Group A qualification (replay, presentation and geometry pilots), before A1-A3.
"""

from __future__ import annotations

from decisionlift.evaluations.common import spec
from decisionlift.evaluations.common.spec import EvaluationSpec
from decisionlift.evaluations.gates import checks


def checks_plan() -> dict:
    return {"problems": checks.run(("datasets", "decision", "embedders"))}


EVALUATION = EvaluationSpec(
    name="A0",
    group="gates",
    title="A0: Group A qualification (replay, presentation and geometry pilots)",
    selects=(spec.DATASETS, spec.DECISION, spec.EMBEDDERS),
    entry_points=("decisionlift.evaluations.A.geometry_study", "decisionlift.evaluations.A.robustness",
                  "decisionlift.evaluations.A.meaning_swap"),
    entry_args=("--pilot",),
    order=10,
    planner=checks_plan,
)

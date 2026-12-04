"""A2: controlled presentation robustness, with its STUDY REGISTRY.

A2 studies are data: each one is a named entry of `config/A/A2.yaml` `studies` (replay,
wording, field_order, option_order) or a versioned A2 section that poses its own research
question (meaning_swap). A new study is added by declaring it in the config; `studies()`
lists it and the gate checks see it, without editing dispatch code. The four presentation
studies define `A2_FACTORS` (`decisionlift.evaluations.A.robustness`), unchanged, so every
recorded A2 identity and export stays valid.
"""

from __future__ import annotations

import yaml

from decisionlift.core.utils import paths
from decisionlift.evaluations.A.score_exports import checked_export, convert_a2
from decisionlift.evaluations.common import spec
from decisionlift.evaluations.common.spec import EvaluationSpec

#: Where each kind of study is declared.
STUDY_SOURCES = ("studies", "sections")


def _raw() -> dict:
    return yaml.safe_load(paths.config_path("A2").read_text(encoding="utf-8"))


def studies() -> dict[str, dict]:
    """`{study: settings}` in declared order: the presentation studies, then the A2 sections
    that declare their own research `question` (meaning_swap)."""
    raw = _raw()
    found = {name: {"source": "studies", **settings} for name, settings in raw["studies"].items()}
    for name, section in (raw.get("sections") or {}).items():
        if isinstance(section, dict) and "question" in section:
            if name in found:
                raise ValueError(f"A2 study {name!r} is declared twice")
            found[name] = {"source": "sections", **section}
    return found


def plan() -> dict:
    return {**EVALUATION.components(), "studies": list(studies())}


EVALUATION = EvaluationSpec(
    name="A2",
    score_export=checked_export(convert_a2),
    group="A",
    title="A2: controlled presentation robustness",
    selects=(spec.DATASETS, spec.ZERO_SHOT_DECISION),
    entry_points=("decisionlift.evaluations.A.hosted_robustness", "decisionlift.evaluations.A.meaning_swap"),
    order=12,
    planner=lambda: plan(),
)

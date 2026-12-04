"""The one concrete `Evaluation` (decisionlift.core.interfaces) used by every gate and experiment.

An evaluation module declares `EVALUATION = EvaluationSpec(...)`; the registry discovers it
(built in, from an entry point or from an include path). The name is used literally as phase
ID, config file, output folder and notebook. `version()` reads the declared config version, so
it enters run identities exactly as before. `selects` says which components the evaluation
consumes BY CAPABILITY (`decisionlift.core.capabilities`), never by name; `entry_points` name
the existing command-line modules that do the work; `plan()` lists what would run; an
optional `cell` computes one (component, dataset) score record locally.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from decisionlift.core import provenance, registry


@dataclass(frozen=True)
class Selection:
    """One role of an evaluation: the registry kinds searched and the capability flags required."""

    role: str
    kinds: tuple[str, ...]
    flags: tuple[tuple[str, object], ...] = ()

    def names(self) -> list[str]:
        if self.kinds == ("datasets",):
            return list(registry.datasets(selected=True))
        return list(registry.select(*self.kinds, **dict(self.flags)))


DATASETS = Selection("datasets", ("datasets",))
DECISION = Selection("decision", ("decision",))
ZERO_SHOT_DECISION = Selection("decision", ("decision",), (("training", "zero_shot"),))
EMBEDDERS = Selection("embedders", ("embedders",))
ZERO_SHOT_EMBEDDERS = Selection("embedders", ("embedders",), (("training", "zero_shot"),))
#: Every label-trained text representation: encoders, embedders and adapted decision models.
LABEL_TRAINED = Selection("label_trained", ("encoders", "embedders", "decision"),
                          (("training", "label_trained"),))
PREDICTORS = Selection("predictors", ("predictors",))
NATIVE = Selection("native", ("native",))


def benchmark_test_folds(dataset):
    from decisionlift.evaluations.common.protocol import public_test_folds

    return public_test_folds(dataset)


@dataclass(frozen=True)
class EvaluationSpec:
    name: str
    group: str  # gates | A | B
    title: str
    selects: tuple[Selection, ...]
    entry_points: tuple[str, ...] = ()
    order: int = 1000
    #: The versioned config of this evaluation (default: its name); None when it has none.
    config: str | None = ""
    planner: Callable[[], dict] | None = field(default=None, compare=False, repr=False)
    #: Optional local cell runner `(component, dataset, suite) -> ScoreRecord` for
    #: `decisionlift run --component` on a single machine; None when the evaluation runs only
    #: through its entry points on the platform.
    cell: Callable | None = field(default=None, compare=False, repr=False)

    # Optional independent outer-test-fold source for prediction-based evaluations.
    test_folds: Callable | None = field(default=None, compare=False, repr=False)

    # Optional scoring path for verified scientific exports that do not contain prediction folds.
    score_export: Callable | None = field(default=None, compare=False, repr=False)

    # Arguments required when the default module serves multiple evaluations, e.g. A0 and A3.
    entry_args: tuple[str, ...] = ()

    # Optional component record owners when a comparison is stored once for multiple participants.
    record_owners: Callable[[str], tuple[str, ...]] | None = field(default=None, compare=False, repr=False)

    @property
    def requires(self) -> tuple[str, ...]:
        """The registry kinds this evaluation reads (from its selections)."""
        return tuple(dict.fromkeys(kind for s in self.selects for kind in s.kinds))

    def version(self) -> int:
        """The declared config version; 0 for an evaluation without a versioned config."""
        if self.config is None:
            return 0
        return provenance.config_version(self.config or self.name)

    def components(self) -> dict[str, list[str]]:
        """`{role: [names]}` of every registered component each selection matches."""
        return {selection.role: selection.names() for selection in self.selects}

    def plan(self) -> dict:
        """What the evaluation would run, from the registries (no data, no models)."""
        return self.planner() if self.planner is not None else self.components()

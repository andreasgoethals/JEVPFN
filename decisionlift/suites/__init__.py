"""Benchmark suites: named, versioned selections of datasets and evaluations (`<name>.yaml`).

A suite never lists models: every registered component an evaluation selects (by capability)
takes part. Other projects add suites as a `SUITE` attribute (a YAML path or a mapping) in a
plug-in module (entry point or include path; see `decisionlift.core.registry`). `load` validates the suite against the registries, so a suite that names an
unregistered dataset or evaluation fails before anything runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from decisionlift.core import registry

SUITES_DIR = Path(__file__).parent
DEFAULT = "decisionlift-v1"


@dataclass(frozen=True)
class Suite:
    name: str
    version: int
    schema: str
    gates: tuple[str, ...]
    evaluations: tuple[str, ...]
    datasets: tuple[str, ...]
    components: str = "registered"
    #: How results are summarised (`decisionlift.results.headline` and `summaries`); not membership.
    headline: dict = field(default_factory=dict, compare=False)
    behaviour: dict = field(default_factory=dict, compare=False)
    cost: dict = field(default_factory=dict, compare=False)


def _documents() -> dict[str, dict]:
    """Built-in suite files, then external `SUITE` plug-ins; a duplicate name fails loudly."""
    found = {}
    for path in sorted(SUITES_DIR.glob("*.yaml")):
        found[path.stem] = yaml.safe_load(path.read_text(encoding="utf-8"))
        if found[path.stem].get("name") != path.stem:
            raise ValueError(f"Suite file {path.name} declares the name {found[path.stem].get('name')!r}")
    for name, document in registry.external_suites().items():
        if name in found:
            raise ValueError(f"External suite {name!r} collides with a built-in suite")
        found[name] = document
    return found


def available() -> list[str]:
    return sorted(_documents())


def load(name: str = DEFAULT) -> Suite:
    documents = _documents()
    if name not in documents:
        raise ValueError(f"Unknown suite {name!r}; available: {sorted(documents)}")
    raw = documents[name]
    if raw.get("components", "registered") != "registered":
        raise ValueError("A suite takes every registered component; it never lists models")
    suite = Suite(name=raw["name"], version=int(raw["version"]), schema=raw["schema"],
                  gates=tuple(str(g) for g in raw.get("gates", ())),
                  evaluations=tuple(str(e) for e in raw["evaluations"]),
                  datasets=tuple(raw["datasets"]), headline=dict(raw.get("headline") or {}),
                  behaviour=dict(raw.get("behaviour") or {}), cost=dict(raw.get("cost") or {}))
    known_evaluations = registry.evaluations()
    unknown = [e for e in (*suite.gates, *suite.evaluations) if e not in known_evaluations]
    if unknown:
        raise ValueError(f"Suite {name} names unregistered evaluations: {unknown}")
    members = (*suite.gates, *suite.evaluations)
    if len(set(members)) != len(members):
        raise ValueError(f"Suite {name} has a duplicate gate or evaluation")
    if any(known_evaluations[e].group == "gates" for e in suite.evaluations):
        raise ValueError(f"Suite {name} lists a gate among its experiments")
    if any(known_evaluations[g].group != "gates" for g in suite.gates):
        raise ValueError(f"Suite {name} lists an experiment among its gates")
    missing = [d for d in suite.datasets if d not in registry.datasets()]
    if missing or len(set(suite.datasets)) != len(suite.datasets):
        raise ValueError(f"Suite {name} names unregistered or duplicate datasets: {missing}")
    candidates = (suite.headline.get("strong_predictors") or {}).get("candidates") or []
    unknown = [p for p in candidates if p not in registry.predictors()]
    if unknown:
        raise ValueError(f"Suite {name} declares unregistered strong-predictor candidates: {unknown}")
    if suite.headline and suite.headline.get("evaluation") not in suite.evaluations:
        raise ValueError(f"Suite {name} takes its headline from an evaluation it does not include")
    return suite

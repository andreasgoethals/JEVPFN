"""Score records: one JSON file per suite, evaluation, component and dataset.

    results/<suite>/<evaluation>/<component>/<dataset>.json

A record (`schema` "decisionlift.score/1") holds every configuration of one component on one
dataset under one evaluation version, with its cost and provenance. The JSON Schema in
`score.schema.json` documents the same shape for other tools; `validate` enforces it here
without a third-party dependency. Records merge only when schema, evaluation (name and
version), suite, component and dataset (name and revision) agree; a merge never overwrites
a configuration with different content.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from decisionlift.core.utils.files import atomic_text

SCHEMA = "decisionlift.score/1"
SCHEMA_FILE = Path(__file__).with_name("score.schema.json")
STATUSES = ("ok", "error", "skipped")
COMPONENT_KINDS = ("decision", "embedder", "encoder", "predictor", "native")


class SchemaError(ValueError):
    """A record does not match `decisionlift.score/1`."""


class MergeError(ValueError):
    """Two records cannot be merged (different schema, evaluation, dataset or content)."""


@dataclass(frozen=True)
class Component:
    kind: str
    name: str
    revision: str


@dataclass(frozen=True)
class DatasetRef:
    name: str
    revision: str


@dataclass(frozen=True)
class Configuration:
    arm: str
    predictor: str | None
    feature_set: str | None
    status: str
    metrics: dict = field(default_factory=dict)
    per_fold: list = field(default_factory=list)
    ci: dict = field(default_factory=dict)

    @property
    def key(self) -> tuple:
        return (self.arm, self.predictor, self.feature_set)


@dataclass(frozen=True)
class Cost:
    gpu_seconds: float | None = None
    requests: int | None = None
    tokens: int | None = None
    hardware: str | None = None


@dataclass(frozen=True)
class Provenance:
    commit: str
    versions: dict
    created: str
    job_ids: list = field(default_factory=list)
    artifact_checksums: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ScoreRecord:
    evaluation: str
    evaluation_version: int
    suite: str
    component: Component
    dataset: DatasetRef
    configurations: tuple[Configuration, ...]
    cost: Cost
    provenance: Provenance
    schema: str = SCHEMA

    # -- serialisation -------------------------------------------------------------------
    def to_dict(self) -> dict:
        data = asdict(self)
        data["configurations"] = [asdict(c) for c in self.configurations]
        return {"schema": data.pop("schema"), **data}

    @classmethod
    def from_dict(cls, data: dict) -> ScoreRecord:
        validate(data)
        return cls(
            schema=data["schema"],
            evaluation=data["evaluation"],
            evaluation_version=data["evaluation_version"],
            suite=data["suite"],
            component=Component(**data["component"]),
            dataset=DatasetRef(**data["dataset"]),
            configurations=tuple(Configuration(**c) for c in data["configurations"]),
            cost=Cost(**data["cost"]),
            provenance=Provenance(**data["provenance"]),
        )

    def path(self, root: Path) -> Path:
        """`<root>/<suite>/<evaluation>/<component>/<dataset>.json`."""
        for value in (self.suite, self.evaluation, self.component.name, self.dataset.name):
            if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", value) or ".." in value:
                raise SchemaError(f"Invalid score record path component: {value!r}")
        return Path(root) / self.suite / self.evaluation / self.component.name / f"{self.dataset.name}.json"

    def write(self, root: Path) -> Path:
        validate(self.to_dict())
        target = self.path(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_text(target, json.dumps(self.to_dict(), indent=1, sort_keys=False, allow_nan=False) + "\n")
        return target

    @classmethod
    def read(cls, path: Path) -> ScoreRecord:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # -- merging -------------------------------------------------------------------------
    @property
    def identity(self) -> tuple:
        return (self.schema, self.evaluation, self.evaluation_version, self.suite,
                self.component.kind, self.component.name, self.component.revision,
                self.dataset.name, self.dataset.revision)

    def merge(self, other: ScoreRecord) -> ScoreRecord:
        """Union of configurations; refuses records of another schema, evaluation (version),
        suite, component or dataset (revision), and conflicting configurations."""
        labels = ("schema", "evaluation", "evaluation_version", "suite", "component kind",
                  "component name", "component revision", "dataset", "dataset revision")
        for label, mine, theirs in zip(labels, self.identity, other.identity, strict=True):
            if mine != theirs:
                raise MergeError(f"Cannot merge records with different {label}: {mine!r} != {theirs!r}")
        merged = {c.key: c for c in self.configurations}
        for configuration in other.configurations:
            existing = merged.get(configuration.key)
            if existing is not None and existing != configuration:
                raise MergeError(f"Conflicting results for configuration {configuration.key}")
            merged[configuration.key] = configuration
        jobs = list(dict.fromkeys([*self.provenance.job_ids, *other.provenance.job_ids]))
        checksums = dict(self.provenance.artifact_checksums)
        for name, value in other.provenance.artifact_checksums.items():
            if checksums.setdefault(name, value) != value:
                raise MergeError(f"Conflicting checksum for artifact {name!r}")
        versions = dict(self.provenance.versions)
        for key, value in other.provenance.versions.items():
            if versions.setdefault(key, value) != value:
                raise MergeError(f"Conflicting scientific provenance for {key!r}")
        provenance = Provenance(commit=self.provenance.commit, versions=versions,
                                created=max(self.provenance.created, other.provenance.created),
                                job_ids=jobs, artifact_checksums=checksums)
        cost = Cost(**{k: _add(getattr(self.cost, k), getattr(other.cost, k))
                       for k in ("gpu_seconds", "requests", "tokens")},
                    hardware=self.cost.hardware if self.cost.hardware == other.cost.hardware
                    else ",".join(sorted({h for h in (self.cost.hardware, other.cost.hardware) if h})) or None)
        overlap = {c.key for c in self.configurations} & {c.key for c in other.configurations}
        if overlap:
            mine = {c.key for c in self.configurations}
            theirs = {c.key for c in other.configurations}
            if theirs <= mine:
                cost = self.cost
            elif mine <= theirs:
                cost = other.cost
            elif self.cost != Cost() or other.cost != Cost():
                raise MergeError("Cannot apportion aggregate costs across partially overlapping records")
        return ScoreRecord(self.evaluation, self.evaluation_version, self.suite, self.component,
                           self.dataset, tuple(merged.values()), cost, provenance)


def _add(a, b):
    return None if a is None and b is None else (a or 0) + (b or 0)


# -- validation --------------------------------------------------------------------------
def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise SchemaError(message)


def _object(value, name: str, required: dict) -> None:
    _expect(isinstance(value, dict), f"{name} must be an object")
    missing = set(required) - set(value)
    extra = set(value) - set(required)
    _expect(not missing, f"{name} lacks {sorted(missing)}")
    _expect(not extra, f"{name} has unknown fields {sorted(extra)}")
    for key, types in required.items():
        # bool is an int subclass, but never a valid count, version or number here.
        _expect(isinstance(value[key], types) and not isinstance(value[key], bool),
                f"{name}.{key} has the wrong type")


NUMBER = (int, float, type(None))
TOP = {"schema": str, "evaluation": str, "evaluation_version": int, "suite": str,
       "component": dict, "dataset": dict, "configurations": list, "cost": dict, "provenance": dict}
CONFIGURATION = {"arm": str, "predictor": (str, type(None)), "feature_set": (str, type(None)),
                 "status": str, "metrics": dict, "per_fold": list, "ci": dict}


def validate(data: dict) -> None:
    """Raise `SchemaError` unless `data` is a valid `decisionlift.score/1` record."""
    _object(data, "record", TOP)
    _expect(data["schema"] == SCHEMA, f"Unknown schema {data['schema']!r}; expected {SCHEMA}")
    _expect(data["evaluation_version"] >= 0, "evaluation_version must be non-negative")
    _object(data["component"], "component", {"kind": str, "name": str, "revision": str})
    _expect(data["component"]["kind"] in COMPONENT_KINDS, "Unknown component kind")
    _object(data["dataset"], "dataset", {"name": str, "revision": str})
    _object(data["cost"], "cost", {"gpu_seconds": NUMBER, "requests": (int, type(None)),
                                   "tokens": (int, type(None)), "hardware": (str, type(None))})
    _object(data["provenance"], "provenance", {"commit": str, "versions": dict, "created": str,
                                               "job_ids": list, "artifact_checksums": dict})
    for key in ("gpu_seconds", "requests", "tokens"):
        value = data["cost"][key]
        _expect(value is None or (math.isfinite(value) and value >= 0),
                f"Cost {key} must be finite and nonnegative or null")
    keys = set()
    for index, configuration in enumerate(data["configurations"]):
        _object(configuration, f"configurations[{index}]", CONFIGURATION)
        _expect(configuration["status"] in STATUSES, f"Unknown status {configuration['status']!r}")
        for metric, value in configuration["metrics"].items():
            _expect(isinstance(value, NUMBER) and not isinstance(value, bool), f"Metric {metric} is not a number")
            _expect(value is None or math.isfinite(value), f"Metric {metric} must be finite or null")
        key = (configuration["arm"], configuration["predictor"], configuration["feature_set"])
        _expect(key not in keys, f"Duplicate configuration {key}")
        keys.add(key)


def json_schema() -> dict:
    return json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))

"""Scores from out-of-fold prediction artifacts: labels are joined here, never stored with them.

`score_artifacts` turns every prediction artifact of one evaluation into score records (one
per component and dataset; one configuration per arm, variant and predictor; one `per_fold`
entry per fold naming its artifact, checksum, rows and score). `recompute` re-derives every
stored fold score and mean from the artifacts and reports each mismatch; `verify` uses it.

Headline metrics (`HEADLINE_METRICS`): ROC-AUC for binary tasks (probability of the last class
in the recorded class order, the positive class), macro one-vs-rest ROC-AUC for multiclass
tasks and R² for regression.
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from decisionlift.results import artifacts
from decisionlift.results.schema import (
    Component,
    Configuration,
    Cost,
    DatasetRef,
    Provenance,
    ScoreRecord,
)

HEADLINE_METRICS = {"binary_classification": "roc_auc", "multiclass_classification": "roc_auc_ovr_macro",
                    "regression": "r2"}
#: Absolute tolerance of a recomputed score; recomputation is deterministic, so any larger
#: difference means the artifact or the record changed.
TOLERANCE = 1e-12


def metric_name(task_type: str) -> str:
    try:
        return HEADLINE_METRICS[task_type]
    except KeyError:
        raise ValueError(f"Unknown task type {task_type!r}") from None


def score(frame: pd.DataFrame, labels: pd.Series, metadata: dict) -> float:
    """The headline metric of one fold: predictions joined to labels by row id."""
    from sklearn.metrics import r2_score, roc_auc_score

    artifacts.validate_frame(frame, metadata["task_type"], metadata["class_order"])
    if not labels.index.is_unique:
        raise ValueError("Labels must be unique by source row id")
    missing = ~frame.row_id.isin(labels.index)
    if missing.any():
        raise ValueError(f"{int(missing.sum())} prediction rows have no label")
    y = labels.loc[frame.row_id].to_numpy()
    task = metadata["task_type"]
    if task == "regression":
        return float(r2_score(y.astype(float), frame["prediction"].to_numpy(float)))
    columns = [c for c in frame.columns if c.startswith("p_c")]
    probabilities = frame[columns].to_numpy(float)
    classes = list(metadata["class_order"])
    if len(classes) != len(columns):
        raise ValueError("Probability columns differ from the recorded class order")
    if not np.isin(y, classes).all():
        raise ValueError("Held-out labels differ from the artifact's class vocabulary")
    if task == "binary_classification":
        positive = metadata["positive_class"]
        if positive not in classes:
            raise ValueError("Unknown positive class")
        return float(roc_auc_score(y == positive, probabilities[:, classes.index(positive)]))
    # Integer indices preserve the released class identity even for nonsorted vocabularies.
    positions = {value: i for i, value in enumerate(classes)}
    encoded = np.array([positions[value] for value in y])
    return float(roc_auc_score(encoded, probabilities, multi_class="ovr", average="macro",
                               labels=np.arange(len(classes))))


@lru_cache(maxsize=32)
def dataset_labels(name: str) -> pd.Series:
    """Targets of a registered dataset indexed by source row id (`csv:<position>`)."""
    from decisionlift.core import registry

    loaded = registry.dataset(name).load(allow_download=False)
    target = loaded.frame[loaded.metadata.target].reset_index(drop=True)
    target.index = [f"csv:{i}" for i in range(len(target))]
    target.attrs.update(task_type=loaded.metadata.task_type, class_order=list(loaded.metadata.classes))
    return target


def _group(root: Path, evaluation: str) -> dict:
    groups = defaultdict(list)
    for path in artifacts.prediction_files(root / evaluation):
        parts = path.relative_to(root).parts
        if len(parts) != 6:
            raise ValueError(f"Unexpected prediction layout: {path}")
        groups[parts[1:3]].append(path)
    return groups


def _check_fold(root, path, frame, meta, evaluation, component, dataset, expected=None):
    if (meta["evaluation"], meta["component"], meta["dataset"]) != (evaluation, component, dataset):
        raise ValueError(f"{path}: artifact identity differs from its record")
    keys = {k: meta[k] for k in ("evaluation", "component", "dataset", "arm", "predictor", "variant", "fold")}
    if artifacts.prediction_path(root, **keys).resolve() != path.resolve():
        raise ValueError(f"{path}: artifact identity differs from its location")
    if expected is not None:
        test = expected.get(meta["fold"])
        if test is None or set(frame.row_id) != test:
            raise ValueError(f"{path}: rows differ from the prespecified outer test fold")


def _check_revisions(meta, component_revision, dataset_revision, evaluation_version):
    for key, expected in (("component_revision", component_revision), ("dataset_revision", dataset_revision),
                          ("evaluation_version", evaluation_version)):
        if expected in (None, "") or meta.get(key) != expected:
            raise ValueError(f"{key} in the prediction artifact differs from the release")


def _complete(folds, ids, labels, expected):
    numbers = [f["fold"] for f in folds]
    required = set(expected) if expected is not None else set(range(5))
    if len(numbers) != len(required) or set(numbers) != required:
        raise ValueError("A published configuration needs every prescribed outer fold exactly once")
    if len(ids) != len(set(ids)) or set(ids) != set(labels.index):
        raise ValueError("The outer folds must cover every dataset row exactly once")


def score_artifacts(root: Path, *, suite: str, evaluation: str, evaluation_version: int, revisions: dict,
                    dataset_revisions: dict, labels=dataset_labels, commit: str = "unknown",
                    created: str = "", test_folds=None) -> list[ScoreRecord]:
    """Score records of every prediction artifact below `root` for one evaluation.

    `revisions` maps component name -> revision and `dataset_revisions` dataset -> revision
    (the registry's pinned identities). Paths in `per_fold` are relative to `root`.
    """
    root = Path(root)
    records = []
    for (component, dataset), items in sorted(_group(root, evaluation).items()):
        y = labels(dataset)
        expected = test_folds(dataset) if test_folds else None
        configurations: dict = defaultdict(list)
        ids = defaultdict(list)
        kinds, checksums = set(), {}
        for path in items:
            frame, metadata = artifacts.read_predictions(path)
            _check_fold(root, path, frame, metadata, evaluation, component, dataset, expected)
            _check_revisions(metadata, revisions.get(component), dataset_revisions.get(dataset), evaluation_version)
            if metadata["task_type"] != y.attrs.get("task_type", metadata["task_type"]):
                raise ValueError(f"{path}: task type differs from the dataset")
            if list(metadata["class_order"]) != y.attrs.get("class_order", list(metadata["class_order"])):
                raise ValueError(f"{path}: class order differs from the dataset")
            kinds.add(metadata["component_kind"])
            relative = path.relative_to(root).as_posix()
            checksum = artifacts.sha256_file(path)
            checksums[relative] = checksum
            value = score(frame, y, metadata)
            if not np.isfinite(value):
                raise ValueError(f"{path}: undefined held-out score")
            key = metadata["arm"], metadata["predictor"], metadata.get("variant")
            ids[key].extend(frame.row_id)
            configurations[key].append(
                {"fold": metadata["fold"], "artifact": relative, "sha256": checksum, "rows": int(len(frame)),
                 "score": value, "metric": metric_name(metadata["task_type"])})
        if len(kinds) != 1:
            raise ValueError(f"{component} has artifacts of several component kinds: {sorted(kinds)}")
        built = []
        for (arm, predictor, variant), folds in sorted(configurations.items(), key=lambda i: tuple(map(str, i[0]))):
            _complete(folds, ids[(arm, predictor, variant)], y, expected)
            folds.sort(key=lambda f: f["fold"])
            metric = folds[0]["metric"]
            built.append(Configuration(arm=arm, predictor=predictor, feature_set=variant, status="ok",
                                       metrics={metric: float(np.mean([f["score"] for f in folds])),
                                                "folds": len(folds)},
                                       per_fold=folds))
        records.append(ScoreRecord(
            evaluation=evaluation, evaluation_version=evaluation_version, suite=suite,
            component=Component(kind=kinds.pop(), name=component, revision=str(revisions.get(component, "unknown"))),
            dataset=DatasetRef(name=dataset, revision=str(dataset_revisions.get(dataset, "unknown"))),
            configurations=tuple(built), cost=Cost(),
            provenance=Provenance(commit=commit, versions={evaluation: evaluation_version}, created=created,
                                  job_ids=[], artifact_checksums=checksums)))
    return records


def has_predictions(record: ScoreRecord) -> bool:
    return any(isinstance(f, dict) and "artifact" in f for c in record.configurations for f in c.per_fold)


def recompute(record: ScoreRecord, root: Path, *, labels=dataset_labels, test_folds=None) -> list[str]:
    """Independently verify lineage, test-row membership and the recomputed fold and mean scores."""
    problems = []
    y = labels(record.dataset.name)
    expected = test_folds(record.dataset.name) if test_folds else None
    for configuration in record.configurations:
        if configuration.status != "ok":
            continue
        prefix = f"{record.component.name}/{record.dataset.name}/{configuration.key}"
        try:
            values, ids, measures = [], [], set()
            for fold in configuration.per_fold:
                name = fold["artifact"]
                path = artifacts.relative_member(root, name)
                checksum = artifacts.sha256_file(path)
                if checksum != fold["sha256"] or checksum != record.provenance.artifact_checksums.get(name):
                    raise ValueError("artifact checksum differs")
                frame, meta = artifacts.read_predictions(path)
                _check_fold(root, path, frame, meta, record.evaluation, record.component.name,
                            record.dataset.name, expected)
                _check_revisions(meta, record.component.revision, record.dataset.revision, record.evaluation_version)
                if (meta["arm"], meta["predictor"], meta["variant"]) != configuration.key:
                    raise ValueError("artifact describes another configuration")
                if meta["component_kind"] != record.component.kind or meta["fold"] != fold["fold"] or len(frame) != fold["rows"]:
                    raise ValueError("artifact kind, fold or row count differs")
                if meta["task_type"] != y.attrs.get("task_type", meta["task_type"]) or list(meta["class_order"]) != y.attrs.get("class_order", list(meta["class_order"])):
                    raise ValueError("artifact task or class order differs from the dataset")
                metric = metric_name(meta["task_type"])
                value = score(frame, y, meta)
                if metric != fold["metric"] or not np.isclose(value, fold["score"], rtol=0, atol=TOLERANCE):
                    raise ValueError(f"fold {meta['fold']} score differs")
                values.append(value)
                ids.extend(frame.row_id)
                measures.add(metric)
            _complete(configuration.per_fold, ids, y, expected)
            if len(measures) != 1 or configuration.metrics.get("folds") != len(values):
                raise ValueError("inconsistent metric or number of folds")
            metric = measures.pop()
            if not np.isclose(np.mean(values), configuration.metrics[metric], rtol=0, atol=TOLERANCE):
                raise ValueError("mean score differs")
        except (ValueError, KeyError, TypeError, OSError) as exc:
            problems.append(f"{prefix}: {exc}")
    return problems

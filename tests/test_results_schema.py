"""`decisionlift.score/1` records: validation, JSON round trip, the JSON Schema file and merging."""

from __future__ import annotations

import copy
import dataclasses
import json

import pytest

from decisionlift import cli
from decisionlift.results import schema as s


def record(**changes) -> s.ScoreRecord:
    base = s.ScoreRecord(
        evaluation="B1",
        evaluation_version=1,
        suite="decisionlift-v1",
        component=s.Component(kind="decision", name="liquid", revision="a" * 40),
        dataset=s.DatasetRef(name="BIN_TEXT_FAKE_JOB_POSTING", revision="version 1"),
        configurations=(
            s.Configuration(arm="per_column", predictor="catboost", feature_set="non_text_plus_per_column",
                            status="ok", metrics={"roc_auc": 0.91, "log_loss": 0.21},
                            per_fold=[{"fold": 0, "roc_auc": 0.9}], ci={"roc_auc": [0.89, 0.93]}),
        ),
        cost=s.Cost(gpu_seconds=12.5, requests=1000, tokens=250000, hardware="b200"),
        provenance=s.Provenance(commit="b" * 40, versions={"B1": 1}, created="2026-12-04T10:00:00Z",
                                job_ids=["123"], artifact_checksums={"predictions.parquet": "c" * 64}),
    )
    return dataclasses.replace(base, **changes)


def test_a_record_round_trips_through_json(tmp_path):
    original = record()
    path = original.write(tmp_path)
    assert path == tmp_path / "decisionlift-v1" / "B1" / "liquid" / "BIN_TEXT_FAKE_JOB_POSTING.json"
    loaded = s.ScoreRecord.read(path)
    assert loaded == original
    assert json.loads(path.read_text(encoding="utf-8"))["schema"] == "decisionlift.score/1"
    assert s.ScoreRecord.from_dict(json.loads(json.dumps(original.to_dict()))) == original


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.update(schema="decisionlift.score/2"), "Unknown schema"),
    (lambda d: d.pop("cost"), "lacks"),
    (lambda d: d.update(extra=1), "unknown fields"),
    (lambda d: d["component"].update(kind="oracle"), "component kind"),
    (lambda d: d["configurations"][0].update(status="maybe"), "Unknown status"),
    (lambda d: d["configurations"][0]["metrics"].update(roc_auc="high"), "not a number"),
    (lambda d: d["configurations"].append(copy.deepcopy(d["configurations"][0])), "Duplicate configuration"),
    (lambda d: d.update(evaluation_version=True), "wrong type"),
    (lambda d: d["cost"].update(requests=1.5), "wrong type"),
])
def test_invalid_records_are_refused(mutate, message):
    data = record().to_dict()
    mutate(data)
    with pytest.raises(s.SchemaError, match=message):
        s.validate(data)


def test_the_json_schema_file_agrees_with_validation():
    jsonschema = pytest.importorskip("jsonschema")
    schema = s.json_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    good = record().to_dict()
    assert not list(validator.iter_errors(good))
    for mutate in (lambda d: d.update(schema="x"), lambda d: d.pop("provenance"),
                   lambda d: d["configurations"][0].update(status="maybe"),
                   lambda d: d["component"].update(kind="oracle")):
        bad = copy.deepcopy(good)
        mutate(bad)
        assert list(validator.iter_errors(bad))
        with pytest.raises(s.SchemaError):
            s.validate(bad)


def test_compatible_records_merge_configurations_cost_and_provenance():
    other = record(
        configurations=(s.Configuration(arm="joint", predictor="catboost", feature_set="non_text_plus_joint",
                                        status="error", metrics={}, per_fold=[], ci={}),),
        cost=s.Cost(gpu_seconds=2.5, requests=10, tokens=None, hardware="b200"),
        provenance=s.Provenance(commit="b" * 40, versions={"B1": 1}, created="2026-12-05T10:00:00Z",
                                job_ids=["124"], artifact_checksums={"joint.parquet": "d" * 64}),
    )
    merged = record().merge(other)
    assert [c.arm for c in merged.configurations] == ["per_column", "joint"]
    assert merged.cost == s.Cost(gpu_seconds=15.0, requests=1010, tokens=250000, hardware="b200")
    assert merged.provenance.job_ids == ["123", "124"]
    assert merged.provenance.created == "2026-12-05T10:00:00Z"
    assert set(merged.provenance.artifact_checksums) == {"predictions.parquet", "joint.parquet"}
    assert record().merge(record()).configurations == record().configurations  # idempotent
    s.validate(merged.to_dict())


@pytest.mark.parametrize("changes, label", [
    ({"schema": "decisionlift.score/2"}, "schema"),
    ({"evaluation": "B2"}, "evaluation"),
    ({"evaluation_version": 2}, "evaluation_version"),
    ({"suite": "decisionlift-v2"}, "suite"),
    ({"dataset": s.DatasetRef(name="BIN_TEXT_FAKE_JOB_POSTING", revision="version 2")}, "dataset revision"),
    ({"dataset": s.DatasetRef(name="MUL_TEXT_WINE_REVIEW", revision="version 1")}, "dataset"),
    ({"component": s.Component(kind="decision", name="liquid", revision="e" * 40)}, "component revision"),
])
def test_merges_across_schema_evaluation_or_dataset_versions_are_refused(changes, label):
    with pytest.raises(s.MergeError, match=f"different {label}"):
        record().merge(record(**changes))


def test_conflicting_results_for_one_configuration_are_refused():
    changed = dataclasses.replace(record().configurations[0], metrics={"roc_auc": 0.5})
    with pytest.raises(s.MergeError, match="Conflicting results"):
        record().merge(record(configurations=(changed,)))


def test_cli_verify_checks_every_record_and_its_location(tmp_path, capsys):
    record().write(tmp_path)
    assert cli.main(["verify", str(tmp_path)]) == 0
    misplaced = tmp_path / "decisionlift-v1" / "B1" / "liquid" / "OTHER.json"
    misplaced.write_text(json.dumps(record().to_dict()), encoding="utf-8")
    assert cli.main(["verify", str(tmp_path)]) == 1
    assert "expected" in capsys.readouterr().out


def test_strict_verification_requires_a_registered_type_and_measurement_evidence(tmp_path, capsys):
    sample = record(evaluation="A1")
    args = ["--root", str(tmp_path), "verify", "--suite", sample.suite]
    assert cli.main(args) == 1
    assert "No matching records" in capsys.readouterr().out
    for name, kind, expected in (("liquid", "predictor", "component kind"),
                                 ("unregistered-model", "decision", "unregistered component")):
        row = dataclasses.replace(sample, component=s.Component(kind, name, sample.component.revision),
                                  provenance=dataclasses.replace(sample.provenance, artifact_checksums={}))
        row.write(tmp_path)
        assert cli.main([*args, "--component", name]) == 1
        report = capsys.readouterr().out
        assert expected in report and "checksummed evidence" in report


def test_gate_acceptance_requires_explicit_component_wide_approval():
    from decisionlift.results import store, summaries

    base = record(evaluation="0", dataset=s.DatasetRef(store.ALL_DATASETS, "suite"))
    cfg = s.Configuration(arm="pilot", predictor=None, feature_set=None, status="ok", metrics={"accepted": 1})
    def status(row):
        return summaries.models_table([row], ["0"]).iloc[0].gate_0

    assert status(dataclasses.replace(base, configurations=(cfg,))) == "accepted"
    assert status(dataclasses.replace(base, configurations=(dataclasses.replace(cfg, metrics={"pilot_accepted": 1}),))) == "not_accepted"
    assert status(dataclasses.replace(base, configurations=())) == "not_accepted"
    assert status(dataclasses.replace(record(evaluation="0"), configurations=(cfg,))) == "not_accepted"
    assert "gate_0" in summaries.models_table([], ["0"]).columns


def test_verified_export_checksum_alone_cannot_validate_changed_score(tmp_path, monkeypatch, capsys):
    import hashlib

    from decisionlift.core import registry

    payload = b"qualified Group A export"
    checksum = hashlib.sha256(payload).hexdigest()
    sample = record(evaluation="A1")
    sample = dataclasses.replace(
        sample, evaluation_version=registry.evaluation("A1").version(),
        component=dataclasses.replace(sample.component, revision=cli._revisions()[sample.component.name]),
        dataset=dataclasses.replace(sample.dataset, revision=registry.datasets()[sample.dataset.name].meta.revision),
        provenance=dataclasses.replace(sample.provenance, artifact_checksums={"fixture-source.zip": checksum}))
    mirror = tmp_path / sample.suite / "artifacts" / "evidence" / "sha256" / checksum
    mirror.parent.mkdir(parents=True)
    mirror.write_bytes(payload)
    get = registry.evaluation
    source = dataclasses.replace(get("A1"), score_export=lambda suite: [sample])
    monkeypatch.setattr(registry, "evaluation", lambda name: source if name == "A1" else get(name))
    args = ["--root", str(tmp_path), "verify", "--suite", sample.suite]
    sample.write(tmp_path)
    assert cli.main(args) == 0
    altered = dataclasses.replace(sample.configurations[0], metrics={"roc_auc": 0.99})
    dataclasses.replace(sample, configurations=(altered,)).write(tmp_path)
    assert cli.main(args) == 1
    assert "differ from the qualified scientific export" in capsys.readouterr().out
    dataclasses.replace(sample, configurations=()).write(tmp_path)
    assert cli.main(args) == 1
    assert "differ from the qualified scientific export" in capsys.readouterr().out

    sample.write(tmp_path)
    second_name = "BIN_TEXT_JIGSAW_TOXICITY"
    second = dataclasses.replace(sample, dataset=s.DatasetRef(second_name, registry.dataset(second_name).meta.revision))
    source = dataclasses.replace(source, score_export=lambda suite: [sample, second])
    assert cli.main(args) == 1
    assert "missing published score record" in capsys.readouterr().out
    second.write(tmp_path)
    assert cli.main(args) == 0

    # A missing entire evaluation has no remaining records to trigger scientific re-scoring.
    from decisionlift.results import artifacts

    folder = tmp_path / sample.suite / "summaries"
    folder.mkdir()
    (folder / "sources.json").write_text(json.dumps({
        "suite": sample.suite, "records": 1, "record_sha256": {"A3/liquid/BIN_TEXT_FAKE_JOB_POSTING.json": checksum},
    }), encoding="utf-8")
    artifacts.write_manifest(folder)
    assert cli.main(args) == 1
    assert "missing published score record" in capsys.readouterr().out


def test_record_files_follow_the_same_order_on_windows_and_posix(tmp_path):
    from decisionlift.results.store import record_files
    folder = tmp_path / "s" / "A1" / "m"
    folder.mkdir(parents=True)
    for name in ("BIN_TEXT", "REG_TEXT", "_all", "MUL_TEXT"):
        (folder / f"{name}.json").write_text("{}", encoding="utf-8")
    assert [p.stem for p in record_files("s", tmp_path)] == ["_all", "BIN_TEXT", "MUL_TEXT", "REG_TEXT"]


def test_record_merge_retains_independent_scientific_versions_and_rejects_conflicts():
    first = record()
    extra = dataclasses.replace(first.provenance, versions={"B1": 1, "substudy": 2})
    assert first.merge(dataclasses.replace(first, provenance=extra)).provenance.versions == extra.versions
    with pytest.raises(s.MergeError, match="scientific provenance"):
        first.merge(dataclasses.replace(first, provenance=dataclasses.replace(extra, versions={"B1": 2})))


@pytest.mark.parametrize("key,value", [("gpu_seconds", -1.0), ("gpu_seconds", float("inf")), ("tokens", -2)])
def test_cost_records_refuse_impossible_costs(key, value):
    body = record().to_dict()
    body["cost"][key] = value
    with pytest.raises(s.SchemaError, match="finite and nonnegative"):
        s.validate(body)

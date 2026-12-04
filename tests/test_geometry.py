"""Distance meaning, pair order and degenerate-output safety, without inference."""

import numpy as np
import pandas as pd
import pytest

from decisionlift.evaluations.A.geometry import (
    decision_distances,
    distance_agreement,
    encoder_distances,
)


def test_pairs_have_same_order_and_known_distances():
    x = np.array([[1, 0], [0, 1], [1, 1]])
    np.testing.assert_allclose(encoder_distances(x), [1, 1 - 2**-.5, 1 - 2**-.5])
    np.testing.assert_allclose(decision_distances([0, .25, 1]), [.25, 1, .75])
    np.testing.assert_allclose(decision_distances([[1, 0], [.75, .25], [0, 1]]),
                               [.25, 1, .75])


def test_all_nine_probabilities_matter_even_when_means_agree():
    p = np.zeros((2, 9))
    p[0, 4] = 1
    p[1, [0, 8]] = .5
    assert np.all(p @ np.arange(-4, 5) == 0)
    assert decision_distances(p).item() == 1


def test_constant_output_is_undefined_and_pairs_are_not_independent():
    d = encoder_distances(np.eye(3))
    result = distance_agreement(d, decision_distances([.2, .2, .2]))
    assert result['spearman'] is None
    assert result['independent_pairs'] is False
    result = distance_agreement([.1, .2, .3], [.3, .2, .1])
    assert result['spearman'] == -1
    assert 'pvalue' not in result


@pytest.mark.parametrize('bad', [[[0, 0], [1, 0]], [[1, 0], [float('nan'), 1]]])
def test_invalid_embeddings_fail_without_silent_pair_dropping(bad):
    with pytest.raises(ValueError):
        encoder_distances(bad)


@pytest.mark.parametrize('bad', [[-0.1, .5], [.5, float('nan')], [[.5, .4], [.3, .7]]])
def test_invalid_probabilities_fail(bad):
    with pytest.raises(ValueError):
        decision_distances(bad)


def test_500_texts_have_124750_pairs_and_misaligned_lengths_fail():
    assert len(encoder_distances(np.ones((500, 4)))) == 124750
    with pytest.raises(ValueError):
        distance_agreement([0, 1], [0, 1, 2])


def test_geometry_export_requires_every_declared_dataset_field_and_comparison():
    from decisionlift.core.utils.serialization import digest
    from decisionlift.evaluations.A.geometry_export import check_export_coverage

    cfg = {"encoders": ["a", "b"], "texts_per_group": 500}
    fields = {"d": ["note", "empty"]}
    row = {"dataset": "d", "field": "note", "texts": 4, "pairs": 6}
    tables = {
        "sources": pd.DataFrame([{"dataset": "d", "config": digest(cfg)}]),
        "coverage": pd.DataFrame([dict(row, missing_providers=""),
                                  {"dataset": "d", "field": "empty", "texts": 0, "missing_providers": ""}]),
        "comparisons": pd.DataFrame([dict(row, provider="p", encoder=e, artifact_id="features") for e in cfg["encoders"]]),
        "encoder_references": pd.DataFrame([dict(row, left_encoder="a", right_encoder="b")]),
    }
    check_export_coverage(tables, fields, cfg, ["p"])
    with pytest.raises(ValueError, match="dataset coverage"):
        check_export_coverage(tables, {**fields, "lost": ["text"]}, cfg, ["p"])
    for name in ("coverage", "comparisons", "encoder_references"):
        with pytest.raises(ValueError, match="field coverage|missing geometry comparisons"):
            check_export_coverage({**tables, name: tables[name].iloc[:-1]}, fields, cfg, ["p"])
    with pytest.raises(ValueError, match="pair count"):
        check_export_coverage({**tables, "comparisons": tables["comparisons"].assign(pairs=5)}, fields, cfg, ["p"])
    with pytest.raises(ValueError, match="duplicate"):
        repeated = pd.concat([tables["comparisons"], tables["comparisons"].iloc[[0]]])
        check_export_coverage({**tables, "comparisons": repeated}, fields, cfg, ["p"])


def test_only_the_verified_source_checksum_can_reuse_a_v1_geometry_protocol():
    from decisionlift.evaluations.A.geometry_study import matches_geometry_protocol

    current = {"source": "dataset", "implementation": {"A3": 1}}
    historical = {**current, "implementation": "378d9c7ba56853255037eb53c85ca312071883b6e91d09e6ece1f46b38c74ada"}
    assert matches_geometry_protocol(historical, current)
    assert not matches_geometry_protocol({**historical, "source": "different"}, current)
    assert not matches_geometry_protocol({**historical, "implementation": "other"}, current)
    assert not matches_geometry_protocol(historical, {**current, "implementation": {"A3": 2}})


def test_gate_entry_point_always_runs_the_geometry_pilot(monkeypatch):
    import subprocess
    from types import SimpleNamespace

    from decisionlift import cli

    commands = []
    def capture(command, check):
        commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", capture)
    for phase in ("A0", "A3"):
        assert cli.main(["run", phase, "--", "--dataset", "d"]) == 0
    assert commands[0][1:] == ["-m", "decisionlift.evaluations.A.geometry_study", "--pilot", "--dataset", "d"]
    assert commands[1][1:] == ["-m", "decisionlift.evaluations.A.geometry_study", "--dataset", "d"]


def test_encoder_pair_scores_belong_to_the_left_component_in_configured_order(monkeypatch):
    from decisionlift.evaluations.A import A3

    monkeypatch.setattr(A3, "load_yaml", lambda name: {"encoders": ["z", "a", "m"]})
    assert A3.record_owners("z") == ("z",)
    assert A3.record_owners("a") == A3.record_owners("m") == ("z", "a")
    assert A3.record_owners("decision") == ("decision",)


def test_last_encoder_is_recorded_only_when_both_reference_owners_are_present(tmp_path):
    from dataclasses import replace

    from decisionlift import cli
    from decisionlift.core import registry
    from tests.test_results_schema import record

    suite, dataset = "decisionlift-v1", "BIN_TEXT_FAKE_JOB_POSTING"
    sample = record(evaluation="A3", evaluation_version=registry.evaluation("A3").version())
    sample = replace(sample, dataset=replace(sample.dataset, revision=registry.dataset(dataset).meta.revision))
    for owner in ("e5_small_v2", "e5_large_v2"):
        r = replace(sample, component=replace(sample.component, kind="embedder", name=owner,
                                             revision=cli._revisions()[owner]))
        r.write(tmp_path)
        planned = cli.plan_cells(suite, "qwen3_embedding_0_6b", tmp_path, "A3")
        cell = next(cell for cell in planned if cell["dataset"] == dataset)
        assert cell["present"] is (owner == "e5_large_v2")
        assert len(cell["records"]) == 2


def test_unrelated_or_invalid_geometry_receipts_do_not_qualify_the_study(tmp_path, monkeypatch):
    from decisionlift.evaluations.common.cohorts import cohort_key
    from decisionlift.reporting import overview
    from study import study_audit

    folder = tmp_path / cohort_key()
    folder.mkdir()
    (folder / "BIN_TEXT_FAKE_JOB_POSTING.json").write_text('{"pilot":true}', encoding="utf-8")
    (folder / "unrelated.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(study_audit.paths, "results_dir", lambda *a, **k: tmp_path)
    monkeypatch.setattr(study_audit, "_a0_replay_cells", lambda tables, roster, datasets:
                        {(p, d) for p in roster for d in datasets})
    monkeypatch.setattr(overview, "_export", lambda *a: ("verified", ""))
    status, evidence = study_audit._a0_status(pd.DataFrame())
    assert status == "partial" and "48/48" in evidence and "0/18" in evidence


def test_meaning_pilot_coverage_requires_the_selected_runtime_and_matching_store(isolated_output, monkeypatch):
    import json

    import pytest

    from decisionlift.core.utils import paths
    from decisionlift.core.utils.config import identity_view
    from decisionlift.core.utils.serialization import digest, file_sha256
    from decisionlift.evaluations.A import meaning_swap
    from study.study_audit import meaning_pilot_coverage

    monkeypatch.setattr(paths, "durable_project_override", lambda: isolated_output / "project")
    cfg = meaning_swap.config()
    dataset, provider = cfg["qualifying_datasets"][0], "strands"
    settings = {"runtime": "tested"}
    sample = {n: {"key": str(n)} for n in range(cfg["pilot_requests"])}
    design = dict(dataset=dataset, provider=provider, study=meaning_swap.STUDY, pilot=True,
                  experiment_code=meaning_swap.experiment_code(), sample=digest(sample),
                  config=digest(identity_view(cfg)), settings=digest(settings))
    sources = pd.DataFrame([dict(dataset=dataset, provider=provider, settings_sha256=digest(settings))])
    folder = paths.manifests_dir("A0") / meaning_swap.RESULT_KIND / dataset / provider
    folder.mkdir(parents=True)
    store = paths.results_dir(meaning_swap.RESULT_KIND, dataset, provider, phase="A0") / (digest(design) + ".sqlite3")
    store.parent.mkdir(parents=True)
    store.write_bytes(b"paired measurements")
    (folder / (digest(design) + ".json")).write_text(json.dumps(dict(
        design=design, sample=sample, decision_settings=settings, completed=True, summary={"measured": len(sample)},
        native_jobs=["17"], store_sha256=file_sha256(store))), encoding="utf-8")
    covered, expected = meaning_pilot_coverage([provider], sources)
    assert covered == {(dataset, provider)} and len(expected) == len(cfg["qualifying_datasets"])
    assert not meaning_pilot_coverage([provider], sources.assign(settings_sha256="earlier"))[0]
    store.write_bytes(b"changed")
    with pytest.raises(ValueError, match="conflicting"):
        meaning_pilot_coverage([provider], sources)
    store.unlink()
    assert not meaning_pilot_coverage([provider], sources)[0]

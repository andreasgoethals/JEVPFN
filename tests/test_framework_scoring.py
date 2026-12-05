"""Cross the public prediction, verification, reporting and storage boundaries."""
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from decisionlift.results import artifacts, headline, scoring, store
from decisionlift.results.metrics import headroom_share


def test_headroom_boundary_and_common_predictor_panel():
    np.testing.assert_allclose(headroom_share([.99, .995, 1], [.98, .981, 1]),
                               [.5, np.nan, np.nan], equal_nan=True)
    data = pd.DataFrame([("m", "a", "p", .2), ("m", "a", "q", .4), ("m", "b", "p", .8)],
                        columns=["component", "dataset", "predictor", "gain"])
    out = headline.primary_utility(data, ["p", "q"], {"resamples": 10, "seed": 7})
    assert out.iloc[0].datasets == 1
    assert out.iloc[0].utility == pytest.approx(.3)


@pytest.mark.parametrize("classes,values", [(["yes", "no"], ["no", "yes"] * 4),
                                           (["z", "a", "m"], ["a", "m", "z"] * 3)])
def test_scores_follow_class_identity(classes, values):
    ids = list(map(str, range(len(values))))
    frame = pd.DataFrame({"row_id": ids, **{f"p_c{i:03d}": [float(x == c) for x in values]
                                            for i, c in enumerate(classes)}})
    task = "binary_classification" if len(classes) == 2 else "multiclass_classification"
    meta = {"task_type": task, "class_order": classes, "positive_class": classes[0]}
    assert scoring.score(frame, pd.Series(values, index=ids).iloc[::-1], meta) == 1


def test_concurrent_publication_resume_and_fail_closed_scoring(tmp_path):
    root, records = tmp_path / "pred", tmp_path / "scores"
    ids = [f"csv:{i}" for i in range(10)]
    labels = pd.Series(np.arange(10.), index=ids)
    partitions = {i: set(ids[2*i:2*i+2]) for i in range(5)}
    meta = dict(evaluation="B1", component="toy", component_kind="decision", dataset="example",
                arm="decision", predictor="linear", task_type="regression")
    def publish(i, **kwargs):
        frame = pd.DataFrame({"row_id": ids[2*i:2*i+2], "prediction": [float(2*i), float(2*i+1)]})
        provenance = {"component_revision": "v1", "dataset_revision": "v1", "evaluation_version": 1,
                      **kwargs.pop("extra", {})}
        return artifacts.write_predictions(root, frame, fold=i, **meta, extra=provenance, **kwargs)
    def score(folds=partitions):
        return scoring.score_artifacts(root, suite="toy", evaluation="B1", evaluation_version=1,
                                       revisions={"toy": "v1"}, dataset_revisions={"example": "v1"},
                                       labels=lambda _: labels, test_folds=lambda _: folds)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(publish, range(4)))
    with pytest.raises(ValueError, match="every prescribed outer fold"):
        score()
    path = publish(4)
    publish(4, exist_ok=True)
    with pytest.raises(FileExistsError):
        publish(4, exist_ok=True, extra={"split": "different"})
    folded = dict(partitions)
    folded[0], folded[1] = folded[1], folded[0]
    with pytest.raises(ValueError, match="prespecified"):
        score(folded)
    row, = score()
    problems = scoring.recompute(row, root, labels=lambda _: labels, test_folds=lambda _: partitions)
    assert not problems
    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(lambda _: store.write_record(row, records)[1], range(2))) == ["unchanged", "written"]
    cfg = row.configurations[0]
    bad = replace(row, configurations=(replace(cfg, metrics={**cfg.metrics, "r2": 0.1}),))
    assert scoring.recompute(bad, root, labels=lambda _: labels, test_folds=lambda _: partitions)
    path.write_bytes(b"damaged fixture")
    assert scoring.recompute(row, root, labels=lambda _: labels, test_folds=lambda _: partitions)


def test_extra_artifact_columns_are_refused():
    frame = pd.DataFrame({"row_id": ["1"], "prediction": [1.], "actual_target": [1.]})
    with pytest.raises(ValueError, match="only the declared outputs"):
        artifacts.validate_frame(frame, "regression", [])

def test_incomplete_submission_does_not_rank_ahead_of_complete_panel():
    from decisionlift import suites

    cfg = dict(suites.load("decisionlift-v1").headline)
    cfg.update(expected_datasets=["one", "two"], strong_predictors={
        "rule": "top_k_structured_mean", "structured_arm": cfg["baseline_arm"], "candidates": ["p"], "k": 1})
    rows = []
    for d in cfg["expected_datasets"]:
        for component, kind, arm, value in [("p", "predictor", cfg["baseline_arm"], .7),
                                           ("complete", "decision", cfg["decision_arm"], .72),
                                           ("partial", "decision", cfg["decision_arm"], .9)]:
            if d == "two" and component == "partial":
                continue
            rows.append(("B1", kind, component, d, arm, "p", None, value))
    scores = pd.DataFrame(rows, columns=headline.SCORE_COLUMNS)
    table, _ = headline.leaderboard(scores, cfg)
    board = table.set_index("component")
    assert board.loc["complete", "coverage_status"] == "complete"
    assert np.isfinite(board.loc["complete", "utility"])
    assert np.isnan(board.loc["partial", "utility"])
    assert np.isfinite(board.loc["partial", "observed_utility"])


def test_installed_evidence_mirror_is_verified_and_cannot_mask_changed_original(tmp_path, monkeypatch):
    from decisionlift import cli
    from decisionlift.core.utils import paths

    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(paths, "on_vsc", lambda: False)
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    original = tmp_path / "pilot.json"
    original.write_bytes(b"bounded hosted pilot")
    checksum = artifacts.sha256_file(original)
    record = SimpleNamespace(provenance=SimpleNamespace(artifact_checksums={"pilot.json": checksum}))
    original.rename(mirror / checksum)

    def verify():
        return cli._checksum_problems(record, {}, required=True, evidence=mirror)

    assert verify() == ([], 1)
    original.write_bytes(b"changed")
    assert "checksum differs" in verify()[0][0]
    original.unlink()
    (mirror / checksum).write_bytes(b"damaged mirror")
    assert "checksum differs" in verify()[0][0]


def test_frozen_native_checkout_uses_campaign_data_for_compact_receipts(tmp_path, monkeypatch):
    from decisionlift import cli
    from decisionlift.core.utils import paths

    release = tmp_path / "source" / ("a" * 40)
    data = tmp_path / "data" / "DecisionLift" / "output"
    durable = tmp_path / "project" / "DecisionLift"
    monkeypatch.setattr(paths, "on_vsc", lambda: True)
    monkeypatch.setattr(paths, "REPO_ROOT", release)
    monkeypatch.setattr(paths, "outputs_dir", lambda: data)
    monkeypatch.setattr(paths, "durable_project_override", lambda: durable)
    name = "output/general/0/manifests/accepted.json"
    files = [root / name for root in (data.parent, durable, release)]
    for path in files:
        path.parent.mkdir(parents=True)
    receipt, bulk, stale = files
    receipt.write_bytes(b"accepted evidence")
    bulk.write_bytes(receipt.read_bytes())
    stale.write_bytes(b"old execution copy")
    record = SimpleNamespace(provenance=SimpleNamespace(artifact_checksums={name: artifacts.sha256_file(receipt)}))
    assert cli._checksum_problems(record, {}, required=True) == ([], 1)
    receipt.write_bytes(b"changed")
    assert "checksum differs" in cli._checksum_problems(record, {}, required=True)[0][0]
    receipt.unlink()
    assert cli._checksum_problems(record, {}, required=True) == ([], 1)
    bulk.unlink()
    assert "unavailable" in cli._checksum_problems(record, {}, required=True)[0][0]


def test_response_export_checks_source_atomically_and_preserves_existing_artifacts(tmp_path):
    source, output = tmp_path / "store.sqlite3", tmp_path / "public"
    block = pd.DataFrame({"row_id": ["r0"], "p": [0.2]}).to_parquet(index=False)
    links = pd.DataFrame({"row_id": ["r0"], "request_key": ["key"]}).to_parquet(index=False)
    artifact = "c" * 64
    identity = {"artifact_id": artifact, "identity": {"provider": "p", "dataset_id": "d", "representation": "joint"},
                "sha256": {name: artifacts.sha256_bytes(data) for name, data in
                           (("features.parquet", block), ("requests.parquet", links))}}
    with sqlite3.connect(source) as db:
        db.execute("CREATE TABLE feature_artifacts (artifact_id TEXT, manifest_json TEXT, "
                   "features_parquet BLOB, requests_parquet BLOB)")
        db.execute("INSERT INTO feature_artifacts VALUES (?, ?, ?, ?)", (artifact, json.dumps(identity), block, links))

    with ThreadPoolExecutor(2) as pool:
        a, b = list(pool.map(lambda _: artifacts.export_responses(source, output), range(2)))
    assert a == b
    folder = output / "p" / "d" / ("joint__" + artifact[:16])
    assert artifacts.verify_manifest(folder) == []
    with sqlite3.connect(source) as db:
        db.execute("UPDATE feature_artifacts SET features_parquet=?", (links,))
    with pytest.raises(ValueError, match="Source checksum"):
        artifacts.export_responses(source, output)
    assert (folder / "features.parquet").read_bytes() == block
    with sqlite3.connect(source) as db:
        db.execute("UPDATE feature_artifacts SET features_parquet=?", (block,))
    (folder / "features.parquet").write_bytes(b"damaged destination")
    with pytest.raises(FileExistsError, match="incomplete response"):
        artifacts.export_responses(source, output)
    assert (folder / "features.parquet").read_bytes() == b"damaged destination"

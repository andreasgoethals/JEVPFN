import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest

from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import digest
from decisionlift.evaluations.common import predictions as store
from decisionlift.evaluations.common.metrics import regression_metrics
from decisionlift.evaluations.common.records import (
    PhaseTimer,
    complete_fold,
    completed_fold,
    save_evaluation,
)


def save(index):
    recipe = {"dataset_id": "fixture", "task_type": "regression", "outer_fold": index}
    values = pd.DataFrame(
        {"row_id": ["csv:1", "csv:4"], "y_true": [1.0, 2.0], "prediction": [1.1, 2.1]}
    )
    ref = save_evaluation(
        run_id=f"fold-{index}",
        predictions=values,
        timer=PhaseTimer(),
        scores=regression_metrics(values.y_true, values.prediction),
        metadata={
            "dataset_id": "fixture",
            "data_identity": "data",
            "model_id": "fixture",
            "feature_set": "non_text",
            "outer_fold": index,
            "split_id": "fixed",
            "n_train": 8,
            "n_validation": 0,
            "checkpoint_id": "fixed",
            "target_scale": "original",
            "fold_recipe_id": digest(recipe),
            "prediction_role": "outer_test",
        },
    )
    complete_fold(recipe, [ref], "B1")
    return recipe, ref, values


def test_concurrent_folds_one_database_roundtrip_and_corruption(isolated_output):
    with ThreadPoolExecutor(max_workers=3) as pool:
        saved = list(pool.map(save, range(8)))
    root = paths.results_dir(phase="B1")
    assert len(list(root.rglob("*.sqlite3"))) == 1
    assert not list(root.rglob("*.parquet")) and not list(root.rglob("record.json"))
    assert len(list(paths.manifests_dir("B1").rglob("*.json"))) == 1
    for recipe, ref, values in saved:
        assert completed_fold(recipe, "B1") == [ref]
        pd.testing.assert_frame_equal(store.read_predictions(ref), values)
    recipe, ref, _ = saved[0]
    with store.connect(ref.database) as db:
        db.execute("UPDATE records SET predictions=? WHERE id=?", (b"corrupt", ref.key))
    with pytest.raises(ValueError, match="Corrupt"):
        completed_fold(recipe, "B1")


def test_merge_is_idempotent_portable_and_atomic_on_conflict(isolated_output, tmp_path):
    recipe, ref, _ = save(0)
    destination = tmp_path / "fixture.sqlite3"
    assert store.merge(ref.database, destination) == "merged"
    assert store.merge(ref.database, destination) == "merged"
    before = destination.read_bytes()
    with store.connect(ref.database) as db:
        row = json.loads(ref.read_text())
        row["metadata"]["n_train"] = 9
        db.execute("UPDATE records SET body=? WHERE id=?", (json.dumps(row), ref.key))
    with pytest.raises(ValueError, match="Conflicting"):
        store.merge(ref.database, destination)
    assert destination.read_bytes() == before


def test_transfer_import_merges_evaluation_records(isolated_output, tmp_path, monkeypatch):
    from decisionlift.platform.vsc.transfer import export_bundle, import_bundle

    recipe, _, values = save(0)
    first = export_bundle()
    save(1)
    second = export_bundle()
    monkeypatch.delenv("VSC_DATA")
    monkeypatch.delenv("DECISIONLIFT_STAGING_ROOT")
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path / "local")
    import_bundle(first)
    import_bundle(second)
    import_bundle(second)
    refs = completed_fold(recipe, "B1")
    pd.testing.assert_frame_equal(store.read_predictions(refs[0]), values)
    assert len(list(store.recipes("B1"))) == 2
    assert len(list(paths.results_dir("evaluation", phase="B1").glob("*.sqlite3"))) == 1


def test_completion_accepts_equivalent_path_alias_but_not_another_store(
    isolated_output, monkeypatch, tmp_path
):
    original = store.database("fixture", "B1")
    detour = original.parent / "detour"
    detour.mkdir(parents=True)
    monkeypatch.setattr(store, "database", lambda *a: detour / ".." / original.name)
    recipe, ref, values = save(3)
    pd.testing.assert_frame_equal(
        store.read_predictions(store.completed(recipe, "B1")[0]), values
    )
    with pytest.raises(ValueError, match="own dataset"):
        store.complete(recipe, [store.RecordRef(tmp_path / original.name, ref.key)], "B1")


def test_merge_refuses_a_conflict_committed_after_its_initial_scan(isolated_output, tmp_path, monkeypatch):
    from contextlib import contextmanager

    _, ref, _ = save(0)
    destination = tmp_path / "fixture.sqlite3"
    original_connect = store.connect
    with store.readonly(ref.database) as source:
        key, body, payload = source.execute("SELECT id,body,predictions FROM records").fetchone()
    concurrent = json.loads(body)
    concurrent["metadata"]["n_train"] = 937
    concurrent = json.dumps(concurrent)

    class InterleavedWriter:
        def __init__(self, connection):
            self.connection = connection

        def execute(self, query, parameters=()):
            if query == "BEGIN IMMEDIATE":
                with original_connect(destination) as other:
                    other.execute("INSERT INTO records VALUES (?,?,?)", (key, concurrent, payload))
            return self.connection.execute(query, parameters)

    @contextmanager
    def connect(path):
        with original_connect(path) as db:
            yield InterleavedWriter(db)

    monkeypatch.setattr(store, "connect", connect)
    with pytest.raises(ValueError, match="Conflicting immutable"):
        store.merge(ref.database, destination)
    with store.readonly(destination) as db:
        assert db.execute("SELECT body FROM records").fetchone() == (concurrent,)
        assert db.execute("SELECT COUNT(*) FROM folds").fetchone() == (0,)

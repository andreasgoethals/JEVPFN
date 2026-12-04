"""Numerical and provenance checks; synthetic values never enter project feature stores."""

import copy
import sqlite3

import numpy as np
import pandas as pd
import pytest

from decisionlift.core.utils import paths
from decisionlift.core.utils.config import load_config
from decisionlift.core.utils.serialization import canonical_json, digest
from decisionlift.evaluations.common.decision_comparison import (
    Comparison,
    GroupFeatures,
    analyze_group,
    compare_saved_features,
    dataset_balanced,
    js_divergence,
    normalize_group,
    payload_hashes,
    save_comparison,
)
from decisionlift.features.questions.requests import IntendedRequest
from decisionlift.features.stores.cache import ResponseCache
from decisionlift.features.stores.features import FeatureBlock, save_block


def options(providers=("jev", "liquid", "strands")):
    result = copy.deepcopy(load_config("A1")["comparison"])
    result["providers"] = list(providers)
    result["scatter_rows_per_group"] = 4
    return result


def group(provider, p, *, task="binary_classification", hashes=None):
    p = np.asarray(p, dtype=float)
    if p.ndim == 1:
        p = np.column_stack([1 - p, p])
    labels = () if task == "regression" else tuple(range(p.shape[1]))
    hashes = hashes or [f"input{i}" for i in range(len(p))]
    return GroupFeatures(
        provider,
        np.array([f"csv:{i}" for i in range(len(p))]),
        p,
        np.array(hashes, dtype=object),
        labels,
        task,
        "same-recipe",
    )


CONTEXT = {
    "dataset_id": "fixture",
    "dataset": "Fixture",
    "representation": "joint",
    "group": "all_text",
    "text_column": "All text",
}


def test_agreement_counts_and_duplicate_weighting_are_exact():
    hashes = ["repeat", "repeat", "repeat", "other"]
    a, b = (
        group("jev", [0.9, 0.9, 0.9, 0.9], hashes=hashes),
        group("liquid", [0.9, 0.9, 0.9, 0.1], hashes=hashes),
    )
    result = Comparison()
    analyze_group([a, b], CONTEXT, options(("jev", "liquid")), result)
    pairs = result.table("pairs").set_index("weighting")
    assert pairs.loc["rows", "agree_count"] == 3
    assert pairs.loc["rows", "agreement"] == 0.75
    assert pairs.loc["unique_inputs", "agree_count"] == 1
    assert pairs.loc["unique_inputs", "agreement"] == 0.5
    assert pairs.loc["unique_inputs", "total_variation"] == pytest.approx(0.4)
    # With two models both are equally far from one another; do not invent a winner.
    assert result.table("consensus").farthest_share.eq(0.5).all()


def test_regression_uses_probability_expectation_and_direction_not_class_argmax():
    a = np.eye(9)[[4, 6, 1]]
    b = np.eye(9)[[4, 7, 1]]
    c = np.eye(9)[[5, 6, 3]]
    result = Comparison()
    analyze_group(
        [group(n, p, task="regression") for n, p in zip(options()["providers"], [a, b, c])],
        CONTEXT,
        options(),
        result,
    )
    pairs = result.table("pairs")
    pair = pairs[
        (pairs.model_a == "jev") & (pairs.model_b == "liquid") & (pairs.weighting == "rows")
    ].iloc[0]
    assert pair.agreement == 1  # same signs, but unequal direction magnitudes
    assert pair.scalar_mae == pytest.approx(1 / 3)
    assert pair.within_tolerance_count == 2
    votes = result.table("votes")
    assert votes[votes.weighting.eq("rows")]["count"].sum() == 3
    assert np.isfinite(result.table("consensus").distance_to_others).all()


def test_multiclass_vectors_and_ties_and_js():
    assert js_divergence(np.array([[1.0, 0]]), np.array([[0.0, 1]]))[0] == 1
    p = np.array([[0.5, 0.5, 0], [0.1, 0.2, 0.7]])
    result = Comparison()
    analyze_group(
        [group(n, p, task="multiclass_classification") for n in options()["providers"]],
        CONTEXT,
        options(),
        result,
    )
    assert result.table("pairs").agreement.eq(1).all()
    assert result.table("pairs").js_divergence.eq(0).all()
    assert result.table("consensus").tied_top_probability_count.eq(1).all()
    assert result.table("consensus").farthest_share.eq(1 / 3).all()


def test_row_order_is_aligned_but_input_mismatch_and_missing_policy_fail():
    a, b = group("jev", [0.1, 0.9]), group("liquid", [0.1, 0.9])
    b.row_ids = b.row_ids[::-1]
    b.probabilities = b.probabilities[::-1]
    b.input_hashes = b.input_hashes[::-1]
    result = Comparison()
    analyze_group([a, b], CONTEXT, options(), result)
    assert result.table("pairs").agreement.eq(1).all()
    assert result.table("consensus").empty  # configured third model missing
    b.input_hashes[0] = "truncated-for-only-this-provider"
    with pytest.raises(ValueError, match="different text/question"):
        analyze_group([a, b], CONTEXT, options(), Comparison())
    b.probabilities[:] = np.nan
    with pytest.raises(ValueError, match="missing"):
        analyze_group([a, b], CONTEXT, options(), Comparison())


def test_consensus_excludes_self_and_equal_dataset_weighting():
    result = Comparison()
    analyze_group(
        [group("jev", [0.5]), group("liquid", [0.5]), group("strands", [1.0])],
        CONTEXT,
        options(),
        result,
    )
    rows = result.table("consensus").query("weighting == 'rows'").set_index("provider")
    assert rows.loc["strands", "distance_to_others"] == 0.5
    assert rows.loc["jev", "distance_to_others"] == 0.25
    assert rows.loc["strands", "farthest_share"] == 1
    table = pd.DataFrame(
        {"dataset_id": ["big", "big", "small"], "provider": ["jev"] * 3, "score": [0, 1, 1]}
    )
    assert dataset_balanced(table, ["provider"], ["score"]).iloc[0].score == 0.75


def block_fixture():
    identity = {
        "dataset_id": "fixture",
        "data_identity": "frozen",
        "task_schema_sha256": "schema",
        "question": {"positive_class": 1},
        "provider": "jev",
        "model": "fixture-model",
        "version": "1",
        "representation": "joint",
    }
    column = "jev__joint__text_only__all_text__p_positive"
    values = pd.DataFrame({"row_id": ["csv:0", "csv:1", "csv:2"], column: [0.7, 0.7, np.nan]})
    refs = pd.DataFrame(
        {
            "row_id": values.row_id,
            "group": ["all_text"] * 3,
            "request_key": ["key", "key", None],
            "status": ["verified_response"] * 2 + ["missing_text"],
        }
    )
    return FeatureBlock(
        values,
        refs,
        {
            "identity": identity,
            "class_labels": [0, 1],
            "text_columns": ["text"],
            "feature_columns": [column],
            "artifact_id": digest(identity),
        },
    )


def test_normalization_validates_probabilities_and_reuse():
    block = block_fixture()
    normalized = normalize_group(block, "all_text", {"key": "same"})
    assert normalized.probabilities[0].tolist() == pytest.approx([0.3, 0.7])
    assert np.isnan(normalized.probabilities[2]).all()
    block.values.iloc[1, 1] = 0.9
    with pytest.raises(ValueError, match="inconsistent"):
        normalize_group(block, "all_text", {"key": "same"})
    block.values.iloc[1, 1] = 1.1
    with pytest.raises(ValueError, match="Invalid"):
        normalize_group(block, "all_text", {"key": "same"})


def test_mammoth_rounded_features_keep_decoder_score_and_use_unit_mass_for_distances():
    block = block_fixture()
    values = np.array([0.111112] * 4 + [0.111111] * 5)
    columns = [f"mammoth__joint__text_only__all_text__p_{i}" for i in range(9)]
    score = "mammoth__joint__text_only__all_text__expected_direction"
    block.manifest.update(
        class_labels=[],
        feature_columns=[*columns, score],
        regression_index_to_direction={str(i): i - 4 for i in range(9)},
    )
    block.manifest["identity"]["provider"] = "mammoth"
    for column, value in zip(columns, values):
        block.values[column] = [value, value, np.nan]
    block.values[score] = [values @ np.arange(9) - 4] * 2 + [np.nan]
    normalized = normalize_group(block, "all_text", {"key": "same"})
    np.testing.assert_allclose(normalized.probabilities[:2], [values / values.sum()] * 2)
    np.testing.assert_array_equal(block.values.loc[0, columns].to_numpy(float), values)

    block.manifest["identity"]["provider"] = "unknown"
    with pytest.raises(ValueError, match="Invalid"):
        normalize_group(block, "all_text", {"key": "same"})

    block.manifest["identity"]["provider"] = "mammoth"
    block.values.loc[:1, columns[0]] += 0.000002
    with pytest.raises(ValueError, match="Invalid"):
        normalize_group(block, "all_text", {"key": "same"})


def test_semantic_hashes_come_from_verified_raw_requests(tmp_path):
    path = tmp_path / "fixture.sqlite3"
    block = block_fixture()
    request = IntendedRequest(
        canonical_json({"state": {"text": {"text": "hi"}}}),
        canonical_json({"provider": "jev", "model": "fixture-model", "version": "1"}),
        canonical_json({"dataset_id": "fixture"}),
    )
    cache = ResponseCache(path, "fixture")
    cache.put(request, {"synthetic_test_only": True}, kind="verified_response")
    block.requests.request_key = block.requests.request_key.replace("key", request.cache_key)
    assert payload_hashes(path, block) == {
        request.cache_key: digest({"state": {"text": {"text": "hi"}}})
    }
    block.manifest["identity"]["version"] = "wrong"
    with pytest.raises(ValueError, match="settings"):
        payload_hashes(path, block)


def test_empty_real_cache_is_read_only_and_report_has_no_fake_results(tmp_path, monkeypatch):
    from decisionlift.features.stores import portable_features

    cfg = load_config("A1")
    monkeypatch.setattr(
        paths, "dataset_cache_path", lambda dataset: tmp_path / "protected" / f"{dataset}.sqlite3"
    )
    monkeypatch.setattr(
        portable_features, "portable_path",
        lambda dataset: tmp_path / "portable" / f"{dataset}.sqlite3",
    )
    result = compare_saved_features(cfg, progress=None)
    assert len(result.table("inventory")) == 18 * len(cfg["comparison"]["providers"]) * 2
    assert result.table("inventory").status.eq("not_created").all()
    assert result.table("pairs").empty
    assert not (tmp_path / "protected").exists()
    monkeypatch.setattr(paths, "notebook_artifacts", lambda name, **kw: tmp_path / "results")
    folder = save_comparison(result, cfg, "test")
    assert (folder / "manifest.json").is_file()


def test_real_sqlite_contract_and_ambiguous_versions(isolated_output, monkeypatch):
    import decisionlift.evaluations.common.decision_comparison as comparison

    cfg = load_config("A1")
    cfg["dataset_selection"]["exclude"] = []
    cfg["comparison"] = options(("jev", "liquid"))
    cfg["comparison"]["representations"] = ["joint"]
    monkeypatch.setattr(
        comparison, "load_catalog", lambda _: {"datasets": [{"id": "fixture", "name": "Fixture"}]}
    )
    path = paths.dataset_cache_path("fixture")
    cache = ResponseCache(path, "fixture")
    artifact_ids = {}
    for provider, version in [("jev", "1"), ("liquid", "1")]:
        block = block_fixture()
        identity = block.manifest["identity"]
        identity.update(provider=provider, version=version)
        request = IntendedRequest(
            canonical_json({"state": {"text": {"text": "same"}}}),
            canonical_json({"provider": provider, "model": identity["model"], "version": version}),
            canonical_json({"dataset_id": "fixture"}),
        )
        cache.put(request, {"synthetic_test_only": True}, kind="verified_response")
        block.requests.request_key = block.requests.request_key.replace("key", request.cache_key)
        block.manifest.update(
            artifact_id=digest(identity),
            status="complete",
            namespace="verified_response",
            row_count=len(block.values),
            row_ids_sha256=digest(block.values.row_id.tolist()),
            response_store=str(path),
        )
        save_block(block, path)
        artifact_ids[provider] = block.manifest["artifact_id"]
    result = compare_saved_features(cfg, progress=None)
    assert result.table("pairs").agreement.eq(1).all()
    assert result.table("coverage").missing_text_rows.eq(1).all()
    from decisionlift.evaluations.A import comparison_shards as shards

    entry = {"id": "fixture", "name": "Fixture"}
    with monkeypatch.context() as scope:
        from contextlib import nullcontext
        from types import SimpleNamespace
        scope.setattr(shards, "local_reads", lambda inv, _: nullcontext(inv))
        scope.setattr(shards, "inspect_cases", lambda _: None)
        scope.setattr(shards, "direct_scores", lambda **_: (pd.DataFrame(), pd.DataFrame()))
        scope.setenv("SLURM_JOB_ID", "fixture")
        scope.setattr(shards, "tempfile", SimpleNamespace(
            TemporaryDirectory=lambda **_: nullcontext(path.parent)))
        folder = path.parent / "shards"
        cfg["comparison"].setdefault("artifacts", {})
        shards.shard(cfg, entry, folder)
        _, identity = shards.selection(cfg, "fixture")
        tables = shards.read_part(folder / "fixture" / (identity + ".zip"), identity)
        for name in ("pairs", "inventory", "coverage", "row_diagnostics"):
            pd.testing.assert_frame_equal(tables[name].convert_dtypes(), result.table(name).convert_dtypes())
        with pytest.raises(ValueError, match="configuration differs"):
            shards.read_part(folder / "fixture" / (identity + ".zip"), "wrong identity")
    # Workers must retain global eligibility and deterministic table order.
    with monkeypatch.context() as scope:
        scope.setattr(comparison, "load_catalog", lambda _: {"datasets": [
            {"id": "fixture", "name": "Fixture"}, {"id": "empty", "name": "Empty"},
        ]})
        serial = compare_saved_features(cfg, progress=None)
        parallel = compare_saved_features(cfg, progress=None, workers=2)
        for name in ("pairs", "inventory", "coverage", "row_diagnostics"):
            pd.testing.assert_frame_equal(parallel.table(name), serial.table(name))
    # A changed code version is a different artifact; never silently use the newest.
    block.manifest["identity"]["versions"] = {"feature_creation": 2}
    block.manifest["artifact_id"] = digest(block.manifest["identity"])
    with pytest.raises(ValueError, match="Equivalent feature publication"):
        save_block(block, path)
    # Different model versions can legitimately coexist; readers must pin one.
    block.manifest["identity"]["version"] = "2"
    block.manifest["artifact_id"] = digest(block.manifest["identity"])
    save_block(block, path)
    with pytest.raises(ValueError, match="Multiple versions"):
        compare_saved_features(cfg, progress=None)
    cfg["comparison"]["artifacts"] = {"fixture": {"liquid": {"joint": artifact_ids["liquid"]}}}
    assert not compare_saved_features(cfg, progress=None).table("pairs").empty

    # A completed remote feature remains comparable without downloading raw responses.
    from decisionlift.features.stores.merge import ARTIFACT_SQL
    from decisionlift.features.stores.portable_features import portable_path

    portable = portable_path("fixture")
    portable.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(portable) as exported, sqlite3.connect(path) as canonical:
        exported.execute(ARTIFACT_SQL)
        exported.execute("CREATE TABLE payload_hashes (request_key TEXT PRIMARY KEY, payload_sha256 BLOB)")
        row = canonical.execute(
            "SELECT * FROM feature_artifacts WHERE artifact_id=?", (artifact_ids["liquid"],)
        ).fetchone()
        exported.execute("INSERT INTO feature_artifacts VALUES (?,?,?,?)", row)
        exported.execute(
            "INSERT INTO payload_hashes VALUES (?,?)",
            (request.cache_key, bytes.fromhex(digest({"state": {"text": {"text": "same"}}}))),
        )
        canonical.execute("DELETE FROM feature_artifacts WHERE artifact_id=?", (artifact_ids["liquid"],))
    assert compare_saved_features(cfg, progress=None).table("pairs").agreement.eq(1).all()
    with sqlite3.connect(portable) as exported:
        exported.execute("DELETE FROM payload_hashes")
    with pytest.raises(ValueError, match="missing verified request digests"):
        compare_saved_features(cfg, progress=None)


def test_missing_or_stale_context_screen_is_explicit(tmp_path, monkeypatch):
    import json

    from decisionlift.features.questions.context import saved_screen_tables

    monkeypatch.setattr(paths, "manifests_dir", lambda _: tmp_path)
    summary, scenarios, origins = saved_screen_tables()
    assert summary["status"] == "not_screened" and scenarios.empty and origins.empty
    (tmp_path / "context_screen.json").write_text(json.dumps({"datasets": []}), encoding="utf-8")
    summary, scenarios, origins = saved_screen_tables()
    assert summary["status"] == "historical_inputs_changed" and scenarios.empty and origins.empty


def test_exact_ties_are_undecided_not_votes_for_class_order():
    import numpy as np

    from decisionlift.evaluations.common.decision_comparison import TIED, _choices

    binary = np.array([[0.5, 0.5], [0.4, 0.6], [0.6, 0.4]])
    assert _choices(binary, "binary_classification", 0).tolist() == [TIED, 1, 0]
    multi = np.array([[0.4, 0.4, 0.2], [0.2, 0.3, 0.5], [1 / 3, 1 / 3, 1 / 3]])
    assert _choices(multi, "multiclass_classification", 0).tolist() == [TIED, 2, TIED]


def test_a1_merge_requires_all_shards_and_preserves_catalog_row_order(tmp_path, monkeypatch):
    from decisionlift.evaluations.A import comparison_shards as shards

    entries = [{"id": name} for name in ("b", "a")]
    target = tmp_path / "final.zip"
    folder = tmp_path / "parts"
    monkeypatch.setattr(shards, "selection", lambda cfg, name: (None, name))
    monkeypatch.setattr(shards.report, "model_profile", lambda cfg: pd.DataFrame({"n": [2]}))
    monkeypatch.setattr(shards.study_export, "job_origin", lambda: "fixture")
    captured = {}
    def publish(result, cfg, target, *, origin, joint_rows):
        captured["rows"] = pd.read_parquet(target.parent / joint_rows["name"])
        captured["pairs"] = result.table("pairs")
        assert result.table("model_profile").n.tolist() == [2]
    monkeypatch.setattr(shards.report, "write_report", publish)
    for entry in entries:
        name = entry["id"]
        tables = {t: pd.DataFrame() for t in shards.TABLES}
        for t in ("pairs", "row_diagnostics"):
            tables[t] = pd.DataFrame({"dataset_id": [name], "score": [0.7]})
        shards.study_export.write_export(folder / name / (name + ".zip"), tables, schema=shards.SCHEMA,
                                         origin="fixture", identity=name)
        if name == "b":
            with pytest.raises(ValueError, match="Missing current"):
                shards.merge({}, entries, folder, target)
            assert not captured
    shards.merge({}, entries, folder, target)
    assert captured["pairs"].dataset_id.tolist() == captured["rows"].dataset_id.tolist() == ["b", "a"]

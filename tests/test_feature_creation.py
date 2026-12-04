"""Synthetic contract tests only: no paid responses, datasets or models are fetched."""

import copy
import json
from dataclasses import replace

import pandas as pd
import pytest

from decisionlift.core.metadata import LoadedDataset, extract_metadata
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import load_config
from decisionlift.evaluations.common.features import assemble_feature_set
from decisionlift.features.questions.provider import api_preview, response_features
from decisionlift.features.questions.requests import build_requests
from decisionlift.features.stores.cache import ResponseCache
from decisionlift.features.stores.features import (
    _validate_block,
    assemble_features,
    block_identity,
    load_block,
    materialize_cached_block,
    save_block,
)


@pytest.fixture(autouse=True)
def _isolate_feature_outputs(isolated_output):
    """Exercise DATA/PROJECT routing without leaving synthetic artifacts in the project."""


@pytest.fixture
def dataset():
    frame = pd.DataFrame(
        {"text": ["alpha", "beta", "alpha"], "context": [10, 20, 10], "target": [0, 1, 0]}
    )
    official = {"target": "target", "task_type": "cls", "num_classes": 2}
    metadata = extract_metadata(
        frame, official, dataset_id="fixture", dataset_name="Synthetic", text_columns=["text"]
    )
    return LoadedDataset(frame, metadata, official, {"data_identity": "sha256:fixture"}, [])


@pytest.fixture
def cfg():
    result = load_config("feature_creation")
    result["jev"]["representation"] = "per_column"
    return result


def response(request, value=0.25):
    return {
        "model": json.loads(request.settings_json)["model"],
        "answers": {"semantic": {"type": "noul", "noul": value}},
        "usage": {"input_tokens": 10, "output_tokens": 2},
    }


def populate(dataset, cfg, cache):
    for i in range(len(dataset.frame)):
        request = build_requests(dataset.features, dataset.metadata, i, cfg, source=dataset.source)[
            0
        ]
        cache.put(request, response(request, 0.75 if i == 1 else 0.25), kind="verified_response")


def test_binary_mapping_is_label_free(dataset, cfg):
    request = build_requests(dataset.features, dataset.metadata, 0, cfg)[0]
    body = api_preview(request)
    assert body["model"] == "jev-1.14.0"
    assert body["questions"]["semantic"]["type"] == "noul"
    assert body["state"]["text"] == {"text": "alpha"}
    assert set(body["state"]) == {"task", "text"}
    assert response_features(request, response(request)) == {"p_positive": 0.25}


def test_combined_single_text_reuses_one_feature_block(dataset, cfg, tmp_path):
    cache = ResponseCache(tmp_path / "fixture.sqlite3", "fixture")
    populate(dataset, cfg, cache)
    per_column = materialize_cached_block(dataset, cfg, cache)
    joint_cfg = copy.deepcopy(cfg)
    joint_cfg["jev"]["representation"] = "joint"
    joint = materialize_cached_block(dataset, joint_cfg, cache)
    combined = assemble_feature_set(dataset, [per_column, joint], "non_text_plus_both")
    separate = assemble_feature_set(dataset, [per_column], "non_text_plus_per_column")
    pd.testing.assert_frame_equal(combined, separate)
    assert len([c for c in combined if c.startswith("jev__")]) == 1
    joint.values.loc[0, joint.manifest["feature_columns"][0]] = 0.9
    with pytest.raises(ValueError, match="inconsistent"):
        assemble_feature_set(dataset, [per_column, joint], "non_text_plus_both")


@pytest.mark.parametrize("bad", [True, None, -0.01, 1.01, float("nan"), float("inf"), "0.5"])
def test_invalid_probability_fails(dataset, cfg, bad):
    request = build_requests(dataset.features, dataset.metadata, 0, cfg)[0]
    with pytest.raises(ValueError):
        response_features(request, response(request, bad))


def test_response_version_must_match(dataset, cfg):
    request = build_requests(dataset.features, dataset.metadata, 0, cfg)[0]
    supplied = response(request)
    supplied["model"] = "jev-latest"
    with pytest.raises(ValueError, match="model"):
        response_features(request, supplied)
    cfg["jev"]["model"] = "jev-latest"
    with pytest.raises(ValueError, match="pin"):
        api_preview(build_requests(dataset.features, dataset.metadata, 0, cfg)[0])
    cfg["jev"]["version"] = "latest"
    with pytest.raises(ValueError, match="pin"):
        api_preview(build_requests(dataset.features, dataset.metadata, 0, cfg)[0])


def test_complete_multiclass_vector(dataset, cfg):
    # Stable IDs disambiguate numeric 1 from the string "1" without invented descriptions.
    dataset.metadata = replace(
        dataset.metadata, task_type="multiclass_classification", classes=(1, "1", "other")
    )
    request = build_requests(dataset.features, dataset.metadata, 0, cfg)[0]
    assert api_preview(request)["questions"]["semantic"]["criteria"] == {
        "c000": "1",
        "c001": '"1"',
        "c002": '"other"',
    }
    answer = {
        "type": "choice",
        "choice": "c001",
        "probabilities": {"c000": 0.1, "c001": 0.7, "c002": 0.2},
        "confidence": 0.4,
    }
    supplied = {"model": "jev-1.14.0", "answers": {"semantic": answer}}
    assert response_features(request, supplied) == {
        "p_c000": 0.1,
        "p_c001": 0.7,
        "p_c002": 0.2,
        "confidence": 0.4,
    }
    answer["probabilities"].pop("c002")
    with pytest.raises(ValueError, match="complete"):
        response_features(request, supplied)


def test_observed_jev_rounding_is_normalized_without_changing_raw_response(dataset, cfg):
    from decisionlift.features.questions.provider import probability_distribution

    dataset.metadata = replace(
        dataset.metadata, task_type="multiclass_classification", classes=(1, 2, 3, 4)
    )
    request = build_requests(dataset.features, dataset.metadata, 0, cfg)[0]
    values = [0.05, 0.33, 0.34, 0.27]
    supplied = {
        "model": "jev-1.14.0",
        "answers": {
            "semantic": {
                "type": "choice",
                "choice": "c002",
                "confidence": 0.12,
                "probabilities": {f"c{i:03d}": p for i, p in enumerate(values)},
            }
        },
    }
    before = copy.deepcopy(supplied)
    features = response_features(request, supplied)
    assert supplied == before
    assert sum(features[f"p_c{i:03d}"] for i in range(4)) == pytest.approx(1)
    assert features["p_c002"] == pytest.approx(0.3425)
    _, diagnostic = probability_distribution(values, "jev")
    assert diagnostic["normalization_applied"]
    assert diagnostic["maximum_absolute_adjustment"] < 0.005


@pytest.mark.parametrize(
    "values",
    [
        [0, 0, 0.01, 0.04, 0.93, 0.01, 0, 0, 0],  # Actual Mercari response.
        [0.03] * 30,
        [0.34, 0.34, 0.33],
    ],
)
def test_rounding_projection_is_bounded_and_independent_of_answer_order(values):
    from decisionlift.features.questions.provider import probability_distribution

    normalized, _ = probability_distribution(values, "jev")
    reverse, _ = probability_distribution(values[::-1], "jev")
    assert normalized == pytest.approx(reverse[::-1], abs=1e-12)
    assert sum(normalized) == pytest.approx(1)
    assert all(0 <= p <= 1 and abs(p - v) <= 0.005 + 1e-12 for p, v in zip(normalized, values))


@pytest.mark.parametrize(
    "values,provider",
    [
        ([0.05, 0.33, 0.34, 0.27], "intern"),
        ([0.051, 0.33, 0.34, 0.27], "jev"),
        ([0.4, 0.4], "jev"),
        ([0, 0, 0], "jev"),
        ([float("nan"), 1], "jev"),
        ([True, 0], "jev"),
    ],
)
def test_rounding_does_not_repair_malformed_or_other_provider_vectors(values, provider):
    from decisionlift.features.questions.provider import probability_distribution

    with pytest.raises(ValueError):
        probability_distribution(values, provider)


def test_rounded_regression_uses_normalized_distribution(dataset, cfg):
    dataset.metadata = replace(dataset.metadata, task_type="regression", classes=())
    request = build_requests(dataset.features, dataset.metadata, 0, cfg)[0]
    criteria = api_preview(request)["questions"]["semantic"]["criteria"]
    probabilities = dict(zip(map(str, range(9)), [0, 0, 0.33, 0.33, 0.33, 0, 0, 0, 0]))
    supplied = {
        "model": "jev-1.14.0",
        "answers": {
            "semantic": {
                "type": "score",
                "score": 3.0,
                "legend": dict(zip(probabilities, criteria)),
                "probabilities": probabilities,
                "confidence": 0.1,
            }
        },
    }
    # Nearest sum-one vector adds 0.01/9 to every entry: weighted index 3.01.
    assert response_features(request, supplied)["expected_direction"] == pytest.approx(-0.99)


def test_regression_preserves_nine_probabilities_and_maps_index(dataset, cfg):
    dataset.metadata = replace(dataset.metadata, task_type="regression", classes=())
    request = build_requests(dataset.features, dataset.metadata, 0, cfg)[0]
    criteria = api_preview(request)["questions"]["semantic"]["criteria"]
    assert len(criteria) == 9
    assert "No directional evidence" in criteria[4]
    assert "indirect hint" in criteria[3] and "qualifications" in criteria[2]
    assert "concrete" in criteria[1] and "explicit" in criteria[0]
    assert "target units" in api_preview(request)["questions"]["semantic"]["instructions"]
    probabilities = {str(i): 0.0 for i in range(9)}
    probabilities.update({"2": 0.25, "6": 0.75})
    answer = {
        "type": "score",
        "score": 5.0,
        "legend": dict(zip(probabilities, criteria)),
        "probabilities": probabilities,
        "confidence": 0.5,
    }
    supplied = {"model": "jev-1.14.0", "answers": {"semantic": answer}}
    result = response_features(request, supplied)
    assert result["expected_direction"] == 1.0
    assert sum(value for key, value in result.items() if key.startswith("p_")) == 1
    assert len(result) == 11
    answer["score"] = 4
    with pytest.raises(ValueError, match="inconsistent"):
        response_features(request, supplied)


def test_features_require_verified_complete_cache(dataset, cfg, tmp_path):
    cache = ResponseCache(tmp_path / "responses.sqlite3")
    for i in range(len(dataset.frame)):
        request = build_requests(dataset.features, dataset.metadata, i, cfg)[0]
        cache.put(request, response(request), kind="mock")
    with pytest.raises(ValueError, match="Missing verified"):
        materialize_cached_block(dataset, cfg, cache)
    populate(dataset, cfg, cache)
    reopened = ResponseCache(cache.path)
    block = materialize_cached_block(dataset, cfg, reopened)
    assert block.values.columns.tolist() == [
        "row_id",
        "jev__per_column__text_only__text_000__p_positive",
    ]
    assert block.requests.request_key.nunique() == 2
    assert block.values.row_id.tolist() == ["csv:0", "csv:1", "csv:2"]


def test_dataset_sqlite_roundtrip_idempotence_and_corruption(dataset, cfg, tmp_path):
    cache = ResponseCache(tmp_path / "responses.sqlite3")
    populate(dataset, cfg, cache)
    block = materialize_cached_block(dataset, cfg, cache)
    folder = save_block(block)
    assert folder == paths.dataset_cache_path("fixture")
    assert folder.is_relative_to(tmp_path / "staging")
    index = (
        paths.manifests_dir("feature_creation")
        / "features"
        / f"{block.manifest['artifact_id']}.json"
    )
    assert json.loads(index.read_text())["artifact_path"] == str(folder)
    events = paths.logs_dir("feature_creation") / "builds" / f"{block.manifest['artifact_id']}.log"
    assert {json.loads(line)["event"] for line in events.read_text().splitlines()} >= {
        "materialization_started",
        "materialization_complete",
        "artifact_saved",
    }
    assert not list((tmp_path / "vsc_data").rglob("*.parquet"))
    with pytest.raises(ValueError, match="project storage"):
        save_block(block, paths.outputs_dir() / "wrong_tier")
    pd.testing.assert_frame_equal(load_block(folder).values, block.values)
    assert save_block(block, folder) == folder
    changed = copy.deepcopy(block)
    changed.values.iloc[0, 1] = 0.99
    with pytest.raises(ValueError, match="overwrite"):
        save_block(changed, folder)
    import sqlite3

    with sqlite3.connect(folder) as db:
        assert db.execute("SELECT COUNT(*) FROM responses").fetchone()[0] == 2
        assert db.execute("SELECT COUNT(*) FROM origins").fetchone()[0] >= 3
        db.execute("UPDATE feature_artifacts SET features_parquet=?", (b"corrupt",))
    with pytest.raises(ValueError, match="checksum"):
        load_block(folder)


def test_join_uses_row_ids_and_rejects_wrong_artifacts(dataset, cfg, tmp_path):
    cache = ResponseCache(tmp_path / "responses.sqlite3")
    populate(dataset, cfg, cache)
    block = materialize_cached_block(dataset, cfg, cache)
    block.values = block.values.iloc[[1, 2, 0]]
    result = assemble_features(dataset, [block])
    assert result.iloc[:, -1].tolist() == [0.25, 0.75, 0.25]
    assert result.context.tolist() == [10, 20, 10]
    assert "target" not in result and "text" not in result
    with pytest.raises(ValueError, match="Duplicate"):
        assemble_features(dataset, [block, block])
    block.values = block.values.iloc[:2]
    with pytest.raises(ValueError, match="row IDs"):
        assemble_features(dataset, [block])
    block.manifest["identity"]["data_identity"] = "different-version"
    with pytest.raises(ValueError, match="different dataset"):
        assemble_features(dataset, [block])


@pytest.mark.parametrize("damage", ["missing_group", "unexpected_group", "no_features"])
def test_complete_artifact_requires_every_expected_text_group(dataset, cfg, tmp_path, damage):
    dataset.frame["text2"] = ["gamma", "delta", "gamma"]
    dataset.metadata = replace(dataset.metadata, text_columns=("text", "text2"))
    cache = ResponseCache(tmp_path / "responses.sqlite3")
    for i in range(len(dataset.frame)):
        for request in build_requests(
            dataset.features, dataset.metadata, i, cfg, source=dataset.source
        ):
            cache.put(request, response(request), kind="verified_response")
    block = materialize_cached_block(dataset, cfg, cache)
    _validate_block(block.values, block.requests, block.manifest)
    if damage == "missing_group":
        block.requests = block.requests.loc[block.requests.group.eq("text_000")].copy()
    elif damage == "unexpected_group":
        block.requests.loc[block.requests.group.eq("text_001"), "group"] = "unexpected"
    else:
        columns = [c for c in block.values.columns if "__text_001__" in c]
        block.values = block.values.drop(columns=columns)
        block.manifest["feature_columns"] = list(block.values.columns.drop("row_id"))
    with pytest.raises(ValueError, match="[Tt]ext-group"):
        _validate_block(block.values, block.requests, block.manifest)


def test_feature_identity_excludes_experiments_and_pricing(dataset, cfg):
    before = block_identity(dataset.metadata, "fixture", cfg)
    cfg["experiment"] = 3
    cfg["cost"]["input_price_per_million"] = 200
    assert block_identity(dataset.metadata, "fixture", cfg) == before
    cfg["jev"]["version"] = "future-version"
    assert block_identity(dataset.metadata, "fixture", cfg) != before


def test_missing_text_features_are_nan_and_traceable(dataset, cfg, tmp_path):
    dataset.frame.loc[0, "text"] = " \t "
    dataset.frame.loc[2, "text"] = None
    cache = ResponseCache(tmp_path / "responses.sqlite3")
    request = build_requests(dataset.features, dataset.metadata, 1, cfg)[0]
    cache.put(request, response(request), kind="verified_response")
    block = materialize_cached_block(dataset, cfg, cache)
    assert block.values.iloc[[0, 2], 1:].isna().all().all()
    assert block.values.iloc[1, 1] == 0.25
    assert block.requests.status.tolist() == ["missing_text", "verified_response", "missing_text"]
    assert block.requests.loc[[0, 2], "request_key"].isna().all()
    restored = load_block(save_block(block))
    assert assemble_features(dataset, [restored]).iloc[[0, 2], -1].isna().all()


def test_dataset_cache_binding_and_multiple_artifacts(dataset, cfg, tmp_path):
    from dataclasses import replace

    cache = ResponseCache.for_dataset("fixture")
    populate(dataset, cfg, cache)
    per = materialize_cached_block(dataset, cfg, cache)
    path = save_block(per)
    joint_cfg = copy.deepcopy(cfg)
    joint_cfg["jev"]["representation"] = "joint"
    joint = materialize_cached_block(dataset, joint_cfg, cache)
    assert save_block(joint) == path
    with pytest.raises(ValueError, match="explicit artifact_id"):
        load_block(path)
    pd.testing.assert_frame_equal(load_block(path, per.manifest["artifact_id"]).values, per.values)
    pd.testing.assert_frame_equal(
        load_block(path, joint.manifest["artifact_id"]).values, joint.values
    )
    with pytest.raises(ValueError, match="different dataset"):
        ResponseCache(path, dataset_id="another")
    other = replace(dataset.metadata, dataset_id="another")
    request = build_requests(dataset.features, other, 0, cfg)[0]
    with pytest.raises(ValueError, match="different dataset"):
        cache.put(request, response(request), kind="verified_response")

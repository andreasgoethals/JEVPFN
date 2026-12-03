"""A1/response_bias: metric directions on synthetic data, identity preservation, real-export smoke."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.A import comparison_report
from src.A import response_bias as rb
from src.utils import paths
from src.utils.serialization import digest

# ------------------------------------------------------------------ compact-export metrics


def _shape(rows):
    base = {"task": "regression", "weighting": "unique_inputs"}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_regression_lean_sign_and_equal_group_weight():
    shape = _shape([
        {"dataset_id": "R", "provider": "up", "representation": "joint", "group": "all_text",
         "expected_level_mean": 1.0, "expected_level_median": 1.0},
        {"dataset_id": "R", "provider": "down", "representation": "per_column", "group": "text_000",
         "expected_level_mean": -2.0, "expected_level_median": -2.0},
        {"dataset_id": "R", "provider": "down", "representation": "per_column", "group": "text_001",
         "expected_level_mean": 0.0, "expected_level_median": 0.0},
        {"dataset_id": "R", "provider": "down", "representation": "per_column", "group": "text_001",
         "expected_level_mean": 99.0, "expected_level_median": 99.0, "weighting": "rows"},
    ])
    lean = rb.regression_lean(shape).set_index(["provider", "representation"]).lean
    assert lean["up", "joint"] == pytest.approx(1.0)
    assert lean["down", "per_column"] == pytest.approx(-1.0)


def test_regression_lean_histogram_shares():
    edges = np.linspace(-4, 4, 17)
    fraction = np.zeros(16)
    fraction[[0, 7, 8, 9]] = [0.1, 0.2, 0.3, 0.4]  # [-4,-3.5), [-0.5,0), [0,0.5), [0.5,1)
    hist = pd.DataFrame({"dataset_id": "R", "task": "regression", "provider": "m", "representation": "joint",
                         "group": "all_text", "weighting": "unique_inputs", "lower": edges[:-1],
                         "upper": edges[1:], "fraction": fraction})
    shape = _shape([{"dataset_id": "R", "provider": "m", "representation": "joint", "group": "all_text",
                     "expected_level_mean": 0.1, "expected_level_median": 0.0}])
    row = rb.regression_lean(shape, hist).iloc[0]
    assert row.share_clearly_above == pytest.approx(0.4)  # only levels >= +0.5
    assert row.share_clearly_below == pytest.approx(0.1)  # levels < -0.5; [-0.5, 0.5) is neutral
    assert row.share_balance == pytest.approx(0.3)


def test_binary_lean_uses_main_scalar_mean():
    frame = pd.DataFrame([
        {"dataset_id": "B", "task": "binary_classification", "provider": "m", "representation": "joint",
         "weighting": "unique_inputs", "variable": "main_scalar", "mean": 0.2},
        {"dataset_id": "B", "task": "binary_classification", "provider": "m", "representation": "joint",
         "weighting": "unique_inputs", "variable": "max_probability", "mean": 0.9},
    ])
    assert rb.binary_lean(frame).lean.iloc[0] == pytest.approx(-0.3)


def _reversal_signed(base, bias):
    """Signed change per original class when options are reversed, under additive position bias."""
    base, bias = np.asarray(base, float), np.asarray(bias, float)
    original = base + bias
    reversed_ = base + bias[::-1]  # class i now sits at position K-1-i
    return reversed_ - original


@pytest.mark.parametrize("bias", [[0.06, 0.01, 0.0, -0.03], [-0.04, 0.0, 0.02, 0.0, 0.05]])
def test_position_contrasts_recover_additive_position_effect(bias):
    k = len(bias)
    signed = _reversal_signed(np.full(k, 1 / k), bias)
    expected = np.asarray(bias) - np.asarray(bias)[::-1]
    assert np.allclose(rb.position_contrasts(signed), expected)


def test_first_listed_advantage_sign():
    primacy = _reversal_signed([0.4, 0.3, 0.2, 0.1], [0.05, 0.0, 0.0, 0.0])
    recency = _reversal_signed([0.4, 0.3, 0.2, 0.1], [0.0, 0.0, 0.0, 0.05])
    effects = pd.DataFrame([
        {"dataset": "M", "provider": "first", "variant": "option_order", "mean_signed": primacy,
         "matched_requests": 10},
        {"dataset": "M", "provider": "last", "variant": "option_order", "mean_signed": recency,
         "matched_requests": 10},
        {"dataset": "M", "provider": "first", "variant": "paraphrase_1", "mean_signed": recency,
         "matched_requests": 10},
    ])
    table = rb.first_listed_advantage(effects).set_index("provider")
    assert table.loc["first", "first_listed_advantage"] == pytest.approx(0.05)
    assert table.loc["last", "first_listed_advantage"] == pytest.approx(-0.05)
    assert table.loc["first", "position_slope"] < 0 < table.loc["last", "position_slope"]
    long = rb.position_effects(effects)
    assert len(long) == 8 and long.relative_position.max() == 1


def test_first_option_share_excludes_ties_and_repeated_inputs():
    rows = pd.DataFrame({
        "dataset_id": "M", "task": "multiclass_classification", "status": "compared",
        "input_hash": ["a", "a", "a", "b", "c", "d"],
        "choice_m": [0.0, 0.0, 0.0, 0.0, 3.0, rb.TIED],
    })
    row = rb.first_option_share(rows, {"M": 4}).iloc[0]
    assert row.answered == 3
    assert row.first_share == pytest.approx(2 / 3) and row.last_share == pytest.approx(1 / 3)
    assert row.first_excess == pytest.approx(2 / 3 - 0.25)


# ------------------------------------------------------------------ full-store metrics (pure)


def test_calibration_in_the_large_binary_and_multiclass():
    p = np.column_stack([np.full(4, 0.3), np.full(4, 0.7)])
    over = rb.calibration_in_the_large(p, np.array([0, 0, 1, 0]), "binary_classification")
    assert over["calibration_in_the_large"] == pytest.approx(0.7 - 0.25)
    y = np.array([0, 1, 2, 2])
    matched = rb.calibration_in_the_large(np.tile([0.25, 0.25, 0.5], (4, 1)), y, "multiclass_classification")
    assert matched["class_mix_tv"] == pytest.approx(0) and matched["first_listed_bias"] == pytest.approx(0)
    first = rb.calibration_in_the_large(np.tile([0.85, 0.05, 0.1], (4, 1)), y, "multiclass_classification")
    assert first["first_listed_bias"] == pytest.approx(0.6) and first["class_mix_tv"] == pytest.approx(0.6)
    assert rb.calibration_in_the_large(p, y, "regression") == {}


def test_length_sensitivity_direction():
    lengths = np.arange(10, dtype=float)
    rising = np.linspace(0.55, 0.95, 10)
    binary = rb.length_sensitivity(lengths, np.column_stack([1 - rising, rising]), "binary_classification")
    assert binary["spearman_length_scalar"] == pytest.approx(1)
    assert binary["spearman_length_confidence"] == pytest.approx(1)
    levels = np.zeros((10, 9))
    levels[np.arange(10), np.arange(10)[::-1] % 9] = 1  # expected level falls with length (mostly)
    assert rb.length_sensitivity(lengths, levels, "regression")["spearman_length_scalar"] < 0
    flat = rb.length_sensitivity(lengths, np.full((10, 2), 0.5), "binary_classification")
    assert np.isnan(flat["spearman_length_scalar"])


def test_coherence_identical_and_shifted():
    rng = np.random.default_rng(0)
    a = rng.uniform(0.1, 0.9, 20)
    b = rng.uniform(0.1, 0.9, 20)
    col_a, col_b = (np.column_stack([1 - v, v]) for v in (a, b))
    col_b[:3] = np.nan  # one-field rows are excluded
    mean = (a + b) / 2
    same = rb.coherence(np.column_stack([1 - mean, mean]), [col_a, col_b], "binary_classification")
    assert same["coherence_inputs"] == 17
    assert same["mean_absolute_difference"] == pytest.approx(0) and same["spearman_joint_vs_columns"] == pytest.approx(1)
    up = np.clip(mean + 0.05, 0, 1)
    shifted = rb.coherence(np.column_stack([1 - up, up]), [col_a, col_b], "binary_classification")
    assert shifted["mean_signed_difference"] == pytest.approx(0.05)
    k3 = rng.dirichlet(np.ones(3), 20)
    multi = rb.coherence(k3, [k3, k3], "multiclass_classification")
    assert multi["mean_tv_joint_vs_columns"] == pytest.approx(0)


def test_dataset_records_dedupe_requests_and_keep_labels_to_calibration():
    p = np.array([[0.2, 0.8], [0.2, 0.8], [0.6, 0.4], [np.nan, np.nan]])
    col = np.array([[0.3, 0.7], [0.3, 0.7], [0.5, 0.5], [0.4, 0.6]])
    groups = {("joint", "all_text"): p, ("per_column", "text_000"): col, ("per_column", "text_001"): col}
    ids = {("joint", "all_text"): np.array([1, 1, 2, -1]),
           ("per_column", "text_000"): np.array([5, 5, 6, 7]), ("per_column", "text_001"): np.array([8, 8, 9, 10])}
    lengths = {k: np.array([10.0, 10.0, 20.0, np.nan if k[0] == "joint" else 5.0]) for k in groups}
    out = rb.dataset_records({"dataset_id": "B", "provider": "m"}, "binary_classification", groups,
                             np.array([1, 1, 0, 0]), lengths, ids)
    joint_len = next(r for r in out["length_sensitivity"] if r["representation"] == "joint")
    assert joint_len["unique_inputs"] == 2
    joint_cal = next(r for r in out["calibration"] if r["representation"] == "joint")
    assert joint_cal["rows"] == 3 and joint_cal["observed_rate"] == pytest.approx(2 / 3)
    assert out["coherence"][0]["coherence_inputs"] == 2
    unlabeled = rb.dataset_records({"dataset_id": "B", "provider": "m"}, "binary_classification", groups,
                                   None, lengths, ids)
    assert unlabeled["calibration"] == [] and len(unlabeled["length_sensitivity"]) == 3


def test_select_artifact_follows_the_a1_pin_rule():
    inventory = pd.DataFrame({"provider": ["m", "m"], "representation": ["joint", "joint"],
                              "artifact_id": ["x", "y"]})
    assert rb.select_artifact(inventory, "D", "m", "joint", {"D": {"m": {"joint": "y"}}}).artifact_id == "y"
    with pytest.raises(ValueError, match="Multiple versions"):
        rb.select_artifact(inventory, "D", "m", "joint", {})
    with pytest.raises(ValueError, match="Pinned artifact absent"):
        rb.select_artifact(inventory, "D", "m", "joint", {"D": {"m": {"joint": "z"}}})
    assert rb.select_artifact(inventory, "D", "m", "per_column", {}) is None


def test_build_requires_mindwell_cpu():
    with pytest.raises(RuntimeError, match="Mindwell CPU"):
        rb.build()


# ------------------------------------------------------------------ identity preservation


def test_section_is_separate_and_a1_digest_unchanged(tmp_path, monkeypatch):
    from src.utils.config import load_config, load_yaml

    section = load_yaml("A1/response_bias")
    assert section["status"] == "implemented_requires_native_cpu_export"
    assert section["uses_target_labels_for_scoring_only"] is True
    assert section["export"] == "results/response_bias/response_bias.zip"
    assert "sections" not in load_yaml("A1") and "response_bias" not in load_yaml("A1")

    real = load_config("A1")
    real_identity = comparison_report.analysis_identity(comparison_report.report_config())
    raw = yaml.safe_load(paths.config_path("A1").read_text(encoding="utf-8"))
    raw.pop("sections")
    stripped = tmp_path / "A1.yaml"
    stripped.write_text(yaml.safe_dump(raw), encoding="utf-8")
    original = paths.config_path
    monkeypatch.setattr(paths, "config_path", lambda name: stripped if name == "A1" else original(name))
    assert digest(load_config("A1")) == digest(real)
    assert comparison_report.analysis_identity(comparison_report.report_config()) == real_identity


def test_a1_analysis_identity_does_not_hash_this_module():
    assert "response_bias" not in inspect.getsource(comparison_report.analysis_identity)
    assert rb.export_path().parts[-3:] == ("results", "response_bias", "response_bias.zip")


# ------------------------------------------------------------------ real local exports (read only)


def _real_inputs():
    from src.A import robustness_export
    from src.benchmark.utility import study_export

    cfg = comparison_report.report_config()
    a1, a1_meta = comparison_report.read_tables(cfg)
    # Checksums and receipt only: the published A2 export predates the 3 December 2026
    # version-based identity and is re-keyed by the planned migration.
    a2, a2_meta = study_export.read_export(robustness_export.export_path(), schema=robustness_export.SCHEMA,
                                           tables=robustness_export.TABLES)
    if a1_meta["status"] != "verified_snapshot" or a2_meta["status"] != "verified_export":
        pytest.skip("Local A1/A2 exports are absent or superseded")
    joint = paths.results_dir("outputs", a1_meta["joint_rows"]["name"], phase="A1")
    if not Path(joint).is_file():
        pytest.skip("Local A1 joint-row Parquet is absent")
    return a1, a1_meta, a2, joint


@pytest.mark.real_repository_roots
def test_real_exports_compact_metrics_smoke():
    a1, a1_meta, a2, joint = _real_inputs()
    rows = pd.read_parquet(joint, columns=rb.joint_rows_columns(joint))
    tables = rb.compact_metrics(a1, a2, rows)
    providers = set(a1_meta["decision_roster"])
    lean = tables["regression_lean"]
    assert set(lean.provider) == providers and lean.lean.between(-4, 4).all()
    advantage = tables["first_listed_advantage"]
    assert set(advantage.provider) == providers and advantage.first_listed_advantage.abs().lt(1).all()
    share = tables["first_option_share"]
    assert share.first_share.between(0, 1).all() and (share.uniform * share.classes).round(9).eq(1).all()
    summary = rb.model_summary(lean[lean.representation.eq("joint")], "lean")
    assert summary.datasets.eq(9).all()

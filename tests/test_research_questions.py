"""Research contracts: test leakage boundaries and output information, not prose."""

import re

import numpy as np
import pytest
import yaml

from decisionlift.core.registry import semantics_catalog
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.serialization import digest
from decisionlift.evaluations.common.qualification import profile_plan
from decisionlift.evaluations.common.research_questions import (
    align_permuted_probabilities,
    random_probe_requests,
    random_probe_rows,
    regression_width_table,
    stable_probe_sample,
    training_defined_bins,
)


def test_research_layout_uses_one_name_per_experiment():
    assert paths.config_path("B1") == paths.REPO_ROOT / "config" / "B" / "B1.yaml"
    assert paths.notebook_phase("B2/01_frozen_embeddings") == "B2"
    assert paths.notebook_phase("feature_creation/04_decision_feature_comparison") == "feature_creation"
    assert paths.phase_folder("B1") == "B/B1"


def test_removed_readout_is_absent_from_benchmark_and_qualification():
    from decisionlift.evaluations.common.campaign import benchmark_plan
    from decisionlift.evaluations.common.qualification import PHASE_CONFIGS
    plan = benchmark_plan()
    # Group B grid (B1-B6, incl. the 2-12-2026 structured-only and decision + TAR arms).
    assert len(plan) == 83508
    assert {a["phase"] for a in plan} == set(PHASE_CONFIGS) == {"B1", "B2", "B3", "B4", "B6", "B5"}
    assert all(a["phase"] != "regression_readout" for a in profile_plan())
    widths = regression_width_table().set_index("dataset_id")
    row = widths.loc["REG_TEXT_ROTTEN_TOMATOES"]
    assert (row.per_column_probabilities, row.both_probabilities, row.kumo_conservative_max) == (
        132,
        141,
        143,
    )
    assert widths.kumo_conservative_max.max() < 500


def test_same_mean_does_not_mean_same_representation():
    distributions = np.zeros((2, 9))
    distributions[0, 4] = 1
    distributions[1, [0, 8]] = 0.5
    assert np.array_equal(distributions @ np.arange(-4, 5), [0, 0])
    assert not np.array_equal(*distributions)


def test_probe_selection_cannot_depend_on_duplicate_rows_or_input_order():
    keys = ["a", "b", "c", "d"]
    assert stable_probe_sample(keys, limit=2) == stable_probe_sample(keys[::-1] * 3, limit=2)
    with pytest.raises(ValueError):
        stable_probe_sample(keys, limit=0)


def test_permutation_alignment_restores_class_meanings():
    p = np.array([[0.1, 0.2, 0.7], [0.3, 0.6, 0.1]])
    order = [2, 0, 1]
    np.testing.assert_array_equal(align_permuted_probabilities(p[:, order], order), p)
    with pytest.raises(ValueError):
        align_permuted_probabilities(p, [0, 0, 2])
    with pytest.raises(ValueError):
        align_permuted_probabilities(p * 2, [0, 1, 2])


def test_random_source_rows_are_uniform_reproducible_and_not_deduplicated_by_text():
    rows = [f"csv:{i}" for i in range(1000)]
    sample = random_probe_rows(rows, dataset_id="test")
    assert len(sample) == len(set(sample)) == 500
    assert sample == random_probe_rows(rows[::-1], dataset_id="test")
    assert sample != rows[:500]
    assert sample != random_probe_rows(rows, dataset_id="other")
    assert set(random_probe_rows(rows[:20], dataset_id="small")) == set(rows[:20])
    with pytest.raises(ValueError, match="unique"):
        random_probe_rows(rows + [rows[0]], dataset_id="test")


def test_primary_regression_probability_view_cannot_reuse_historical_mean_identity():
    from decisionlift.evaluations.common.campaign import benchmark_plan
    semantics = semantics_catalog()["datasets"]
    arms = [a for a in benchmark_plan() if a["phase"] == "B1"
            and a.get("provider") and semantics[a["dataset_id"]]["task_type"] == "regression"]
    assert arms and all(a["view"] == "probabilities" for a in arms)
    assert max(a["predictor_columns"] for a in arms) == 141


def test_cohort_cutpoints_ignore_test_distribution():
    _, a = training_defined_bins([0, 1, 2, 3], [1, 2])
    bins, b = training_defined_bins([0, 1, 2, 3], [-1e9, 1e9, np.nan])
    np.testing.assert_array_equal(a, b)
    assert bins[-1] == -1


def test_request_sampling_deduplicates_calls_and_separates_study_streams():
    keys = [f'request:{i}' for i in range(1000)]
    a = random_probe_requests(keys, dataset_id='x')
    assert len(a) == len(set(a)) == 500
    assert a == random_probe_requests(keys[::-1] * 2, dataset_id='x')
    assert a != random_probe_requests(keys, dataset_id='x', study='field_order')
    applicable = keys[:200]
    assert set(random_probe_requests(applicable, dataset_id='x')) == set(applicable)
    with pytest.raises(ValueError):
        random_probe_requests([''], dataset_id='x')


def test_approved_additions_are_pinned_but_not_silently_executable():
    import re

    additions = load_yaml("feature_creation/approved_additions")
    assert additions["execution_enabled"] is False
    assert set(additions["models"]) == {"mammoth", "drex_max", "knowline", "sieve"}
    active = set(load_yaml("B1")["candidate_extractors"])
    assert set(additions["models"]) <= active
    for model in additions["models"].values():
        assert re.fullmatch(r"[0-9a-f]{40}", model["revision"])
        assert re.fullmatch(r"[0-9a-f]{40}", model["source_revision"])
        assert model["status"] == "native_adapter_implemented_requires_real_0A"
        assert "token_audit" in model["required"]
        assert "sealed_B200_runtime" in model["required"]


def test_summary_discovery_follows_research_order():
    from decisionlift.reporting.run_notebooks import discover

    # Layout v4 (26-11-2026): general notebooks, then the letter groups A (RQ1) and B (RQ2),
    # each opened by its gate notebook (A0, B0). Group C moved to DecisionSubtext (3-12-2026).
    names = discover()
    order = {"general": 0, "A": 1, "B": 2}
    groups = [n.split("/")[0] for n in names]
    assert [order[g] for g in groups] == sorted(order[g] for g in groups)
    assert paths.research_group(paths.notebook_phase("B/B5")) == "B"
    for group in "AB":
        assert {paths.research_group(paths.notebook_phase(n)) for n in names if n.startswith(group + "/")} == {group}
        assert names[[n.split("/")[0] for n in names].index(group)] == f"{group}/{group}0"
    for group in "AB":  # Each group ends with its synthesis notebook.
        assert [n for n in names if n.startswith(f"{group}/")][-1] == f"{group}/{group}_synthesis"


def test_replay_control_precedes_interventions():
    from decisionlift.core.utils.config import load_yaml

    studies = load_yaml("A2")["studies"]
    assert list(studies) == ["replay", "wording", "field_order", "option_order"]
    assert [s["identity_key"] for s in studies.values()] == [
        "B1_replay", "B2_wording", "B3_field_order", "B4_option_order"]
    assert studies["replay"]["eligible"] == "union_of_B2_B3_B4_samples"
    assert studies["replay"]["total_fresh_executions"] == 3


def test_tied_cutpoints_keep_quartile_meaning_of_each_bin():
    bins, edges = training_defined_bins([1, 1, 1, 1, 1, 5, 9], [0, 1, 4, 10])
    assert len(edges) == 3  # Tied cut-offs are kept, never renumbered.
    # bin_k = number of training quartile cut-offs at or below the value.
    assert bins.tolist() == [0, 2, 3, 3]


def test_a2_study_rename_keeps_every_recorded_identity():
    from decisionlift.core.utils.config import identity_view

    view = identity_view(load_yaml("A2"))
    assert list(view["studies"]) == ["B1_replay", "B2_wording", "B3_field_order", "B4_option_order"]
    assert all("identity_key" not in study for study in view["studies"].values())
    # The file as it was before the rename (keys B1_replay.., no identity_key) digests equally.
    current = (paths.REPO_ROOT / "config/A/A2.yaml").read_text(encoding="utf-8")
    text = current
    for study in view["studies"]:
        text = re.sub(rf"  \w+:\r?\n    identity_key: {study}\r?\n", f"  {study}:\n", text)
    assert "    identity_key:" not in text
    assert digest(yaml.safe_load(text)) == digest(identity_view(yaml.safe_load(current)))
    with pytest.raises(ValueError, match="share the identity key"):
        identity_view({"a": {"identity_key": "x"}, "b": {"identity_key": "x"}})

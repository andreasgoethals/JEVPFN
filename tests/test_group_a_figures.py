"""Group A summaries and figures on deterministic fixture exports (current export schemas)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from group_a_fixtures import a1_tables, a2_tables, a3_tables, design

from decisionlift.evaluations.A import group_a, model_properties
from decisionlift.reporting import layout, style

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks" / "A"


def test_paired_cards_distinguish_repeatability_from_reproducing_the_archive():
    from copy import deepcopy

    from decisionlift.reporting.decision_diagnostics import paired_card_summary

    case = {"number": 7, "source": [0.6, 0.4], "ordinary": [0.61, 0.39],
            "observed": {"model_inputs": {"tokens": "sha"}}}
    runs = [
        {"schema": "jevpfn.strands_same_gpu_diagnostic.v1", "gpu_uuid": card, "seed": seed,
         "job_id": "1", "plan_sha256": "p", "settings": "s", "archive_settings": "a",
         "source_hashes": {"model": "h"}, "parameter_counts": {"head": "w"},
         "hooks_preserve_readout": True, "requests": {"key": deepcopy(case)}}
        for card in ("gpu1", "gpu2") for seed in (2, 3)
    ]
    summary = paired_card_summary(runs, 0.001)
    assert summary["identical on all four runs"] == 1
    assert summary["within archive tolerance on all runs"] == 0
    assert summary["largest archive gap (pp)"] == 1.0
    runs[0]["requests"]["key"]["ordinary"] = [0.6, 0.4]
    assert paired_card_summary(runs, 0.001)["identical on all four runs"] == 0
    with pytest.raises(ValueError, match="physical GPU and seed"):
        paired_card_summary([*runs[:3], runs[2]], 0.001)
    runs[0]["requests"]["key"]["source"] = [0.5, 0.5]
    with pytest.raises(ValueError, match="archived answers"):
        paired_card_summary(runs, 0.001)


@pytest.fixture(scope="module")
def properties():
    return model_properties.profile_table()


@pytest.fixture(scope="module")
def a1_values():
    a1 = a1_tables()
    return group_a.a1_dataset_values(a1["output_shape"], a1["loo_consensus"], a1["quality"])


def _check(figures, names):
    assert [n for _, n, _ in figures] == names
    for fig, _, caption in figures:
        fig.canvas.draw()
        width, height = fig.get_size_inches()
        assert width == style.WIDTH_FULL and height <= style.MAX_HEIGHT + 1e-9
        assert caption and "significant" not in caption.lower()
        plt.close(fig)


def test_bootstrap_summary_is_equal_dataset_and_reproducible():
    frame = pd.DataFrame({"k": ["a"] * 4 + ["b"], "v": [0.0, 1.0, 2.0, 3.0, 5.0]})
    out = group_a.summarize(frame, ["k"], "v").set_index("k")
    assert out.loc["a", "mean"] == 1.5 and out.loc["a", "median"] == 1.5 and out.loc["a", "datasets"] == 4
    assert 0 <= out.loc["a", "ci_low"] < 1.5 < out.loc["a", "ci_high"] <= 3
    assert np.isnan(out.loc["b", "ci_low"])  # One dataset: no interval.
    assert group_a.summarize(frame, ["k"], "v").equals(out.reset_index())


def test_a1_values_keep_task_families_apart(a1_values):
    datasets, providers = design()
    counts = a1_values.groupby("metric").dataset_id.nunique()
    assert counts["mean_top_probability"] == counts["consensus_agreement"] == 18
    assert counts["classification_auc"] == 9 and counts["regression_spearman"] == 9
    auc = a1_values[a1_values.metric.eq("classification_auc")]
    assert set(auc.task) <= set(group_a.CLASSIFICATION)
    assert set(a1_values.provider) == set(providers)
    # Per-column fields are averaged within a dataset: one value per dataset, model and metric.
    assert not a1_values.duplicated(["dataset_id", "provider", "metric"]).any()


def test_model_order_groups_families_then_size(properties):
    order = layout.model_order(properties.provider, properties)
    families = [group_a.family_of(p, properties) for p in order]
    known = list(style.ARCHITECTURE_MARKERS)
    ranks = [known.index(f) if f in known else len(known) for f in families]
    assert ranks == sorted(ranks) and set(order) == set(properties.provider)
    assert group_a.family_of("liquid_lfm3", properties) == "not stated"


def test_a2_excess_and_skill_follow_the_export_schema():
    a2 = a2_tables()
    per = group_a.excess_by_dataset(a2["mode_effects"])
    assert set(per.factor) == {"wording", "field_order", "option_order"}
    assert set(per.loc[per.factor.eq("field_order"), "mode"]) == {"joint"}
    summary = group_a.excess_summary(a2["mode_effects"])
    counts = summary.groupby("factor").datasets.max()
    assert counts["wording"] == 18 and counts["option_order"] == 6 and counts["field_order"] == 16
    skill = group_a.averaging_skill_summary(a2["averaging_quality"])
    assert skill.groupby("factor").datasets.max()["wording"] == 18  # Log loss and RPS pooled as skill.
    assert group_a.a2_margin_tests({"status": "awaiting_owner_approval"}) is None


def test_a2_margin_tests_read_an_approved_framework_record():
    table = pd.DataFrame({"learner": ["kev"], "versus": ["reference"], "p_holm": [0.01], "bayes_p_worse": [0.1],
                          "bayes_p_equivalent": [0.2], "bayes_p_better": [0.7]})
    record = {"status": "compared", "groups": [
        {"group": "wording/average_vs_original", "status": "compared", "table": table},
        {"group": "wording/average_vs_mean_single", "status": "compared", "table": table},
        {"group": "option_order/average_vs_original", "status": "stopped"}]}
    tests = group_a.a2_margin_tests(record)
    assert tests.to_dict("records") == [{"provider": "kev", "factor": "wording", "p_holm": 0.01, "bayes_p_worse": 0.1,
                                         "bayes_p_equivalent": 0.2, "bayes_p_better": 0.7}]


def test_geometry_summaries_leave_undefined_fields_out():
    comparisons = pd.DataFrame([
        {"dataset": "D", "field": "f1", "encoder": "e", "provider": "kev", "spearman": 0.4, "null_mean": 0.0,
         "neighbour_overlap": 0.3, "chance_overlap": 0.1, "status": "measured"},
        {"dataset": "D", "field": "f2", "encoder": "e", "provider": "kev", "spearman": None, "null_mean": None,
         "neighbour_overlap": None, "chance_overlap": None, "status": "undefined_insufficient_or_constant"},
        {"dataset": "E", "field": "f1", "encoder": "e", "provider": "kev", "spearman": 0.2, "null_mean": 0.02,
         "neighbour_overlap": 0.2, "chance_overlap": 0.1, "status": "measured"}])
    per = group_a.geometry_by_dataset(comparisons).set_index("dataset")
    assert per.loc["D", "spearman"] == 0.4 and per.loc["D", "undefined_fields"] == 1
    summary = group_a.geometry_summary(comparisons).iloc[0]
    assert summary["mean"] == pytest.approx(0.3) and summary.reference == pytest.approx(0.01)
    missing = comparisons.iloc[[1]].assign(dataset="F")
    combined = pd.concat([comparisons, missing], ignore_index=True)
    per = group_a.geometry_by_dataset(combined).set_index("dataset")
    assert per.loc["F", ["fields", "undefined_fields"]].tolist() == [0, 1]
    assert pd.isna(per.loc["F", "spearman"]) and group_a.geometry_summary(combined).iloc[0].datasets == 2
    with pytest.raises(ValueError, match="Duplicate geometry"):
        group_a.geometry_by_dataset(pd.concat([combined, missing]))


def test_a1_figures_render_from_fixture_exports(a1_values, properties):
    from decisionlift.reporting import outputs, zero_shot

    style.apply()
    a1 = a1_tables()
    values = group_a.a1_profile_values(a1["output_shape"], a1["loo_consensus"], a1["quality"], a1["reliability"])
    assert values.metric.eq("overconfidence").any()
    assert set(values.loc[values.metric.eq("overconfidence"), "task"]) <= set(group_a.CLASSIFICATION)
    order = outputs.profile_order(values)
    assert sorted(order) == sorted(values.provider.unique())
    figures = [*outputs.model_profile_strip(values, properties, order=order),
               *outputs.agreement_figure(group_a.agreement_matrices(a1["pairs"]), order),
               *zero_shot.direct_score_figures(a1["quality"], a1["reliability"], highlight=("strands",), order=order)]
    _check(figures, ["model_profile_strip", "pairwise_agreement_joint", "standalone_quality_map", "calibration_map",
                     "standalone_reliability"])
    with pytest.raises(ValueError, match="At most"):
        list(zero_shot.reliability_figure(a1["reliability"], highlight=("jev", "kev", "sii", "h2o")))
    assert list(outputs.model_profile_strip(a1_values.iloc[:0], properties)) == []


def test_clustered_order_puts_similar_models_together():
    from decisionlift.reporting.outputs import clustered_order

    means = pd.DataFrame([("a", "b", 0.95), ("a", "c", 0.2), ("b", "c", 0.25), ("a", "d", 0.3), ("b", "d", 0.3),
                          ("c", "d", 0.9)], columns=["model_a", "model_b", "top_agreement"])
    order = clustered_order(means, ["a", "c", "b", "d"])
    assert abs(order.index("a") - order.index("b")) == 1 and abs(order.index("c") - order.index("d")) == 1


def test_a2_figures_render_with_and_without_the_gated_margin(properties):
    from decisionlift.reporting import stability

    style.apply()
    a2 = a2_tables()
    order = layout.model_order(properties.provider, properties)
    skill = group_a.averaging_skill_summary(a2["averaging_quality"])
    by_dataset = group_a.averaging_skill_by_dataset(a2["averaging_quality"])
    tests = skill[["provider", "factor"]].assign(p_holm=0.04, bayes_p_worse=0.1, bayes_p_equivalent=0.3,
                                                 bayes_p_better=0.6)
    plain = list(stability.averaging_skill_forest(skill, by_dataset, order=order))
    gated = list(stability.averaging_skill_forest(skill, by_dataset, order=order, tests=tests))
    assert len(gated[0][0].axes) == 2 * len(plain[0][0].axes)
    assert "Holm" in gated[0][2] and "Holm" not in plain[0][2]
    excess = group_a.excess_summary(a2["mode_effects"])
    flips = group_a.flip_rate_by_dataset(a2["mode_effects"])
    assert set(flips.factor) == {"wording", "field_order", "option_order"} and flips.flip_rate.between(0, 1).all()
    _check([*stability.excess_change_figure(excess, order=stability.stability_order(excess), replay_max=0.0),
            *stability.sensitivity_by_dataset(flips, replay_max=0.0), *plain, *gated],
           ["excess_change", "sensitivity_by_dataset", "averaging_skill", "averaging_skill"])


def test_a3_and_synthesis_figures_render(a1_values, properties):
    from decisionlift.reporting import geometry, model_map

    style.apply()
    a3 = a3_tables()
    _check([*geometry.geometry_figures(a3["comparisons"], a3["encoder_references"], n_boot=100),
            *geometry.geometry_by_dataset(a3["comparisons"], a3["encoder_references"])],
           ["global_and_local_geometry", "geometry_by_dataset"])
    models, encoders = group_a.geometry_dataset_context(a3["comparisons"], a3["encoder_references"])
    assert not models.duplicated(["dataset", "provider"]).any() and encoders.dataset.is_unique
    excess = group_a.excess_summary(a2_tables()["mode_effects"])
    table = group_a.model_map_table(a1_values, excess, properties)
    assert set(table.provider) == set(properties.provider) and table.classification_auc.notna().all()
    _check(list(model_map.decision_model_map(table)), ["decision_model_map"])
    waiting = group_a.model_map_table(a1_values.iloc[:0], excess.iloc[:0], properties)
    assert list(model_map.decision_model_map(waiting)) == []


def test_group_a_notebooks_are_thin_and_state_the_a1_regression_decision():
    import json

    for path in NOTEBOOKS.glob("*.ipynb"):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
        assert "\ndef " not in "\n" + code and "\nclass " not in "\n" + code, path.name
        assert "finish_report" in "".join(cells[-1]["source"]), path.name
    exp01 = (NOTEBOOKS / "A1.ipynb").read_text(encoding="utf-8")
    assert "log loss is undefined" in exp01 and "N = 9" in exp01
    exp02 = (NOTEBOOKS / "A2.ipynb").read_text(encoding="utf-8")
    assert "robustness_matrix_figure" not in exp02


def test_a0_replay_parity_keeps_undiagnosed_models_missing():
    from decisionlift.reporting import replay_parity

    style.apply()
    parity = pd.DataFrame({"provider": ["kev", "glide"], "datasets": [3, 3], "requests": [18, 18], "exact": [18, 6],
                           "largest difference (pp)": [0.0, 1.15]})
    batches = pd.DataFrame({"provider": ["glide"], "max batch gap (pp)": [0.0], "max repeat gap (pp)": [0.0],
                            "exact in archived batch": [18]})
    gaps = group_a.a0_replay_gaps(parity, batches).set_index("provider")
    assert gaps.loc["glide", "batch_gap_pp"] == 0 and np.isnan(gaps.loc["kev", "batch_gap_pp"])
    _check(list(replay_parity.replay_parity_figure(gaps.reset_index(), 0.1)), ["replay_parity"])

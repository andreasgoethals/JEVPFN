"""B6 upgrade of 3 December 2026: contrasts, moderator families, cluster bootstrap intervals,
dataset x model diagnostics, label-free and per-model LODO, and combined-arm row cohorts."""

import json

import numpy as np
import pandas as pd
import pytest

from decisionlift.evaluations.B import group_b_views
from decisionlift.evaluations.common import gains as group_b
from decisionlift.evaluations.common import row_benefit
from study import group_b_export as benchmark_export

DATASETS = [f"d{i}" for i in range(10)]
MODELS = [f"m{i}" for i in range(6)]


def _gains(seed=0, providers=MODELS):
    """Synthetic dataset gains: B1 decision arms per provider, an embedding arm and a combined arm."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in DATASETS:
        task = "regression" if d in ("d8", "d9") else "binary_classification"
        baseline = rng.uniform(0.5, 0.8)
        for rep, family in ([(f"decision/both/{p}", "decision") for p in providers]
                            + [("frozen/e5_small_v2/per_column32", "frozen"),
                               ("decision+frozen/both/median", "decision+frozen")]):
            gain = rng.normal(0.02, 0.02)
            rows.append(dict(dataset_id=d, task_type=task, model_id="tabpfn", representation=rep, family=family,
                             baseline=baseline, raw_gain=gain, headroom_share=gain / (1 - baseline)))
    return pd.DataFrame(rows)


def _properties(seed=1):
    rng = np.random.default_rng(seed)
    chars = rng.uniform(10, 1000, len(DATASETS))
    return pd.DataFrame({"dataset_id": DATASETS, "median_text_chars": chars,
                         "log10_median_text_chars": np.log10(chars),
                         "decision_redundancy_r2": rng.uniform(0, 1, len(DATASETS)),
                         "a1_consensus_agreement": rng.uniform(0.4, 0.9, len(DATASETS))})


def test_contrast_gains_subtract_the_reference_and_require_the_same_baseline():
    gains = _gains()
    medians = group_b.median_over_decision_models(gains, roster=MODELS)
    spec = {"beyond": {"arm": "decision+frozen/both/median", "reference": "frozen/e5_small_v2/per_column32"},
            "frozen": {"arm": "frozen/e5_small_v2/per_column32"}}
    out = group_b.contrast_gains(gains, medians, spec)
    beyond = out[out.contrast.eq("beyond")].set_index("dataset_id")
    arm = gains[gains.representation.eq(spec["beyond"]["arm"])].set_index("dataset_id")
    ref = gains[gains.representation.eq(spec["beyond"]["reference"])].set_index("dataset_id")
    assert np.allclose(beyond.raw_gain, arm.raw_gain - ref.raw_gain)
    frozen = out[out.contrast.eq("frozen")].set_index("dataset_id")
    assert np.allclose(beyond.headroom_share + frozen.headroom_share, arm.headroom_share)  # shares add up
    broken = gains.copy()
    broken.loc[broken.representation.eq(spec["beyond"]["reference"]), "baseline"] += 0.01
    with pytest.raises(ValueError, match="different no-text baselines"):
        group_b.contrast_gains(broken, medians, spec)


def test_primary_and_exploratory_families_are_adjusted_separately_without_log10_twins():
    gains = _gains()
    contrasts = group_b.contrast_gains(gains, group_b.median_over_decision_models(gains, roster=MODELS),
                                       {"decision_both": {"arm": "decision/both/median"}})
    primary = ["log10_median_text_chars", "decision_redundancy_r2", "baseline_headroom", "a1_consensus_agreement"]
    out = group_b.dataset_associations(contrasts, _properties(), primary=primary, primary_contrast="decision_both",
                                       n_permutations=99, seed=3, min_units=5, n_boot=100)
    assert "median_text_chars" not in set(out.property)  # rank-identical twin of the log10 column
    first = out[out.role.eq("primary")]
    assert set(first.property) == set(primary) and first.outcome.eq("headroom_share").all()
    assert first.task_family.eq("all").all()
    from decisionlift.evaluations.common.moderator_statistics import benjamini_hochberg

    for role, rows in out.groupby("role"):
        assert np.allclose(rows.q_value_bh, benjamini_hochberg(rows.p_value), equal_nan=True), role
    estimated = out[out.spearman_rho.notna()]
    assert estimated.ci_low.notna().all() and (estimated.ci_low <= estimated.ci_high).all()


def test_model_relation_cluster_bootstrap_brackets_and_is_seeded():
    gains = _gains(providers=MODELS)
    rng = np.random.default_rng(4)
    per_dataset = pd.DataFrame([{"provider": p, "dataset_id": d, "mean_top_probability": rng.uniform(0.5, 1)}
                                for p in MODELS for d in DATASETS])
    diagnostics = per_dataset.groupby("provider", as_index=False).mean_top_probability.mean()
    info = gains[["dataset_id", "task_type"]].drop_duplicates()
    usefulness = group_b.per_model_usefulness(gains, datasets=info)
    kwargs = dict(decision_gains=gains, dataset_diagnostics=per_dataset, n_permutations=50, seed=5, min_units=5)
    out = group_b.model_relations(usefulness, diagnostics, n_boot=200, **kwargs)
    estimated = out[out.spearman_rho.notna()]
    assert len(estimated) and (estimated.ci_low <= estimated.ci_high).all()
    assert estimated.ci_low.between(-1, 1).all() and estimated.ci_high.between(-1, 1).all()
    again = group_b.model_relations(usefulness, diagnostics, n_boot=200, **kwargs)
    pd.testing.assert_frame_equal(out, again)
    assert group_b.model_relations(usefulness, diagnostics, n_boot=0, **kwargs).ci_low.isna().all()


def test_cluster_means_with_identity_weights_reproduce_the_equal_dataset_mean():
    matrix = np.array([[1.0, 2.0, np.nan], [0.0, 4.0, 2.0]])
    means = group_b._cluster_means(matrix, np.ones((1, 3)))
    assert np.allclose(means, [[1.5, 2.0]])
    assert np.isnan(group_b._cluster_means(matrix, np.array([[0.0, 0.0, 1.0]]))[0, 0])


def test_dataset_model_associations_report_within_pooled_and_unavailable_diagnostics():
    gains = _gains()
    cells = gains[gains.representation.str.startswith("decision/both/")].copy()
    cells["provider"] = cells.representation.str.split("/").str[2]
    per_dataset = cells[["provider", "dataset_id"]].assign(
        mean_top_probability=cells.headroom_share.to_numpy() * 2 + 0.1)  # perfectly concordant within datasets
    out = group_b.dataset_model_associations(
        gains, per_dataset, diagnostics=["mean_top_probability", "meaning_following"], roster=MODELS,
        n_permutations=99, n_boot=50, seed=6, min_units=5, unavailable={"meaning_following": "not_available: x"})
    top = out.set_index("diagnostic").loc["mean_top_probability"]
    assert top.status == "estimated" and top.mean_within_rho == pytest.approx(1.0)
    assert top.pooled_rho == pytest.approx(1.0) and top.datasets == len(DATASETS)
    assert top.p_value < 0.05 and top.within_ci_low == pytest.approx(1.0)
    missing = out.set_index("diagnostic").loc["meaning_following"]
    assert missing.status == "not_available: x" and np.isnan(missing.p_value)
    few = group_b.dataset_model_associations(gains, per_dataset, diagnostics=["mean_top_probability"],
                                             roster=MODELS[:4], n_permutations=9, n_boot=5, min_units=5)
    assert few.status.eq("too_few_datasets").all()  # four models per dataset < min_units


def test_meaning_swap_scores_keep_only_completed_current_roster_runs(monkeypatch, tmp_path):
    from decisionlift.evaluations.A import meaning_swap

    # This fixture isolates score/profile selection. The paired SQLite and prior-A2
    # reconciliation have their own tests using real request and database schemas.
    monkeypatch.setattr(meaning_swap, "_prior_export", lambda: (None, "parent"))
    monkeypatch.setattr(meaning_swap, "_validate_scientific", lambda *args: None)
    monkeypatch.setattr(benchmark_export.paths, "results_dir", lambda *a, **k: tmp_path / "absent")
    table, status = benchmark_export.meaning_swap_scores(["m0"])
    assert table.empty and status.startswith("not_available")
    from decisionlift.core.utils.config import identity_view
    from decisionlift.core.utils.serialization import digest

    sample = {2: {"key": "x", "variants": ["original", "meaning_swap"]},
              11: {"key": "y", "variants": ["original", "meaning_swap"]}}
    settings = {"model": "m0"}
    design = dict(study=meaning_swap.STUDY, provider="m0", dataset="d0",
                  observability="tokenizer_input", source="frozen", a2_receipt="paired.json",
                  config=digest(identity_view(meaning_swap.config())), experiment_code=meaning_swap.experiment_code(),
                  sample=digest(sample), settings=digest(settings), pilot=False)
    summary = {"measured": 2, "mean_tv_realigned": 0.15, "median_tv_realigned": 0.12,
               "mean_tv_unrealigned": 0.5, "meaning_following": 0.7}
    def save(identity, **kwargs):
        folder = tmp_path / "root" / identity["dataset"] / identity["provider"]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (digest(identity) + ".json")
        path.write_text(json.dumps(dict(completed=True, design=identity, decision_settings=settings,
                                        question_kind="binary_probability", sample=sample, summary=summary) | kwargs),
                        encoding="utf-8")
        return path
    save(design)
    save(design | {"pilot": True})
    save(design | {"source": "partial"}, completed=False)
    save(design | {"provider": "m9"})
    save(design | {"config": "stale"})
    monkeypatch.setattr(benchmark_export.paths, "results_dir", lambda *a, **k: tmp_path / "root")
    table, status = benchmark_export.meaning_swap_scores(["m0"])
    assert table.to_dict("records") == [{"provider": "m0", "dataset_id": "d0", "meaning_following": 0.7}]
    assert status.startswith("available")
    from decisionlift.evaluations.A.score_exports import _attach_meaning_receipts
    from decisionlift.results.schema import Component, Cost, DatasetRef, Provenance, ScoreRecord

    record = ScoreRecord(evaluation="A2", evaluation_version="1", suite="test",
                         component=Component("decision", "m0", "r"), dataset=DatasetRef("d0", "r"),
                         configurations=(), cost=Cost(), provenance=Provenance("old", {}, "then"))
    qualified, = _attach_meaning_receipts([record], {"m0"}, {"d0"})
    assert qualified == record  # An individual result cannot publish a scientific score.
    save(design, summary=summary | {"mean_tv_unrealigned": 0, "meaning_following": None})
    assert next(meaning_swap.completed_receipts(["m0"]))[1]["summary"]["meaning_following"] is None
    save(design, summary=summary | {"meaning_following": 0.5})
    with pytest.raises(ValueError, match="inconsistent meaning-following"):
        list(meaning_swap.completed_receipts(["m0"]))
    save(design, sample={})
    with pytest.raises(ValueError, match="invalid paired"):
        list(meaning_swap.completed_receipts(["m0"]))
    save(design)
    save(design | {"source": "second"})
    with pytest.raises(ValueError, match="Several completed"):
        benchmark_export.meaning_swap_scores(["m0"])


def test_unavailable_lodo_set_does_not_shrink_the_cohort_of_the_others():
    gains = _gains()
    outcome = gains[gains.representation.eq("frozen/e5_small_v2/per_column32")]
    properties = _properties().assign(a1_consensus_agreement=np.nan)
    properties.loc[0, "decision_redundancy_r2"] = np.nan  # one dataset lacks a usable property
    sets = {"text": {"properties": ["log10_median_text_chars"], "claim": "length"},
            "redundancy": {"properties": ["decision_redundancy_r2"], "claim": "redundancy"},
            "label_free": {"properties": ["log10_median_text_chars", "a1_consensus_agreement"], "claim": "A1"}}
    rows, summary = group_b.lodo_input_sets(outcome, properties, input_sets=sets, n_shuffles=20, seed=7,
                                            value="headroom_share")
    summary = summary.set_index("input_set")
    assert summary.loc["label_free", "status"] == "properties_unavailable"
    assert summary.loc["text", "datasets"] == summary.loc["redundancy", "datasets"] == len(DATASETS) - 1
    assert summary.loc["text", "excluded_datasets"] == "d0"
    assert set(rows.input_set) == {"text", "redundancy"}


def test_per_model_lodo_holds_out_every_model_of_a_dataset_and_needs_a_complete_grid():
    gains = _gains()
    cells = gains[gains.representation.str.startswith("decision/both/")].copy()
    cells["provider"] = cells.representation.str.split("/").str[2]
    props = _properties().merge(pd.DataFrame({"provider": MODELS}), how="cross")
    props["decision_redundancy_r2"] += np.tile(np.linspace(0, 0.05, len(MODELS)), len(DATASETS))
    on = ("dataset_id", "provider")
    rows = group_b.lodo_predictions(cells, props, features=["decision_redundancy_r2"], value="headroom_share", on=on)
    changed = cells.copy()
    changed.loc[changed.dataset_id.eq("d3"), "headroom_share"] += 5.0  # the held-out dataset's own gains
    again = group_b.lodo_predictions(changed, props, features=["decision_redundancy_r2"], value="headroom_share",
                                     on=on)
    held = rows.dataset_id.eq("d3")
    assert np.allclose(rows[held].predicted, again[held].predicted)
    assert not np.allclose(rows[~held].predicted, again[~held].predicted)
    result = group_b.lodo_evaluation(rows, n_shuffles=20, seed=8, outcome=cells, properties=props,
                                     features=["decision_redundancy_r2"], value="headroom_share", on=on)
    assert result["cells"] == len(DATASETS) * len(MODELS) and result["shuffles"] == 20
    with pytest.raises(ValueError, match="same rows"):
        group_b.lodo_evaluation(rows, n_shuffles=5, outcome=cells.iloc[1:], properties=props,
                                features=["decision_redundancy_r2"], value="headroom_share", on=on)
    sets = {"redundancy": {"properties": ["decision_redundancy_r2"], "claim": "r"}}
    partial = cells[~(cells.dataset_id.eq("d0") & cells.provider.eq("m0"))]
    _, summary = group_b.lodo_input_sets(partial, props, input_sets=sets, n_shuffles=5, value="headroom_share", on=on)
    assert summary.excluded_datasets.item() == "d0" and summary.datasets.item() == len(DATASETS) - 1


def test_a1_dataset_properties_need_every_roster_model():
    per_dataset = pd.DataFrame({"provider": ["a", "b", "c", "a", "b"], "dataset_id": ["x", "x", "x", "y", "y"],
                                "consensus_agreement": [0.1, 0.5, 0.9, 0.2, 0.4],
                                "mean_top_probability": [0.6, 0.7, 0.8, 0.6, 0.7]})
    out = group_b.a1_dataset_properties(per_dataset, roster=["a", "b", "c"]).set_index("dataset_id")
    assert out.loc["x", "a1_consensus_agreement"] == pytest.approx(0.5)
    assert np.isnan(out.loc["y", "a1_consensus_agreement"])
    empty = group_b.a1_dataset_properties(pd.DataFrame(), roster=["a"])
    assert empty.empty and list(empty.columns) == ["dataset_id", *group_b.A1_PROPERTIES]


def test_combined_arms_get_decision_modes_and_row_cohorts_in_their_own_phase():
    recipe = {"provider": "p1"}
    assert row_benefit.decision_modes(recipe, "non_text_plus_both_plus_frozen_e5", "B2") == ("per_column", "joint")
    assert row_benefit.decision_modes(recipe, "non_text_plus_tar_plus_both", "B3") == ("per_column", "joint")
    assert row_benefit.decision_modes(recipe, "non_text_plus_tar_plus_both", "B1") is None
    assert row_benefit.decision_modes(recipe, "non_text_plus_joint", "B2") is None
    assert row_benefit.decision_modes(recipe, "non_text_plus_joint", "B1") == ("joint",)
    assert row_benefit.decision_modes({}, "non_text_plus_both_plus_frozen_e5", "B2") is None
    records = [{"dataset": "d", "task": "binary_classification", "model": "tabpfn", "features": fs, "axis": "length",
                "cohort": "bin_1", "benefit": 0.1 * i, "phase": phase, "representation": json.dumps({"provider": p})}
               for fs, phase in (("non_text_plus_both", "B1"), ("non_text_plus_both_plus_frozen_e5", "B2"),
                                 ("non_text_plus_tar_plus_both", "B3"), ("non_text_plus_tar_plus_both", "B1"))
               for i, p in enumerate(("p1", "p2"))]
    cells = group_b_views.row_cohort_cells(pd.DataFrame(records), roster=("p1", "p2"))
    assert dict(zip(cells.features, cells.family)) == {"non_text_plus_both": "decision",
                                                       "non_text_plus_both_plus_frozen_e5": "decision+frozen",
                                                       "non_text_plus_tar_plus_both": "decision+tar"}
    assert cells.decision_models.eq(2).all() and len(cells) == 3  # the B1 copy of a B3 arm is not used
    assert len(group_b_views.cohort_benefits(cells)) <= 1  # only the B1 view enters the summary

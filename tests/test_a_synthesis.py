"""Group A synthesis tables and figures on the deterministic Group A fixture exports."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from group_a_fixtures import a1_tables, a2_tables, a3_tables

from decisionlift.evaluations.A import group_a, model_properties
from decisionlift.evaluations.A import synthesis as a_synthesis
from decisionlift.reporting import a_synthesis as figures
from decisionlift.reporting import model_map, style


@pytest.fixture(scope="module")
def inputs():
    a1 = a1_tables()
    values = group_a.a1_dataset_values(a1["output_shape"], a1["loo_consensus"], a1["quality"])
    properties = model_properties.profile_table()
    properties = properties[properties.provider.isin(values.provider.unique())]
    return a1, values, properties


@pytest.fixture(scope="module")
def measures(inputs):
    a1, values, properties = inputs
    return a_synthesis.model_measures(values, a1["quality"], a2_tables()["mode_effects"],
                                      a3_tables()["comparisons"], properties)


def test_quality_percentile_is_within_dataset_and_never_pools_raw_families(inputs):
    _, values, _ = inputs
    ranked = a_synthesis.quality_by_dataset(values)
    assert not ranked.duplicated(["dataset_id", "provider"]).any()
    assert ranked.percentile.between(0, 1).all()
    for _, group in ranked.groupby("dataset_id"):
        assert group.metric.nunique() == 1  # One raw family per dataset.
        best = group.loc[group.value.idxmax()]
        assert best.percentile == 1 and best["rank"] == 1
    assert set(ranked[ranked.task.eq("regression")].metric) == {"regression_spearman"}


def test_model_measures_aggregate_equal_datasets(inputs, measures):
    _, values, properties = inputs
    assert list(measures.provider) == list(properties.provider)
    row = measures.iloc[0]
    one = values[values.provider.eq(row.provider)]
    assert row.classification_auc == pytest.approx(one[one.metric.eq("classification_auc")].value.median())
    assert row.n_classification_auc == 9 and row.n_regression_spearman == 9 and row.n_quality_percentile == 18
    excess = group_a.excess_summary(a2_tables()["mode_effects"])
    joint = excess[excess["mode"].eq("joint") & excess.factor.eq("wording")].set_index("provider")["mean"]
    assert row.wording_excess == pytest.approx(joint[row.provider])


def test_missing_exports_stay_missing(inputs):
    a1, values, properties = inputs
    empty = pd.DataFrame()
    out = a_synthesis.model_measures(values, a1["quality"], empty, empty, properties)
    assert out.wording_excess.isna().all() and out.encoder_spearman.isna().all()
    assert (out.n_wording_excess == 0).all()
    waiting = a_synthesis.model_measures(values.iloc[:0], empty, empty, empty, properties)
    assert waiting.quality_percentile.isna().all()
    assert list(figures.model_fingerprint(waiting)) == []
    assert list(model_map.decision_model_map(waiting)) == []
    assert a_synthesis.dataset_profile(values.iloc[:0], empty).empty


def test_correlations_and_cohort_position():
    frame = pd.DataFrame({"provider": list("abcdef"), "quality_percentile": [0, .2, .4, .6, .8, 1.0],
                          "ece": [6, 5, 4, 3, 2, 1.0], "mean_top_probability": [1, np.nan, 3, 2, 5, 4.0]})
    corr = a_synthesis.correlation_matrix(frame, ["quality_percentile", "ece", "mean_top_probability"], n_boot=200)
    shared = corr.set_index(["left", "right"]).loc[("quality_percentile", "mean_top_probability")]
    rho, low, high, n = a_synthesis.model_correlation(
        frame.iloc[::-1], "mean_top_probability", "quality_percentile", n_boot=200)
    assert (rho, low, high, n) == pytest.approx((shared.rho, shared.ci_low, shared.ci_high, shared.models))
    first = corr.set_index(["left", "right"]).loc[("quality_percentile", "ece")]
    assert first.rho == pytest.approx(-1) and first.models == 6 and first.ci_high <= -0.99
    assert corr.set_index(["left", "right"]).loc[("quality_percentile", "mean_top_probability")].models == 5
    position = a_synthesis.cohort_position(frame, "c", ["quality_percentile", "ece", "mean_top_probability"])
    position = position.set_index("measure")
    assert position.loc["quality_percentile", "rank_best"] == 4  # Better ones: f, e, d.
    assert position.loc["ece", "rank_best"] == 4  # Lower ECE is better.
    assert np.isnan(position.loc["mean_top_probability", "rank_best"])
    assert position.loc["mean_top_probability", "rank_high"] == 3  # Higher: e (5), f (4).


def test_synthesis_figures_render(inputs, measures):
    a1, values, _ = inputs
    style.apply()
    corr = a_synthesis.correlation_matrix(measures, figures.CORRELATION_KEYS, n_boot=100)
    profile = a_synthesis.dataset_profile(values, a2_tables()["mode_effects"],
                                          a_synthesis.dataset_names(a1["output_shape"]))
    assert len(profile) == 18 and profile.wording_excess.notna().all()
    matrix = a_synthesis.quality_matrix(values, profile, figures.model_order(measures))
    assert matrix.shape == (18, len(measures))
    produced = [*figures.model_fingerprint(measures), *figures.measure_correlations(corr, measures),
                *model_map.decision_model_map(measures), *figures.dataset_model_quality(matrix, profile)]
    assert [name for _, name, _ in produced] == ["model_fingerprint", "measure_correlations",
                                                 "decision_model_map", "dataset_model_quality"]
    for fig, _, caption in produced:
        fig.canvas.draw()
        width, height = fig.get_size_inches()
        assert width == style.WIDTH_FULL and height <= style.MAX_HEIGHT + 1e-9
        assert caption and "significant" not in caption.lower()
        plt.close(fig)

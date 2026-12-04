"""Synthetic fixtures test pairing/plots only; never written as research results."""

import pandas as pd
import pytest

from decisionlift.evaluations.B.representation_views import decision_vs_embedding
from decisionlift.evaluations.common.design import pca_grid
from decisionlift.reporting import style
from decisionlift.reporting.decision_comparison import LABELS
from decisionlift.reporting.paired import MODES


def fixture_folds():
    rows = []
    for dataset in range(3):
        for fold in range(5):
            base = dict(dataset_id=f"dataset{dataset}", task_type="binary_classification",
                        model_id="catboost", checkpoint_id="same", split_id=f"split{dataset}",
                        outer_fold=fold, metric="roc_auc", inference_status="prespecified")
            for i, provider in enumerate(LABELS):
                for j, mode in enumerate(MODES):
                    rows.append(dict(base, phase="B1", provider=provider, feature_set=mode,
                                     arm_id=f"{dataset}/{provider}/{mode}", comparison_id=f"{provider}/{mode}",
                                     value=0.65 + 0.013*i + 0.01*j + 0.005*dataset, encoder=None, pca_scope=None, pca_components=None))
            for scope, width in pca_grid():
                rows.append(dict(base, phase="B2", provider=None, feature_set="non_text_plus_frozen_e5",
                                 arm_id=f"{dataset}/e5/{scope}/{width}", comparison_id=f"e5/{scope}/{width}",
                                 value=0.70 + width/6000, encoder="e5_small_v2", pca_scope=scope, pca_components=width))
    return pd.DataFrame(rows)


def fixture_paired():
    rows = fixture_folds().query("phase == 'B1'").copy()
    rows["reference"] = "non_text"
    rows["reference_value"] = 0.66
    rows["difference"] = rows.value - rows.reference_value
    cohorts = []
    for i, cohort in enumerate(style.COHORT_COLORS):
        group = rows.copy()
        group["metric"] = f"text.{cohort}.roc_auc"
        group["difference"] -= i * 0.02
        cohorts.append(group)
    return pd.concat([rows, *cohorts], ignore_index=True)


def test_direct_pairing_does_not_select_winners_and_never_crosses_splits():
    folds = fixture_folds()
    paired = decision_vs_embedding(folds)
    assert len(paired) == 3 * 5 * len(LABELS) * len(MODES) * len(pca_grid())
    assert (paired.difference == paired.value - paired.reference_value).all()
    bad = folds.copy()
    bad.loc[bad.phase.eq("B2"), "checkpoint_id"] = "different"
    assert decision_vs_embedding(bad).empty
    bad = folds.copy()
    bad.loc[bad.phase.eq("B2"), "split_id"] += "different"
    assert decision_vs_embedding(bad).empty
    incomplete = folds[~(folds.encoder.notna() & folds.outer_fold.eq(4))]
    assert decision_vs_embedding(incomplete).empty
    undefined = folds.copy()
    undefined.loc[undefined.encoder.notna() & undefined.outer_fold.eq(4), "value"] = float("nan")
    assert decision_vs_embedding(undefined).empty
    with pytest.raises(ValueError, match="Multiple"):
        decision_vs_embedding(pd.concat([folds, folds.iloc[[0]]]))


def test_tar_contrasts_retain_split_pairing_and_exclude_incomplete_folds():
    from decisionlift.evaluations.B.representation_views import tar_vs_frozen
    source = fixture_folds()
    adapted = source[source.phase.eq("B2")].copy()
    adapted["phase"] = "B3"
    adapted["feature_set"] = "non_text_plus_tar"
    adapted["encoder"] = "e5_small_v2_tar"
    adapted["arm_id"] += "/tar"
    adapted["comparison_id"] += "/tar"
    adapted["value"] += .02
    paired = tar_vs_frozen(pd.concat([source, adapted]))
    assert len(paired) == 3 * 5 * 2
    assert (paired.difference - .02).abs().max() < 1e-12
    assert len(decision_vs_embedding(pd.concat([source, adapted]), phase="B3")) == 3 * 5 * len(LABELS) * len(MODES) * len(pca_grid())
    wrong = adapted.copy()
    wrong["split_id"] += "different"
    assert tar_vs_frozen(pd.concat([source, wrong])).empty
    partial = adapted[adapted.outer_fold.ne(4)]
    assert tar_vs_frozen(pd.concat([source, partial])).empty
    with pytest.raises(ValueError, match="Multiple"):
        tar_vs_frozen(pd.concat([source, adapted, adapted]))

    # B2 also contains decision+embedding arms and B3 includes supervised probes.
    hybrid = source[source.phase.eq("B2")].copy()
    hybrid["feature_set"] = "non_text_plus_both_plus_frozen_e5"
    hybrid["arm_id"] += "/hybrid"
    probe = adapted.copy()
    probe["feature_set"] = "non_text_plus_supervised_probe"
    probe["arm_id"] += "/probe"
    all_arms = pd.concat([source, hybrid, adapted, probe])
    assert len(tar_vs_frozen(all_arms)) == len(paired)
    assert len(decision_vs_embedding(all_arms)) == len(decision_vs_embedding(source))


def test_contrasts_require_the_five_registered_finite_folds():
    folds = fixture_folds()
    folds.loc[folds.encoder.notna() & folds.outer_fold.eq(4), "value"] = float("inf")
    assert decision_vs_embedding(folds).empty
    folds.loc[folds.outer_fold.eq(4), "outer_fold"] = 5
    with pytest.raises(ValueError, match="outer folds"):
        decision_vs_embedding(folds)

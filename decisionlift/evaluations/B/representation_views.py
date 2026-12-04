"""Descriptive contrasts of complete saved arms; no tuning or winner selection."""

import numpy as np
import pandas as pd

from decisionlift.evaluations.common.design import pca_grid
from decisionlift.evaluations.common.endpoints import HEADLINES
from decisionlift.evaluations.common.features import EMBEDDING_BASELINE
from decisionlift.evaluations.common.gains import validate_outer_folds

PAIR_KEYS = ["dataset_id", "task_type", "model_id", "checkpoint_id", "split_id", "outer_fold", "metric"]
MODES = ["non_text_plus_joint", "non_text_plus_per_column", "non_text_plus_both"]


def _complete_headlines(folds, phases):
    chosen = folds[folds.phase.isin(phases) & folds.metric.eq(folds.task_type.map(HEADLINES))]
    validate_outer_folds(chosen.outer_fold)
    if chosen.duplicated(["arm_id", "outer_fold"]).any():
        raise ValueError("Multiple headline records for one arm and fold; select one campaign")
    complete = np.isfinite(chosen.value).groupby(chosen.arm_id, observed=True).sum()
    return chosen[chosen.arm_id.isin(complete[complete.eq(5)].index)]


def decision_vs_embedding(folds, phase="B2"):
    """Pair every recipe for the three displayed descriptive metrics, without ranking.

    All other metrics remain in collect()'s tables. Avoid a cartesian expansion of
    timings, cohort counts and every logged metric in a local plotting notebook.
    """
    if folds.empty:
        return pd.DataFrame()
    chosen = _complete_headlines(folds, ("B1", phase))
    decisions = chosen[chosen.phase.eq("B1") & chosen.feature_set.isin(MODES)]
    embedding_feature_set = {"B2": EMBEDDING_BASELINE, "B3": "non_text_plus_tar"}[phase]
    embeddings = chosen[chosen.phase.eq(phase) & chosen.feature_set.eq(embedding_feature_set)
                        & chosen.encoder.notna()]
    embedding_recipe = pd.MultiIndex.from_frame(embeddings[["pca_scope", "pca_components"]])
    embeddings = embeddings[embedding_recipe.isin(pca_grid())]
    if decisions.empty or embeddings.empty:
        return pd.DataFrame()
    pair_keys = PAIR_KEYS + (["pairing_identity"] if "pairing_identity" in folds else [])
    for table in (decisions, embeddings):
        if table.duplicated(pair_keys + ["comparison_id"]).any():
            raise ValueError("Multiple recipes/records for a contrast; select one campaign")
    other = embeddings[pair_keys + ["arm_id", "comparison_id", "encoder", "pca_scope", "pca_components", "value"]]
    other = other.rename(columns={"arm_id": "embedding_arm_id", "comparison_id": "embedding_comparison_id", "value": "reference_value"})
    # Cartesian product is intentional ONLY within the exact pair keys. All recipe
    # dimensions stay explicit; no best-performing recipe is selected or averaged away.
    result = decisions.drop(columns=["encoder", "pca_scope", "pca_components"]).merge(other, on=pair_keys, how="inner")
    result["difference"] = result.value - result.reference_value
    result["reference"] = "matched_embedding_recipe"
    return result


def measured_extraction():
    """Read finalized, all-stage extraction summaries separately from pilots and predictions.

    For inference compute including interrupted runs, use study_audit.inference_timings.

    No hardware-normalized price is invented. Reports retain run/hardware identity;
    partial runs are not automatically joined to a completed feature artifact.
    """
    import json

    from decisionlift.core.utils import paths

    rows = []
    for file in sorted((paths.manifests_dir("feature_creation") / "timings").glob("*.json")):
        report = json.loads(file.read_text(encoding="utf-8"))
        for stage in report.get("stages", []):
            rows.append({"run_id": report["run_id"], "extractor": report["name"],
                         "context": json.dumps(report.get("context", {}), sort_keys=True),
                         **stage, "source": str(file)})
    return pd.DataFrame(rows)


def tar_vs_frozen(folds):
    """Prespecified same-E5 and PCA comparison; input policies are not identical."""
    if folds.empty:
        return pd.DataFrame()
    chosen = _complete_headlines(folds, ("B2", "B3"))
    keys = PAIR_KEYS + (["pairing_identity"] if "pairing_identity" in folds else []) + ["pca_scope", "pca_components"]
    tar = chosen[chosen.phase.eq("B3") & chosen.feature_set.eq("non_text_plus_tar")
                 & chosen.encoder.eq("e5_small_v2_tar")]
    frozen = chosen[chosen.phase.eq("B2") & chosen.feature_set.eq(EMBEDDING_BASELINE)
                    & chosen.encoder.eq("e5_small_v2")]
    if tar.empty or frozen.empty:
        return pd.DataFrame()
    if tar.duplicated(keys).any() or frozen.duplicated(keys).any():
        raise ValueError("Multiple TAR/frozen campaigns match a comparison")
    result = tar.merge(frozen[keys + ["value"]].rename(columns={"value": "reference_value"}),
                       on=keys, how="inner", validate="one_to_one")
    result["difference"] = result.value - result.reference_value
    result["reference"] = "frozen_e5_small_same_pca"
    return result

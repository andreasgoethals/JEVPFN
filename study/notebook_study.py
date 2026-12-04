"""Read-only, phase-specific notebook tables; planned work is never predictive evidence."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from decisionlift.core.registry import load_catalog
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import load_yaml
from decisionlift.evaluations.common.campaign import benchmark_plan
from decisionlift.evaluations.common.endpoints import HEADLINES
from decisionlift.evaluations.common.features import DECISION_FEATURE_SETS
from decisionlift.evaluations.common.gains import validate_outer_folds

RECIPE = ["phase", "dataset_id", "model_id", "feature_set", "provider", "encoder",
          "pca_scope", "pca_components", "view"]
IDENTITY = ["arm_id", "phase", "dataset_id", "task_type", "model_id", "checkpoint_id",
            "feature_set", "provider", "encoder", "pca_scope", "pca_components", "split_id"]


def planned_coverage(folds, phase):
    plan = pd.DataFrame(benchmark_plan())
    plan = plan[plan.phase.eq(phase)].rename(columns={"model": "model_id"}).copy()
    for name in RECIPE:
        if name not in plan:
            plan[name] = None
    plan = plan[RECIPE].copy()
    plan["view"] = plan["view"].fillna("main")
    plan["complete"] = False
    if not folds.empty:
        observed = folds[folds.phase.isin(plan.phase.unique()) & folds.metric.eq(folds.task_type.map(HEADLINES))]
        observed = observed.copy()
        if "view" not in observed:
            observed["view"] = "main"
        observed["view"] = observed["view"].fillna("main")
        validate_outer_folds(observed.outer_fold)
        if observed.duplicated(["arm_id", "outer_fold"]).any():
            raise ValueError("Duplicate headline record within a fold")
        observed["defined"] = np.isfinite(observed.value.to_numpy(dtype=float, na_value=np.nan))
        by_arm = observed.groupby(RECIPE + ["arm_id"], dropna=False).agg(
            outer_folds=("outer_fold", "nunique"), defined_folds=("defined", "sum")
        ).reset_index()
        if by_arm.duplicated(RECIPE).any():
            raise ValueError("Multiple campaigns match a planned recipe; select one campaign")
        # groupby turns all-null object keys into floats. Match nullable recipe
        # fields explicitly instead of making completion depend on pandas dtypes.
        for name in RECIPE:
            if name == "pca_components":
                plan[name] = pd.to_numeric(plan[name], errors="raise").astype(float)
                by_arm[name] = pd.to_numeric(by_arm[name], errors="raise").astype(float)
            else:
                plan[name] = plan[name].astype("string")
                by_arm[name] = by_arm[name].astype("string")
        plan = plan.drop(columns="complete").merge(by_arm, on=RECIPE, how="left", validate="many_to_one")
        plan["complete"] = plan.outer_folds.eq(5) & plan.defined_folds.eq(5)
    return plan.groupby(["dataset_id", "model_id"], dropna=False).agg(
        planned=("complete", "size"), completed=("complete", "sum")
    ).reset_index()


def headline_summary(folds):
    if folds.empty:
        return pd.DataFrame(columns=IDENTITY + ["metric", "mean", "descriptive_fold_sd", "defined_folds"])
    table = folds[folds.metric.eq(folds.task_type.map(HEADLINES))]
    validate_outer_folds(table.outer_fold)
    if table.duplicated(["arm_id", "outer_fold", "metric"]).any():
        raise ValueError("Duplicate headline record within a fold")
    finite = np.isfinite(table.value.to_numpy(dtype=float, na_value=np.nan))
    return table.loc[finite].groupby(IDENTITY + ["metric"], dropna=False, observed=True).value.agg(
        mean="mean", descriptive_fold_sd="std", defined_folds="count"
    ).reset_index().loc[lambda x: x.defined_folds.eq(5)]


def artifact_coverage():
    from decisionlift.core.registry import selected_entries
    from decisionlift.features.stores.portable_features import notebook_inventory

    main = load_yaml("B1")
    rows = []
    for entry in selected_entries(load_catalog(), main):
        inventory = notebook_inventory(entry["id"])
        for provider in main["candidate_extractors"]:
            selected = inventory[inventory.provider.eq(provider)]
            rows.append({"dataset_id": entry["id"], "model_id": provider, "planned": 2,
                         "completed": selected.representation.nunique()})
    return pd.DataFrame(rows)


def burden_table(folds, phases):
    if folds.empty:
        return pd.DataFrame()
    wanted = ["seconds.fit", "seconds.predict", "columns.representation"]
    table = folds[folds.phase.isin(phases) & folds.metric.isin(wanted)]
    # Timings from folds that shared a device with other fits are not burden measures;
    # a configuration then lacks five exclusive folds and is left out below.
    shared = folds[folds.metric.eq("resources.device_workers") & folds.value.gt(1)]
    if not shared.empty and not table.empty:
        keys = IDENTITY + ["outer_fold"]
        flagged = table.merge(shared[keys].drop_duplicates(), on=keys, how="left", indicator=True)
        table = table[~(flagged["_merge"].eq("both").to_numpy()
                        & table.metric.str.startswith("seconds.").to_numpy())]
    if table.empty:
        return pd.DataFrame()
    means = table.groupby(IDENTITY + ["metric"], dropna=False).value.agg(mean="mean", n="count").reset_index()
    means = means[means.n.eq(5)]
    return means.pivot(index=IDENTITY, columns="metric", values="mean").reset_index()


def cross_system_contrasts(folds):
    """Every fixed representation versus each native system; descriptive, no winner."""
    if folds.empty:
        return pd.DataFrame()
    data = folds[folds.metric.eq(folds.task_type.map(HEADLINES))].copy()
    counts = data.groupby("arm_id").value.count()
    data = data[data.arm_id.isin(counts[counts.eq(5)].index)]
    keys = ["dataset_id", "task_type", "split_id", "outer_fold", "metric"]
    native = data[data.phase.eq("B4") & data.feature_set.eq("original_features")]
    other = data[(data.phase.eq("B1") & data.feature_set.isin(DECISION_FEATURE_SETS))
                 | data.phase.isin(["B2", "B3"])]
    if native.empty or other.empty:
        return pd.DataFrame()
    if native.duplicated(keys + ["model_id"]).any():
        raise ValueError("Multiple native reference recipes; select one campaign")
    matched = other.merge(native[keys + ["model_id", "checkpoint_id", "value"]].rename(
        columns={"model_id": "reference_model", "checkpoint_id": "reference_checkpoint",
                 "value": "reference_value"}), on=keys, how="inner", validate="many_to_many")
    matched["difference"] = matched.value - matched.reference_value
    matched["family"] = matched.phase.map({"B1": "Decision", "B2": "Embedding", "B3": "TAR"})
    matched.loc[matched.feature_set.eq("non_text"), "family"] = "Non-text"
    return matched




def contrast_summary(table):
    """Small complete-dataset rollups, retaining recipe/cohort identities, no selection."""
    if table.empty:
        return pd.DataFrame()
    names = ["model_id", "checkpoint_id", "task_type", "provider", "feature_set", "encoder", "pca_scope",
             "pca_components", "reference_model", "reference", "comparison_id",
             "reference_checkpoint", "embedding_comparison_id", "metric"]
    keys = [k for k in names if k in table]
    means = table.groupby(keys + ["dataset_id", "split_id"], dropna=False).agg(
        effect=("difference", "mean"), defined=("difference", "count"), folds=("outer_fold", "nunique")
    ).reset_index()
    means = means[means.defined.eq(5) & means.folds.eq(5)]
    if means.empty:
        return pd.DataFrame()
    if means.duplicated(keys + ["dataset_id"]).any():
        raise ValueError("Multiple splits match a comparison; select one campaign")
    return means.groupby(keys, dropna=False).agg(
        mean_difference=("effect", "mean"), median_difference=("effect", "median"),
        datasets=("dataset_id", "nunique"), dataset_ids=("dataset_id", lambda v: ", ".join(sorted(v)))
    ).reset_index()


def predictor_evidence(*, cohort="open_weight"):
    from decisionlift.core.utils.serialization import digest
    from decisionlift.evaluations.common.acceptance import evaluation_identity
    from decisionlift.evaluations.common.qualification import profile_plan

    current = evaluation_identity()
    catalog = load_yaml("B1/models")["models"]
    folder = paths.phase_path("B0", "manifests")
    required = profile_plan(cohort=cohort)
    profiles = {}
    for path in folder.glob("profile_*.json"):
        body = json.loads(path.read_text(encoding="utf-8"))
        if body.get("evaluation_identity") == current and body.get("status") == "full_fold_profile_passed":
            profiles[digest(body["arm"])] = body
    rows = []
    for model in (*load_yaml("B1")["candidate_models"],
                  *load_yaml("B4")["candidate_models"]):
        reports = []
        for filename in folder.glob(f"predictor_{model}_*.json"):
            body = json.loads(filename.read_text(encoding="utf-8"))
            reports.append((filename, body))
        matching = [(p, b) for p, b in reports if b.get("evaluation_identity") == current]
        chosen = max(matching or reports, key=lambda r: r[0].stat().st_mtime_ns) if reports else (None, {})
        path, body = chosen
        needed = {digest(arm) for arm in required if arm["model"] == model}
        passed = sum(
            key in profiles and profiles[key].get("runtime_identity") == body.get("runtime_identity")
            for key in needed
        )
        rows.append({
            "model": model,
            "decision_cohort": cohort,
            "configured_packages": json.dumps(catalog[model]["runtime"]["packages"]),
            "contract_status": body.get("status", "not found locally"),
            "current_evaluation_identity": body.get("evaluation_identity") == current if body else None,
            "contract_passed": bool(matching) and body.get("status") == "predictor_contracts_passed_requires_full_fold_profile",
            "profiles_passed": passed,
            "profiles_required": len(needed),
            "full_fold_profile": bool(needed) and passed == len(needed),
            "source": str(path) if path else None,
        })
    return pd.DataFrame(rows)


def profile_evidence(predictors=None, profiles=None, plan=None, *, cohort="open_weight"):
    """B0 full-fold profiles per predictor and arm family: required versus passed.

    A profile passes when a ``full_fold_profile_passed`` record for the current evaluation
    identity and the predictor's contract runtime exists locally. The Kumo override profile
    (the widest Kumo arm, widened beyond 500 columns) is its own column.
    """
    from decisionlift.core.utils.serialization import digest
    from decisionlift.evaluations.common.acceptance import evaluation_identity
    from decisionlift.evaluations.common.qualification import kumo_override_arm, profile_plan
    from study.study_audit import FEATURE_FAMILY

    plan = profile_plan(cohort=cohort) if plan is None else plan
    predictors = predictor_evidence(cohort=cohort) if predictors is None else predictors
    if profiles is None:
        current = evaluation_identity()
        folder = paths.phase_path("B0", "manifests")
        profiles = {}
        for path in folder.glob("profile_*.json"):
            body = json.loads(path.read_text(encoding="utf-8"))
            if body.get("evaluation_identity") == current and body.get("status") == "full_fold_profile_passed":
                profiles[digest(body["arm"])] = body
    runtimes = {}
    for row in predictors.itertuples():
        if row.source and row.contract_passed:
            runtimes[row.model] = json.loads(Path(row.source).read_text(encoding="utf-8")).get("runtime_identity")
    override = kumo_override_arm(plan)
    override_key = digest(override) if override else None
    rows = []
    for arm in plan:
        key = digest(arm)
        family = FEATURE_FAMILY.get(arm["feature_set"], arm["feature_set"])
        if arm.get("phase") == "B5":
            family = "training size"
        if key == override_key:
            family = "Kumo override"
        found = profiles.get(key)
        rows.append({"model": arm["model"], "family": family, "dataset_id": arm["dataset_id"],
                     "passed": bool(found) and arm["model"] in runtimes
                     and found.get("runtime_identity") == runtimes[arm["model"]]})
    table = pd.DataFrame(rows)
    return table.groupby(["model", "family"], as_index=False).agg(
        required=("passed", "size"), passed=("passed", "sum"))

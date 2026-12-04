"""Derived Group B tables for the B notebooks' figures (descriptive; nothing is fitted here).

Every function reads the tables of one `benchmark_export` ZIP (or several) and returns a tidy
frame that one figure in `decisionlift/reporting/` draws. No result selects a winner: decision models
enter either one by one or as the per-dataset median over the whole configured roster
(`benchmark_export.decision_roster`). Units follow `group_b`: raw gains stay inside one task
family (classification: ROC-AUC or macro AUC; regression: R^2) and only the headroom share is
pooled over all 18 datasets. Dataset intervals resample datasets (percentile bootstrap);
fold-level win rates use `fold_wins` (dataset-cluster bootstrap), with each predictor's five
folds as separate cells of the same dataset when predictors are pooled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from decisionlift.evaluations.common import gains as group_b

MODES = ("per_column", "joint", "both")
N_BOOT = group_b.N_BOOT
SEED = group_b.SEED
WIN_RESAMPLES = 2000
#: Arm order of every Group B figure: no text, decision, frozen, label-trained, native.
FAMILY_ORDER = ("baseline", "structured", "decision", "decision+frozen", "decision+tar", "frozen", "probe",
                "tar", "native")


def with_family(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(task_family=frame.task_type.map(group_b.task_family))


def decision_rows(gains: pd.DataFrame, *, family="decision") -> pd.DataFrame:
    """Single-model decision rows (no median rows) with `mode` and `provider` columns."""
    data = gains[gains.family.eq(family) & ~gains.representation.str.endswith("/median")].copy()
    parts = data.representation.str.split("/")
    data["mode"], data["provider"] = parts.str[1], parts.str[2]
    return data


def text_column_counts() -> dict[str, int]:
    """Text columns per selected dataset (catalog metadata; label-free)."""
    from decisionlift.core.registry import load_catalog, selected_entries
    from decisionlift.core.utils.config import load_yaml

    return {e["id"]: int(e["paper_summary"]["text_columns"])
            for e in selected_entries(load_catalog(), load_yaml("B1"))}


def dataset_rows() -> dict[str, int]:
    """Rows per selected dataset (catalog metadata)."""
    from decisionlift.core.registry import load_catalog, selected_entries
    from decisionlift.core.utils.config import load_yaml

    return {e["id"]: int(e["paper_summary"]["rows"])
            for e in selected_entries(load_catalog(), load_yaml("B1"))}


def _spread(frame, keys, outcome):
    """Median over predictors with the predictor range (min, max)."""
    return with_family(frame).groupby([*keys, "task_type", "task_family"], as_index=False).agg(
        value=(outcome, "median"), low=(outcome, "min"), high=(outcome, "max"),
        predictors=("model_id", "nunique"))


# ----------------------------------------------------------------------- B1: per model


def model_gains(gains: pd.DataFrame, *, roster, outcome="raw_gain", modes=MODES) -> pd.DataFrame:
    """Per dataset x decision model x view: median gain over predictors and its range."""
    data = decision_rows(gains)
    data = data[data.provider.isin(roster) & data["mode"].isin(modes)]
    return _spread(data, ["dataset_id", "provider", "mode"], outcome)


def median_model_gains(medians: pd.DataFrame, *, outcome="raw_gain") -> pd.DataFrame:
    """Per dataset x view: the median decision model's gain, median over predictors, range."""
    data = medians[medians.representation.str.startswith("decision/")].copy()
    data["mode"] = data.representation.str.split("/").str[1]
    return _spread(data, ["dataset_id", "mode"], outcome)


def _bootstrap(values, *, n_boot=N_BOOT, seed=SEED, statistic=np.mean):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return np.nan, np.nan
    draws = np.random.default_rng(seed).integers(0, len(values), (n_boot, len(values)))
    stats = statistic(values[draws], axis=1)
    return float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))


def model_ranks(gains: pd.DataFrame, *, roster, mode="both", outcome="raw_gain", n_boot=N_BOOT,
                seed=SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank of every decision model within each dataset (1 = largest gain).

    Ranks are taken within dataset x predictor (ties share the mean rank) over cells where the
    whole roster is present, then averaged over predictors. Returns (per dataset ranks, per
    model mean rank over datasets with a dataset-bootstrap 95% interval).
    """
    data = decision_rows(gains)
    data = data[data["mode"].eq(mode) & data.provider.isin(roster)]
    if data.empty:
        return pd.DataFrame(), pd.DataFrame()
    complete = data.groupby(["dataset_id", "model_id"]).provider.transform("nunique").eq(len(set(roster)))
    data = data[complete].copy()
    data["rank"] = data.groupby(["dataset_id", "model_id"])[outcome].rank(ascending=False, method="average")
    per = with_family(data).groupby(["dataset_id", "task_type", "task_family", "provider"],
                                    as_index=False).agg(rank=("rank", "mean"),
                                                        predictors=("model_id", "nunique"))
    rows = []
    for provider, group in per.groupby("provider"):
        low, high = _bootstrap(group["rank"], n_boot=n_boot, seed=seed)
        rows.append({"provider": provider, "mean_rank": float(group["rank"].mean()),
                     "median_rank": float(group["rank"].median()), "rank_ci_low": low,
                     "rank_ci_high": high, "datasets": int(group.dataset_id.nunique())})
    summary = pd.DataFrame(rows).sort_values(["mean_rank", "provider"]).reset_index(drop=True)
    return per, summary


def predictor_rank_agreement(gains: pd.DataFrame, *, roster, mode="both", outcome="raw_gain"):
    """Kendall tau_b between predictors of the decision-model ranking (mean within-dataset rank).

    Returns a long table (predictor_a, predictor_b, tau_b, models) over complete roster cells.
    """
    from scipy.stats import kendalltau

    data = decision_rows(gains)
    data = data[data["mode"].eq(mode) & data.provider.isin(roster)].copy()
    if data.empty:
        return pd.DataFrame(columns=["predictor_a", "predictor_b", "tau_b", "models", "datasets"])
    complete = data.groupby(["dataset_id", "model_id"]).provider.transform("nunique").eq(len(set(roster)))
    data = data[complete].copy()
    data["rank"] = data.groupby(["dataset_id", "model_id"])[outcome].rank(ascending=False, method="average")
    # Only datasets every predictor ranked, so all predictors rank on the same datasets.
    shared = data.groupby("dataset_id").model_id.nunique()
    data = data[data.dataset_id.isin(shared[shared.eq(data.model_id.nunique())].index)]
    table = data.pivot_table(index="provider", columns="model_id", values="rank", aggfunc="mean")
    rows = []
    for a in table.columns:
        for b in table.columns:
            tau = kendalltau(table[a], table[b]).statistic if a != b else 1.0
            rows.append({"predictor_a": a, "predictor_b": b, "tau_b": float(tau),
                         "models": len(table), "datasets": int(data.dataset_id.nunique())})
    return pd.DataFrame(rows)


def view_contrasts(gains: pd.DataFrame, *, roster, text_columns: dict) -> pd.DataFrame:
    """Per dataset x decision model: joint - per column and both - per column (raw gain, median
    over predictors of the fold-mean difference). Only datasets with >= 2 text columns; with
    one text column the three views are the same block by construction."""
    data = decision_rows(gains)
    data = data[data.provider.isin(roster)]
    data = data[data.dataset_id.map(text_columns).fillna(0).ge(2)]
    if data.empty:
        return pd.DataFrame()
    wide = data.pivot_table(index=["dataset_id", "task_type", "model_id", "provider"], columns="mode",
                            values="raw_gain").reset_index()
    parts = []
    for view in ("joint", "both"):
        if view in wide and "per_column" in wide:
            parts.append(wide.assign(contrast=f"{view}_minus_per_column",
                                     difference=wide[view] - wide["per_column"]))
    if not parts:
        return pd.DataFrame()
    long = pd.concat(parts, ignore_index=True).dropna(subset=["difference"])
    return _spread(long, ["dataset_id", "provider", "contrast"], "difference")


# ----------------------------------------------------------------- fold-level win rates


def fold_long(folds: pd.DataFrame) -> pd.DataFrame:
    """Headline fold scores with a representation label (categories made plain)."""
    return group_b.headline(folds)


def median_fold_scores(head: pd.DataFrame, *, roster, modes=MODES, family="decision") -> pd.DataFrame:
    """Fold-level score of the median decision model: per dataset x predictor x fold, the median
    over ALL roster models' fold scores (cells lacking any roster model are dropped)."""
    data = head[head.representation.str.startswith(f"{family}/")].copy()
    parts = data.representation.str.split("/")
    data["mode"], data["provider"] = parts.str[1], parts.str[2]
    data = data[data.provider.isin(roster) & data["mode"].isin(modes)]
    if data.empty:
        return data
    keys = ["dataset_id", "task_type", "model_id", "checkpoint_id", "split_id", "outer_fold", "mode"]
    group_b.validate_fold_identities(data)
    if "pairing_identity" in data:
        keys.append("pairing_identity")
    if data.duplicated([*keys, "provider"]).any():
        raise ValueError("Duplicate decision-model score within a fold")
    data["value"] = data.value.where(np.isfinite(data.value.to_numpy(float)))
    out = data.groupby(keys, as_index=False).agg(value=("value", "median"), models=("value", "count"))
    out = out[out.models.eq(len(set(roster)))]
    out["representation"] = f"{family}/" + out["mode"] + "/median"
    return out.drop(columns=["mode", "models"])


def _scores(head, learners, *, model=None):
    """Long (dataset, cell, learner, score) frame; pooled predictors become separate cells."""
    data = head[head.representation.isin(learners)]
    if model is not None:
        data = data[data.model_id.eq(model)]
    group_b.validate_fold_identities(data)
    return pd.DataFrame({"dataset_id": data.dataset_id.astype(str),
                         "outer_fold": data.model_id.astype(str) + ":" + data.outer_fold.astype(str),
                         "learner": data.representation, "score": data.value.astype(float)})


def fold_win_rates(head: pd.DataFrame, learners, *, versus="baseline", by_predictor=True,
                   resamples=WIN_RESAMPLES, seed=0) -> pd.DataFrame:
    """Fold-level win rate of each learner against `versus` (higher headline = better).

    One row per learner and predictor (``model_id``) and one pooled row (``model_id = "all"``)
    whose cells are dataset x predictor x fold; every interval resamples datasets.
    """
    from decisionlift.evaluations.B import fold_wins

    rows = []
    models = sorted(set(head.model_id)) if by_predictor else []
    for model in [*models, None]:
        frame = _scores(head, [*learners, versus], model=model)
        for learner in learners:
            if learner not in set(frame.learner) or versus not in set(frame.learner):
                continue
            try:
                result = fold_wins.fold_win_rate(frame, learner=learner, versus=versus,
                                                 higher_is_better=True, resamples=resamples, seed=seed)
            except ValueError as error:
                if not str(error).startswith("No complete (dataset, fold) cell"):
                    raise
                continue
            rows.append({"model_id": model or "all", **result})
    return pd.DataFrame(rows)


def pairwise_win_rates(head: pd.DataFrame, learners, *, resamples=WIN_RESAMPLES, seed=0) -> pd.DataFrame:
    """Fold-level win rate of every ordered learner pair, pooled over predictors."""
    from decisionlift.evaluations.B import fold_wins

    frame = _scores(head, learners)
    rows = []
    for a in learners:
        for b in learners:
            if a == b or not {a, b} <= set(frame.learner):
                continue
            try:
                rows.append(fold_wins.fold_win_rate(frame, learner=a, versus=b, higher_is_better=True,
                                                    resamples=resamples, seed=seed))
            except ValueError as error:
                if not str(error).startswith("No complete (dataset, fold) cell"):
                    raise
    return pd.DataFrame(rows)


def model_pama(head: pd.DataFrame, *, roster, mode="both", resamples=WIN_RESAMPLES, seed=0) -> pd.DataFrame:
    """PAMA over the decision models of one view, cells = dataset x predictor x fold."""
    from decisionlift.evaluations.B import fold_wins

    learners = [f"decision/{mode}/{p}" for p in roster]
    frame = _scores(head, learners)
    if frame.empty:
        return pd.DataFrame()
    if set(frame.learner) != set(learners) or len(learners) < 2:
        return pd.DataFrame()
    try:
        table = fold_wins.pama(frame, higher_is_better=True, learners=learners, resamples=resamples, seed=seed)
    except ValueError as error:
        if str(error).startswith("No complete (dataset, fold) cell"):
            return pd.DataFrame()
        raise
    return table.assign(provider=table.learner.str.split("/").str[2])


# --------------------------------------------------------------------- B2: paired views


def combined_gains(frames: dict) -> pd.DataFrame:
    """Single-arm dataset gains plus the median-over-models rows of one export."""
    parts = [frames.get("dataset_gains"), frames.get("median_gains")]
    parts = [p for p in parts if p is not None and not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def paired_gains(gains: pd.DataFrame, *, x, y, outcome="raw_gain") -> pd.DataFrame:
    """Per dataset: arm `y` against arm `x` (median over predictors, with predictor ranges),
    pairing the two arms within each predictor first."""
    keep = gains[gains.representation.isin([x, y])]
    wide = keep.pivot_table(index=["dataset_id", "task_type", "model_id"], columns="representation",
                            values=outcome).reset_index()
    if x not in wide or y not in wide:
        return pd.DataFrame()
    wide = wide.dropna(subset=[x, y])
    out = with_family(wide).groupby(["dataset_id", "task_type", "task_family"], as_index=False).agg(
        x=(x, "median"), x_low=(x, "min"), x_high=(x, "max"),
        y=(y, "median"), y_low=(y, "min"), y_high=(y, "max"), predictors=("model_id", "nunique"))
    return out.assign(x_representation=x, y_representation=y)


def arm_widths(folds: pd.DataFrame, *, roster) -> pd.DataFrame:
    """Added representation columns per dataset and arm (median over predictors and folds);
    median-model rows take the median width over the roster."""
    data = folds[folds.metric.astype(str).eq("columns.representation")]
    if data.empty:
        return pd.DataFrame(columns=["dataset_id", "representation", "columns"])
    data = data.astype({c: object for c in data.columns if isinstance(data[c].dtype, pd.CategoricalDtype)})
    data = data.assign(representation=[group_b.representation(r) for r in data.to_dict("records")])
    widths = data.groupby(["dataset_id", "representation"], as_index=False).value.median()
    widths = widths.rename(columns={"value": "columns"})
    medians = []
    for family in group_b.DECISION_FAMILIES:
        part = widths[widths.representation.str.startswith(f"{family}/")].copy()
        if part.empty:
            continue
        bits = part.representation.str.split("/")
        part = part[bits.str[2].isin(roster)]
        part["representation"] = family + "/" + bits.str[1] + "/median"
        grouped = part.groupby(["dataset_id", "representation"], as_index=False).agg(
            columns=("columns", "median"), providers=("columns", "count"))
        medians.append(grouped[grouped.providers.eq(len(roster))].drop(columns="providers"))
    return pd.concat([widths, *medians], ignore_index=True)


def compactness(gains: pd.DataFrame, widths: pd.DataFrame, representations, *, outcome="raw_gain"):
    """Per dataset x arm: median gain over predictors against the number of added columns."""
    data = gains[gains.representation.isin(representations)]
    if data.empty or widths.empty:
        return pd.DataFrame()
    out = _spread(data, ["dataset_id", "representation"], outcome)
    return out.merge(widths, on=["dataset_id", "representation"], how="inner")


def family_summaries(gains: pd.DataFrame, representations, *, n_boot=N_BOOT) -> pd.DataFrame:
    """Raw gain per task family (`summarize_by_family`) and the pooled headroom share
    (`summarize`, all datasets; ``task_family = "all"``), per predictor and arm."""
    data = gains[gains.representation.isin(representations)]
    if data.empty:
        return pd.DataFrame()
    by_family = group_b.summarize_by_family(data, n_boot=n_boot)
    pooled = group_b.summarize(data, n_boot=n_boot).assign(task_family="all")
    return pd.concat([by_family, pooled], ignore_index=True)


# --------------------------------------------------------------------------- B3


def headroom_table(medians: pd.DataFrame, *, representation="decision/both/median") -> pd.DataFrame:
    """Per dataset: the median model's raw gain and the baseline headroom (1 - baseline),
    median over predictors with ranges."""
    data = medians[medians.representation.eq(representation)].assign(
        headroom=lambda t: 1 - t.baseline)
    gain = _spread(data, ["dataset_id"], "raw_gain")
    room = _spread(data, ["dataset_id"], "headroom")[["dataset_id", "value", "low", "high"]]
    return gain.merge(room.rename(columns={"value": "headroom", "low": "headroom_low",
                                           "high": "headroom_high"}), on="dataset_id")


DIAGNOSTICS = ("standalone_classification_auc", "standalone_regression_spearman", "calibration_ece", "consensus_distance", "stability_excess_tv")


def model_usefulness_relations(gains: pd.DataFrame, diagnostics: pd.DataFrame, *, roster, mode="both",
                               outcome="headroom_share", n_permutations=5000, seed=SEED):
    """Per decision model: equal-dataset mean headroom share (all 18 datasets; mean over
    predictors) beside each Group A diagnostic, with Spearman rho, permutation p and one BH
    adjustment over the diagnostics shown (n = models). Returns (table, relations)."""
    data = decision_rows(gains)
    data = data[data["mode"].eq(mode) & data.provider.isin(roster)]
    if data.empty or diagnostics is None or diagnostics.empty:
        return pd.DataFrame(), pd.DataFrame()
    from decisionlift.evaluations.common.predictors import MAIN_MODELS

    # The model-level association declares a common set of 18 datasets and seven predictors.
    datasets = set(text_column_counts())
    data = data[data.dataset_id.isin(datasets) & data.model_id.isin(MAIN_MODELS)]
    if data.duplicated(["provider", "model_id", "dataset_id"]).any():
        raise ValueError("Several usefulness scores for one decision model, predictor and dataset")
    per_predictor = data.groupby(["provider", "model_id"], as_index=False).agg(
        **{outcome: (outcome, "mean")}, datasets=(outcome, "count"))
    per_predictor = per_predictor[per_predictor.datasets.eq(len(datasets))]
    complete = per_predictor.groupby("provider").model_id.transform("nunique").eq(len(MAIN_MODELS))
    per_predictor = per_predictor[complete]
    usefulness = per_predictor.groupby("provider", as_index=False).agg(
        usefulness=(outcome, "mean"), low=(outcome, "min"), high=(outcome, "max"))
    keep = ["provider", *[c for c in DIAGNOSTICS if c in diagnostics]]
    table = usefulness.merge(diagnostics[keep], on="provider", how="left")
    relations = group_b.associations(
        table[["provider", "usefulness"]].assign(group="models").rename(columns={"provider": "unit"}),
        table[keep].rename(columns={"provider": "unit"}), by=("group",), unit="unit",
        outcome="usefulness", n_permutations=n_permutations, seed=seed, min_units=5)
    return table, relations


def column_refits(importance: pd.DataFrame, *, field_types: pd.DataFrame | None = None, roster=None) -> pd.DataFrame:
    """Per dataset x text column: median over decision models and predictors of the per-column
    arm minus its refit without that column (headline units; positive = the column helps)."""
    if importance is None or importance.empty:
        return pd.DataFrame()
    from decisionlift.evaluations.common.cohorts import decision_roster

    roster = decision_roster() if roster is None else roster
    importance = importance[importance.provider.isin(roster)]
    keys = ["dataset_id", "task_type", "text_column", "model_id"]
    if importance.duplicated([*keys, "provider"]).any():
        raise ValueError("Several refits for one column and decision model")
    per = importance.groupby(keys, as_index=False).agg(
        importance=("importance", "median"), providers=("importance", "count"))
    per = per[per.providers.eq(len(roster))]
    out = _spread(per, ["dataset_id", "text_column"], "importance")
    if field_types is not None and not field_types.empty:
        types = field_types.assign(text_column=field_types.groupby("dataset_id").cumcount())
        out = out.merge(types[["dataset_id", "text_column", "field", "field_type"]],
                        on=["dataset_id", "text_column"], how="left")
    return out


#: Row cohort axes kept in B3 (novelty and prediction-shift cohorts are not part of B3).
COHORT_AXES = ("availability", "length", "baseline_entropy", "decision_confidence", "decision_agreement")


#: Decision feature sets with row cohorts and their phase: B1 views, decision + frozen (B2) and
#: decision + TAR (B3), the last two added 3 December 2026.
COHORT_FEATURES = ({fs: ("B1", "decision") for fs in group_b.MODE_LABELS}
                   | dict(group_b.COMBINED_FEATURE_SETS))


def row_cohort_cells(measured: pd.DataFrame, *, roster, headline_folds=None) -> pd.DataFrame:
    """Combine the declared models' row benefits per decision arm family, verifying their source
    arms at export (mean over the complete roster)."""
    import json

    keys = ["dataset", "task", "model", "features", "axis", "cohort"]
    columns = [*keys, "benefit", "decision_models", "family"]
    if measured.empty:
        return pd.DataFrame(columns=columns)
    phase = measured.features.map(lambda fs: COHORT_FEATURES.get(fs, (None,))[0])
    data = measured[measured.phase.eq(phase) & measured.axis.isin(COHORT_AXES)].copy()
    data["provider"] = data.representation.map(lambda rep: json.loads(rep)["provider"])
    data = data[data.provider.isin(roster)]
    if headline_folds is not None and not data.empty:
        names = {"dataset_id": "dataset", "task_type": "task", "model_id": "model", "checkpoint_id": "checkpoint",
                 "feature_set": "features", "recipe_id": "arm", "phase": "phase", "provider": "provider",
                 "split_id": "split_id", "data_identity": "data_identity"}
        expected = headline_folds[list(names)].rename(columns=names).drop_duplicates()
        observed = data[list(names.values())].drop_duplicates()
        checked = observed.merge(expected, how="left", indicator=True, validate="one_to_one")
        unmatched = checked[checked["_merge"].eq("left_only")]
        if not unmatched.empty:
            row = unmatched.iloc[0]
            raise ValueError(f"Row-benefit source differs from the benchmark folds for "
                             f"{row.dataset}/{row.model}/{row.provider}/{row.features}")
    if data.duplicated([*keys, "provider"]).any():
        raise ValueError("Several measurements for one row-benefit cohort and model")
    out = data.groupby(keys, as_index=False).agg(benefit=("benefit", "mean"), decision_models=("benefit", "count"))
    out["family"] = out.features.map(lambda fs: COHORT_FEATURES[fs][1])
    return out[out.decision_models.eq(len(roster))].reset_index(drop=True)[columns]


def cohort_benefits(cells: pd.DataFrame) -> pd.DataFrame:
    """Equal-dataset row benefit for each task family, over the seven prespecified predictors
    (B1 decision views; the decision + frozen and decision + TAR cells stay in the export)."""
    from decisionlift.evaluations.common.predictors import MAIN_MODELS

    if cells is None or cells.empty:
        return pd.DataFrame()
    data = cells[cells.model.isin(MAIN_MODELS) & cells.axis.isin(COHORT_AXES)
                 & cells.features.isin(group_b.MODE_LABELS)].copy()
    data["task_family"] = data.task.map(group_b.task_family)
    data["mode"] = data.features.map(group_b.MODE_LABELS)
    keys = ["task_family", "mode", "axis", "cohort"]
    complete = data.groupby([*keys, "dataset"]).model.transform("nunique").eq(len(MAIN_MODELS))
    per = data[complete].groupby([*keys, "model"], as_index=False).agg(
        benefit=("benefit", "mean"), datasets=("dataset", "nunique"))
    return per.groupby(keys, as_index=False).agg(
        mean_benefit=("benefit", "mean"), low=("benefit", "min"), high=("benefit", "max"),
        predictors=("model", "nunique"), datasets=("datasets", "first"))


# --------------------------------------------------------------------------- B5


def size_draw_gains(head: pd.DataFrame, *, roster) -> pd.DataFrame:
    """Per dataset x predictor x arm x size x draw: five-fold mean gain over the same-size,
    same-draw baseline, plus the median decision model (median over the whole roster)."""
    from decisionlift.evaluations.common import data_efficiency

    per = data_efficiency.draw_gains(head)
    if per.empty:
        return per
    decision = per[per.representation.str.startswith("decision/")]
    parts = decision.representation.str.split("/")
    decision = decision[parts.str[2].isin(roster)].assign(mode=parts.str[1])
    median = decision.groupby(["dataset_id", "task_type", "model_id", "training_size", "draw", "mode"],
                              as_index=False).agg(raw_gain=("raw_gain", "median"),
                                                  headroom_share=("headroom_share", "median"),
                                                  baseline=("baseline", "first"), models=("representation", "nunique"))
    median = median[median.models.eq(len(set(roster)))]
    median["representation"] = "decision/" + median["mode"] + "/median"
    return pd.concat([per, median.drop(columns=["mode", "models"])], ignore_index=True)


def size_curves(head: pd.DataFrame, *, roster, curves, representations, outcome="raw_gain",
                by_family=True):
    """B5 curves per task family: DerSimonian-Laird pooled gain over datasets per size, for each
    predictor and for the mean over predictors (``model_id = "all"``: per dataset and draw the
    mean over the seven predictors, so its draw variance is that of the average). Each curve
    keeps one fixed dataset cohort (`data_efficiency.cohort_gains`). ``by_family=False`` pools
    every dataset of a curve (``task_family = "all"``); only the headroom share allows it."""
    from decisionlift.evaluations.common import data_efficiency

    per_draw = size_draw_gains(head, roster=roster)
    per_draw = per_draw[per_draw.representation.isin(representations)]
    if per_draw.empty:
        return pd.DataFrame()
    from decisionlift.evaluations.common.predictors import MAIN_MODELS

    per_draw = per_draw[per_draw.model_id.isin(MAIN_MODELS)]
    counts = per_draw.groupby(["dataset_id", "representation", "training_size", "draw"]).model_id.transform("nunique")
    valid_share = per_draw.groupby(["dataset_id", "representation", "training_size", "draw"]).headroom_share.transform("count")
    per_draw = per_draw.assign(complete_share=valid_share.eq(len(MAIN_MODELS)))
    averaged = (per_draw[counts.eq(len(MAIN_MODELS))]
                .groupby(["dataset_id", "task_type", "representation", "training_size", "draw"], as_index=False)
                [["raw_gain", "headroom_share", "baseline", "complete_share"]].mean().assign(model_id="all"))
    averaged.loc[~averaged.complete_share.astype(bool), "headroom_share"] = np.nan
    sizes = data_efficiency.over_draws(pd.concat([per_draw, averaged], ignore_index=True))
    cohorts = data_efficiency.cohort_gains(sizes, curves)
    if not by_family:
        if outcome == "raw_gain":
            raise ValueError("Raw AUC and R^2 gains are never pooled across task families")
        pooled = data_efficiency.pooled_curve(cohorts, outcome=outcome)
        return pooled.assign(task_family="all") if not pooled.empty else pooled
    parts = []
    for family, group in with_family(cohorts).groupby("task_family"):
        pooled = data_efficiency.pooled_curve(group.drop(columns="task_family"), outcome=outcome)
        parts.append(pooled.assign(task_family=family))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def size_slopes(head: pd.DataFrame, *, roster, representations, max_size=2048, outcome="raw_gain"):
    """Per dataset x arm: least-squares slope of the predictor-averaged gain per doubling of
    labelled rows over the main sizes (<= `max_size`), with the predictor range of slopes."""
    from decisionlift.evaluations.common import data_efficiency

    per_draw = size_draw_gains(head, roster=roster)
    per_draw = per_draw[per_draw.representation.isin(representations) & per_draw.training_size.le(max_size)]
    if per_draw.empty:
        return pd.DataFrame()
    sizes = data_efficiency.over_draws(per_draw)
    required = [s for s in data_efficiency.config()["curves"]["main"]["sizes"] if s <= max_size]
    by = ["dataset_id", "model_id", "representation"]
    sizes = sizes[sizes.training_size.isin(required)]
    sizes = sizes[sizes.groupby(by).training_size.transform("nunique").eq(len(required))]
    slopes = data_efficiency.gain_slopes(sizes, outcome=outcome)
    if slopes.empty:
        return pd.DataFrame()
    from decisionlift.evaluations.common.predictors import MAIN_MODELS

    slopes = slopes[slopes.model_id.isin(MAIN_MODELS)]
    complete = slopes.groupby(["dataset_id", "representation"]).model_id.transform("nunique").eq(len(MAIN_MODELS))
    return _spread(slopes[complete], ["dataset_id", "representation"], "slope_per_doubling")


# --------------------------------------------------------------------------- B4


def native_scores(head: pd.DataFrame, *, roster) -> pd.DataFrame:
    """Per dataset: five-fold mean headline score of each native system, each predictor's
    no-text baseline and each predictor's median decision model (both view, absolute score)."""
    if head.empty:
        return pd.DataFrame()
    fold = pd.concat([head, median_fold_scores(head, roster=roster, modes=("both",))], ignore_index=True)
    keep = fold[fold.representation.str.startswith("native/")
                | fold.representation.isin(["baseline", "decision/both/median"])]
    out = keep.groupby(["dataset_id", "task_type", "model_id", "representation"], as_index=False).agg(
        value=("value", "mean"), folds=("outer_fold", "nunique"))
    return with_family(out[out.folds.eq(5)])


# --------------------------------------------------------------------- B synthesis


LADDER = (
    "structured",
    "decision/per_column/median", "decision/joint/median", "decision/both/median",
    "decision+frozen/both/median", "decision+tar/both/median",
    "frozen/e5_small_v2/per_column32", "frozen/e5_small_v2/joint64",
    "frozen/e5_large_v2/per_column32", "frozen/e5_large_v2/joint64",
    "frozen/qwen3_embedding_0_6b/per_column32", "frozen/qwen3_embedding_0_6b/joint64",
    "probe/e5_small_v2/per_column", "probe/e5_small_v2/joint",
    "probe/e5_large_v2/per_column", "probe/e5_large_v2/joint",
    "probe/qwen3_embedding_0_6b/per_column", "probe/qwen3_embedding_0_6b/joint",
    "tar/e5_small_v2_tar/per_column32", "tar/e5_small_v2_tar/joint64",
)


def native_gains(head: pd.DataFrame) -> pd.DataFrame:
    """Native system minus the median no-text baseline over the seven predictors, per dataset
    (native systems share no predictor; ``model_id = "native"``)."""
    from decisionlift.evaluations.common.predictors import MAIN_MODELS

    group_b.validate_fold_identities(head)
    keys = ["dataset_id", "task_type", "model_id", "representation"]
    if head.duplicated([*keys, "outer_fold"]).any():
        raise ValueError("Duplicate headline fold for a native system or its baseline")
    per = head.assign(value=head.value.where(np.isfinite(head.value))).groupby(keys, as_index=False).agg(
        value=("value", "mean"), folds=("value", "count"))
    per = per[per.folds.eq(5)]
    candidates = per[per.representation.eq("baseline") & per.model_id.isin(MAIN_MODELS)]
    base = candidates.groupby("dataset_id").value.agg(["median", "count"])
    base = base.loc[base["count"].eq(len(MAIN_MODELS)), "median"].rename("baseline")
    native = per[per.representation.str.startswith("native/")].merge(base.reset_index(), on="dataset_id")
    if native.empty:
        return pd.DataFrame()
    native = native.assign(raw_gain=native.value - native.baseline, model_id="native")
    from decisionlift.results.metrics import headroom_share

    native["headroom_share"] = headroom_share(native.baseline + native.raw_gain, native.baseline)
    native["family"] = "native"
    return native.drop(columns=["value", "folds"])


def representations(*exports: dict) -> dict:
    """One frame set from the B2 and B3 exports (alternatives to decision features).

    Both exports carry the B1 control arms; identical rows appear once."""
    present = [e for e in exports if e]
    if not present:
        return {}
    combined = {}
    for name in dict.fromkeys(k for e in present for k in e):
        parts = [e[name] for e in present if isinstance(e.get(name), pd.DataFrame) and not e[name].empty]
        if parts:
            columns = list(dict.fromkeys(column for part in parts for column in part.columns))
            # Some recorded quantities only apply to one representation. Infer their
            # dtype from observed values, and retain even wholly unmeasured columns.
            data = pd.concat([p.dropna(axis=1, how="all") for p in parts], ignore_index=True)
            combined[name] = data.reindex(columns=columns).drop_duplicates().reset_index(drop=True)
        else:
            combined[name] = next(e[name] for e in present if name in e)
    return combined


def ladder_gains(b1: dict, b2: dict, b4: dict) -> pd.DataFrame:
    """Per dataset x predictor x arm gains behind the ladder: the B1 median-model rows, every
    combined B2/B3 arm (`representations`) and each native system against the median no-text
    baseline (`native_gains`, ``model_id = "native"``). Overlapping exports must agree."""
    parts = []
    if b1:
        parts.append(b1["median_gains"])
        if "dataset_gains" in b1:  # structured_only is provider-independent (per predictor)
            parts.append(b1["dataset_gains"][b1["dataset_gains"].family.eq("structured")])
    if b2:
        parts += [b2["dataset_gains"], b2["median_gains"]]
    if b4:
        parts.append(native_gains(group_b.headline(b4["folds"])))
    parts = [p for p in parts if p is not None and not p.empty]
    if not parts:
        return pd.DataFrame()
    merged_heads(*((frames or {}).get("folds") for frames in (b1, b2, b4)))
    gains = pd.concat(parts, ignore_index=True)
    keys = ["dataset_id", "task_type", "model_id", "representation"]
    gains = gains[[*keys, "raw_gain", "headroom_share", "baseline", "family"]].drop_duplicates()
    if gains.duplicated(keys).any():
        raise ValueError("Overlapping exports disagree on a representation gain")
    return gains.reset_index(drop=True)


def ladder(b1: dict, b2: dict, b4: dict, *, n_boot=N_BOOT) -> pd.DataFrame:
    """Every main arm's per-family raw gain and pooled headroom share (`family_summaries`),
    from the B1, the combined B2/B3 (`representations`) and B4 exports that exist."""
    gains = ladder_gains(b1, b2, b4)
    if gains.empty:
        return pd.DataFrame()
    arms = [*LADDER, *sorted(r for r in set(gains.representation) if r.startswith("native/"))]
    return family_summaries(gains, arms, n_boot=n_boot)


#: The synthesis's headline rungs, in reading order: decision views, combined, frozen encoders
#: (the matched per-column PCA32 recipe), label-trained (classifier on E5-small, TAR), then the
#: native-text systems that exist. Joint-recipe variants stay in the full ladder.
HEADLINE_ARMS = ("decision/per_column/median", "decision/joint/median", "decision/both/median",
                 "decision+frozen/both/median", "decision+tar/both/median",
                 "frozen/e5_small_v2/per_column32",
                 "frozen/e5_large_v2/per_column32", "frozen/qwen3_embedding_0_6b/per_column32",
                 "probe/e5_small_v2/per_column", "tar/e5_small_v2_tar/per_column32")


def headline_arms(present) -> list[str]:
    present = set(present)
    return [a for a in HEADLINE_ARMS if a in present] + sorted(a for a in present if str(a).startswith("native/"))


def dataset_arm_matrix(gains: pd.DataFrame, arms, *, outcome="headroom_share") -> pd.DataFrame:
    """Per dataset x arm: the median over predictors (natives: their single value) of the
    five-fold mean outcome, with the predictor range and count. Descriptive, no pooling."""
    data = gains[gains.representation.isin(arms)]
    if data.empty:
        return pd.DataFrame()
    return _spread(data, ["dataset_id", "representation"], outcome)


def wtl_over_predictors(gains: pd.DataFrame, arms, *, tie=group_b.TIE_TOLERANCE) -> pd.DataFrame:
    """Dataset-level win/tie/loss counts against the same predictor's no-text baseline, per arm
    and predictor, plus ``model_id = "median"``: the per-dataset median raw gain over the
    predictors (natives keep their one comparison). Raw gains decide only the sign, with the
    fixed 0.001 tie band, so AUC and R^2 datasets can be counted together."""
    data = gains[gains.representation.isin(arms)]
    if data.empty:
        return pd.DataFrame()
    per = data[["dataset_id", "model_id", "representation", "raw_gain"]]
    median = (per[per.model_id.ne("native")].groupby(["dataset_id", "representation"], as_index=False)
              .raw_gain.median().assign(model_id="median"))
    native = per[per.model_id.eq("native")].assign(model_id="median")
    rows = []
    per = per[per.model_id.ne("native")]
    for (model, arm), group in pd.concat([per, median, native], ignore_index=True).groupby(
            ["model_id", "representation"]):
        raw = group.raw_gain.to_numpy(float)
        raw = raw[np.isfinite(raw)]
        rows.append({"model_id": model, "representation": arm, "datasets": len(raw),
                     "wins": int((raw > tie).sum()), "ties": int((np.abs(raw) <= tie).sum()),
                     "losses": int((raw < -tie).sum())})
    return pd.DataFrame(rows)


def arm_rank_stability(summary: pd.DataFrame, arms, *, value="mean_headroom_share"):
    """Rank of every arm within each predictor by its pooled equal-dataset value (1 = best) and
    Kendall tau_b between every pair of predictors' arm orderings (`analysis.yaml`
    ranking_stability). Native systems share no predictor and are left out. Returns
    ``(ranks, tau)``."""
    from scipy.stats import kendalltau

    from decisionlift.evaluations.common.predictors import MAIN_MODELS

    data = summary[summary.representation.isin(arms) & summary.model_id.isin(MAIN_MODELS)]
    if "task_family" in data:
        data = data[data.task_family.eq("all")]
    table = data.pivot_table(index="representation", columns="model_id", values=value).dropna()
    if table.empty or table.shape[1] < 2:
        return pd.DataFrame(), pd.DataFrame()
    ranks = table.rank(ascending=False, method="average")
    long = ranks.stack().rename("rank").reset_index().merge(
        table.stack().rename(value).reset_index(), on=["representation", "model_id"])
    rows = []
    models = list(table.columns)
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            rows.append({"predictor_a": a, "predictor_b": b, "arms": len(table),
                         "tau_b": float(kendalltau(table[a], table[b]).statistic)})
    return long, pd.DataFrame(rows)


def dataset_shares(medians: pd.DataFrame, properties: pd.DataFrame | None = None, *,
                   representation="decision/both/median") -> pd.DataFrame:
    """Per dataset: the median model's headroom share (median over predictors, with range),
    joined to the label-free B6 properties when given."""
    data = medians[medians.representation.eq(representation)]
    if data.empty:
        return pd.DataFrame()
    out = _spread(data, ["dataset_id"], "headroom_share")
    if properties is not None and not properties.empty:
        out = out.merge(properties.drop(columns=[c for c in ("task_type",) if c in properties]),
                        on="dataset_id", how="left")
    return out


MAIN_ARMS = ("baseline", "structured", "decision/both/median", "decision+frozen/both/median",
             "decision+tar/both/median", "frozen/e5_small_v2/per_column32",
             "probe/e5_small_v2/per_column", "tar/e5_small_v2_tar/per_column32")


def main_arm_fold_scores(b1: dict, b2: dict, *, roster) -> pd.DataFrame:
    """Fold scores of the main arms (median decision models at the fold level)."""
    head = merged_heads(*((frames or {}).get("folds") for frames in (b1, b2)))
    if head.empty:
        return head
    medians = [median_fold_scores(head, roster=roster, modes=("both",), family=family)
               for family in group_b.DECISION_FAMILIES]
    head = pd.concat([head, *medians], ignore_index=True)
    return head[head.representation.isin(MAIN_ARMS)]


# ------------------------------------------------- normalised score (MulTaBench-style)

#: Arms of the B synthesis normalised-score ladder: the no-text baseline, then the ladder.
NORMALIZED_LADDER = ("baseline", *LADDER)
FOLD_KEYS = ["dataset_id", "task_type", "model_id", "representation", "outer_fold"]


def merged_heads(*folds_tables) -> pd.DataFrame:
    """Union of headline cells; overlapping exports must agree on score, split, checkpoint and recipe."""
    keys = [*FOLD_KEYS, "checkpoint_id", "split_id", "value"]
    parts = []
    for folds in folds_tables:
        if folds is None or folds.empty:
            continue
        head = group_b.headline(folds)
        parts.append(head[[*keys, *(c for c in ("recipe_id", "pairing_identity") if c in head)]])
    if not parts:
        return pd.DataFrame(columns=keys)
    merged = pd.concat(parts, ignore_index=True).drop_duplicates()
    if merged.duplicated(FOLD_KEYS).any():
        raise ValueError("Overlapping exports disagree on the identity or value of a headline fold")
    group_b.validate_fold_identities(merged)
    return merged[[*keys, *(["pairing_identity"] if "pairing_identity" in merged else [])]]


def normalized_view(head: pd.DataFrame, representations, *, roster, n_boot=N_BOOT, seed=SEED):
    """MulTaBench-style normalised score of the given arms over every predictor present.

    Configurations are (predictor, arm); per dataset and outer fold the headline score is min-max
    normalised across ALL of them (`group_b.normalized_scores`: negative R^2 clipped at 0, tied or
    incomplete cells excluded), averaged over folds, then summarised over datasets with equal
    weight (`group_b.summarize_normalized`, dataset bootstrap). Median-model arms use the per-fold
    median over the whole roster (`median_fold_scores`). Returns ``(per_dataset, summary)``; both
    empty when no arm is present. The scores are relative to this comparison set.
    """
    if head is None or head.empty:
        return pd.DataFrame(), pd.DataFrame()
    wanted = list(dict.fromkeys(representations))
    medians = []
    for family in group_b.DECISION_FAMILIES:
        modes = [r.split("/")[1] for r in wanted if r.startswith(f"{family}/") and r.endswith("/median")]
        if modes:
            medians.append(median_fold_scores(head, roster=roster, modes=tuple(modes), family=family))
    fold = pd.concat([head, *medians], ignore_index=True)
    fold = fold[fold.representation.isin(wanted)]
    group_b.validate_fold_identities(fold)
    if fold.empty:
        return pd.DataFrame(), pd.DataFrame()
    per_dataset = group_b.normalized_scores(fold)
    return per_dataset, group_b.summarize_normalized(per_dataset, n_boot=n_boot, seed=seed)


def compute_costs(folds: pd.DataFrame, *, rows: dict | None = None, extraction: pd.DataFrame | None = None,
                  roster=()) -> pd.DataFrame:
    """Report predictor fit time per training row and extraction GPU time per audited request.

    Exact training counts come from the fit record. One row can generate several requests,
    and identical inputs across rows share an answer. The two rates have different denominators.
    """
    fit = folds[folds.metric.astype(str).eq("seconds.fit")]
    if fit.empty:
        return pd.DataFrame()
    fit = fit.astype({c: object for c in fit.columns if isinstance(fit[c].dtype, pd.CategoricalDtype)})
    fit = fit.assign(representation=[group_b.representation(r) for r in fit.to_dict("records")])
    training = pd.to_numeric(fit.get("n_train", pd.Series(np.nan, index=fit.index)))
    if rows is not None:
        # Legacy B1 exports use all rows and five balanced outer folds. The first N%5
        # folds contain one extra test row. Use an exact count supplied by the caller.
        n = fit.dataset_id.map(rows).astype(float)
        training = training.fillna((n - n // 5 - fit.outer_fold.lt(n % 5)).where(fit.phase.eq("B1")))
    fit = fit.assign(hours_per_1000=fit.value.astype(float) / training.where(training.gt(0)) * 1000 / 3600)
    out = fit.groupby("representation", as_index=False).hours_per_1000.median().rename(
        columns={"hours_per_1000": "fit_hours_per_1000_rows"})
    cost = "gpu_hours_per_1000_requests"
    out[cost] = np.nan
    if extraction is not None and not extraction.empty:
        lookup = extraction.set_index("provider").gpu_hours_per_1000_requests
        provider = out.representation.str.split("/").str[2]
        # The ledger covers the combined per-column and joint workload for each provider.
        decision = out.representation.str.startswith("decision/both/")
        out.loc[decision, cost] = provider[decision].map(lookup).to_numpy()
    medians = []
    for family in group_b.DECISION_FAMILIES:
        part = out[out.representation.str.startswith(f"{family}/")].copy()
        bits = part.representation.str.split("/")
        part = part[bits.str[2].isin(roster)]
        if part.empty:
            continue
        part["representation"] = family + "/" + bits.str[1] + "/median"
        groups = part.groupby("representation")
        medians.append(groups.median(numeric_only=True).where(groups.count().eq(len(roster))).reset_index())
    return pd.concat([out, *medians], ignore_index=True)


def pareto_points(summaries, costs: pd.DataFrame) -> pd.DataFrame:
    """Per arm: mean headroom share (median over predictors, with range) beside its compute cost.

    `summaries`: `ladder` output and/or a `group_b.summarize` table (single decision models);
    only pooled (all-dataset) rows are used.
    """
    frames = [s for s in summaries if s is not None and not s.empty]
    if not frames or costs is None or costs.empty:
        return pd.DataFrame()
    pooled = pd.concat([f[f.task_family.eq("all")] if "task_family" in f else f for f in frames],
                       ignore_index=True).drop_duplicates(["model_id", "representation"])
    points = pooled.groupby("representation", as_index=False).agg(
        value=("mean_headroom_share", "median"), low=("mean_headroom_share", "min"),
        high=("mean_headroom_share", "max"))
    return points.merge(costs, on="representation", how="left")


def normalized_ladder(b1: dict, b2: dict, b4: dict, *, roster, n_boot=N_BOOT):
    """The B synthesis ladder (no-text baseline, every main arm, each native system) on the
    normalised score, from the B1, combined B2/B3 and B4 fold tables that exist (B1 arms first;
    `merged_heads`). Returns ``(per_dataset, summary)``; relative to this set."""
    head = merged_heads(*((f or {}).get("folds") for f in (b1, b2, b4)))
    natives = sorted(r for r in set(head.representation) if str(r).startswith("native/"))
    return normalized_view(head, [*NORMALIZED_LADDER, *natives], roster=roster, n_boot=n_boot)

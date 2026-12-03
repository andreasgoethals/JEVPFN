"""Group B analyses ("When do decision features improve tabular prediction?").

Pure functions over the compact fold tables of the per-experiment exports (`benchmark_export`);
nothing here fits a predictor. Common protocol: datasets are the unit. Every comparison pairs
an arm with the same predictor's baseline (non-text columns only) on identical rows and folds;
per dataset the five-fold mean gives the raw gain and its share of the baseline's headroom
(`raw gain / (1 - baseline)`); across datasets the equal-weight mean has a percentile
bootstrap interval over datasets, and win/tie/loss counts use a fixed tie band. Headline
metrics are fixed (binary ROC-AUC, multiclass macro one-vs-rest ROC-AUC, regression R2).

B4 relates configured gain contrasts (decision features over the baseline, beyond frozen
embeddings, beyond TAR, and the frozen and TAR gains) to label-free dataset properties
(including decision redundancy and A1 cross-model agreement) with declared primary moderators
and dataset-cluster bootstrap intervals; relates decision models and dataset x model cells to
Group A diagnostics; reports text-column refit importance; and tests a leave-one-dataset-out
(LODO) rule that predicts each dataset's gain in advance. The rule runs on four input sets
(owner decisions 23-11-2026 and 3-12-2026): label-free text length only ("should I
acquire?"), plus A1 cross-model agreement (label-free, before any downstream fit), plus
redundancy on a fixed 200-row label-free pilot ("should I acquire after a 200-request
pilot?") and plus redundancy on all rows ("should I use features I already have?"); a
per-model variant predicts and decides for every decision model separately.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from src.evaluation.endpoints import HEADLINES

#: |raw gain| at or below this (headline-metric units) counts as a tie. Fixed before results.
TIE_TOLERANCE = 0.001
N_BOOT = 2000
SEED = 20261120

MODE_LABELS = {"non_text_plus_joint": "joint", "non_text_plus_per_column": "per_column",
               "non_text_plus_both": "both"}
#: Families whose arms hold one decision model each (medians over the roster apply).
DECISION_FAMILIES = ("decision", "decision+frozen", "decision+tar")
#: Decision "both" blocks joined to an embedding: feature set -> (phase, family).
COMBINED_FEATURE_SETS = {"non_text_plus_both_plus_frozen_e5": ("B2", "decision+frozen"),
                         "non_text_plus_tar_plus_both": ("B3", "decision+tar")}


# ------------------------------------------------------------------ representation labels


def representation(row) -> str:
    """One stable, human-readable arm label (no winner selection, every arm kept)."""
    fs, provider = row["feature_set"], row.get("provider")
    if fs == "non_text":
        return "baseline"
    if fs == "structured_only":  # non-text columns without text-presence flags
        return "structured"
    if fs in MODE_LABELS:
        return f"decision/{MODE_LABELS[fs]}/{provider}"
    if fs == "non_text_plus_frozen_e5":
        return f"frozen/{row.get('encoder')}/{row.get('pca_scope')}{int(row.get('pca_components'))}"
    if fs == "non_text_plus_both_plus_frozen_e5":
        return f"decision+frozen/both/{provider}"
    if fs == "non_text_plus_tar_plus_both":
        return f"decision+tar/both/{provider}"
    if fs == "non_text_plus_tar":
        return f"tar/{row.get('encoder')}/{row.get('pca_scope')}{int(row.get('pca_components'))}"
    if fs == "non_text_plus_supervised_probe":
        return f"probe/{row.get('encoder')}/{row.get('probe_view')}"
    if fs == "non_text_plus_per_column_without_one_text":
        return f"without_text/{provider}/{int(row.get('dropped_text_column'))}"
    if fs == "original_features":
        return f"native/{row.get('model_id')}"
    # Group C (Strands only): C1 hidden states, C1b hidden + probabilities, C2 adapted.
    if fs == "non_text_plus_hidden":
        return f"hidden/{row.get('hidden_view')}/{row.get('hidden_position')}/L{int(row.get('hidden_layer'))}"
    if fs in ("non_text_plus_per_column_plus_hidden", "non_text_plus_joint_plus_hidden"):
        return (f"hidden+decision/{row.get('hidden_view')}/{row.get('hidden_position')}/"
                f"L{int(row.get('hidden_layer'))}/{provider}")
    if fs == "non_text_plus_adapted_joint":
        return f"adapted/joint/{row.get('adaptation_cell')}"
    raise ValueError(f"Unknown feature set {fs}")


def family(label: str) -> str:
    return label.split("/", 1)[0]


def headline(folds: pd.DataFrame) -> pd.DataFrame:
    """Fold rows of the fixed headline metric, with a representation label."""
    if folds.empty:
        return folds.assign(representation=pd.Series(dtype=str))
    # Export fold tables store labels as `category` (collect_folds, Parquet round trip): compare
    # and group on plain values so no unobserved category combination enters the analyses.
    folds = folds.astype({c: object for c in folds.columns
                          if isinstance(folds[c].dtype, pd.CategoricalDtype)})
    data = folds[folds.metric.eq(folds.task_type.map(HEADLINES))].copy()
    data["representation"] = [representation(r) for r in data.to_dict("records")]
    return data


# ------------------------------------------------------------------------ paired gains

PAIR_KEYS = ["dataset_id", "task_type", "model_id", "checkpoint_id", "split_id", "outer_fold"]


def validate_outer_folds(folds: pd.Series) -> None:
    if not folds.isin(range(5)).all():
        raise ValueError("Expected outer folds numbered 0 to 4")


def validate_fold_identities(head: pd.DataFrame, *, extra=()) -> None:
    """Require one split per dataset and one checkpoint per predictor at a given size/draw."""
    if head.empty:
        return
    keys = ["dataset_id", *extra]
    identities = [("split_id", keys), ("checkpoint_id", [*keys, "model_id"])]
    if "pairing_identity" in head:
        identities.append(("pairing_identity", [*keys, "model_id"]))
    for column, by in identities:
        if head[column].isna().any() or head.groupby(by, dropna=False)[column].nunique().gt(1).any():
            raise ValueError(f"Cannot compare folds with missing or different {column} identities")
    validate_outer_folds(head.outer_fold)


def fold_gains(rows: pd.DataFrame, baseline: pd.DataFrame | None = None, *, extra_keys=()) -> pd.DataFrame:
    """Fold-level gain of every arm over the same predictor/split/fold baseline."""
    if rows.empty:
        return rows.assign(baseline=pd.Series(dtype=float), raw_gain=pd.Series(dtype=float))
    keys = [*PAIR_KEYS, *extra_keys]
    base = rows if baseline is None else baseline
    base = base[base.representation.eq("baseline")][keys + ["value"]]
    if base.duplicated(keys).any():
        raise ValueError("Several baselines match one predictor, split and fold")
    arms = rows[~rows.representation.eq("baseline")]
    paired = arms.merge(base.rename(columns={"value": "baseline"}), on=keys, how="inner")
    paired["raw_gain"] = paired.value - paired.baseline
    return paired


def dataset_gains(paired: pd.DataFrame, extra_keys=()) -> pd.DataFrame:
    """Per dataset x predictor x arm: five-fold mean raw gain and share of headroom."""
    keys = ["dataset_id", "task_type", "model_id", "representation", *extra_keys]
    if paired.empty:
        return pd.DataFrame(columns=[*keys, "augmented", "baseline", "raw_gain", "fold_variance",
                                     "folds", "headroom", "headroom_share", "family"])
    validate_outer_folds(paired.outer_fold)
    identity = [c for c in ("split_id", "checkpoint_id", "pairing_identity") if c in paired]
    mixed = paired.groupby(keys, dropna=False)[identity].nunique(dropna=False).gt(1).any(axis=1)
    if mixed.any():
        raise ValueError("A dataset gain must pair five folds of one split and checkpoint: "
                         f"{list(mixed[mixed].index[:3])}")
    paired = paired.assign(_finite=np.isfinite(paired.raw_gain.to_numpy(float)))
    out = paired.groupby(keys, as_index=False, dropna=False).agg(
        augmented=("value", "mean"), baseline=("baseline", "mean"),
        raw_gain=("raw_gain", "mean"), fold_variance=("raw_gain", "var"),
        folds=("outer_fold", "nunique"), pairs=("outer_fold", "size"),
        finite=("_finite", "sum"), **{c: (c, "first") for c in identity})
    if out.pairs.gt(out.folds).any():
        raise ValueError("Several fold records of one arm entered one dataset gain")
    # Exactly five finite paired differences; an undefined fold leaves the dataset incomplete.
    out = out[out.folds.eq(5) & out.finite.eq(5)].drop(columns=["pairs", "finite"]).copy()
    out["headroom"] = 1 - out.baseline
    out["headroom_share"] = out.raw_gain / out.headroom.where(out.headroom > 0)
    out["family"] = out.representation.map(family)
    return out.reset_index(drop=True)


def _decision_modes(gains: pd.DataFrame) -> pd.DataFrame:
    data = gains[gains.family.isin(DECISION_FAMILIES)].copy()
    if data.empty:
        return data
    parts = data.representation.str.split("/")
    data["mode"], data["provider"] = parts.str[:2].str.join("/"), parts.str[2]
    return data


def median_over_decision_models(gains: pd.DataFrame, *, roster) -> pd.DataFrame:
    """Per dataset, predictor and decision mode: median over ALL decision models of the
    configured roster (never a selected winner, never inferred from the results present);
    rows lacking any roster model on that dataset are dropped (see `roster_gaps`)."""
    data = _decision_modes(gains)
    roster = sorted(set(roster))
    if data.empty or not roster:
        return pd.DataFrame(columns=["dataset_id", "task_type", "model_id", "raw_gain", "headroom_share",
                                     "baseline", "decision_models", "representation", "family"])
    data = data[data.provider.isin(roster)]
    keys = ["dataset_id", "task_type", "model_id", "mode"]
    if data.duplicated([*keys, "provider"]).any():
        raise ValueError("Several gains for one member of the decision-model cohort")
    out = data.groupby(keys, as_index=False).agg(
        raw_gain=("raw_gain", "median"), headroom_share=("headroom_share", "median"),
        baseline=("baseline", "first"), decision_models=("provider", "nunique"))
    out = out[out.decision_models.eq(len(roster))].copy()
    out["representation"] = out["mode"] + "/median"
    out["family"] = out.representation.map(family)
    return out.drop(columns="mode").reset_index(drop=True)


def roster_gaps(gains: pd.DataFrame, *, roster) -> pd.DataFrame:
    """Dataset x predictor x decision mode cells whose median lacks configured models, by name."""
    data = _decision_modes(gains)
    columns = ["dataset_id", "task_type", "model_id", "mode", "decision_models",
               "missing_decision_models"]
    if data.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for key, group in data.groupby(["dataset_id", "task_type", "model_id", "mode"], sort=True):
        missing = sorted(set(roster) - set(group.provider))
        if missing:
            rows += [dict(zip(columns[:4], key), decision_models=int(group.provider.nunique()),
                          missing_decision_models=name) for name in missing]
    return pd.DataFrame(rows, columns=columns)


def _bootstrap_mean(values, rng, n_boot, statistic=np.mean):
    values = np.asarray(values, float)
    if len(values) < 2:
        return np.nan, np.nan
    draws = rng.integers(0, len(values), (n_boot, len(values)))
    means = statistic(values[draws], axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize(gains: pd.DataFrame, *, keys=("model_id", "representation"), n_boot=N_BOOT,
              seed=SEED, tie=TIE_TOLERANCE) -> pd.DataFrame:
    """Equal-dataset means and medians with dataset-bootstrap 95% intervals, and win/tie/loss counts."""
    if gains.empty:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    rows = []
    for key, group in gains.groupby(list(keys), sort=True):
        raw, share = group.raw_gain.to_numpy(float), group.headroom_share.to_numpy(float)
        same_units = group.task_type.map(task_family).nunique() == 1
        low, high = _bootstrap_mean(raw, rng, n_boot) if same_units else (np.nan, np.nan)
        share_low, share_high = _bootstrap_mean(share, rng, n_boot)
        # The median sits next to the mean: a near-perfect baseline makes the headroom share
        # very large on one dataset, which moves the mean but not the median.
        median_low, median_high = _bootstrap_mean(share, rng, n_boot, np.median)
        rows.append(dict(zip(keys, key if isinstance(key, tuple) else (key,))) | dict(
            datasets=len(group), mean_raw_gain=float(raw.mean()) if same_units else np.nan, raw_ci_low=low, raw_ci_high=high,
            mean_headroom_share=float(share.mean()), share_ci_low=share_low,
            share_ci_high=share_high, median_headroom_share=float(np.median(share)),
            median_share_ci_low=median_low, median_share_ci_high=median_high,
            median_raw_gain=float(np.median(raw)) if same_units else np.nan, wins=int((raw > tie).sum()),
            ties=int((np.abs(raw) <= tie).sum()), losses=int((raw < -tie).sum()),
            family=family(group.representation.iloc[0]) if "representation" in group else None))
    return pd.DataFrame(rows)


def task_family(task_type: str) -> str:
    """classification (binary and multiclass, AUC) or regression (R^2): raw-gain units."""
    if task_type in {"binary_classification", "multiclass_classification"}:
        return "classification"
    if task_type == "regression":
        return "regression"
    raise ValueError(f"Unknown task type: {task_type}")


def summarize_by_family(gains: pd.DataFrame, *, keys=("model_id", "representation"), **kwargs) -> pd.DataFrame:
    """`summarize` within each task family, so raw AUC and R^2 gains are never averaged together.

    The headroom share remains comparable across families; pool it with `summarize` (N = 18).
    """
    if gains.empty:
        return pd.DataFrame()
    frame = gains.assign(task_family=gains.task_type.map(task_family))
    return summarize(frame, keys=(*keys, "task_family"), **kwargs)


# ------------------------------------------- normalised score (MulTaBench-style pooling)

NORMALIZED_COLUMNS = ["dataset_id", "task_type", "normalized_score", "folds", "tied_folds"]
NORMALIZED_SUMMARY = ["task_family", "datasets", "configurations", "mean_normalized_score",
                      "normalized_ci_low", "normalized_ci_high", "median_normalized_score",
                      "median_normalized_ci_low", "median_normalized_ci_high"]


def normalized_scores(scores: pd.DataFrame, *, keys=("model_id", "representation"), within=(),
                      clip_negative_r2=True) -> pd.DataFrame:
    """Per dataset and configuration: the min-max normalised headline score in [0, 1].

    MulTaBench (Arazi et al. 2026) puts classification AUC and regression R^2 on one scale by
    min-max normalising each dataset's scores across the compared configurations and then
    averaging over datasets. Here, per (dataset, outer fold) cell and comparison set:
    ``(score - min) / (max - min)`` over every configuration of that set, then the mean over the
    dataset's usable folds. A configuration is one combination of `keys` (default predictor x
    arm); `within` names extra keys that form separate comparison sets (e.g. ``("model_id",)`` to
    normalise each predictor's arms on their own).

    `scores` holds the raw headline metric in ``value`` (binary ROC-AUC, multiclass macro OvR
    ROC-AUC, regression R^2; `headline`) with ``dataset_id``, ``task_type`` and, when fold scores
    exist, ``outer_fold`` (otherwise each dataset is one cell). Rules, fixed before results:

    * negative R^2 is clipped at 0 before normalising (MulTaBench Tables 11/12): worse than the
      mean of the evaluated targets counts as "no skill", so one failed configuration cannot stretch the scale;
      AUC is never clipped;
    * the comparison set is every configuration present anywhere in the input for that set; a
      cell lacking a finite score for any of them is excluded for all (no configuration is
      normalised against a different set), so the normalisation set is the same on every cell;
    * a cell on which all configurations tie (max = min; e.g. every R^2 clipped to 0) carries no
      ordering and is excluded rather than given an arbitrary value; ``tied_folds`` counts them;
    * a dataset with no usable cell is absent from the result. Excluded cells are listed in
      ``attrs["excluded_cells"]`` (reason ``incomplete`` or ``all_tied``).

    The normalised score is RELATIVE: it depends on which configurations are compared (adding
    or removing one can change every other score), so it is a descriptive pooled view next to,
    never instead of, the per-task-family raw scores and gains. 1 = best compared configuration
    on that dataset, 0 = worst.
    """
    within = list(within)
    keys = [k for k in keys if k not in within]  # a set key identifies configurations already
    columns = ["dataset_id", "task_type", *within, *keys, "normalized_score", "folds", "tied_folds"]
    excluded_columns = ["dataset_id", *within, "outer_fold", "reason"]
    empty = pd.DataFrame(columns=columns)
    empty.attrs["excluded_cells"] = pd.DataFrame(columns=excluded_columns)
    if scores is None or scores.empty:
        return empty
    data = scores.astype({c: object for c in scores.columns
                          if isinstance(scores[c].dtype, pd.CategoricalDtype)})
    if "outer_fold" not in data:
        data = data.assign(outer_fold=0)
    if "split_id" in data or "checkpoint_id" in data:
        validate_fold_identities(data)
    cell = ["dataset_id", *within, "outer_fold"]
    if data.duplicated([*cell, *keys]).any():
        raise ValueError("Several scores for one configuration in one dataset and fold")
    if data.groupby("dataset_id").task_type.nunique().gt(1).any():
        raise ValueError("A dataset has several task types")
    value = data["value"].astype(float).to_numpy()
    if clip_negative_r2:
        value = np.where(data.task_type.eq("regression").to_numpy() & np.isfinite(value) & (value < 0), 0.0, value)
    data = data.assign(clipped=value)
    rows, excluded = [], []
    sets = data.groupby(within, dropna=False) if within else [((), data)]
    for _, part in sets:
        configurations = part[keys].drop_duplicates().reset_index(drop=True)
        n_config = len(configurations)
        for cell_key, group in part.groupby(cell, dropna=False):
            finite = group[np.isfinite(group.clipped.to_numpy(float))]
            if len(finite) < n_config or n_config < 2:
                excluded.append(dict(zip(cell, cell_key)) | {"reason": "incomplete"})
                continue
            low, high = finite.clipped.min(), finite.clipped.max()
            if not high > low:
                excluded.append(dict(zip(cell, cell_key)) | {"reason": "all_tied"})
                continue
            rows.append(finite.assign(normalized_score=(finite.clipped - low) / (high - low)))
    excluded = pd.DataFrame(excluded, columns=excluded_columns)
    if not rows:
        empty.attrs["excluded_cells"] = excluded
        return empty
    cells = pd.concat(rows, ignore_index=True)
    out = cells.groupby(["dataset_id", "task_type", *within, *keys], as_index=False, dropna=False).agg(
        normalized_score=("normalized_score", "mean"), folds=("outer_fold", "nunique"))
    tied = excluded[excluded.reason.eq("all_tied")].groupby(["dataset_id", *within]).size()
    if within:
        index = pd.MultiIndex.from_frame(out[["dataset_id", *within]])
        out["tied_folds"] = tied.reindex(index).fillna(0).astype(int).to_numpy()
    else:
        out["tied_folds"] = out.dataset_id.map(tied).fillna(0).astype(int)
    out = out[columns].reset_index(drop=True)
    out.attrs["excluded_cells"] = excluded
    return out


def summarize_normalized(per_dataset: pd.DataFrame, *, keys=("model_id", "representation"), within=(),
                         n_boot=N_BOOT, seed=SEED) -> pd.DataFrame:
    """Equal-dataset mean and median normalised score per configuration, pooled over all
    datasets (``task_family = "all"``) and within each task family, with 95% percentile
    intervals from resampling datasets (all configurations of a set share each resample).

    `per_dataset` is `normalized_scores` output. Only datasets scored for every configuration of
    the set enter (they all are, by construction of `normalized_scores`). The scores depend on
    the compared set; see `normalized_scores`.
    """
    within = list(within)
    keys = [k for k in keys if k not in within]  # a set key identifies configurations already
    columns = [*within, *keys, *NORMALIZED_SUMMARY]
    if per_dataset is None or per_dataset.empty:
        return pd.DataFrame(columns=columns)
    data = per_dataset.assign(task_family=per_dataset.task_type.map(task_family))
    rows = []
    sets = data.groupby(within, dropna=False) if within else [((), data)]
    for set_key, part in sets:
        set_key = set_key if isinstance(set_key, tuple) else (set_key,)
        for scope in ("all", "classification", "regression"):
            frame = part if scope == "all" else part[part.task_family.eq(scope)]
            if frame.empty:
                continue
            table = frame.pivot_table(index="dataset_id", columns=keys, values="normalized_score",
                                      aggfunc="first").dropna()
            if table.empty:
                continue
            values = table.to_numpy(float)
            n = len(values)
            rng = np.random.default_rng(seed)
            draws = rng.integers(0, n, (n_boot, n)) if n >= 2 else None
            for j, config in enumerate(table.columns):
                column = values[:, j]
                if draws is not None:
                    means, medians = column[draws].mean(axis=1), np.median(column[draws], axis=1)
                    ci = (*np.quantile(means, [0.025, 0.975]), *np.quantile(medians, [0.025, 0.975]))
                else:
                    ci = (np.nan,) * 4
                config = config if isinstance(config, tuple) else (config,)
                rows.append(dict(zip(within, set_key)) | dict(zip(keys, config)) | {
                    "task_family": scope, "datasets": n, "configurations": table.shape[1],
                    "mean_normalized_score": float(column.mean()), "normalized_ci_low": float(ci[0]),
                    "normalized_ci_high": float(ci[1]), "median_normalized_score": float(np.median(column)),
                    "median_normalized_ci_low": float(ci[2]), "median_normalized_ci_high": float(ci[3])})
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------------- B4: text columns


def text_column_importance(head: pd.DataFrame) -> pd.DataFrame:
    """Per dataset x predictor x decision model x text column: per-column arm minus its refit
    without that column's block (fold-paired five-fold mean; positive = the column helps)."""
    full = head[head.representation.str.startswith("decision/per_column/")].copy()
    refit = head[head.representation.str.startswith("without_text/")].copy()
    if full.empty or refit.empty:
        return pd.DataFrame()
    full["provider"] = full.representation.str.split("/").str[2]
    refit["provider"] = refit.representation.str.split("/").str[1]
    refit["text_column"] = refit.representation.str.split("/").str[2].astype(int)
    keys = ["dataset_id", "task_type", "model_id", "checkpoint_id", "split_id", "outer_fold",
            "provider"]
    if full.duplicated(keys).any() or refit.duplicated([*keys, "text_column"]).any():
        raise ValueError("Several fold records of one arm entered the text-column importance")
    paired = refit.merge(full[keys + ["value"]].rename(columns={"value": "full"}), on=keys)
    paired["importance"] = paired.full - paired.value
    out = paired.groupby(["dataset_id", "task_type", "model_id", "provider", "text_column"],
                         as_index=False).agg(
        importance=("importance", "mean"), folds=("outer_fold", "nunique"),
        finite=("importance", lambda v: int(np.isfinite(v.to_numpy(float)).sum())))
    # Five finite fold-paired differences of the same split, or no importance.
    return out[out.folds.eq(5) & out.finite.eq(5)].drop(columns="finite").reset_index(drop=True)


# ------------------------------------------------------------- B4: associations, models


def _cluster_means(matrix, weights):
    """Units x datasets values (NaN = undefined) and draws x datasets resampling counts ->
    draws x units weighted means over each unit's defined datasets (NaN when none is drawn)."""
    finite = np.isfinite(matrix)
    total = weights @ np.where(finite, matrix, 0.0).T
    count = weights @ finite.T.astype(float)
    return np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)


def _percentile_interval(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan, 0
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high), len(values)


def associations(outcomes: pd.DataFrame, properties: pd.DataFrame, *, by=("model_id",),
                 unit="dataset_id", outcome="raw_gain", n_permutations=5000, seed=SEED,
                 min_units=5, n_boot=0, row_properties=()) -> pd.DataFrame:
    """Spearman rho of an outcome with every numeric property, a two-sided permutation p-value,
    a percentile interval from resampling units (n_boot > 0; datasets as units make it the
    dataset-cluster bootstrap) and one Benjamini-Hochberg adjustment across ALL rows.

    `row_properties` name outcome columns that act as properties of each row (the predictor's
    own baseline headroom). Ties take average ranks; fewer than `min_units` units or a constant
    column leaves the row in the table with an undefined rho.
    """
    from src.evaluation.moderator_statistics import benjamini_hochberg, permutation_p
    from src.evaluation.moderators import bootstrap_spearman

    numeric = [c for c in properties.columns if c != unit and pd.api.types.is_numeric_dtype(properties[c])]
    data = outcomes.merge(properties, on=unit, how="inner", suffixes=("", "_property"))
    rows = []
    for key, group in data.groupby(list(by), sort=True):
        for name in [*numeric, *row_properties]:
            pair = group[[outcome, name]].replace([np.inf, -np.inf], np.nan).dropna()
            row = dict(zip(by, key if isinstance(key, tuple) else (key,))) | dict(
                property=name, units=len(pair), spearman_rho=np.nan, ci_low=np.nan, ci_high=np.nan,
                p_value=np.nan)
            if len(pair) >= min_units and pair[name].nunique() > 1 and pair[outcome].nunique() > 1:
                x, y = pair[name].to_numpy(float), pair[outcome].to_numpy(float)
                rho, low, high, _ = bootstrap_spearman(x, y, n_boot=n_boot, seed=seed)
                row.update(spearman_rho=rho, ci_low=low, ci_high=high,
                           p_value=permutation_p(x, y, n_permutations=n_permutations, seed=seed))
            rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        out["q_value_bh"] = benjamini_hochberg(out.p_value)
    return out


def model_dataset_diagnostics(quality=None, output_shape=None, consensus=None, stability=None,
                              meaning=None) -> pd.DataFrame:
    """One row per decision model x dataset from the Group A exports (joint requests, each
    distinct input once): stand-alone quality (AUC; regression Spearman) and calibration (ECE),
    which read labels, and the label-free mean top probability, leave-one-out consensus
    distance and top agreement, A2 excess change over replay (the three wording variants form
    one factor; factors equally weighted) and, when supplied, the A2/meaning_swap
    meaning-following score. Missing exports leave their columns missing."""
    parts = []

    def distinct(table):
        # A1 tables hold "rows" and "unique_inputs" weightings; each distinct input counts once.
        # Joint requests only (owner decision 20 November 2026), as A1 stand-alone quality.
        if "weighting" in table:
            table = table[table.weighting.eq("unique_inputs")]
        return table[table.representation.eq("joint")] if "representation" in table else table

    def per_cell(table, column, name, dataset="dataset_id"):
        parts.append(table.groupby(["provider", dataset])[column].mean()
                     .rename_axis(["provider", "dataset_id"]).rename(name))

    if quality is not None and not quality.empty:
        q = quality.dropna(subset=["value"])
        for name, metrics in (("standalone_classification_auc", ("roc_auc", "roc_auc_ovr_macro")),
                              ("standalone_regression_spearman", ("spearman_expected_level", "spearman")),
                              ("calibration_ece", ("ece",))):
            scores = q[q.metric.isin(metrics)]
            if not scores.empty:
                per_cell(scores, "value", name)
    output_shape = None if output_shape is None else distinct(output_shape)
    if output_shape is not None and not output_shape.empty and "mean_top_probability" in output_shape:
        per_cell(output_shape, "mean_top_probability", "mean_top_probability")
    consensus = None if consensus is None else distinct(consensus)
    for column, name in (("distance", "consensus_distance"), ("top_agreement", "consensus_agreement")):
        if consensus is not None and not consensus.empty and column in consensus:
            per_cell(consensus, column, name)
    if stability is not None and "mode" in stability:  # A2 mode_effects: joint requests only
        stability = stability[stability["mode"].eq("joint")]
    if stability is not None and not stability.empty and "excess_tv" in stability:
        if "variant" in stability:
            from src.evaluation.group_a import A2_VARIANT_FACTOR

            stability = (stability.assign(factor=stability.variant.map(A2_VARIANT_FACTOR))
                         .groupby(["provider", "dataset", "factor"], as_index=False).excess_tv.mean())
        per_cell(stability, "excess_tv", "stability_excess_tv", dataset="dataset")
    if meaning is not None and not meaning.empty:
        per_cell(meaning, "meaning_following", "meaning_following")
    if not parts:
        return pd.DataFrame(columns=["provider", "dataset_id"])
    return pd.concat(parts, axis=1).reset_index()


def model_diagnostics(quality=None, output_shape=None, consensus=None, profile=None,
                      stability=None, meaning=None) -> pd.DataFrame:
    """One row per decision model: the equal-dataset mean of every `model_dataset_diagnostics`
    column over the datasets where it is defined, and log10 size (billion parameters)."""
    per = model_dataset_diagnostics(quality, output_shape, consensus, stability, meaning)
    parts = [per.drop(columns="dataset_id").groupby("provider").mean()] if len(per.columns) > 2 else []
    if profile is not None and not profile.empty and "parameters_billion" in profile:
        parts.append(np.log10(profile.set_index("provider").parameters_billion.astype(float))
                     .rename("log10_parameters_billion"))
    if not parts:
        return pd.DataFrame(columns=["provider"])
    return pd.concat(parts, axis=1).rename_axis("provider").reset_index()


#: Dataset-level A1 properties: median over the roster of each model's label-free value.
A1_PROPERTIES = {"a1_consensus_agreement": "consensus_agreement",
                 "a1_mean_top_probability": "mean_top_probability"}


def a1_dataset_properties(dataset_diagnostics: pd.DataFrame, *, roster) -> pd.DataFrame:
    """Per dataset: the median over ALL roster models of the leave-one-out consensus top
    agreement and of the mean top probability (label-free, A1); undefined unless every roster
    model has a value on that dataset."""
    data = dataset_diagnostics[dataset_diagnostics.provider.isin(roster)] if len(dataset_diagnostics) else None
    out = pd.DataFrame({"dataset_id": pd.Series([] if data is None else sorted(data.dataset_id.unique()),
                                                dtype=object)})
    for name, column in A1_PROPERTIES.items():
        if data is None or column not in data:
            out[name] = np.nan
            continue
        stats = data.groupby("dataset_id")[column].agg(["median", "count"])
        out[name] = out.dataset_id.map(stats["median"].where(stats["count"].eq(len(set(roster)))))
    return out


def model_level_properties(properties, redundancy, dataset_diagnostics, *, roster) -> pd.DataFrame:
    """Per dataset x roster model: the dataset properties, with the model's own decision
    redundancy (all rows, 200-row pilot) and A1 values replacing the dataset medians."""
    out = properties.merge(pd.DataFrame({"provider": sorted(set(roster))}), how="cross")
    own = []
    if redundancy is not None and not redundancy.empty:
        columns = {"r2": "decision_redundancy_r2", "pilot_r2": "pilot_redundancy_r2"}
        own.append(redundancy[["dataset_id", "provider", *[c for c in columns if c in redundancy]]]
                   .rename(columns=columns))
    if dataset_diagnostics is not None and not dataset_diagnostics.empty:
        columns = {c: n for n, c in A1_PROPERTIES.items() if c in dataset_diagnostics}
        own.append(dataset_diagnostics[["dataset_id", "provider", *columns]].rename(columns=columns))
    for table in own:
        names = [c for c in table if c not in ("dataset_id", "provider")]
        out = out.drop(columns=names, errors="ignore").merge(table, on=["dataset_id", "provider"],
                                                             how="left", validate="one_to_one")
    return out


def per_model_usefulness(gains: pd.DataFrame, *, datasets=None) -> pd.DataFrame:
    """Equal-dataset mean gain on the declared dataset roster, per provider, predictor and mode.

    Raw gain is in task-specific units (AUC or R^2), so it is averaged only within a task
    family (``task_family`` classification/regression). Rows with ``task_family == "all"``
    average the unit-free headroom share over all datasets and leave ``raw_gain`` empty.
    Incomplete outcomes keep their coverage counts and have no comparable mean.
    """
    data, tasks = _single_decision_rows(gains, datasets)
    if data.empty:
        return pd.DataFrame()
    keys = ["model_id", "mode", "provider"]
    if data.duplicated([*keys, "dataset_id"]).any():
        raise ValueError("Several usefulness scores for one decision model, predictor, mode and dataset")
    values = ["raw_gain", "headroom_share"]
    scoped = pd.concat([data, data.assign(task_family="all", raw_gain=np.nan)], ignore_index=True)
    out = scoped.groupby([*keys, "task_family"], as_index=False).agg(
        raw_gain=("raw_gain", "mean"), headroom_share=("headroom_share", "mean"),
        datasets=("dataset_id", "nunique"), raw_gain_datasets=("raw_gain", "count"),
        headroom_share_datasets=("headroom_share", "count"))
    expected = tasks.map(task_family).value_counts().to_dict() | {"all": len(tasks)}
    out["expected_datasets"] = out.task_family.map(expected)
    for value in values:
        out[value] = out[value].where(out[f"{value}_datasets"].eq(out.expected_datasets))
    return out


def _single_decision_rows(gains, datasets=None):
    """Single-model decision rows on the declared datasets, with mode, provider and task family,
    and the declared dataset task types."""
    data = gains[gains.family.eq("decision") & ~gains.representation.str.endswith("/median")].copy()
    if data.empty:
        return data, pd.Series(dtype=object)
    if datasets is None:
        from src.data.loaders import load_catalog
        from src.data.selection import selected_entries
        from src.utils.config import load_yaml

        semantics = load_yaml("dataset_semantics")["datasets"]
        entries = selected_entries(load_catalog(), load_yaml("B1"))
        datasets = pd.DataFrame([{"dataset_id": e["id"], "task_type": semantics[e["id"]]["task_type"]}
                                 for e in entries])
    tasks = datasets.set_index("dataset_id", verify_integrity=True).task_type
    data = data[data.dataset_id.isin(tasks.index)].copy()
    if not data.task_type.eq(data.dataset_id.map(tasks)).all():
        raise ValueError("Decision gains disagree with the declared dataset task types")
    parts = data.representation.str.split("/")
    data["mode"], data["provider"] = parts.str[1], parts.str[2]
    data["task_family"] = data.task_type.map(task_family)
    values = ["raw_gain", "headroom_share"]
    data[values] = data[values].replace([np.inf, -np.inf], np.nan)
    return data, tasks


def _gain_associations(units, properties, *, unit, by, n_permutations, seed, min_units, n_boot=0,
                       row_properties=()):
    """Raw gain within each family and headroom share across families, with one BH adjustment."""
    from src.evaluation.moderator_statistics import benjamini_hochberg

    parts = []
    for outcome, rows in (("raw_gain", units[units.task_family.ne("all")]),
                          ("headroom_share", units[units.task_family.eq("all")])):
        if rows.empty:
            continue
        out = associations(rows, properties, by=by, unit=unit, outcome=outcome,
                           n_permutations=n_permutations, seed=seed, min_units=min_units,
                           n_boot=n_boot, row_properties=row_properties)
        if not out.empty:
            parts.append(out.assign(outcome=outcome))
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    out["q_value_bh"] = benjamini_hochberg(out.p_value)
    return out


def contrast_gains(gains: pd.DataFrame, medians: pd.DataFrame, contrasts: dict) -> pd.DataFrame:
    """Per dataset and predictor, each configured gain contrast: an arm's gain over the non-text
    baseline or over a reference arm, in raw units and as a share of the same predictor's
    baseline headroom (so decomposition shares add up). Arms are single representations or
    medians over the decision-model roster."""
    keys = ["dataset_id", "task_type", "model_id"]
    values = ["baseline", "raw_gain", "headroom_share"]
    columns = [*keys, "contrast", "representation", *values]
    pool = pd.concat([gains, medians], ignore_index=True)
    parts = []
    for name, spec in contrasts.items():
        arm = pool[pool.representation.eq(spec["arm"])][[*keys, *values]]
        label, reference = spec["arm"], spec.get("reference", "baseline")
        if reference != "baseline":
            other = pool[pool.representation.eq(reference)][[*keys, *values]]
            arm = arm.merge(other, on=keys, suffixes=("", "_reference"), validate="one_to_one")
            if not np.allclose(arm.baseline.astype(float), arm.baseline_reference.astype(float), rtol=0, atol=1e-12):
                raise ValueError(f"{name}: arm and reference have different no-text baselines")
            arm = arm.assign(raw_gain=arm.raw_gain - arm.raw_gain_reference,
                             headroom_share=arm.headroom_share - arm.headroom_share_reference)
            label = f"{spec['arm']} - {reference}"
        parts.append(arm.assign(contrast=name, representation=label)[columns])
    frames = [p for p in parts if not p.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)


def dataset_associations(gains, properties, *, primary=(), primary_contrast=None, n_permutations=5000,
                         seed=SEED, min_units=5, n_boot=0):
    """Relate each dataset property and the predictor's baseline headroom to comparable gains,
    per predictor and contrast (or representation): headroom share over all datasets, raw gain
    within each task family.

    Two Benjamini-Hochberg families (owner request 3 December 2026): ``primary`` rows are the
    declared moderators against the primary contrast's headroom share; every other row is
    ``exploratory``. A raw column whose log10 version is present is dropped (identical ranks
    would only duplicate tests in the family).
    """
    from src.evaluation.moderator_statistics import benjamini_hochberg

    if gains.empty:
        return pd.DataFrame()
    duplicates = [c.removeprefix("log10_") for c in properties
                  if c.startswith("log10_") and c.removeprefix("log10_") in properties]
    properties = properties.drop(columns=duplicates)
    data = gains.assign(baseline_headroom=1 - gains.baseline)
    units = pd.concat([data.assign(task_family=data.task_type.map(task_family)),
                       data.assign(task_family="all")], ignore_index=True)
    by = ("model_id", *(("contrast",) if "contrast" in data else ()), "representation", "task_family")
    out = _gain_associations(units, properties, unit="dataset_id", by=by, n_permutations=n_permutations,
                             seed=seed, min_units=min_units, n_boot=n_boot,
                             row_properties=("baseline_headroom",))
    if out.empty:
        return out
    contrast = out.contrast if "contrast" in out else out.representation
    primary_rows = out.property.isin(primary) & contrast.eq(primary_contrast) & out.outcome.eq("headroom_share")
    out["role"] = np.where(primary_rows, "primary", "exploratory")
    for role in ("primary", "exploratory"):
        rows = out.role.eq(role)
        out.loc[rows, "q_value_bh"] = benjamini_hochberg(out.loc[rows, "p_value"])
    return out


def model_relations(usefulness: pd.DataFrame, diagnostics: pd.DataFrame, *, decision_gains=None,
                    dataset_diagnostics=None, n_permutations=5000, seed=SEED, min_units=5,
                    n_boot=0) -> pd.DataFrame:
    """Relate comparable per-model usefulness to Group A diagnostics, with one BH adjustment.

    With `decision_gains`, `dataset_diagnostics` and n_boot > 0, each rho gets a 95% percentile
    interval from a dataset-cluster bootstrap: datasets are resampled, and every model's
    usefulness and dataset-level diagnostics are re-averaged over the drawn datasets.
    """
    if usefulness.empty or diagnostics is None or len(diagnostics.columns) <= 1:
        return pd.DataFrame()
    out = _gain_associations(usefulness, diagnostics, unit="provider", by=("model_id", "mode", "task_family"),
                             n_permutations=n_permutations, seed=seed, min_units=min_units)
    if out.empty or not n_boot or decision_gains is None:
        return out
    from src.evaluation.moderators import spearman_rows

    gains, _ = _single_decision_rows(decision_gains, decision_gains[["dataset_id", "task_type"]].drop_duplicates())
    families = gains.drop_duplicates("dataset_id").set_index("dataset_id").task_family
    wide = {o: gains.pivot_table(index=["model_id", "mode", "provider"], columns="dataset_id", values=o,
                                 aggfunc="first") for o in ("raw_gain", "headroom_share")}
    per_dataset = dataset_diagnostics if dataset_diagnostics is not None else pd.DataFrame(columns=["provider"])
    covariates = {c: per_dataset.pivot_table(index="provider", columns="dataset_id", values=c, aggfunc="first")
                  for c in per_dataset if c not in ("provider", "dataset_id")}
    constants = diagnostics.set_index("provider")
    rng = np.random.default_rng(seed)
    draws = {}
    for i, row in out[out.spearman_rho.notna()].iterrows():
        cell = usefulness[usefulness.model_id.eq(row.model_id) & usefulness["mode"].eq(row["mode"])
                          & usefulness.task_family.eq(row.task_family)]
        cell = cell.merge(diagnostics[["provider", row.property]], on="provider")
        providers = sorted(cell.dropna(subset=[row.outcome, row.property]).provider)
        useful = wide[row.outcome].loc[(row.model_id, row["mode"])].reindex(providers)
        if row.task_family != "all":
            useful = useful.loc[:, families.reindex(useful.columns).eq(row.task_family).to_numpy()]
        values = covariates.get(row.property)
        universe = sorted(set(useful.columns) | (set(values.columns) if values is not None else set()))
        if len(universe) not in draws:  # common resamples for every row over the same universe size
            picks = rng.integers(0, len(universe), (n_boot, len(universe)))
            draws[len(universe)] = np.stack([np.bincount(d, minlength=len(universe)) for d in picks]).astype(float)
        weights = draws[len(universe)]
        means = _cluster_means(useful.reindex(columns=universe).to_numpy(float), weights)
        if values is not None:
            covariate = _cluster_means(values.reindex(index=providers, columns=universe).to_numpy(float), weights)
        else:  # a model constant (size): the same value in every draw
            covariate = np.broadcast_to(constants.loc[providers, row.property].to_numpy(float), means.shape)
        low, high, _ = _percentile_interval(spearman_rows(covariate, means))
        out.loc[i, ["ci_low", "ci_high"]] = low, high
    return out


def dataset_model_associations(gains: pd.DataFrame, dataset_diagnostics: pd.DataFrame, *, diagnostics,
                               roster, outcome="headroom_share", n_permutations=5000, n_boot=2000,
                               seed=SEED, min_units=5, unavailable=None) -> pd.DataFrame:
    """Per predictor and dataset x model diagnostic: does the decision model whose both-view
    gain is larger on a dataset also differ on the diagnostic there?

    ``mean_within_rho`` is Spearman rho across decision models within each dataset (at least
    `min_units` models), averaged with equal dataset weight; its 95% interval resamples
    datasets and its two-sided p-value permutes the diagnostic across models within every
    dataset (BH across the table). ``pooled_rho`` pools all dataset x model cells, with a
    dataset-cluster bootstrap interval only (between-dataset differences enter it).
    Diagnostics absent from the inputs keep a row with their status (`unavailable`).
    """
    from src.evaluation.moderator_statistics import benjamini_hochberg
    from src.evaluation.moderators import spearman_rows

    columns = ["model_id", "diagnostic", "outcome", "datasets", "cells", "mean_within_rho",
               "within_ci_low", "within_ci_high", "p_value", "pooled_rho", "pooled_ci_low",
               "pooled_ci_high", "status", "q_value_bh"]
    cells = gains[gains.family.eq("decision") & gains.representation.str.startswith("decision/both/")
                  & ~gains.representation.str.endswith("/median")].copy()
    cells["provider"] = cells.representation.str.split("/").str[2]
    cells = cells[cells.provider.isin(roster)]
    rows = []
    for model, group in cells.groupby("model_id", sort=True):
        for name in diagnostics:
            row = {"model_id": model, "diagnostic": name, "outcome": outcome, "datasets": 0, "cells": 0}
            if name not in dataset_diagnostics:
                rows.append(row | {"status": (unavailable or {}).get(name, "diagnostic_absent")})
                continue
            pair = (group.merge(dataset_diagnostics[["provider", "dataset_id", name]], on=["provider", "dataset_id"])
                    .replace([np.inf, -np.inf], np.nan).dropna(subset=[outcome, name]))
            blocks = [(d[name].to_numpy(float), d[outcome].to_numpy(float)) for _, d in pair.groupby("dataset_id")]
            within = [(x, y) for x, y in blocks if len(x) >= min_units and np.ptp(x) > 0 and np.ptp(y) > 0]
            row.update(datasets=len(within), cells=len(pair))
            rng = np.random.default_rng(seed)
            if len(within) >= min_units:
                rhos = np.array([spearman_rows(x, y)[0] for x, y in within])
                observed = float(rhos.mean())
                draws = rng.integers(0, len(rhos), (n_boot, len(rhos)))
                low, high, _ = _percentile_interval(rhos[draws].mean(axis=1)) if n_boot else (np.nan, np.nan, 0)
                null = np.mean([spearman_rows(np.stack([x[rng.permutation(len(x))] for _ in range(n_permutations)]),
                                              np.broadcast_to(y, (n_permutations, len(y))))
                                for x, y in within], axis=0) if n_permutations else np.array([])
                p = (float((1 + np.sum(np.abs(null) >= abs(observed) - 1e-12)) / (1 + len(null)))
                     if len(null) else np.nan)
                pooled = spearman_rows(pair[name].to_numpy(float), pair[outcome].to_numpy(float))[0]
                samples = []
                for _ in range(n_boot):
                    chosen = [blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]
                    samples.append(spearman_rows(np.concatenate([x for x, _ in chosen]),
                                                 np.concatenate([y for _, y in chosen]))[0])
                pooled_low, pooled_high, _ = _percentile_interval(samples)
                row.update(mean_within_rho=observed, within_ci_low=low, within_ci_high=high, p_value=p,
                           pooled_rho=float(pooled), pooled_ci_low=pooled_low, pooled_ci_high=pooled_high,
                           status="estimated")
            else:
                row["status"] = "too_few_datasets"
            rows.append(row)
    out = pd.DataFrame(rows, columns=columns)
    if not out.empty:
        out["q_value_bh"] = benjamini_hochberg(out.p_value.astype(float))
    return out


# ------------------------------------------------------------------ B4: predict in advance


def _ridge_fit_predict(x_train, y_train, x_test, alpha):
    mean, scale = x_train.mean(axis=0), x_train.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    z = (x_train - mean) / scale
    zt = (x_test - mean) / scale
    y_mean = y_train.mean()
    coef = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y_train - y_mean))
    return zt @ coef + y_mean


def _lodo_inputs(outcome, properties, *, features, unit, value, on, sort=False):
    """Rows with the outcome and every feature defined (sorted by `on`, unit first, if asked)."""
    if len(features) > 2:
        raise ValueError("The prespecified LODO rule uses at most two properties")
    if value == "raw_gain" and "task_type" in outcome and outcome.task_type.map(task_family).nunique() > 1:
        raise ValueError("Raw AUC and R² gains cannot be pooled by a LODO rule")
    data = (outcome[[*on, value]].merge(properties[[*on, *features]], on=on, validate="one_to_one")
            .replace([np.inf, -np.inf], np.nan).dropna())
    data = (data.sort_values(on, kind="stable") if sort else data).reset_index(drop=True)
    return data, data[list(features)].to_numpy(float), data[value].to_numpy(float), \
        pd.factorize(data[unit], sort=True)[0]


def _lodo_fit(x, y, units, alpha):
    """Leave one unit (all its rows) out: standardisation, ridge and intercept use only the
    other units; fewer than three training units leave the prediction undefined."""
    predicted = np.full(len(y), np.nan)
    for held in np.unique(units):
        train = units != held
        if len(np.unique(units[train])) >= 3:
            predicted[~train] = _ridge_fit_predict(x[train], y[train], x[~train], alpha)
    return predicted


def lodo_predictions(outcome: pd.DataFrame, properties: pd.DataFrame, *, features,
                     alpha=1.0, unit="dataset_id", value="raw_gain", on=None) -> pd.DataFrame:
    """Leave-one-dataset-out predicted gain from <= 2 prespecified label-free properties.

    `on` (default: the dataset) keys one row; with ``on=("dataset_id", "provider")`` the rule
    predicts every model's gain on the held-out dataset from models x other datasets."""
    on = [unit] if on is None else list(on)
    data, x, y, units = _lodo_inputs(outcome, properties, features=features, unit=unit, value=value, on=on)
    predicted = _lodo_fit(x, y, units, alpha)
    keep = np.isfinite(predicted)
    return data.loc[keep, on].assign(actual=y[keep], predicted=predicted[keep]).reset_index(drop=True)


def _lodo_score(predicted, actual, threshold):
    """Rank correlation, use/don't-use accuracy and realised gain (equal weight per row; the
    callers' complete grids give every dataset the same number of rows)."""
    from src.evaluation.moderators import spearman_rows

    use, helpful = predicted > threshold, actual > threshold
    rho = (spearman_rows(predicted, actual)[0]
           if len(np.unique(predicted)) > 1 and len(np.unique(actual)) > 1 else np.nan)
    return float(rho), float((use == helpful).mean()), float(np.where(use, actual, 0).mean())


def lodo_evaluation(predictions: pd.DataFrame, *, threshold=0.0, n_shuffles=2000, seed=SEED,
                    outcome=None, properties=None, features=None, alpha=1.0, unit="dataset_id",
                    value="raw_gain", on=None) -> dict:
    """Rank correlation, use/don't-use accuracy, regret against always/never and a shuffle null.

    Use the decision features when the predicted gain exceeds `threshold`. Realised gain of a
    policy = mean over datasets of (actual gain if used else 0); regret = oracle - realised.
    The null permutes whole datasets' gains (every row of a dataset moves together) and refits
    the whole LODO rule, so it respects the leave-one-dataset-out structure.
    """
    on = [unit] if on is None else list(on)
    datasets = int(predictions[unit].nunique()) if len(predictions) else 0
    if datasets < 3:
        return {"datasets": datasets, "cells": len(predictions), "status": "too_few_datasets"}
    predicted, actual = predictions.predicted.to_numpy(float), predictions.actual.to_numpy(float)
    rho, accuracy, realised = _lodo_score(predicted, actual, threshold)
    oracle = float(np.maximum(actual, 0).mean())
    result = dict(datasets=datasets, cells=len(predictions), spearman_rho=rho, use_accuracy=accuracy,
                  realised_gain=realised, always_gain=float(actual.mean()), never_gain=0.0,
                  oracle_gain=oracle, regret=oracle - realised,
                  regret_always=oracle - float(actual.mean()), regret_never=oracle,
                  status="estimated" if np.isfinite(rho) else "rank_correlation_undefined")
    if outcome is not None and properties is not None and n_shuffles:
        data, x, y, units = _lodo_inputs(outcome, properties, features=features, unit=unit, value=value,
                                         on=on, sort=True)
        n_units = units.max() + 1
        others = [k for k in on if k != unit]
        width = len(y) // n_units
        same = len(y) == n_units * width and np.bincount(units).min() == width
        if same and others:
            grid = data[others].to_numpy().reshape(n_units, width, -1)
            same = bool((grid == grid[:1]).all())
        if not same:
            raise ValueError("The shuffle null needs the same rows (models) for every dataset")
        blocks = y.reshape(n_units, width)
        rng = np.random.default_rng(seed)
        null_rho, null_acc = [], []
        for _ in range(n_shuffles):
            shuffled = blocks[rng.permutation(n_units)].ravel()
            table = _lodo_fit(x, shuffled, units, alpha)
            keep = np.isfinite(table)
            if len(np.unique(units[keep])) >= 3:
                r, a, _ = _lodo_score(table[keep], shuffled[keep], threshold)
                null_rho.append(r)
                null_acc.append(a)
        null_rho, null_acc = np.asarray(null_rho, float), np.asarray(null_acc, float)
        valid = null_rho[np.isfinite(null_rho)]  # undefined null correlations are not exceedances
        result.update(shuffle_p_rho=float((1 + np.sum(valid >= rho)) / (1 + len(valid)))
                      if np.isfinite(rho) and len(valid) else np.nan,
                      shuffle_p_accuracy=float((1 + np.sum(null_acc >= accuracy)) / (1 + len(null_acc))),
                      shuffles=len(null_rho), valid_rho_shuffles=len(valid))
    return result


def lodo_input_sets(outcome: pd.DataFrame, properties: pd.DataFrame, *, input_sets, alpha=1.0,
                    threshold=0.0, n_shuffles=2000, seed=SEED, unit="dataset_id", value="raw_gain",
                    on=None):
    """The same LODO rule, outcome and shuffle null on several prespecified input sets.

    All sets use one common dataset cohort: datasets with the outcome and every property of
    every set defined (with `on` naming several keys, also every row of the complete grid,
    e.g. every roster model), so the sets differ only in their inputs. A set whose property is
    undefined on every dataset (its source export is absent) is reported as
    ``properties_unavailable`` and does not shrink the cohort of the others. Returns
    (predictions, summary); both carry `input_set` and its `claim`, and the summary lists
    excluded datasets.
    """
    on = [unit] if on is None else list(on)
    needed = sorted({f for spec in input_sets.values() for f in spec["properties"]})
    missing = [f for f in needed if f not in properties]
    if missing:
        raise ValueError(f"Prespecified LODO properties are absent: {missing}")
    defined = {f for f in needed if np.isfinite(properties[f].to_numpy(dtype=float)).any()}
    usable = {name: spec for name, spec in input_sets.items() if set(spec["properties"]) <= defined}
    needed = sorted({f for spec in usable.values() for f in spec["properties"]})
    data = outcome[[*on, value]].merge(properties[[*on, *needed]], on=on, how="outer", validate="one_to_one")
    complete = pd.Series(np.isfinite(data[[value, *needed]].to_numpy(dtype=float)).all(axis=1), index=data.index)
    others = [k for k in on if k != unit]
    width = len(data[others].drop_duplicates()) if others else 1
    by_unit = complete.groupby(data[unit])
    cohort = set(by_unit.all()[by_unit.all() & by_unit.size().eq(width)].index)
    excluded = sorted(set(data[unit]) - cohort)
    outcome = outcome[outcome[unit].isin(cohort)]
    properties = properties[properties[unit].isin(cohort)]
    rows, summary = [], []
    for name, spec in input_sets.items():
        record = {"input_set": name, "claim": spec["claim"], "outcome": value,
                  "properties": ",".join(spec["properties"]), "excluded_datasets": ",".join(excluded)}
        if name not in usable:
            summary.append(record | {"datasets": 0, "status": "properties_unavailable"})
            continue
        predictions = lodo_predictions(outcome, properties, features=spec["properties"], alpha=alpha,
                                       unit=unit, value=value, on=on)
        rows.append(predictions.assign(input_set=name, claim=spec["claim"], outcome=value))
        summary.append(record | lodo_evaluation(predictions, threshold=threshold, n_shuffles=n_shuffles,
                                                seed=seed, outcome=outcome, properties=properties,
                                                features=spec["properties"], alpha=alpha, unit=unit,
                                                value=value, on=on))
    columns = [*on, "actual", "predicted", "input_set", "claim", "outcome"]
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=columns)), pd.DataFrame(summary)


# ------------------------------------------------------------------ B4: redundancy


def pilot_rows(n_rows: int, *, dataset_id: str, size: int = 200, seed: int = SEED) -> np.ndarray:
    """Fixed label-free pilot: the `size` row positions with the smallest seeded hash.

    The hash of (seed, dataset ID, row position in the loaded dataset) never reads a target,
    feature value or decision output, so the same rows would be requested before extraction.
    In a real deployment the pilot costs `size` decision requests per model.
    """
    keys = [hashlib.sha256(f"{seed}:{dataset_id}:{i}".encode()).digest() for i in range(n_rows)]
    order = sorted(range(n_rows), key=keys.__getitem__)
    return np.sort(np.asarray(order[:min(size, n_rows)], dtype=int))


def pilot_redundancy(non_text: pd.DataFrame, decision: np.ndarray, *, dataset_id, task_type,
                     size=200, seed=SEED, folds=5, alpha=1.0) -> dict:
    """`decision_redundancy` on the fixed pilot only, with `folds`-fold CV inside the pilot.

    Folds assign pilot rows by their position in hash order, so they are label-free too.
    """
    rows = pilot_rows(len(non_text), dataset_id=dataset_id, size=size, seed=seed)
    rank = np.argsort(np.argsort([hashlib.sha256(f"{seed}:{dataset_id}:{r}".encode()).digest()
                                  for r in rows]))
    splits = [{"train": [i for i, q in enumerate(rank) if q % folds != k],
               "test": [i for i, q in enumerate(rank) if q % folds == k]} for k in range(folds)]
    result = decision_redundancy(non_text.iloc[rows].reset_index(drop=True),
                                 np.asarray(decision, float)[rows], splits, task_type=task_type,
                                 alpha=alpha)
    # `rows` of the result counts the pilot rows that have a decision output; keep it apart
    # from the pilot size so a sparse-text dataset shows how many rows were scored.
    scored = {("pilot_scored_rows" if k == "rows" else f"pilot_{k}"): v for k, v in result.items()}
    return {"pilot_rows": len(rows), **scored}




def decision_redundancy(non_text: pd.DataFrame, decision: np.ndarray, splits, *, task_type,
                        alpha=1.0) -> dict:
    """How well the non-text columns predict a decision output (label-free).

    A ridge regression (training-fold imputation, scaling and one-hot encoding; alpha fixed)
    is fitted on the training rows of each label-independent fold and predicts the decision
    probabilities of its test rows. Only rows with a decision output enter. Returns the
    pooled out-of-fold R2 (variance-weighted over probability columns) and, for
    classification, the share of rows whose predicted top class equals the decision's.
    The target column is never read.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    from src.evaluation.models import FoldInput

    decision = np.asarray(decision, float)
    available = np.isfinite(decision).all(axis=1)
    predicted = np.full(decision.shape, np.nan)
    for fold in splits:
        train = np.asarray([i for i in fold["train"] if available[i]])
        test = np.asarray([i for i in fold["test"] if available[i]])
        if len(train) < 10 or not len(test):
            continue
        encoder = FoldInput().fit(non_text.iloc[train])
        x_train = encoder.transform(non_text.iloc[train], strings=True)
        x_test = encoder.transform(non_text.iloc[test], strings=True)
        numeric = encoder.numeric_ or ([] if encoder.categorical_ else
                                       ["__constant_no_non_text_features__"])
        model = make_pipeline(
            ColumnTransformer([
                ("numeric", make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler()),
                 numeric),
                ("categorical", OneHotEncoder(handle_unknown="ignore"), encoder.categorical_),
            ]),
            Ridge(alpha=alpha),
        ).fit(x_train, decision[train])
        predicted[test] = np.asarray(model.predict(x_test)).reshape(len(test), -1)
    rows = available & np.isfinite(predicted).all(axis=1)
    if rows.sum() < 10:
        return {"rows": int(rows.sum()), "r2": np.nan, "top_agreement": np.nan}
    truth, guess = decision[rows], predicted[rows]
    residual = ((truth - guess) ** 2).sum()
    total = ((truth - truth.mean(axis=0)) ** 2).sum()
    result = {"rows": int(rows.sum()), "r2": float(1 - residual / total) if total > 0 else np.nan}
    if task_type == "binary_classification":
        result["top_agreement"] = float(((truth[:, 0] > 0.5) == (guess[:, 0] > 0.5)).mean())
    else:
        result["top_agreement"] = float((truth.argmax(axis=1) == guess.argmax(axis=1)).mean())
    return result

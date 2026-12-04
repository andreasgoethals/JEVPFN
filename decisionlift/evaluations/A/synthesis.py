"""Group A synthesis: one model-level and one dataset-level table across A1, A2 and A3.

Everything here reads the three compact Group A exports through the `group_a` summaries; no raw
data, responses or features. Units of analysis:

* A dataset is the unit within an experiment. Per-column fields are averaged within a dataset
  (`group_a`), and every model-level value below is an equal-dataset median or mean.
* Raw quality never pools task families: classification ROC-AUC (binary AUC or multiclass macro
  one-vs-rest AUC, 9 datasets) and regression expected-level Spearman rho (9 datasets) stay
  separate. The only pooled quality is the unit-free mean within-dataset PERCENTILE of a model
  among the cohort (1 = best on that dataset, 0 = worst), averaged over all 18 datasets.
* The 16 decision models are a selected cohort, not independent replicates of anything. Their
  correlations are descriptive; the model bootstrap interval only shows how much one or two
  models move the coefficient.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from decisionlift.evaluations.A import group_a

N_BOOT = 2000
SEED = 0

#: Model-level measures in display order: (key, block, label, direction, datasets note).
#: direction +1 = higher is better, -1 = lower is better, 0 = descriptive (no better side).
MEASURES = (
    ("quality_percentile", "A1 quality", "Quality percentile", 1),
    ("classification_auc", "A1 quality", "ROC-AUC (cls.)", 1),
    ("regression_spearman", "A1 quality", "Spearman ρ (reg.)", 1),
    ("log_loss", "A1 calibration", "Log loss (cls.)", -1),
    ("ece", "A1 calibration", "ECE (cls.)", -1),
    ("mean_top_probability", "A1 outputs", "Top probability", 0),
    ("consensus_agreement", "A1 outputs", "Consensus top answer", 0),
    ("wording_excess", "A2 robustness", "Wording", -1),
    ("field_order_excess", "A2 robustness", "Field order", -1),
    ("option_order_excess", "A2 robustness", "Option order", -1),
    ("encoder_spearman", "A3 geometry", "Encoder distance ρ", 0),
    ("parameters_billion", "Size", "Parameters (B)", 0),
)
#: Further model-level values in `model_measures` (tables and the cohort position only).
EXTRA_MEASURES = (
    ("quality_rank", "A1 quality", "Mean quality rank", -1),
    ("mean_normalized_entropy", "A1 outputs", "Normalized entropy", 0),
    ("encoder_spearman_median", "A3 geometry", "Encoder distance ρ (median)", 0),
)
MEASURE_LABELS = {key: label for key, _, label, _ in (*MEASURES, *EXTRA_MEASURES)}
MEASURE_DIRECTION = {key: direction for key, _, _, direction in (*MEASURES, *EXTRA_MEASURES)}
MEASURE_BLOCK = {key: block for key, block, _, _ in MEASURES}
QUALITY_METRICS = ("classification_auc", "regression_spearman")
A2_COLUMNS = {"wording": "wording_excess", "field_order": "field_order_excess",
              "option_order": "option_order_excess"}


# ------------------------------------------------------------------------------ A1


def quality_by_dataset(a1_values: pd.DataFrame) -> pd.DataFrame:
    """Stand-alone quality per dataset and model with its within-dataset rank and percentile.

    ``a1_values`` is `group_a.a1_dataset_values`. Rank 1 is the best model on the dataset
    (average ranks for ties); percentile = (models - rank) / (models - 1), so 1 = best, 0 = worst.
    """
    columns = ["dataset_id", "task", "provider", "metric", "value", "rank", "models", "percentile"]
    if a1_values.empty:
        return pd.DataFrame(columns=columns)
    frame = a1_values[a1_values.metric.isin(QUALITY_METRICS)].dropna(subset=["value"]).copy()
    if frame.duplicated(["dataset_id", "provider"]).any():
        raise ValueError("More than one stand-alone quality value for a dataset and decision model")
    groups = frame.groupby("dataset_id").value
    frame["rank"] = groups.rank(ascending=False, method="average")
    frame["models"] = groups.transform("size")
    frame["percentile"] = np.where(frame.models > 1, (frame.models - frame["rank"]) / (frame.models - 1), np.nan)
    return frame[columns].reset_index(drop=True)


def calibration_by_dataset(quality: pd.DataFrame) -> pd.DataFrame:
    """Log loss and top-label ECE per classification dataset and model (A1 joint requests)."""
    columns = ["dataset_id", "task", "provider", "metric", "value"]
    if quality.empty:
        return pd.DataFrame(columns=columns)
    frame = quality[quality.status.eq("descriptive") & quality.metric.isin(["log_loss", "ece"])]
    return frame.rename(columns={"task_type": "task"})[columns].reset_index(drop=True)


def dataset_names(output_shape: pd.DataFrame) -> dict[str, str]:
    """Display name of each dataset as carried by the A1 export (labels only)."""
    if output_shape.empty or "dataset" not in output_shape:
        return {}
    return dict(output_shape[["dataset_id", "dataset"]].drop_duplicates("dataset_id").itertuples(index=False))


# ------------------------------------------------------------------------------ A3


def geometry_dataset_means(comparisons: pd.DataFrame) -> pd.DataFrame:
    """Per dataset and model: the A3 Spearman correspondence averaged over the three encoders."""
    columns = ["dataset", "provider", "spearman", "neighbour_overlap", "chance_overlap"]
    by_encoder = group_a.geometry_by_dataset(comparisons)
    if by_encoder.empty:
        return pd.DataFrame(columns=columns)
    return (by_encoder.groupby(["dataset", "provider"], sort=False)[columns[2:]].mean().reset_index()[columns])


# ------------------------------------------------------------------------------ model level


def model_measures(a1_values: pd.DataFrame, quality: pd.DataFrame, mode_effects: pd.DataFrame,
                   comparisons: pd.DataFrame, properties: pd.DataFrame) -> pd.DataFrame:
    """One row per decision model with every `MEASURES` value and its number of datasets.

    A1 values are medians over datasets (joint requests); the quality percentile is the mean over
    all datasets; A2 values are the equal-dataset mean excess total variation over replay on joint
    requests (as `group_a.excess_summary`); the A3 value is the equal-dataset mean of the
    encoder-averaged Spearman correlation. Columns ``n_<measure>`` count the datasets behind each
    value. Missing measurements stay missing (a model absent from an export has NaN).
    """
    providers = list(dict.fromkeys(properties.provider)) if not properties.empty else []
    out = pd.DataFrame({"provider": providers})
    props = properties.set_index("provider") if not properties.empty else pd.DataFrame()
    out["architecture_family"] = out.provider.map(props.get("architecture_family", pd.Series(dtype=object)))
    out["readout_type"] = out.provider.map(props.get("readout_type", pd.Series(dtype=object)))
    out["parameters_billion"] = pd.to_numeric(out.provider.map(props.get("parameters_billion", pd.Series(dtype=float))),
                                              errors="coerce")
    out["n_parameters_billion"] = out.parameters_billion.notna().astype(int)

    def put(name, values, how="median"):
        stats = values.groupby("provider").value.agg([how, "count"]) if not values.empty else pd.DataFrame()
        out[name] = out.provider.map(stats[how]) if not stats.empty else np.nan
        out[f"n_{name}"] = out.provider.map(stats["count"]).fillna(0).astype(int) if not stats.empty else 0

    for metric in ("classification_auc", "regression_spearman", "mean_top_probability",
                   "mean_normalized_entropy", "consensus_agreement"):
        put(metric, a1_values[a1_values.metric.eq(metric)] if not a1_values.empty else a1_values)
    ranked = quality_by_dataset(a1_values)
    put("quality_percentile", ranked.rename(columns={"value": "raw", "percentile": "value"}), how="mean")
    put("quality_rank", ranked.rename(columns={"value": "raw", "rank": "value"}), how="mean")
    calibration = calibration_by_dataset(quality)
    for metric in ("log_loss", "ece"):
        put(metric, calibration[calibration.metric.eq(metric)])
    excess = group_a.excess_by_dataset(mode_effects)
    joint = excess[excess["mode"].eq("joint")] if not excess.empty else excess
    for factor, name in A2_COLUMNS.items():
        part = joint[joint.factor.eq(factor)].rename(columns={"excess_tv": "value"}) if not joint.empty else \
            pd.DataFrame(columns=["provider", "value"])
        put(name, part.dropna(subset=["value"]), how="mean")
    geometry = geometry_dataset_means(comparisons).rename(columns={"spearman": "value"})
    put("encoder_spearman", geometry.dropna(subset=["value"]), how="mean")
    put("encoder_spearman_median", geometry.dropna(subset=["value"]), how="median")
    return out


def model_correlation(measures, left, right, *, n_boot=N_BOOT, seed=SEED):
    """Same paired model resamples in every figure, independent of row and panel order."""
    data = measures.sort_values("provider") if "provider" in measures else measures
    pair = data[[left, right]].apply(pd.to_numeric, errors="coerce").dropna()
    x, y = pair[left].to_numpy(), pair[right].to_numpy()
    n = len(x)
    if n < 3 or not np.ptp(x) or not np.ptp(y):
        return np.nan, np.nan, np.nan, n
    rho = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
    if n < 5 or n_boot < 1:
        return rho, np.nan, np.nan, n
    take = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    xs, ys = rankdata(x[take], axis=1), rankdata(y[take], axis=1)
    xs -= xs.mean(axis=1, keepdims=True)
    ys -= ys.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(xs, axis=1) * np.linalg.norm(ys, axis=1)
    valid = denominator > 0
    if not valid.any() or valid.sum() < n_boot / 2:
        return rho, np.nan, np.nan, n
    draws = np.sum(xs[valid] * ys[valid], axis=1) / denominator[valid]
    low, high = np.quantile(np.clip(draws, -1, 1), [0.025, 0.975])
    return rho, float(low), float(high), n


def correlation_matrix(measures: pd.DataFrame, columns, *, n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Spearman correlation between model-level measures, with a model-bootstrap 95% interval.

    Long table (left, right, rho, ci_low, ci_high, models) over models that have both values.
    The interval resamples MODELS with replacement; it is descriptive (the cohort is selected,
    not sampled) and is NaN below five shared models or when a resample is constant.
    """
    rows = []
    columns = [c for c in columns if c in measures]
    for i, left in enumerate(columns):
        for right in columns[i + 1:]:
            rho, low, high, n = model_correlation(measures, left, right, n_boot=n_boot, seed=seed)
            rows.append({"left": left, "right": right, "rho": rho, "ci_low": low, "ci_high": high, "models": n})
    return pd.DataFrame(rows, columns=["left", "right", "rho", "ci_low", "ci_high", "models"])


def cohort_position(measures: pd.DataFrame, provider: str, columns=None) -> pd.DataFrame:
    """Where one model sits among the models measured: value, cohort median and rank.

    ``rank_high`` counts from the highest value (1 = highest); ``rank_best`` counts from the best
    model where the measure has a better side (1 = best; NaN for descriptive measures), and
    ``better_than`` counts the other measured models it beats.
    """
    rows = []
    for column in columns or [key for key, *_ in MEASURES]:
        if column not in measures:
            continue
        values = measures.set_index("provider")[column].astype(float).dropna()
        if provider not in values.index:
            rows.append({"measure": column, "value": np.nan, "models": len(values),
                         "cohort_median": float(values.median()) if len(values) else np.nan,
                         "others_min": np.nan, "others_max": np.nan, "rank_high": np.nan, "rank_best": np.nan,
                         "better_than": np.nan})
            continue
        others = values.drop(provider)
        value = float(values[provider])
        direction = MEASURE_DIRECTION.get(column, 0)
        better = (np.nan if direction == 0 else
                  int((others < value).sum() if direction > 0 else (others > value).sum()))
        rows.append({"measure": column, "value": value, "models": len(values),
                     "cohort_median": float(values.median()), "others_min": float(others.min()),
                     "others_max": float(others.max()), "rank_high": int((others > value).sum() + 1),
                     "rank_best": np.nan if direction == 0 else len(others) - better + 1 - int((others == value).sum()),
                     "better_than": better})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------ dataset level


def dataset_profile(a1_values: pd.DataFrame, mode_effects: pd.DataFrame,
                    names: dict[str, str] | None = None) -> pd.DataFrame:
    """One row per dataset: cohort spread of stand-alone quality and A2 wording sensitivity.

    Quality is the task family's raw measure (ROC-AUC or regression rho). ``cohort_median``,
    ``q1``/``q3`` (interquartile range over models) and ``low``/``high`` (worst/best model)
    describe how hard a dataset is for all models and how much it separates them;
    ``wording_excess`` is the cohort median of the A2 per-dataset excess total variation of the
    three rewordings over replay on joint requests (NaN without the A2 export).
    """
    columns = ["dataset_id", "name", "task", "metric", "models", "cohort_median", "q1", "q3", "low", "high",
               "iqr", "wording_excess", "wording_models"]
    ranked = quality_by_dataset(a1_values)
    if ranked.empty:
        return pd.DataFrame(columns=columns)
    grouped = ranked.groupby(["dataset_id", "task", "metric"], sort=False).value
    out = grouped.agg(models="count", cohort_median="median", q1=lambda v: v.quantile(0.25),
                      q3=lambda v: v.quantile(0.75), low="min", high="max").reset_index()
    out["iqr"] = out.q3 - out.q1
    out["name"] = out.dataset_id.map(lambda d: (names or {}).get(d, d))
    excess = group_a.excess_by_dataset(mode_effects)
    wording = (excess[excess["mode"].eq("joint") & excess.factor.eq("wording")].dropna(subset=["excess_tv"])
               if not excess.empty else excess)
    if wording.empty:
        out["wording_excess"], out["wording_models"] = np.nan, 0
    else:
        stats = wording.groupby("dataset").excess_tv.agg(["median", "count"])
        out["wording_excess"] = out.dataset_id.map(stats["median"])
        out["wording_models"] = out.dataset_id.map(stats["count"]).fillna(0).astype(int)
    return out[columns]


def quality_matrix(a1_values: pd.DataFrame, profile: pd.DataFrame, model_order) -> pd.DataFrame:
    """Dataset x model raw quality, rows in task order then hardest last within the task."""
    ranked = quality_by_dataset(a1_values)
    if ranked.empty:
        return pd.DataFrame()
    from decisionlift.core.interfaces import TASK_TYPES

    rank = {t: i for i, t in enumerate(TASK_TYPES)}
    rows = profile.assign(_t=profile.task.map(rank)).sort_values(["_t", "cohort_median"], ascending=[True, False])
    wide = ranked.pivot(index="dataset_id", columns="provider", values="value")
    return wide.reindex(index=list(rows.dataset_id), columns=[p for p in model_order if p in wide.columns])


def difficulty_sensitivity(profile: pd.DataFrame) -> pd.DataFrame:
    """Within each task family: Spearman rho over datasets of cohort-median quality vs wording excess."""
    rows = []
    for family, tasks in (("classification", group_a.CLASSIFICATION), ("regression", ("regression",))):
        part = profile[profile.task.isin(tasks)].dropna(subset=["cohort_median", "wording_excess"])
        rho = (float(part.cohort_median.rank().corr(part.wording_excess.rank()))
               if len(part) >= 3 and part.wording_excess.nunique() > 1 else np.nan)
        rows.append({"family": family, "datasets": len(part), "rho": rho})
    return pd.DataFrame(rows)

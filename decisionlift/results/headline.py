"""Headline utility of decision models, from score records only (configured per suite).

The suite's `headline:` section (status `proposed_pending_owner_confirmation` until the owner
confirms the aggregate) declares:

* the paired gain: a decision model's features added to the SAME predictor, against that
  predictor's `baseline_arm` (identical text-availability flags, no decision block), as a share
  of the baseline's headroom, `(S_decision - S_baseline) / (1 - S_baseline)`, on five-fold means
  of the task's headline metric (ROC-AUC, macro one-vs-rest ROC-AUC or R²);
* the STRONG predictor set, chosen from the structured-only arm (which involves no decision
  model, so the choice cannot favour one): the `k` predictors with the highest equal-dataset mean
  structured-only score, or the declared `candidates` while no structured-only result exists;
* the primary utility: the gain averaged over the strong predictors, then over datasets with
  equal weight, with a percentile bootstrap interval over datasets.

Robustness views (never the headline): the full model x predictor matrix (weak predictors
appear only here), Kendall tau-b agreement of the model ranking between predictors, and the
share of datasets on which the model's best augmented score beats the best structured-only
system. Secondary: gain over a frozen-embedding reference and the share of the label-trained
(TAR) gain recovered. Elo is optional through a pluggable function (`elo: module:function`).
"""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd

from decisionlift.results.metrics import MINIMUM_HEADROOM, headroom_share
from decisionlift.results.scoring import HEADLINE_METRICS

SCORE_COLUMNS = ["evaluation", "kind", "component", "dataset", "arm", "predictor", "variant", "score"]
PROPOSED = "proposed_pending_owner_confirmation"


def bootstrap_ci(values, *, resamples: int = 2000, seed: int = 0, level: float = 0.95):
    """Percentile interval of the mean over resampled datasets (NaN below two values)."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), (resamples, len(values)))].mean(axis=1)
    tail = (1 - level) / 2
    return float(np.quantile(draws, tail)), float(np.quantile(draws, 1 - tail))


def headline_scores(records, task_types: dict) -> pd.DataFrame:
    """One row per (evaluation, component, dataset, arm, predictor, variant) with the headline
    metric of the dataset's task (records without it contribute nothing)."""
    rows = []
    for record in records:
        metric = HEADLINE_METRICS.get(task_types.get(record.dataset.name))
        if metric is None:
            continue
        for c in record.configurations:
            value = c.metrics.get(metric)
            if c.status == "ok" and isinstance(value, (int, float)) and c.predictor is not None:
                rows.append({"evaluation": record.evaluation, "kind": record.component.kind,
                             "component": record.component.name, "dataset": record.dataset.name,
                             "arm": c.arm, "predictor": c.predictor, "variant": c.feature_set,
                             "score": float(value)})
    return pd.DataFrame(rows, columns=SCORE_COLUMNS)


def _arm(scores, evaluation, arm, variant=None, component=None):
    part = scores[(scores.evaluation == evaluation) & (scores.arm == arm)]
    part = part[part.variant.isna()] if variant is None else part[part.variant == variant]
    return part if component is None else part[part.component == component]


def paired_gains(scores: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Per decision model, predictor and dataset: headroom-normalised gain over the baseline."""
    columns = ["component", "predictor", "dataset", "score", "baseline", "raw_gain", "gain"]
    evaluation = config["evaluation"]
    decision = _arm(scores, evaluation, config["decision_arm"])
    decision = decision[decision.kind == "decision"]
    baseline = _arm(scores, evaluation, config["baseline_arm"])[["predictor", "dataset", "score"]]
    if decision.empty or baseline.empty:
        return pd.DataFrame(columns=columns)
    if baseline.duplicated(["predictor", "dataset"]).any():
        raise ValueError("Several baseline scores for one predictor and dataset")
    merged = decision.merge(baseline.rename(columns={"score": "baseline"}), on=["predictor", "dataset"])
    merged["raw_gain"] = merged.score - merged.baseline
    merged["gain"] = headroom_share(merged.score.to_numpy(), merged.baseline.to_numpy())
    return merged[columns].reset_index(drop=True)


def strong_predictors(scores: pd.DataFrame, config: dict) -> tuple[list[str], str]:
    """The strong predictor set and how it was chosen (`structured_mean` or `declared_candidates`)."""
    rule = config["strong_predictors"]
    if rule.get("rule") != "top_k_structured_mean":
        raise ValueError(f"Unknown strong-predictor rule {rule.get('rule')!r}")
    structured = _arm(scores, config["evaluation"], rule["structured_arm"])
    if structured.empty:
        return list(rule["candidates"]), "declared_candidates"
    panel = structured.pivot(index="dataset", columns="predictor", values="score")
    # Keep the declared candidates until every candidate predictor has a common comparison panel.
    required = config.get("expected_datasets")
    if required:
        panel = panel.reindex(required)
    panel = panel.dropna(axis=1)
    if panel.shape[1] < int(rule["k"]) or not set(rule["candidates"]) <= set(panel):
        return list(rule["candidates"]), "declared_candidates"
    means = panel.mean().sort_values(ascending=False, kind="mergesort")
    return list(means.index[: int(rule["k"])]), "structured_mean"


def primary_utility(gains: pd.DataFrame, strong: list[str], interval: dict) -> pd.DataFrame:
    columns = ["component", "utility", "ci_low", "ci_high", "datasets", "strong_predictors_used"]
    part = gains[gains.predictor.isin(strong)]
    if part.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for component, group in part.groupby("component", sort=True):
        # A partial predictor grid otherwise changes the estimand as results arrive.
        per_dataset = group.pivot(index="dataset", columns="predictor", values="gain").reindex(
            columns=strong).dropna().mean(axis=1)
        low, high = bootstrap_ci(per_dataset.to_numpy(), resamples=int(interval.get("resamples", 2000)),
                                 seed=int(interval.get("seed", 0)), level=float(interval.get("level", 0.95)))
        rows.append({"component": component, "utility": float(np.nanmean(per_dataset)) if len(per_dataset) else np.nan,
                     "ci_low": low, "ci_high": high, "datasets": int(per_dataset.notna().sum()),
                     "strong_predictors_used": ",".join(sorted(set(group.predictor)))})
    return pd.DataFrame(rows, columns=columns)


def predictor_matrix(gains: pd.DataFrame) -> pd.DataFrame:
    """Mean gain over datasets for every model x predictor (strong and weak predictors)."""
    if gains.empty:
        return pd.DataFrame(columns=["component", "predictor", "gain", "datasets"])
    out = gains.groupby(["component", "predictor"]).agg(gain=("gain", "mean"), datasets=("gain", "count"))
    return out.reset_index()


def rank_agreement(matrix: pd.DataFrame) -> pd.DataFrame:
    """Kendall tau-b between the model rankings of every pair of predictors."""
    from scipy.stats import kendalltau

    columns = ["predictor_a", "predictor_b", "kendall_tau", "models"]
    if matrix.empty:
        return pd.DataFrame(columns=columns)
    wide = matrix.pivot(index="component", columns="predictor", values="gain")
    rows = []
    names = list(wide.columns)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = wide[[a, b]].dropna()
            tau = kendalltau(both[a], both[b]).statistic if len(both) >= 2 else np.nan
            rows.append({"predictor_a": a, "predictor_b": b, "kendall_tau": float(tau), "models": len(both)})
    return pd.DataFrame(rows, columns=columns)


def beats_best_structured(scores: pd.DataFrame, config: dict) -> pd.Series:
    """Share of datasets where the model's best augmented score beats the best structured-only one."""
    structured = _arm(scores, config["evaluation"], config["strong_predictors"]["structured_arm"])
    decision = _arm(scores, config["evaluation"], config["decision_arm"])
    decision = decision[decision.kind == "decision"]
    if structured.empty or decision.empty:
        return pd.Series(dtype=float)
    best = structured.groupby("dataset").score.max()
    mine = decision.groupby(["component", "dataset"]).score.max().reset_index()
    mine = mine[mine.dataset.isin(best.index)]
    mine["beats"] = mine.score.to_numpy() > best.loc[mine.dataset].to_numpy()
    return mine.groupby("component").beats.mean()


def reference_gain(scores: pd.DataFrame, gains: pd.DataFrame, strong: list[str], reference: dict) -> pd.Series:
    """Gain of the decision arm over a reference arm (e.g. frozen embeddings), strong predictors."""
    ref = _arm(scores, reference["evaluation"], reference["arm"], reference.get("variant"),
               reference.get("component"))[["predictor", "dataset", "score"]]
    part = gains[gains.predictor.isin(strong)]
    if ref.empty or part.empty:
        return pd.Series(dtype=float)
    merged = part.merge(ref.rename(columns={"score": "reference"}), on=["predictor", "dataset"])
    merged["over"] = headroom_share(merged.score.to_numpy(), merged.reference.to_numpy())
    panel = merged.pivot(index=["component", "dataset"], columns="predictor", values="over")
    return panel.reindex(columns=strong).dropna().mean(axis=1).groupby("component").mean()


def tar_share(scores: pd.DataFrame, gains: pd.DataFrame, strong: list[str], reference: dict,
              config: dict) -> pd.Series:
    """Mean raw decision gain / mean raw label-trained (TAR) gain, strong predictors and datasets."""
    tar = _arm(scores, reference["evaluation"], reference["arm"], reference.get("variant"),
               reference.get("component"))[["predictor", "dataset", "score"]]
    baseline = _arm(scores, config["evaluation"], config["baseline_arm"])[["predictor", "dataset", "score"]]
    part = gains[gains.predictor.isin(strong)]
    if tar.empty or baseline.empty or part.empty:
        return pd.Series(dtype=float)
    tar = tar.merge(baseline.rename(columns={"score": "baseline"}), on=["predictor", "dataset"])
    tar["tar_gain"] = tar.score - tar.baseline
    merged = part.merge(tar[["predictor", "dataset", "tar_gain"]], on=["predictor", "dataset"])
    out = {}
    for component, group in merged.groupby("component"):
        raw = group.pivot(index="dataset", columns="predictor", values="raw_gain").reindex(columns=strong)
        reference_gain = group.pivot(index="dataset", columns="predictor", values="tar_gain").reindex(columns=strong)
        common = raw.notna().all(axis=1) & reference_gain.notna().all(axis=1)
        denominator = reference_gain.loc[common].mean(axis=1).mean()
        out[component] = raw.loc[common].mean(axis=1).mean() / denominator if denominator > 0 else np.nan
    return pd.Series(out, dtype=float)


def elo(scores: pd.DataFrame, config: dict):
    """The optional pluggable Elo function (`module:function`), or None when not configured."""
    target = config.get("elo")
    if not target:
        return None
    module, _, name = str(target).partition(":")
    return getattr(importlib.import_module(module), name)(scores)


def leaderboard(scores: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, dict]:
    """Primary utility with interval, robustness and secondary views per decision model."""
    gains = paired_gains(scores, config)
    strong, chosen = strong_predictors(scores, config)
    table = primary_utility(gains, strong, config.get("interval", {}))
    expected = config.get("expected_datasets")
    if expected:
        # The comparison panel depends only on the structured controls. A submission cannot
        # gain a rank by returning predictions for its easiest datasets first.
        base = _arm(scores, config["evaluation"], config["baseline_arm"])
        controls = base.pivot(index="dataset", columns="predictor", values="score").reindex(
            index=expected, columns=strong)
        known = controls.notna().all().all()
        eligible = controls.le(1.0 - MINIMUM_HEADROOM).all(axis=1)
        table["eligible_datasets"] = int(eligible.sum()) if known else np.nan
        table["observed_utility"] = table.utility
        complete = table.datasets.eq(int(eligible.sum())) & bool(known) & table.datasets.gt(0)
        table["coverage_status"] = np.where(complete, "complete", "partial")
        table.loc[~complete, ["utility", "ci_low", "ci_high"]] = np.nan
    matrix = predictor_matrix(gains)
    agreement = rank_agreement(matrix)
    extra = {
        "beats_best_structured_rate": beats_best_structured(scores, config),
        "gain_over_frozen_embeddings": reference_gain(scores, gains, strong,
                                                      config.get("secondary", {}).get("frozen_embeddings", {}))
        if config.get("secondary", {}).get("frozen_embeddings") else pd.Series(dtype=float),
        "tar_gain_share": tar_share(scores, gains, strong, config["secondary"]["tar"], config)
        if config.get("secondary", {}).get("tar") else pd.Series(dtype=float),
    }
    for name, series in extra.items():
        table[name] = table.component.map(series) if not table.empty else pd.Series(dtype=float)
    context = {"status": config.get("status", PROPOSED), "strong_predictors": strong,
               "strong_predictor_rule": chosen, "mean_kendall_tau": float(agreement.kendall_tau.mean())
               if not agreement.empty else None, "elo": elo(scores, config)}
    return table, {"gains": gains, "matrix": matrix, "rank_agreement": agreement, **context}

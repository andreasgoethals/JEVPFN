"""A1 stand-alone quality and calibration figures (joint requests; reference only).

December 2026 revision: per-dataset quality and calibration are model x dataset maps, so each
decision model stays identifiable (rows, family-coloured names) and each dataset visible
(columns); a median column summarises each row. Reliability diagrams keep the median and
interquartile band over models per classification dataset, with at most three named models.
Every figure states that decision models are not tabular predictors.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from decisionlift.evaluations.A.zero_shot import (
    CLASSIFICATION_METRICS,
    REFERENCE_LABEL,
    REGRESSION_METRIC,
)
from decisionlift.reporting import layout, style
from decisionlift.reporting.decision_diagnostics import (
    _models,
    annotated_map,
    compact,
    dataset_columns,
    model_ticks,
    short,
)
from decisionlift.reporting.study import _ordered_datasets

DOT_COLOR = "#7A8794"


def _map_with_median(ax, frame, datasets, tasks, labels, names, *, cmap, norm, fmt):
    """Model x dataset cells plus a separated median-over-datasets column."""
    matrix = frame.pivot_table(index="provider", columns="dataset_id", values="value", aggfunc="mean").reindex(
        index=names, columns=datasets).to_numpy(float)
    median = np.nanmedian(np.where(np.isfinite(matrix), matrix, np.nan), axis=1, keepdims=True) \
        if np.isfinite(matrix).any() else np.full((len(names), 1), np.nan)
    gap = np.full((len(names), 1), np.nan)
    image = annotated_map(ax, np.hstack([matrix, gap, median]), cmap=cmap, norm=norm, fmt=fmt, fontsize=6.6)
    dataset_columns(ax, [*labels, "", "Median"], [*tasks, "regression", "regression"], rules=False)
    ax.get_xticklabels()[-1].set_color(style.TEXT_COLOR)
    ax.get_xticklabels()[-1].set_fontweight("semibold")
    for k in range(1, len(tasks)):
        if tasks[k] != tasks[k - 1]:
            ax.axvline(k - 0.5, color="white", lw=2.0)
    return image


def standalone_quality_map(scores, order=None):
    """Stand-alone ROC-AUC (classification) and Spearman rho (regression) per model and dataset."""
    scored = scores[scores.status.eq("descriptive")]
    families = [("classification", scored[scored.metric.isin(CLASSIFICATION_METRICS.values())]),
                ("regression", scored[scored.metric.eq(REGRESSION_METRIC)])]
    families = [(f, frame) for f, frame in families if not frame.empty]
    if not families:
        return
    names = [p for p in (order or _models(scored.provider)) if p in set(scored.provider)]
    widths = [frame.dataset_id.nunique() + 2 for _, frame in families]
    fig, axes = plt.subplots(1, len(families), figsize=(style.WIDTH_FULL, style.MAX_HEIGHT), sharey=True,
                             gridspec_kw={"width_ratios": widths}, squeeze=False)
    axes = axes[0]
    for k, (ax, (family, frame)) in enumerate(zip(axes, families)):
        datasets, tasks, catalog = _ordered_datasets(frame.dataset_id.unique())
        if family == "classification":
            cmap, norm, label = style.A_AUC_CMAP, Normalize(0.5, 1.0), "ROC-AUC (binary) / macro OvR ROC-AUC"
            title = f"{'ab'[k]}  Classification: ROC-AUC, N = {len(datasets)}"
        else:
            cmap, norm, label = style.A_RHO_CMAP, TwoSlopeNorm(0, -0.8, 0.8), "Spearman ρ, expected level vs target"
            title = f"{'ab'[k]}  Regression: Spearman ρ, N = {len(datasets)}"
        image = _map_with_median(ax, frame, datasets, tasks, [catalog[d] for d in datasets], names,
                                 cmap=cmap, norm=norm, fmt=compact)
        ax.set_title(title, fontsize=8)
        bar = fig.colorbar(image, ax=ax, orientation="horizontal", location="top", shrink=0.75, aspect=22, pad=0.01,
                           extend="min" if family == "classification" else "both")
        bar.set_label(label, fontsize=6.8)
        bar.ax.tick_params(labelsize=6.5)
    model_ticks(axes[0], names)
    axes[0].set_ylim(len(names) - 0.5, -0.5)
    fig.suptitle(REFERENCE_LABEL, fontsize=8, style="italic", x=0.01, ha="left")
    yield fig, "standalone_quality_map", (
        "Stand-alone quality of each decision model's stored joint-request probabilities, scored directly against "
        "the target without fitting or recalibration on every row with a joint request. Rows: models (order as in "
        "the model profile; name colour = architecture family); columns: datasets (name colour = task) and the "
        "median over them. (a) ROC-AUC for the binary and macro one-vs-rest ROC-AUC for the multiclass datasets "
        "(colour from 0.5 = chance; lower values share the lightest shade, the number is exact). (b) Spearman "
        "correlation between the expected evidence level (nine ordered levels −4 to +4 weighted by their "
        "probabilities) and the target, a rank measure not comparable with R². The two task families are never "
        "pooled. Log loss, Brier and ECE per dataset are in the score table."
    )


def calibration_map(overconfidence, scores=None, order=None):
    """Mean top-label confidence minus accuracy per model and classification dataset."""
    if overconfidence.empty:
        return
    names = [p for p in (order or _models(overconfidence.provider)) if p in set(overconfidence.provider)]
    datasets, tasks, catalog = _ordered_datasets(overconfidence.dataset_id.unique())
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, style.MAX_HEIGHT))
    bound = max(0.25, np.ceil(np.nanmax(np.abs(overconfidence.value)) * 4) / 4)
    image = _map_with_median(ax, overconfidence, datasets, tasks, [catalog[d] for d in datasets], names,
                             cmap=style.A_CALIBRATION_CMAP, norm=TwoSlopeNorm(0, -bound, bound),
                             fmt=lambda v: ("+" if v >= 0.005 else "") + compact(v))
    model_ticks(ax, names)
    ax.set_ylim(len(names) - 0.5, -0.5)
    bar = fig.colorbar(image, ax=ax, shrink=0.6, pad=0.02)
    bar.set_label("Mean confidence − accuracy\n(red over-, blue under-confident)", fontsize=7)
    bar.ax.tick_params(labelsize=7)
    fig.suptitle(REFERENCE_LABEL, fontsize=8, style="italic", x=0.01, ha="left")
    ax.set_title(f"Signed calibration gap on {len(datasets)} classification datasets (joint requests)", fontsize=8.5)
    yield fig, "calibration_map", (
        "Signed calibration gap of each decision model's stored joint-request probabilities: mean probability of "
        "the most probable class minus the share of rows on which that class is the target (exact ties share "
        "credit), over every scored row, computed from the exported reliability bins. Positive (red) = "
        "over-confident, negative (blue) = under-confident, 0 = confidence matches accuracy on average; its "
        "magnitude never exceeds the expected calibration error (ten equal-width bins, in the score table). Rows: "
        "models (order as in the model profile; name colour = architecture family); columns: classification "
        "datasets (name colour = task) and the median over them. No recalibration is applied."
    )


#: A reliability bin enters the median curve only when this many models populate it.
RELIABILITY_MIN_MODELS = 3
HIGHLIGHT_LIMIT = 3


def reliability_figure(reliability, highlight=()):
    """Top-label reliability per classification dataset: median over models, interquartile band.

    At most `HIGHLIGHT_LIMIT` named models are drawn individually in their provider colour.
    """
    if reliability.empty:
        return
    highlight = tuple(highlight)
    if len(highlight) > HIGHLIGHT_LIMIT:
        raise ValueError(f"At most {HIGHLIGHT_LIMIT} highlighted models")
    datasets, tasks, names = _ordered_datasets(reliability.dataset_id.unique())
    columns = 3
    rows = int(np.ceil(len(datasets) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 0.75 + 1.4 * rows)),
                             sharex=True, sharey=True, squeeze=False)
    models = reliability.provider.nunique()
    for ax, dataset, task in zip(axes.flat, datasets, tasks):
        frame = reliability[reliability.dataset_id.eq(dataset) & reliability["count"].gt(0)].copy()
        frame["centre"] = (frame.lower + frame.upper) / 2
        ax.plot([0, 1], [0, 1], color=style.WINDOW_COLOR, lw=0.8, ls=":")
        bins = frame.groupby("centre").accuracy.agg(
            models="count", median="median", q1=lambda v: v.quantile(0.25), q3=lambda v: v.quantile(0.75))
        bins = bins[bins.models >= RELIABILITY_MIN_MODELS].reset_index()
        ax.fill_between(bins.centre, bins.q1, bins.q3, color=DOT_COLOR, alpha=0.3, linewidth=0)
        ax.plot(bins.centre, bins["median"], color=style.MEDIAN_COLOR, lw=1.2, marker="o", ms=2)
        for provider in highlight:
            curve = frame[frame.provider.eq(provider)].sort_values("bin")
            ax.plot(curve.mean_confidence, curve.accuracy, lw=0.9, marker="o", ms=1.8,
                    color=style.DECISION_COLORS.get(provider, style.TEXT_COLOR))
        ax.set_title(names[dataset], loc="left", fontsize=7.5, color=style.TASK_COLORS[task])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=7)
        layout.light_grid(ax, axis="both")
    for ax in axes.flat[len(datasets):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        if ax.get_visible():
            ax.set_xlabel("Confidence (bin centre)", fontsize=7.5)
    fig.supylabel("Share correct", fontsize=8)
    fig.suptitle(REFERENCE_LABEL, fontsize=8, style="italic", x=0.01, ha="left")
    handles = [Line2D([], [], color=style.MEDIAN_COLOR, lw=1.2, marker="o", ms=2, label="Median over models"),
               Patch(color=DOT_COLOR, alpha=0.3, label="Interquartile range over models")]
    handles += [Line2D([], [], color=style.DECISION_COLORS.get(p, style.TEXT_COLOR), lw=0.9, label=short(p))
                for p in highlight]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=7.5)
    shown = (" Highlighted: " + ", ".join(short(p) for p in highlight)
             + " (own line at its bins' mean confidence)." if highlight else "")
    yield fig, "standalone_reliability", (
        f"Reliability of the stored joint-request probabilities of {models} decision models, one panel per "
        "classification dataset. Rows are grouped into ten equal-width bins of the top-label confidence; per bin "
        "and model the share of rows whose most probable class is the target (exact ties share credit). The dark "
        "line is the median and the band the interquartile range over the models that populate a bin, at the bin "
        f"centre; bins populated by fewer than {RELIABILITY_MIN_MODELS} models are omitted. Points below the dotted "
        "diagonal are over-confident. No recalibration is applied." + shown
    )


def direct_score_figures(scores, reliability=None, highlight=(), order=None):
    """Quality map, calibration map (from the reliability bins) and reliability diagrams."""
    from decisionlift.evaluations.A.group_a import overconfidence_by_dataset

    yield from standalone_quality_map(scores, order)
    if reliability is not None and not reliability.empty:
        yield from calibration_map(overconfidence_by_dataset(reliability), scores, order)
        yield from reliability_figure(reliability, highlight)

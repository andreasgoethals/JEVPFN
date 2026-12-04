"""A1 figures at final A4 width: model profile, confidence map, answer preference, agreement.

Every view uses distinct inputs (``unique_inputs`` weighting) of joint requests unless named
otherwise. Per-column text fields are averaged within a dataset first, so each dataset counts
once. Colour identifies a decision model's architecture family (`style.DECISION_FAMILY`), so
model identity is never reduced to an anonymous grey dot. December 2026 revision: the three
per-task agreement heatmaps became one matrix (classification below, regression above the
diagonal); the per-dataset output-shape dot plots became one model x dataset map.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

from decisionlift.reporting import layout, style
from decisionlift.reporting.decision_diagnostics import (
    _models,
    annotated_map,
    compact,
    data_order,
    dataset_columns,
    model_ticks,
)

TASKS = layout.TASK_LABELS
MODE_LABELS = {"joint": "joint requests", "per_column": "per-column requests"}
DOT_COLOR = "#7A8794"


def per_dataset(table, mode, metrics, weighting="unique_inputs"):
    """One value per dataset, model and mode: text fields averaged with equal weight."""
    if table.empty:
        return table
    frame = table[table.representation.eq(mode) & table.weighting.eq(weighting)]
    keys = ["dataset_id", "dataset", "task", "provider"]
    return frame.groupby(keys, sort=False)[metrics].mean().reset_index()


def _dataset_order(frame):
    rows = layout.ordered(frame.drop_duplicates("dataset")[["dataset", "task"]].sort_values("dataset"),
                          task="task")
    return rows.dataset.tolist(), rows.task.tolist()


def clustered_order(means: pd.DataFrame, names: list[str]) -> list[str]:
    """Average-linkage clustering of 1 - top-answer agreement (optimal leaf order)."""
    from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
    from scipy.spatial.distance import squareform

    if len(names) < 3:
        return names
    distance = pd.DataFrame(np.nan, index=names, columns=names)
    for row in means.itertuples():
        if row.model_a in distance.index and row.model_b in distance.index:
            distance.loc[row.model_a, row.model_b] = distance.loc[row.model_b, row.model_a] = 1 - row.top_agreement
    values = distance.to_numpy(float)
    np.fill_diagonal(values, 0)
    if not np.isfinite(values).all():
        fill = np.nanmax(values) if np.isfinite(values).any() else 1.0
        values = np.where(np.isfinite(values), values, fill)
    condensed = squareform(values, checks=False)
    tree = optimal_leaf_ordering(linkage(condensed, method="average"), condensed)
    return [names[i] for i in leaves_list(tree)]


# ------------------------------------------------------------------ architecture-family markers
# Kept for the synthesis model map (`model_map`), which marks families by shape.
FAMILY_LABELS = {"decoder_pointer_head": "Decoder, pointer head", "decoder_lm_head": "Decoder, LM-head labels",
                 "bidirectional_encoder": "Bidirectional backbone", "other": "Other backbone",
                 "undisclosed": "Hosted, undisclosed", "not stated": "Not stated"}
NOT_STATED_MARKER = "$?$"


def family_marker(family):
    """Architecture marker; a family no local source states is marked with a question mark."""
    return style.ARCHITECTURE_MARKERS.get(family, NOT_STATED_MARKER)


def _hollow(marker):
    return marker not in ("x", NOT_STATED_MARKER)


def family_handles(families, **kwargs):
    return [Line2D([], [], ls="none", marker=family_marker(f), ms=4, color=style.PREDICTOR_INK,
                   mfc="none" if _hollow(family_marker(f)) else style.PREDICTOR_INK,
                   label=FAMILY_LABELS.get(f, f), **kwargs) for f in dict.fromkeys(families)]


def _family_legend(fig, providers, extra=(), ncol=4):
    handles = style.family_handles(providers) + list(extra)
    fig.legend(handles=handles, loc="outside lower center", ncol=ncol, frameon=False, fontsize=7,
               columnspacing=1.1, handletextpad=0.3)


# ------------------------------------------------------------------ 1. Model profile strip

#: A1 profile panels: (metric, x label, fixed x-limits, dotted reference line).
PROFILE_PANELS = (
    ("mean_normalized_entropy", "Normalized entropy\n(0 certain, 1 uniform)", (0, 1), None),
    ("consensus_agreement", "Same top answer\nas consensus", (0, 1), None),
    ("classification_auc", "ROC-AUC\n(classification)", None, 0.5),
    ("overconfidence", "Confidence −\naccuracy (classif.)", None, 0.0),
    ("regression_spearman", "Spearman ρ\n(regression)", None, 0.0),
)
PANEL_NAMES = {"mean_normalized_entropy": "Uncertainty", "consensus_agreement": "Typicality",
               "classification_auc": "Discrimination", "overconfidence": "Calibration",
               "regression_spearman": "Regression rank"}
#: Rows of every A1 figure follow this metric's median over datasets (highest first).
ORDER_METRIC = "classification_auc"


def profile_order(values, roster=None):
    """A1 model order: median classification ROC-AUC over the nine datasets, highest first."""
    return data_order(values, ORDER_METRIC, roster=roster or _models(values.provider))


def model_profile_strip(values: pd.DataFrame, properties: pd.DataFrame | None = None, *, order=None):
    """A1 summary: one row per decision model, one panel per behaviour, one dot per dataset.

    ``values`` is `group_a.a1_profile_values` (or `a1_dataset_values`; absent metrics drop
    their panel). ``properties`` is accepted for compatibility; families come from `style`.
    """
    if values.empty:
        return
    providers = [p for p in (order or profile_order(values)) if p in set(values.provider)]
    panels = [p for p in PROFILE_PANELS if values.metric.eq(p[0]).any()]
    counts = {m: values[values.metric.eq(m)].dataset_id.nunique() for m, *_ in panels}
    height = min(style.MAX_HEIGHT, 1.65 + 0.17 * len(providers))
    fig, axes = plt.subplots(1, len(panels), sharey=True, figsize=(style.WIDTH_FULL, height), squeeze=False)
    axes = axes[0]
    for k, (ax, (metric, xlabel, limits, reference)) in enumerate(zip(axes, panels)):
        frame = values[values.metric.eq(metric)]
        for i, provider in enumerate(providers):
            v = frame.loc[frame.provider.eq(provider), "value"].dropna().to_numpy(float)
            if not len(v):
                continue
            jitter = np.linspace(-0.24, 0.24, len(v)) if len(v) > 1 else np.zeros(1)
            ax.scatter(v, i + jitter, s=7, color=style.decision_color(provider), alpha=0.65, linewidths=0, zorder=2)
            ax.plot([np.median(v)] * 2, [i - 0.38, i + 0.38], color=style.MEDIAN_COLOR, lw=1.7, zorder=3,
                    solid_capstyle="butt")
        if limits:
            ax.set_xlim(*limits)
        elif not frame.empty:
            low, high = np.nanmin(frame.value), np.nanmax(frame.value)
            pad = 0.04 * (high - low)
            ax.set_xlim(min(low - pad, reference - pad), max(high + pad, reference + pad))
        if reference is not None:
            ax.axvline(reference, color=style.WINDOW_COLOR, lw=0.7, ls=":", zorder=1)
        ax.set_title(f"{'abcde'[k]}  {PANEL_NAMES[metric]}\n    N = {counts[metric]}", fontsize=7.5)
        ax.set_xlabel(xlabel, fontsize=7)
        ax.tick_params(axis="x", labelsize=7)
        layout.light_grid(ax)
    model_ticks(axes[0], providers)
    axes[0].set_ylim(len(providers) - 0.5, -0.5)
    for ax in axes[1:]:
        ax.tick_params(axis="y", length=0)
    extra = [Line2D([], [], ls="none", marker="o", ms=3, color=DOT_COLOR, label="One dataset (model's colour)"),
             Line2D([], [], color=style.MEDIAN_COLOR, lw=1.7, label="Median over datasets")]
    _family_legend(fig, providers, extra, ncol=4)
    letters = {m: "abcde"[k] for k, (m, *_) in enumerate(panels)}
    parts = {
        "mean_normalized_entropy": "Shannon entropy of the answer distribution divided by the log of the number of "
                                   "options (regression: nine ordered evidence levels), mean over distinct inputs",
        "consensus_agreement": "share of distinct inputs whose most probable answer equals that of the leave-one-out "
                               "consensus (equal-weight mean distribution of all other models; ties abstain)",
        "classification_auc": "stand-alone ROC-AUC (binary) or macro one-vs-rest ROC-AUC (multiclass) of the stored "
                               "probabilities on the nine classification datasets (dotted line 0.5)",
        "overconfidence": "mean top-label confidence minus the share of rows whose most probable class is the target, "
                          "on the classification datasets (positive = over-confident; dotted line 0)",
        "regression_spearman": "Spearman correlation between the expected evidence level and the target on the nine "
                               "regression datasets (dotted line 0; rank only)",
    }
    yield fig, "model_profile_strip", (
        f"Profile of {len(providers)} decision models on joint requests. Rows are models, ordered by their median "
        "ROC-AUC over the classification datasets and labelled in their architecture-family colour; each dot is one "
        "dataset and the dark bar the median over datasets; N is the number of datasets per panel. "
        + "; ".join(f"({letters[m]}) {parts[m]}" for m, *_ in panels) + ". Nothing is fitted or recalibrated; "
        "classification and regression quality are never pooled, and labels serve this description only."
    )


# ------------------------------------------------------------------ 2. Confidence map


def confidence_map(shape: pd.DataFrame, order=None):
    """Normalized entropy per model and dataset (joint), and the joint - per-column shift per model."""
    joint = per_dataset(shape, "joint", ["mean_normalized_entropy"])
    if joint.empty:
        return
    datasets, tasks = _dataset_order(joint)
    names = [p for p in (order or _models(joint.provider)) if p in set(joint.provider)]
    matrix = joint.pivot(index="provider", columns="dataset", values="mean_normalized_entropy").reindex(
        index=names, columns=datasets)
    column = per_dataset(shape, "per_column", ["mean_normalized_entropy"])
    has_shift = not column.empty
    ratios = [len(datasets), 5.0] if has_shift else [1]
    fig, axes = plt.subplots(1, len(ratios), figsize=(style.WIDTH_FULL, style.MAX_HEIGHT), sharey=True,
                             gridspec_kw={"width_ratios": ratios}, squeeze=False)
    axes = axes[0]
    ax = axes[0]
    image = annotated_map(ax, matrix.to_numpy(float), cmap=style.A_ENTROPY_CMAP, norm=Normalize(0, 1),
                          fmt=lambda v: compact(v), fontsize=6.6)
    dataset_columns(ax, datasets, tasks)
    model_ticks(ax, names)
    ax.set_title("a  Normalized entropy of joint-request answers", fontsize=8.5)
    bar = fig.colorbar(image, ax=axes.tolist(), orientation="horizontal", location="top", shrink=0.35,
                       aspect=30, pad=0.01, anchor=(0.0, 0.0))
    bar.set_label("Normalized entropy (0 = all mass on one answer, 1 = uniform)", fontsize=7)
    bar.ax.tick_params(labelsize=7)
    if has_shift:
        shift = (joint.set_index(["dataset", "provider"]).mean_normalized_entropy
                 - column.set_index(["dataset", "provider"]).mean_normalized_entropy).dropna().rename("value")
        shift = shift.reset_index()
        sx = axes[1]
        for i, provider in enumerate(names):
            v = shift.loc[shift.provider.eq(provider), "value"].to_numpy(float)
            if not len(v):
                continue
            sx.scatter(v, i + np.linspace(-0.25, 0.25, len(v)), s=5, color=style.decision_color(provider),
                       alpha=0.65, linewidths=0, zorder=2)
            sx.plot([np.median(v)] * 2, [i - 0.38, i + 0.38], color=style.MEDIAN_COLOR, lw=1.6, zorder=3)
        sx.axvline(0, color=style.MEDIAN_COLOR, lw=0.7, zorder=1)
        bound = max(0.1, np.ceil(np.nanmax(np.abs(shift.value)) * 10) / 10)
        sx.set_xlim(-bound, bound)
        sx.set_title("b  Joint − per-col.", fontsize=8.5)
        sx.set_xlabel("Δ normalized entropy\n(< 0: joint more certain)", fontsize=7)
        sx.set_xticks([-bound, 0, bound], [compact(-bound, 1), "0", compact(bound, 1)])
        sx.tick_params(axis="x", labelsize=7)
        sx.tick_params(axis="y", length=0)
        layout.light_grid(sx)
        for spine in ("left",):
            sx.spines[spine].set_visible(False)
    ax.set_ylim(len(names) - 0.5, -0.5)
    yield fig, "confidence_map", (
        "(a) Mean normalized entropy (Shannon entropy over the log of the number of options; regression: the nine "
        "ordered evidence levels) of each decision model's answers on joint requests, over each dataset's distinct "
        "inputs. Rows are models (order as in the model profile; name colour = architecture family); columns are "
        "datasets grouped into binary, multiclass and regression (name colour = task). Darker cells are more "
        "concentrated answers. (b) Per model, the joint minus the per-column value per dataset (dots; per-column "
        "text fields averaged with equal weight within a dataset) and the median over datasets (bar). "
        "Concentration is not calibration or accuracy."
    )


# ------------------------------------------------------------------ 3. Answer preference

PREFERENCE_PANELS = (
    ("binary_p_positive", "a  Binary", style.A_PREFERENCE_CMAP, "Median\nP(positive)"),
    ("regression_level", "b  Regression: lean", style.A_PREFERENCE_CMAP, "Median expected level (−4 … +4)"),
    ("regression_spread", "c  Regression: spread", style.A_SPREAD_CMAP, "Mean SD over the nine levels"),
)


def answer_preference_figure(preference: pd.DataFrame, order=None):
    """Where does each model put its answers? Binary lean, regression level and its spread."""
    if preference.empty:
        return
    panels = [p for p in PREFERENCE_PANELS if preference.metric.eq(p[0]).any()]
    names = [p for p in (order or _models(preference.provider)) if p in set(preference.provider)]
    widths = [preference[preference.metric.eq(m)].dataset.nunique() for m, *_ in panels]
    fig, axes = plt.subplots(1, len(panels), figsize=(style.WIDTH_FULL, style.MAX_HEIGHT), sharey=True,
                             gridspec_kw={"width_ratios": widths}, squeeze=False)
    axes = axes[0]
    for ax, (metric, title, cmap, label) in zip(axes, panels):
        frame = preference[preference.metric.eq(metric)]
        datasets = sorted(frame.dataset.unique())
        values = frame.pivot(index="provider", columns="dataset", values="value").reindex(index=names, columns=datasets)
        array = values.to_numpy(float)
        if metric == "binary_p_positive":
            norm, fmt = TwoSlopeNorm(0.5, 0, 1), compact
        elif metric == "regression_level":
            bound = max(1.0, np.ceil(np.nanmax(np.abs(array)) * 2) / 2)
            norm, fmt = TwoSlopeNorm(0, -bound, bound), lambda v: compact(v, 1)
        else:
            norm, fmt = Normalize(0, max(1.0, np.ceil(np.nanmax(array) * 2) / 2)), lambda v: compact(v, 1)
        image = annotated_map(ax, array, cmap=cmap, norm=norm, fmt=fmt, fontsize=6.6)
        task = frame.task.iloc[0]
        dataset_columns(ax, datasets, [task] * len(datasets), rules=False)
        ax.set_title(title, fontsize=8)
        bar = fig.colorbar(image, ax=ax, orientation="horizontal", location="top", shrink=0.8, aspect=18, pad=0.01)
        bar.set_label(label, fontsize=6.8)
        bar.ax.tick_params(labelsize=6.5)
    model_ticks(axes[0], names)
    axes[0].set_ylim(len(names) - 0.5, -0.5)
    yield fig, "answer_preference", (
        "Which answers each decision model favours on joint requests, per dataset (columns) and model (rows; order as "
        "in the model profile, name colour = architecture family), over each dataset's distinct inputs. "
        "(a) Median probability of the positive class on the binary datasets (brown below 0.5, green above). "
        "(b) Median expected evidence level on the regression datasets (−4 to +4; brown below the neutral level 0, "
        "green above). (c) Mean within-input standard deviation of the level under the model's probabilities "
        "(0 = all mass on one level). Levels describe evidence direction, not bins of the target; no label is used."
    )


# ------------------------------------------------------------------ 4. Pairwise agreement


def agreement_figure(matrices: dict, order=None):
    """One clustered matrix: classification agreement below, regression agreement above the diagonal.

    ``matrices`` is `group_a.agreement_matrices`.
    """
    if not matrices:
        return
    names = sorted(set().union(*[set(m.index) for m, _ in matrices.values()]))
    mean = sum(m.reindex(index=names, columns=names) for m, _ in matrices.values()) / len(matrices)
    rows = [{"model_a": a, "model_b": b, "top_agreement": mean.loc[a, b]}
            for i, a in enumerate(names) for b in names[i + 1:] if np.isfinite(mean.loc[a, b])]
    names = clustered_order(pd.DataFrame(rows, columns=["model_a", "model_b", "top_agreement"]), _models(names))
    values = np.full((len(names), len(names)), np.nan)
    if "classification" in matrices:
        lower = matrices["classification"][0].reindex(index=names, columns=names).to_numpy(float)
        values[np.tril_indices(len(names), -1)] = lower[np.tril_indices(len(names), -1)]
    if "regression" in matrices:
        upper = matrices["regression"][0].reindex(index=names, columns=names).to_numpy(float)
        values[np.triu_indices(len(names), 1)] = upper[np.triu_indices(len(names), 1)]
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, style.MAX_HEIGHT))
    image = annotated_map(ax, values, cmap=style.AGREEMENT_CMAP, norm=Normalize(0, 1),
                          fmt=lambda v: f"{100 * v:.0f}", fontsize=6.6)
    ax.set_aspect("equal")
    n = len(names)
    for k in range(n):
        ax.add_patch(Rectangle((k - .5, k - .5), 1, 1, color=style.decision_color(names[k]), linewidth=0))
    model_ticks(ax, names)
    model_ticks(ax, names, axis="x", rotation=45)
    counts = {family: d for family, (_, d) in matrices.items()}
    if "regression" in matrices:
        ax.text(n - 0.6, -0.9, f"Above the diagonal: regression, same modal level · {counts['regression']} datasets", ha="right", va="bottom",
                fontsize=7.5, color=style.TASK_COLORS["regression"], fontweight="semibold")
    bar = fig.colorbar(image, ax=ax, shrink=0.55, pad=0.02, format=PercentFormatter(1))
    bar.set_label("Inputs with the same top answer", fontsize=7.5)
    bar.ax.tick_params(labelsize=7)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xlabel(f"Below the diagonal: classification, same most probable class · "
                  f"{counts.get('classification', 0)} datasets", fontsize=7.5,
                  color=style.TASK_COLORS["multiclass_classification"])
    yield fig, "pairwise_agreement_joint", (
        "Pairwise agreement between decision models on identical joint requests: percentage of distinct inputs on "
        "which both models give the same most probable answer, averaged with equal weight over datasets (each "
        "dataset counts every input both models received once). Below the diagonal: the nine classification "
        "datasets (binary and multiclass; same most probable class). Above the diagonal: the nine regression "
        "datasets (same modal evidence level of nine). An exact tie for the top answer in either model abstains. "
        "Models are ordered by average-linkage hierarchical clustering of one minus the mean of the two agreements "
        "(optimal leaf order); the diagonal and the name colours mark architecture families. Agreement is not "
        "accuracy; distances between probability vectors are in the pairwise table."
    )

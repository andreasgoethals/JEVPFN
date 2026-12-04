"""A3 figures: do texts close in frozen-encoder space get similar decisions?

(1) Per decision model, one marker per frozen encoder (colour and shape) with dataset-bootstrap
intervals, against two reference bands on the same axis: the permutation/chance reference and
the agreement of the frozen encoders with each other. (2) Per dataset, one dot per decision
model (family colour) against that dataset's encoder-encoder agreement, so the heterogeneity
hidden by the averages stays visible. December 2026 revision: the separate encoder-pair panels
became the reference band, so both scales are read on one axis.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from decisionlift.evaluations.A import group_a
from decisionlift.reporting import layout, style
from decisionlift.reporting.decision_diagnostics import _models, model_ticks

ENCODER_LABELS = {"e5_small_v2": "E5-small", "e5_large_v2": "E5-large", "qwen3_embedding_0_6b": "Qwen3-Emb-0.6B"}
ENCODER_MARKERS = {"e5_small_v2": "o", "e5_large_v2": "s", "qwen3_embedding_0_6b": "^"}
METRICS = ("spearman", "neighbour_overlap")
METRIC_LABELS = {"spearman": "Spearman ρ of pairwise distances", "neighbour_overlap": "Shared nearest neighbours"}
TITLES = {"spearman": "Global: distance ranking", "neighbour_overlap": "Local: nearest neighbours"}


def geometry_order(comparisons, n_boot=200):
    """Models by their mean distance correlation over encoders (highest first)."""
    table = group_a.geometry_summary(comparisons, "spearman", n_boot=n_boot)
    means = table.groupby("provider")["mean"].mean().sort_values(ascending=False)
    return [*means.index, *[p for p in _models(comparisons.provider) if p not in means.index]]


def _bands(ax, reference, encoders, *, label_y):
    if len(reference):
        ax.axvspan(reference.min(), reference.max(), color=style.A_NULL_BAND, zorder=0, lw=0)
        ax.axvline(reference.median(), color=style.MISSING_COLOR, lw=0.9, zorder=1)
    if len(encoders):
        low, high = float(np.min(encoders)), float(np.max(encoders))
        ax.axvspan(low, high, color=style.A_ENCODER_BAND, zorder=0, lw=0)
        for value in encoders:
            ax.axvline(value, color=style.A_ENCODER_INK, lw=0.6, ls=(0, (2, 2)), zorder=1)
        ax.text((low + high) / 2, label_y, "encoder\nvs encoder", ha="center", va="top", fontsize=7,
                color=style.A_ENCODER_INK)


def geometry_figures(comparisons, references, *, order=None, n_boot=group_a.N_BOOT):
    """Global and local similarity of decision and encoder geometry, with both reference scales."""
    if comparisons.empty:
        return
    summaries = [group_a.geometry_summary(comparisons, metric, n_boot=n_boot) for metric in METRICS]
    names = [n for n in (list(order) if order else geometry_order(comparisons)) if n in set(comparisons.provider)]
    encoders = [e for e in ENCODER_LABELS if e in set(comparisons.encoder)]
    encoders += sorted(set(comparisons.encoder) - set(encoders))
    refs = [group_a.encoder_reference_summary(references, metric) for metric in METRICS]
    fig, axes = plt.subplots(1, 2, sharey=True,
                             figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.7 + 0.19 * len(names))))
    offsets = np.linspace(-0.24, 0.24, len(encoders)) if len(encoders) > 1 else [0.0]
    for k, (ax, metric, table, pairs) in enumerate(zip(axes, METRICS, summaries, refs, strict=True)):
        _bands(ax, table.reference.dropna(), pairs["mean"].dropna().to_numpy(float), label_y=-0.6)
        for encoder, offset in zip(encoders, offsets, strict=True):
            rows = table.loc[table.encoder.eq(encoder)].set_index("provider").reindex(names)
            y = np.arange(len(names)) + offset
            color = style.EMBEDDING_COLORS.get(encoder, style.PREDICTOR_INK)
            ax.hlines(y, rows.ci_low, rows.ci_high, color=color, lw=0.8, zorder=2)
            ax.scatter(rows["mean"], y, s=12, marker=ENCODER_MARKERS.get(encoder, "D"), color=color, linewidths=0,
                       zorder=3)
        values = np.concatenate([table[["ci_low", "ci_high", "mean"]].to_numpy(float).ravel(),
                                 pairs["mean"].to_numpy(float), table.reference.to_numpy(float)])
        values = values[np.isfinite(values)]
        if len(values):
            ax.set_xlim(min(0.0, values.min() - 0.02), values.max() + 0.05)
        ax.set_title(f"{'ab'[k]}  {TITLES[metric]}", fontsize=8.5)
        ax.set_xlabel(METRIC_LABELS[metric], fontsize=7.5)
        ax.tick_params(axis="x", labelsize=7)
        layout.light_grid(ax)
    model_ticks(axes[0], names)
    axes[0].set_ylim(len(names) - 0.5, -1.6)
    axes[1].tick_params(axis="y", length=0)
    handles = [Line2D([], [], ls="none", marker=ENCODER_MARKERS.get(e, "D"), ms=4,
                      color=style.EMBEDDING_COLORS.get(e, style.PREDICTOR_INK),
                      label=ENCODER_LABELS.get(e, e)) for e in encoders]
    handles += [Patch(color=style.A_NULL_BAND, label="Null / chance reference"),
                Patch(color=style.A_ENCODER_BAND, label="Encoder-pair range")]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=7,
               columnspacing=1.0, handletextpad=0.4)
    yield fig, "global_and_local_geometry", (
        f"Agreement between the geometry of {len(names)} decision models' probabilities and of three frozen text "
        "encoders. Within each text field, up to 500 distinct non-empty texts give all pairs of raw encoder cosine "
        "distances and decision total variation distances. (a) Spearman correlation of the two pairwise distances. "
        "(b) Tie-aware fraction of shared nearest neighbours (at most ten, or half the other texts rounded down). "
        "Markers: mean over datasets (fields averaged within a dataset; datasets weighted equally) per encoder; "
        f"lines: 95% percentile intervals over {n_boot:,} bootstrap resamples of datasets. Grey band and line: range "
        "and median over model-encoder combinations of the reference (permuted text identities for a, chance overlap "
        "for b). Lilac band and dashed lines: the same measures between the three frozen encoders themselves (one "
        "line per encoder pair). Rows are ordered by the mean distance correlation over encoders; name colour = "
        "architecture family."
    )


def geometry_by_dataset(comparisons, references):
    """Per dataset: each decision model's agreement with the encoders against encoder-encoder agreement."""
    from decisionlift.reporting.study import _ordered_datasets

    if comparisons.empty:
        return
    contexts = [group_a.geometry_dataset_context(comparisons, references, metric) for metric in METRICS]
    datasets, tasks, catalog = _ordered_datasets(comparisons.dataset.unique())
    fig, axes = plt.subplots(1, 2, sharey=True,
                             figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.5 + 0.18 * len(datasets))))
    for k, (ax, metric, (models, encoders)) in enumerate(zip(axes, METRICS, contexts, strict=True)):
        encoder_value = encoders.set_index("dataset").value if not encoders.empty else {}
        for i, dataset in enumerate(datasets):
            rows = models[models.dataset.eq(dataset)].dropna(subset=["value"]).sort_values("provider")
            if rows.empty:
                continue
            reference = rows.reference.mean()
            if np.isfinite(reference):
                ax.plot([reference] * 2, [i - 0.38, i + 0.38], color=style.MISSING_COLOR, lw=1.4, zorder=1)
            value = encoder_value.get(dataset, np.nan) if len(encoder_value) else np.nan
            if np.isfinite(value):
                ax.plot([rows.value.median(), value], [i, i], color=style.A_ENCODER_BAND, lw=3, zorder=1,
                        solid_capstyle="butt")
                ax.scatter([value], [i], s=22, marker="D", color=style.A_ENCODER_INK, linewidths=0, zorder=3)
            jitter = np.linspace(-0.24, 0.24, len(rows)) if len(rows) > 1 else np.zeros(1)
            ax.scatter(rows.value, i + jitter, s=8, c=[style.decision_color(p) for p in rows.provider],
                       alpha=0.85, linewidths=0, zorder=2)
            ax.plot([rows.value.median()] * 2, [i - 0.38, i + 0.38], color=style.MEDIAN_COLOR, lw=1.6, zorder=3)
        values = np.concatenate([models[["value", "reference"]].to_numpy(float).ravel(),
                                 encoders.value.to_numpy(float) if not encoders.empty else []])
        values = values[np.isfinite(values)]
        if len(values):
            ax.set_xlim(min(0.0, values.min() - 0.02), values.max() + 0.04)
        ax.axvline(0, color=style.MEDIAN_COLOR, lw=0.6, zorder=0)
        ax.set_title(f"{'ab'[k]}  {TITLES[metric]}", fontsize=8.5)
        ax.set_xlabel(METRIC_LABELS[metric], fontsize=7.5)
        ax.tick_params(axis="x", labelsize=7)
        layout.light_grid(ax)
        layout.task_rules(ax, tasks)
    layout.dataset_axis(axes[0], [catalog[d] for d in datasets], tasks, fontsize=7.5)
    axes[1].tick_params(axis="y", length=0)
    providers = sorted(comparisons.provider.unique())
    extra = [Line2D([], [], color=style.MEDIAN_COLOR, lw=1.6, label="Median over models"),
             Line2D([], [], ls="none", marker="D", ms=4, color=style.A_ENCODER_INK, label="Encoder vs encoder"),
             Line2D([], [], color=style.MISSING_COLOR, lw=1.4, label="Null / chance")]
    fig.legend(handles=style.family_handles(providers) + extra, loc="outside lower center", ncol=4, frameon=False,
               fontsize=7, columnspacing=1.0, handletextpad=0.3)
    yield fig, "geometry_by_dataset", (
        "Per dataset (rows, grouped by task; name colour = task): agreement between decision-model and frozen-encoder "
        "geometry, (a) Spearman correlation of pairwise distances and (b) shared nearest neighbours, as in the "
        f"model-level figure. Each dot is one of {comparisons.provider.nunique()} decision models (colour = "
        "architecture family), averaged over the three encoders and the dataset's text fields; the dark bar is the "
        "median over models. Diamonds: mean agreement between the three encoders themselves on the same texts, "
        "joined to the model median by a lilac bar; grey tick: the mean null (a) or chance (b) reference."
    )

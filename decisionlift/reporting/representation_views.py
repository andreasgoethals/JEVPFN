"""B2 supporting views: training-only PCA compression and row-level complementarity.

Each function yields ``(figure, name, caption)`` and nothing for an empty table.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from decisionlift.reporting import layout, style
from decisionlift.reporting.group_b import ENCODER_NAMES, MARKERS, PREDICTORS, predictor_handles

SCOPES = {"per_column": "Per column, PCA32", "joint": "Joint, PCA64"}
RAW_WIDTHS = {"e5_small_v2": 384, "e5_large_v2": 1024, "qwen3_embedding_0_6b": 1024}


def pca_variance(table, *, name="pca_training_variance"):
    """Training explained-variance fraction of the outer-training PCA fits per encoder and scope."""
    if table is None or table.empty:
        return
    data = table.dropna(subset=["training_explained_variance_fraction"])
    encoders = [e for e in style.EMBEDDING_COLORS if e in set(data.encoder)]
    scopes = [s for s in SCOPES if s in set(data.pca_scope)]
    fig, axes = plt.subplots(1, len(scopes), figsize=(style.WIDTH_FULL, 2.9), layout="constrained",
                             sharey=True, squeeze=False, gridspec_kw={"width_ratios": [1.35, 1][:len(scopes)]})
    rng = np.random.default_rng(0)
    for k, (ax, scope) in enumerate(zip(axes[0], scopes)):
        part = data[data.pca_scope.eq(scope)]
        means = part.groupby(["encoder", "dataset_id", "task_type", "text_group"],
                             as_index=False).training_explained_variance_fraction.mean()
        for i, encoder in enumerate(encoders):
            rows = means[means.encoder.eq(encoder)]
            values = rows.training_explained_variance_fraction
            if values.empty:
                continue
            q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
            color = style.EMBEDDING_COLORS[encoder]
            ax.add_patch(plt.Rectangle((i - 0.32, q1), 0.64, q3 - q1, facecolor=color, alpha=0.12, lw=0,
                                       zorder=1))
            x = i + rng.uniform(-0.24, 0.24, len(rows))
            ax.scatter(x, values, s=9, linewidths=0, alpha=0.8, c=[style.TASK_COLORS[t] for t in rows.task_type],
                       zorder=2)
            ax.hlines(median, i - 0.34, i + 0.34, color=color, lw=2.2, zorder=3)
            ax.annotate(f"{median:.2f}", (i + 0.36, median), fontsize=6.5, va="center", color=color,
                        fontweight="semibold")
        components = 32 if scope == "per_column" else 64
        ax.set_xticks(range(len(encoders)),
                      [f"{ENCODER_NAMES.get(e, e)}\n{RAW_WIDTHS.get(e, '?')} → {components}" for e in encoders],
                      fontsize=7)
        for tick, encoder in zip(ax.get_xticklabels(), encoders):
            tick.set_color(style.EMBEDDING_COLORS[encoder])
        ax.set_xlim(-0.55, len(encoders) - 0.35)
        ax.set_ylim(0, 1.02)
        ax.tick_params(axis="y", labelsize=6.5)
        ax.tick_params(axis="x", length=0)
        layout.light_grid(ax, axis="y")
        unit = "dataset × text column" if scope == "per_column" else "dataset"
        n = len(means[means.encoder.eq(encoders[0])]) if encoders else 0
        ax.set_title(f"{'ab'[k]}  {SCOPES[scope]} ({n} fits, one dot per {unit})", loc="left", fontsize=7.5)
    axes[0, 0].set_ylabel("Training variance kept by the PCA\n(explained-variance fraction)", fontsize=7)
    handles = layout.task_handles(marker=True) + [
        Line2D([], [], color=style.MEDIAN_COLOR, lw=2.2, label="Median (value printed)"),
        plt.Rectangle((0, 0), 1, 1, facecolor=style.MEDIAN_COLOR, alpha=0.12, label="Interquartile range")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False, fontsize=7)
    n = data.dataset_id.nunique()
    yield fig, name, (
        "Cumulative explained-variance fraction of the PCA fitted on outer-training rows only (mean over "
        f"the five outer folds) for each frozen encoder, {n} datasets: (a) per-column PCA32 per dataset "
        "and text column, (b) joint PCA64 per dataset; tick labels give the raw embedding width and the "
        "number of kept components. Marker colour gives the task; the bar and printed value are the "
        "median, the shaded box the interquartile range (encoder colour). Read from the prepared PCA "
        "stores (outer-training partitions only; inner binary partitions excluded). Variance retained is "
        "not predictive information.")


FAMILY_NAMES = {"embedding": "frozen", "tar": "TAR", "probe": "classifier"}


def complementarity(summary, *, name, what):
    """Row-benefit Spearman rho and top-10% overlap above chance, per decision view x family."""
    if summary is None or summary.empty:
        return
    data = summary[summary.aggregation.eq("mode_by_family")].copy()
    if data.empty:
        return
    data["row"] = (data.decision.str.split("/").str[1].str.replace("_", " ") + " vs "
                   + data.other.map(FAMILY_NAMES).fillna(data.other))
    data["excess"] = data.mean_jaccard_top - data.mean_jaccard_chance
    rows = sorted(set(data.row), key=lambda r: (r.split(" vs ")[1], ["per column", "joint", "both"].index(
        r.split(" vs ")[0]) if r.split(" vs ")[0] in ("per column", "joint", "both") else 9))
    models = [m for m in PREDICTORS if m in set(data.model_id)]
    offsets = dict(zip(models, np.linspace(-0.3, 0.3, max(len(models), 1))))
    fig, axes = plt.subplots(1, 2, figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.4 + 0.42 * len(rows))),
                             layout="constrained", sharey=True)
    mode_of = {r: r.split(" vs ")[0].replace(" ", "_") for r in rows}
    colors = [style.MODE_COLORS.get(mode_of[r], style.PREDICTOR_INK) for r in rows]
    for ax in axes:
        for i in range(0, len(rows), 2):
            ax.axhspan(i - 0.5, i + 0.5, color=style.FAINT_COLOR, lw=0, zorder=0)
    for model in models:
        frame = data[data.model_id.eq(model)].set_index("row").reindex(rows)
        y = np.arange(len(rows)) + offsets[model]
        axes[0].hlines(y, frame.rho_ci_low, frame.rho_ci_high, colors=colors, lw=0.7, alpha=0.6)
        axes[0].scatter(frame.mean_spearman_rho, y, marker=MARKERS[model], s=15, c=colors, linewidths=0,
                        zorder=3)
        axes[1].scatter(frame.excess, y, marker=MARKERS[model], s=15, c=colors, linewidths=0, zorder=3)
    for ax, label, title in zip(axes, ("Spearman ρ of per-row benefits\n(0 = unrelated; 1 = same rows helped)",
                                       "Top-10% Jaccard minus chance\n(0 = overlap of independent sets)"),
                                ("a  Do the same rows benefit?", "b  Do the most-improved rows coincide?")):
        ax.axvline(0, color=style.MEDIAN_COLOR, lw=0.7)
        layout.light_grid(ax)
        ax.tick_params(labelsize=6.5)
        ax.set_xlabel(label, fontsize=7)
        ax.set_title(title, loc="left", fontsize=8)
    axes[0].set_yticks(range(len(rows)), [f"Decision {r}" for r in rows], fontsize=7)
    for tick, color in zip(axes[0].get_yticklabels(), colors):
        tick.set_color(color)
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    axes[0].tick_params(axis="y", length=0)
    fig.legend(handles=predictor_handles(models), loc="outside lower center", ncol=4, frameon=False, fontsize=7)
    n = f"{int(data.n_datasets.min())}–{int(data.n_datasets.max())}"
    yield fig, name, (
        f"{what}: on identical held-out rows and folds of one predictor, the Spearman correlation between "
        "a decision arm's and a frozen-embedding or TAR arm's per-row benefit over the no-text baseline "
        "(left; line: 95% dataset-bootstrap interval, 2,000 draws) and the Jaccard overlap of their "
        "10% most-improved rows minus its value for independent sets (right). Values are averaged within "
        f"each dataset over decision models of one view and recipes of one family, then over {n} datasets "
        "with equal weight; one marker shape per predictor, colour = decision view (per column, joint, "
        "both). Values near zero suggest complements (different rows helped), large values substitutes. "
        "Descriptive.")

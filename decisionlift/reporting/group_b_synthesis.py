"""B synthesis figures (B/B_synthesis): every Group B experiment combined on its declared estimands.

Inputs come from `group_b_views` (ladder summaries, per-dataset gains, win/tie/loss counts, arm
ranks, B6 properties, B5 curves, compute costs). Each function yields ``(figure, name, caption)``
and nothing for an empty table, so the notebook shows a waiting state instead of an empty axes.

Fixed encodings (shared with the experiment notebooks): colour = representation (decision view,
encoder, label-trained route, native system; `group_b.color_of`), marker shape = predictor
(`style.PREDICTOR_MARKERS`), decision models individually = architecture-family colour. The
headline estimand is the headroom-normalised gain, (score - no-text score) / (1 - no-text score),
over the same predictor's no-text baseline, averaged with equal dataset weight (mean AND median,
percentile dataset-bootstrap intervals); decision features enter as the per-dataset median over the
complete decision-model cohort, never a selected winner; raw AUC and R^2 gains are never averaged
together.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from decisionlift.reporting import layout, style
from decisionlift.reporting.group_b import (
    LETTERS,
    MARKERS,
    NATIVE_MARKER,
    PREDICTORS,
    _label,
    _zero,
    color_of,
    gain_forest,
    normalized_score_forest,
    ordered_datasets,
    predictor_handles,
    shade_rows,
)

LADDER_GROUPS = ("decision", "decision+frozen", "frozen", "probe", "tar", "native")
GROUP_TITLES = {"decision": "Decision features (median model)", "decision+frozen": "Decision + frozen",
                "frozen": "Frozen embeddings (per-column PCA32)", "probe": "Trained with labels",
                "tar": "Trained with labels", "native": "Native-text systems (vs median no-text)"}
SHORT = {"decision/per_column/median": "Per column", "decision/joint/median": "Joint",
         "decision/both/median": "Both", "decision+frozen/both/median": "Both + E5-small",
         "frozen/e5_small_v2/per_column32": "E5-small", "frozen/e5_large_v2/per_column32": "E5-large",
         "frozen/qwen3_embedding_0_6b/per_column32": "Qwen3-Emb-0.6B",
         "probe/e5_small_v2/per_column": "Classifier on E5-small", "tar/e5_small_v2_tar/per_column32": "TAR E5-small",
         "baseline": "No text"}


def short_label(arm: str) -> str:
    if arm in SHORT:
        return SHORT[arm]
    if arm.startswith("native/"):
        return style.PREDICTOR_LABELS.get(arm.split("/", 1)[1], arm)
    return _label(arm).replace(" (median model)", "")


def _group(arm: str) -> str:
    head = arm.split("/")[0]
    return "probe" if head == "tar" else head


def _ladder_rows(summary):
    from decisionlift.evaluations.B.group_b_views import LADDER

    present = set(summary.representation)
    rows = [r for r in LADDER if r in present]
    rows += sorted(r for r in present if r.startswith("native/"))
    separators = [i for i in range(1, len(rows))
                  if rows[i].split("/")[0] != rows[i - 1].split("/")[0]]
    return rows, separators


def _grouped_rows(arms):
    """Rows with a header row before every representation group: [(kind, value)]."""
    rows, last = [], None
    for arm in arms:
        group = _group(arm)
        if group != last:
            rows.append(("header", GROUP_TITLES.get(group, group)))
            last = group
        rows.append(("arm", arm))
    return rows


def _grouped_axis(ax, rows):
    ax.set_yticks(range(len(rows)), [short_label(v) if k == "arm" else v for k, v in rows], fontsize=7)
    for tick, (kind, value) in zip(ax.get_yticklabels(), rows):
        if kind == "header":
            tick.set_fontweight("semibold")
            tick.set_color(style.MEDIAN_COLOR)
            tick.set_fontsize(6.5)
        else:
            tick.set_color(color_of(value))
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    for i, (kind, _) in enumerate(rows):
        if kind == "header" and i:
            ax.axhline(i - 0.5, color=style.GRID_COLOR, lw=0.8, zorder=0)


# ------------------------------------------------------------------------- the ladders


def headline_ladder(summary, arms, *, name, what):
    """The representation ladder on the headline estimand: equal-dataset mean (a) and median (b)
    headroom-normalised gain per arm and predictor, with dataset-bootstrap 95% intervals."""
    if summary is None or summary.empty:
        return
    data = summary[summary.representation.isin(arms)]
    if "task_family" in data:
        data = data[data.task_family.eq("all")]
    arms = [a for a in arms if a in set(data.representation)]
    if data.empty or not arms:
        return
    rows = _grouped_rows(arms)
    y_of = {v: i for i, (k, v) in enumerate(rows) if k == "arm"}
    models = [m for m in PREDICTORS if m in set(data.model_id)]
    offsets = dict(zip(models, np.linspace(-0.3, 0.3, max(len(models), 1)))) if len(models) > 1 else {
        m: 0.0 for m in models}
    fig, axes = plt.subplots(1, 2, sharey=True, sharex=True, layout="constrained",
                             figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.2 + 0.27 * len(rows))))
    panels = (("mean_headroom_share", "share_ci_low", "share_ci_high", "a  Equal-dataset mean"),
              ("median_headroom_share", "median_share_ci_low", "median_share_ci_high", "b  Equal-dataset median"))
    for ax, (value, low, high, title) in zip(axes, panels):
        for i, (kind, _) in enumerate(rows):
            if kind == "arm" and i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color=style.FAINT_COLOR, lw=0, zorder=0)
        for arm in arms:
            part = data[data.representation.eq(arm)]
            color, y = color_of(arm), y_of[arm]
            if arm.startswith("native/"):
                row = part.iloc[0]
                ax.hlines(y, row[low], row[high], color=color, lw=1.0, alpha=0.7)
                ax.scatter(row[value], y, marker=NATIVE_MARKER, s=48, color=color, zorder=4, linewidths=0)
                continue
            across = part.set_index("model_id")[value].reindex(models)
            if across.notna().sum() > 1:  # summary over predictors: median tick with their range
                ax.hlines(y, across.min(), across.max(), color=color, lw=5, alpha=0.18, zorder=1)
                ax.vlines(across.median(), y - 0.4, y + 0.4, color=color, lw=1.6, zorder=3)
            for model in models:
                row = part[part.model_id.eq(model)]
                if row.empty:
                    continue
                row = row.iloc[0]
                yy = y + offsets[model]
                ax.hlines(yy, row[low], row[high], color=color, lw=0.6, alpha=0.45, zorder=2)
                ax.scatter(row[value], yy, marker=MARKERS[model], s=13, color=color, zorder=4,
                           linewidths=0.3, edgecolors="white")
        _zero(ax)
        layout.light_grid(ax)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_title(title, loc="left", fontsize=8)
        ax.set_xlabel("Share of no-text headroom gained (→ better)", fontsize=7)
    _grouped_axis(axes[0], rows)
    handles = predictor_handles(models)
    handles += [Line2D([], [], color=style.MEDIAN_COLOR, lw=1.6, marker="|", ms=7, ls="none",
                       label="Median over predictors"),
                Patch(color=style.MEDIAN_COLOR, alpha=0.18, label="Range over predictors")]
    if any(a.startswith("native/") for a in arms):
        handles.append(Line2D([], [], ls="none", marker=NATIVE_MARKER, ms=6, color=style.PREDICTOR_INK,
                              label="Native system"))
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False, fontsize=7)
    n = data.datasets
    span = str(int(n.min())) if n.min() == n.max() else f"{int(n.min())}–{int(n.max())}"
    yield fig, name, (
        f"{what}: share of the baseline headroom gained, (score − no-text score) / (1 − no-text score), "
        "over the same predictor's no-text baseline in the fixed headline metric (binary ROC-AUC, "
        "multiclass macro one-vs-rest ROC-AUC, regression R²), pooled over "
        f"{span} datasets with equal weight: (a) mean, (b) median. Small markers are the seven predictors "
        "(shape) with their 95% percentile dataset-bootstrap interval (2,000 draws; thin line); the "
        "vertical tick and the pale bar give the median and range over predictors. Colour marks the "
        "representation. Decision rows take the per-dataset median over the complete decision-model "
        "cohort; frozen rows use the per-column PCA32 recipe; native systems (stars) are compared with "
        "the median no-text baseline over the seven predictors, since they share no predictor. Both "
        "panels share one axis.")


def representation_ladder(summary, *, name, what, share=False):
    """Every Group B arm (rows) by predictor: raw gain per task family, or the pooled share."""
    if summary is None or summary.empty:
        return
    rows, separators = _ladder_rows(summary)
    yield from gain_forest(summary, rows, name=name, what=what, share=share, separators=separators)


def normalized_ladder(summary, *, name, what):
    """The ladder on the MulTaBench-style normalised score (no-text baseline as the first row)."""
    if summary is None or summary.empty:
        return
    rows, separators = _ladder_rows(summary)
    if "baseline" in set(summary.representation):
        rows, separators = ["baseline", *rows], [1, *(s + 1 for s in separators)]
    yield from normalized_score_forest(summary, rows, name=name, what=what, separators=separators)


# ------------------------------------------------------------------ per-dataset structure


def dataset_arm_heatmap(matrix, arms, *, name, what):
    """Datasets (rows, task order) x arms (columns): median over predictors of the headroom share."""
    if matrix is None or matrix.empty:
        return
    arms = [a for a in arms if a in set(matrix.representation)]
    ids, tasks, names = ordered_datasets(set(matrix.dataset_id))
    table = matrix.pivot_table(index="dataset_id", columns="representation", values="value").reindex(
        index=ids, columns=arms)
    values = table.to_numpy(float)
    finite = np.abs(values[np.isfinite(values)])
    limit = float(np.quantile(finite, 0.95)) if len(finite) else 1.0
    limit = limit or 1.0
    summary_rows = np.vstack([np.nanmean(values, axis=0), np.nanmedian(values, axis=0)])
    fig = plt.figure(figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.9 + 0.165 * len(ids))),
                     layout="constrained")
    grid = fig.add_gridspec(2, 1, height_ratios=[len(ids), 2.3])
    ax = fig.add_subplot(grid[0])
    image = ax.imshow(values, cmap=style.EFFECT_CMAP, vmin=-limit, vmax=limit, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        if np.isfinite(v):
            ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(v) > 0.6 * limit else style.TEXT_COLOR)
    layout.dataset_axis(ax, [names.get(d, d) for d in ids], tasks, fontsize=6.5, separators=False)
    for position in range(1, len(tasks)):
        if tasks[position] != tasks[position - 1]:
            ax.axhline(position - 0.5, color="white", lw=1.6)
    for position in range(1, len(arms)):
        if _group(arms[position]) != _group(arms[position - 1]):
            ax.axvline(position - 0.5, color="white", lw=1.6)
    ax.set_xticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("a  Per dataset (median over predictors; % of headroom)", loc="left", fontsize=8)
    low = fig.add_subplot(grid[1])
    low.imshow(summary_rows, cmap=style.EFFECT_CMAP, vmin=-limit, vmax=limit, aspect="auto")
    for (i, j), v in np.ndenumerate(summary_rows):
        if np.isfinite(v):
            low.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=6.5, fontweight="semibold",
                     color="white" if abs(v) > 0.6 * limit else style.TEXT_COLOR)
    low.set_yticks([0, 1], ["Mean", "Median"], fontsize=7)
    low.set_xticks(range(len(arms)), [short_label(a) for a in arms], rotation=40, ha="right", fontsize=6.5)
    for tick, arm in zip(low.get_xticklabels(), arms):
        tick.set_color(color_of(arm))
    low.tick_params(length=0)
    for spine in low.spines.values():
        spine.set_visible(False)
    low.set_title("b  Over datasets (equal weight)", loc="left", fontsize=8)
    bar = fig.colorbar(image, ax=[ax, low], shrink=0.6, pad=0.01, extend="both")
    bar.set_label("Headroom share gained (→ teal = text helps)", fontsize=7)
    bar.ax.tick_params(labelsize=6.5)
    yield fig, name, (
        f"{what}: (a) for each dataset (rows, grouped by task, label colour) and arm (columns), the "
        "median over the seven predictors of the five-fold mean share of the no-text baseline's "
        "headroom gained, (score − no-text score) / (1 − no-text score); native systems use their one "
        "comparison with the median no-text baseline. Numbers are percent of headroom; the diverging "
        f"colour scale is centred at 0 and saturates at ±{100 * limit:.0f}% (95th percentile of |values|). "
        "Decision columns are the per-dataset median over the complete decision-model cohort. (b) Equal-"
        "dataset mean and median of the column above. Blank cells: arm not available for that dataset.")


def win_tie_loss(counts, arms, *, name, what):
    """Small multiples: per arm (rows) and predictor (columns), datasets won/tied/lost vs no text."""
    if counts is None or counts.empty:
        return
    arms = [a for a in arms if a in set(counts.representation)]
    models = [m for m in PREDICTORS if m in set(counts.model_id)]
    columns = [*models, "median"] if "median" in set(counts.model_id) else models
    if not arms or not columns:
        return
    fig, axes = plt.subplots(1, len(columns), sharey=True, layout="constrained", squeeze=False,
                             figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.25 + 0.24 * len(arms))),
                             gridspec_kw={"width_ratios": [1] * len(models) + [1.25] * (len(columns) - len(models))})
    n_max = int(counts.datasets.max())
    y = np.arange(len(arms))
    for ax, column in zip(axes[0], columns):
        part = counts[counts.model_id.eq(column)].set_index("representation").reindex(arms)
        shade_rows(ax, len(arms), start=0)
        left = np.zeros(len(arms))
        for kind, key in (("win", "wins"), ("tie", "ties"), ("loss", "losses")):
            widths = part[key].fillna(0).to_numpy(float)
            ax.barh(y, widths, left=left, height=0.72, color=style.WTL_COLORS[kind], lw=0)
            if column == "median":
                for yi, (start, width) in enumerate(zip(left, widths)):
                    if width >= 2:
                        ax.text(start + width / 2, yi, f"{width:.0f}", ha="center", va="center", fontsize=6,
                                color="white" if kind != "tie" else style.TEXT_COLOR)
            left += widths
        ax.axvline(n_max / 2, color="white", lw=0.6, ls=":")
        ax.set_xlim(0, n_max)
        ax.set_xticks([0, n_max], ["0", str(n_max)], fontsize=6.5)
        ax.tick_params(axis="y", length=0)
        title = "Median\nover predictors" if column == "median" else style.PREDICTOR_LABELS.get(column, column)
        ax.set_title(title, loc="left", fontsize=6.8, fontweight="semibold" if column == "median" else "normal")
        for spine in ("left",):
            ax.spines[spine].set_visible(False)
    axes[0, 0].set_yticks(y, [short_label(a) for a in arms], fontsize=7)
    for tick, arm in zip(axes[0, 0].get_yticklabels(), arms):
        tick.set_color(color_of(arm))
    axes[0, 0].set_ylim(len(arms) - 0.5, -0.5)
    axes[0, 0].set_xlabel("datasets", fontsize=6.5, labelpad=1)
    handles = [Patch(color=style.WTL_COLORS[k], label=label) for k, label in
               (("win", "Gain > 0.001 (win)"), ("tie", "|gain| ≤ 0.001 (tie)"), ("loss", "Gain < −0.001 (loss)"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=7)
    yield fig, name, (
        f"{what}: number of datasets (out of up to {n_max}) on which each arm's five-fold mean headline "
        "score beats (green), ties (grey; |gain| ≤ 0.001, fixed before results) or trails (red) the same "
        "predictor without text, per predictor and — last column, with counts — for the per-dataset "
        "median gain over the seven predictors (native systems: their one comparison with the median "
        "no-text baseline). Only the sign of the raw ROC-AUC, macro AUC or R² gain is used, so "
        "classification and regression datasets are counted together. The dotted line marks half of "
        "the datasets. Descriptive; decision rows use the median over the complete decision-model cohort.")


def rank_stability(ranks, tau, arms, *, name, what):
    """Bump chart: rank of every arm within each predictor (pooled mean headroom share)."""
    if ranks is None or ranks.empty:
        return
    arms = [a for a in arms if a in set(ranks.representation)]
    models = [m for m in PREDICTORS if m in set(ranks.model_id)]
    table = ranks.pivot_table(index="representation", columns="model_id", values="rank").reindex(
        index=arms, columns=models)
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.3 + 0.22 * len(arms))),
                           layout="constrained")
    x = np.arange(len(models))
    order = table.mean(axis=1).sort_values().index
    for arm in order:
        values = table.loc[arm].to_numpy(float)
        color = color_of(arm)
        ax.plot(x, values, color=color, lw=1.5, alpha=0.85, zorder=2)
        for xi, (model, v) in enumerate(zip(models, values)):
            ax.scatter(xi, v, marker=MARKERS[model], s=26, color=color, edgecolors="white", linewidths=0.5,
                       zorder=3)
        ax.annotate(short_label(arm), (x[-1], values[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=7, color=color)
        ax.annotate(f"{np.nanmean(values):.1f}", (x[0], values[0]), xytext=(-8, 0), textcoords="offset points",
                    va="center", ha="right", fontsize=6.5, color=color)
    ax.set_xticks(x, [style.PREDICTOR_LABELS.get(m, m) for m in models], fontsize=7)
    ax.set_yticks(range(1, len(arms) + 1))
    ax.set_ylim(len(arms) + 0.6, 0.4)
    ax.set_xlim(-0.6, len(models) - 0.2)
    ax.set_ylabel("Rank of the arm within the predictor (1 = largest gain)", fontsize=7)
    ax.tick_params(axis="y", labelsize=6.5)
    layout.light_grid(ax, axis="y")
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    if tau is not None and not tau.empty:
        values = tau.tau_b.to_numpy(float)
        ax.set_title(f"Kendall τ_b between predictors' arm orderings: median {np.nanmedian(values):.2f} "
                     f"(range {np.nanmin(values):.2f} to {np.nanmax(values):.2f}, {len(values)} pairs)",
                     loc="left", fontsize=8)
    yield fig, name, (
        f"{what}: rank of each arm within each predictor (columns) by its equal-dataset mean share of "
        "the no-text headroom gained over all datasets (1 = largest; ties share the mean rank); one line "
        "per arm in its representation colour, labelled on the right, with its mean rank over predictors "
        "on the left; marker shape gives the predictor. Flat, parallel lines mean the predictors agree on "
        "the ordering of representations. The title summarises Kendall τ_b between every pair of "
        "predictors' orderings (analysis plan: ranking stability). Native systems share no predictor and "
        "are omitted; decision rows use the median over the complete decision-model cohort.")


def win_rate_matrix(pairwise, *, name, what):
    """Fold-level win rate of each row arm against each column arm, predictors pooled."""
    if pairwise is None or pairwise.empty:
        return
    from decisionlift.evaluations.B.group_b_views import MAIN_ARMS

    arms = [a for a in MAIN_ARMS if a in set(pairwise.learner) | set(pairwise.versus)]
    table = pairwise.pivot_table(index="learner", columns="versus", values="win_rate").reindex(
        index=arms, columns=arms)
    fig, ax = plt.subplots(figsize=(style.WIDTH_HALF, 3.0), layout="constrained")
    image = ax.imshow(table.to_numpy(float), cmap=style.AGREEMENT_DIVERGING, vmin=0, vmax=1)
    for (i, j), value in np.ndenumerate(table.to_numpy(float)):
        if np.isfinite(value):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(value - 0.5) > 0.3 else style.TEXT_COLOR)
    short = [short_label(a) for a in arms]
    ax.set_xticks(range(len(arms)), short, rotation=50, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(arms)), short, fontsize=6.5)
    for tick, arm in zip([*ax.get_xticklabels()], arms):
        tick.set_color(color_of(arm))
    for tick, arm in zip([*ax.get_yticklabels()], arms):
        tick.set_color(color_of(arm))
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("… against this arm", fontsize=7)
    ax.set_ylabel("Share of folds this arm wins …", fontsize=7)
    bar = fig.colorbar(image, ax=ax, shrink=0.75)
    bar.set_label("Row arm's fold win rate", fontsize=7)
    bar.ax.tick_params(labelsize=6)
    cells = int(pairwise.fold_cells.max())
    yield fig, name, (
        f"{what}: share of (dataset, predictor, outer fold) cells, up to {cells}, on which the row arm's "
        "headline score exceeds the column arm's (same predictor, same fold; ties count as not won); "
        "blue above 0.5, red below. Decision rows use the per-fold median over the complete decision-model "
        "cohort; the frozen, classifier and TAR arms use E5-small per column. Descriptive; intervals "
        "(dataset-cluster bootstrap) are in the printed table.")


# --------------------------------------------------------- B6 and B5 summaries, compute


PROPERTY_SHORT = {"log10_n_rows": "log10 rows", "n_text_fields": "text columns",
                  "n_non_text_fields": "non-text columns", "n_classes": "classes",
                  "log10_median_text_chars": "log10 median text length",
                  "missing_text_share": "empty-text share", "repeated_text_share": "repeated-text share",
                  "unseen_text_share": "unique row-text share", "free_text_share": "free-text column share",
                  "decision_redundancy_r2": "decision redundancy (all rows)",
                  "pilot_redundancy_r2": "decision redundancy (200-row pilot)"}


def where_text_helps(shares, associations, *, name, what, representation="decision/both/median"):
    """B6 summary: (a) Spearman rho of each label-free property with the headroom share gained,
    over predictors; (b, c) the two prespecified rule inputs against the gain, per dataset."""
    if shares is None or shares.empty:
        return
    assoc = None
    if associations is not None and not associations.empty and {"outcome", "task_family"} <= set(associations):
        assoc = associations[associations.representation.eq(representation)
                             & associations.task_family.eq("all") & associations.outcome.eq("headroom_share")]
        assoc = assoc[assoc.property.isin(PROPERTY_SHORT)] if not assoc.empty else None
    scatters = [c for c in ("log10_median_text_chars", "decision_redundancy_r2") if c in shares]
    if (assoc is None or assoc.empty) and not scatters:
        return
    fig = plt.figure(figsize=(style.WIDTH_FULL, 3.4), layout="constrained")
    grid = fig.add_gridspec(1, 1 + len(scatters), width_ratios=[1.45, *([1] * len(scatters))])
    letter = iter(LETTERS)
    if assoc is not None and not assoc.empty:
        ax = fig.add_subplot(grid[0])
        stats = assoc.groupby("property").agg(rho=("spearman_rho", "median"), low=("spearman_rho", "min"),
                                              high=("spearman_rho", "max"), q=("q_value_bh", "min"))
        stats = stats.sort_values("rho")
        y = np.arange(len(stats))
        shade_rows(ax, len(stats), start=0)
        colors = [style.DIRECTION_COLORS["higher"] if r > 0 else style.DIRECTION_COLORS["lower"] for r in stats.rho]
        ax.hlines(y, stats.low, stats.high, colors=colors, lw=1.0, alpha=0.6)
        significant = stats.q.le(0.10).to_numpy()
        ax.scatter(stats.rho[significant], y[significant], s=26, c=np.array(colors)[significant], zorder=3)
        ax.scatter(stats.rho[~significant], y[~significant], s=26, facecolors="white",
                   edgecolors=np.array(colors)[~significant], linewidths=0.9, zorder=3)
        ax.set_yticks(y, [PROPERTY_SHORT.get(p, p) for p in stats.index], fontsize=6.5)
        ax.tick_params(axis="y", length=0)
        ax.axvline(0, color=style.MEDIAN_COLOR, lw=0.7)
        ax.set_xlim(-1, 1)
        layout.light_grid(ax)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.set_xlabel("Spearman ρ with headroom share gained\n(dot: median over predictors; line: range)",
                      fontsize=7)
        ax.set_title(f"{next(letter)}  Dataset properties", loc="left", fontsize=8)
    else:
        next(letter)
    labels = {"log10_median_text_chars": ("Median text length\n(characters, log scale)", True),
              "decision_redundancy_r2": ("Decision redundancy\n(R² from non-text columns)", False)}
    for k, column in enumerate(scatters):
        ax = fig.add_subplot(grid[1 + k], sharey=fig.axes[-1] if k else None)
        colors = [style.TASK_COLORS[t] for t in shares.task_type]
        x = 10 ** shares[column] if labels[column][1] else shares[column]
        ax.vlines(x, shares.low, shares.high, colors=colors, lw=0.6, alpha=0.5)
        ax.scatter(x, shares.value, s=18, c=colors, zorder=3, linewidths=0.3, edgecolors="white")
        if labels[column][1]:
            ax.set_xscale("log")
        _zero(ax, "y")
        layout.light_grid(ax, axis="both")
        ax.tick_params(labelsize=6.5)
        ax.set_xlabel(labels[column][0], fontsize=7)
        if k == 0:
            ax.set_ylabel("Headroom share gained, median model\n(median over predictors; ↑ better)", fontsize=7)
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.set_title(f"{next(letter)}  {'Text length' if labels[column][1] else 'Redundancy'}", loc="left",
                     fontsize=8)
    handles = layout.task_handles(marker=True)
    if assoc is not None and not assoc.empty:
        handles += [Line2D([], [], ls="none", marker="o", ms=4, color=style.MEDIAN_COLOR, label="BH q ≤ 0.10"),
                    Line2D([], [], ls="none", marker="o", ms=4, mfc="white", mec=style.MEDIAN_COLOR,
                           label="q > 0.10")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False, fontsize=7)
    yield fig, name, (
        f"{what} (B6, exploratory): (a) Spearman correlation across datasets between each label-free "
        "dataset property and the share of the no-text headroom gained by the median decision model's "
        "both-view features, one estimate per predictor (dot: median over the seven predictors; line: "
        "their range; filled when any predictor's Benjamini–Hochberg q ≤ 0.10 over the B6 property grid; "
        "blue negative, red positive). (b, c) Per dataset, the same gain (median over predictors; line: "
        "their range) against the two prespecified inputs of the leave-one-dataset-out rule: median text "
        "length and decision redundancy (how well non-text columns predict the decision output); marker "
        "colour gives the task. Associations, not causal effects.")


def labelled_data(curves, *, name, what, representations=None):
    """B5 summary: pooled headroom share gained against labelled training rows (log2), main and
    extended curves, mean over the seven predictors with the predictors' own pooled curves."""
    if curves is None or curves.empty:
        return
    from decisionlift.reporting.group_b import SIZE_ARMS, _size_ticks, line_of, marker_of

    representations = representations or SIZE_ARMS
    data = curves[curves.representation.isin(representations)]
    present = [c for c in ("main", "extended") if c in set(data.curve)]
    if data.empty or not present:
        return
    fig, axes = plt.subplots(1, len(present), figsize=(style.WIDTH_FULL, 2.9), layout="constrained",
                             squeeze=False, sharey=True)
    arms = [r for r in representations if r in set(data.representation)]
    for k, (ax, curve) in enumerate(zip(axes[0], present)):
        part = data[data.curve.eq(curve)]
        for arm in arms:
            rows = part[part.representation.eq(arm)]
            main = rows[rows.model_id.eq("all")].sort_values("training_size")
            spread = rows[rows.model_id.ne("all")].groupby("training_size").pooled.agg(["min", "max"])
            ax.fill_between(np.log2(spread.index), spread["min"], spread["max"], color=color_of(arm),
                            alpha=0.08, lw=0)
            ax.fill_between(np.log2(main.training_size), main.ci_low, main.ci_high, color=color_of(arm),
                            alpha=0.22, lw=0)
            ax.plot(np.log2(main.training_size), main.pooled, color=color_of(arm), lw=1.4, ls=line_of(arm),
                    marker=marker_of(arm), ms=3)
        _zero(ax, "y")
        _size_ticks(ax, sorted(set(part.training_size)))
        layout.light_grid(ax, axis="both")
        ax.tick_params(axis="y", labelsize=6.5)
        ax.set_xlabel("Labelled training rows (log2 scale)", fontsize=7)
        n = int(part.datasets.max())
        ax.set_title(f"{LETTERS[k]}  {'Main curve' if curve == 'main' else 'Extended curve'} ({n} datasets)",
                     loc="left", fontsize=8)
    axes[0, 0].set_ylabel("Headroom share gained over the\nsame-size no-text baseline (↑ better)", fontsize=7)
    handles = [Line2D([], [], color=color_of(a), lw=1.4, ls=line_of(a), marker=marker_of(a), ms=3,
                      label=_label(a).replace(" (median model)", " (median)")) for a in arms]
    handles.append(Patch(color=style.MEDIAN_COLOR, alpha=0.1, label="Range of the seven predictors"))
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=7)
    yield fig, name, (
        f"{what} (B5): share of the same-size, same-draw no-text baseline's headroom gained, against "
        "the number of sampled labelled training rows (nested stratified subsamples; test rows "
        "unchanged), pooled over all datasets of each curve with DerSimonian–Laird random effects "
        "(five-fold means averaged over draws; draw variance as within-dataset variance) for the mean "
        "over the seven predictors (line, 95% interval: dark band) and the range of the predictors' own "
        "pooled curves (faint band). (a) Main curve: every dataset at 128–2,048 rows; (b) extended curve: "
        "the datasets with at least 16,384 training rows in every fold, at every size. The decision line "
        "is the per-dataset median over the complete decision-model cohort (both view); frozen and "
        "classifier arms use E5-small per column. Both panels share one axis.")


def quality_vs_compute(points, *, name, what):
    """(a) Each decision model's usefulness against its extraction GPU time per request;
    (b) every arm's usefulness against predictor fit time per training row."""
    if points is None or points.empty:
        return
    cost = "gpu_hours_per_1000_requests"
    data = points.loc[points.representation.str.startswith("decision/both/")].dropna(subset=[cost, "value"])
    data = data[data[cost].gt(0)]
    if data.empty:
        return
    single = data[data.representation.str.match(r"^decision/[a-z_]+/(?!median)")]
    named = data.drop(index=single.index)
    fit = points.dropna(subset=["fit_hours_per_1000_rows", "value"]) if "fit_hours_per_1000_rows" in points else None
    fit = fit[fit.fit_hours_per_1000_rows.gt(0) & ~fit.representation.str.match(r"^decision(\+frozen)?/[a-z_]+/(?!median)")] \
        if fit is not None else None
    two = fit is not None and not fit.empty
    fig, axes = plt.subplots(1, 2 if two else 1, figsize=(style.WIDTH_FULL, 3.1), layout="constrained",
                             squeeze=False, sharey=True)
    ax = axes[0, 0]
    providers = single.representation.str.split("/").str[2]
    colors = [style.decision_color(p) for p in providers]
    ax.vlines(single[cost], single.low, single.high, colors=colors, lw=0.6, alpha=0.4)
    ax.scatter(single[cost], single.value, s=22, c=colors, linewidths=0.4, edgecolors="white", zorder=3)
    for (_, row), provider in zip(single.iterrows(), providers):
        ax.annotate(style.DECISION_SHORT.get(provider, provider), (row[cost], row.value), xytext=(3, 2),
                    textcoords="offset points", fontsize=5.8, color=style.decision_color(provider))
    for _, row in named.iterrows():
        ax.vlines(row[cost], row.low, row.high, color=style.PREDICTOR_INK, lw=1.0)
        ax.scatter(row[cost], row.value, s=34, marker="D", color=style.PREDICTOR_INK, zorder=4,
                   edgecolors="white", linewidths=0.5)
    ax.set_xscale("log")
    _zero(ax, "y")
    layout.light_grid(ax, axis="both")
    ax.tick_params(labelsize=6.5)
    ax.set_xlabel("Extraction GPU-hours per 1,000 distinct requests\n(log scale; ← cheaper)", fontsize=7)
    ax.set_ylabel("Mean headroom share gained (all datasets;\nmedian over predictors, line: range)", fontsize=7)
    ax.set_title(f"{LETTERS[0]}  Decision models (both view)", loc="left", fontsize=8)
    handles = style.family_handles(sorted(set(providers)), marker="o", size=4)
    if not named.empty:
        handles.append(Line2D([], [], ls="none", marker="D", ms=4, color=style.PREDICTOR_INK,
                              label="Cohort median"))
    if two:
        ax = axes[0, 1]
        for _, row in fit.iterrows():
            color = color_of(row.representation)
            ax.vlines(row.fit_hours_per_1000_rows, row.low, row.high, color=color, lw=0.8, alpha=0.6)
            ax.scatter(row.fit_hours_per_1000_rows, row.value, s=30, color=color, zorder=3,
                       edgecolors="white", linewidths=0.5,
                       marker=NATIVE_MARKER if row.representation.startswith("native/") else "o")
            ax.annotate(short_label(row.representation), (row.fit_hours_per_1000_rows, row.value),
                        xytext=(3, 2), textcoords="offset points", fontsize=5.8, color=color)
        ax.set_xscale("log")
        _zero(ax, "y")
        layout.light_grid(ax, axis="both")
        ax.tick_params(labelsize=6.5)
        ax.set_xlabel("Predictor fit hours per 1,000 training rows\n(median over fits; log scale; ← cheaper)",
                      fontsize=7)
        ax.set_title(f"{LETTERS[1]}  Every arm (fit cost only)", loc="left", fontsize=8)
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=6.5)
    cohort = (
        "The diamond pairs the full cohort’s median extraction rate with the median-model utility arm. "
        if not named.empty else "The cohort median is unavailable with the current coverage. ")
    yield fig, name, (
        f"{what}: (a) each decision model (colour = architecture family) pairs its both-view gain with the "
        "GPU-hours recorded for its successful extraction jobs per 1,000 distinct requests in the "
        "audited workload. The vertical coordinate is the median across predictors of the "
        f"equal-dataset mean headroom share gained (line: range over predictors). {cohort}"
        + ("(b) Every arm's same utility against the median predictor fit wall time per 1,000 training "
           "rows; extraction and encoding costs are not included there. " if two else "")
        + "The table identifies missing rates. Requests and training rows are different denominators.")

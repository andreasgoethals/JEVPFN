"""Group A synthesis figures: model fingerprint, measure correlations and the dataset x model view.

Inputs are the tables of `src.evaluation.a_synthesis`; nothing here computes a statistic beyond
ranks for colouring. Each generator yields ``(figure, stem, caption)`` and yields nothing when
its export is missing, so the notebook keeps its waiting state.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from src.evaluation import a_synthesis as synth
from src.visualize import layout, style

#: Two-line column heads of the fingerprint (block, head). The arrow names the better side.
HEADS = {
    "quality_percentile": "Quality\npct. ↑", "classification_auc": "AUC\ncls. ↑",
    "regression_spearman": "ρ\nreg. ↑", "log_loss": "Log\nloss ↓", "ece": "ECE\n↓",
    "mean_top_probability": "Top\nprob.", "consensus_agreement": "Cons.\nagree.",
    "wording_excess": "Word-\ning ↓", "field_order_excess": "Field\norder ↓", "option_order_excess": "Option\norder ↓",
    "encoder_spearman": "Enc.\ndist. ρ", "parameters_billion": "Params\n(B)",
}
FORMATS = {"parameters_billion": "{:.0f}", "log_loss": "{:.2f}", "quality_percentile": "{:.2f}", "ece": "{:.3f}",
           "encoder_spearman": "{:.3f}", "wording_excess": "{:.3f}", "field_order_excess": "{:.3f}",
           "option_order_excess": "{:.3f}"}
BLOCK_LABELS = {"A1 quality": "A1 quality", "A1 calibration": "A1 calibration", "A1 outputs": "A1 outputs",
                "A2 robustness": "A2 excess TV", "A3 geometry": "A3", "Size": "Size"}


def _short(provider):
    return style.DECISION_SHORT.get(provider, provider)


def _family_color(provider):
    return style.ARCHITECTURE_COLORS.get(style.DECISION_FAMILY.get(provider, "not_stated"), style.TEXT_COLOR)


def _cell_text(value, key):
    if not np.isfinite(value):
        return "–"
    text = FORMATS.get(key, "{:.3f}" if abs(value) < 0.1 else "{:.2f}").format(value)
    return text.replace("0.", ".", 1) if text.startswith(("0.", "-0.")) else text


def _ink(rgba):
    r, g, b, _ = rgba
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else style.TEXT_COLOR


def _strands_label(ax, providers, axis="y"):
    ticks = ax.get_yticklabels() if axis == "y" else ax.get_xticklabels()
    for tick, provider in zip(ticks, providers):
        if provider == "strands":
            tick.set_color(style.STRANDS_HIGHLIGHT)
            tick.set_fontweight("bold")


def model_order(measures: pd.DataFrame) -> list[str]:
    """Best mean quality percentile first; models without quality keep roster order at the end."""
    frame = measures.assign(_q=measures.quality_percentile.fillna(-1))
    return list(frame.sort_values("_q", ascending=False, kind="stable").provider)


# ------------------------------------------------------------------------------ fingerprint


def model_fingerprint(measures: pd.DataFrame):
    """Models x measures: colour = standing (better side) or value rank (descriptive), value printed."""
    if measures.empty or measures.quality_percentile.isna().all():
        return
    keys = [key for key, *_ in synth.MEASURES if key in measures and measures[key].notna().any()]
    order = model_order(measures)
    table = measures.set_index("provider").reindex(order)
    standing_cmap = plt.get_cmap(style.SYNTH_STANDING_CMAP)
    value_cmap = plt.get_cmap(style.SYNTH_VALUE_CMAP)
    fig, ax = plt.subplots(figsize=style.SYNTH_FINGERPRINT_SIZE)
    n_rows, n_cols = len(order), len(keys)
    for j, key in enumerate(keys):
        column = table[key].astype(float)
        present = column.dropna()
        pct = present.rank(pct=False, method="average")
        scale = (pct - 1) / max(len(present) - 1, 1)  # 0 = lowest value, 1 = highest.
        direction = synth.MEASURE_DIRECTION[key]
        for i, provider in enumerate(order):
            value = column[provider]
            if not np.isfinite(value):
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=style.FAINT_COLOR,
                                       edgecolor="white", hatch=style.EXCLUDED_HATCH, linewidth=0.6))
                ax.text(j, i, "–", ha="center", va="center", fontsize=style.SYNTH_CELL_FONT, color=style.MISSING_COLOR)
                continue
            share = scale[provider]
            if direction == 0:
                rgba = value_cmap(0.08 + 0.72 * share)
            else:
                goodness = share if direction > 0 else 1 - share
                rgba = standing_cmap(0.1 + 0.8 * goodness)
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=rgba, edgecolor="white", linewidth=0.6))
            ax.text(j, i, _cell_text(value, key), ha="center", va="center", fontsize=style.SYNTH_CELL_FONT,
                    color=_ink(rgba))
    # Family strip left of the matrix.
    for i, provider in enumerate(order):
        ax.add_patch(Rectangle((-1.0, i - 0.5), 0.32, 1, facecolor=_family_color(provider), edgecolor="white",
                               linewidth=0.6, clip_on=False))
    if "strands" in order:
        i = order.index("strands")
        ax.add_patch(Rectangle((-1.05, i - 0.5), n_cols + 0.55, 1, facecolor="none",
                               edgecolor=style.STRANDS_HIGHLIGHT, linewidth=1.3, clip_on=False, zorder=5))
    ax.set_xlim(-1.05, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_yticks(range(n_rows), [_short(p) for p in order], fontsize=7.5)
    _strands_label(ax, order)
    ax.set_xticks(range(n_cols), [HEADS.get(k, k) for k in keys], fontsize=7)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=2)
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(False)
    # Block brackets above the heads, and white gaps between blocks.
    blocks = [synth.MEASURE_BLOCK[k] for k in keys]
    start = 0
    for j in range(1, n_cols + 1):
        if j == n_cols or blocks[j] != blocks[start]:
            ax.annotate("", xy=(start - 0.42, -1.75), xytext=(j - 0.58, -1.75), xycoords="data",
                        arrowprops=dict(arrowstyle="-", color=style.TOTAL_COLOR, lw=0.7), annotation_clip=False)
            ax.text((start + j - 1) / 2, -1.95, BLOCK_LABELS[blocks[start]], ha="center", va="bottom", fontsize=7,
                    color=style.TOTAL_COLOR, clip_on=False)
            if j < n_cols:
                ax.axvline(j - 0.5, color="white", lw=2.4, zorder=4)
            start = j
    # Legend: families, then the two colour meanings.
    handles = style.family_handles(order, marker="s", size=6)
    handles += [Patch(facecolor=standing_cmap(0.9), label="better than most"),
                Patch(facecolor=standing_cmap(0.1), label="worse than most"),
                Patch(facecolor=value_cmap(0.8), label="higher value (no better side)"),
                Patch(facecolor=style.FAINT_COLOR, hatch=style.EXCLUDED_HATCH, edgecolor="white", label="not measured")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=7, columnspacing=1.0,
               handletextpad=0.4, handlelength=1.1)
    ax.set_title(f"Group A fingerprint of {n_rows} decision models (best mean quality first)", pad=34, fontsize=9)
    counts = {k: int(measures[f"n_{k}"].max()) for k in keys if f"n_{k}" in measures}
    a2 = [k for k in keys if synth.MEASURE_BLOCK[k] == "A2 robustness"]
    a2_models = int(measures[a2[0]].notna().sum()) if a2 else 0
    yield fig, "model_fingerprint", (
        f"One row per decision model, ordered by the mean within-dataset quality percentile over "
        f"{counts.get('quality_percentile', 18)} datasets (1 = best model on a dataset, 0 = worst; ROC-AUC for "
        "classification, expected-level Spearman ρ for regression). Columns: A1 medians over datasets of ROC-AUC "
        f"(binary or macro one-vs-rest, {counts.get('classification_auc', 9)} classification datasets), "
        f"regression ρ ({counts.get('regression_spearman', 9)}), log loss and top-label expected calibration error "
        "(ECE, ten bins; classification), mean top probability and the share of distinct inputs whose top answer "
        "equals the leave-one-out consensus (cons. agree.; all datasets), all on joint requests; A2 equal-dataset "
        "mean excess total variation (TV) over unchanged replays on joint requests for the three rewordings "
        f"({counts.get('wording_excess', 18)} datasets), reversed text-field order "
        f"({counts.get('field_order_excess', 16)}) and reversed option order "
        f"({counts.get('option_order_excess', 6)} multiclass datasets), {a2_models} models; A3 equal-dataset mean "
        "Spearman correlation between a model's total-variation distances and the frozen encoders' cosine distances "
        "(enc. dist. ρ; per-column texts, averaged over three encoders); verified parameter count. Cell text is "
        "the value (leading zero dropped). Colour: for columns with a better side (↑ higher, ↓ lower is better) "
        "the model's rank among measured models on a brown (worst) to green (best) scale; for descriptive columns "
        "its value rank in purple (darker = higher). Hatched: not measured or not stated. Left strip: "
        "architecture family. Outlined row: Strands 2B, the model studied in Group C."
    )


# ------------------------------------------------------------------------------ correlations

CORRELATION_KEYS = ("quality_percentile", "classification_auc", "regression_spearman", "log_loss", "ece",
                    "mean_top_probability", "consensus_agreement", "wording_excess", "field_order_excess",
                    "option_order_excess", "encoder_spearman", "parameters_billion")
SHORT_LABELS = {
    "quality_percentile": "Quality percentile ↑", "classification_auc": "ROC-AUC, cls. ↑",
    "regression_spearman": "Spearman ρ, reg. ↑", "log_loss": "Log loss ↓", "ece": "ECE ↓",
    "mean_top_probability": "Top probability", "consensus_agreement": "Consensus agreement",
    "wording_excess": "A2 wording ↓", "field_order_excess": "A2 field order ↓",
    "option_order_excess": "A2 option order ↓", "encoder_spearman": "A3 encoder ρ",
    "parameters_billion": "Parameters",
}


def measure_correlations(correlations: pd.DataFrame, measures: pd.DataFrame):
    """(a) Lower-triangle Spearman matrix between measures; (b) each measure against quality, with CI."""
    if correlations.empty or correlations.rho.isna().all():
        return
    keys = [k for k in CORRELATION_KEYS if k in set(correlations.left) | set(correlations.right)]
    lookup = {}
    for row in correlations.itertuples():
        lookup[(row.left, row.right)] = lookup[(row.right, row.left)] = row
    n_models = {k: int(measures[k].notna().sum()) for k in keys}
    labels = [f"{SHORT_LABELS.get(k, k)} ({n_models[k]})" if n_models[k] < len(measures) else SHORT_LABELS.get(k, k)
              for k in keys]
    cmap = plt.get_cmap(style.SYNTH_CORRELATION_CMAP)
    norm = mcolors.Normalize(-1, 1)
    fig = plt.figure(figsize=style.SYNTH_CORRELATION_SIZE)
    grid = fig.add_gridspec(1, 2, width_ratios=[2.15, 1], wspace=0.05)
    ax = fig.add_subplot(grid[0])
    forest = fig.add_subplot(grid[1])
    n = len(keys)
    for i in range(1, n):
        for j in range(i):
            row = lookup.get((keys[i], keys[j]))
            rho = getattr(row, "rho", np.nan)
            if not np.isfinite(rho):
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=style.FAINT_COLOR, edgecolor="white"))
                continue
            rgba = cmap(norm(rho))
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=rgba, edgecolor="white", linewidth=0.6))
            excludes = np.isfinite(row.ci_low) and (row.ci_low > 0 or row.ci_high < 0)
            ax.text(j, i, f"{rho:.2f}".replace("0.", ".", 1), ha="center", va="center",
                    fontsize=style.SYNTH_CELL_FONT, color=_ink(rgba), fontweight="bold" if excludes else "normal")
    ax.set_xlim(-0.5, n - 1.5)
    ax.set_ylim(n - 0.5, 0.5)
    ax.set_yticks(range(1, n), labels[1:], fontsize=7)
    ax.set_xticks(range(n - 1), labels[:-1], fontsize=7, rotation=50, ha="right", rotation_mode="anchor")
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title("a  Spearman ρ between model-level measures", fontsize=8.5)
    # Forest: every other measure against the pooled quality percentile.
    others = [k for k in keys if k != "quality_percentile"
              and k not in ("classification_auc", "regression_spearman")]
    rows = [lookup.get(("quality_percentile", k)) for k in others]
    y = np.arange(len(others))
    for yi, row in zip(y, rows):
        if row is None or not np.isfinite(row.rho):
            continue
        color = cmap(norm(row.rho))
        if np.isfinite(row.ci_low):
            forest.plot([row.ci_low, row.ci_high], [yi, yi], color=style.MEDIAN_COLOR, lw=1.0, solid_capstyle="butt")
        forest.scatter(row.rho, yi, s=34, color=color, edgecolor=style.MEDIAN_COLOR, linewidth=0.7, zorder=3)
    forest.axvline(0, color=style.MEDIAN_COLOR, lw=0.7)
    forest.set_yticks(y, [labels[keys.index(k)] for k in others], fontsize=7)
    forest.yaxis.tick_right()
    forest.spines["right"].set_visible(True)
    forest.spines["left"].set_visible(False)
    forest.set_ylim(len(others) - 0.5, -0.5)
    forest.set_xlim(-1.05, 1.05)
    forest.set_xticks([-1, -0.5, 0, 0.5, 1], ["−1", "−.5", "0", ".5", "1"], fontsize=7)
    forest.set_xlabel("ρ with quality percentile\n(model bootstrap 95% CI)", fontsize=7.5)
    layout.light_grid(forest, axis="x")
    forest.set_title("b  Measures vs quality", fontsize=8.5)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    inset = ax.inset_axes([0.55, 0.86, 0.4, 0.035])
    bar = fig.colorbar(sm, cax=inset, orientation="horizontal")
    bar.set_ticks([-1, 0, 1], labels=["−1", "0", "+1"], fontsize=7)
    inset.set_title("Spearman ρ (bold: 95% CI excludes 0)", fontsize=7, fontweight="normal", loc="center")
    bar.outline.set_visible(False)
    total = len(measures)
    yield fig, "measure_correlations", (
        f"Spearman rank correlation between model-level Group A measures across the {total} decision models "
        "(the measures and their aggregation as in the fingerprint figure; ↑/↓ mark the better side). (a) Lower "
        "triangle, colour and cell text = ρ over the models measured on both; bold = model-bootstrap 95% interval "
        "(2,000 resamples of models with replacement) excludes 0. A number after a label is the number of models "
        "with that measure when fewer than all (A2 lacks Strands 2B; parameter counts are verified for "
        "only some models). (b) ρ of each measure with the quality percentile, with its model-bootstrap 95% "
        "interval. The models are a selected cohort, not a sample, so ρ and intervals are descriptive."
    )


# ------------------------------------------------------------------------------ datasets


def dataset_model_quality(matrix: pd.DataFrame, profile: pd.DataFrame):
    """(a) dataset x model quality deviation; (b) cohort spread per dataset; (c) A2 wording sensitivity."""
    if matrix.empty:
        return
    prof = profile.set_index("dataset_id").reindex(matrix.index)
    deviation = matrix.sub(prof.cohort_median, axis=0)
    has_a2 = prof.wording_excess.notna().any()
    fig = plt.figure(figsize=style.SYNTH_DATASET_SIZE)
    ratios = [4.0, 1.45, 0.75] if has_a2 else [4.0, 1.45]
    grid = fig.add_gridspec(1, len(ratios), width_ratios=ratios, wspace=0.06)
    ax = fig.add_subplot(grid[0])
    spread = fig.add_subplot(grid[1], sharey=ax)
    cmap = plt.get_cmap(style.SYNTH_DEVIATION_CMAP)
    limit = style.SYNTH_DEVIATION_LIMIT
    norm = mcolors.Normalize(-limit, limit)
    image = ax.imshow(deviation.to_numpy(float), cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix.iat[i, j]
            if not np.isfinite(value):
                continue
            rgba = cmap(norm(np.clip(deviation.iat[i, j], -limit, limit)))
            ax.text(j, i, f"{100 * value:.0f}".replace("-", "−"), ha="center", va="center", fontsize=7,
                    color=_ink(rgba))
    providers = list(matrix.columns)
    names = [prof.name.get(d, d) for d in matrix.index]
    layout.dataset_axis(ax, names, list(prof.task), fontsize=7, separators=False)
    for k in range(1, len(prof)):
        if prof.task.iloc[k] != prof.task.iloc[k - 1]:
            for a in (ax, spread):
                a.axhline(k - 0.5, color="white" if a is ax else style.GRID_COLOR, lw=2.0 if a is ax else 0.8)
    ax.set_xticks(range(len(providers)), [_short(p) for p in providers], rotation=60, ha="left",
                  rotation_mode="anchor", fontsize=7)
    ax.xaxis.tick_top()
    for tick, provider in zip(ax.get_xticklabels(), providers):
        tick.set_color(_family_color(provider))
    _strands_label(ax, providers, axis="x")
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("a  Quality × 100; colour = difference to the dataset's cohort median",
                  fontsize=7.5, loc="left")
    # (b) cohort spread on each dataset's own scale.
    y = np.arange(len(prof))
    colors = [style.TASK_COLORS[t] for t in prof.task]
    spread.hlines(y, prof.low, prof.high, color=style.GRID_COLOR, lw=3.2, zorder=1)
    spread.hlines(y, prof.q1, prof.q3, color=colors, lw=3.2, alpha=0.45, zorder=2)
    spread.scatter(prof.cohort_median, y, color=colors, s=14, zorder=3, edgecolor="white", linewidth=0.4)
    if "strands" in matrix.columns:
        spread.scatter(matrix["strands"], y, marker="|", s=40, color=style.STRANDS_HIGHLIGHT, linewidth=1.3, zorder=4)
    classification = prof.task.ne("regression").to_numpy()
    for mask, ref in ((classification, 0.5), (~classification, 0.0)):
        if mask.any():
            rows = y[mask]
            spread.vlines(ref, rows.min() - 0.5, rows.max() + 0.5, color=style.WINDOW_COLOR, lw=0.7, ls=":")
    spread.set_xlim(-0.15, 1.0)
    spread.set_xticks([0, 0.5, 1], ["0", ".5", "1"], fontsize=7)
    spread.tick_params(axis="y", left=False, labelleft=False)
    spread.spines["left"].set_visible(False)
    layout.light_grid(spread, axis="x")
    spread.set_xlabel("b  AUC (cls.) or ρ (reg.)", fontsize=7.5)
    spread.set_title("Cohort spread", fontsize=8)
    if has_a2:
        sens = fig.add_subplot(grid[2], sharey=ax)
        sens.barh(y, prof.wording_excess, color=colors, height=0.62, alpha=0.85)
        sens.set_xlim(0, max(0.07, float(prof.wording_excess.max()) * 1.1))
        sens.set_xticks([0, 0.03, 0.06], ["0", ".03", ".06"], fontsize=7)
        sens.tick_params(axis="y", left=False, labelleft=False)
        sens.spines["left"].set_visible(False)
        layout.light_grid(sens, axis="x")
        sens.set_xlabel("c  Excess TV", fontsize=7.5)
        sens.set_title("A2 wording", fontsize=8)
        for k in range(1, len(prof)):
            if prof.task.iloc[k] != prof.task.iloc[k - 1]:
                sens.axhline(k - 0.5, color=style.GRID_COLOR, lw=0.8)
    bar = fig.colorbar(image, ax=ax, location="bottom", shrink=0.5, aspect=30, pad=0.02, anchor=(0.0, 1.0))
    bar.set_ticks([-limit, 0, limit], labels=[f"−{limit:.2f} worse", "cohort median", f"+{limit:.2f} better"],
                  fontsize=7)
    bar.outline.set_visible(False)
    handles = [Line2D([], [], ls="none", marker="o", ms=4, color=style.MEDIAN_COLOR, label="cohort median"),
               Line2D([], [], color=style.MEDIAN_COLOR, lw=3, alpha=0.45, label="interquartile range"),
               Line2D([], [], color=style.GRID_COLOR, lw=3, label="worst to best model")]
    if "strands" in matrix.columns:
        handles.append(Line2D([], [], ls="none", marker="|", ms=7, mew=1.3, color=style.STRANDS_HIGHLIGHT,
                              label="Strands 2B"))
    fig.legend(handles=handles, loc="lower right", ncol=2, fontsize=7, bbox_to_anchor=(1.0, 0.0),
               handlelength=1.3, columnspacing=0.9)
    a2_models = int(prof.wording_models.max()) if has_a2 else 0
    yield fig, "dataset_model_quality", (
        f"Stand-alone quality of {matrix.shape[1]} decision models on {matrix.shape[0]} datasets (A1, joint "
        "requests): ROC-AUC (binary) or macro one-vs-rest ROC-AUC (multiclass) for classification, Spearman ρ "
        "between expected level and target for regression; dataset labels coloured by task, rows grouped by task "
        "and sorted by cohort median (highest first). (a) Cell text = value × 100; colour = value minus the "
        f"dataset's median over models, clipped at ±{limit:.2f}; columns ordered by mean quality percentile as in "
        "the fingerprint, model names coloured by architecture family. (b) Per dataset, median over models (dot), "
        "interquartile range (bar) and worst to best model (grey); dotted lines mark chance (AUC 0.5, ρ 0)."
        + (f" (c) Median over {a2_models} models of the A2 excess total variation (TV) of the three rewordings "
           "over unchanged replays on joint requests." if has_a2 else "")
    )


def strands_lines(position: pd.DataFrame) -> list[str]:
    """Plain-text summary lines of one model's cohort position (for the printed report)."""
    lines = []
    for row in position.itertuples():
        label = synth.MEASURE_LABELS.get(row.measure, row.measure)
        if not np.isfinite(row.value):
            lines.append(f"{label}: not measured ({row.models} other models measured).")
            continue
        lines.append(f"{label}: {row.value:.3f} (cohort median {row.cohort_median:.3f}, others "
                     f"{row.others_min:.3f}-{row.others_max:.3f}; "
                     + (f"{int(row.rank_best)} of {row.models} from the best)." if np.isfinite(row.rank_best)
                        else f"{int(row.rank_high)} of {row.models} from the highest)."))
    return lines

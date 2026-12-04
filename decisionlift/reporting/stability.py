"""A2 figures: change beyond replay noise, where it happens, averaging skill, wording averaging.

December 2026 revision: model names carry their architecture-family colour; a per-dataset view
of top-answer flips shows where presentation changes decisions; the wording-averaging view no
longer plots the replay series (identically zero in the export) but states it in the caption.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from decisionlift.reporting import layout, style
from decisionlift.reporting.decision_diagnostics import _models, model_ticks

DOT_COLOR = "#7A8794"

FACTORS = (("wording", "Wording"), ("field_order", "Field order"), ("option_order", "Option order"))
FACTOR_SCOPE = {"wording": "per-column and joint", "field_order": "joint, ≥ 2 text fields",
                "option_order": "multiclass"}
MODE_MARKERS = {"per_column": "o", "joint": "s"}
MODE_NAMES = {"per_column": "Per-column requests", "joint": "Joint requests"}


def _model_axis(ax, names):
    model_ticks(ax, names)
    ax.set_ylim(len(names) - 0.5, -0.5)


def _datasets_per_factor(summary):
    return {f: int(summary.loc[summary.factor.eq(f), "datasets"].max()) if summary.factor.eq(f).any() else 0
            for f, _ in FACTORS}


def _replay_sentence(replay_max):
    if replay_max is None or not np.isfinite(replay_max):
        return ""
    if replay_max == 0:
        return (" Every unchanged replay reproduced the original probabilities exactly (replay distance 0 for every "
                "model and dataset), so the excess equals the raw change.")
    return f" The largest mean replay distance of any model and dataset is {replay_max:.4f}."


def stability_order(summary, factor="wording", mode="joint"):
    """Models ordered by their equal-dataset mean change for one factor and mode (largest first)."""
    rows = summary[summary.factor.eq(factor) & summary["mode"].eq(mode)].sort_values("mean", ascending=False)
    rest = [p for p in _models(summary.provider) if p not in set(rows.provider)]
    return [*rows.provider, *rest]


def excess_change_figure(summary, *, order=None, replay_max=None):
    """A2 summary: per model, the change caused by one presentation factor beyond replay noise.

    ``summary`` is `group_a.excess_summary` (equal-dataset mean and dataset-bootstrap interval);
    ``replay_max`` the largest replay distance in the export, stated in the caption.
    """
    if summary.empty:
        return
    names = list(order) if order else stability_order(summary)
    names = [n for n in names if n in set(summary.provider)]
    counts = _datasets_per_factor(summary)
    factors = [(f, label) for f, label in FACTORS if counts[f]]
    fig, axes = plt.subplots(1, len(factors), sharey=True, squeeze=False,
                             figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.45 + 0.19 * len(names))))
    axes = axes[0]
    for k, (ax, (factor, label)) in enumerate(zip(axes, factors)):
        frame = summary[summary.factor.eq(factor)]
        modes = [m for m in ("per_column", "joint") if frame["mode"].eq(m).any()]
        offsets = {"per_column": -0.17, "joint": 0.17} if len(modes) == 2 else {modes[0]: 0.0}
        for mode in modes:
            rows = frame[frame["mode"].eq(mode)].set_index("provider").reindex(names)
            y = np.arange(len(names)) + offsets[mode]
            color = style.MODE_COLORS[mode]
            ax.hlines(y, rows.ci_low, rows.ci_high, color=color, lw=1.0, alpha=0.8, zorder=2)
            ax.scatter(rows["mean"], y, s=13, marker=MODE_MARKERS[mode], color=color, linewidths=0, zorder=3)
        ax.axvline(0, color=style.MEDIAN_COLOR, lw=0.8, zorder=1)
        ax.set_xlim(0, None)
        ax.set_title(f"{'abc'[k]}  {label}, N = {counts[factor]}\n({FACTOR_SCOPE[factor]})", fontsize=7.5)
        ax.set_xlabel("Mean TV change − replay", fontsize=7.5)
        ax.tick_params(axis="x", labelsize=7)
        layout.light_grid(ax)
    _model_axis(axes[0], names)
    for ax in axes[1:]:
        ax.tick_params(axis="y", length=0)
    fig.legend(handles=[Line2D([], [], ls="-", marker=MODE_MARKERS[m], ms=4, lw=1.0, color=style.MODE_COLORS[m],
                               label=f"{MODE_NAMES[m]}: mean, 95% CI") for m in ("per_column", "joint")]
               + [Line2D([], [], color=style.MEDIAN_COLOR, lw=0.8, label="Replay noise (0)")],
               loc="outside lower center", ncol=3, frameon=False, fontsize=7.5)
    yield fig, "excess_change", (
        f"Change in the probabilities of each of {len(names)} decision models caused by one presentation factor, "
        "beyond the change between "
        "unchanged replays of the same requests. Per dataset and request: total variation (TV) distance between the "
        "fresh original and the changed presentation (full probability vector; nine ordered levels for regression) "
        "minus the mean TV of the two unchanged replays; wording averages its three rewordings. Markers: "
        "equal-dataset mean per request mode (circles per-column, squares joint requests); lines: 95% percentile "
        "intervals from 2,000 bootstrap resamples of datasets. Rows are ordered by the mean joint-request wording "
        "change (largest first); name colour = architecture family. N is the number of datasets with the factor "
        "(field order: joint requests with at least two non-empty fields; option order: multiclass, realigned by "
        "class identity); x axes differ between panels." + _replay_sentence(replay_max)
    )


def sensitivity_by_dataset(flips, *, mode="joint", replay_max=None):
    """Where presentation changes decisions: top-answer flip rate per dataset, one dot per model.

    ``flips`` is `group_a.flip_rate_by_dataset` (one request mode).
    """
    from decisionlift.reporting.study import _ordered_datasets

    if flips.empty:
        return
    factors = [(f, label) for f, label in FACTORS if flips.factor.eq(f).any()]
    datasets, tasks, catalog = _ordered_datasets(flips.dataset.unique())
    fig, axes = plt.subplots(1, len(factors), sharey=True, sharex=True, squeeze=False,
                             figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.5 + 0.18 * len(datasets))))
    axes = axes[0]
    top = float(np.nanmax(flips.flip_rate)) if flips.flip_rate.notna().any() else 0.1
    for k, (ax, (factor, label)) in enumerate(zip(axes, factors)):
        frame = flips[flips.factor.eq(factor)]
        for i, dataset in enumerate(datasets):
            rows = frame[frame.dataset.eq(dataset)].dropna(subset=["flip_rate"])
            if rows.empty:
                ax.text(0.003, i, "not applicable", va="center", ha="left", fontsize=6.5, color=style.MISSING_COLOR,
                        style="italic")
                continue
            rows = rows.sort_values("provider")
            jitter = np.linspace(-0.24, 0.24, len(rows)) if len(rows) > 1 else np.zeros(1)
            ax.scatter(rows.flip_rate, i + jitter, s=8, c=[style.decision_color(p) for p in rows.provider],
                       alpha=0.8, linewidths=0, zorder=2)
            ax.plot([rows.flip_rate.median()] * 2, [i - 0.38, i + 0.38], color=style.MEDIAN_COLOR, lw=1.6, zorder=3)
        n = frame.dropna(subset=["flip_rate"]).dataset.nunique()
        ax.set_title(f"{'abc'[k]}  {label}, N = {n}", fontsize=8)
        ax.set_xlim(0, min(1.0, top * 1.05))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Inputs whose top answer flips", fontsize=7.5)
        ax.tick_params(axis="x", labelsize=7)
        layout.light_grid(ax)
        layout.task_rules(ax, tasks)
    layout.dataset_axis(axes[0], [catalog[d] for d in datasets], tasks, fontsize=7.5)
    for ax in axes[1:]:
        ax.tick_params(axis="y", length=0)
    providers = sorted(flips.provider.unique())
    extra = [Line2D([], [], color=style.MEDIAN_COLOR, lw=1.6, label="Median over models")]
    fig.legend(handles=style.family_handles(providers) + extra, loc="outside lower center", ncol=4, frameon=False,
               fontsize=7, columnspacing=1.0, handletextpad=0.3)
    models = flips.provider.nunique()
    yield fig, "sensitivity_by_dataset", (
        f"Share of sampled {MODE_NAMES[mode].lower()} whose most probable answer (regression: modal level of nine) "
        f"changes under one presentation factor, per dataset (rows, grouped by task; name colour = task). Each dot "
        f"is one of {models} decision models (colour = architecture family), the dark bar the median over models. "
        "Wording averages the three rewordings; field order reverses the text fields of joint requests with at least "
        "two non-empty fields; option order reverses the options of multiclass requests and realigns them by class "
        "identity. All panels share one axis."
        + (" Unchanged replays reproduced every probability, so no answer flipped without a change."
           if replay_max == 0 else "")
    )


def _margin(ax, rows, names):
    """Bayesian posterior bar (worse | equivalent | better) and Holm-adjusted p per model."""
    rows = rows.set_index("provider").reindex(names)
    colors = (style.WTL_COLORS["loss"], style.WTL_COLORS["tie"], style.WTL_COLORS["win"])
    for i, row in enumerate(rows.itertuples()):
        left = 0.0
        for value, color in zip((row.bayes_p_worse, row.bayes_p_equivalent, row.bayes_p_better), colors):
            if np.isfinite(value):
                ax.barh(i, value, left=left, height=0.55, color=color, linewidth=0)
                left += value
        if np.isfinite(row.p_holm):
            ax.text(1.05, i, f"{row.p_holm:.3f}" if row.p_holm >= 0.001 else "<.001", va="center", ha="left",
                    fontsize=6.5, color=style.TEXT_COLOR)
    ax.set_xlim(0, 1.7)
    ax.set_xticks([0, 1], ["0", "1"], fontsize=6.5)
    ax.set_title("Posterior\nHolm p", loc="left", fontsize=6.5)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="y", length=0)


def averaging_skill_forest(summary, by_dataset, *, order=None, tests=None):
    """A2: proper-score skill of the averaged over the standard presentation, per model and factor.

    ``summary`` is `group_a.averaging_skill_summary`, ``by_dataset`` the per-dataset skills. The
    margin (Bayesian posterior bar and Holm-adjusted p) is drawn only when ``tests`` is given, i.e.
    after the owner approves the statistical framework (columns provider, factor, p_holm,
    bayes_p_worse, bayes_p_equivalent, bayes_p_better).
    """
    if summary.empty:
        return
    names = list(order) if order else _models(summary.provider)
    names = [n for n in names if n in set(summary.provider)]
    counts = _datasets_per_factor(summary)
    factors = [(f, label) for f, label in FACTORS if counts[f]]
    ratios = []
    for _ in factors:
        ratios += [1, 0.42] if tests is not None else [1]
    fig, axes = plt.subplots(1, len(ratios), sharey=True, squeeze=False,
                             figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.45 + 0.19 * len(names))),
                             gridspec_kw={"width_ratios": ratios})
    axes = list(axes[0])
    panels = axes[::2] if tests is not None else axes
    y = np.arange(len(names))
    for k, (ax, (factor, label)) in enumerate(zip(panels, factors)):
        rows = summary[summary.factor.eq(factor)].set_index("provider").reindex(names)
        dots = by_dataset[by_dataset.factor.eq(factor)]
        for i, name in enumerate(names):
            v = dots.loc[dots.provider.eq(name), "skill"].dropna().to_numpy(float)
            if len(v):
                ax.scatter(v, i + np.linspace(-0.25, 0.25, len(v)) if len(v) > 1 else [i], s=5,
                           color=style.decision_color(name), alpha=0.55, linewidths=0, zorder=1)
        ax.hlines(y, rows.ci_low, rows.ci_high, color=style.MEDIAN_COLOR, lw=1.1, zorder=3)
        ax.scatter(rows["mean"], y, s=16, marker="D", color=style.MEDIAN_COLOR, linewidths=0, zorder=4)
        ax.scatter(rows["median"], y, s=16, marker="|", color=style.WINDOW_COLOR, linewidths=1.2, zorder=4)
        ax.axvline(0, color=style.MEDIAN_COLOR, lw=0.8, zorder=2)
        values = np.concatenate([dots.skill.dropna().to_numpy(float), rows[["ci_low", "ci_high"]].to_numpy(float).ravel()])
        values = values[np.isfinite(values)]
        if len(values):
            bound = max(np.abs(values).max(), 1e-3) * 1.08
            ax.set_xlim(-bound, bound)
        ax.set_title(f"{'abc'[k]}  {label}, N = {counts[factor]}", fontsize=7.5)
        ax.set_xlabel("Skill of averaging\n(> 0: averaged scored better)", fontsize=7.5)
        ax.tick_params(axis="x", labelsize=7)
        layout.light_grid(ax)
        if tests is not None:
            _margin(axes[2 * k + 1], tests[tests.factor.eq(factor)], names)
    _model_axis(axes[0], names)
    for ax in axes[1:]:
        ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], ls="none", marker="o", ms=3, color=DOT_COLOR, label="One dataset (model's colour)"),
               Line2D([], [], ls="-", marker="D", ms=4, color=style.MEDIAN_COLOR, label="Mean, 95% CI"),
               Line2D([], [], ls="none", marker="|", ms=6, mew=1.2, color=style.WINDOW_COLOR, label="Median")]
    if tests is not None:
        handles += [Patch(color=style.WTL_COLORS[k], label=label) for k, label in
                    (("loss", "P(worse)"), ("tie", "P(equivalent)"), ("win", "P(better)"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=7.5,
               columnspacing=1.0, handletextpad=0.4)
    margin = (" Right of each panel: Bayesian signed-rank posterior probabilities that averaging is worse, "
              "practically equivalent (ROPE ±0.01) or better than the standard presentation, and the Holm-adjusted "
              "two-sided Wilcoxon p over all declared contrasts." if tests is not None else "")
    yield fig, "averaging_skill", (
        "Stand-alone quality of each decision model's averaged presentation relative to the standard (production) "
        "presentation on the sampled joint requests: proper-score skill 1 − S_averaged / S_standard per dataset, "
        "where S is log loss for the nine classification datasets and the ranked probability score over the nine "
        "ordered levels for the nine regression datasets (observed level: nine equal-frequency target bins); "
        "positive = averaging scored better. Averaged presentation: the mean of the four wordings, of original and "
        "reversed field order, or of original and reversed option order (realigned by class identity). Dots: "
        "datasets, in the model's architecture-family colour; diamond: equal-dataset mean with 95% percentile interval over 2,000 dataset bootstrap resamples; "
        "bar: median. Labels are used only for scoring. N = datasets with the factor." + margin
    )


WORDING_SERIES = (("single_tv", "Single wordings", "#B35806", "s"),
                  ("averaged_tv", "Averages of two wordings", "#2166AC", "D"))
MODES = (("per_column", "a  Per-column requests"), ("joint", "b  Joint requests"))


def wording_averaging_figure(summary, *, order=None):
    """Per model: single-wording distance and the distance between averages of two wordings."""
    if summary.empty:
        return
    names = list(order) if order else list(
        summary[summary["mode"].eq("joint")].sort_values("single_tv", ascending=False).provider)
    names = [n for n in names if n in set(summary.provider)]
    names += [n for n in _models(summary.provider) if n not in names]
    fig, axes = plt.subplots(1, 2, sharey=True, sharex=True,
                             figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.3 + 0.2 * len(names))))
    for ax, (mode, title) in zip(axes, MODES):
        frame = summary[summary["mode"].eq(mode)].set_index("provider").reindex(names)
        for i, row in enumerate(frame.itertuples()):
            if np.isfinite([row.single_tv, row.averaged_tv]).all():
                ax.annotate("", xy=(row.averaged_tv, i), xytext=(row.single_tv, i),
                            arrowprops={"arrowstyle": "-|>", "color": style.MISSING_COLOR, "lw": 0.9,
                                        "shrinkA": 2.5, "shrinkB": 2.5, "mutation_scale": 6}, zorder=2)
        for column, _, color, marker in WORDING_SERIES:
            ax.scatter(frame[column], np.arange(len(names)), s=15, color=color, marker=marker, zorder=3,
                       linewidths=0)
        ax.set_title(title, fontsize=8.5)
        layout.light_grid(ax)
        ax.set_xlabel("Mean total variation distance between wordings", fontsize=7.5)
        ax.tick_params(axis="x", labelsize=7)
    values = summary[["single_tv", "averaged_tv"]].to_numpy(float)
    axes[0].set_xlim(0, float(np.nanmax(values)) * 1.08 if np.isfinite(values).any() else 1)
    _model_axis(axes[0], names)
    axes[1].tick_params(axis="y", length=0)
    fig.legend(handles=[Line2D([], [], ls="none", marker=m, ms=4, color=c, label=label)
                        for _, label, c, m in WORDING_SERIES],
               loc="outside lower center", ncol=2, frameon=False, fontsize=7.5)
    replay = summary["replay_tv"].max() if "replay_tv" in summary else np.nan
    yield fig, "wording_averaging", (
        "Wording sensitivity of each decision model with and without averaging, from the responses collected for the "
        "stability tests (no additional model calls). Orange squares: mean total variation distance between single "
        "wordings across the pairs {original, paraphrase 1} and {paraphrase 2, paraphrase 3}; blue diamonds: "
        "distance between the averages of those two pairs; arrows point from single to averaged. Within-dataset "
        "means are combined with equal dataset weight; (a) per-column and (b) joint requests, on one axis. Rows are "
        "ordered by the joint single-wording distance (largest first); name colour = architecture family."
        + (" Unchanged replays had distance 0 throughout and are not drawn." if replay == 0 else "")
    )

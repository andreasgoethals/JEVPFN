"""Group A synthesis map: how stand-alone quality relates to confidence, typicality, robustness,
geometry and size across the decision models, plus confidence against calibration error.

One point per decision model, coloured by architecture family (`style.decision_color`; darker =
larger). Strands 2B, the model Group C trains, is ringed in `style.STRANDS_HIGHLIGHT`. Each
panel prints the Spearman rho over the models in it with a model-bootstrap 95% interval; the
16 models are a selected cohort, so this is descriptive. ``table`` is
`a_synthesis.model_measures` (or the older `group_a.model_map_table`, which lacks some panels).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.visualize import layout, style

#: (x candidates, y candidates, title, x label, log x). The first present column is used.
PANELS = (
    (("mean_top_probability",), ("quality_percentile", "classification_auc"),
     "a  Confidence", "Mean top probability (median)", False),
    (("consensus_agreement",), ("quality_percentile", "classification_auc"),
     "b  Typicality", "Same top answer as consensus (median)", False),
    (("wording_excess", "wording_excess_joint"), ("quality_percentile", "classification_auc"),
     "c  Wording sensitivity (A2)", "Excess TV over replay, wording (mean)", False),
    (("encoder_spearman",), ("quality_percentile", "classification_auc"),
     "d  Geometry (A3)", "Encoder distance ρ (mean)", False),
    (("parameters_billion",), ("quality_percentile", "classification_auc"),
     "e  Size", "Verified parameters (B, log scale)", True),
    (("mean_top_probability",), ("ece",),
     "f  Confidence vs calibration", "Mean top probability (median)", False),
)
Y_LABELS = {"quality_percentile": "Quality percentile (mean; higher = better)",
            "classification_auc": "ROC-AUC, classification (median)",
            "ece": "ECE, classification (median; lower = better)"}
N_BOOT = 2000


def _pick(table, candidates):
    return next((c for c in candidates if c in table and table[c].notna().sum() >= 3), None)


def _rho(x, y, *, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = float(pd.Series(x).rank().corr(pd.Series(y).rank()))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(N_BOOT):
        take = rng.integers(0, len(x), len(x))
        xs, ys = pd.Series(x[take]).rank(), pd.Series(y[take]).rank()
        if xs.nunique() > 1 and ys.nunique() > 1:
            draws.append(np.corrcoef(xs, ys)[0, 1])
    if len(x) < 5 or len(draws) < N_BOOT // 2:
        return rho, np.nan, np.nan
    low, high = np.quantile(draws, [0.025, 0.975])
    return rho, float(low), float(high)


def _labels(ax, rows, x, y):
    """Name Strands and the two models at the ends of the x axis; others are identified by colour."""
    named = set(rows.nsmallest(1, x).provider) | set(rows.nlargest(1, x).provider)
    named |= {"strands"} & set(rows.provider)
    xs = rows[x].to_numpy(float)
    middle = np.nanmedian(xs)
    for row in rows[rows.provider.isin(named)].itertuples():
        xv, yv = getattr(row, x), getattr(row, y)
        right = xv <= middle
        strands = row.provider == "strands"
        ax.annotate(style.DECISION_SHORT.get(row.provider, row.provider), (xv, yv),
                    xytext=(5 if right else -5, 4 if yv < np.nanmedian(rows[y]) else -8), textcoords="offset points",
                    ha="left" if right else "right", fontsize=7,
                    color=style.STRANDS_HIGHLIGHT if strands else style.ARCHITECTURE_COLORS.get(
                        style.DECISION_FAMILY.get(row.provider, "not_stated"), style.TEXT_COLOR),
                    fontweight="bold" if strands else "normal")


def decision_model_map(table):
    """Up to six panels; each yields only when its two columns have at least three models."""
    if table.empty:
        return
    usable = []
    for xs, ys, title, xlabel, log in PANELS:
        x, y = _pick(table, xs), _pick(table, ys)
        if x and y and table[[x, y]].notna().all(axis=1).sum() >= 3:
            usable.append((x, y, title, xlabel, log))
    if not usable:
        return
    cols = 3 if len(usable) > 2 else len(usable)
    nrows = int(np.ceil(len(usable) / cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 0.55 + 2.0 * nrows)),
                             squeeze=False)
    quality_axes = []
    for ax, (x, y, title, xlabel, log) in zip(axes.flat, usable):
        rows = table.dropna(subset=[x, y])
        for row in rows.itertuples():
            strands = row.provider == "strands"
            ax.scatter(getattr(row, x), getattr(row, y), s=26, color=style.decision_color(row.provider),
                       edgecolor="white", linewidth=0.5, zorder=3)
            if strands:
                ax.scatter(getattr(row, x), getattr(row, y), s=70, facecolor="none",
                           edgecolor=style.STRANDS_HIGHLIGHT, linewidth=1.3, zorder=4)
        if log:
            ax.set_xscale("log")
            ax.set_xticks([3, 10, 30], ["3", "10", "30"])
            ax.minorticks_off()
        rho, low, high = _rho(rows[x], rows[y])
        interval = f" [{low:.2f}, {high:.2f}]" if np.isfinite(low) else ""
        ax.text(0.0, 1.015, f"ρ = {rho:.2f}{interval}, {len(rows)} models", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=7, color=style.MEDIAN_COLOR)
        ax.set_title(title, fontsize=8, pad=12)
        ax.set_xlabel(xlabel, fontsize=7.5)
        ax.tick_params(labelsize=7)
        if x.startswith("wording"):
            ax.axvline(0, color=style.MEDIAN_COLOR, lw=0.6)
        layout.light_grid(ax, axis="both")
        ax.margins(x=0.12, y=0.14)
        if y != "ece":
            quality_axes.append(ax)
        _labels(ax, rows, x, y)
    for ax in axes.flat[len(usable):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        if ax.get_visible():
            ax.set_ylabel(Y_LABELS.get(usable[list(axes.flat).index(ax)][1], ""), fontsize=7.5)
    if quality_axes:
        low = min(a.get_ylim()[0] for a in quality_axes)
        high = max(a.get_ylim()[1] for a in quality_axes)
        for a in quality_axes:
            a.set_ylim(low, high)
            if a not in axes[:, 0]:
                a.tick_params(labelleft=True)
    families = style.family_handles(list(table.provider), marker="o", size=5)
    families.append(plt.Line2D([], [], ls="none", marker="o", ms=7, mfc="none", mec=style.STRANDS_HIGHLIGHT,
                               mew=1.3, label="Strands 2B (Group C)"))
    fig.legend(handles=families, loc="outside lower center", ncol=3, fontsize=7, columnspacing=1.0,
               handletextpad=0.3)
    y_main = usable[0][1]
    quality = ("the mean within-dataset quality percentile over the 18 datasets (1 = best model on a dataset; "
               "ROC-AUC for classification, expected-level Spearman ρ for regression)" if y_main == "quality_percentile"
               else "the median stand-alone ROC-AUC over the classification datasets")
    yield fig, "decision_model_map", (
        f"One point per decision model ({len(table)} models), colour = architecture family (darker = larger "
        f"model), ring = Strands 2B; panels a–e plot {quality} against: (a) the median over datasets of the mean "
        "top probability on joint requests (A1); (b) the median share of distinct joint-request inputs whose top "
        "answer equals the leave-one-out consensus (A1); (c) the equal-dataset mean excess total variation (TV) of "
        "the three rewordings over unchanged replays on joint requests (A2; Strands not measured); (d) the "
        "equal-dataset mean Spearman correlation between the model's and the frozen encoders' pairwise distances "
        "(A3, averaged over three encoders); (e) the verified parameter count (models without a verified count "
        "omitted). (f) Mean top probability against the median top-label expected calibration error (ECE, ten "
        "bins) over the nine classification datasets. Each panel prints Spearman ρ over its models with a "
        "model-bootstrap 95% interval (2,000 resamples); named points are Strands and the models at the ends of "
        "the horizontal axis."
    )

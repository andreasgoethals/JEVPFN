"""A3 figures: do texts close in frozen-encoder space get similar decisions?

Rows are decision models, one marker per frozen encoder (colour and shape), equal-dataset means
with dataset-bootstrap intervals. A small lower panel gives the encoder-encoder agreement on the
same field samples as a reference scale; it is not a second prediction study.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.evaluation import group_a
from src.visualize import layout, style
from src.visualize.decision_diagnostics import _models, short

ENCODER_LABELS = {"e5_small_v2": "E5-small", "e5_large_v2": "E5-large", "qwen3_embedding_0_6b": "Qwen3-Emb-0.6B"}
ENCODER_MARKERS = {"e5_small_v2": "o", "e5_large_v2": "s", "qwen3_embedding_0_6b": "^"}
METRICS = ("spearman", "neighbour_overlap")


def geometry_figures(comparisons, references, *, order=None, n_boot=group_a.N_BOOT):
    """Global and local similarity on aligned model rows and shared encoder references."""
    if comparisons.empty:
        return
    summaries = [group_a.geometry_summary(comparisons, metric, n_boot=n_boot) for metric in METRICS]
    names = [n for n in (list(order) if order else _models(comparisons.provider))
             if n in set(comparisons.provider)]
    encoders = [e for e in ENCODER_LABELS if e in set(comparisons.encoder)]
    encoders += sorted(set(comparisons.encoder) - set(encoders))
    refs = [group_a.encoder_reference_summary(references, metric) for metric in METRICS]
    fig, axes = plt.subplots(2, 2, sharex="col", sharey="row",
                             figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.9 + 0.19 * len(names))),
                             gridspec_kw={"height_ratios": [len(names), max(len(refs[0]), 1) + 0.6]})
    offsets = np.linspace(-0.24, 0.24, len(encoders)) if len(encoders) > 1 else [0.0]
    for col, (table, pairs) in enumerate(zip(summaries, refs, strict=True)):
        ax, ref = axes[:, col]
        nulls = table.reference.dropna()
        if not nulls.empty:
            ax.axvspan(nulls.min(), nulls.max(), color=style.GRID_COLOR, zorder=0)
            ax.axvline(nulls.median(), color=style.MISSING_COLOR, lw=0.9, zorder=1)
        for encoder, offset in zip(encoders, offsets, strict=True):
            rows = table.loc[table.encoder.eq(encoder)].set_index("provider").reindex(names)
            y = np.arange(len(names)) + offset
            color = style.EMBEDDING_COLORS.get(encoder, style.PREDICTOR_INK)
            ax.hlines(y, rows.ci_low, rows.ci_high, color=color, lw=0.8, zorder=2)
            ax.scatter(rows["mean"], y, s=12, marker=ENCODER_MARKERS.get(encoder, "D"),
                       color=color, linewidths=0, zorder=3)
        if not pairs.empty:
            ref.scatter(pairs["mean"], range(len(pairs)), s=16, marker="D", color=style.PREDICTOR_INK)
        for axis in (ax, ref):
            axis.tick_params(axis="y", length=0)
            layout.light_grid(axis)
    axes[0, 0].set_yticks(range(len(names)), [short(n) for n in names], fontsize=7.5)
    axes[0, 0].set_ylim(len(names) - 0.5, -0.5)
    for tick, name in zip(axes[0, 0].get_yticklabels(), names, strict=True):
        tick.set_color(style.DECISION_COLORS.get(name, style.TEXT_COLOR))
    pairs = refs[0]
    labels = [f"{ENCODER_LABELS.get(r.left_encoder, r.left_encoder)} × "
              f"{ENCODER_LABELS.get(r.right_encoder, r.right_encoder)}" for r in pairs.itertuples()]
    axes[1, 0].set_yticks(range(len(labels)), labels, fontsize=6.8)
    if labels:
        axes[1, 0].set_ylim(len(labels) - 0.45, -0.55)
    axes[0, 0].set_title("a  Global distance ranking", loc="left", fontsize=8)
    axes[0, 1].set_title("b  Local neighbourhood", loc="left", fontsize=8)
    axes[1, 0].set_title("Encoder pairs", loc="left", fontsize=7.5)
    axes[1, 0].set_xlabel("Spearman correlation", fontsize=8)
    axes[1, 1].set_xlabel("Neighbour overlap (fraction)", fontsize=8)
    handles = [Line2D([], [], ls="none", marker=ENCODER_MARKERS.get(e, "D"), ms=4,
                      color=style.EMBEDDING_COLORS.get(e, style.PREDICTOR_INK),
                      label=ENCODER_LABELS.get(e, e)) for e in encoders]
    handles.append(Patch(color=style.GRID_COLOR, label="Null reference"))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=7)
    yield fig, "global_and_local_geometry", (
        "Within each text field, up to 500 distinct nonempty texts give all pairs of raw encoder "
        "cosine distances and decision-probability total variation distances. Panel a compares the "
        "ranks of the two distances. Panel b gives the tie-aware fraction of shared nearest neighbours "
        "(at most ten, or half the other texts rounded down). Markers average defined fields within "
        f"each dataset and weight datasets equally. Horizontal lines give 95% percentile intervals "
        f"over {n_boot:,} bootstrap resamples of datasets. The grey lines and bands give the median "
        "and range of reference means across model–encoder combinations: permuted text identities "
        "for ranks and chance overlap for neighbourhoods. Diamonds below show agreement between "
        "the frozen encoders themselves."
    )

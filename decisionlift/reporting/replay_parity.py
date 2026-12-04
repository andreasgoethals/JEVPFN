"""A0 figure: can each decision model reproduce its archived original probabilities?

One row per model: the largest absolute probability difference between the saved extraction
and a fresh singleton replay of the same original requests, and, for the models diagnosed
further, the difference after restoring the archived extraction batch and between two identical
singleton calls; a vertical line marks the registered numerical tolerance.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from decisionlift.reporting import layout, style
from decisionlift.reporting.decision_diagnostics import model_ticks

SERIES = (("singleton_gap_pp", "Fresh singleton replay", "o", "#3D4248", True),
          ("batch_gap_pp", "Archived batch restored", "D", "#2166AC", False),
          ("repeat_gap_pp", "Two identical singleton calls", "x", "#B35806", True))


def replay_parity_figure(gaps, tolerance_pp: float):
    """``gaps`` is `group_a.a0_replay_gaps`; ``tolerance_pp`` the registered tolerance in pp."""
    if gaps.empty:
        return
    gaps = gaps.sort_values(["singleton_gap_pp", "provider"], ascending=[False, True]).reset_index(drop=True)
    names = gaps.provider.tolist()
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.25 + 0.2 * len(names))))
    y = np.arange(len(names))
    offsets = {"singleton_gap_pp": -0.2, "batch_gap_pp": 0.0, "repeat_gap_pp": 0.2}
    for column, label, marker, color, filled in SERIES:
        values = gaps[column].to_numpy(float)
        shown = np.isfinite(values)
        paint = {"color": color} if marker == "x" else {"facecolors": color if filled else "white",
                                                        "edgecolors": color}
        ax.scatter(values[shown], y[shown] + offsets[column], s=20, marker=marker, linewidths=1.0, zorder=3,
                   label=label, **paint)
    ax.axvline(tolerance_pp, color=style.A_TOLERANCE_COLOR, lw=0.9, ls="--", zorder=1)
    top = float(np.nanmax(gaps[[c for c, *_ in SERIES]].to_numpy(float)))
    ax.set_xlim(-0.03 * max(top, tolerance_pp), max(top, tolerance_pp) * 1.32)
    ax.text(tolerance_pp, -0.75, f" tolerance {tolerance_pp:g} pp", color=style.A_TOLERANCE_COLOR, fontsize=7,
            va="bottom", ha="left")
    right = ax.get_xlim()[1]
    for i, row in gaps.iterrows():
        text = f"{int(row.exact)}/{int(row.requests)} exact"
        if np.isfinite(row.batch_exact):
            text += f" · batch {int(row.batch_exact)}/{int(row.requests)}"
        ax.text(right, i, text, ha="right", va="center", fontsize=7, color=style.QUANTITY_COLOR)
    model_ticks(ax, names)
    ax.set_ylim(len(names) - 0.5, -1.0)
    ax.set_xlabel("Largest absolute probability difference from the saved extraction (percentage points)")
    layout.light_grid(ax)
    handles = [Line2D([], [], ls="none", marker=m, ms=5, mfc=c if f else "white", mec=c, color=c, label=label)
               for _, label, m, c, f in SERIES]
    handles.append(Line2D([], [], color=style.A_TOLERANCE_COLOR, ls="--", lw=0.9, label="Registered tolerance"))
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=7.5)
    datasets = int(gaps.datasets.max())
    yield fig, "replay_parity", (
        f"Reproduction of archived original probabilities for {len(names)} decision models: {int(gaps.requests.max())} "
        f"sampled original requests per model across {datasets} pilot datasets. Circles: the largest absolute "
        "difference, over every answer probability and request, between the saved extraction and a fresh singleton "
        "replay. Open diamonds (models diagnosed further only): the same after restoring each request's archived "
        "extraction batch. Crosses: two identical singleton calls of the same requests. Dashed line: the registered "
        "batch-probability tolerance. The right margin counts requests reproduced exactly (singleton; batch "
        "restored). Rows are ordered by the singleton difference; name colour = architecture family."
    )

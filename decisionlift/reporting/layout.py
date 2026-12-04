"""One dataset axis grammar for every figure: same order, task colours and group rules.

Rows follow the catalog's task grouping (binary, multiclass, regression), so a dataset sits
at the same height in every figure and readers can compare panels without re-reading labels.
"""

from __future__ import annotations

import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from decisionlift.reporting import style

TASK_ORDER = ("binary_classification", "multiclass_classification", "regression")
TASK_LABELS = {
    "binary_classification": "Binary",
    "multiclass_classification": "Multiclass",
    "regression": "Regression",
}


def ordered(table, task="task_type"):
    """Stable task grouping that keeps catalog order within each task."""
    rank = {name: i for i, name in enumerate(TASK_ORDER)}
    return table.assign(_rank=table[task].map(rank)).sort_values("_rank", kind="stable").drop(
        columns="_rank"
    )


def dataset_axis(ax, labels, tasks, *, removed=(), fontsize=None, separators=True):
    """Label rows top-down, colour them by task and rule between task groups."""
    ax.set_yticks(range(len(labels)), labels, fontsize=fontsize)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    removed = set(removed)
    for tick, task, label in zip(ax.get_yticklabels(), tasks, labels):
        tick.set_color(style.TASK_COLORS[task])
        if label in removed:
            tick.set_color(style.REMOVED_COLOR)
            tick.set_fontstyle("italic")
    if separators:
        task_rules(ax, tasks)
    ax.tick_params(axis="y", length=0)


def task_rules(ax, tasks):
    tasks = list(tasks)
    for position in range(1, len(tasks)):
        if tasks[position] != tasks[position - 1]:
            ax.axhline(position - 0.5, color=style.GRID_COLOR, linewidth=0.8, zorder=0)


def task_handles(*, marker=False):
    """Legend entries for the task colours used on dataset labels and markers."""
    if marker:
        return [
            Line2D([], [], linestyle="none", marker="o", markersize=4,
                   color=style.TASK_COLORS[t], label=TASK_LABELS[t])
            for t in TASK_ORDER
        ]
    return [Patch(color=style.TASK_COLORS[t], label=TASK_LABELS[t]) for t in TASK_ORDER]


def light_grid(ax, axis="x"):
    ax.grid(axis=axis, color=style.GRID_COLOR, linewidth=0.6)
    ax.set_axisbelow(True)


def legend_rows(*rows, ncols=None):
    """Handles for one figure legend whose rows are the given handle lists.

    Matplotlib fills legends column by column; this pads every row to ``ncols`` with blank
    entries and interleaves them, so each list appears on its own legend row (pass the result
    with ``ncols``). Returns ``(handles, ncols)``.
    """
    from matplotlib.patches import Patch

    ncols = ncols or max(len(row) for row in rows)
    blank = Patch(color="none", label="")
    padded = []
    for row in rows:
        for start in range(0, len(row), ncols):
            chunk = list(row[start:start + ncols])
            padded.append(chunk + [blank] * (ncols - len(chunk)))
    return [padded[r][c] for c in range(ncols) for r in range(len(padded))], ncols


def model_order(providers, properties: pd.DataFrame | None = None) -> list[str]:
    """Group A row order: architecture family (style order), then size (largest first), then roster.

    ``properties`` is `model_properties.profile_table()`; a family no local source states is
    grouped last as ``not stated``.
    """
    providers = list(dict.fromkeys(providers))
    roster = {p: i for i, p in enumerate(style.DECISION_SHORT)}
    families = {f: i for i, f in enumerate(style.ARCHITECTURE_MARKERS)}
    props = (properties.set_index("provider") if properties is not None and not properties.empty
             else pd.DataFrame())

    def key(provider):
        family = props.architecture_family.get(provider) if "architecture_family" in props else None
        size = props.parameters_billion.get(provider) if "parameters_billion" in props else None
        size = float(size) if size is not None and pd.notna(size) else -1.0
        return (families.get(family, len(families)), -size, roster.get(provider, len(roster)), provider)

    return sorted(providers, key=key)

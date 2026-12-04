"""Measured dataset overview and text diagnostics; no model inference."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from decisionlift.reporting import layout, style


def dataset_overview(audit):
    """Counts follow exact request equality within each named text column."""
    table = audit.summary.copy()
    from decisionlift.core.utils.config import load_config

    removed = set(load_config("feature_creation")["dataset_selection"]["exclude"])
    table["experiment_status"] = np.where(table.dataset_id.isin(removed), "REMOVED", "Included")
    n = table.per_column_nonempty_inputs.replace(0, np.nan)
    table["text_cells"] = table.rows * table.text_columns
    table["nonempty_text_cells"] = table.per_column_nonempty_inputs
    table["empty_text_cells"] = table.text_cells - table.nonempty_text_cells
    table["distinct_text_cells"] = table.per_column_unique_inputs
    table["distinct_text_pct"] = (100 * table.distinct_text_cells / n).fillna(0)
    table["mean_characters_per_nonempty_text"] = table.total_text_characters / n
    table["mean_tokens_per_nonempty_text"] = table.total_cell_text_tokens / n
    table["joint_empty_rows"] = table.rows - table.joint_nonempty_inputs
    table["combined_avoided_requests"] = (
        table.combined_nonempty_inputs - table.combined_unique_inputs
    )
    return table[
        [
            "dataset",
            "experiment_status",
            "task_type",
            "n_classes",
            "rows",
            "text_columns",
            "non_text_columns",
            "text_cells",
            "per_column_missing_or_empty_pct",
            "distinct_text_cells",
            "distinct_text_pct",
            "mean_tokens_per_nonempty_text",
            "joint_missing_or_empty_pct",
            "joint_unique_inputs",
            "joint_reuse_savings_pct",
            "combined_tokens_median",
            "combined_tokens_p95",
            "combined_tokens_max",
            "combined_unique_inputs",
            "combined_avoided_requests",
            "combined_reuse_savings_pct",
        ]
    ]


OVERVIEW_LABELS = {
    "dataset": "Dataset",
    "experiment_status": "Experiment status",
    "task_type": "Task",
    "n_classes": "Classes",
    "rows": "Rows",
    "text_columns": "Text columns",
    "non_text_columns": "Non-text columns",
    "text_cells": "All text cells",
    "nonempty_text_cells": "Nonempty text cells",
    "empty_text_cells": "Empty text cells",
    "per_column_missing_or_empty_pct": "Empty text cells (%)",
    "distinct_text_cells": "Distinct texts (within columns)",
    "distinct_text_pct": "Distinct / nonempty texts (%)",
    "per_column_repeated_inputs": "Per-column requests avoided",
    "per_column_reuse_savings_pct": "Per-column avoided (%)",
    "mean_characters_per_nonempty_text": "Mean characters / nonempty text",
    "mean_tokens_per_nonempty_text": "Mean tokens / nonempty text",
    "joint_nonempty_inputs": "Rows with text",
    "joint_empty_rows": "Rows without text",
    "joint_missing_or_empty_pct": "Rows without text (%)",
    "joint_unique_inputs": "Distinct joint texts",
    "joint_repeated_inputs": "Joint requests avoided",
    "joint_reuse_savings_pct": "Joint avoided (%)",
    "combined_tokens_median": "Joint tokens median",
    "combined_tokens_p95": "Joint tokens p95",
    "combined_tokens_max": "Joint tokens maximum",
    "combined_nonempty_inputs": "Nonempty slots (both modes)",
    "combined_unique_inputs": "Unique requests (both modes)",
    "combined_avoided_requests": "Requests avoided (both modes)",
    "combined_reuse_savings_pct": "Avoided (both modes, %)",
}


def audit_tables(audit):
    """The full column and target audit as long tables (one row per item) instead of indented
    per-dataset JSON: the same values in a fraction of the printed report. Task metadata are
    one compact JSON line per dataset (a string, so long class lists do not pad other rows)."""
    import json

    import pandas as pd

    names = dict(zip(audit.summary.dataset_id, audit.summary.dataset))
    metadata = "\n".join(json.dumps(audit.details[d]["task_metadata"], ensure_ascii=False, default=str)
                         for d in audit.summary.dataset_id)
    classes, regression, issues = [], [], []
    for d in audit.summary.dataset_id:
        target = audit.details[d]["target_audit_only"]
        for item in target.get("distribution", []):
            classes.append({"dataset": names[d], "kind": target.get("kind"), **item})
        if "statistics" in target:
            regression.append({"dataset": names[d], **target["statistics"]})
        other = {k: v for k, v in target.items() if k not in ("kind", "distribution", "statistics")}
        if other:
            issues.append({"dataset": names[d], "issue": "other target audit fields",
                           "detail": json.dumps(other, ensure_ascii=False, default=str)})
        for issue in audit.details[d]["issues"]:
            issues.append({"dataset": names[d], "issue": "audit issue",
                           "detail": json.dumps(issue, ensure_ascii=False, default=str)})
    return {
        "Task metadata (documented semantics only; one JSON line per dataset)": metadata,
        "Every feature: kind, missingness and cardinality": audit.columns,
        "Numeric feature statistics": audit.numeric.fillna("missing"),
        "Categorical feature statistics": audit.categorical.drop(columns="top_values", errors="ignore"),
        "Classification target distributions (audit only; never in a request)": pd.DataFrame(classes),
        "Regression target statistics (audit only; never in a request)": pd.DataFrame(regression),
        "Audit issues and other target fields": pd.DataFrame(issues, columns=["dataset", "issue", "detail"]),
    }


def _removed():
    from decisionlift.core.utils.config import load_config

    return set(load_config("feature_creation")["dataset_selection"]["exclude"])


def text_field_profile(entries=None):
    """B6's label-free dataset covariates and the same quantities per text column.

    Loads every catalog dataset once (default: all 20 core datasets, including the two
    exclusions) and applies `moderators.dataset_covariates` and the fixed text-field taxonomy
    of `field_types.classify_text_column`, so this description uses exactly B6's moderator
    definitions. Targets are never read. Returns ``(datasets, columns)``.
    """
    import pandas as pd

    from decisionlift.core.registry import load_catalog, load_dataset
    from decisionlift.core.utils.serialization import text_value
    from decisionlift.datasets.support.field_types import classify_text_column
    from decisionlift.evaluations.common.moderators import dataset_covariates

    entries = entries or load_catalog()["datasets"]
    datasets, columns = [], []
    for entry in entries:
        dataset = load_dataset(entry, allow_download=False)
        name = entry.get("name", entry["id"])
        datasets.append({**dataset_covariates(dataset), "dataset_id": entry["id"], "dataset": name})
        for position, column in enumerate(dataset.metadata.text_columns):
            values = dataset.features[column].map(text_value)
            text = values[values.notna()].astype(str)
            kind = classify_text_column(dataset.features[column])
            columns.append({
                "dataset_id": entry["id"], "dataset": name, "task_type": dataset.metadata.task_type,
                "text_column": str(column), "position": position, "field_type": kind["field_type"],
                "cells": len(values), "nonempty": len(text),
                "median_text_chars": float(text.str.len().median()) if len(text) else np.nan,
                "missing_text_share": float(values.isna().mean()) if len(values) else np.nan,
                "repeated_text_share": float(text.duplicated(keep=False).mean()) if len(text) else np.nan,
            })
    return pd.DataFrame(datasets), pd.DataFrame(columns)


#: Field types from free text to codes; the legend and the stacked shares use this order.
FIELD_ORDER = ("long_text", "short_text", "categorical", "identifier_or_code", "numeric_text", "empty")


def _field_handles(present=None):
    from matplotlib.patches import Patch

    return [Patch(color=style.FIELD_TYPE_COLORS[k], label=style.FIELD_TYPE_LABELS[k])
            for k in FIELD_ORDER if present is None or k in present]


def _compact(value):
    if value >= 9500:
        return f"{value / 1000:.0f}k"
    return f"{value / 1000:.1f}k" if value >= 1000 else f"{value:.0f}"


def overview_figures(fields):
    """One page per dataset: size, columns, text-field mix, length, missing and repeated text.

    ``fields`` is the dataset table of `text_field_profile` (B6's moderator definitions).
    """
    from matplotlib.colors import to_rgb

    order = layout.ordered(fields).reset_index(drop=True)
    removed = order.dataset_id.isin(_removed()).to_numpy()
    tasks = order.task_type.to_numpy()
    ink = [style.REMOVED_COLOR if r else style.TASK_COLORS[t] for r, t in zip(removed, tasks)]
    light = [tuple(0.55 + 0.45 * np.array(to_rgb(c))) for c in ink]
    y = np.arange(len(order))
    fig, axes = plt.subplots(1, 6, figsize=(style.WIDTH_FULL, 4.35), sharey=True,
                             gridspec_kw={"width_ratios": [1.0, 0.95, 1.2, 1.0, 0.8, 0.95]})
    # a Rows (log): a lollipop from the axis, so the log scale never implies a bar length.
    ax = axes[0]
    ax.hlines(y, 1e3, order.n_rows, color=light, linewidth=1.6)
    ax.scatter(order.n_rows, y, s=14, color=ink, zorder=3, linewidths=0)
    ax.set_xscale("log")
    ax.set_xlim(1e3, 1e6)
    ax.set_xticks([1e3, 1e4, 1e5], ["1k", "10k", "100k"])
    for i, value in enumerate(order.n_rows):
        ax.text(value * 1.35, i, _compact(value), va="center", fontsize=6.5, color=style.MEDIAN_COLOR)
    ax.set_title("a  Rows", fontsize=8)
    # b Text and non-text columns.
    ax = axes[1]
    ax.barh(y, order.n_text_fields, height=0.66, color=ink, linewidth=0)
    ax.barh(y, order.n_non_text_fields, left=order.n_text_fields, height=0.66,
            color=style.NON_TEXT_COLUMN_COLOR, linewidth=0)
    for i, row in order.iterrows():
        total = row.n_text_fields + row.n_non_text_fields
        ax.text(total + 0.8, i, f"{row.n_text_fields:.0f}+{row.n_non_text_fields:.0f}", va="center",
                fontsize=6.5, color=style.MEDIAN_COLOR)
    ax.set_xlim(0, 60)
    ax.set_xticks([0, 20, 40])
    ax.set_title("b  Columns", fontsize=8)
    # c Text-field types (share of the dataset's text columns).
    ax = axes[2]
    left = np.zeros(len(order))
    for kind in FIELD_ORDER:
        share = 100 * order[f"share_{kind}"].fillna(0).to_numpy()
        drawn = share > 0  # Zero-width segments would only add empty artists to the record.
        colors = [style.MISSING_COLOR if r else style.FIELD_TYPE_COLORS[kind] for r in removed[drawn]]
        ax.barh(y[drawn], share[drawn], left=left[drawn], height=0.66, color=colors, linewidth=0.5,
                edgecolor=style.BACKGROUND_COLOR)
        left += share
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_title("c  Field types %", fontsize=8)
    # d Median nonempty text cell (characters, log).
    ax = axes[3]
    ax.hlines(y, 3, order.median_text_chars, color=light, linewidth=1.6)
    ax.scatter(order.median_text_chars, y, s=14, color=ink, zorder=3, linewidths=0)
    ax.set_xscale("log")
    ax.set_xlim(3, 1500)
    ax.set_xticks([10, 100], ["10", "100"])
    for i, value in enumerate(order.median_text_chars):
        ax.text(value * 1.3, i, f"{value:.0f}", va="center", fontsize=6.5, color=style.MEDIAN_COLOR)
    ax.set_title("d  Median chars", fontsize=8)
    # e, f Empty and repeated text cells (bars from zero, percent).
    for ax, column, title, limit in ((axes[4], "missing_text_share", "e  Empty %", 40),
                                     (axes[5], "repeated_text_share", "f  Repeated %", 100)):
        values = 100 * order[column].fillna(0)
        ax.barh(y, values, height=0.66, color=ink, linewidth=0)
        for i, value in enumerate(values):
            text = f"{value:.0f}" if value >= 0.5 else ("<1" if value > 0 else "0")
            ax.text(value + limit * 0.03, i, text, va="center", fontsize=6.5, color=style.MEDIAN_COLOR)
        ax.set_xlim(0, limit * 1.25)
        ax.set_xticks([0, limit // 2, limit])
        ax.set_title(title, fontsize=8)
    for ax in axes:
        layout.light_grid(ax)
        layout.task_rules(ax, tasks)
        ax.tick_params(axis="x", labelsize=6.5)
    labels = [f"{name} · K={k:.0f}" if k == k else name for name, k in zip(order.dataset, order.n_classes)]
    layout.dataset_axis(axes[0], labels, tasks, removed={labels[i] for i in np.flatnonzero(removed)},
                        fontsize=7, separators=False)
    present = {k for k in FIELD_ORDER if order.loc[~removed, f"share_{k}"].fillna(0).gt(0).any()}
    # Column-major fill: tasks on the first legend row, field types on the second.
    from matplotlib.patches import Patch

    tasks_row = layout.task_handles()
    types_row = _field_handles(present)
    blank = Patch(color="none", label="")
    tasks_row += [blank] * (len(types_row) - len(tasks_row))
    handles = [h for pair in zip(tasks_row, types_row) for h in pair]
    fig.legend(handles=handles, loc="outside lower center", ncols=len(types_row), fontsize=7,
               frameon=False, columnspacing=1.2)
    kept = order[~removed]
    yield fig, "dataset_overview", (
        f"The {len(order)} core MulTaBench text datasets: {len(kept)} in the benchmark "
        f"({(kept.task_type == 'binary_classification').sum()} binary, "
        f"{(kept.task_type == 'multiclass_classification').sum()} multiclass and "
        f"{(kept.task_type == 'regression').sum()} regression; K = number of classes) and the two "
        "exclusions (grey italic). Label and bar colour give the task. (a) Rows, log scale. "
        "(b) Official text columns (coloured) and non-text columns (grey), labelled text+other. "
        "(c) Share of the dataset's text columns of each label-free field type, from fixed thresholds "
        "on nonempty values: numeric if at least 90% parse as numbers; categorical if at most 50 "
        "distinct values or under 5% distinct; identifier/code if at least 90% contain no whitespace "
        "and the median length is at most 16 characters; short text if the median length is below 60 "
        "characters; otherwise long text. (d) Median length in characters over all nonempty text "
        "cells, log scale. (e) Percentage of text cells that are empty (null, nonfinite or whitespace "
        "only). (f) Percentage of nonempty text cells whose exact value occurs more than once in the "
        "same column. Panels (b) to (f) are the label-free dataset moderators of B6."
    )


def text_column_figures(columns):
    """Every official text column: length, emptiness and repetition, coloured by field type."""
    datasets = layout.ordered(columns[["dataset_id", "dataset", "task_type"]].drop_duplicates("dataset_id"))
    removed = _removed()
    positions = {d: i for i, d in enumerate(datasets.dataset_id)}
    panels = [
        ("median_text_chars", "Median characters per\nnonempty cell (log)", True, (0.7, 3e4)),
        ("missing_text_share", "Empty cells (%)", False, (-3, 103)),
        ("repeated_text_share", "Nonempty cells repeating\nanother cell (%)", False, (-3, 103)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(style.WIDTH_FULL, 4.4), sharey=True,
                             gridspec_kw={"width_ratios": [1.25, 1, 1]})
    for dataset_id, group in columns.groupby("dataset_id", sort=False):
        offsets = np.linspace(-0.3, 0.3, len(group)) if len(group) > 1 else np.zeros(1)
        y = positions[dataset_id] + offsets
        out = dataset_id in removed
        colors = [style.MISSING_COLOR if out else style.FIELD_TYPE_COLORS[k] for k in group.field_type]
        for ax, (column, _, _, _) in zip(axes, panels):
            values = group[column] * (1 if column == "median_text_chars" else 100)
            ax.scatter(values, y, s=13, color=colors, linewidths=0.3,
                       edgecolors=style.BACKGROUND_COLOR, zorder=3)
    for ax, (_, label, log, limits) in zip(axes, panels):
        ax.set_xlabel(label)
        if log:
            ax.set_xscale("log")
        ax.set_xlim(*limits)
        layout.light_grid(ax)
        layout.task_rules(ax, datasets.task_type)
    layout.dataset_axis(axes[0], list(datasets.dataset), datasets.task_type,
                        removed={d for i, d in zip(datasets.dataset_id, datasets.dataset) if i in removed},
                        fontsize=7, separators=False)
    kept = columns[~columns.dataset_id.isin(removed)]
    counts = kept.field_type.value_counts()
    fig.legend(handles=_field_handles(set(counts.index)), loc="outside lower center", ncols=5,
               fontsize=7, frameon=False)
    yield fig, "text_column_profile", (
        f"Each point is one of the {len(columns)} official text columns ({len(kept)} in the benchmark: "
        + ", ".join(f"{counts.get(k, 0)} {style.FIELD_TYPE_LABELS[k].lower()}" for k in FIELD_ORDER
                    if counts.get(k, 0))
        + "), coloured by its label-free field type (thresholds as in the dataset overview); points "
        "of one dataset are offset vertically in column order. Left: median length of the column's "
        "nonempty cells in characters (log scale). Middle: percentage of empty cells (null, "
        "nonfinite or whitespace only). Right: percentage of nonempty cells whose exact value occurs "
        "more than once in the column. Grey points mark the two excluded datasets."
    )


def reuse_figure(summary, long_datasets):
    """Per-row text volume, total volume and exact request reuse on one dataset axis."""
    order = layout.ordered(summary).merge(
        long_datasets.drop(columns=["dataset", "text_columns"]), on="dataset_id", how="left"
    )
    removed = _removed()
    is_removed = order.dataset_id.isin(removed).to_numpy()
    y = np.arange(len(order))
    fig, axes = plt.subplots(1, 3, figsize=(style.WIDTH_FULL, 4.5), sharey=True,
                             gridspec_kw={"width_ratios": [1.3, 1, 0.9]})
    from matplotlib.colors import to_rgb

    ink = np.array([style.REMOVED_COLOR if r else style.TASK_COLORS.get(t, style.MEDIAN_COLOR)
                    for r, t in zip(is_removed, order.task_type)])
    ax = axes[0]
    ax.hlines(y, order.joint_tokens_p01, order.joint_tokens_p99, color=ink, linewidth=0.8)
    for i, row in enumerate(order.itertuples()):
        fill = tuple(0.75 + 0.25 * np.array(to_rgb(ink[i])))
        ax.add_patch(plt.Rectangle((row.joint_tokens_p25, i - 0.28),
                                   row.joint_tokens_p75 - row.joint_tokens_p25, 0.56,
                                   facecolor=fill, edgecolor=ink[i], linewidth=0.8))
    ax.vlines(order.joint_tokens_median, y - 0.28, y + 0.28, color=ink, linewidth=1.4)
    ax.scatter(order.joint_tokens_max, y, marker="D", s=9,
               c=np.where(is_removed, style.REMOVED_COLOR, style.P95_COLOR), zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("Estimated tokens per row\n(box p25–p75, line p01–p99)")
    per_column = order.per_column_unique_inputs.to_numpy(dtype=float)
    joint_extra = (order.combined_unique_inputs - order.per_column_unique_inputs).to_numpy(dtype=float)
    axes[1].barh(y, per_column, height=0.62,
                 color=np.where(is_removed, style.REMOVED_COLOR, style.MODE_COLORS["per_column"]))
    axes[1].barh(y, joint_extra, left=per_column, height=0.62,
                 color=np.where(is_removed, style.MISSING_COLOR, style.MODE_COLORS["joint"]))
    totals = per_column + joint_extra
    for i, total in enumerate(totals):
        axes[1].text(total + totals.max() * 0.02, i, f"{total / 1000:.0f}k" if total >= 1000 else f"{total:.0f}",
                     va="center", fontsize=6.5, color=style.MEDIAN_COLOR)
    axes[1].set_xlim(0, totals.max() * 1.22)
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k"))
    axes[1].set_xlabel("Unique requests per decision\nmodel after exact reuse")
    ax = axes[2]
    # Two offsets keep both views visible when they have the same rate, e.g. a single text column.
    ax.plot([order.per_column_reuse_savings_pct, order.joint_reuse_savings_pct],
            [y - 0.13, y + 0.13], color=style.GRID_COLOR, linewidth=1.0, zorder=1)
    handles = []
    for mode, label, marker, offset in (("per_column", "Per-column", "o", -0.13),
                                         ("joint", "Joint", "^", 0.13)):
        ax.scatter(order[f"{mode}_reuse_savings_pct"], y + offset, s=14, marker=marker,
                   c=np.where(is_removed, style.REMOVED_COLOR, style.MODE_COLORS[mode]), zorder=3)
        handles.append(plt.Line2D([], [], linestyle="none", marker=marker, markersize=4,
                                  color=style.MODE_COLORS[mode], label=label))
    ax.set_xlim(-3, 103)
    ax.set_xlabel("Nonempty request slots\nserved by exact reuse (%)")
    handles.append(plt.Line2D([], [], linestyle="none", marker="D", markersize=3.5,
                              color=style.P95_COLOR, label="Longest row"))
    fig.legend(handles=handles, loc="outside upper center", ncols=3, fontsize=7, frameon=False)
    for axis in axes:
        layout.light_grid(axis)
        layout.task_rules(axis, order.task_type)
    layout.dataset_axis(axes[0], list(order.dataset), order.task_type,
                        removed=set(order.dataset[is_removed]), fontsize=7, separators=False)
    return fig, "text_volume_and_reuse", (
        "For each dataset, the left panel summarizes rows with at least one nonempty text column. "
        "Lengths are the total characters across those columns divided by four and rounded up. Boxes "
        "span the 25th to 75th percentiles, with a median line, whiskers at the 1st and 99th "
        "percentiles, and a diamond at the maximum; colour gives the task. The middle panel stacks the distinct per-column "
        "requests and the additional joint requests after reusing identical inputs across views, "
        "labelled with their total; every decision model answers this same set. "
        "The right panel measures repetition within each view separately. Its denominator is all "
        "nonempty per-column slots for circles and all nonempty joint slots for triangles, "
        "including rows with one available text column. Grey rows show the two excluded datasets."
    )

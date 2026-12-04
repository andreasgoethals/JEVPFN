"""Measured extraction compute per model and the fixed regression rubric."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from decisionlift.reporting import style

ENCODER_NAMES = {"e5_small_v2": "E5-small-v2", "e5_large_v2": "E5-large-v2",
                 "qwen3_embedding_0_6b": "Qwen3-Emb-0.6B"}


def _ink(model_id):
    return style.DECISION_COLORS.get(model_id, style.EMBEDDING_COLORS.get(model_id, style.TEXT_COLOR))


def _label_ink(model_id):
    family = style.DECISION_FAMILY.get(model_id)
    return style.ARCHITECTURE_COLORS[family] if family else _ink(model_id)


def extraction_figure(workload, rates, *, jev_charges=None, store=None):
    """Measured extraction cost per decision model and frozen encoder, with feature completeness.

    (a) Inference GPU-hours per 1,000 timed inputs: one light dot per dataset, a diamond for the
    pooled rate and an open circle for the whole-job Slurm ledger when available. (b) Total
    recorded inference GPU-hours, labelled with timed inputs as a share of the audited workload.
    (c) With ``store`` (`study_audit.feature_store_status`): complete and partial feature views.
    Decision models are ordered by pooled rate (cheapest first) and coloured by architecture family.
    """
    from matplotlib.patches import Patch

    from decisionlift.reporting import layout

    labels = {**style.DECISION_SHORT, **ENCODER_NAMES}
    data = workload.copy()
    data["_group"] = data.kind.map({"decision": 0, "hosted": 1, "encoder": 2}).fillna(1)
    data = data.sort_values(["_group", "inference_gpu_hours_per_1000"], kind="stable",
                            na_position="last").reset_index(drop=True)
    colors = [_ink(m) for m in data.model_id]
    y = np.arange(len(data))
    panels = 3 if store is not None else 2
    fig, axes = plt.subplots(1, panels, figsize=(style.WIDTH_FULL, 4.4), sharey=True,
                             gridspec_kw={"width_ratios": [1.35, 1, 0.75][:panels]})
    ax = axes[0]
    for i, row in data.iterrows():
        part = rates[rates.model_id.eq(row.model_id)]
        if not part.empty:
            jitter = np.linspace(-0.2, 0.2, len(part))
            ax.scatter(part.gpu_hours_per_1000, i + jitter, s=6, color=colors[i], alpha=0.35,
                       linewidths=0, zorder=2)
    measured = data.inference_gpu_hours_per_1000.notna()
    ax.scatter(data.inference_gpu_hours_per_1000[measured], y[measured], marker="D", s=20,
               color=np.array(colors, dtype=object)[measured], edgecolors=style.MEDIAN_COLOR,
               linewidths=0.5, zorder=3)
    ledger = data.ledger_gpu_hours_per_1000.notna()
    if ledger.any():
        ax.scatter(data.ledger_gpu_hours_per_1000[ledger], y[ledger], s=26, facecolors="none",
                   edgecolors=style.MEDIAN_COLOR, linewidths=0.8, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("GPU-hours per 1,000 inputs (log)")
    ax.set_title("a  Cost per input", fontsize=8)
    has_hours = data.inference_gpu_hours.notna()
    axes[1].barh(y[has_hours], data.inference_gpu_hours[has_hours], height=0.62,
                 color=np.array(colors, dtype=object)[has_hours], linewidth=0)
    top = float(data.inference_gpu_hours[has_hours].max()) if has_hours.any() else 1.0
    axes[1].set_xlim(0, max(top * 1.35, 1e-9))
    axes[1].set_xlabel("Recorded inference GPU-hours")
    axes[1].set_title("b  Total inference", fontsize=8)
    for i, row in data.iterrows():
        if row.kind == "hosted":
            note = "hosted API" + (f" · \\${jev_charges:.2f} charged" if jev_charges is not None else "")
        elif pd.isna(row.inference_gpu_hours):
            note = "no measured inference"
        else:
            if pd.notna(row.distinct_requests) and row.distinct_requests > 0:
                percent = 100 * row.timed_requests / row.distinct_requests
                label = f"{percent:.2f}".rstrip("0").rstrip(".") + "%"
                if label == "100%" and row.timed_requests != row.distinct_requests:
                    label = "<100%" if row.timed_requests < row.distinct_requests else ">100%"
                axes[1].text(row.inference_gpu_hours + top * 0.02, i,
                             f"{row.inference_gpu_hours:.1f} h · {label}", va="center", fontsize=6.5,
                             color=style.MEDIAN_COLOR)
            continue
        axes[1].text(0.02, i, note, va="center", fontsize=6.5, color=style.REMOVED_COLOR,
                     transform=axes[1].get_yaxis_transform())
    if store is not None:
        ax = axes[2]
        counts = store.groupby(["provider", "status"]).size().unstack(fill_value=0)
        total = store.groupby("provider").size()
        for status, color in (("observed", style.EVIDENCE_MARKS["observed"]),
                              ("partial", style.EVIDENCE_MARKS["review"])):
            left = np.zeros(len(data))
            if status == "partial" and "observed" in counts:
                left = np.array([counts["observed"].get(m, 0) for m in data.model_id], dtype=float)
            values = np.array([counts[status].get(m, 0) if status in counts else 0
                               for m in data.model_id], dtype=float)
            ax.barh(y, values, left=left, height=0.62, color=color, linewidth=0)
        for i, model in enumerate(data.model_id):
            if model in total:
                done = int(counts["observed"].get(model, 0)) if "observed" in counts else 0
                ax.text(total[model] * 1.03, i, f"{done}/{int(total[model])}", va="center", fontsize=6.5,
                        color=style.MEDIAN_COLOR)
            else:
                ax.text(0.02, i, "own store", va="center", fontsize=6.5, color=style.REMOVED_COLOR,
                        transform=ax.get_yaxis_transform())
        ax.set_xlim(0, float(total.max()) * 1.45 if len(total) else 1)
        ax.set_xlabel("Feature views complete")
        ax.set_title("c  Completeness", fontsize=8)
    axes[0].set_yticks(y, [labels.get(m, m) for m in data.model_id], fontsize=7)
    axes[0].set_ylim(len(data) - 0.5, -0.5)
    for tick, model in zip(axes[0].get_yticklabels(), data.model_id):
        tick.set_color(_label_ink(model))
    rules = [i for i in range(1, len(data)) if data._group[i] != data._group[i - 1]]
    for axis in axes:
        layout.light_grid(axis)
        axis.tick_params(axis="y", length=0)
        for rule in rules:
            axis.axhline(rule - 0.5, color=style.GRID_COLOR, linewidth=0.9)
    marks = [Line2D([], [], linestyle="none", marker="o", markersize=3, color=style.DECISION_POOL_COLOR,
                    label="one dataset"),
             Line2D([], [], linestyle="none", marker="D", markersize=4, color=style.DECISION_POOL_COLOR,
                    markeredgecolor=style.MEDIAN_COLOR, label="pooled")]
    if ledger.any():
        marks.append(Line2D([], [], linestyle="none", marker="o", markersize=5, markerfacecolor="none",
                            color=style.MEDIAN_COLOR, label="Slurm ledger (whole jobs)"))
    if store is not None:
        marks += [Patch(color=style.EVIDENCE_MARKS["observed"], label="complete view"),
                  Patch(color=style.EVIDENCE_MARKS["review"], label="partial view")]
    providers = [m for m in data.model_id if m in style.DECISION_FAMILY]
    handles, ncols = layout.legend_rows(style.family_handles(providers), marks, ncols=5)
    fig.legend(handles=handles, loc="outside lower center", ncols=ncols, fontsize=7, frameon=False,
               columnspacing=1.0)
    requests = data.loc[data.kind.eq("decision"), "distinct_requests"].dropna().unique()
    texts = data.loc[data.kind.eq("encoder"), "distinct_requests"].dropna().unique()
    caption = [
        "Recorded extraction cost for the decision models (ordered by pooled cost, coloured by "
        "architecture family, darker = larger) and the three frozen encoders, on one B200. "
        "(a) Inference GPU-hours per 1,000 timed inputs: light dots are datasets; the diamond divides "
        "total recorded inference time by the pooled input count.",
    ]
    if ledger.any():
        caption.append("Open circles divide successful Slurm job time, including setup and publication, by the "
                       "audited workload in thousands of inputs.")
    caption.append("(b) Total recorded inference GPU-hours, labelled with successful timed input executions "
                   "as a percentage of the audited number of distinct inputs.")
    if store is not None:
        caption.append("(c) Feature views (per-column and joint, per dataset) with a complete published "
                       "feature block (green) or with recorded requests but no complete block (amber, "
                       "Jev under its fixed per-dataset allocation); encoders use a separate vector store.")
    coverage = workload.attrs.get("timing_coverage")
    if coverage:
        if coverage["native_journals"]:
            caption.append(f'{coverage["native_journals"]} verified native run journals supply these measurements, '
                           f'including {coverage["native_journals_without_final_summary"]} without a final summary.')
            if coverage["native_journals_revising_final_summary"]:
                caption.append(f'For {coverage["native_journals_revising_final_summary"]} runs, the verified journal '
                               'updates the available finalized summary.')
            if coverage["additional_finalized_summaries"]:
                caption.append(f'{coverage["additional_finalized_summaries"]} later or separate finalized runs are also included.')
        else:
            caption.append(f'The {coverage["additional_finalized_summaries"]} available finalized summaries cover only '
                           'runs with a saved summary. Interrupted work may be absent.')
        if coverage["mixed_summary_cells_without_success_time"]:
            caption.append("Some finalized entries pooled failed and successful batches. Only their attempted totals are recoverable.")
    caption.append("Repeated successful executions count each time they consumed compute.")
    if len(requests) == 1:
        caption.append(f"The decision-model workload is {int(requests[0]):,} distinct requests per model.")
    if len(texts) == 1:
        caption.append(f"The encoder workload is {int(texts[0]):,} distinct texts per encoder.")
    caption.append("Jev uses a hosted API and is charged in USD.")
    return (
        fig, "extraction_compute", " ".join(caption),
    )


def regression_scale_figure(labels):
    from textwrap import fill

    from matplotlib.colors import to_rgb

    items = sorted(((int(level), wording) for level, wording in labels.items()))
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, 3.0))
    ax.set_axis_off()
    ax.set(xlim=(0, 1), ylim=(len(items) - 0.5, -0.5))
    white = np.ones(3)
    for row, (level, wording) in enumerate(items):
        side = "lower" if level < 0 else "higher"
        tint = white if level == 0 else white + abs(level) / 4 * (np.array(
            to_rgb(style.DIRECTION_COLORS[side])) - white)
        ax.add_patch(plt.Rectangle((0, row - 0.42), 0.055, 0.84, color=tint))
        ax.text(0.0275, row, f"{level:+d}" if level else "0", ha="center", va="center", fontsize=7.5,
                weight="bold", color="white" if abs(level) >= 3 else style.TEXT_COLOR)
        name, _, criterion = wording.partition(":")
        ax.text(0.07, row, name, va="center", fontsize=7, weight="bold")
        ax.text(0.29, row, fill(criterion.strip(), 98), va="center", fontsize=7,
                linespacing=1.1)
    ax.axhline(3.5, xmin=0.07, color=style.GRID_COLOR, linewidth=0.6)
    ax.axhline(4.5, xmin=0.07, color=style.GRID_COLOR, linewidth=0.6)
    return (
        fig,
        "regression_evidence_levels",
        "The fixed nine-level rubric used for every regression question. Each level describes "
        "the strength and specificity of textual evidence for a relatively lower or higher "
        "target value; colour intensity grows with |level|. All nine level probabilities enter the "
        "predictors as features (no mean readout). "
        "Levels are defined without target statistics or row targets and are not target units.",
    )

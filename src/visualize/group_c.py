"""Group C figures (C0 pilots, C1 inside Strands, C2 training Strands, C synthesis) at final A4 width.

Every generator yields ``(figure, name, caption)`` and yields nothing for an empty table, so the
notebooks show a waiting state instead of an empty figure. Inputs are the tables of
`src.evaluation.group_c_views`: per-dataset gains ("arm minus the same predictor's no-text
baseline") or fold-paired contrasts ("A minus B") in the fixed headline metric. Raw gains are
summarised within a task family (classification ΔAUC, regression ΔR²) and never averaged across
them; the headroom share (gain / (1 - baseline)), the approved headline estimand, is pooled over
all datasets. Colour is the representation (`style.STRANDS_COLORS` for the Strands arms,
`TAR_COLOR`, `PROBE_COLOR`); predictors are marker shapes in one ink; datasets carry equal weight
and intervals resample datasets.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from src.evaluation.group_c_views import CELLS, FACTORIAL, PREDICTOR_MEAN, PROBES, TAR, ZERO_SHOT
from src.visualize import layout, style

PREDICTORS = style.MAIN_PREDICTORS
FAMILIES = style.TASK_FAMILIES
FAMILY_UNITS = {"classification": ("Classification", "ΔAUC"), "regression": ("Regression", "ΔR²")}
POSITIONS = ("state_end", "question_end", "answer")
POSITION_LABELS = {"state_end": "end of text", "question_end": "end of question", "answer": "<answer>"}
VIEW_LABELS = {"per_column": "per column", "joint": "joint"}
VIEW_TITLES = {"per_column": "Per text column (PCA32 per column)", "joint": "Joint request (PCA64)"}
CELL_LABELS = {"zero_shot": "Zero-shot", "head_only": "Head only", "lora_only": "LoRA only",
               "lora_head": "LoRA + head"}
CELL_COLORS = {"zero_shot": style.STRANDS_COLORS["zero_shot"], "head_only": style.STRANDS_COLORS["head"],
               "lora_only": style.STRANDS_COLORS["lora"], "lora_head": style.STRANDS_COLORS["lora_head"]}
TRAINED = ("head_only", "lora_only", "lora_head")
#: Head only and LoRA + head are both dark in the Strands ramp; the dash separates them in print.
SEGMENT_LINES = {"head_only": (0, (2.5, 1.2)), "lora_only": "-", "lora_head": "-"}
HIDDEN = "hidden/joint/answer/L24"
ENCODERS = {"e5_small_v2_tar": "E5-small", "e5_small_v2": "E5-small", "e5_large_v2": "E5-large",
            "qwen3_embedding_0_6b": "Qwen3-Emb-0.6B"}
SCOPES = {"per_column32": "per column PCA32", "joint64": "joint PCA64", "joint": "joint"}
COMPARISON_LABELS = {
    "answer_last_vs_strands_probabilities": "<answer> L24 vs probabilities",
    "answer_last_plus_probabilities_vs_probabilities": "<answer> L24 + probabilities vs probabilities",
    "question_end_vs_state_end": "end of question vs end of text",
    "answer_vs_question_end": "<answer> vs end of question",
    "last_vs_middle_layer": "layer 24 vs layer 12",
    "lora_vs_zero_shot": "LoRA only vs zero-shot",
    "head_only_vs_zero_shot": "Head only vs zero-shot",
    "lora_vs_head_only": "LoRA only vs head only",
    "lora_head_vs_lora_only": "LoRA + head vs LoRA only",
}
#: C1 contrast groups of the comparison forest (header, comparison prefix), in reading order.
C1_GROUPS = (
    ("<answer> L24 vector minus Strands' probabilities", "answer_last_vs_strands_probabilities"),
    ("<answer> L24 + probabilities minus probabilities", "answer_last_plus_probabilities_vs_probabilities"),
    ("End of question minus end of text", "question_end_vs_state_end"),
    ("<answer> minus end of question", "answer_vs_question_end"),
    ("Layer 24 minus layer 12", "last_vs_middle_layer"),
)
C2_CELL_CONTRASTS = ("lora_vs_zero_shot", "head_only_vs_zero_shot", "lora_vs_head_only",
                     "lora_head_vs_lora_only")
#: The ladder's rungs: label-free, trained on labels, label-using references.
RUNG_GROUPS = (("Strands, no labels", (ZERO_SHOT, HIDDEN)),
               ("Strands trained on labels", tuple(CELLS[c] for c in TRAINED)),
               ("Label-using references", (*TAR, PROBES[0])))
RUNG_SHORT = {ZERO_SHOT: "Zero-shot\nprobabilities", HIDDEN: "<answer>\nL24 vector",
              CELLS["head_only"]: "Head\nonly", CELLS["lora_only"]: "LoRA\nonly", CELLS["lora_head"]: "LoRA\n+ head",
              TAR[0]: "TAR\nper col. 32", TAR[1]: "TAR\njoint 64", PROBES[0]: "Classifier\nE5-small"}
MEAN_MARKER = "D"
CI_TEXT = "95% dataset-bootstrap percentile interval (2,000 draws)"
RAW_TEXT = ("raw gains stay within a task family (classification: binary ROC-AUC and multiclass macro "
            "one-vs-rest ROC-AUC; regression: R²)")
SHARE_TEXT = ("Headroom share = gain over the same predictor's no-text baseline divided by that "
              "baseline's headroom (1 − baseline score), so AUC and R² datasets share one scale")


def rung_color(representation: str) -> str:
    """Colour of a ladder rung or C1 arm (Strands ramp, TAR, classifier)."""
    parts = representation.split("/")
    if representation == ZERO_SHOT or parts[0] in ("decision", "hidden+decision"):
        return style.STRANDS_COLORS["zero_shot"]
    if parts[0] == "hidden":
        return style.STRANDS_COLORS["hidden"]
    if parts[0] == "adapted":
        return CELL_COLORS[parts[2]]
    if parts[0] == "tar":
        return style.TAR_COLOR
    if parts[0] == "probe":
        return style.PROBE_COLOR
    if parts[0] == "baseline":
        return style.NON_TEXT_COLOR
    return style.PREDICTOR_INK


# ----------------------------------------------------------------------------- labels


def label(representation: str) -> str:
    """Readable name of a Group C arm, reference arm or contrast label."""
    parts = representation.split("/")
    if parts[0] == "hidden":
        return f"{POSITION_LABELS[parts[2]]}, layer {parts[3][1:]}, {VIEW_LABELS[parts[1]]}"
    if parts[0] == "hidden+decision":
        return f"<answer> L24 + probabilities, {VIEW_LABELS[parts[1]]}"
    if parts[0] == "decision":
        return f"Strands probabilities, {VIEW_LABELS[parts[1]]}"
    if parts[0] == "adapted":
        return CELL_LABELS[parts[2]]
    if parts[0] == "tar":
        return f"TAR {ENCODERS.get(parts[1], parts[1])}, {SCOPES.get(parts[2], parts[2])}"
    if parts[0] == "probe":
        return f"Label-trained classifier, {ENCODERS.get(parts[1], parts[1])}"
    if parts[0] in COMPARISON_LABELS:
        extra = [VIEW_LABELS.get(p) or POSITION_LABELS.get(p) or f"L{p}" for p in parts[1:]]
        return COMPARISON_LABELS[parts[0]] + (f" ({', '.join(extra)})" if extra else "")
    cell = parts[0].split("_vs_")[0]
    if cell in CELL_LABELS and len(parts) >= 4:  # <cell>_vs_<family>/<family>/<encoder>/<scope>
        family = {"tar": "TAR", "probe": "classifier"}[parts[1]]
        scope = "" if parts[1] == "probe" else f", {SCOPES.get(parts[3], parts[3])}"
        return f"{CELL_LABELS[cell]} vs {family} {ENCODERS.get(parts[2], parts[2])}{scope}"
    return representation


def dataset_label(dataset_id: str, names=None) -> str:
    if names and dataset_id in names:
        return names[dataset_id]
    return " ".join(dataset_id.split("_")[2:]).title()


def _present(summary, rows):
    found = set(summary.representation) if summary is not None and not summary.empty else set()
    return [r for r in rows if r in found]


def _family_of(task_type: str) -> str:
    return "regression" if task_type == "regression" else "classification"


def _family_n(summary, family):
    data = summary[summary.task_family.eq(family) & summary.model_id.eq(PREDICTOR_MEAN)]
    return int(data.datasets.max()) if not data.empty else 0


def _family_title(ax, summary, family, prefix=""):
    name, unit = FAMILY_UNITS[family]
    n = _family_n(summary, family)
    ax.set_title(f"{prefix}{name} ({unit}, {n} datasets)", fontsize=8)


def _predictor_handles(models=PREDICTORS):
    return [Line2D([], [], ls="none", marker=style.PREDICTOR_MARKERS[m], ms=3.6, mfc="none",
                   mec=style.PREDICTOR_INK, mew=0.7, label=style.PREDICTOR_LABELS.get(m, m)) for m in models]


def _mean_handles(color=style.PREDICTOR_INK):
    return [Line2D([], [], ls="-", lw=0.9, marker=MEAN_MARKER, ms=3.8, color=color,
                   label="Mean over predictors (95% CI)"),
            Line2D([], [], ls="none", marker="|", ms=6, mew=1.2, color=color,
                   label="Median over datasets")]


def _no_data(ax, text="not in export"):
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", fontsize=7,
            color=style.MEDIAN_COLOR)


# ----------------------------------------------------------------------------- forests


def family_forest(summary, rows, *, name, caption, xlabel="{unit}", groups=None, colors=None,
                  annotations=None, annotation_title=None, labels=None, bands=None, band_labels=None):
    """Two panels (classification ΔAUC | regression ΔR²): per arm the predictor mean with its
    dataset-bootstrap interval and dataset median, and each predictor's equal-dataset mean as a
    hollow marker. ``groups`` = ((title, rows), ...) adds bold header rows; ``bands`` =
    {family: (low, median, high)} draws a reference band behind every row."""
    if summary is None or summary.empty:
        return
    if groups is None:
        groups = ((None, rows),)
    layout_rows = []  # (label, representation or None)
    for title, members in groups:
        members = _present(summary, members)
        if not members:
            continue
        if title:
            layout_rows.append((title, None))
        layout_rows += [((labels or {}).get(r) or label(r), r) for r in members]
    if not any(r for _, r in layout_rows):
        return
    colors = colors or {}
    height = min(style.MAX_HEIGHT, 1.3 + 0.19 * len(layout_rows))
    fig, axes = plt.subplots(1, 2, figsize=(style.WIDTH_FULL, height), sharey=True, layout="constrained")
    y = np.arange(len(layout_rows))
    for ax, family in zip(axes, FAMILIES):
        data = summary[summary.task_family.eq(family)]
        band = (bands or {}).get(family)
        if band is not None and np.isfinite(band[0]):
            ax.axvspan(band[0], band[2], color=style.C_COHORT_BAND, lw=0, zorder=0)
            ax.axvline(band[1], color=style.C_COHORT_MEDIAN, lw=0.9, ls="--", zorder=0.5)
        for position, (_, rep) in zip(y, layout_rows):
            if rep is None:
                continue
            rows_rep = data[data.representation.eq(rep)]
            for model, frame in rows_rep[rows_rep.model_id.ne(PREDICTOR_MEAN)].groupby("model_id"):
                ax.plot(frame.mean_raw_gain, [position] * len(frame), ls="none",
                        marker=style.PREDICTOR_MARKERS.get(model, "o"), ms=3.2, mfc="none",
                        mec=style.PREDICTOR_INK, mew=0.5, alpha=0.55, zorder=2)
            mean = rows_rep[rows_rep.model_id.eq(PREDICTOR_MEAN)]
            if mean.empty:
                continue
            m = mean.iloc[0]
            color = colors.get(rep, style.PREDICTOR_INK)
            ax.errorbar(m.mean_raw_gain, position, xerr=[[m.mean_raw_gain - m.raw_ci_low],
                                                         [m.raw_ci_high - m.mean_raw_gain]],
                        fmt=MEAN_MARKER, ms=4.4, color=color, mec="black", mew=0.4, lw=1.0, capsize=0,
                        ecolor=style.PREDICTOR_INK, zorder=4)
            ax.plot(m.median_raw_gain, position, ls="none", marker="|", ms=6, mew=1.2,
                    color=style.PREDICTOR_INK, zorder=5)
        ax.axvline(0, color=style.MEDIAN_COLOR, lw=0.7, zorder=1)
        layout.light_grid(ax)
        _family_title(ax, summary, family)
        ax.set_xlabel(xlabel.format(unit=FAMILY_UNITS[family][1]), fontsize=7.5)
        ax.tick_params(axis="x", labelsize=7)
    axes[0].set_yticks(y, [text for text, _ in layout_rows], fontsize=7)
    for tick, (_, rep) in zip(axes[0].get_yticklabels(), layout_rows):
        if rep is None:
            tick.set_fontweight("bold")
    axes[0].set_ylim(len(layout_rows) - 0.5, -0.5)
    axes[0].tick_params(axis="y", length=0)
    if annotations:
        for position, (_, rep) in zip(y, layout_rows):
            if rep in annotations:
                axes[1].annotate(annotations[rep], (1.02, position), xycoords=("axes fraction", "data"),
                                 va="center", ha="left", fontsize=7, color=style.MEDIAN_COLOR,
                                 annotation_clip=False)
        if annotation_title:
            axes[1].annotate(annotation_title, (1.02, 1.0), xycoords="axes fraction", va="bottom",
                             ha="left", fontsize=7, fontweight="bold", color=style.MEDIAN_COLOR)
    models = [m for m in PREDICTORS if m in set(summary.model_id)]
    extra = _mean_handles()
    if bands:
        extra += [Patch(color=style.C_COHORT_BAND, label=(band_labels or ("Cohort range",))[0]),
                  Line2D([], [], color=style.C_COHORT_MEDIAN, lw=0.9, ls="--",
                         label=(band_labels or ("", "Cohort median"))[1])]
    fig.legend(handles=[*extra, *_predictor_handles(models)], loc="outside lower center",
               ncol=5 if not bands else 4, frameon=False, fontsize=7, handletextpad=0.3, columnspacing=0.9)
    yield fig, name, caption


def _forest_caption(what, difference=False):
    quantity = ("the fold-paired difference A minus B (positive favours A)" if difference
                else "the gain over the same predictor's no-text baseline")
    return (f"{what}. Per dataset, {quantity} is the five-fold mean in the headline metric; {RAW_TEXT}, "
            "shown in separate panels. Filled diamond: equal-dataset mean of the per-dataset mean "
            f"over the seven predictors, with its {CI_TEXT}; vertical tick: median over datasets; "
            "hollow markers: each predictor's equal-dataset mean (shape = predictor). Only datasets "
            "with five finite folds for every predictor enter the predictor mean; n per panel in its title.")


def c1_gains(summary, *, name):
    """Supporting C1 forest: every hidden-state arm of both views (and C1b) against no text."""
    groups, labels, colors = [], {}, {}
    for view in VIEW_LABELS:
        probabilities = f"decision/{view}/strands"
        plus = f"hidden+decision/{view}/answer/L24/strands"
        hidden = [f"hidden/{view}/{p}/L{layer}" for p in POSITIONS for layer in (12, 24)]
        groups.append((VIEW_TITLES[view], [probabilities, *hidden, plus]))
        labels[probabilities] = "Strands' own probabilities (B1)"
        labels[plus] = "<answer> L24 + probabilities (C1b)"
        labels.update({h: f"{POSITION_LABELS[h.split('/')[2]]}, layer {h.split('/')[3][1:]}" for h in hidden})
        colors.update({probabilities: style.STRANDS_COLORS["zero_shot"], plus: style.STRANDS_COLORS["zero_shot"],
                       **{h: style.STRANDS_COLORS["hidden"] for h in hidden}})
    yield from family_forest(
        summary, [], groups=groups, labels=labels, colors=colors, name=name,
        xlabel="Gain over no text ({unit}; higher = better)",
        caption=_forest_caption(
            "Every C1 arm added to the non-text columns: Strands hidden states at three prompt positions and "
            "layers 12 and 24 (C1a; one PCA32 block per text column, or PCA64 of the joint request, fitted on "
            "outer-training rows), the <answer> layer-24 vector together with Strands' probabilities (C1b), "
            "and Strands' own probabilities of the same view (B1 arm, same folds) as reference. Diamond "
            "colour: light rose = hidden state, dark rose = uses Strands' probabilities"))


def c1_contrasts(summary, *, name):
    """C1 fold-paired comparisons in one grouped forest (both views)."""
    if summary is None or summary.empty:
        return
    names = sorted(set(summary.representation))
    groups, labels = [], {}
    for title, prefix in C1_GROUPS:
        members = [n for n in names if n.split("/")[0] == prefix]
        members.sort(key=lambda n: (n.split("/")[1] != "per_column", n))
        for member in members:
            parts = member.split("/")[1:]
            extra = [VIEW_LABELS.get(p) or POSITION_LABELS.get(p) or f"layer {p}" for p in parts]
            labels[member] = ", ".join(extra)
        groups.append((title, members))
    yield from family_forest(
        summary, [], groups=groups, labels=labels, name=name,
        xlabel="Difference A − B ({unit}; positive favours A)",
        caption=_forest_caption(
            "The approved C1 comparisons, per text column and joint request (bold headers name A minus B): "
            "the <answer> layer-24 vector against and together with Strands' own probabilities, each later "
            "prompt position against the earlier one at layers 12 and 24, and layer 24 against layer 12 at "
            "each position", difference=True))


def c2_cells(summary, contrasts, *, name):
    """C2: the four cells against no text, then the four approved comparisons between cells."""
    import pandas as pd

    parts = [t for t in (summary, contrasts) if t is not None and not t.empty]
    if not parts:
        return
    data = pd.concat(parts, ignore_index=True)
    labels = {CELLS["zero_shot"]: "Zero-shot (B1 Strands joint)", **{CELLS[c]: CELL_LABELS[c] for c in TRAINED},
              **{c: COMPARISON_LABELS[c].replace(" vs ", " − ") for c in C2_CELL_CONTRASTS}}
    groups = (("Gain over no text", list(CELLS.values())),
              ("Approved comparisons (A − B)", list(C2_CELL_CONTRASTS)))
    yield from family_forest(
        data, [], groups=groups, labels=labels, name=name,
        colors={rep: CELL_COLORS[cell] for cell, rep in CELLS.items()},
        xlabel="Gain or difference ({unit}; higher = better / favours A)",
        caption=_forest_caption(
            "Strands on the joint question without labels (zero-shot, the B1 Strands joint arm) and after "
            "cross-fitted training on the dataset's labels (head only, LoRA only, LoRA + head; three parts per "
            "outer training fold), each against the same predictor's no-text baseline (upper rows), and the "
            "four approved fold-paired comparisons between the cells (lower rows, A minus B, positive favours "
            "A). Diamond colour: C2 cell; ink: comparison"))


# ------------------------------------------------------------------- C1: position path


def position_path(summary, *, name):
    """C1 summary: gain along the prompt (end of text -> end of question -> <answer>) at layers
    12 and 24, per view and task family, against Strands' own probabilities (with intervals)."""
    if summary is None or summary.empty:
        return
    reps = [f"hidden/{v}/{p}/L{layer}" for v in VIEW_LABELS for p in POSITIONS for layer in (12, 24)]
    if not _present(summary, reps):
        return
    fig, axes = plt.subplots(2, 2, figsize=(style.WIDTH_FULL, 4.5), sharex=True, sharey="col",
                             layout="constrained")
    x = np.arange(len(POSITIONS))
    color = style.STRANDS_COLORS["hidden"]
    edge = style.STRANDS_COLORS["head"]
    reference_color = style.STRANDS_COLORS["zero_shot"]
    mean = summary[summary.model_id.eq(PREDICTOR_MEAN)]
    for row, view in enumerate(VIEW_LABELS):
        for col, family in enumerate(FAMILIES):
            ax = axes[row, col]
            data = mean[mean.task_family.eq(family)].set_index("representation")
            reference = f"decision/{view}/strands"
            if reference in data.index:
                r = data.loc[reference]
                ax.axhspan(r.raw_ci_low, r.raw_ci_high, color=reference_color, alpha=0.10, lw=0, zorder=0)
                ax.axhline(r.mean_raw_gain, color=reference_color, lw=1.0, ls=":", zorder=1)
            drawn = False
            for layer, offset in ((12, -0.07), (24, 0.07)):
                labels = [f"hidden/{view}/{p}/L{layer}" for p in POSITIONS]
                values = data.reindex(labels)
                if values.mean_raw_gain.isna().all():
                    continue
                drawn = True
                filled = layer == 24
                ax.errorbar(x + offset, values.mean_raw_gain,
                            yerr=[values.mean_raw_gain - values.raw_ci_low, values.raw_ci_high - values.mean_raw_gain],
                            color=color, ecolor=color, elinewidth=0.9, lw=1.3, ls=style.C_LAYER_LINES[layer],
                            marker="o", ms=4.2, mfc=color if filled else "white", mec=edge, mew=0.6,
                            capsize=0, zorder=3)
            plus = f"hidden+decision/{view}/answer/L24/strands"
            if plus in data.index:
                p = data.loc[plus]
                ax.errorbar(x[-1] + 0.45, p.mean_raw_gain, yerr=[[p.mean_raw_gain - p.raw_ci_low],
                                                                 [p.raw_ci_high - p.mean_raw_gain]],
                            fmt="*", ms=7.5, color=reference_color, mec="black", mew=0.3, ecolor=reference_color,
                            elinewidth=0.9, capsize=0, zorder=4)
            if not drawn:
                _no_data(ax)
            ax.axhline(0, color=style.MEDIAN_COLOR, lw=0.6, zorder=0)
            layout.light_grid(ax, "y")
            ax.tick_params(labelsize=7)
            ax.set_xlim(-0.3, len(POSITIONS) - 0.3)
            _family_title(ax, summary, family, prefix=f"{'abcd'[2 * row + col]}  ")
            if col == 0:
                ax.set_ylabel(f"{VIEW_TITLES[view]}\ngain over no text ({FAMILY_UNITS[family][1]})", fontsize=7.5)
            else:
                ax.set_ylabel(f"Gain over no text ({FAMILY_UNITS[family][1]})", fontsize=7.5)
    for ax in axes[1]:
        ax.set_xticks([*x, x[-1] + 0.45], [*(POSITION_LABELS[p] for p in POSITIONS), "C1b"], fontsize=7)
    handles = [
        Line2D([], [], color=color, lw=1.3, marker="o", ms=4.2, mec=edge, mew=0.6, label="Hidden state, layer 24"),
        Line2D([], [], color=color, lw=1.3, ls="--", marker="o", ms=4.2, mfc="white", mec=edge, mew=0.6,
               label="Hidden state, layer 12"),
        Line2D([], [], color=reference_color, lw=1.0, ls=":", label="Strands' own probabilities (B1) ± 95% CI"),
        Line2D([], [], ls="none", marker="*", ms=7.5, color=reference_color, mec="black", mew=0.3,
               label="<answer> L24 + probabilities (C1b)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=7)
    caption = (
        "Strands hidden states added to the non-text columns, read at three prompt positions (last token of the "
        "state text, last token of the question, the <answer> token; x) and two layers (12 dashed and open, 24 "
        "solid and filled; points offset horizontally). Rows: per text column (PCA32 per column) and joint "
        "request (PCA64); columns: task families, with a shared y-scale per column "
        f"({RAW_TEXT}). Point: equal-dataset mean over datasets of the per-dataset mean gain over the seven "
        f"predictors (five-fold mean gain over the same predictor's no-text baseline); bars: {CI_TEXT}. Dotted "
        "line and shaded band: Strands' own probabilities of the same view (B1 arm, same folds) with its "
        "interval; star: the <answer> layer-24 vector together with those probabilities (C1b). n per panel in "
        "its title.")
    yield fig, name, caption


def c1_dataset_scatter(gains, *, name, names=None):
    """Per dataset: gain of the <answer> L24 vector against the gain of Strands' probabilities."""
    if gains is None or gains.empty:
        return
    data = gains[gains.model_id.eq(PREDICTOR_MEAN)]
    pairs = []
    for view in VIEW_LABELS:
        x = data[data.representation.eq(f"decision/{view}/strands")].set_index("dataset_id")
        y = data[data.representation.eq(f"hidden/{view}/answer/L24")].set_index("dataset_id")
        both = x.index.intersection(y.index)
        if len(both):
            pairs.append((view, x.loc[both], y.loc[both]))
    if not pairs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(style.WIDTH_FULL, 3.2), layout="constrained")
    markers = {"binary_classification": "o", "multiclass_classification": "s", "regression": "D"}
    for ax, family in zip(axes, FAMILIES):
        values, notes = [], []
        for view, x, y in pairs:
            keep = x.task_type.map(_family_of).eq(family)
            if not keep.any():
                continue
            for dataset in x.index[keep]:
                ax.plot(x.loc[dataset, "raw_gain"], y.loc[dataset, "raw_gain"], ls="none",
                        marker=markers[x.loc[dataset, "task_type"]], ms=4.3, color=style.MODE_COLORS[view],
                        mec="white", mew=0.3, alpha=0.9, zorder=3)
            above = int((y.loc[keep, "raw_gain"] > x.loc[keep, "raw_gain"]).sum())
            notes.append((view, f"{VIEW_LABELS[view]}: vector higher on {above} of {int(keep.sum())}"))
            values += [*x.loc[keep, "raw_gain"], *y.loc[keep, "raw_gain"]]
        name_, unit = FAMILY_UNITS[family]
        if values:
            low, high = min(values + [0]), max(values + [0])
            pad = 0.06 * (high - low or 1)
            lims = (low - pad, high + pad)
            ax.fill_between(lims, lims, [lims[1]] * 2, color=style.STRANDS_COLORS["hidden"], alpha=0.07, lw=0,
                            zorder=0)
            ax.plot(lims, lims, color=style.MEDIAN_COLOR, lw=0.7, ls="--", zorder=1)
            ax.set_xlim(lims)
            ax.set_ylim(lims)
            ax.set_aspect("equal", adjustable="box")
            for i, (view, text) in enumerate(notes):
                ax.text(0.03, 0.97 - 0.07 * i, text, transform=ax.transAxes, ha="left", va="top", fontsize=7,
                        color=style.MODE_COLORS[view])
        else:
            _no_data(ax)
        n = len({d for _, x, _ in pairs for d, t in x.task_type.items() if _family_of(t) == family})
        ax.set_title(f"{'ab'[FAMILIES.index(family)]}  {name_} ({unit}, {n} datasets)", fontsize=8)
        ax.axhline(0, color=style.GRID_COLOR, lw=0.6, zorder=0)
        ax.axvline(0, color=style.GRID_COLOR, lw=0.6, zorder=0)
        ax.set_xlabel(f"Strands' probabilities: gain over no text ({unit})", fontsize=7.5)
        ax.set_ylabel(f"<answer> L24 vector: gain over no text ({unit})", fontsize=7.5)
        ax.tick_params(labelsize=7)
    handles = [Line2D([], [], ls="none", marker="o", ms=4, color=style.MODE_COLORS[v],
                      label=f"{VIEW_LABELS[v].capitalize()} view") for v in VIEW_LABELS]
    handles += [Line2D([], [], ls="none", marker=markers[t], ms=4, color=style.MEDIAN_COLOR,
                       label=layout.TASK_LABELS[t]) for t in markers]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False, fontsize=7)
    caption = (
        "One point per dataset and view: the gain over the no-text baseline of the <answer> layer-24 hidden "
        "vector (y; PCA32 per column or PCA64 joint) against that of Strands' own probabilities of the same "
        "view (x; B1 arm, same folds), each the mean over the seven predictors of the five-fold mean gain. "
        "Dashed line: identity; shaded half-plane above it: the vector adds more than the probabilities "
        "(counts per view in the panel). Colour: view; shape: task type; "
        f"{RAW_TEXT}.")
    yield fig, name, caption


# ------------------------------------------------------------------- C2: 2 x 2 design


def factorial_plot(summary, *, name):
    """C2 summary: 2 x 2 interaction (head trained on x, LoRA as line), raw gain per task family,
    with TAR and the label-trained classifier as reference lines."""
    if summary is None or summary.empty:
        return
    mean = summary[summary.model_id.eq(PREDICTOR_MEAN)]
    if not set(CELLS.values()) & set(mean.representation):
        return
    fig, axes = plt.subplots(1, 2, figsize=(style.WIDTH_FULL, 3.1), layout="constrained")
    references = {TAR[0]: dict(color=style.TAR_COLOR, ls="-"), TAR[1]: dict(color=style.TAR_COLOR, ls="--"),
                  PROBES[0]: dict(color=style.PROBE_COLOR, ls="-.")}
    lines = {False: ("zero_shot", "head_only"), True: ("lora_only", "lora_head")}
    line_colors = {False: style.STRANDS_COLORS["zero_shot"], True: style.STRANDS_COLORS["lora_head"]}
    for ax, family in zip(axes, FAMILIES):
        data = mean[mean.task_family.eq(family)].set_index("representation")
        for rep, kw in references.items():
            if rep in data.index:
                ax.axhline(data.loc[rep].mean_raw_gain, lw=0.9, zorder=2, **kw)
        for lora, cells in lines.items():
            offset = 0.04 if lora else -0.04
            xs, ys = [], []
            for cell in cells:
                rep = CELLS[cell]
                if rep not in data.index:
                    continue
                row = data.loc[rep]
                x = FACTORIAL[cell][1] + offset
                ax.errorbar(x, row.mean_raw_gain, yerr=[[row.mean_raw_gain - row.raw_ci_low],
                                                         [row.raw_ci_high - row.mean_raw_gain]],
                            fmt="o", ms=5.2, color=CELL_COLORS[cell], mec="black", mew=0.5, lw=0.9,
                            ecolor=style.PREDICTOR_INK, capsize=0, zorder=4)
                ax.plot(x + 0.09 * (1 if lora else -1), row.median_raw_gain, ls="none", marker="_", ms=6,
                        mew=1.4, color=style.PREDICTOR_INK, zorder=4)
                ax.annotate(CELL_LABELS[cell], (x, row.mean_raw_gain), xytext=(14 if lora else -14, 0),
                            textcoords="offset points", ha="left" if lora else "right", va="center",
                            fontsize=7, color=style.PREDICTOR_INK)
                xs.append(x)
                ys.append(row.mean_raw_gain)
            if len(xs) == 2:
                ax.plot(xs, ys, color=line_colors[lora], lw=1.2, ls="-" if lora else "--", zorder=3)
        ax.axhline(0, color=style.MEDIAN_COLOR, lw=0.6, zorder=1)
        ax.set_xticks([0, 1], ["Released head", "Head trained"], fontsize=7.5)
        ax.set_xlim(-0.6, 1.6)
        layout.light_grid(ax, "y")
        ax.tick_params(axis="y", labelsize=7)
        _family_title(ax, summary, family, prefix=f"{'ab'[FAMILIES.index(family)]}  ")
        ax.set_ylabel(f"Gain over no text ({FAMILY_UNITS[family][1]}; higher = better)", fontsize=7.5)
    handles = [Line2D([], [], color=line_colors[False], ls="--", lw=1.2, label="Released LoRA"),
               Line2D([], [], color=line_colors[True], ls="-", lw=1.2, label="LoRA trained"),
               Line2D([], [], ls="none", marker="_", ms=6, mew=1.2, color=style.MEDIAN_COLOR,
                      label="Median over datasets")]
    handles += [Line2D([], [], lw=0.9, label=label(rep), **kw) for rep, kw in references.items()]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=7)
    caption = (
        "C2 2 × 2 design on the joint question: x = pointer head released or trained, line = LoRA adapter "
        "released (dashed) or trained (solid); the four labelled points are zero-shot (B1 Strands joint arm), "
        "head only, LoRA only and LoRA + head (cross-fitted, three parts per outer training fold). Point: "
        "equal-dataset mean of the per-dataset mean over the seven predictors of the five-fold gain over the "
        f"no-text baseline, with its {CI_TEXT}; short dark bar beside it: median over datasets. Horizontal "
        "lines: TAR E5-small (per-column PCA32 solid, joint PCA64 dashed) and the label-trained classifier on "
        f"E5-small (joint, dash-dot), same aggregation. {RAW_TEXT[0].upper() + RAW_TEXT[1:]}; n per panel in its "
        "title.")
    yield fig, name, caption


def c2_context(summary, *, name):
    """Each C2 cell minus each label-using reference: a cell x reference matrix per task family."""
    if summary is None or summary.empty:
        return
    mean = summary[summary.model_id.eq(PREDICTOR_MEAN)]
    context = [*TAR, *PROBES]
    cells = list(CELLS)
    found = [f"{c}_vs_{r.split('/')[0]}/{r}" for c in cells for r in context]
    if not set(found) & set(mean.representation):
        return
    columns = {TAR[0]: "TAR\nper col. 32", TAR[1]: "TAR\njoint 64", PROBES[0]: "Classifier\nE5-small",
               PROBES[1]: "Classifier\nE5-large", PROBES[2]: "Classifier\nQwen3-Emb"}
    fig, axes = plt.subplots(1, 2, figsize=(style.WIDTH_FULL, 2.9), layout="constrained")
    for ax, family in zip(axes, FAMILIES):
        data = mean[mean.task_family.eq(family)].set_index("representation")
        values = np.full((len(cells), len(context)), np.nan)
        excludes = np.zeros_like(values, dtype=bool)
        for i, cell in enumerate(cells):
            for j, ref in enumerate(context):
                key = f"{cell}_vs_{ref.split('/')[0]}/{ref}"
                if key in data.index:
                    row = data.loc[key]
                    values[i, j] = row.mean_raw_gain
                    excludes[i, j] = row.raw_ci_low > 0 or row.raw_ci_high < 0
        limit = np.nanmax(np.abs(values)) if np.isfinite(values).any() else 1.0
        image = ax.imshow(np.ma.masked_invalid(values), cmap=style.C_MAP_CMAP,
                          norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
        for i in range(len(cells)):
            for j in range(len(context)):
                if not np.isfinite(values[i, j]):
                    ax.text(j, i, "–", ha="center", va="center", fontsize=7, color=style.MEDIAN_COLOR)
                    continue
                dark = abs(values[i, j]) > 0.6 * limit
                ax.text(j, i, f"{values[i, j]:+.3f}", ha="center", va="center", fontsize=style.C_MAP_FONT,
                        color="white" if dark else "black", fontweight="bold" if excludes[i, j] else "normal")
                if excludes[i, j]:
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, lw=1.0, ec=style.C_BEST_EDGE))
        ax.set_xticks(range(len(context)), [columns[c] for c in context], fontsize=7)
        ax.set_yticks(range(len(cells)), [CELL_LABELS[c] for c in cells], fontsize=7)
        for tick, cell in zip(ax.get_yticklabels(), cells):
            tick.set_color(CELL_COLORS[cell] if cell != "lora_only" else style.STRANDS_COLORS["head"])
        for tick, ref in zip(ax.get_xticklabels(), context):
            tick.set_color(rung_color(ref))
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.xaxis.tick_top()
        _family_title(ax, summary, family, prefix=f"{'ab'[FAMILIES.index(family)]}  ")
        bar = fig.colorbar(image, ax=ax, orientation="horizontal", fraction=0.07, pad=0.03, aspect=30)
        bar.set_label(f"Cell minus reference ({FAMILY_UNITS[family][1]}; > 0 = Strands better)", fontsize=7)
        bar.ax.tick_params(labelsize=7)
    caption = (
        "Each C2 cell (rows: zero-shot, head only, LoRA only, LoRA + head) minus each label-using reference "
        "(columns: TAR E5-small with per-column PCA32 or joint PCA64, and the B3 label-trained classifier on the "
        "joint request with E5-small, E5-large or Qwen3-Emb-0.6B). Value and colour: equal-dataset mean over "
        "datasets of the per-dataset mean over the seven predictors of the fold-paired difference (five-fold "
        "mean, headline metric; positive = the Strands cell is better); bold and outlined: its "
        f"{CI_TEXT} excludes zero. {RAW_TEXT[0].upper() + RAW_TEXT[1:]}; colour scales are symmetric per panel; "
        "'–' = not in the export. Per-predictor values are tabulated in the notebook.")
    yield fig, name, caption


def c2_datasets(gains, *, name, names=None):
    """Per dataset: segments from zero-shot to each trained cell, beside TAR and the classifier."""
    if gains is None or gains.empty:
        return
    data = gains[gains.model_id.eq(PREDICTOR_MEAN)]
    if not set(CELLS.values()) & set(data.representation):
        return
    data = data.set_index(["dataset_id", "representation"]).raw_gain
    tasks = gains[["dataset_id", "task_type"]].drop_duplicates()
    fig, axes = plt.subplots(1, 2, figsize=(style.WIDTH_FULL, 4.4), layout="constrained")
    offsets = dict(zip(TRAINED, (-0.26, 0.0, 0.26)))
    for ax, family in zip(axes, FAMILIES):
        part = layout.ordered(tasks[tasks.task_type.map(_family_of).eq(family)])
        name_, unit = FAMILY_UNITS[family]
        ax.set_title(f"{'ab'[FAMILIES.index(family)]}  {name_} ({unit}, {len(part)} datasets)", fontsize=8)
        if part.empty:
            _no_data(ax)
            ax.set_yticks([])
            continue
        for i, dataset in enumerate(part.dataset_id):
            zero = data.get((dataset, ZERO_SHOT), np.nan)
            for cell, offset in offsets.items():
                value = data.get((dataset, CELLS[cell]), np.nan)
                if np.isfinite(zero) and np.isfinite(value):
                    ax.plot([zero, value], [i + offset] * 2, color=CELL_COLORS[cell], lw=1.2,
                            ls=SEGMENT_LINES[cell], zorder=3)
                    ax.plot(value, i + offset, ls="none", marker="o", ms=3.6, color=CELL_COLORS[cell],
                            mec="black", mew=0.4, zorder=4)
            if np.isfinite(zero):
                ax.plot([zero, zero], [i - 0.38, i + 0.38], color=style.STRANDS_COLORS["zero_shot"], lw=1.6,
                        solid_capstyle="butt", zorder=3)
            for rep, marker, color in ((TAR[0], "x", style.TAR_COLOR), (PROBES[0], "+", style.PROBE_COLOR)):
                value = data.get((dataset, rep), np.nan)
                if np.isfinite(value):
                    ax.plot(value, i, ls="none", marker=marker, ms=5, mew=1.2, color=color, zorder=5)
        ax.axvline(0, color=style.MEDIAN_COLOR, lw=0.6, zorder=0)
        layout.light_grid(ax)
        layout.dataset_axis(ax, [dataset_label(d, names) for d in part.dataset_id], list(part.task_type),
                            fontsize=7)
        ax.set_xlabel(f"Gain over no text ({unit}; higher = better)", fontsize=7.5)
        ax.tick_params(axis="x", labelsize=7)
    handles = [Line2D([], [], color=style.STRANDS_COLORS["zero_shot"], lw=1.6, label="Zero-shot (B1, vertical bar)")]
    handles += [Line2D([], [], color=CELL_COLORS[c], lw=1.2, ls=SEGMENT_LINES[c], marker="o", ms=3.6,
                       mec="black", mew=0.4, label=f"{CELL_LABELS[c]} (dot)") for c in TRAINED]
    handles += [Line2D([], [], ls="none", marker="x", ms=5, mew=1.2, color=style.TAR_COLOR,
                       label=label(TAR[0])),
                Line2D([], [], ls="none", marker="+", ms=5, mew=1.2, color=style.PROBE_COLOR,
                       label=label(PROBES[0]))]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=7)
    caption = (
        "One row per dataset (grouped by task; label colour = binary, multiclass or regression): gain over the "
        "no-text baseline of zero-shot Strands (B1 joint arm; vertical bar) and segments from it to the three "
        "trained C2 cells (dots; one sub-row each: head only dashed, LoRA only, LoRA + head), with TAR E5-small "
        "(per-column PCA32, ×) and the label-trained classifier on E5-small (joint, +). Each value is the mean "
        "over the seven predictors of the five-fold mean gain; segment length is what training on labels adds "
        "on that dataset. "
        f"{RAW_TEXT[0].upper() + RAW_TEXT[1:]}.")
    yield fig, name, caption


# ---------------------------------------------------------------------- C synthesis


def _cohort_bands(cohort):
    """{family: (min, median, max)} of the cohort's per-model mean raw gains."""
    if cohort is None or cohort.empty:
        return None
    bands = {}
    for family in FAMILIES:
        values = cohort[cohort.task_family.eq(family)].mean_raw_gain.dropna()
        if len(values):
            bands[family] = (values.min(), values.median(), values.max())
    return bands or None


def strands_ladder(summary, *, name, gpu_hours=None, cohort=None):
    """C synthesis: from zero-shot probabilities to label-trained Strands, beside TAR and the
    label-trained classifier and (when B1 is verified) the zero-shot decision-model cohort; raw
    gain per task family; training GPU hours in the margin."""
    rows = [ZERO_SHOT, HIDDEN, *(CELLS[c] for c in TRAINED)]
    if summary is None or summary.empty or not _present(summary, rows):
        return
    colors = {r: rung_color(r) for group in RUNG_GROUPS for r in group[1]}
    annotations = {ZERO_SHOT: "no training", HIDDEN: "no training"}
    for cell in TRAINED:
        hours = (gpu_hours or {}).get(cell)
        annotations[CELLS[cell]] = f"{hours:,.1f}" if hours is not None else "not in export"
    labels = {ZERO_SHOT: "Zero-shot probabilities (B1)", HIDDEN: "<answer> L24 hidden vector (C1)",
              **{CELLS[c]: f"{CELL_LABELS[c]} (C2)" for c in TRAINED}}
    bands = _cohort_bands(cohort)
    n_models = int(cohort.provider.nunique()) if bands else 0
    cohort_text = (
        f" Grey band and dashed line: range and median over the {n_models} zero-shot decision models of the "
        "B1 export (joint view, same datasets, folds, predictors and aggregation), for context only." if bands else "")
    yield from family_forest(
        summary, [], groups=RUNG_GROUPS, colors=colors, labels=labels, name=name,
        xlabel="Gain over no text ({unit}; higher = better)", annotations=annotations,
        annotation_title="Training GPU-h", bands=bands,
        band_labels=(f"B1 cohort range ({n_models} models)", "B1 cohort median"),
        caption=_forest_caption(
            "Strands from zero-shot to label-trained, joint question: its own probabilities (B1 arm), the "
            "label-free <answer> layer-24 hidden vector (C1, PCA64), and the cross-fitted head-only, "
            "LoRA-only and LoRA + head cells (C2), beside TAR E5-small (per-column PCA32, joint PCA64) and "
            "the label-trained classifier on E5-small (joint). Right margin: total measured B200 GPU hours "
            "of the cell's cross-fitted training fits (sum over datasets, folds and parts; feature "
            "extraction excluded)") + cohort_text)


def render(save, generator):
    """Save (PDF + caption), display and close every figure of a generator."""
    from src.utils.notebook_display import display_local

    for fig, name, caption in generator:
        save(fig, name, caption=caption)
        display_local(fig)
        plt.close(fig)


def strands_normalized_ladder(summary, *, name):
    """C synthesis: the Strands ladder on the MulTaBench-style normalised score (all datasets)."""
    from src.visualize.group_b import normalized_score_forest

    rows = ["baseline", ZERO_SHOT, HIDDEN, *(CELLS[c] for c in TRAINED), *TAR, PROBES[0]]
    if summary is None or summary.empty or not _present(summary, rows[1:]):
        return
    colors = {r: rung_color(r) for r in rows}
    labels = {"baseline": "No text (same predictor)", ZERO_SHOT: "Zero-shot probabilities (B1)",
              HIDDEN: "<answer> L24 hidden vector (C1)",
              **{CELLS[c]: f"{CELL_LABELS[c]} (C2)" for c in TRAINED},
              **{r: label(r) for r in (*TAR, PROBES[0])}}
    yield from normalized_score_forest(
        summary, rows, name=name, what="Strands from zero-shot to label-trained, joint question, beside TAR and "
        "the label-trained classifier on E5-small", separators=[1, 3, 6], labels=labels, colors=colors)


def _map_axes(ax, values, *, limit, outline=None, fmt="{:.0f}"):
    image = ax.imshow(np.ma.masked_invalid(values), cmap=style.C_MAP_CMAP, norm=TwoSlopeNorm(0, -limit, limit),
                      aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        if not np.isfinite(value):
            ax.text(j, i, "–", ha="center", va="center", fontsize=style.C_MAP_FONT, color=style.MEDIAN_COLOR)
            continue
        dark = abs(value) > 0.62 * limit
        ax.text(j, i, fmt.format(value), ha="center", va="center", fontsize=style.C_MAP_FONT,
                color="white" if dark else "black")
    for i, j in outline or ():
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, lw=1.0, ec=style.C_BEST_EDGE, zorder=5))
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    return image


def strands_dataset_map(matrix, *, name, names=None):
    """C synthesis: dataset x ladder rung heatmap of the predictor-mean headroom share (%)."""
    if matrix is None or matrix.empty:
        return
    rungs = [r for _, group in RUNG_GROUPS for r in group if r in matrix.columns]
    if not set(rungs) & {ZERO_SHOT, HIDDEN, *(CELLS[c] for c in TRAINED)}:
        return
    data = matrix[rungs] * 100
    body = data.to_numpy(float)
    summary_rows = np.vstack([np.nanmean(body, axis=0), np.nanmedian(body, axis=0)])
    values = np.vstack([body, summary_rows])
    finite = np.abs(values[np.isfinite(values)])
    limit = float(np.quantile(finite, 0.98)) if finite.size else 1.0
    best = [(i, int(np.nanargmax(row))) for i, row in enumerate(body) if np.isfinite(row).any()]
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.35 + 0.165 * len(values))),
                           layout="constrained")
    image = _map_axes(ax, values, limit=limit, outline=best)
    datasets = [d for d, _ in data.index]
    tasks = [t for _, t in data.index]
    ylabels = [dataset_label(d, names) for d in datasets] + ["Mean (equal datasets)", "Median"]
    ax.set_yticks(range(len(values)), ylabels, fontsize=7)
    for tick, task in zip(ax.get_yticklabels(), tasks):
        tick.set_color(style.TASK_COLORS[task])
    for tick in ax.get_yticklabels()[len(datasets):]:
        tick.set_fontweight("bold")
    layout.task_rules(ax, tasks)
    ax.axhline(len(datasets) - 0.5, color=style.MEDIAN_COLOR, lw=0.8)
    ax.xaxis.tick_top()
    ax.set_xticks(range(len(rungs)), [RUNG_SHORT[r] for r in rungs], fontsize=7)
    for tick, rung in zip(ax.get_xticklabels(), rungs):
        tick.set_color(rung_color(rung) if rung != CELLS["lora_only"] else style.STRANDS_COLORS["head"])
    edge = 0
    for title, group in RUNG_GROUPS:
        present = [r for r in group if r in rungs]
        if not present:
            continue
        if edge:
            ax.axvline(edge - 0.5, color="white", lw=2.5)
        ax.annotate(title, ((edge + edge + len(present) - 1) / 2, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(0, 24), textcoords="offset points", ha="center", va="bottom", fontsize=7,
                    fontweight="bold", color=style.MEDIAN_COLOR)
        edge += len(present)
    bar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.01, extend="both")
    bar.set_label("Headroom share (%; > 0 = better than no text)", fontsize=7)
    bar.ax.tick_params(labelsize=7)
    caption = (
        "Rows: datasets (grouped by task; label colour = binary, multiclass or regression) and, below the rule, "
        "the equal-dataset mean and median over them; columns: the Strands ladder (zero-shot probabilities, "
        "B1 joint arm; <answer> layer-24 hidden vector, C1 PCA64; the three cross-fitted C2 cells) and the "
        "label-using references (TAR E5-small per-column PCA32 and joint PCA64; label-trained classifier on "
        f"E5-small, joint). Value: per-dataset mean over the seven predictors of the headroom share in percent. "
        f"{SHARE_TEXT}. Outlined: the highest column of each dataset row (descriptive). The diverging colour "
        "scale is centred at zero and saturates at the 98th percentile of absolute values; '–' = not in the "
        "exports.")
    yield fig, name, caption


def position_layer_map(pooled, *, name):
    """C synthesis: pooled headroom share (all datasets) of every C1 arm, view x position/layer."""
    if pooled is None or pooled.empty:
        return
    mean = pooled[pooled.model_id.eq(PREDICTOR_MEAN)].set_index("representation")
    columns = [("probabilities", None)] + [(p, layer) for p in POSITIONS for layer in (12, 24)] + [("plus", None)]

    def arm(view, column):
        position, layer = column
        if position == "probabilities":
            return f"decision/{view}/strands"
        if position == "plus":
            return f"hidden+decision/{view}/answer/L24/strands"
        return f"hidden/{view}/{position}/L{layer}"

    views = list(VIEW_LABELS)
    if not any(arm(v, c) in mean.index for v in views for c in columns[1:-1]):
        return
    values = np.full((len(views), len(columns)), np.nan)
    lows, highs, ns = values.copy(), values.copy(), set()
    for i, view in enumerate(views):
        for j, column in enumerate(columns):
            key = arm(view, column)
            if key in mean.index:
                row = mean.loc[key]
                values[i, j], lows[i, j], highs[i, j] = (100 * row.mean_headroom_share, 100 * row.share_ci_low,
                                                          100 * row.share_ci_high)
                ns.add(int(row.datasets))
    limit = float(np.nanmax(np.abs(np.r_[values.ravel(), lows.ravel(), highs.ravel()]))) or 1.0
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, 2.3), layout="constrained")
    image = _map_axes(ax, values, limit=limit, fmt="{:.1f}")
    for (i, j), low in np.ndenumerate(lows):
        if np.isfinite(low):
            dark = abs(values[i, j]) > 0.62 * limit
            ax.text(j, i + 0.28, f"[{low:.1f}, {highs[i, j]:.1f}]", ha="center", va="center", fontsize=7,
                    color="white" if dark else style.MEDIAN_COLOR)
    labels = ["B1"] + [f"L{layer}" for _, layer in columns[1:-1]] + ["C1b"]
    ax.xaxis.tick_top()
    ax.set_xticks(range(len(columns)), labels, fontsize=7)
    headers = [(0, "Strands'\nprobabilities"), *((1.5 + 2 * k, f"{POSITION_LABELS[p]}\n(hidden state)")
                                                 for k, p in enumerate(POSITIONS)), (7, "<answer> L24\n+ probabilities")]
    for x_, text in headers:
        ax.annotate(text, (x_, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 13), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7, fontweight="bold",
                    color=style.STRANDS_COLORS["head"] if "hidden" in text else style.STRANDS_COLORS["zero_shot"])
    ax.set_yticks(range(len(views)), [VIEW_TITLES[v].replace(" (", "\n(") for v in views], fontsize=7)
    for edge in (0.5, 2.5, 4.5, 6.5):
        ax.axvline(edge, color="white", lw=2.5)
    ax.axhline(0.5, color="white", lw=2.5)
    bar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.01)
    bar.set_label("Headroom share (%)", fontsize=7)
    bar.ax.tick_params(labelsize=7)
    n = "/".join(str(v) for v in sorted(ns))
    caption = (
        "Pooled over all task families: for each view (rows) and each C1 arm (columns: Strands' own "
        "probabilities of that view, B1 arm; the hidden state at the end of the state text, the end of the "
        "question and the <answer> token, each at layers 12 and 24; and the <answer> layer-24 vector together "
        "with the probabilities, C1b), the equal-dataset mean over "
        f"{n} datasets of the per-dataset mean over the seven predictors of the headroom share in percent, with "
        f"its {CI_TEXT} in brackets. {SHARE_TEXT}. Diverging colour scale centred at zero.")
    yield fig, name, caption


def label_gain_scatter(increments, *, name, names=None):
    """C synthesis: does training recover what the hidden state already holds? Per dataset,
    (a) head-only minus zero-shot against hidden vector minus zero-shot; (b) LoRA + head minus
    zero-shot against head-only minus zero-shot; headroom-share percentage points."""
    if increments is None or increments.empty:
        return
    panels = (("hidden_vs_zero", "head_vs_zero", "a  Does head training recover the unread information?",
               "<answer> L24 vector − zero-shot (pp)", "Head only − zero-shot (pp)"),
              ("head_vs_zero", "lora_head_vs_zero", "b  What does training the torso add?",
               "Head only − zero-shot (pp)", "LoRA + head − zero-shot (pp)"))
    usable = [p for p in panels if increments[[p[0], p[1]]].notna().all(axis=1).any()]
    if not usable:
        return
    fig, axes = plt.subplots(1, 2, figsize=(style.WIDTH_FULL, 3.3), layout="constrained")
    for ax, (xcol, ycol, title, xlabel, ylabel) in zip(axes, panels):
        data = increments.dropna(subset=[xcol, ycol])
        ax.set_title(title, fontsize=8)
        if data.empty:
            _no_data(ax)
            continue
        x, y = 100 * data[xcol].to_numpy(float), 100 * data[ycol].to_numpy(float)
        low, high = min(x.min(), y.min(), 0), max(x.max(), y.max(), 0)
        pad = 0.08 * (high - low or 1)
        lims = (low - pad, high + pad)
        ax.fill_between(lims, lims, [lims[1]] * 2, color=style.STRANDS_COLORS["lora"], alpha=0.12, lw=0, zorder=0)
        ax.plot(lims, lims, color=style.MEDIAN_COLOR, lw=0.7, ls="--", zorder=1)
        ax.axhline(0, color=style.GRID_COLOR, lw=0.7, zorder=0)
        ax.axvline(0, color=style.GRID_COLOR, lw=0.7, zorder=0)
        for task, part in data.groupby("task_type"):
            ax.scatter(100 * part[xcol], 100 * part[ycol], s=20, color=style.TASK_COLORS[task], edgecolors="white",
                       linewidths=0.4, zorder=3)
        extreme = np.argsort(-np.abs(y - x))[:2]
        for k in extreme:
            ax.annotate(dataset_label(data.dataset_id.iloc[k], names), (x[k], y[k]), xytext=(3, 3),
                        textcoords="offset points", fontsize=7, color=style.MEDIAN_COLOR)
        above = int((y > x).sum())
        ax.text(0.97, 0.03, f"above identity: {above} of {len(x)} datasets", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=7, color=style.MEDIAN_COLOR)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(xlabel, fontsize=7.5)
        ax.set_ylabel(ylabel, fontsize=7.5)
        ax.tick_params(labelsize=7)
    fig.legend(handles=layout.task_handles(marker=True), loc="outside lower center", ncol=3, frameon=False,
               fontsize=7)
    caption = (
        "One point per dataset (colour = task type). Axes are differences of headroom shares in percentage "
        "points (pp) of the no-text headroom between two Strands arms on the joint question, each the "
        "per-dataset mean over the seven predictors of the five-fold mean: (a) the label-free <answer> "
        "layer-24 hidden vector (C1, PCA64) minus zero-shot probabilities (x) against the head-only C2 cell "
        "minus zero-shot (y); (b) head only minus zero-shot (x) against LoRA + head minus zero-shot (y). "
        f"{SHARE_TEXT}. Dashed line: identity (shaded: above it); the two datasets furthest from it are named.")
    yield fig, name, caption


# ----------------------------------------------------------------------------- C0 pilots


def c0_pilot_evidence(receipts, histories, hidden=None, *, name, names=None):
    """C0: training pilots (validation loss per epoch and part, throughput, peak GPU memory against
    the longest training prompt) and the hidden-state pilots' engine difference."""
    if receipts is None or receipts.empty:
        return
    tasks = layout.TASK_ORDER
    cells = TRAINED
    fig = plt.figure(figsize=(style.WIDTH_FULL, 4.7), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=(1, 1.05))
    top = [fig.add_subplot(grid[0, i]) for i in range(3)]
    bottom = [fig.add_subplot(grid[1, i]) for i in range(3)]
    for letter, ax, task in zip("abc", top, tasks):
        rows = receipts[receipts.task_type.eq(task)]
        dataset = rows.dataset_id.iloc[0] if not rows.empty else None
        title = layout.TASK_LABELS[task] + (f"\n{dataset_label(dataset, names)}" if dataset else "")
        ax.set_title(f"{letter}  {title}", fontsize=8, linespacing=1.1)
        data = histories[histories.task_type.eq(task)] if histories is not None and not histories.empty else None
        if data is None or data.empty:
            _no_data(ax, "no pilot bundle on this machine")
            continue
        for (cell, part), frame in data.groupby(["cell", "part"]):
            frame = frame.sort_values("epoch")
            color = CELL_COLORS[cell]
            ax.plot(frame.epoch + (0.04 if cell == "lora_head" else -0.04 if cell == "head_only" else 0),
                    frame.validation_loss, color=color, lw=1.2, ls=style.C_PART_LINES.get(int(part), "-"), zorder=2)
            for _, point in frame.iterrows():
                ax.plot(point.epoch + (0.04 if cell == "lora_head" else -0.04 if cell == "head_only" else 0),
                        point.validation_loss, ls="none", marker="o", ms=4,
                        mfc=color if point.selected else "white", mec=style.STRANDS_COLORS["lora_head"]
                        if cell == "lora_only" else "black", mew=0.5, zorder=3)
        epochs = sorted(data.epoch.unique())
        ax.set_xticks(epochs, [f"epoch {e}" for e in epochs], fontsize=7)
        ax.set_xlim(min(epochs) - 0.35, max(epochs) + 0.35)
        ax.tick_params(axis="y", labelsize=7)
        layout.light_grid(ax, "y")
    top[0].set_ylabel("Validation loss (lower = better)", fontsize=7.5)
    # d: throughput (horizontal bars, one group per task; '–' = no receipt)
    ax = bottom[0]
    height = 0.27
    for k, cell in enumerate(cells):
        for t, task in enumerate(tasks):
            row = receipts[receipts.task_type.eq(task) & receipts.cell.eq(cell)]
            y = t + (k - 1) * height
            if row.empty:
                ax.text(0.1, y, "no receipt", ha="left", va="center", fontsize=7, color=style.MEDIAN_COLOR)
                continue
            ax.barh(y, row.examples_per_second.iloc[0], height * 0.9, color=CELL_COLORS[cell], ec="black", lw=0.4)
    ax.set_yticks(range(len(tasks)), [layout.TASK_LABELS[t] for t in tasks], fontsize=7)
    for tick, task in zip(ax.get_yticklabels(), tasks):
        tick.set_color(style.TASK_COLORS[task])
    ax.set_ylim(len(tasks) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Training examples per second", fontsize=7.5)
    ax.set_title("d  Training throughput", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    layout.light_grid(ax, "x")
    # e: memory against longest prompt
    ax = bottom[1]
    for _, row in receipts.iterrows():
        if not np.isfinite(row.peak_gpu_gib):
            continue
        ax.plot(row.max_train_tokens, row.peak_gpu_gib, ls="none", marker="o", ms=5, color=CELL_COLORS[row.cell],
                mec="black", mew=0.5, zorder=3)
    for task, part in receipts.groupby("task_type"):
        top_row = part.loc[part.peak_gpu_gib.idxmax()] if part.peak_gpu_gib.notna().any() else None
        if top_row is not None:
            ax.annotate(layout.TASK_LABELS[task], (top_row.max_train_tokens, top_row.peak_gpu_gib), xytext=(4, 4),
                        textcoords="offset points", fontsize=7, color=style.TASK_COLORS[task])
    ax.set_xlabel("Longest training prompt (tokens)", fontsize=7.5)
    ax.set_ylabel("Peak GPU memory (GiB)", fontsize=7.5)
    ax.set_title("e  Memory against prompt length", fontsize=8)
    ax.set_ylim(0, 1.18 * max(receipts.peak_gpu_gib.max(), 1))
    ax.set_xlim(0, 1.18 * max(receipts.max_train_tokens.max(), 1))
    ax.tick_params(labelsize=7)
    layout.light_grid(ax, "y")
    # f: hidden-state pilots
    ax = bottom[2]
    ax.set_title("f  Hidden-state pilots", fontsize=8)
    if hidden is None or hidden.empty or hidden.max_engine_difference.isna().all():
        _no_data(ax, "no hidden-state pilot receipt\non this machine")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.add_patch(Rectangle((0.04, 0.3), 0.92, 0.4, transform=ax.transAxes, fill=False, lw=0.6, ls="--",
                               ec=style.GRID_COLOR))
    else:
        data = hidden.dropna(subset=["max_engine_difference"]).reset_index(drop=True)
        ax.barh(range(len(data)), data.max_engine_difference, color=style.STRANDS_COLORS["hidden"], ec="black",
                lw=0.4)
        tolerance = data.probability_tolerance.dropna()
        right = float(data.max_engine_difference.max())
        if len(tolerance):
            ax.axvline(tolerance.iloc[0], color=style.WTL_COLORS["loss"], lw=1.0, ls="--")
            ax.text(tolerance.iloc[0], 0.02, "tolerance ", transform=ax.get_xaxis_transform(), ha="right",
                    va="bottom", fontsize=7, color=style.WTL_COLORS["loss"])
            right = max(right, float(tolerance.iloc[0]))
        ax.set_xlim(0, 1.1 * right)
        ax.set_yticks(range(len(data)), [dataset_label(d, names) for d in data.dataset_id], fontsize=7)
        ax.set_ylim(len(data) - 0.5, -0.5)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Max |Δ probability| vs engine", fontsize=7.5)
        ax.tick_params(labelsize=7)
    handles = [Patch(fc=CELL_COLORS[c], ec="black", lw=0.4, label=CELL_LABELS[c]) for c in cells]
    handles += [Line2D([], [], color=style.MEDIAN_COLOR, ls=style.C_PART_LINES[p], lw=1.2, label=f"part {p + 1}")
                for p in range(3)]
    handles += [Line2D([], [], ls="none", marker="o", ms=4, mfc=style.MEDIAN_COLOR, mec="black", mew=0.5,
                       label="selected epoch (filled)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=7, frameon=False, fontsize=7,
               handletextpad=0.4, columnspacing=0.9)
    caption = (
        "C0 qualification pilots on B200, as recorded by the receipts on this machine (not a signed review). "
        "a–c: validation loss after each training epoch for every cross-fit part (line style) of each trained "
        "C2 configuration (colour) on the smallest selected dataset of each task, outer fold 0, at most 256 "
        "training and 64 test rows; the filled marker is the epoch the fit keeps (lowest validation loss); "
        "loss scales differ by task (binary, multiclass and nine-level ordinal targets). d: training "
        "examples per second over all epochs and parts. e: peak allocated GPU memory of the pilot against the "
        "longest joint training prompt in its sample (coinciding configurations overlap). f: largest absolute "
        "difference between the saved-vector head and the publisher's engine on the hidden-state pilots (Fake Job "
        "Posting, Wine Review, Book Readability), with the 0.005 tolerance. 'No receipt' marks a pilot without a "
        "receipt here.")
    yield fig, name, caption

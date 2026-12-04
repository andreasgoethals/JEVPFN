"""Paper-story figures from measured receipts and the actual experiment plan."""

from __future__ import annotations

from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np

from decisionlift.reporting import layout, style
from decisionlift.reporting.decision_comparison import LABELS

VARIANTS = {
    "paraphrase": "Paraphrase",
    "irrelevant_context": "Unrelated context",
    "embedded_instruction": "Inserted instruction",
    "option_order": "Reversed options",
}
ENCODER_LABELS = {"e5_small_v2": "E5-small-v2", "e5_large_v2": "E5-large-v2",
                  "qwen3_embedding_0_6b": "Qwen3-Embedding-0.6B", "e5_small_v2_tar": "TAR E5-small-v2"}


def study_grid_figure(grid):
    """Four comparisons at A4 print width, with measured plan counts."""
    counts = grid.set_index("experiment")
    fig, axes = plt.subplots(2, 2, figsize=(style.WIDTH_FULL, 5.0))
    rows = [
        ("B1", "Decision features", "Selected extractors; per-column, joint or both.\nOne shared non-text reference; seven predictors."),
        ("B2", "Frozen embeddings", "Three pretrained encoders; seven predictors.\nPer-column PCA32 and joint PCA64."),
        ("B3", "Supervised TAR", "E5-small-v2 LoRA using training labels.\nSame seven predictors and two PCA recipes."),
        ("B4", "Native text systems", "TabSTAR v1.1, ConTextTab and AG-MM.\nText and structured inputs, end-to-end."),
    ]
    for ax, (phase, name, detail) in zip(axes.flat, rows):
        ax.set_axis_off()
        color, row = style.FAMILY_COLORS[phase], counts.loc[phase]
        ax.text(0, .9, f"Experiment {phase[-1]} · {name}", color=color, weight="bold", fontsize=9)
        ax.text(0, .68, detail, fontsize=8, va="top", linespacing=1.5)
        ax.text(0, .33, f"{row.configurations:,} configurations\n{row.outer_fits:,} outer predictor fits",
                fontsize=8, va="top", linespacing=1.5)
    fig.suptitle("Four comparisons on the same 18 datasets and five outer folds", fontsize=10)
    return fig, "study_map", (
        "Experiments 1–3 hold the downstream predictor fixed; Experiment 4 compares complete "
        "systems. PCA uses outer-training rows only; frozen embeddings additionally refit PCA "
        "inside binary threshold folds. TAR trains 90 shared fold-specific adapters, uses "
        "upstream early stopping and a fixed binary threshold, with no inner encoder refits. "
        "Counts precede capacity exclusions and exclude encoder preparation. Headline metrics "
        "are binary ROC-AUC, multiclass macro OvR ROC-AUC and regression R²."
    )


def _model_color(model_id):
    return style.DECISION_COLORS.get(model_id, style.EMBEDDING_COLORS.get(model_id, style.TEXT_COLOR))


def _label_color(model_id):
    """Legible label ink: the family's anchor hue (member hues can be too light for text)."""
    family = style.DECISION_FAMILY.get(model_id)
    return style.ARCHITECTURE_COLORS[family] if family else _model_color(model_id)


def _family_order(model_ids):
    """Decision models by family then size (`DECISION_FAMILY_ORDER`), then everything else."""
    rank = {m: i for i, m in enumerate(style.DECISION_FAMILY_ORDER)}
    return sorted(model_ids, key=lambda m: (rank.get(m, len(rank)), list(model_ids).index(m)))


def runtime_evidence_figure(table):
    """Qualification gates (a) beside the measured B200 footprint of each runtime (b, c)."""
    from matplotlib.patches import Patch

    gates = [("bounded_runtime", "Runtime contract"), ("known_answer", "Known answers"),
             ("robustness", "Input changes"), ("token_audit", "Exact tokens"),
             ("accepted", "Signed review")]
    table = table.set_index("model_id").loc[_family_order(list(table.model_id))].reset_index()
    names = [style.DECISION_SHORT.get(m, ENCODER_LABELS.get(m, LABELS.get(m, m))) for m in table.model_id]
    colors = [_model_color(m) for m in table.model_id]
    y = np.arange(len(table))
    fig, axes = plt.subplots(1, 3, figsize=(style.WIDTH_FULL, 4.6), sharey=True,
                             gridspec_kw={"width_ratios": [1.25, 1, 1.2]})
    ax = axes[0]
    for j, (column, _) in enumerate(gates):
        ax.scatter(np.full(len(table), j), y, marker="s", s=52,
                   color=[style.EVIDENCE_MARKS[s] for s in table[column]],
                   edgecolors=style.GRID_COLOR, linewidths=0.6)
    ax.set_xticks(range(len(gates)), [label for _, label in gates], fontsize=7, rotation=50,
                  ha="left", rotation_mode="anchor")
    ax.xaxis.tick_top()
    ax.set_xlim(-0.6, len(gates) - 0.4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_yticks(y, names, fontsize=7)
    ax.set_ylim(len(table) - 0.5, -0.5)
    ax.tick_params(length=0)
    for tick, model in zip(ax.get_yticklabels(), table.model_id):
        tick.set_color(_label_color(model))
    # Family groups: a rule between families, and between decision models and encoders.
    groups = [style.DECISION_FAMILY.get(m, "encoder") for m in table.model_id]
    rules = [i for i in range(1, len(groups)) if groups[i] != groups[i - 1]]
    # b Peak GPU memory: bars from zero in the family colour.
    ax = axes[1]
    memory = table.peak_gpu_gb.astype(float)
    ax.barh(y, memory.fillna(0), height=0.62, color=colors, linewidth=0)
    for i, value in enumerate(memory):
        if np.isfinite(value):
            ax.text(value + 2, i, f"{value:.0f}", va="center", fontsize=6.5, color=style.MEDIAN_COLOR)
    ax.set_xlim(0, np.nanmax(memory) * 1.2 if np.isfinite(memory).any() else 1)
    ax.set_xlabel("Peak GPU memory (GB)", fontsize=7)
    # c Load time and complete contract time on one seconds axis.
    ax = axes[2]
    load, total = table.load_seconds.astype(float), table.contract_seconds.astype(float)
    ax.hlines(y, load, total, color=colors, linewidth=1.4, alpha=0.5)
    ax.scatter(load, y, s=16, facecolors=style.BACKGROUND_COLOR, edgecolors=colors, linewidths=1.0, zorder=3)
    ax.scatter(total, y, s=18, color=colors, zorder=3, linewidths=0)
    ax.set_xlim(0, np.nanmax(total) * 1.12 if np.isfinite(total).any() else 1)
    ax.set_xlabel("Seconds: loading (○) to full contract (●)", fontsize=7)
    for panel in axes[1:]:
        layout.light_grid(panel)
        for i, kind in enumerate(table.kind):
            if kind == "hosted":
                panel.text(0.02, i, "hosted API, not measured", va="center", fontsize=6.5,
                           color=style.REMOVED_COLOR, transform=panel.get_yaxis_transform())
            elif kind == "encoder" and not np.isfinite(table[["peak_gpu_gb", "contract_seconds"]].iloc[i]).any():
                panel.text(0.02, i, "not recorded", va="center", fontsize=6.5,
                           color=style.REMOVED_COLOR, transform=panel.get_yaxis_transform())
    for panel in axes:
        for rule in rules:
            panel.axhline(rule - 0.5, color=style.GRID_COLOR, linewidth=0.8)
    axes[1].set_title("b  GPU memory", fontsize=8)
    axes[2].set_title("c  Load and run time", fontsize=8)
    axes[0].set_title("a  Qualification gates", fontsize=8)
    statuses = [s for s in ("observed", "review", "failed", "unknown", "not_applicable")
                if (table[[c for c, _ in gates]] == s).any().any()]
    status_labels = {"observed": "passed / recorded", "review": "pin differs or review pending",
                     "failed": "failed", "unknown": "no local receipt", "not_applicable": "not applicable"}
    evidence = [Patch(facecolor=style.EVIDENCE_MARKS[s], edgecolor=style.GRID_COLOR, label=status_labels[s])
                for s in statuses]
    providers = [m for m in table.model_id if m in style.DECISION_FAMILY]
    families = style.family_handles(providers)
    handles, ncols = layout.legend_rows(families, evidence, ncols=4)
    fig.legend(handles=handles, loc="outside lower center", ncols=ncols, fontsize=7, frameon=False,
               columnspacing=1.0)
    gpus = sorted({g for g in table.gpu_name.dropna()})
    open_models = table[table.kind.eq("open")]
    passed = int(open_models[[c for c, _ in gates]].eq("observed").all(axis=1).sum())
    return fig, "runtime_evidence", (
        f"Experiment 0 evidence for {len(providers)} decision models (grouped by architecture family; "
        "label and mark colour give the family, darker = larger) and three frozen encoders, read from "
        "locally held receipts. (a) Gates: bounded runtime contract on the pinned release, questions "
        "with known answers, controlled changes to real inputs, exact token counts of every frozen "
        f"request, and the signed extraction review; {passed} of {len(open_models)} open-weight models "
        "hold all five. Jev is a hosted model with a separate pilot. (b) Peak allocated GPU memory "
        "and (c) model loading time (open circle) and complete contract runtime (filled dot) of the "
        f"latest recorded contract, on one {', '.join(gpus) or 'recorded GPU'}."
    )
def _profile(ax, values, position, color):
    q05, q25, q50, q75, q95 = np.nanpercentile(values, [5, 25, 50, 75, 95])
    ax.hlines(position, q05, q95, color=color, linewidth=0.9)
    ax.add_patch(plt.Rectangle((q25, position - 0.3), q75 - q25, 0.6, facecolor=color,
                               alpha=0.25, edgecolor=color, linewidth=0.8))
    ax.vlines(q50, position - 0.3, position + 0.3, color=color, linewidth=1.6)


TASK_FEATURES = {
    "binary_classification": ((0, 1), "p(positive class)"),
    "multiclass_classification": ((0, 1), "normalized entropy\n(0 = all mass on one class)"),
    "regression": ((-4, 4), "expected direction\n(−4 lower … +4 higher)"),
}


def pilot_output_figures(shared):
    """Each model's main feature on identical inputs: does a model separate texts at all?"""
    if shared.empty:
        return
    providers = shared.attrs.get("providers") or [p for p in LABELS if p in set(shared.provider)]
    tasks = [t for t in layout.TASK_ORDER if t in set(shared.task_type)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(style.WIDTH_FULL, 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(0)
    for ax, task in zip(axes, tasks):
        part = shared[shared.task_type.eq(task)]
        for i, provider in enumerate(providers):
            values = part.loc[part.provider.eq(provider), "value"].to_numpy(float)
            color = style.DECISION_COLORS[provider]
            ax.scatter(values, i + rng.uniform(-0.22, 0.22, len(values)), s=3, color=color,
                       alpha=0.35, linewidths=0, zorder=1)
            _profile(ax, values, i, color)
        limits, label = TASK_FEATURES[task]
        pad = 0.03 * (limits[1] - limits[0])
        ax.set_xlim(limits[0] - pad, limits[1] + pad)
        if task == "regression":
            ax.axvline(0, color=style.GRID_COLOR, linewidth=1)
        ax.set_xlabel(label, fontsize=7)
        ax.set_title(f"{layout.TASK_LABELS[task]} · {part.input.nunique()} inputs", fontsize=8,
                     color=style.TASK_COLORS[task])
        layout.light_grid(ax)
    axes[0].set_yticks(range(len(providers)), [LABELS[p] for p in providers], fontsize=7)
    axes[0].set_ylim(len(providers) - 0.5, -0.5)
    axes[0].tick_params(axis="y", length=0)
    for tick, provider in zip(axes[0].get_yticklabels(), providers):
        tick.set_color(style.DECISION_COLORS[provider])
    yield fig, "decision_output_profiles", (
        "Main decision feature returned by each model for the same label-blind Experiment 0 pilot inputs "
        "(identical semantic requests across selected models at their pinned versions; per-column "
        "and joint requests from all 18 datasets). Boxes span p25–p75 with the median; lines span "
        "p5–p95; points are individual inputs. A narrow profile means a model returns similar "
        "values whatever the text; differences in location reflect each model's own framing and "
        "calibration. No target value is read."
    )


def pilot_agreement_figure(agreement):
    """Pairwise agreement between models on identical inputs, one matrix per task."""
    if not agreement:
        return
    tasks = [t for t in layout.TASK_ORDER if t in agreement]
    providers = list(next(iter(agreement.values()))[0].index)
    short = [style.DECISION_SHORT.get(p, p) for p in providers]
    fig, axes = plt.subplots(1, len(tasks), figsize=(style.WIDTH_FULL, 3.5), sharey=True)
    axes = np.atleast_1d(axes)
    cmap = plt.get_cmap(style.AGREEMENT_DIVERGING)
    # Cell values stay legible (7 pt) only for small rosters; larger ones are tabulated.
    annotate = len(providers) <= 8
    for ax, task in zip(axes, tasks):
        matrix, n = agreement[task]
        # Strict lower triangle, without its empty first row and last column.
        values = matrix.loc[providers[1:], providers[:-1]].to_numpy(float)
        mask = np.triu(np.ones_like(values, dtype=bool), k=1)
        image = ax.imshow(np.ma.masked_array(values, mask), cmap=cmap, vmin=-1, vmax=1)
        for (i, j), value in np.ndenumerate(values):
            if annotate and i >= j and np.isfinite(value):
                ax.text(j, i, f"{value:.2f}".replace("0.", ".").replace("-.", "−."),
                        ha="center", va="center", fontsize=7,
                        color=style.BACKGROUND_COLOR if abs(value) > 0.6 else style.TEXT_COLOR)
        ax.set_xticks(range(len(providers) - 1), short[:-1], rotation=90, fontsize=7)
        ax.set_yticks(range(len(providers) - 1), short[1:], fontsize=7)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        measure = "same top class" if task == "multiclass_classification" else "Spearman ρ"
        ax.set_title(f"{layout.TASK_LABELS[task]}\n{measure} · {n} inputs", fontsize=8,
                     color=style.TASK_COLORS[task])
        for tick, provider in zip(ax.get_xticklabels(), providers[:-1]):
            tick.set_color(style.DECISION_COLORS[provider])
    for tick, provider in zip(axes[0].get_yticklabels(), providers[1:]):
        tick.set_color(style.DECISION_COLORS[provider])
    fig.colorbar(image, ax=list(axes), shrink=0.8, pad=0.015, label="Spearman ρ, or share with the same top class")
    yield fig, "decision_model_agreement", (
        "Agreement between every pair of decision models on the identical pilot inputs of the "
        "previous figure. Binary and regression: Spearman rank correlation of the main feature "
        "(1 = same ordering of texts). Multiclass: share of inputs on which both models give the "
        "highest probability to the same class (chance is roughly 1/K). Panel titles give the number "
        f"of inputs; exact values are in the accompanying table. Coefficients from as few as {min(n for _, n in agreement.values())} inputs are "
        "imprecise. Low agreement means the models would hand the predictor different information; "
        "it does not say which is correct."
    )


def _historical_label(row, configured):
    """Use a familiar short name only for a release identified by its own receipt."""
    provider = row.provider
    model = row.get("recorded_model")
    revision = row.get("recorded_revision")
    model = model if isinstance(model, str) else ""
    revision = revision if isinstance(revision, str) else ""
    if provider == "jev":
        if model.lower().startswith("jev-"):
            return f"Jev {model[4:]}"
        if not model or model.lower() == "jev":
            return f"Jev {revision}" if revision else "Jev (release unknown)"
    if model and model == configured.get("model") and revision == configured.get("revision"):
        return LABELS.get(provider, model)
    name = model.rsplit("/", 1)[-1] or provider
    return f"{name} ({revision[:8] or 'release unknown'})"


def robustness_matrix_figure(changes):
    """One row per historical receipt so a provider's different releases stay distinct."""
    if changes.empty:
        return
    from matplotlib.colors import LinearSegmentedColormap

    from decisionlift.core.registry import load_catalog
    from decisionlift.core.utils.config import load_yaml

    names = {entry["id"]: entry["name"] for entry in load_catalog()["datasets"]}
    candidates = load_yaml("extractors")["candidates"]
    order = {provider: i for i, provider in enumerate(style.DECISION_FAMILY_ORDER)}
    receipts = sorted(changes.groupby(["provider", "source_sha256"], sort=False),
                      key=lambda item: (order.get(item[0][0], len(order)), *item[0]))
    per_provider = changes.groupby("provider").source_sha256.nunique()
    datasets = list(dict.fromkeys(changes.dataset_id))
    tasks = {"BIN_": "binary_classification", "MUL_": "multiclass_classification",
             "REG_": "regression"}
    columns = [(d, v) for d in datasets for v in VARIANTS
               if ((changes.dataset_id == d) & (changes.variant == v)).any()]
    values = np.full((len(receipts), len(columns)), np.nan)
    flipped = np.zeros_like(values, dtype=bool)
    labels = []
    for i, ((provider, source), frame) in enumerate(receipts):
        label = _historical_label(frame.iloc[0], candidates.get(provider, {}))
        if per_provider[provider] > 1:
            label += f" · {source[:8]}"
        labels.append(label)
        if frame.duplicated(["dataset_id", "variant"]).any():
            raise ValueError("Duplicate dataset and variant in a historical Experiment 0 receipt")
        for record in frame[frame.variant.isin(VARIANTS)].itertuples():
            j = columns.index((record.dataset_id, record.variant))
            values[i, j] = record.total_variation_from_base
            flipped[i, j] = not record.same_top_option
    cmap = LinearSegmentedColormap.from_list("tv", [style.BACKGROUND_COLOR, style.WINDOW_COLOR])
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, 3.9))
    ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=0, vmax=0.6, aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        if np.isfinite(value):
            ax.text(j, i, f"{value:.2f}" + ("*" if flipped[i, j] else ""), ha="center",
                    va="center", fontsize=7, weight="bold" if flipped[i, j] else "normal",
                    color=style.BACKGROUND_COLOR if value > 0.4 else style.TEXT_COLOR)
    short = {"paraphrase": "Paraphrase", "irrelevant_context": "Unrelated\ncontext",
             "embedded_instruction": "Inserted\ninstruction", "option_order": "Reversed\noptions"}
    ax.set_xticks(range(len(columns)), [short[v] for _, v in columns], fontsize=7)
    ax.set_yticks(range(len(receipts)), labels, fontsize=7)
    for tick, ((provider, _), _) in zip(ax.get_yticklabels(), receipts):
        tick.set_color(_label_color(provider))
    families = [style.DECISION_FAMILY.get(provider) for (provider, _), _ in receipts]
    for i in range(1, len(families)):
        if families[i] != families[i - 1]:
            ax.axhline(i - 0.5, color=style.BACKGROUND_COLOR, linewidth=2.5)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    start = 0
    for dataset in datasets:
        width = sum(d == dataset for d, _ in columns)
        task = tasks[dataset[:4]]
        ax.text(start + (width - 1) / 2, -0.85, f"{layout.TASK_LABELS[task]} · {names.get(dataset, dataset)}",
                ha="center", va="bottom", fontsize=7, color=style.TASK_COLORS[task], weight="bold")
        if start:
            ax.axvline(start - 0.5, color=style.BACKGROUND_COLOR, linewidth=3)
        start += width
    ax.set_ylim(len(receipts) - 0.5, -1.2)
    yield fig, "historical_0a_robustness", (
        "Historical Experiment 0 qualification probes on one deterministically selected input per task. "
        "Each row identifies the model in a dated receipt; rows are grouped by architecture family "
        "(label colour, white gaps between families). Cells give total variation between "
        "the original and modified probability vectors (0 = identical, 1 = disjoint). An asterisk "
        "marks a changed top answer. The reversed multiclass options are realigned to their "
        "original identities. Shading grows from white (0) to dark red (0.6 or more). The separate A2 study measures sensitivity across sampled inputs."
    )


def prompt_sensitivity_figures(table):
    """One row: distribution change per task, then the regression direction change."""
    if table.empty:
        return
    from matplotlib.lines import Line2D

    from decisionlift.core.registry import load_catalog

    names = {entry["id"]: entry["name"] for entry in load_catalog()["datasets"]}
    tasks = {"BIN_": "binary_classification", "MUL_": "multiclass_classification",
             "REG_": "regression"}
    for (provider, identity), frame in table.groupby(["provider", "source_sha256"], sort=False):
        datasets = frame.dataset_id.drop_duplicates().tolist()
        fig, axes = plt.subplots(1, len(datasets) + 1, figsize=(style.WIDTH_FULL, 2.3),
                                 sharey=True)
        rows = list(VARIANTS)
        for ax, dataset in zip(axes, datasets):
            part = frame[frame.dataset_id.eq(dataset) & frame.variant.ne("base")]
            task = tasks[dataset[:4]]
            positions = [rows.index(v) for v in part.variant]
            ax.hlines(positions, 0, part.total_variation_from_base, color=style.GRID_COLOR,
                      linewidth=2)
            for pos, row in zip(positions, part.itertuples()):
                ax.scatter(row.total_variation_from_base, pos, s=24, zorder=3,
                           marker="o" if row.same_top_option else "X",
                           color=style.TASK_COLORS[task])
            for pos, variant in enumerate(rows):
                if variant not in set(part.variant):
                    ax.text(0.03, pos, "n/a", fontsize=7, color=style.REMOVED_COLOR,
                            va="center")
            ax.set(xlim=(-0.03, 1.03), xlabel="Total variation")
            ax.set_title(f"{fill(names.get(dataset, dataset), 22)}", fontsize=8,
                         color=style.TASK_COLORS[task])
            layout.light_grid(ax)
        ax = axes[-1]
        regression = frame[frame.expected_direction_change.notna() & frame.variant.ne("base")]
        positions = [rows.index(v) for v in regression.variant]
        ax.axvline(0, color=style.GRID_COLOR)
        ax.hlines(positions, 0, regression.expected_direction_change, color=style.GRID_COLOR,
                  linewidth=2)
        ax.scatter(regression.expected_direction_change, positions, s=24, zorder=3,
                   color=style.TASK_COLORS["regression"])
        bound = max(0.1, float(regression.expected_direction_change.abs().max()) * 1.3)
        ax.set(xlim=(-bound, bound), xlabel="Δ expected direction")
        ax.set_title("Regression direction", fontsize=8, color=style.TASK_COLORS["regression"])
        layout.light_grid(ax)
        axes[0].set_yticks(range(len(rows)), list(VARIANTS.values()), fontsize=7)
        axes[0].set_ylim(len(rows) - 0.5, -0.5)
        axes[0].tick_params(axis="y", length=0)
        handles = [Line2D([], [], linestyle="none", marker="o", markersize=4,
                          color=style.MEDIAN_COLOR, label="Same top option"),
                   Line2D([], [], linestyle="none", marker="X", markersize=5,
                          color=style.MEDIAN_COLOR, label="Changed top option")]
        fig.legend(handles=handles, loc="outside upper center", ncols=2, fontsize=7,
                   frameon=False)
        yield fig, f"prompt_sensitivity_{provider}_{identity[:8]}", (
            f"{LABELS[provider]} outputs on one deterministically selected real input per task, "
            f"recorded {str(frame.created_utc.iloc[0])[:10]}, under four interventions that should "
            "not change the answer. Total variation compares the aligned probability vector with "
            "the unmodified request (0 identical, 1 disjoint); option reversal applies only to "
            "multiclass and is mapped back to semantic classes. The right panel gives the change "
            "in regression expected direction (rubric units). Selected probes are not a population "
            f"estimate; receipt SHA-256 {identity[:12]}."
        )


def regression_information_figures(cases):
    """Full nine-level distributions, with their expectation and variance beside each row."""
    if cases.empty:
        return
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list(
        "probability", [style.BACKGROUND_COLOR, style.TASK_COLORS["regression"]])
    for (provider, identity), part in cases.groupby(["provider", "source_sha256"], sort=False):
        variants = [p.split("__")[-1] for p in part.probe]
        values = np.array(part.probabilities.tolist())
        fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, 0.75 + 0.36 * len(part)))
        ax.imshow(values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for (i, j), value in np.ndenumerate(values):
            if value >= 0.01:
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7,
                        color=style.BACKGROUND_COLOR if value >= 0.6 else style.TEXT_COLOR)
        for i, row in enumerate(part.itertuples()):
            ax.text(9.1, i, f"E = {row.mean:+.2f}   Var = {row.variance:.2f}", va="center",
                    fontsize=7)
        ax.set_xticks(range(9), [f"{r:+d}" if r else "0" for r in range(-4, 5)], fontsize=7)
        ax.set_yticks(range(len(part)),
                      ["Original" if v == "base" else VARIANTS[v] for v in variants], fontsize=7)
        ax.set_xlim(-0.5, 8.5)
        ax.tick_params(length=0)
        ax.set_xlabel("Directional evidence level")
        yield fig, f"regression_information_{provider}_{identity[:8]}", (
            f"Complete nine-level {LABELS[provider]} distributions for the selected real "
            "regression input and its diagnostic variants, with the probability-weighted mean "
            "(E, the main feature) and variance in rubric units. Probabilities below 0.01 are not "
            "printed. Levels are evidence strengths, not target units; these cases do not "
            "establish a population pattern or calibration."
        )

"""Cross-study overview figures for `general/4_synthesis` (no letter-synthesis panels redrawn)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.visualize import layout, style

ARM_COLORS = {
    "Decision, median model (both)": style.MODE_COLORS["both"],
    "Decision + E5, median model": style.MODE_COLORS["both"],
    "Frozen E5-small, per-column PCA32": style.EMBEDDING_COLORS["e5_small_v2"],
    "Label-trained classifier (E5-small)": style.PROBE_COLOR,
    "TAR E5-small, per-column PCA32": style.TAR_COLOR,
    "Strands LoRA + head (C2)": style.STRANDS_COLORS["lora_head"],
}
SCOPES = (("pooled", "Headroom-normalised gain\n(across tasks)"),
          ("normalized", "Normalised score, 0–1\n(across tasks)"),
          ("classification", "ΔAUC, classification"), ("regression", "ΔR², regression"))
GLANCE_TITLES = {"pooled": "All datasets", "normalized": "Normalised score",
                 "classification": "Classification", "regression": "Regression"}
#: Reference arm of the normalised scope, drawn as a vertical line (the gain panels draw 0).
NO_TEXT = "No text (same predictor)"


def study_at_a_glance(table):
    """Mean (circle, 95% CI) and median (diamond) per arm: pooled normalised gain, the pooled
    MulTaBench-style normalised score (when fold tables exist) and raw gains per task family in
    separate panels with separate axes."""
    arms = [a for a in dict.fromkeys(table.arm) if a != NO_TEXT]
    if not arms:
        return None
    scopes = [s for s in SCOPES if s[0] in set(table.scope)]
    fig, axes = plt.subplots(1, len(scopes), figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.3 + 0.32 * len(arms))),
                             sharey=True, squeeze=False, layout="constrained")
    axes = axes[0]
    y = np.arange(len(arms))
    for letter, ax, (scope, label) in zip("abcd", axes, scopes):
        ax.set_title(f"{letter}  " + GLANCE_TITLES.get(scope, scope), fontsize=8)
        part = table[table.scope.eq(scope)]
        for i, arm in enumerate(arms):
            color = ARM_COLORS.get(arm, style.MEDIAN_COLOR)
            hollow = arm.startswith("Decision + E5")
            for statistic, offset, marker in (("mean", -0.13, "o"), ("median", 0.13, "D")):
                row = part[part.arm.eq(arm) & part.statistic.eq(statistic)]
                if row.empty:
                    continue
                row = row.iloc[0]
                if np.isfinite(row.low) and np.isfinite(row.high):
                    ax.hlines(i + offset, row.low, row.high, color=color, linewidth=1)
                ax.scatter(row.estimate, i + offset, marker=marker, s=18, zorder=3,
                           facecolors="none" if hollow else color, edgecolors=color, linewidths=0.9)
        reference = part[part.arm.eq(NO_TEXT) & part.statistic.eq("mean")]
        if scope == "normalized":
            if not reference.empty:
                ax.axvline(reference.estimate.iloc[0], color=style.NON_TEXT_COLOR, linewidth=0.8, zorder=0)
            ax.set_xlim(-0.02, 1.02)
        else:
            ax.axvline(0, color=style.NON_TEXT_COLOR, linewidth=0.8, zorder=0)
        n_min, n_max = int(part.datasets.min()), int(part.datasets.max())
        n = str(n_max) if n_min == n_max else f"{n_min}–{n_max}"
        low_k, high_k = int(part.predictors.min()), int(part.get("predictors_max", part.predictors).max())
        k = str(high_k) if low_k == high_k else f"{low_k}–{high_k}"
        ax.set_xlabel(f"{label}\n{n} datasets · {k} predictors", fontsize=7)
        layout.light_grid(ax)
    axes[0].set_yticks(y, arms, fontsize=7)
    axes[0].set_ylim(len(arms) - 0.5, -0.5)
    axes[0].tick_params(axis="y", length=0)
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=4, color=style.MEDIAN_COLOR,
                      label="mean, dataset-bootstrap 95% CI"),
               Line2D([], [], linestyle="none", marker="D", markersize=4, color=style.MEDIAN_COLOR,
                      label="median (CI on the pooled panels)"),
               Line2D([], [], color=style.NON_TEXT_COLOR, label="no text (same predictor)")]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, fontsize=7, frameon=False)
    p_min = int(table.predictors.min())
    p_max = int(table.get("predictors_max", table.predictors).max())
    predictors = str(p_max) if p_min == p_max else f"{p_min}–{p_max}"
    normalized = ("normalized" in set(table.scope))
    return fig, "study_at_a_glance", (
        "Gain of each prespecified arm over the same predictor without text. Per dataset, the "
        f"five-fold mean gain is averaged over the available predictors ({predictors}). The panel "
        "counts give the datasets contributing to each arm, with a range when coverage differs. Circles give the "
        "equal-dataset mean with a dataset-bootstrap 95% percentile interval (2,000 resamples), "
        "diamonds the median (interval on the pooled panels only). Left: headroom-normalised gain "
        "(gain divided by 1 − baseline score), pooled over all datasets. "
        + ("Second: MulTaBench-style normalised score, per dataset and fold the headline score "
           "(negative R² clipped at 0) min-max normalised across every predictor x arm shown plus the "
           "no-text baseline (grey line: its mean), averaged over predictors; relative to this "
           "comparison set. " if normalized else "")
        + "Right: raw gains within each task family (binary and multiclass ROC-AUC; regression R²), "
        "never averaged across families. Decision rows use the per-dataset median over the selected decision "
        "models; the Strands row is the prespecified LoRA + head cell, not a selected best arm."
    )


def confirmatory_forest(results):
    """Declared confirmatory contrasts: estimate with 95% CI, Holm-adjusted p and the
    Bayesian signed-rank posterior (left / ROPE / right) as a bar in the margin.

    ``results`` columns: contrast, estimate, low, high, p_holm, p_left, p_rope, p_right.
    """
    if results is None or results.empty:
        return None
    data = results.reset_index(drop=True)
    y = np.arange(len(data))
    fig, (ax, p_axis, bar) = plt.subplots(
        1, 3, figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.2 + 0.3 * len(data))),
        sharey=True, layout="constrained", gridspec_kw={"width_ratios": [2.2, 0.55, 1]})
    p_axis.set_axis_off()
    p_axis.set_title("Holm p", fontsize=7)
    significant = data.p_holm.lt(0.05)
    for i, row in data.iterrows():
        color = style.CD_SIGNIFICANT_COLOR if significant[i] else style.MEDIAN_COLOR
        ax.hlines(i, row.low, row.high, color=color, linewidth=1)
        ax.scatter(row.estimate, i, s=18, color=color, marker="D" if significant[i] else "o", zorder=3)
        if "mean_low" in data:
            ax.hlines(i + 0.22, row.mean_low, row.mean_high, color=style.NON_TEXT_COLOR, linewidth=0.7)
            ax.scatter(row["mean"], i + 0.22, s=13, edgecolors=style.NON_TEXT_COLOR, facecolors="none",
                       linewidths=0.8, zorder=3)
        p_axis.text(0.5, i, f"{row.p_holm:.3f}", transform=p_axis.get_yaxis_transform(),
                    fontsize=6.5, va="center", ha="center", color=color)
    ax.axvline(0, color=style.NON_TEXT_COLOR, linewidth=0.8)
    labels = []
    for contrast in data.contrast:
        predictor, sep, comparison = contrast.partition(": ")
        labels.append(f"{style.PREDICTOR_LABELS.get(predictor, predictor)} · {comparison}" if sep else contrast)
    ax.set_yticks(y, labels, fontsize=7)
    ax.set_ylim(len(data) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    # Rules between predictors (contrasts are declared predictor by predictor).
    owners = [c.partition(": ")[0] for c in data.contrast]
    for i in range(1, len(owners)):
        if owners[i] != owners[i - 1]:
            for axis in (ax, bar):
                axis.axhline(i - 0.5, color=style.GRID_COLOR, linewidth=0.8)
    headroom = "score_type" in data and data.score_type.eq("headroom_normalised_gain").all()
    ax.set_xlabel("Difference in headroom-normalised gain" if headroom else "Paired effect", fontsize=7)
    layout.light_grid(ax)
    # The two ends of EFFECT_CMAP (BrBG): brown = second arm better, teal = first arm better.
    colors = ("#A6611A", style.MISSING_COLOR, "#018571")
    left = np.zeros(len(data))
    for column, color in zip(("p_left", "p_rope", "p_right"), colors):
        bar.barh(y, data[column], left=left, height=0.55, color=color)
        left += data[column].to_numpy(float)
    bar.set_xlim(0, 1)
    bar.set_xlabel("Posterior probability", fontsize=7)
    bar.tick_params(axis="y", length=0)
    fig.legend(handles=[Patch(color=colors[0], label="second arm better"), Patch(color=colors[1], label="ROPE"),
                        Patch(color=colors[2], label="first arm better")],
               loc="outside lower center", ncols=3, fontsize=7, frameon=False)
    ropes = data["rope"].dropna().unique() if "rope" in data else []
    rope = f" (±{ropes[0]:g})" if len(ropes) == 1 else ""
    count = f" across {int(data.datasets.iloc[0])} datasets" if "datasets" in data and data.datasets.nunique() == 1 else ""
    return fig, "confirmatory_family", (
        f"All {len(data)} prespecified comparisons{count}. Filled markers give the median paired dataset "
        "difference. Hollow circles give the paired mean where supplied. Positive values favour the first arm. Lines are 95% "
        "dataset-bootstrap percentile intervals. Red diamonds mark two-sided Wilcoxon tests with "
        "Holm-adjusted p < 0.05 across the full family. The bars give Bayesian signed-rank posterior "
        f"probabilities below, within and above the region of practical equivalence{rope}."
    )


# ------------------------------------------------------------------- study status (evidence map)

STAGES = (
    # group, stage, research question / role, owning notebook
    ("Preparation", "0", "Runtime qualification before extraction", "general/0"),
    ("Preparation", "FC", "Decision and encoder feature creation", "general/2_feature_creation"),
    ("RQ1 · Group A", "A0", "Gate: replay and geometry pilots", "A/A0"),
    ("RQ1 · Group A", "A1", "Outputs, confidence and agreement", "A/A1"),
    ("RQ1 · Group A", "A2", "Robustness to equivalent presentations", "A/A2"),
    ("RQ1 · Group A", "A3", "Geometry against frozen encoders", "A/A3"),
    ("RQ2 · Group B", "B0", "Gate: predictor contracts and full-fold profiles", "B/B0"),
    ("RQ2 · Group B", "B1", "Decision features in fixed predictors", "B/B1"),
    ("RQ2 · Group B", "B2", "Against frozen embeddings", "B/B2"),
    ("RQ2 · Group B", "B3", "Against label-trained TAR and classifiers", "B/B3"),
    ("RQ2 · Group B", "B4", "When decision features help", "B/B4"),
    ("RQ2 · Group B", "B5", "Amount of labelled training data", "B/B5"),
    ("RQ2 · Group B", "B6", "Native-text reference systems", "B/B6"),
    ("RQ2 · Group B", "21", "Confirmatory family: 21 primary contrasts", "general/4_synthesis"),
    ("RQ3 · Group C", "C0", "Gate: Strands hidden-state and training pilots", "C/C0"),
    ("RQ3 · Group C", "C1", "Strands hidden states", "C/C1"),
    ("RQ3 · Group C", "C2", "Strands learning from labels", "C/C2"),
)


def _read(reader):
    """Run one evidence reader; an unreadable source is shown as such, never as a result."""
    try:
        return reader()
    except Exception as error:  # noqa: BLE001 - reported in the status table, not hidden
        return "waiting", f"source not readable here ({type(error).__name__})"


def _export(exports, study):
    row = exports[exports.study.eq(study)]
    if row.empty:
        return "waiting", "no export registered"
    row = row.iloc[0]
    if str(row.status).startswith("verified"):
        if study == "A2":
            from src.data.loaders import load_catalog
            from src.data.selection import selected_entries
            from src.evaluation.benchmark_export import decision_roster
            from src.utils.config import load_yaml

            expected = {(entry["id"], provider) for entry in selected_entries(load_catalog(), load_yaml("B1"))
                        for provider in decision_roster()}
            sources = exports.attrs.get("frames", {}).get(study, {}).get("sources")
            observed = (set(sources[["dataset", "provider"]].itertuples(index=False, name=None))
                        if sources is not None and not sources.empty else set())
            complete = len(expected & observed)
            return ("verified" if expected and complete == len(expected) else "partial",
                    f"{complete}/{len(expected)} model–dataset runs in verified export")
        return "verified", f"verified export · {str(row.created_utc)[:10]}"
    if row.status == "awaiting_export":
        return "waiting", "awaiting result export"
    return "partial", str(row.status).replace("_", " ")


def study_status(exports=None):
    """One row per stage of the study with a status and the receipt behind it (no outcomes).

    Every status is read from the same local receipts the owning notebooks read: Experiment 0
    acceptance files, feature stores, A0 pilot records, result exports, B0 predictor contracts and
    profiles, C0 pilot receipts and the confirmatory-family state.
    """
    import pandas as pd

    from src.evaluation import study_audit

    exports = study_audit.export_status() if exports is None else exports

    def runtime():
        from src.evaluation.notebook_evidence import local_runtime_evidence

        evidence, _ = local_runtime_evidence()
        open_models = evidence[evidence.kind.eq("open")]
        accepted = int(open_models.accepted.eq("observed").sum())
        encoders = evidence[evidence.kind.eq("encoder")]
        hosted = evidence[evidence.kind.eq("hosted")]
        text = (f"{accepted}/{len(open_models)} open-weight models, "
                f"{int(encoders.accepted.eq('observed').sum())}/{len(encoders)} encoders accepted")
        if not hosted.empty and hosted.accepted.ne("observed").any():
            text += "; Jev in review"
        return ("verified" if accepted == len(open_models) else "partial"), text

    def features():
        spend = study_audit.jev_spend()
        store = study_audit.feature_store_status(partial={("jev", d) for d in spend.dataset_id})
        open_store = store[store.provider.ne("jev")]
        complete = open_store.groupby("provider").status.apply(lambda s: s.eq("observed").all())
        text = f"{int(complete.sum())}/{len(complete)} open-weight models complete"
        jev = store[store.provider.eq("jev")]
        if not jev.empty:
            text += f"; Jev {int(jev.status.eq('observed').sum())}/{len(jev)} views"
        return ("verified" if complete.all() else "partial"), text

    def a0():
        from src.utils import paths

        geometry = len(sorted(paths.results_dir("geometry_pilots", phase="A0").rglob("*.json")))
        replay = len(sorted(paths.phase_path("A0", "manifests", "robustness").rglob("*.json")))
        # A2 runs only after reviewed replay pilots, so a verified A2 export completes this gate.
        reviewed = _export(exports, "A2")[0] == "verified"
        status = ("verified" if geometry and replay and reviewed else "partial" if geometry or replay
                  else "waiting")
        return status, f"{replay} replay and {geometry} geometry pilot records held"

    def b0():
        from src.evaluation.benchmark_export import cohort_name
        from src.evaluation.notebook_study import predictor_evidence, profile_evidence

        cohort = cohort_name()
        predictors = predictor_evidence(cohort=cohort)
        profiles = profile_evidence(predictors, cohort=cohort)
        passed, required = int(profiles.passed.sum()), int(profiles.required.sum())
        contracts = int(predictors.contract_passed.sum())
        status = ("verified" if passed >= required and contracts == len(predictors)
                  else "partial" if passed or contracts else "waiting")
        return status, f"{contracts}/{len(predictors)} predictor contracts; {passed}/{required} profiles"

    def c0():
        training = study_audit.strands_qualification()
        hidden = study_audit.strands_hidden_qualification()
        passed = int(training["local receipt"].eq("passed").sum())
        held = int(hidden["local receipt"].ne("pending").sum())
        status = ("verified" if passed == len(training) and held == len(hidden)
                  else "partial" if passed or held else "waiting")
        return status, f"{passed}/{len(training)} training pilots; {held}/{len(hidden)} hidden-state pilots"

    def confirmatory():
        from src.evaluation import learner_scores

        result = learner_scores.run_confirmatory_family()
        if result["status"] == "compared":
            return "verified", "compared (Holm over all declared contrasts)"
        missing = [m.split("_")[0] for m in result.get("missing") or []]
        return "waiting", "waiting for " + ", ".join(missing) if missing else str(result["status"])

    readers = {"0": runtime, "FC": features, "A0": a0, "B0": b0, "C0": c0, "21": confirmatory}
    rows = []
    for group, stage, role, notebook in STAGES:
        status, evidence = _read(readers[stage]) if stage in readers else _export(exports, stage)
        rows.append({"group": group, "stage": stage, "role": role, "notebook": notebook,
                     "status": status, "evidence": evidence})
    return pd.DataFrame(rows)


def study_status_figure(status):
    """Evidence map: every stage of the study by research question, coloured by its status."""
    from matplotlib.patches import FancyBboxPatch

    data = status.reset_index(drop=True)
    groups = list(dict.fromkeys(data.group))
    # One label row per group plus one row per stage.
    positions, y = [], 0.0
    for group in groups:
        y += 1.25
        positions += [y + k for k in range(int(data.group.eq(group).sum()))]
        y += int(data.group.eq(group).sum())
    heads = []
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 0.6 + 0.19 * y)))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(y + 0.6, -0.2)
    index = 0
    for group in groups:
        part = data[data.group.eq(group)]
        top = positions[index] - 1.0
        heads.append(top)
        done = int(part.status.eq("verified").sum())
        ax.text(0.0, top, group, fontsize=8, weight="semibold", va="center", color=style.TEXT_COLOR)
        ax.text(1.0, top, f"{done} of {len(part)} stages complete", fontsize=7, va="center", ha="right",
                color=style.REMOVED_COLOR)
        ax.plot([0.0, 1.0], [top + 0.45, top + 0.45], color=style.GRID_COLOR, linewidth=0.6)
        for row in part.itertuples():
            pos = positions[index]
            color = style.STUDY_STATUS_COLORS[row.status]
            ax.add_patch(FancyBboxPatch((0.012, pos - 0.36), 0.055, 0.72, color=color,
                                        boxstyle="round,pad=0,rounding_size=0.15", linewidth=0,
                                        mutation_aspect=0.05))
            ink = style.BACKGROUND_COLOR if row.status in ("verified",) else style.TEXT_COLOR
            ax.text(0.0395, pos, row.stage, ha="center", va="center", fontsize=7, weight="semibold", color=ink)
            ax.text(0.085, pos, row.role, va="center", fontsize=7, color=style.TEXT_COLOR)
            ax.text(0.53, pos, row.evidence, va="center", fontsize=7,
                    color=style.TEXT_COLOR if row.status != "waiting" else style.REMOVED_COLOR)
            index += 1
    from matplotlib.patches import Patch

    present = [s for s in ("verified", "partial", "waiting") if s in set(data.status)]
    fig.legend(handles=[Patch(color=style.STUDY_STATUS_COLORS[s], label=style.STUDY_STATUS_LABELS[s])
                        for s in present], loc="outside lower center", ncols=len(present), fontsize=7,
               frameon=False)
    counts = data.status.value_counts()
    return fig, "study_status", (
        f"Status of the {len(data)} stages of the study, grouped by research question (RQ1 Group A, "
        "RQ2 Group B, RQ3 Group C) after the preparation stages. Each chip gives the stage and its "
        "status, read from the receipts the owning notebook reads: Experiment 0 acceptance files, "
        "feature stores, qualification pilot records, predictor contracts and profiles, verified "
        "result exports and the state of the confirmatory family; the right column states that "
        "receipt, and group headings count the complete stages. A0 counts as complete only with a "
        f"verified A2 export, which requires reviewed replay pilots. {int(counts.get('verified', 0))} stages are complete, "
        f"{int(counts.get('partial', 0))} partial or under review and {int(counts.get('waiting', 0))} "
        "waiting. No scientific outcome is shown."
    )

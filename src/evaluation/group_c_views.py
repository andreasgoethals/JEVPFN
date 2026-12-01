"""Group C report views: pure functions over the verified C1/C2 export tables.

Kept apart from `src.evaluation.group_c` so the export code, and with it the export's
analysis identity, is unchanged. Nothing here reads a store, fits a model or alters a
computation of the export; it regroups the exported per-dataset gains for the notebooks:

* raw gains are summarised WITHIN a task family (classification ΔAUC, regression ΔR²), never
  averaged across families (`group_b.summarize_by_family`);
* the "mean over predictors" row averages, per dataset and arm, the seven predictors' five-fold
  gains (only where every predictor of that arm is present), so its interval still resamples
  datasets;
* the C1 head-reproduction contract and the C2 fit diagnostics are exposed as tables for the
  study audit (`general/3_study_audit`).

References (Strands' own probabilities = B1 Strands arm, TAR, the B3 label-trained classifier)
are read from the Group C exports themselves, which carry those B arms on identical folds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation import group_b

PREDICTOR_MEAN = "predictor_mean"
ZERO_SHOT = "decision/joint/strands"
CELLS = {"zero_shot": ZERO_SHOT, "head_only": "adapted/joint/head_only",
         "lora_only": "adapted/joint/lora_only", "lora_head": "adapted/joint/lora_head"}
TAR = ("tar/e5_small_v2_tar/per_column32", "tar/e5_small_v2_tar/joint64")
PROBES = ("probe/e5_small_v2/joint", "probe/e5_large_v2/joint", "probe/qwen3_embedding_0_6b/joint")
#: The Strands ladder of C_synthesis: label-free first, then trained, then label-trained references.
LADDER = (ZERO_SHOT, "hidden/joint/answer/L24", CELLS["head_only"], CELLS["lora_only"],
          CELLS["lora_head"], *TAR, PROBES[0])
#: C2 cells as (LoRA trained, head trained).
FACTORIAL = {"zero_shot": (False, False), "head_only": (False, True), "lora_only": (True, False),
             "lora_head": (True, True)}


def predictor_average(gains: pd.DataFrame, *, predictors=None) -> pd.DataFrame:
    """Per dataset x arm: the mean over predictors of the five-fold raw gain and headroom share.

    Only dataset x arm cells holding every configured predictor enter, so a missing
    predictor never changes the average silently; the result has ``model_id = PREDICTOR_MEAN``.
    """
    if gains is None or gains.empty:
        return pd.DataFrame()
    keys = ["dataset_id", "task_type", "representation"]
    from src.evaluation.models import MAIN_MODELS

    expected = set(MAIN_MODELS if predictors is None else predictors)
    gains = gains[gains.model_id.isin(expected)]
    if gains.duplicated([*keys, "model_id"]).any():
        raise ValueError("Several gains for one predictor in a Group C cell")
    out = gains.groupby(keys, as_index=False).agg(
        raw_gain=("raw_gain", "mean"), headroom_share=("headroom_share", "mean"),
        predictors=("model_id", "nunique"), defined_shares=("headroom_share", "count"))
    out = out[out.predictors.eq(len(expected))].copy()
    out.loc[out.defined_shares.ne(len(expected)), "headroom_share"] = np.nan
    out = out.drop(columns="defined_shares")
    out["model_id"] = PREDICTOR_MEAN
    return out.reset_index(drop=True)


def with_average(gains: pd.DataFrame) -> pd.DataFrame:
    """Per-predictor gains plus the predictor-average rows."""
    if gains is None or gains.empty:
        return pd.DataFrame()
    return pd.concat([gains, predictor_average(gains)], ignore_index=True)


def overview(gains: pd.DataFrame) -> pd.DataFrame:
    """Equal-dataset summaries within each task family, per predictor and for the predictor mean.

    Works for the export's ``dataset_gains`` (arm minus no text) and ``contrasts`` (A minus B).
    """
    data = with_average(gains)
    return group_b.summarize_by_family(data) if not data.empty else pd.DataFrame()


def predictor_range(summary: pd.DataFrame, column: str = "mean_raw_gain") -> pd.DataFrame:
    """Per arm and task family: smallest and largest per-predictor equal-dataset value."""
    if summary is None or summary.empty:
        return pd.DataFrame()
    data = summary[summary.model_id.ne(PREDICTOR_MEAN)]
    return data.groupby(["representation", "task_family"], as_index=False).agg(
        low=(column, "min"), high=(column, "max"), predictors=("model_id", "nunique"))


def combined_gains(c1: dict, c2: dict) -> pd.DataFrame:
    """Union shared gains by dataset and predictor, requiring identical overlapping measurements."""
    parts = [frames["dataset_gains"] for frames in (c1, c2) if frames and not frames["dataset_gains"].empty]
    if not parts:
        return pd.DataFrame()
    combined = pd.concat(parts, ignore_index=True).drop_duplicates()
    keys = ["dataset_id", "task_type", "model_id", "representation"]
    if combined.duplicated(keys).any():
        raise ValueError("Overlapping C1/C2 exports disagree on a matched gain")
    return combined.reset_index(drop=True)


def dataset_names() -> dict[str, str]:
    """Catalog display names of the selected datasets (labels only)."""
    from src.data.loaders import load_catalog
    from src.data.selection import selected_entries
    from src.utils.config import load_yaml

    return {e["id"]: e.get("name") or e["id"]
            for e in selected_entries(load_catalog(), load_yaml("B1"))}


def coverage_summary(coverage: pd.DataFrame) -> pd.DataFrame:
    """Planned versus complete five-fold arms per phase, over all predictors."""
    if coverage is None or coverage.empty:
        return pd.DataFrame(columns=["phase", "planned_arms", "complete_arms", "share_complete"])
    out = coverage.groupby("phase", as_index=False)[["planned_arms", "complete_arms"]].sum()
    out["share_complete"] = out.complete_arms / out.planned_arms.where(out.planned_arms > 0)
    return out


# ----------------------------------------------------------------- study-audit tables


def head_reproduction_contract(extraction: pd.DataFrame, *, tolerance: float | None = None) -> pd.DataFrame:
    """C1 per-dataset contract: does the released head on the saved float16 vectors reproduce
    Strands' float32 probabilities (and the publisher's engine on the first requests)?

    Reads the C1 export's ``extraction`` table; ``passed`` requires a complete store and both
    maximum deviations at or below the configured tolerance (0.005).
    """
    if tolerance is None:
        from src.utils.config import load_yaml

        tolerance = float(load_yaml("C1")["extraction"]["probability_tolerance"])
    columns = ["dataset_id", "status", "unique_inputs", "joint_inputs", "max_probability_deviation",
               "engine_check_max_difference", "tolerance", "passed", "store_gb"]
    if extraction is None or extraction.empty:
        return pd.DataFrame(columns=columns)
    data = extraction.copy()
    for column in columns:
        if column not in data:
            data[column] = np.nan
    data["tolerance"] = tolerance
    deviation = pd.to_numeric(data.max_probability_deviation, errors="coerce")
    engine = pd.to_numeric(data.engine_check_max_difference, errors="coerce")
    data["passed"] = data.status.eq("complete") & deviation.between(0, tolerance) & engine.between(0, tolerance)
    return data[columns].reset_index(drop=True)


def fit_diagnostics(fits: pd.DataFrame, *, by=("cell",)) -> pd.DataFrame:
    """C2 cross-fitted training fits: count against the plan, epochs run, best validation loss,
    GPU hours and peak GPU memory, grouped by ``by`` (cell; or dataset_id, cell; ...).

    Planned fits per group come from `strands_adaptation.training_plan` (18 x 5 folds x 3 parts
    per cell). Reads the C2 export's ``fits`` table only.
    """
    from src.evaluation.strands_adaptation import training_plan

    by = list(by)
    plan = pd.DataFrame(training_plan())
    planned = plan.groupby(by).size().rename("planned_fits") if set(by) <= set(plan) else None
    columns = [*by, "planned_fits", "fits", "epochs_median", "epochs_max", "best_validation_loss_median",
               "gpu_hours", "gpu_hours_per_fit", "peak_gpu_gb_max"]
    if fits is None or fits.empty:
        out = planned.reset_index() if planned is not None else pd.DataFrame(columns=by)
        return out.reindex(columns=columns).fillna({"fits": 0})
    out = fits.groupby(by).agg(
        fits=("part", "size"), epochs_median=("epochs", "median"), epochs_max=("epochs", "max"),
        best_validation_loss_median=("best_validation_loss", "median"), gpu_hours=("gpu_hours", "sum"),
        gpu_hours_per_fit=("gpu_hours", "mean"), peak_gpu_gb_max=("peak_gpu_gb", "max"))
    if planned is not None:
        out = planned.to_frame().join(out, how="outer")
    return out.reset_index().reindex(columns=columns).fillna({"fits": 0})


def training_gpu_hours(fits: pd.DataFrame) -> dict[str, float]:
    """Total measured GPU hours of the cross-fitted fits per C2 cell (empty when absent)."""
    if fits is None or fits.empty:
        return {}
    return {cell: float(hours) for cell, hours in fits.groupby("cell").gpu_hours.sum().items()}


def normalized_ladder(c1: dict, c2: dict, *, n_boot=group_b.N_BOOT):
    """MulTaBench-style normalised score of the Strands ladder (plus the no-text baseline).

    Configurations are (predictor, rung) over the rungs present in the C2 and C1 exports (an arm
    in both is taken from C2); see `group_b_views.normalized_view`. Returns ``(per_dataset,
    summary)``, empty while both exports are absent. Relative to this comparison set.
    """
    from src.evaluation import group_b_views

    head = group_b_views.merged_heads(*((c or {}).get("folds") for c in (c2, c1)))
    return group_b_views.normalized_view(head, ["baseline", *LADDER], roster=(), n_boot=n_boot)


# ----------------------------------------------------------- pooled and per-dataset views


def pooled(gains: pd.DataFrame, *, n_boot=group_b.N_BOOT) -> pd.DataFrame:
    """Headroom share pooled over ALL datasets (the approved headline estimand, N = 18), per
    predictor and for the predictor mean; raw gains stay per family (`overview`)."""
    data = with_average(gains)
    return group_b.summarize(data, n_boot=n_boot) if not data.empty else pd.DataFrame()


TASK_ORDER = {"binary_classification": 0, "multiclass_classification": 1, "regression": 2}


def dataset_matrix(gains: pd.DataFrame, representations, *, value="headroom_share") -> pd.DataFrame:
    """Datasets x arms of the predictor-mean per-dataset value (rows in task order; NaN = absent)."""
    if gains is None or gains.empty:
        return pd.DataFrame()
    mean = predictor_average(gains)
    mean = mean[mean.representation.isin(list(representations))] if not mean.empty else mean
    if mean.empty:
        return pd.DataFrame()
    mean = mean.astype({"dataset_id": str, "task_type": str, "representation": str})
    table = mean.set_index(["dataset_id", "task_type", "representation"])[value].unstack("representation")
    table = table.reindex(columns=[r for r in representations if r in table.columns])
    rows = sorted(table.index, key=lambda k: (TASK_ORDER.get(k[1], 3), k[0]))
    return table.reindex(rows)


def paired_increments(gains: pd.DataFrame, pairs: dict) -> pd.DataFrame:
    """Per dataset: predictor-mean headroom-share differences A - B for named ``(A, B)`` arm pairs.

    Every arm shares the same no-text baseline, so a difference of headroom shares equals the
    fold-averaged (A - B) divided by that dataset's and predictor's headroom.
    """
    arms = list(dict.fromkeys(r for pair in pairs.values() for r in pair))
    matrix = dataset_matrix(gains, arms)
    if matrix.empty:
        return pd.DataFrame()
    out = pd.DataFrame(index=matrix.index)
    for name, (a, b) in pairs.items():
        out[name] = matrix[a] - matrix[b] if a in matrix and b in matrix else np.nan
    return out.reset_index()


def cohort_reference(b1_gains: pd.DataFrame, *, datasets=None, view="joint") -> pd.DataFrame:
    """Zero-shot decision-model cohort from the verified B1 export (context for the Strands ladder).

    Per decision model and task family (and ``all`` for the headroom share): the equal-dataset
    mean over ``datasets`` of the predictor-mean gain of its ``view`` probabilities, on B1's
    folds and no-text baseline. One row per model and family; empty without the B1 export.
    """
    if b1_gains is None or b1_gains.empty:
        return pd.DataFrame()
    labels = b1_gains.representation.astype(str)
    data = b1_gains[labels.str.fullmatch(rf"decision/{view}/[^/]+") & ~labels.str.endswith("/median")]
    if datasets is not None:
        data = data[data.dataset_id.isin(set(datasets))]
    mean = predictor_average(data)
    if mean.empty:
        return pd.DataFrame()
    mean["provider"] = mean.representation.str.split("/").str[2]
    mean["task_family"] = mean.task_type.map(group_b.task_family)
    rows = [dict(provider=p, task_family=f, datasets=len(part), mean_raw_gain=part.raw_gain.mean(),
                 mean_headroom_share=part.headroom_share.mean())
            for (p, f), part in mean.groupby(["provider", "task_family"])]
    rows += [dict(provider=p, task_family="all", datasets=len(part), mean_raw_gain=np.nan,
                  mean_headroom_share=part.headroom_share.mean()) for p, part in mean.groupby("provider")]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- C0 pilot evidence


def pilot_evidence(manifests=None, results=None):
    """C0 training pilots from their receipts and the sealed pilot bundles they name.

    Returns ``(receipts, histories)``: one row per receipt (task, cell, throughput, peak GPU
    memory, longest training prompt) and one row per pilot x cross-fit part x epoch with its
    validation loss. A bundle is read only when its manifest carries the receipt's
    ``artifact_id``. Both are empty while no receipt exists on this machine.
    """
    import json
    from pathlib import Path

    from src.utils import paths

    manifests = Path(manifests or paths.manifests_dir("C0") / "adaptation_pilot")
    results = Path(results or paths.results_dir("adaptation_pilots", phase="C0"))
    receipts, histories = [], []
    for path in sorted(manifests.glob("*.json")) if manifests.is_dir() else []:
        body = json.loads(path.read_text(encoding="utf-8"))
        if "cell" not in body or "task_type" not in body:
            continue  # e.g. the Wine micro-batch stress receipt
        tokens = body.get("max_joint_tokens") or {}
        receipts.append({
            "dataset_id": body["dataset_id"], "task_type": body["task_type"], "cell": body["cell"],
            "status": body.get("status"), "parts": body.get("parts"), "epochs_per_part": body.get("epochs_per_part"),
            "train_rows": body.get("train_rows"), "test_rows": body.get("test_rows"),
            "max_train_tokens": tokens.get("train"), "max_test_tokens": tokens.get("test"),
            "examples_per_second": body.get("examples_per_second"),
            "training_seconds": body.get("training_seconds"), "fit_seconds": body.get("fit_seconds"),
            "peak_gpu_gib": body["peak_gpu_bytes"] / 2**30 if body.get("peak_gpu_bytes") else np.nan,
            "job_id": body.get("job_id"), "artifact_id": body.get("artifact_id"), "bundle_read": False})
        folder = results / body["dataset_id"] / body["cell"]
        for manifest in sorted(folder.rglob("manifest.json")) if folder.is_dir() else []:
            bundle = json.loads(manifest.read_text(encoding="utf-8"))
            if bundle.get("artifact_id") != body.get("artifact_id"):
                continue
            receipts[-1]["bundle_read"] = True
            for fit in bundle.get("fits", []):
                for epoch in fit.get("history", []):
                    histories.append({"dataset_id": body["dataset_id"], "task_type": body["task_type"],
                                      "cell": body["cell"], "part": fit["part"], "epoch": epoch["epoch"],
                                      "validation_loss": epoch["validation_loss"],
                                      "selected": epoch["validation_loss"] == fit["best_validation_loss"]})
            break
    return pd.DataFrame(receipts), pd.DataFrame(histories)


def hidden_pilot_evidence(manifests=None) -> pd.DataFrame:
    """C0 hidden-state pilot receipts: stored inputs and the largest engine difference per dataset."""
    import json
    from pathlib import Path

    from src.utils import paths

    folder = Path(manifests or paths.manifests_dir("C0") / "hidden_pilot")
    rows = []
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        body = json.loads(path.read_text(encoding="utf-8"))
        rows.append({"dataset_id": body.get("dataset_id"), "status": body.get("status"),
                     "stored": body.get("stored"), "planned": body.get("planned"),
                     "max_engine_difference": body.get("max_engine_difference"),
                     "probability_tolerance": body.get("probability_tolerance"),
                     "peak_gpu_gib": body["peak_gpu_allocated_bytes"] / 2**30
                     if body.get("peak_gpu_allocated_bytes") else np.nan, "job_id": body.get("job_id")})
    return pd.DataFrame(rows)

"""Read-only study audit: completeness, compute, spending and data checks (no outcomes).

Feeds the general notebooks (`general/2_feature_creation`, `general/3_study_audit`,
`general/4_synthesis`). Every reader returns an explicit empty table or a waiting status when
its source is absent locally; nothing is estimated, simulated or written.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from decisionlift.core.utils import paths
from decisionlift.core.utils.config import load_yaml
from decisionlift.evaluations.common.endpoints import HEADLINES
from decisionlift.features.extraction.spending import (
    JEV_CEILING_USD,
    diagnostic_spending,
    ledger_jobs,
    replay_spending,
)

WAITING = "waiting for export"

#: Benchmark phase -> study label used in audit tables (one name per experiment).
PHASE_STUDY = {phase: phase for phase in ("B1", "B2", "B3", "B4", "B5", "B6")}
#: Feature set -> arm family (one column group per family in the completeness matrix).
FEATURE_FAMILY = {
    "non_text": "no text", "structured_only": "structured only",
    "non_text_plus_joint": "decision", "non_text_plus_per_column": "decision",
    "non_text_plus_both": "decision",
    "non_text_plus_frozen_e5": "frozen", "non_text_plus_both_plus_frozen_e5": "decision+frozen",
    "non_text_plus_tar": "TAR", "non_text_plus_tar_plus_both": "decision+TAR",
    "non_text_plus_supervised_probe": "classifier",
    "non_text_plus_per_column_without_one_text": "column refit",
    "original_features": "native",
}
ARM_KEYS = ["phase", "dataset_id", "model_id", "feature_set", "provider", "view", "encoder",
            "pca_scope", "pca_components", "probe_view", "dropped_text_column", "training_size",
            "draw"]
STATUSES = ("complete", "missing", "roster_gap", "excluded", "waiting")


def _roster():
    from decisionlift.core.registry import load_catalog, selected_entries

    main = load_yaml("B1")
    datasets = [e["id"] for e in selected_entries(load_catalog(), main)]
    return datasets, list(main["candidate_extractors"])


# ----------------------------------------------------------------- feature-store completeness

def _compact_manifests(folder=None) -> pd.DataFrame:
    folder = Path(folder or paths.manifests_dir("feature_creation") / "features")
    rows = []
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        body = json.loads(path.read_text(encoding="utf-8"))
        if body.get("status") == "complete":
            rows.append({"dataset_id": body["dataset_id"], "provider": body["provider"],
                         "representation": body["representation"], "rows": body.get("rows")})
    return pd.DataFrame(rows, columns=["dataset_id", "provider", "representation", "rows"])


def _local_stores(datasets) -> pd.DataFrame:
    from decisionlift.features.stores.portable_features import notebook_inventory

    frames = []
    for dataset_id in datasets:
        inventory = notebook_inventory(dataset_id)
        if not inventory.empty:
            frames.append(inventory[["dataset_id", "provider", "representation", "row_count"]]
                          .rename(columns={"row_count": "rows"}))
    return (pd.concat(frames, ignore_index=True) if frames
            else pd.DataFrame(columns=["dataset_id", "provider", "representation", "rows"]))


def feature_store_status(local: pd.DataFrame | None = None, manifests: pd.DataFrame | None = None,
                         *, datasets=None, providers=None, partial=()) -> pd.DataFrame:
    """One row per dataset x decision model x request view (per column, joint).

    ``observed``: a complete feature artifact is in the local store or a compact
    feature-creation manifest. ``partial``: ``(provider, dataset)`` pairs with recorded
    requests but no complete artifact (Jev under its fixed per-dataset allocation).
    ``unknown``: no local evidence (not a failure).
    """
    partial = set(partial)
    if datasets is None or providers is None:
        default_datasets, default_providers = _roster()
        datasets = datasets or default_datasets
        providers = providers or default_providers
    local = _local_stores(datasets) if local is None else local
    manifests = _compact_manifests() if manifests is None else manifests
    sources = {}
    for frame, label in ((manifests, "compact manifest"), (local, "local store")):
        for row in frame.itertuples():
            sources.setdefault((row.dataset_id, row.provider, row.representation), set()).add(label)
    rows = []
    for dataset_id in datasets:
        for provider in providers:
            for view in ("per_column", "joint"):
                found = sorted(sources.get((dataset_id, provider, view), ()))
                status = ("observed" if found else "partial" if (provider, dataset_id) in partial
                          else "unknown")
                rows.append({"dataset_id": dataset_id, "provider": provider, "view": view,
                             "status": status,
                             "source": " + ".join(found) or None})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- extraction compute

def inference_timings(folder=None, *, journal_report=None) -> pd.DataFrame:
    """Read successful native inference and attempted work, once per timing run.

    The compact VSC audit selects one verified journal revision per run. A finalized
    summary contributes only if its run is outside that snapshot. Cache reuse, model
    loading and publication are separate activities. No raw timing database is scanned.
    """
    import re
    from collections import Counter
    from math import isfinite

    folder = Path(folder or paths.manifests_dir("feature_creation") / "timings")
    report_path = Path(journal_report or folder.parent / "compute" / "timing_journal_coverage.json")
    journals, rows, observed = {}, [], set()
    manifest_runs = {}
    statuses = {}
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        journals = report["journals"]
        statuses = Counter(j["summary_status"] for j in journals.values())
        if (report["schema"] != "jevpfn.measured_journal_coverage.v1"
                or not re.fullmatch("[0-9a-f]{64}", report["logical_comparison_sha256"])
                or statuses != Counter(report["by_run"])):
            raise ValueError("Inconsistent compact timing journal inventory")
        for run, journal in journals.items():
            if not re.fullmatch("[0-9a-f]{64}", journal["source_sha256"]):
                raise ValueError(f"Missing timing journal digest for {run}")
        for item in report["measurements"]:
            run, stage, dataset = item["run_id"], item["stage"], item["dataset_id"]
            witness = journals[run]
            if (any(item[k] != witness[k] for k in ("model", "context", "source_journal", "source_sha256", "summary_status"))
                    or (run, dataset, stage) in observed):
                raise ValueError("Conflicting compact timing measurements for one journal revision")
            observed.add((run, dataset, stage))
            if stage not in ("decision_inference", "embedding_batch") or not dataset:
                continue
            total, ok, failures = item["total_items"], item["successful_items"], item["failures"]
            seconds, all_seconds = item["successful_wall_seconds"], item["wall_seconds"]
            if (not 0 <= ok <= total or not 0 <= failures <= item["attempts"]
                    or any(s is not None and (not isfinite(s) or s < 0) for s in (seconds, all_seconds))
                    or (all_seconds is not None and seconds is not None and seconds > all_seconds + 1e-7)):
                raise ValueError("Invalid attempted or successful timing totals")
            rows.append(_timing_row(item["model"], item["context"], dataset, run, item["source_journal"],
                                    ok, seconds, total, all_seconds, failures))
    unresolved = 0
    for path in sorted(folder.glob("*.json")):
        body = json.loads(path.read_text(encoding="utf-8"))
        run = body.get("run_id", path.stem)
        if run in journals:
            continue
        signature = (body["name"], body.get("context", {}), body["stages"])
        if run in manifest_runs:
            if signature != manifest_runs[run]:
                raise ValueError(f"Conflicting finalized timing summaries for {run}")
            continue
        manifest_runs[run] = signature
        for stage in body["stages"]:
            if stage["stage"] not in ("decision_inference", "embedding_batch") or not stage.get("dataset_id"):
                continue
            failures = stage.get("failures", 0)
            unresolved += bool(failures)
            # Historical mixed summaries pool successes and failures. Only attempts are recoverable there.
            rows.append(_timing_row(body["name"], body.get("context", {}), stage["dataset_id"], run, path.name,
                                    None if failures else stage["items"], None if failures else stage["wall_seconds"],
                                    stage["items"], stage["wall_seconds"], failures))
    frame = pd.DataFrame(rows, columns=["model_id", "kind", "dataset_id", "run_id", "requests", "gpu_seconds",
                                       "attempted_items", "attempted_seconds", "failed_batches", "job_id", "source"])
    frame.attrs["timing_coverage"] = {"native_journals": len(journals),
                                      "native_journals_without_final_summary": statuses.get("missing", 0),
                                      "native_journals_revising_final_summary": statuses.get("different", 0),
                                      "additional_finalized_summaries": len(manifest_runs),
                                      "mixed_summary_cells_without_success_time": unresolved,
                                      "logical_comparison_sha256": report.get("logical_comparison_sha256") if journals else None}
    return frame


def _timing_row(name, context, dataset, run, source, items, seconds, attempted, elapsed, failures):
    model = _encoder_id(context.get("model")) if name == "embeddings" else name
    return {"model_id": model, "kind": "encoder" if name == "embeddings" else "decision",
            "dataset_id": dataset, "run_id": run, "requests": items, "gpu_seconds": seconds,
            "attempted_items": attempted, "attempted_seconds": elapsed, "failed_batches": failures,
            "job_id": context.get("job_id"), "source": source}


def _encoder_id(model):
    names = {"intfloat/e5-small-v2": "e5_small_v2", "intfloat/e5-large-v2": "e5_large_v2",
             "Qwen/Qwen3-Embedding-0.6B": "qwen3_embedding_0_6b"}
    return names.get(model, model)


from decisionlift.evaluations.A.comparison_report import read_compute_ledger  # noqa: E402,F401


def extraction_workload(timings: pd.DataFrame, *, token_audit=None, ledger=None,
                        models=None, encoders=("e5_small_v2", "e5_large_v2", "qwen3_embedding_0_6b"),
                        distinct_texts=None) -> pd.DataFrame:
    """Per decision model and encoder: distinct requests and GPU-hours per 1,000 requests.

    ``inference`` rates come from the timing manifests (inference only); ``ledger`` rates
    from successful Slurm jobs on the full audited dataset selection (all job time).
    """
    from decisionlift.evaluations.A.model_properties import compute_per_thousand

    models = list(models if models is not None else _roster()[1])
    audit = {r["provider"]: r["unique_inputs"] for r in (token_audit or {}).get("self_hosted", [])}
    ledger_rates = (compute_per_thousand(ledger, token_audit, models).set_index("provider")
                    if models else pd.DataFrame())
    rows = []
    for model in [*models, *encoders]:
        part = timings[timings.model_id.eq(model) & timings.gpu_seconds.notna()]
        timed, seconds = float(part.requests.sum()), float(part.gpu_seconds.sum())
        kind = "encoder" if model in encoders else "hosted" if model == "jev" else "decision"
        distinct = distinct_texts if kind == "encoder" else audit.get(model)
        row = {"model_id": model, "kind": kind, "distinct_requests": distinct,
               "timed_requests": timed or None, "timed_datasets": part.dataset_id.nunique(),
               "inference_gpu_hours": seconds / 3600 if timed else None,
               "inference_gpu_hours_per_1000": seconds / timed * 1000 / 3600 if timed else None,
               "ledger_gpu_hours_per_1000": None, "ledger_status": "not a decision-feature job"}
        if "attempted_items" in timings:
            attempts = timings[timings.model_id.eq(model)]
            row["attempted_items"] = attempts.attempted_items.sum(min_count=1)
            row["attempted_inference_gpu_hours"] = attempts.attempted_seconds.sum(min_count=1) / 3600
            row["failed_batches"] = attempts.failed_batches.sum(min_count=1)
        if model in ledger_rates.index:
            rate = ledger_rates.loc[model]
            row.update(ledger_gpu_hours_per_1000=rate.gpu_hours_per_1000_requests,
                       ledger_status=rate.compute_status)
        rows.append(row)
    frame = pd.DataFrame(rows)
    for column in ("distinct_requests", "timed_requests", "inference_gpu_hours",
                   "inference_gpu_hours_per_1000", "ledger_gpu_hours_per_1000"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame.attrs.update(timings.attrs)
    return frame


def dataset_rates(timings: pd.DataFrame) -> pd.DataFrame:
    """GPU-hours per 1,000 requests per model and dataset (the spread behind each pooled rate)."""
    part = timings[timings.gpu_seconds.notna() & timings.requests.gt(0)]
    out = part.groupby(["model_id", "dataset_id"], as_index=False)[["requests", "gpu_seconds"]].sum()
    out["gpu_hours_per_1000"] = out.gpu_seconds / out.requests * 1000 / 3600
    return out


# ----------------------------------------------------------------------- Jev spending

def jev_spend(cache_folder=None, *, replay_folder=None) -> pd.DataFrame:
    """Recorded Jev charges per dataset from the stored job ledgers (read-only).

    Uses the dispatcher's accounting for distinct paid calls, signed settlements and open holds.
    """
    rows = []
    if cache_folder is None and replay_folder is None:
        replay_folder = paths.results_dir("hosted_ledgers", phase="A2")
    cache_folder = Path(cache_folder or paths.jev_cache_path())
    for path in sorted(cache_folder.glob("*.sqlite3")):
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            allocation = None
            if "imported_extraction_records" in tables:
                for (raw,) in db.execute("SELECT record_json FROM imported_extraction_records "
                                         "WHERE table_name='extraction_policy'"):
                    allocation = json.loads(json.loads(raw).get("settings_json", "{}")).get("budget", allocation)
            if "extraction_policy" in tables:
                row = db.execute("SELECT settings_json FROM extraction_policy WHERE id=1").fetchone()
                if row:
                    allocation = json.loads(row[0]).get("budget", allocation)
            jev = [job for job in ledger_jobs(db) if job.provider == "jev"]
        if jev:
            rows.append({"dataset_id": path.stem, "jobs": len(jev),
                         "completed": sum(job.completed for job in jev),
                         "unresolved": sum(not job.completed for job in jev),
                         "spent_usd": sum(job.spent for job in jev),
                         "reserved_usd": sum(job.reserved for job in jev),
                         "allocation_usd": allocation})
    frame = pd.DataFrame(rows, columns=["dataset_id", "jobs", "completed", "unresolved", "spent_usd",
                                        "reserved_usd", "allocation_usd"])
    diagnostics = list(diagnostic_spending(cache_folder))
    frame.attrs["diagnostic_charges_usd"] = sum(row[1] for row in diagnostics)
    frame.attrs["diagnostic_reservations_usd"] = sum(row[2] for row in diagnostics)
    replays = list(replay_spending(replay_folder))
    frame.attrs["replay_charges_usd"] = sum(row[0] for row in replays)
    frame.attrs["replay_reservations_usd"] = sum(row[1] for row in replays)
    return frame


def jev_budget(spend: pd.DataFrame) -> dict:
    """Recorded charges and open reservations against the owner-approved ceiling."""
    eur = load_yaml("feature_creation")["live_extraction"]["owner_budget_eur"]
    diagnostic_charges = spend.attrs.get("diagnostic_charges_usd", 0)
    replay_charges = spend.attrs.get("replay_charges_usd", 0)
    spent = float(spend.spent_usd.sum()) + diagnostic_charges + replay_charges
    reserved = (float(spend.reserved_usd.sum()) + spend.attrs.get("diagnostic_reservations_usd", 0)
                + spend.attrs.get("replay_reservations_usd", 0))
    return {"diagnostic_charges_usd": diagnostic_charges, "replay_charges_usd": replay_charges,
            "recorded_charges_usd": spent, "open_reservations_usd": reserved,
            "committed_usd": spent + reserved, "ceiling_usd": JEV_CEILING_USD, "allowance_eur": eur,
            "remaining_usd": JEV_CEILING_USD - spent - reserved,
            "datasets_with_jobs": int(len(spend)), "unresolved_jobs": int(spend.unresolved.sum())}


# -------------------------------------------------------------------- compute ledger views

def ledger_tables(ledger: dict | None):
    """(jobs, by_study) from the compute ledger; empty frames when it is absent."""
    from decisionlift.platform.vsc.compute_ledger import STAGE_STUDY, stage_of

    if not ledger:
        return pd.DataFrame(), pd.DataFrame()
    jobs = pd.DataFrame(ledger.get("jobs", []))
    if jobs.empty:
        return jobs, pd.DataFrame()
    # Re-derive the stage so jobs from before a STAGES addition are classified the same way.
    jobs["stage"] = jobs.job_name.map(stage_of)
    jobs["study"] = jobs.stage.map(STAGE_STUDY).fillna("Other")
    jobs["successful"] = jobs.state.eq("COMPLETED")
    by_study = jobs.groupby("study").apply(lambda g: pd.Series({
        "jobs": len(g), "successful_jobs": int(g.successful.sum()),
        "gpu_hours": g.gpu_hours.sum(), "successful_gpu_hours": g.gpu_hours[g.successful].sum(),
        "cpu_core_hours": g.cpu_core_hours.sum(),
        "successful_cpu_core_hours": g.cpu_core_hours[g.successful].sum()}), include_groups=False)
    return jobs, by_study.reset_index()


def failure_register(jobs: pd.DataFrame) -> pd.DataFrame:
    """Terminal attempts per stage and state (failed, cancelled and timed-out kept)."""
    if jobs.empty:
        return pd.DataFrame(columns=["stage", "state", "jobs", "gpu_hours", "cpu_core_hours"])
    return (jobs.groupby(["stage", "state"], as_index=False)
            .agg(jobs=("job_id", "size"), gpu_hours=("gpu_hours", "sum"),
                 cpu_core_hours=("cpu_core_hours", "sum")))


# ------------------------------------------------------------------------- exports

def export_status() -> pd.DataFrame:
    """Every result export the notebooks read: verified, waiting or superseded."""
    from decisionlift.evaluations.A import comparison_report, geometry_export, robustness_export
    from study import group_b_export as benchmark_export

    readers = [
        ("A1", "A/A1", lambda: comparison_report.read_report(comparison_report.report_config())),
        ("A2", "A/A2", robustness_export.read_export),
        ("A3", "A/A3", geometry_export.read_export),
        *[(s, f"B/{s}", (lambda s=s: benchmark_export.read(s))) for s in ("B1", "B2", "B3", "B4", "B5", "B6")],
    ]
    rows, frames = [], {}
    for study, notebook, read in readers:
        try:
            tables, receipt = read()
        except (ValueError, KeyError, OSError) as error:
            tables, receipt = {}, {"status": "unreadable", "error": str(error)[:160]}
        frames[study] = tables
        path = receipt.get("path")
        rows.append({"study": study, "notebook": notebook, "status": receipt.get("status"),
                     "schema": receipt.get("schema"), "created_utc": receipt.get("created_utc"),
                     "export": Path(path).relative_to(paths.outputs_dir()).as_posix()
                     if path and Path(path).is_relative_to(paths.outputs_dir()) else path,
                     "note": receipt.get("error") or receipt.get("expected_schema")})
    status = pd.DataFrame(rows)
    status.attrs["frames"] = frames
    return status


# ------------------------------------------------------------- arm completeness and checks

def _arm_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for name in ARM_KEYS:
        if name not in frame:
            frame[name] = None
    frame = frame.astype({c: object for c in frame.columns if isinstance(frame[c].dtype, pd.CategoricalDtype)})
    for name in ARM_KEYS:
        frame[name] = frame[name].map(_key_value)
    # Exports write view "main" for arms without a decision view; the plan leaves it empty.
    frame["view"] = frame["view"].where(frame["view"].ne("main"), None)
    return frame


def _key_value(value):
    """One comparable string per recipe field (None for missing; 32.0 and 32 are equal)."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
        return None
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def arm_completeness(folds: pd.DataFrame, plan: pd.DataFrame, *, roster) -> pd.DataFrame:
    """Status per study, dataset, arm family and predictor from the export fold tables.

    complete: every planned arm has five defined headline folds; roster_gap: the missing arms
    are whole decision models; missing: anything else incomplete; excluded: planned zero arms
    (by design). Only phases present in ``plan`` are reported.
    """
    plan = _arm_frame(plan.rename(columns={"model": "model_id"}))
    plan["family"] = plan.feature_set.map(FEATURE_FAMILY)
    done = pd.DataFrame(columns=ARM_KEYS)
    if not folds.empty:
        head = folds[folds.metric.astype(str).eq(folds.task_type.astype(str).map(HEADLINES))]
        head = _arm_frame(head)
        counts = head.groupby(ARM_KEYS, dropna=False).agg(
            folds=("outer_fold", "nunique"), defined=("value", lambda v: int(np.isfinite(v.astype(float)).sum())))
        done = _arm_frame(counts[counts.folds.eq(5) & counts.defined.eq(5)].reset_index()[ARM_KEYS])
    done_keys = set(map(tuple, done[ARM_KEYS].itertuples(index=False)))
    plan["complete"] = [tuple(r) in done_keys for r in plan[ARM_KEYS].itertuples(index=False)]
    datasets = sorted(plan.dataset_id.unique())
    rows = []
    for (phase, family, model), group in plan.groupby(["phase", "family", "model_id"]):
        for dataset_id in datasets:
            arms = group[group.dataset_id.eq(dataset_id)]
            if arms.empty:
                status = "excluded"
            elif arms.complete.all():
                status = "complete"
            else:
                missing = arms[~arms.complete]
                whole = (missing.provider.notna().all() and all(
                    not arms[arms.provider.eq(p)].complete.any() for p in missing.provider.unique()))
                status = "roster_gap" if whole and arms.complete.any() and set(missing.provider) <= set(roster) else "missing"
            rows.append({"study": PHASE_STUDY.get(phase, phase), "phase": phase, "family": family,
                         "model_id": model, "dataset_id": dataset_id, "planned": len(arms),
                         "complete": int(arms.complete.sum()), "status": status})
    return pd.DataFrame(rows)


def fold_checks(folds: pd.DataFrame, study: str) -> dict:
    """Duplicate records, non-finite headline values and arms without five folds."""
    if folds.empty:
        return {"study": study, "rows": 0, "duplicate_records": 0, "non_finite_headline": 0,
                "arms_without_five_folds": 0}
    frame = _arm_frame(folds)
    keys = [*ARM_KEYS, "outer_fold", "metric"]
    head = frame[frame.metric.eq(frame.task_type.astype(str).map(HEADLINES))]
    values = pd.to_numeric(head.value, errors="coerce")
    per_arm = head.groupby(ARM_KEYS, dropna=False).outer_fold.nunique()
    return {"study": study, "rows": len(frame),
            "duplicate_records": int(frame.duplicated(keys).sum()),
            "non_finite_headline": int((~np.isfinite(values)).sum()),
            "arms_without_five_folds": int(per_arm.ne(5).sum())}


def fit_seconds(folds: pd.DataFrame) -> pd.DataFrame:
    """Mean outer-fold fit seconds and input columns per arm (from export fold tables)."""
    if folds.empty or not {"seconds.fit", "columns.representation"} & set(folds.metric.astype(str)):
        return pd.DataFrame(columns=["phase", "model_id", "family", "dataset_id", "columns", "fit_seconds"])
    frame = _arm_frame(folds)
    frame = frame[frame.metric.isin(["seconds.fit", "columns.representation"])]
    wide = frame.pivot_table(index=ARM_KEYS, columns="metric", values="value", aggfunc="mean",
                             dropna=False).reset_index().dropna(subset=["seconds.fit", "columns.representation"])
    wide["family"] = wide.feature_set.map(FEATURE_FAMILY)
    return wide.rename(columns={"seconds.fit": "fit_seconds", "columns.representation": "columns"})[
        ["phase", "model_id", "family", "dataset_id", "columns", "fit_seconds"]]


def study_status(exports=None):
    """One row per stage of the study with a status and the receipt behind it (no outcomes).

    Every status is read from the same local receipts the owning notebooks read: Experiment 0
    acceptance files, feature stores, A0 pilot records, result exports, B0 predictor contracts and
    profiles and the confirmatory-family state.
    """
    import pandas as pd

    from decisionlift.reporting.overview import STAGES, _b0_status, _export, _read

    exports = export_status() if exports is None else exports

    def runtime():
        from study.notebook_evidence import local_runtime_evidence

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
        spend = jev_spend()
        store = feature_store_status(partial={("jev", d) for d in spend.dataset_id})
        open_store = store[store.provider.ne("jev")]
        complete = open_store.groupby("provider").status.apply(lambda s: s.eq("observed").all())
        text = f"{int(complete.sum())}/{len(complete)} open-weight models complete"
        jev = store[store.provider.eq("jev")]
        if not jev.empty:
            text += f"; Jev {int(jev.status.eq('observed').sum())}/{len(jev)} views"
        return ("verified" if complete.all() else "partial"), text

    def a0():
        from decisionlift.core.utils import paths

        geometry = len(sorted(paths.results_dir("geometry_pilots", phase="A0").rglob("*.json")))
        replay = len(sorted(paths.phase_path("A0", "manifests", "robustness").rglob("*.json")))
        # A2 runs only after reviewed replay pilots, so a verified A2 export completes this gate.
        reviewed = _export(exports, "A2")[0] == "verified"
        status = ("verified" if geometry and replay and reviewed else "partial" if geometry or replay
                  else "waiting")
        return status, f"{replay} replay and {geometry} geometry pilot records held"

    def b0():
        from decisionlift.evaluations.common.cohorts import cohort_name
        from study.notebook_study import predictor_evidence, profile_evidence

        cohort = cohort_name()
        predictors = predictor_evidence(cohort=cohort)
        profiles = profile_evidence(predictors, cohort=cohort)
        return _b0_status(predictors, profiles)

    def confirmatory():
        from study import learner_scores

        result = learner_scores.run_confirmatory_family()
        if result["status"] == "compared":
            return "verified", "compared (Holm over all declared contrasts)"
        missing = [m.split("_")[0] for m in result.get("missing") or []]
        return "waiting", "waiting for " + ", ".join(missing) if missing else str(result["status"])

    readers = {"0": runtime, "FC": features, "A0": a0, "B0": b0, "21": confirmatory}
    rows = []
    for group, stage, role, notebook in STAGES:
        status, evidence = _read(readers[stage]) if stage in readers else _export(exports, stage)
        rows.append({"group": group, "stage": stage, "role": role, "notebook": notebook,
                     "status": status, "evidence": evidence})
    return pd.DataFrame(rows)

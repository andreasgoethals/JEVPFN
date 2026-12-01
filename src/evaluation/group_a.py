"""Group A (RQ1) summaries for the notebooks: compact-export tables only, nothing recomputed.

Every function reads tables of the three Group A exports in their CURRENT schemas
(`comparison_report.SCHEMA` for A1, `robustness_export.SCHEMA` for A2, `geometry_export.SCHEMA`
for A3) and returns one value per dataset first, then equal-dataset summaries. Uncertainty is a
percentile bootstrap over datasets (folds do not exist in Group A; text fields are averaged
within a dataset before any summary).

A1 stand-alone quality (owner question of 23 November 2026, decided here): the A1 export scores
the joint-request probabilities with log loss, Brier, ECE and ROC-AUC for the nine
classification datasets, and only with the expected-level Spearman rho (a rank measure) for the
nine regression datasets; log loss is undefined there and the export carries no ranked
probability score. A1 therefore never pools the two families: classification quality has
N = 9 (ROC-AUC in the figures, log loss in the descriptive CD diagram, as
`learner_scores.a1_groups`), and regression is the separate rank-only rho with N = 9. The
pooled proper-score skill (log loss or RPS) belongs to A2, where the export provides both.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

N_BOOT = 2000
SEED = 0


def replay_pilot_table(receipts):
    """One row per saved native pilot attempt. Historical receipts may lack an archive comparison."""
    from src.utils.serialization import digest

    rows = []
    for path in sorted(receipts):
        body = json.loads(path.read_text(encoding="utf-8"))
        design = body["design"]
        sample = {int(n): item for n, item in body["sample"].items()}
        if (design.get("pilot") is not True or digest(design) != path.stem
                or digest(sample) != design["sample"] or digest(body["decision_settings"]) != design["settings"]):
            raise ValueError(f"Inconsistent native pilot identity in {path.name}")
        comparison = body.get("extraction_comparison") or {}
        delta = comparison.get("max_abs_difference")
        if comparison:
            checked, exact = comparison["checked"], comparison["exact"]
            if (type(checked) is not int or type(exact) is not int or not 0 <= exact <= checked <= len(sample)
                    or delta is None or not np.isfinite(delta) or not 0 <= delta <= 1
                    or comparison.get("passed") is not (checked == len(sample) and delta <= design["parity_tolerance"])):
                raise ValueError(f"Inconsistent archived probability comparison in {path.name}")
        rows.append({"provider": design["provider"], "dataset": design["dataset"], "receipt": path.stem,
                     "experiment code": design["experiment_code"], "configuration": design["config"],
                     "question bank": design["source"], "runtime": design["settings"],
                     "completed": body.get("completed") is True, "original requests": len(sample),
                     "unmeasured variants": sum(c["count"] for c in body["counts"] if c["status"] != "measured"),
                     "archive comparison": ("unavailable" if not comparison else
                                            "passed" if comparison.get("passed") is True else "outside tolerance"),
                     "max difference (pp)": None if delta is None else 100 * delta})
    table = pd.DataFrame(rows)
    if not table.empty and table.receipt.duplicated().any():
        raise ValueError("Duplicate native pilot receipt")
    return table


def replay_pilot_coverage(attempts):
    """Count dataset cells within one code/configuration, keeping conflicting revisions visible."""
    keys = ["experiment code", "configuration", "provider"]
    rows = []
    for identity, group in attempts.groupby(keys, sort=True):
        cells = group.groupby("dataset")
        singles = group[group.dataset.isin(cells.size().loc[lambda size: size.eq(1)].index)]
        rows.append(dict(zip(keys, identity, strict=True)) | {
            "datasets with receipts": len(cells),
            "multiple revisions": cells.size().gt(1).sum(),
            "archive matched": singles["completed"].where(singles["archive comparison"].eq("passed"), False).sum(),
            "outside tolerance": singles["archive comparison"].eq("outside tolerance").sum(),
            "no comparison": singles["archive comparison"].eq("unavailable").sum(),
            "datasets with unmeasured variants": singles["unmeasured variants"].gt(0).sum(),
        })
    return pd.DataFrame(rows)


def _batch_sample(provider, dataset, extraction, pilots, targets):
    """Link diagnostic input numbers to one frozen bank and exact archived request keys."""
    import sqlite3
    from contextlib import closing

    from src.evaluation.portable_features import portable_path
    from src.jev.inputs import iter_prepared_inputs, prepared_request
    from src.utils import paths
    from src.utils.serialization import digest

    bank = paths.dataset_question_path(dataset)
    store = portable_path(dataset)
    if not bank.is_file() or not store.is_file():
        return None
    with closing(sqlite3.connect(store.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        manifests = [m for raw, in db.execute("SELECT manifest_json FROM feature_artifacts")
                     if (m := json.loads(raw)["identity"])["provider"] == provider
                     and m["representation"] == "per_column" and m["settings_sha256"] == extraction]
    if len(manifests) != 1:
        raise ValueError(f"Ambiguous archived batch settings for {provider} on {dataset}")
    manifest = manifests[0]
    if not pilots:
        return None
    old = {key: manifest[key] for key in pilots[0]["decision_settings"]}
    if digest(old) != extraction:
        raise ValueError("Archived pilot settings differ from the batch plan")
    with closing(sqlite3.connect(bank.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        available = {r[0] for r in db.execute("SELECT input_set_id FROM input_sets")}
    linked = set()
    # The feature manifest's question-bank fingerprint and the prepared SQLite input-set
    # ID identify different objects. Exact payload bytes + extraction settings identify a call.
    for source in {p["design"]["source"] for p in pilots} & available:
        selected = [r for r in pilots if r["design"]["source"] == source]
        for rec in iter_prepared_inputs(bank, input_set_id=source, input_numbers=list(targets)):
            n = rec["input_no"]
            if not any(r["sample"].get(str(n), {}).get("key") == rec["payload_sha256"] for r in selected):
                continue
            request = prepared_request(rec, settings=old, provenance={})
            if targets[n] == request.cache_key:
                linked.add(n)
    return linked


def batch_parity_table(result_paths, pilot_paths):
    """Report one row per native diagnostic job using only intersecting archived request identities."""
    from src.utils.serialization import digest

    pilots = {}
    for path in pilot_paths:
        r = json.loads(path.read_text(encoding="utf-8"))
        d = r["design"]
        if d["pilot"] and digest(d) == path.stem:
            pilots.setdefault((d["provider"], d["dataset"], d["settings"]), []).append(r)
    summary = []
    for path in sorted(result_paths):
        result = json.loads(path.read_text(encoding="utf-8"))
        provider = result["provider"]
        plan = json.loads(path.with_name(provider + "_batches.json").read_text(encoding="utf-8"))
        if result["plan"] != digest(plan) or plan["provider"] != provider:
            raise ValueError("Historical-batch diagnostic does not match its saved plan")
        items = pd.DataFrame(result["items"])
        if items.empty or items.duplicated(["dataset", "input_no"]).any():
            raise ValueError("Missing or repeated historical-batch target")
        matched = []
        for ds, observations in items.groupby("dataset"):
            cell = plan["datasets"][ds]
            targets = {v["number"]: k for k, v in cell["targets"].items()}
            if len(targets) != len(cell["targets"]) or not set(observations.input_no) <= targets.keys():
                raise ValueError("Unexpected historical-batch target in native diagnostic")
            linked = _batch_sample(provider, ds, cell["settings"],
                                   pilots.get((provider, ds, result["settings"]), []), targets)
            if linked is None:
                continue
            for row in observations.itertuples():
                candidates = cell["targets"][targets[row.input_no]]["batch_candidates"]
                if (len(candidates) != 1 or row.batch_candidates != 1 or len(candidates[0]) != row.archived_batch_size
                        or targets[row.input_no] not in candidates[0]):
                    raise ValueError("Historical-batch diagnostic has an ambiguous batch")
            matched.append(observations[observations.input_no.isin(linked)])
        compared = pd.concat(matched) if matched else items.iloc[:0]
        measures = compared[["old_vs_single", "single_vs_repeat", "old_vs_batch"]]
        if not np.isfinite(measures).all().all() or not ((measures >= 0) & (measures <= 1)).all().all():
            raise ValueError("Invalid probability difference in historical-batch diagnostic")
        summary.append({"provider": provider, "job": result["job"], "plan": result["plan"],
                        "diagnostic requests": len(items), "linked requests": len(compared),
                        "linked datasets": compared.dataset.nunique(),
                        "archived batch sizes": ", ".join(map(str, sorted(compared.archived_batch_size.unique()))),
                        "exact in archived batch": compared.old_vs_batch.eq(0).sum(),
                        "max single gap (pp)": 100 * compared.old_vs_single.max(),
                        "max batch gap (pp)": 100 * compared.old_vs_batch.max(),
                        "max repeat gap (pp)": 100 * compared.single_vs_repeat.max()})
    return pd.DataFrame(summary)


def original_parity_table(report):
    """Summarize one dated archive diagnostic; sample sizes count original requests."""
    body = json.loads(report.read_text(encoding="utf-8"))
    rows = pd.DataFrame(body["comparisons"])
    if (rows.empty or rows.duplicated(["provider", "dataset"]).any()
            or not np.isfinite(rows.max_delta).all() or not rows.max_delta.between(0, 1).all()
            or not rows.n.gt(0).all() or not rows.exact.between(0, rows.n).all()):
        raise ValueError("Invalid modelâ€“dataset cells in replay parity diagnostic")
    table = rows.groupby("provider").agg(datasets=("dataset", "size"), requests=("n", "sum"),
                                         exact=("exact", "sum"), largest=("max_delta", "max"))
    table["largest difference (pp)"] = 100 * table.pop("largest")
    return table.reset_index()
CLASSIFICATION = ("binary_classification", "multiclass_classification")
#: A1 strip metrics: (export table, column) and the task families each one covers.
A1_METRICS = {
    "mean_top_probability": "all",
    "mean_normalized_entropy": "all",
    "consensus_agreement": "all",
    "classification_auc": "classification",
    "regression_spearman": "regression",
}
#: A2 factors: the variants of each factor in `robustness_export` stores.
A2_FACTORS = {"wording": ("paraphrase_1", "paraphrase_2", "paraphrase_3"),
              "field_order": ("field_order",), "option_order": ("option_order",)}
A2_VARIANT_FACTOR = {variant: factor for factor, variants in A2_FACTORS.items() for variant in variants}


def bootstrap_ci(values, statistic=np.mean, *, n_boot: int = N_BOOT, seed: int = SEED):
    """Percentile 95% interval of `statistic` over resampled datasets (NaN below two values)."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = statistic(values[rng.integers(0, len(values), (n_boot, len(values)))], axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def summarize(frame: pd.DataFrame, keys, value: str, *, n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Equal-dataset mean and median with dataset-bootstrap 95% intervals, per `keys`."""
    columns = [*keys, "datasets", "mean", "ci_low", "ci_high", "median", "median_ci_low", "median_ci_high"]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for key, group in frame.groupby(list(keys), sort=False):
        values = group[value].to_numpy(float)
        values = values[np.isfinite(values)]
        low, high = bootstrap_ci(values, n_boot=n_boot, seed=seed)
        mlow, mhigh = bootstrap_ci(values, np.median, n_boot=n_boot, seed=seed)
        rows.append(dict(zip(keys, key if isinstance(key, tuple) else (key,)))
                    | {"datasets": len(values), "mean": float(values.mean()) if len(values) else np.nan,
                       "ci_low": low, "ci_high": high,
                       "median": float(np.median(values)) if len(values) else np.nan,
                       "median_ci_low": mlow, "median_ci_high": mhigh})
    return pd.DataFrame(rows, columns=columns)


# ------------------------------------------------------------------------------ A1


def _per_dataset(table: pd.DataFrame, mode: str, metric: str) -> pd.DataFrame:
    """One value per dataset and model: distinct inputs, text fields with equal weight."""
    if table.empty or metric not in table:
        return pd.DataFrame(columns=["dataset_id", "task", "provider", "value"])
    frame = table[table.representation.eq(mode) & table.weighting.eq("unique_inputs")]
    return (frame.groupby(["dataset_id", "task", "provider"], sort=False)[metric].mean()
            .rename("value").reset_index())


def a1_dataset_values(shape: pd.DataFrame, loo: pd.DataFrame, quality: pd.DataFrame,
                      mode: str = "joint") -> pd.DataFrame:
    """Long table (dataset_id, task, provider, metric, value) of the A1 profile metrics.

    Shape and consensus come from ``mode`` requests; stand-alone quality is joint-only by
    design (classification ROC-AUC or macro OvR AUC; regression expected-level Spearman).
    """
    parts = []
    for metric, table, column in (("mean_top_probability", shape, "mean_top_probability"),
                                  ("mean_normalized_entropy", shape, "mean_normalized_entropy"),
                                  ("consensus_agreement", loo, "top_agreement")):
        parts.append(_per_dataset(table, mode, column).assign(metric=metric))
    if not quality.empty:
        scored = quality[quality.status.eq("descriptive")]
        auc = scored[scored.metric.isin(["roc_auc", "roc_auc_ovr_macro"])].assign(metric="classification_auc")
        rho = scored[scored.metric.eq("spearman_expected_level")].assign(metric="regression_spearman")
        for part in (auc, rho):
            parts.append(part.rename(columns={"task_type": "task"})[["dataset_id", "task", "provider", "metric", "value"]])
    columns = ["dataset_id", "task", "provider", "metric", "value"]
    parts = [p[columns] for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)


def model_order(providers, properties: pd.DataFrame | None = None) -> list[str]:
    """Group A row order: architecture family (style order), then size (largest first), then roster.

    ``properties`` is `model_properties.profile_table()`; a family no local source states is
    grouped last as ``not stated``.
    """
    from src.visualize import style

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


def family_of(provider: str, properties: pd.DataFrame | None) -> str:
    """Architecture family from the verified properties; ``not stated`` when missing."""
    if properties is None or properties.empty:
        return "not stated"
    value = properties.set_index("provider").architecture_family.get(provider)
    return value if isinstance(value, str) and value else "not stated"


# ------------------------------------------------------------------------------ A2


def excess_by_dataset(mode_effects: pd.DataFrame) -> pd.DataFrame:
    """Per dataset, model, request mode and factor: mean change and its excess over replay.

    Wording averages its three rewordings within the dataset. The export's change is the total
    variation distance of the full probability vectors (nine levels for regression); the excess
    subtracts the mean change of the two unchanged replays on the same requests.
    """
    columns = ["dataset", "provider", "mode", "factor", "mean_tv", "excess_tv", "flip_rate",
               "min_matched_requests_per_variant", "max_matched_requests_per_variant", "matched_presentations"]
    if mode_effects.empty:
        return pd.DataFrame(columns=columns)
    frame = mode_effects.assign(factor=mode_effects.variant.map(A2_VARIANT_FACTOR)).dropna(subset=["factor"])
    return (frame.groupby(["dataset", "provider", "mode", "factor"], sort=False)
            .agg(mean_tv=("mean_tv", "mean"), excess_tv=("excess_tv", "mean"),
                 flip_rate=("flip_rate", "mean"), min_matched_requests_per_variant=("matched_requests", "min"),
                 max_matched_requests_per_variant=("matched_requests", "max"),
                 matched_presentations=("matched_requests", "sum"))
            .reset_index()[columns])


def excess_summary(mode_effects: pd.DataFrame, **bootstrap) -> pd.DataFrame:
    """Equal-dataset excess change over replay per model, mode and factor (dataset-bootstrap CI)."""
    return summarize(excess_by_dataset(mode_effects), ["provider", "mode", "factor"], "excess_tv", **bootstrap)


def averaging_skill_by_dataset(averaging_quality: pd.DataFrame,
                               contrast: str = "average_vs_original") -> pd.DataFrame:
    """Per dataset, model and factor: proper-score skill 1 - S_average / S_reference.

    The score is each dataset's own primary proper score (log loss for classification, ranked
    probability score for regression), as the A2 framework application (`learner_scores.a2_skill`).
    Positive means the averaged presentation scored better.
    """
    from src.evaluation.learner_scores import a2_skill

    skill = a2_skill(averaging_quality)
    if skill.empty:
        return skill
    return skill[skill.contrast.eq(contrast)].reset_index(drop=True)


def averaging_skill_summary(averaging_quality: pd.DataFrame, contrast: str = "average_vs_original",
                            **bootstrap) -> pd.DataFrame:
    return summarize(averaging_skill_by_dataset(averaging_quality, contrast), ["provider", "factor"], "skill",
                     **bootstrap)


# ------------------------------------------------------------------------------ A3


def geometry_by_dataset(comparisons: pd.DataFrame) -> pd.DataFrame:
    """Per dataset, encoder and model: measured fields averaged with equal weight.

    Undefined correlations (constant or too few texts) are not zero; they leave the field out
    and are counted in ``undefined_fields``.
    """
    columns = ["dataset", "encoder", "provider", "spearman", "null_mean", "neighbour_overlap",
               "chance_overlap", "fields", "undefined_fields"]
    if comparisons.empty:
        return pd.DataFrame(columns=columns)
    frame = comparisons.copy()
    keys = ["dataset", "encoder", "provider"]
    if frame.duplicated([*keys, "field"]).any():
        raise ValueError("Duplicate geometry result for a dataset, text field, encoder and decision model")
    for column in ("spearman", "null_mean", "neighbour_overlap", "chance_overlap"):
        if column not in frame:
            frame[column] = np.nan
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["measured"] = frame.status.eq("measured") if "status" in frame else frame.spearman.notna()
    metrics = ["spearman", "null_mean", "neighbour_overlap", "chance_overlap"]
    frame.loc[~frame.measured, metrics] = np.nan
    groups = frame.groupby(keys, sort=False)
    out = groups[metrics].mean()
    out["fields"] = groups.measured.sum()
    out["undefined_fields"] = groups.size() - out["fields"]
    return out.reset_index()[columns]


def geometry_summary(comparisons: pd.DataFrame, metric: str = "spearman", **bootstrap) -> pd.DataFrame:
    """Equal-dataset mean of `metric` per model and encoder, with its reference (null or chance)."""
    by_dataset = geometry_by_dataset(comparisons)
    out = summarize(by_dataset, ["provider", "encoder"], metric, **bootstrap)
    reference = "null_mean" if metric == "spearman" else "chance_overlap"
    if out.empty:
        return out.assign(reference=pd.Series(dtype=float))
    means = by_dataset.groupby(["provider", "encoder"], sort=False)[reference].mean().rename("reference")
    return out.merge(means.reset_index(), on=["provider", "encoder"], how="left")


def encoder_reference_summary(references: pd.DataFrame, metric: str = "spearman") -> pd.DataFrame:
    """Encoder-encoder agreement on the same field samples: fields within dataset, then datasets."""
    columns = ["left_encoder", "right_encoder", "datasets", "mean"]
    if references.empty or metric not in references:
        return pd.DataFrame(columns=columns)
    frame = references.copy()
    if frame.duplicated(["dataset", "field", "left_encoder", "right_encoder"]).any():
        raise ValueError("Duplicate encoder reference for a dataset and text field")
    frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    per = frame.dropna(subset=[metric]).groupby(["left_encoder", "right_encoder", "dataset"])[metric].mean()
    out = per.groupby(["left_encoder", "right_encoder"]).agg(datasets="size", mean="mean").reset_index()
    return out[columns]


# ------------------------------------------------------------------------------ A synthesis


def model_map_table(a1_values: pd.DataFrame, excess: pd.DataFrame, properties: pd.DataFrame) -> pd.DataFrame:
    """One row per decision model: the Group A profile used by the synthesis map and table.

    Medians over datasets of the A1 joint-request metrics (classification AUC and regression
    rho over their nine datasets each), the A2 mean wording excess on joint requests, and the
    verified size, readout and architecture. Missing measurements stay missing.
    """
    columns = ["provider", "architecture_family", "readout_type", "parameters_billion",
               *A1_METRICS, "wording_excess_joint", "wording_excess_datasets"]
    providers = list(dict.fromkeys([*properties.provider] if not properties.empty else []))
    medians = (a1_values.groupby(["provider", "metric"]).value.median().unstack("metric")
               if not a1_values.empty else pd.DataFrame())
    wording = excess[excess["mode"].eq("joint") & excess.factor.eq("wording")].set_index("provider") \
        if not excess.empty else pd.DataFrame()
    rows = []
    for provider in providers:
        props = properties.set_index("provider").loc[provider]
        row = {"provider": provider, "architecture_family": props.get("architecture_family"),
               "readout_type": props.get("readout_type"),
               "parameters_billion": pd.to_numeric(props.get("parameters_billion"), errors="coerce")}
        for metric in A1_METRICS:
            row[metric] = medians.loc[provider, metric] if provider in medians.index and metric in medians else np.nan
        row["wording_excess_joint"] = wording["mean"].get(provider, np.nan) if not wording.empty else np.nan
        row["wording_excess_datasets"] = wording["datasets"].get(provider, 0) if not wording.empty else 0
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def a2_margin_tests(framework: dict, contrast: str = "average_vs_original") -> pd.DataFrame | None:
    """Holm p and Bayesian posteriors per model and factor from an approved A2 framework run.

    ``framework`` is `learner_scores.run_application("A2_stability")`. None until the framework
    is approved and at least one factor group was compared, so the forest margin stays empty.
    """
    if not framework or framework.get("status") != "compared":
        return None
    parts = []
    for group in framework.get("groups", []):
        factor, _, name = group["group"].partition("/")
        if name != contrast or group.get("status") != "compared":
            continue
        table = group["table"]
        parts.append(table.assign(provider=table.learner, factor=factor)[
            ["provider", "factor", "p_holm", "bayes_p_worse", "bayes_p_equivalent", "bayes_p_better"]])
    return pd.concat(parts, ignore_index=True) if parts else None


def cohort_frames(frames, roster):
    """Select per-provider A2/A3 rows for the named cohort, retaining their measured coverage."""
    return {key: table[table.provider.isin(roster)].copy() if "provider" in table else table
            for key, table in frames.items()}


# ------------------------------------------------------------------------------ Presentation helpers
# Added for the December 2026 figure revision. Each reads exported tables only and derives one
# descriptive quantity; the functions above keep their behaviour.


def overconfidence_by_dataset(reliability: pd.DataFrame) -> pd.DataFrame:
    """Signed calibration gap per classification dataset and model: mean top-label confidence - accuracy.

    Exact from the exported reliability bins (count-weighted bin means equal the means over every
    scored joint request). Positive = over-confident; its absolute value never exceeds the ECE.
    """
    columns = ["dataset_id", "task", "provider", "metric", "value"]
    if reliability.empty:
        return pd.DataFrame(columns=columns)
    used = reliability[reliability["count"].gt(0)]
    weighted = used.assign(gap=used["count"] * (used.mean_confidence - used.accuracy))
    task = "task_type" if "task_type" in weighted else "task"
    if task not in weighted:
        weighted = weighted.assign(task=np.where(weighted.dataset_id.str.startswith("BIN"), "binary_classification",
                                                 "multiclass_classification"))
    out = weighted.groupby(["dataset_id", task, "provider"], sort=False).agg(gap=("gap", "sum"), n=("count", "sum"))
    out = (out.gap / out.n).rename("value").reset_index().rename(columns={task: "task"})
    return out.assign(metric="overconfidence")[columns]


def a1_profile_values(shape: pd.DataFrame, loo: pd.DataFrame, quality: pd.DataFrame,
                      reliability: pd.DataFrame, mode: str = "joint") -> pd.DataFrame:
    """`a1_dataset_values` plus the classification over-confidence (joint requests only)."""
    values = a1_dataset_values(shape, loo, quality, mode)
    parts = [p for p in (values, overconfidence_by_dataset(reliability)) if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else values


def mode_shift_by_dataset(shape: pd.DataFrame, metric: str = "mean_normalized_entropy") -> pd.DataFrame:
    """Per dataset and model: joint minus per-column value of `metric` (fields averaged first)."""
    keys = ["dataset_id", "task", "provider"]
    joint = _per_dataset(shape, "joint", metric).set_index(keys).value
    column = _per_dataset(shape, "per_column", metric).set_index(keys).value
    return (joint - column).dropna().rename("value").reset_index()


def answer_preference(distributions: pd.DataFrame, shape: pd.DataFrame, mode: str = "joint") -> pd.DataFrame:
    """Long table of where each model puts its answers (one request mode, distinct inputs).

    ``binary_p_positive``: median over distinct inputs of the positive-class probability.
    ``regression_level``: median expected level (-4 to +4). ``regression_spread``: mean
    within-input SD over the nine levels. Text fields are averaged with equal weight.
    """
    columns = ["dataset_id", "dataset", "task", "provider", "metric", "value"]
    keys = ["dataset_id", "dataset", "task", "provider"]
    parts = []
    if not distributions.empty:
        frame = distributions[distributions.representation.eq(mode) & distributions.weighting.eq("unique_inputs")
                              & distributions.variable.eq("main_scalar")
                              & distributions.task.eq("binary_classification")]
        parts.append(frame.groupby(keys, sort=False)["median"].mean().rename("value").reset_index()
                     .assign(metric="binary_p_positive"))
    if not shape.empty and "expected_level_median" in shape:
        frame = shape[shape.representation.eq(mode) & shape.weighting.eq("unique_inputs") & shape.task.eq("regression")]
        for column, metric in (("expected_level_median", "regression_level"), ("mean_level_std", "regression_spread")):
            parts.append(frame.groupby(keys, sort=False)[column].mean().rename("value").reset_index()
                         .assign(metric=metric))
    parts = [p[columns] for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)


def agreement_matrices(pairs: pd.DataFrame, mode: str = "joint") -> dict:
    """Top-answer agreement per model pair, classification and regression kept apart.

    Returns {family: (symmetric DataFrame of equal-dataset means, datasets)}; text groups are
    averaged within a dataset first. Binary and multiclass share the quantity (identical most
    probable class) and form the classification family; regression uses the modal level.
    """
    from src.evaluation.decision_comparison import dataset_balanced

    out = {}
    if pairs.empty or "top_agreement" not in pairs:
        return out
    frame = pairs[pairs.representation.eq(mode) & pairs.weighting.eq("unique_inputs")]
    for family, tasks in (("classification", CLASSIFICATION), ("regression", ("regression",))):
        rows = frame[frame.task.isin(tasks)]
        if rows.empty:
            continue
        means = dataset_balanced(rows, ["model_a", "model_b"], ["top_agreement"])
        names = sorted(set(means.model_a) | set(means.model_b))
        matrix = pd.DataFrame(np.nan, index=names, columns=names)
        for row in means.itertuples():
            matrix.loc[row.model_a, row.model_b] = matrix.loc[row.model_b, row.model_a] = row.top_agreement
        out[family] = (matrix, int(rows.dataset_id.nunique()))
    return out


def flip_rate_by_dataset(mode_effects: pd.DataFrame, mode: str = "joint") -> pd.DataFrame:
    """Per dataset, model and factor in one request mode: top-answer flip rate and mean change."""
    per = excess_by_dataset(mode_effects)
    return per[per["mode"].eq(mode)][["dataset", "provider", "factor", "flip_rate", "mean_tv"]].reset_index(drop=True)


def geometry_dataset_context(comparisons: pd.DataFrame, references: pd.DataFrame,
                             metric: str = "spearman") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per dataset: each model's value averaged over encoders, and the encoder-encoder mean.

    Returns (models: dataset, provider, value, reference) and (encoders: dataset, value); fields
    are averaged within a dataset first. The reference is the null (spearman) or chance overlap.
    """
    per = geometry_by_dataset(comparisons)
    reference = "null_mean" if metric == "spearman" else "chance_overlap"
    models = (per.groupby(["dataset", "provider"], sort=False)[[metric, reference]].mean()
              .rename(columns={metric: "value", reference: "reference"}).reset_index())
    if references.empty or metric not in references:
        return models, pd.DataFrame(columns=["dataset", "value"])
    frame = references.assign(**{metric: pd.to_numeric(references[metric], errors="coerce")}).dropna(subset=[metric])
    encoders = (frame.groupby(["dataset", "left_encoder", "right_encoder"])[metric].mean()
                .groupby("dataset").mean().rename("value").reset_index())
    return models, encoders


def a0_replay_gaps(parity: pd.DataFrame, batches: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per model: largest saved-versus-replayed gap of the original requests (pp) and,
    where diagnosed, the gap after restoring the archived extraction batch and between two
    identical singleton calls (`original_parity_table`, `batch_parity_table`)."""
    out = parity[["provider", "datasets", "requests", "exact", "largest difference (pp)"]].rename(
        columns={"largest difference (pp)": "singleton_gap_pp"}).copy()
    for column in ("batch_gap_pp", "repeat_gap_pp", "batch_exact"):
        out[column] = np.nan
    if batches is not None and not batches.empty:
        b = batches.set_index("provider")
        for column, source in (("batch_gap_pp", "max batch gap (pp)"), ("repeat_gap_pp", "max repeat gap (pp)"),
                               ("batch_exact", "exact in archived batch")):
            out[column] = out.provider.map(b[source]).astype(float)
    return out

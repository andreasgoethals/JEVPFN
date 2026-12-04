"""Deterministic Group B export fixtures, built through the real export code.

Synthetic fold records in the exact `benchmark_export.collect_folds` schema (RECIPE_COLUMNS,
`recipe_id`, `metric`, `value`, category labels) for the real 18 selected datasets (3 binary,
6 multiclass, 9 regression, with their real text-column and class counts), the 17 configured
decision models, the 7 predictors and 5 outer folds. B1/B2/B6/B5 tables come from
`benchmark_export.build_tables`; B3 tables from the same `group_b` functions the export calls
(its dataset properties need the raw data, so they are synthesised in the exported columns).
`exports()` round-trips every table through `study_export.write_export` and
`benchmark_export.read`, so figures see exactly the Parquet schema a notebook reads.

Values are invented; they only exercise shapes, scales and edge cases (negative gains, a
near-perfect baseline, one-text-column datasets). Never use them as results.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np
import pandas as pd

from decisionlift.core.registry import semantics_catalog
from decisionlift.evaluations.B import complementarity
from decisionlift.evaluations.common import gains as group_b
from decisionlift.evaluations.common.campaign import PROBE_VIEWS
from decisionlift.evaluations.common.cohorts import RECIPE_COLUMNS
from decisionlift.evaluations.common.endpoints import HEADLINES
from decisionlift.evaluations.common.predictors import MAIN_MODELS, TEXT_MODELS
from study import group_b_export as benchmark_export

SEED = 20261123
ENCODERS = ("e5_small_v2", "e5_large_v2", "qwen3_embedding_0_6b")
CATEGORY_COLUMNS = ("phase", "dataset_id", "task_type", "model_id", "feature_set", "provider",
                    "encoder", "pca_scope", "probe_view", "metric", "view", "checkpoint_id",
                    "split_id", "recipe_id")


@lru_cache(maxsize=1)
def datasets() -> pd.DataFrame:
    """The 18 selected datasets with task, text columns, non-text columns and classes."""
    from decisionlift.core.registry import load_catalog, selected_entries
    from decisionlift.core.utils.config import load_yaml

    semantics = semantics_catalog()["datasets"]
    rows = []
    for entry in selected_entries(load_catalog(), load_yaml("B1")):
        task = semantics[entry["id"]]["task_type"]
        summary = entry["paper_summary"]
        rows.append({"dataset_id": entry["id"], "task_type": task, "rows": summary["rows"],
                     "text_columns": summary["text_columns"],
                     "non_text_columns": summary["non_text_columns"],
                     "classes": len(semantics[entry["id"]].get("classes", []))})
    return pd.DataFrame(rows)


def roster() -> list[str]:
    return benchmark_export.decision_roster("all")


class _Generator:
    """Shared latent structure: dataset text value, model quality, predictor sensitivity."""

    def __init__(self, seed=SEED):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.seed = seed
        self.data = datasets().set_index("dataset_id")
        n = len(self.data)
        cls = self.data.task_type.ne("regression").to_numpy()
        self.base = pd.Series(np.where(cls, rng.uniform(0.66, 0.93, n), rng.uniform(0.18, 0.78, n)),
                              index=self.data.index)
        self.base.iloc[1] = 0.93  # complete comparison panel; ceiling exclusion has a separate fixture
        scale = np.where(cls, 0.018, 0.07)
        self.value = pd.Series(rng.normal(0.7, 0.8, n) * scale, index=self.data.index)
        self.noise = pd.Series(np.where(cls, 0.004, 0.015), index=self.data.index)
        models = roster()
        self.quality = pd.Series(np.sort(rng.normal(1.0, 0.35, len(models)))[::-1], index=models)
        self.sensitivity = pd.Series(rng.uniform(0.6, 1.3, len(MAIN_MODELS)), index=MAIN_MODELS)
        self.offset = {(d, m): rng.normal(0, 0.015) for d in self.data.index for m in MAIN_MODELS}

    def width(self, dataset, kind):
        row = self.data.loc[dataset]
        per = 1 if row.task_type == "binary_classification" else (
            9 if row.task_type == "regression" else row.classes)
        return {"per_column": per * row.text_columns, "joint": per,
                "both": per * row.text_columns + (per if row.text_columns > 1 else 0)}[kind]

    def baseline(self, dataset, model):
        return float(np.clip(self.base[dataset] + self.offset[dataset, model], 0.05, 0.97))

    def gain(self, dataset, model, factor):
        headroom = 1 - self.baseline(dataset, model)
        raw = self.value[dataset] * self.sensitivity[model] * factor
        return float(np.clip(raw, -0.5 * headroom, 0.7 * headroom))


def _record(dataset, task, phase, model, feature_set, *, fold, metric, value, **fields):
    row = dict.fromkeys(RECIPE_COLUMNS)
    row.update(phase=phase, dataset_id=dataset, task_type=task, model_id=model,
               checkpoint_id=f"{model}-checkpoint", feature_set=feature_set, view="main",
               split_id=f"split-{dataset}", outer_fold=fold, metric=metric, value=value, **fields)
    if fields.get("provider") and task == "regression":
        row["view"] = "probabilities"
    identity = [row[c] for c in RECIPE_COLUMNS if c != "outer_fold"]
    row["recipe_id"] = "r" + hashlib.sha256("|".join(map(str, identity)).encode()).hexdigest()[:16]
    return row


def _arm(rows, gen, dataset, model, phase, feature_set, gain, width, *, seconds=1.0, **fields):
    task = gen.data.loc[dataset, "task_type"]
    identity = repr((gen.seed, dataset, model, phase, feature_set, sorted(fields.items()))).encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(identity).digest()[:8], "big"))
    for fold in range(5):
        noise = rng.normal(0, gen.noise[dataset])
        value = gen.baseline(dataset, model) + gain + noise
        value = float(min(value, 0.999)) if task != "regression" else float(value)
        for metric, number in ((HEADLINES[task], value), ("columns.representation", width),
                               ("seconds.fit", seconds * (1 + 0.1 * fold))):
            rows.append(_record(dataset, task, phase, model, feature_set, fold=fold,
                                metric=metric, value=number, **fields))


def _categorise(rows) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=[*RECIPE_COLUMNS, "recipe_id", "metric", "value"])
    for column in CATEGORY_COLUMNS:
        frame[column] = frame[column].astype("category")
    return frame


VIEW_FACTOR = {"per_column": 0.85, "joint": 0.9, "both": 1.0}
FEATURE_SET = {"per_column": "non_text_plus_per_column", "joint": "non_text_plus_joint",
               "both": "non_text_plus_both"}


def folds(phases=("B1",), *, predictors=MAIN_MODELS, seed=SEED) -> pd.DataFrame:
    """Complete five-fold records of the requested phases (B5 lives in `size_folds`)."""
    gen = _Generator(seed)
    rows = []
    for dataset, info in gen.data.iterrows():
        single = info.text_columns == 1
        for model in predictors:
            if "B1" in phases:
                _arm(rows, gen, dataset, model, "B1", "non_text", 0.0, 0)
                # Without the text-presence flags (owner-approved 2 December 2026).
                _arm(rows, gen, dataset, model, "B1", "structured_only",
                     gen.gain(dataset, model, -0.1), 0)
                for provider, quality in gen.quality.items():
                    for view in ("per_column", "joint", "both"):
                        # One text column: the three views are the same block (deduplicated).
                        factor = 0.95 if single else VIEW_FACTOR[view]
                        _arm(rows, gen, dataset, model, "B1", FEATURE_SET[view],
                             gen.gain(dataset, model, quality * factor), gen.width(dataset, view),
                             provider=provider)
            if "B2" in phases:
                for i, encoder in enumerate(ENCODERS):
                    for scope, components in (("per_column", 32), ("joint", 64)):
                        width = components * (info.text_columns if scope == "per_column" else 1)
                        _arm(rows, gen, dataset, model, "B2", "non_text_plus_frozen_e5",
                             gen.gain(dataset, model, 0.55 + 0.08 * i - 0.1 * (scope == "joint")),
                             width, encoder=encoder, pca_scope=scope, pca_components=components)
                for provider, quality in gen.quality.items():
                    _arm(rows, gen, dataset, model, "B2", "non_text_plus_both_plus_frozen_e5",
                         gen.gain(dataset, model, quality * 1.05 + 0.15),
                         gen.width(dataset, "both") + 32 * info.text_columns, provider=provider,
                         encoder="e5_small_v2", pca_scope="per_column", pca_components=32)
            if "B3" in phases:
                for scope, components in (("per_column", 32), ("joint", 64)):
                    width = components * (info.text_columns if scope == "per_column" else 1)
                    _arm(rows, gen, dataset, model, "B3", "non_text_plus_tar",
                         gen.gain(dataset, model, 1.2 - 0.1 * (scope == "joint")), width,
                         encoder="e5_small_v2_tar", pca_scope=scope, pca_components=components,
                         seconds=4.0)
                for provider, quality in gen.quality.items():
                    _arm(rows, gen, dataset, model, "B3", "non_text_plus_tar_plus_both",
                         gen.gain(dataset, model, quality * 1.05 + 0.25),
                         gen.width(dataset, "both") + 32 * info.text_columns, provider=provider,
                         encoder="e5_small_v2_tar", pca_scope="per_column", pca_components=32,
                         seconds=4.0)
                for i, encoder in enumerate(ENCODERS):
                    for view in PROBE_VIEWS:
                        _arm(rows, gen, dataset, model, "B3",
                             "non_text_plus_supervised_probe",
                             gen.gain(dataset, model, 1.1 + 0.05 * i - 0.1 * (view == "joint")),
                             gen.width(dataset, view), encoder=encoder, probe_view=view)
            if "B6" in phases and info.text_columns >= 2:
                weights = gen.rng.dirichlet(np.ones(info.text_columns))
                for provider, quality in gen.quality.items():
                    full = gen.gain(dataset, model, quality * VIEW_FACTOR["per_column"])
                    for column in range(info.text_columns):
                        _arm(rows, gen, dataset, model, "B6",
                             "non_text_plus_per_column_without_one_text",
                             full * (1 - weights[column]),
                             gen.width(dataset, "per_column") - gen.width(dataset, "joint"),
                             provider=provider, dropped_text_column=column)
        if "B4" in phases:
            for i, model in enumerate(TEXT_MODELS):
                _arm(rows, gen, dataset, "catboost", "B4", "original_features",
                     gen.gain(dataset, "catboost", 1.4 - 0.3 * i), 0, seconds=60.0)
                rows[-15:] = [dict(r, model_id=model, checkpoint_id=f"{model}-checkpoint")
                              for r in rows[-15:]]
    frame = _categorise(rows)
    if "B4" in phases:  # recipe ids of renamed native rows stay unique per system
        native = frame.phase.eq("B4")
        recipe_id = frame.recipe_id.astype(str)
        recipe_id.loc[native] = recipe_id[native] + "-" + frame.loc[native, "model_id"].astype(str)
        frame["recipe_id"] = recipe_id.astype("category")
    return frame


def size_folds(*, predictors=MAIN_MODELS, seed=SEED) -> pd.DataFrame:
    """B6 records: baseline, 17 decision 'both' arms, 3 frozen encoders and the classifier per
    training size and draw (main: 18 datasets at 128-2,048; extended: 7 datasets to 16,384)."""
    from decisionlift.evaluations.common import data_efficiency

    cfg = data_efficiency.config()
    gen = _Generator(seed)
    extended = set(cfg["curves"]["extended"]["datasets"])
    rows = []
    for dataset in gen.data.index:
        sizes = cfg["curves"]["extended" if dataset in extended else "main"]["sizes"]
        for size in sizes:
            shrink = np.log2(size / 128) / 7  # 0 at 128, 1 at 16,384
            for draw in range(data_efficiency.draws_for(size, cfg)):
                for model in predictors:
                    common = dict(training_size=size, draw=draw)
                    lift = -0.12 * (1 - shrink) * (1 - gen.baseline(dataset, model))
                    arms = [("non_text", {}, 0.0)]
                    arms += [("non_text_plus_both", {"provider": p}, q * (1.4 - 0.6 * shrink))
                             for p, q in gen.quality.items()]
                    arms += [("non_text_plus_frozen_e5", {"encoder": e, "pca_scope": "per_column",
                                                          "pca_components": 32}, 0.3 + 0.5 * shrink)
                             for e in ENCODERS]
                    arms += [("non_text_plus_supervised_probe",
                              {"encoder": "e5_small_v2", "probe_view": "per_column"}, 0.2 + 1.0 * shrink)]
                    for feature_set, fields, factor in arms:
                        gain = lift + (gen.gain(dataset, model, factor) if factor else 0.0)
                        _arm(rows, gen, dataset, model, "B5", feature_set,
                             gain, 0, **common, **fields)
    frame = _categorise([r for r in rows if r["metric"] != "columns.representation"])
    frame["split_id"] = (frame.split_id.astype(str) + "-" + frame.training_size.astype(str) + "-"
                         + frame.draw.astype(str)).astype("category")
    return frame


# ------------------------------------------------------------------------------- B2, B3 extras


def complementarity_pairs(gains: pd.DataFrame, seed=SEED) -> pd.DataFrame:
    """Rows in `complementarity.PAIR_COLUMNS` for every decision x (frozen | TAR) pair."""
    rng = np.random.default_rng(seed)
    decision = gains[gains.family.eq("decision")]
    others = gains[gains.family.isin(["frozen", "tar"])][["dataset_id", "model_id", "representation",
                                                           "family"]]
    pairs = decision[["dataset_id", "task_type", "model_id", "representation"]].merge(
        others, on=["dataset_id", "model_id"], suffixes=("", "_other"))
    parts = pairs.representation.str.split("/")
    n = len(pairs)
    rows = 1000
    k = int(np.ceil(0.1 * rows))
    chance = k * k / rows / (2 * k - k * k / rows)
    return pd.DataFrame({
        "dataset_id": pairs.dataset_id, "task_type": pairs.task_type, "model_id": pairs.model_id,
        "checkpoint_id": pairs.model_id + "-checkpoint", "decision_representation": pairs.representation,
        "decision_mode": parts.str[1], "provider": parts.str[2],
        "other_representation": pairs.representation_other,
        "other_family": pairs.family.map({"frozen": "embedding", "tar": "tar"}), "n_rows": rows,
        "spearman_rho": np.clip(rng.normal(0.35, 0.15, n), -1, 1), "top_k": k,
        "jaccard_top": np.clip(chance + rng.normal(0.12, 0.05, n), 0, 1), "jaccard_chance": chance,
    }, columns=complementarity.PAIR_COLUMNS)


def b6_properties(seed=SEED) -> pd.DataFrame:
    """Label-free dataset properties in the exported columns (dataset_covariates + redundancy)."""
    rng = np.random.default_rng(seed + 3)
    info = datasets()
    median_chars = np.exp(rng.uniform(np.log(8), np.log(900), len(info)))
    return pd.DataFrame({
        "dataset_id": info.dataset_id, "task_type": info.task_type, "n_rows": info.rows,
        "n_text_fields": info.text_columns, "n_non_text_fields": info.non_text_columns,
        "n_classes": np.where(info.task_type.eq("regression"), np.nan, info.classes.clip(lower=2)),
        "median_text_chars": median_chars, "missing_text_share": rng.uniform(0, 0.4, len(info)),
        "repeated_text_share": rng.uniform(0, 0.9, len(info)),
        "unseen_text_share": rng.uniform(0.1, 1, len(info)),
        "free_text_share": rng.uniform(0, 1, len(info)),
        "log10_n_rows": np.log10(info.rows), "log10_median_text_chars": np.log10(median_chars),
        "decision_redundancy_r2": rng.uniform(0.05, 0.7, len(info)),
        "pilot_redundancy_r2": rng.uniform(0.0, 0.75, len(info)),
    })


def b6_group_a(seed=SEED) -> dict[str, pd.DataFrame]:
    """A1/A2 export tables per decision model x dataset (joint requests, distinct inputs)."""
    rng = np.random.default_rng(seed + 4)
    info = datasets()
    models = roster()
    cells = pd.DataFrame([(p, d, t) for p in models for d, t in zip(info.dataset_id, info.task_type)],
                         columns=["provider", "dataset_id", "task_type"])
    n = len(cells)
    common = cells.assign(representation="joint", weighting="unique_inputs")
    shape = common.assign(mean_top_probability=rng.uniform(0.5, 0.95, n))
    consensus = common.assign(distance=rng.uniform(0.05, 0.4, n), top_agreement=rng.uniform(0.4, 0.95, n))
    metric = np.where(cells.task_type.eq("binary_classification"), "roc_auc",
                      np.where(cells.task_type.eq("regression"), "spearman_expected_level", "roc_auc_ovr_macro"))
    ece = cells[cells.task_type.ne("regression")]
    ece = ece.assign(value=rng.uniform(0.02, 0.2, len(ece)))
    quality = pd.concat([cells.assign(metric=metric, value=rng.uniform(0.2, 0.85, n)),
                         ece.assign(metric="ece")],
                        ignore_index=True)
    stability = pd.concat([cells.rename(columns={"dataset_id": "dataset"}).assign(
        mode="joint", variant=variant, excess_tv=rng.uniform(0.0, 0.12, n))
        for variant in ("paraphrase_1", "option_order")], ignore_index=True)
    profile = pd.DataFrame({"provider": models,
                            "parameters_billion": rng.choice([2, 3, 4, 9, 27, 31], len(models)).astype(float)})
    return {"quality": quality, "output_shape": shape, "loo_consensus": consensus,
            "a2_mode_effects": stability, "model_profile": profile}


def b6_model_diagnostics(seed=SEED) -> pd.DataFrame:
    a = b6_group_a(seed)
    return group_b.model_diagnostics(a["quality"], a["output_shape"], a["loo_consensus"],
                                     a["model_profile"], a["a2_mode_effects"])


def b6_row_cohorts(seed=SEED) -> pd.DataFrame:
    """B3 per-dataset, per-predictor row benefits over the complete model roster."""
    rng = np.random.default_rng(seed + 5)
    axes = {"availability": ["present", "absent"], "length": [f"bin_{i}" for i in range(4)] + ["missing"],
            "baseline_entropy": ["0", "1", "2", "3"],
            "decision_confidence": ["lt_0.5", "0.5_to_0.7", "0.7_to_0.9", "ge_0.9"],
            "decision_agreement": ["lt_0.5", "0.5_to_0.75", "0.75_to_1", "unanimous"]}
    rows = []
    for dataset, info in datasets().set_index("dataset_id").iterrows():
        task = info.task_type
        for model in MAIN_MODELS:
            for mode in ("per_column", "joint", "both"):
                for axis, cohorts in {"all": ["all"], **axes}.items():
                    for i, cohort in enumerate(cohorts):
                        rows.append({"dataset": dataset, "task": task, "phase": "B1", "model": model,
                                     "checkpoint": f"{model}-checkpoint", "features": FEATURE_SET[mode],
                                     "representation": f'{{"mode": "{mode}"}}', "axis": axis,
                                     "cohort": cohort, "interpretation": "pre-specified",
                                     "benefit": float(rng.normal(0.01 * (i + 1) - 0.01, 0.01))})
    return pd.DataFrame(rows)


def b6_tables(e1_folds: pd.DataFrame, *, n_permutations=200, n_shuffles=50, n_boot=50) -> dict:
    """B6 tables through the export's own `benchmark_export.b6_tables` (raw data, Group A
    exports and row-benefit measurements replaced by fixtures)."""
    from copy import deepcopy

    from decisionlift.core.utils.config import load_yaml

    cfg = deepcopy(load_yaml("B6"))
    cfg["moderators"].update(n_permutations=n_permutations, n_boot=n_boot)
    cfg["predict_in_advance"]["n_shuffles"] = n_shuffles
    head = group_b.headline(e1_folds)
    gains = group_b.dataset_gains(group_b.fold_gains(head))
    gains = gains[gains.family.ne("without_text")].reset_index(drop=True)
    properties = b6_properties()
    pilot = dict(zip(properties.dataset_id, properties.pilot_redundancy_r2))
    models = roster()
    redundancy = pd.DataFrame([{"dataset_id": d, "provider": p, "status": "computed", "rows": 1000,
                                "r2": r + 0.01 * i, "pilot_r2": pilot[d] + 0.01 * i, "top_agreement": 0.8}
                               for d, r in zip(properties.dataset_id, properties.decision_redundancy_r2)
                               for i, p in enumerate(models)])
    built = benchmark_export.b6_tables(gains, head, roster=models, properties=properties,
                                       redundancy=redundancy, group_a=b6_group_a(), measured=pd.DataFrame(),
                                       cfg=cfg)
    return {
        "coverage": benchmark_export.coverage(e1_folds, benchmark_export.STUDIES["B6"]["phases"]),
        "folds": e1_folds, "dataset_gains": gains, "summary": group_b.summarize(gains),
        **built, "row_cohorts": b6_row_cohorts(),
    }


def tables(study: str) -> dict[str, pd.DataFrame]:
    """Every table of one study's export, in memory."""
    if study == "B1":
        return benchmark_export.build_tables("B1", folds(("B1",)), cohort="all")
    if study in ("B2", "B3"):
        built = benchmark_export.build_tables(study, folds(("B1", study)), cohort="all")
        pairs = complementarity_pairs(built["dataset_gains"])
        built.update(complementarity_pairs=pairs,
                     complementarity_summary=complementarity.complementarity_summary(pairs, roster=roster(), n_boot=200))
        return built
    if study == "B6":
        return b6_tables(folds(("B1", "B2", "B3", "B6")))
    if study == "B5":
        return benchmark_export.build_tables("B5", size_folds(), cohort="all")
    if study == "B4":
        return benchmark_export.build_tables("B4", folds(("B1", "B4")), cohort="all")
    raise KeyError(study)


def export(study: str, folder) -> tuple[dict, dict]:
    """Write one study's tables as a real export ZIP in `folder` and read it back verified."""
    from pathlib import Path

    from decisionlift.evaluations.common import study_export

    built = {name: benchmark_export._parquet_safe(frame) for name, frame in tables(study).items()}
    target = Path(folder) / benchmark_export.STUDIES[study]["file"]
    study_export.write_export(target, {n: built[n] for n in benchmark_export.tables_for(study)},
                              schema=benchmark_export.SCHEMA,
                              identity=benchmark_export.analysis_identity(study, "all"),
                              origin="fixture:synthetic", extra={"study": study, "headlines": HEADLINES})
    return benchmark_export.read(study, target=target, cohort="all")

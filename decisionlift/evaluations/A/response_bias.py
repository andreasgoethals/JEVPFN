"""A1/response_bias: systematic leans of the decision models (owner request, 2 December 2026).

A separate A1 section so the published A1 comparison export and its analysis identity
(`comparison_report.analysis_identity`) stay valid. Two layers:

(a) Compact-export metrics, computed locally by the A1 notebook from the existing A1 and A2
    exports (nothing recomputed from stores, no target labels):

    * regression lean: mean expected evidence level (-4..+4) against the neutral 0, and the
      share of distinct inputs clearly above (>= +0.5) and below (< -0.5) neutral;
    * binary lean: mean P(positive) against 0.5 (descriptive; the class prior is unknown here);
    * a paired position contrast for multiclass questions from the A2 option-order intervention:
      reversing the option list moves class i from position i to K-1-i, so with an additive
      position effect b_j the signed change of class i is b_(K-1-i) - b_i and the position
      contrast d_j = b_j - b_(K-1-j) = (signed_(K-1-j) - signed_j) / 2. The first-listed
      contrast is d_0. Under the additive model, positive values favour first over last.
    * observational first-option share: the share of distinct joint inputs whose unique top
      answer is the first listed class, against the uniform 1/K (no label involved).

(b) Full-store metrics (`build`, a Mindwell CPU job reading the complete PROJECT stores; the
    notebook renders the compact ZIP). Per model x dataset x request mode x text group:

    * calibration-in-the-large: binary mean P(positive) minus the observed positive rate;
      multiclass total variation between the mean predicted class vector and the observed
      class distribution, plus the first-listed mass against the observed share of that class
      (labels are used for this after-the-fact description only, rows with that request only);
    * length sensitivity on distinct requests (label-free): Spearman correlation of the request
      text length (characters of the field values in ``text_json``) with the main scalar
      (P(positive), expected level, or first-listed mass) and with confidence
      (binary |p - 0.5|, otherwise the top probability);
    * joint versus per-column coherence on distinct joint inputs with >= 2 nonempty fields:
      Spearman and mean absolute difference between the joint scalar and the mean per-column
      scalar (multiclass: total variation between the joint and mean per-column vectors).

The computations are pure functions on arrays/DataFrames; only `build` touches stores.
Nothing here selects a model, feature set, predictor or benchmark setting.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, nullcontext
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from decisionlift.core.provenance import run_identity, versions
from decisionlift.core.registry import semantics_catalog
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.serialization import digest, file_sha256
from decisionlift.evaluations.common import study_export

SCHEMA = "jevpfn.a1.response_bias.v1"
SECTION = "A1/response_bias"
TABLES = ("inventory", "calibration", "length_sensitivity", "coherence")
LEVELS = np.arange(-4, 5, dtype=float)
TIED = -99  # `decision_comparison.TIED`: an exact top tie is no answer for any position.
KEYS = ["dataset_id", "task", "provider", "representation", "group"]


def section_config() -> dict:
    return load_yaml(SECTION)


# ============================================================ (a) compact-export metrics


def _unique_inputs(table: pd.DataFrame, mode: str | None) -> pd.DataFrame:
    frame = table[table.weighting.eq("unique_inputs")]
    return frame if mode is None else frame[frame.representation.eq(mode)]


def regression_lean(output_shape: pd.DataFrame, level_histogram: pd.DataFrame | None = None,
                    *, neutral: float = 0.0, clear_margin: float = 0.5) -> pd.DataFrame:
    """Per dataset x model x request mode: mean expected level minus neutral (text groups equal).

    With the A1 level histogram, also the share of distinct inputs clearly above (>= +margin)
    and clearly below (< -margin) neutral and their difference (bin resolution of the export).
    """
    keys = ["dataset_id", "task", "provider", "representation"]
    shape = _unique_inputs(output_shape, None)
    shape = shape[shape.task.eq("regression")]
    out = (shape.groupby(keys, sort=False)[["expected_level_mean", "expected_level_median"]].mean()
           .reset_index())
    out["lean"] = out.expected_level_mean - neutral
    if level_histogram is not None and not level_histogram.empty:
        hist = _unique_inputs(level_histogram, None)
        hist = hist[hist.task.eq("regression")]
        above = hist.lower.ge(neutral + clear_margin - 1e-9)
        below = hist.upper.le(neutral - clear_margin + 1e-9)
        shares = (hist.assign(above=hist.fraction.where(above, 0.0), below=hist.fraction.where(below, 0.0))
                  .groupby([*keys, "group"], sort=False)[["above", "below"]].sum()
                  .groupby(keys, sort=False).mean().reset_index()
                  .rename(columns={"above": "share_clearly_above", "below": "share_clearly_below"}))
        out = out.merge(shares, on=keys, how="left")
        out["share_balance"] = out.share_clearly_above - out.share_clearly_below
    return out


def binary_lean(distributions: pd.DataFrame) -> pd.DataFrame:
    """Per dataset x model x mode: mean P(positive) over distinct inputs minus 0.5 (groups equal)."""
    keys = ["dataset_id", "task", "provider", "representation"]
    frame = _unique_inputs(distributions, None)
    frame = frame[frame.variable.eq("main_scalar") & frame.task.eq("binary_classification")]
    out = frame.groupby(keys, sort=False)["mean"].mean().rename("mean_p_positive").reset_index()
    out["lean"] = out.mean_p_positive - 0.5
    return out


def position_contrasts(signed) -> np.ndarray:
    """d_j = b_j - b_(K-1-j) from the per-class signed change after reversing the options."""
    s = np.asarray(signed, float)
    return (s[::-1] - s) / 2


def position_effects(effects: pd.DataFrame) -> pd.DataFrame:
    """Long table: per dataset x model x original position j, the position contrast d_j.

    ``relative_position`` is j / (K-1) (0 = first listed, 1 = last listed).
    """
    columns = ["dataset_id", "provider", "classes", "position", "relative_position", "contrast",
               "measured_requests", "matched_replay_controls"]
    frame = effects[effects.variant.eq("option_order")]
    rows = []
    for record in frame.itertuples(index=False):
        signed = np.asarray(record.mean_signed, float)
        if signed.ndim != 1 or len(signed) < 2 or not np.isfinite(signed).all():
            continue
        k = len(signed)
        for j, value in enumerate(position_contrasts(signed)):
            rows.append({"dataset_id": record.dataset, "provider": record.provider, "classes": k,
                         "position": j, "relative_position": j / (k - 1), "contrast": float(value),
                         "measured_requests": getattr(record, "measured", np.nan),
                         "matched_replay_controls": getattr(record, "matched_requests", np.nan)})
    return pd.DataFrame(rows, columns=columns)


def first_listed_advantage(effects: pd.DataFrame) -> pd.DataFrame:
    """Per dataset x model: d_0 and the position slope (OLS of d_j on relative position)."""
    table = position_effects(effects)
    columns = ["dataset_id", "provider", "classes", "first_listed_advantage", "position_slope",
               "measured_requests", "matched_replay_controls"]
    if table.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for (dataset, provider), group in table.groupby(["dataset_id", "provider"], sort=False):
        x, y = group.relative_position.to_numpy(), group.contrast.to_numpy()
        rows.append({"dataset_id": dataset, "provider": provider, "classes": int(group.classes.iloc[0]),
                     "first_listed_advantage": float(y[group.position.to_numpy() == 0][0]),
                     "position_slope": float(np.polyfit(x, y, 1)[0]),
                     "measured_requests": group.measured_requests.iloc[0],
                     "matched_replay_controls": group.matched_replay_controls.iloc[0]})
    return pd.DataFrame(rows, columns=columns)


def class_counts() -> dict[str, int]:
    """Number of original classes per multiclass dataset (`dataset_semantics.yaml`)."""
    semantics = semantics_catalog()["datasets"]
    return {d: len(s["classes"]) for d, s in semantics.items()
            if s["task_type"] == "multiclass_classification"}


def joint_rows_columns(path) -> list[str]:
    import pyarrow.parquet as pq

    names = pq.read_schema(path).names
    return ["dataset_id", "task", "input_hash", "status", *[n for n in names if n.startswith("choice_")]]


def first_option_share(joint_rows: pd.DataFrame, n_classes: dict[str, int]) -> pd.DataFrame:
    """Per multiclass dataset x model: share of distinct joint inputs answering the first option.

    Exact top ties are excluded (no answer). ``excess`` is the share minus 1/K; the last listed
    option is reported alongside as a reference for primacy versus recency.
    """
    columns = ["dataset_id", "provider", "classes", "answered", "first_share", "last_share",
               "uniform", "first_excess", "last_excess"]
    frame = joint_rows[joint_rows.task.eq("multiclass_classification") & joint_rows.status.eq("compared")]
    frame = frame.drop_duplicates(["dataset_id", "input_hash"])
    rows = []
    for dataset, group in frame.groupby("dataset_id", sort=False):
        k = n_classes.get(dataset)
        if not k:
            continue
        for column in [c for c in group.columns if c.startswith("choice_")]:
            choice = group[column].dropna()
            choice = choice[choice.ne(TIED)]
            if choice.empty:
                continue
            first, last = float(choice.eq(0).mean()), float(choice.eq(k - 1).mean())
            rows.append({"dataset_id": dataset, "provider": column.removeprefix("choice_"), "classes": k,
                         "answered": len(choice), "first_share": first, "last_share": last,
                         "uniform": 1 / k, "first_excess": first - 1 / k, "last_excess": last - 1 / k})
    return pd.DataFrame(rows, columns=columns)


def model_summary(table: pd.DataFrame, value: str, keys=("provider",), **bootstrap) -> pd.DataFrame:
    """Equal-dataset mean/median per model with dataset-bootstrap 95% intervals."""
    from decisionlift.evaluations.A.group_a import summarize

    per_dataset = table.groupby([*keys, "dataset_id"], sort=False)[value].mean().reset_index()
    return summarize(per_dataset, list(keys), value, **bootstrap)


def compact_metrics(a1_frames: dict, a2_frames: dict | None = None, joint_rows: pd.DataFrame | None = None,
                    *, neutral: float = 0.0, clear_margin: float = 0.5) -> dict[str, pd.DataFrame]:
    """All compact-export tables; absent inputs give absent tables (never zeros)."""
    out = {}
    if a1_frames:
        out["regression_lean"] = regression_lean(a1_frames["output_shape"], a1_frames.get("level_histogram"),
                                                 neutral=neutral, clear_margin=clear_margin)
        out["binary_lean"] = binary_lean(a1_frames["distributions"])
    if a2_frames:
        out["position_effects"] = position_effects(a2_frames["effects"])
        out["first_listed_advantage"] = first_listed_advantage(a2_frames["effects"])
    if joint_rows is not None:
        out["first_option_share"] = first_option_share(joint_rows, class_counts())
    return out


def notebook_metrics(comparison, receipt, cohort):
    """Read the recorded joint-row companion, paired A2 results and verified full-store export."""
    from decisionlift.evaluations.A import robustness_export

    section = section_config()
    shape_frames, joint_rows = {}, None
    sources = {"A1 comparison": receipt["status"]}
    if receipt["status"] == "verified_snapshot":
        shape_frames = {name: comparison.table(name) for name in ("output_shape", "level_histogram", "distributions")}
        joint = receipt["joint_rows"]
        if joint["name"] != f"joint_rows_{joint['sha256']}.parquet" or Path(joint["name"]).name != joint["name"]:
            raise ValueError("Invalid A1 joint-row companion name")
        path = Path(receipt["path"]).with_name(joint["name"])
        sources["A1 joint rows"] = "awaiting companion"
        if path.is_file():
            if file_sha256(path) != joint["sha256"]:
                raise ValueError("A1 joint-row companion checksum differs")
            joint_rows = pd.read_parquet(path, columns=joint_rows_columns(path))
            if len(joint_rows) != joint["rows"]:
                raise ValueError("A1 joint-row companion row count differs")
            sources["A1 joint rows"] = joint["sha256"]
        sources["A1 comparison"] = receipt["sha256"]
    a2, a2_meta = robustness_export.read_export(cohort=cohort)
    if a2 and a2_meta["decision_roster"] != receipt.get("decision_roster", a2_meta["decision_roster"]):
        a2 = {}
        sources["A2 option reversal"] = "A1 and A2 rosters differ"
    else:
        sources["A2 option reversal"] = a2_meta.get("sha256", a2_meta["status"])
    compact = compact_metrics(shape_frames, a2, joint_rows, neutral=section["regression_neutral_level"],
                              clear_margin=section["regression_clear_margin"])
    full, full_meta = read_export(cohort=cohort)
    sources["A1 full-store response bias"] = (full_meta["sha256"] if full else full_meta["status"])
    return compact, full, sources


# ============================================================ (b) full-store metrics (pure)


def main_scalar(p: np.ndarray, task: str) -> np.ndarray:
    """Binary P(positive); regression expected level; multiclass first-listed mass."""
    if task == "binary_classification":
        return p[:, 1]
    if task == "regression":
        return p @ LEVELS
    return p[:, 0]


def confidence(p: np.ndarray, task: str) -> np.ndarray:
    return np.abs(p[:, 1] - 0.5) if task == "binary_classification" else p.max(axis=1)


def _spearman(x, y) -> float:
    from scipy.stats import spearmanr

    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(spearmanr(x, y).statistic)


def calibration_in_the_large(p: np.ndarray, y: np.ndarray, task: str) -> dict:
    """Labels for scoring only. ``p`` rows with a request; ``y`` class indices of those rows."""
    if task == "regression" or not len(p):
        return {}
    k = p.shape[1]
    observed = np.bincount(np.asarray(y, int), minlength=k) / len(y)
    mean = p.mean(axis=0)
    if task == "binary_classification":
        return {"mean_predicted": float(mean[1]), "observed_rate": float(observed[1]),
                "calibration_in_the_large": float(mean[1] - observed[1])}
    return {"class_mix_tv": float(np.abs(mean - observed).sum() / 2),
            "first_listed_mass": float(mean[0]), "first_listed_observed": float(observed[0]),
            "first_listed_bias": float(mean[0] - observed[0])}


def length_sensitivity(lengths: np.ndarray, p: np.ndarray, task: str) -> dict:
    """Label-free, distinct requests: rank correlation of text length with scalar and confidence."""
    return {"spearman_length_scalar": _spearman(lengths, main_scalar(p, task)),
            "spearman_length_confidence": _spearman(lengths, confidence(p, task)),
            "median_length": float(np.median(lengths)) if len(lengths) else np.nan}


def coherence(joint: np.ndarray, columns: list[np.ndarray], task: str) -> dict:
    """Joint vector versus the mean of the available per-column vectors (rows: >= 2 columns).

    ``joint`` is n x k; ``columns`` are n x k matrices with NaN rows where that field is empty.
    """
    stack = np.stack(columns)  # fields x n x k
    present = np.isfinite(stack).all(axis=2)
    usable = np.isfinite(joint).all(axis=1) & (present.sum(axis=0) >= 2)
    out = {"coherence_inputs": int(usable.sum())}
    if not usable.any():
        return out
    j = joint[usable]
    mean = np.nanmean(np.where(present[:, :, None], stack, np.nan)[:, usable], axis=0)
    if task == "multiclass_classification":
        tv = np.abs(j - mean).sum(axis=1) / 2
        return {**out, "mean_tv_joint_vs_columns": float(tv.mean())}
    js, ms = main_scalar(j, task), main_scalar(mean, task)
    return {**out, "spearman_joint_vs_columns": _spearman(js, ms),
            "mean_absolute_difference": float(np.abs(js - ms).mean()),
            "mean_signed_difference": float((js - ms).mean())}


def _first_per_input(input_ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Row indices of the first occurrence of each distinct request among ``mask`` rows."""
    rows = np.flatnonzero(mask)
    _, first = np.unique(input_ids[rows], return_index=True)
    return rows[np.sort(first)]


def dataset_records(context: dict, task: str, groups: dict[tuple[str, str], np.ndarray], y,
                    lengths: dict[tuple[str, str], np.ndarray],
                    input_ids: dict[tuple[str, str], np.ndarray]) -> dict[str, list[dict]]:
    """All full-store records of one dataset and model.

    ``groups`` maps (representation, group) to the full-row probability matrix (NaN rows where
    the request is absent); ``lengths``/``input_ids`` give each row's request length and
    distinct-request number for the same key. ``y`` is used for calibration only.
    """
    out = {"calibration": [], "length_sensitivity": [], "coherence": []}
    for (mode, group), p in groups.items():
        base = {**context, "task": task, "representation": mode, "group": group}
        available = np.isfinite(p).all(axis=1)
        if y is not None and task != "regression" and available.any():
            out["calibration"].append({**base, "rows": int(available.sum()),
                                       **calibration_in_the_large(p[available], np.asarray(y)[available], task)})
        if available.any():
            idx = _first_per_input(input_ids[(mode, group)], available)
            out["length_sensitivity"].append({**base, "unique_inputs": len(idx),
                                              **length_sensitivity(lengths[(mode, group)][idx], p[idx], task)})
    joint = groups.get(("joint", "all_text"))
    columns = [p for (mode, _), p in sorted(groups.items()) if mode == "per_column"]
    if joint is not None and len(columns) >= 2:
        keep = _first_per_input(input_ids[("joint", "all_text")], np.isfinite(joint).all(axis=1))
        out["coherence"].append({**context, "task": task, "representation": "joint", "group": "all_text",
                                 **coherence(joint[keep], [c[keep] for c in columns], task)})
    return out


def dataset_values(table: pd.DataFrame, metric: str, mode: str | None = None) -> pd.DataFrame:
    """One value per dataset x model (x mode): text groups with equal weight."""
    frame = table if mode is None else table[table.representation.eq(mode)]
    return (frame.groupby(["dataset_id", "task", "provider", "representation"], sort=False)[metric]
            .mean().reset_index())


# ============================================================ store readers and the CPU export


def request_lengths(dataset, bank, variant):
    """Resolve the measured question revision and verify the text behind each length."""
    from decisionlift.features.stores.inputs import _read_set, iter_prepared_inputs

    meta = dataset.metadata
    dataset_id, n_rows = meta.dataset_id, len(dataset.frame)
    path = paths.dataset_question_path(dataset_id)
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        expected = {"dataset_id": dataset_id, "data_identity": dataset.source["data_identity"],
                    "task_schema_sha256": meta.fingerprint, "bank_id": bank, "question_variant": variant}
        matching = [key for key, raw in db.execute("SELECT input_set_id,recipe_json FROM input_sets")
                    if expected.items() <= json.loads(raw).items()]
        if len(matching) != 1:
            raise ValueError(f"{dataset_id}: expected exactly one matching prepared question set")
        identity, recipe, summary, _ = _read_set(db, matching[0])
        slots = recipe["slots"]
        layout = [[c] for c in meta.text_columns] + [list(meta.text_columns)]
        if [s["text_columns"] for s in slots] != layout or recipe["row_count"] != n_rows:
            raise ValueError(f"{dataset_id}: prepared inputs differ from the decision features")
        length, hashes = {}, {}
        for item in iter_prepared_inputs(path, input_set_id=identity):
            number = item["input_no"]
            hashes[number] = item["payload_sha256"]
            length[number] = sum(len(str(v)) for v in item["payload"]["state"]["text"].values())
        if len(length) != summary["unique_inputs"]:
            raise ValueError(f"{dataset_id}: incomplete prepared inputs")
        numbers = np.full((n_rows, len(slots)), -1, dtype=np.int64)
        lengths = np.full(numbers.shape, np.nan)
        count = 0
        for position, slot, number in db.execute(
                "SELECT row_position,slot,input_no FROM row_map WHERE input_set_id=?", (identity,)):
            if not (0 <= position < n_rows and 0 <= slot < len(slots)):
                raise ValueError(f"{dataset_id}: invalid prepared row or slot")
            count += 1
            if number is not None:
                lengths[position, slot] = length[number]
                numbers[position, slot] = number
        if count != numbers.size:
            raise ValueError(f"{dataset_id}: incomplete prepared row map")
    return identity, lengths, numbers, hashes


def select_artifact(inventory: pd.DataFrame, dataset_id: str, provider: str, representation: str,
                    pins: dict):
    """The A1 comparison's selection rule (`decision_comparison._compare_dataset`), unchanged.

    The pinned artifact when one is configured (exactly one match required), otherwise the single
    available artifact; several unpinned versions are an error, never a choice.
    """
    matches = inventory[inventory.provider.eq(provider) & inventory.representation.eq(representation)]
    pinned = pins.get(dataset_id, {}).get(provider, {}).get(representation)
    if pinned and not matches.empty:
        matches = matches[matches.artifact_id.eq(pinned)]
        if len(matches) != 1:
            raise ValueError(f"Pinned artifact absent: {dataset_id}/{provider}/{representation}")
    if len(matches) > 1:
        raise ValueError(f"Multiple versions: pin comparison.artifacts for {dataset_id}/{provider}/{representation}")
    return None if matches.empty else matches.iloc[0]


def _dataset_tables(entry, *, providers, representations, pins):
    from decisionlift.core.registry import load_dataset
    from decisionlift.evaluations.A.zero_shot import target_values
    from decisionlift.evaluations.common.decision_comparison import normalize_group, payload_hashes
    from decisionlift.features.stores.features import load_block
    from decisionlift.features.stores.portable_features import (
        notebook_inventory,
        verified_payload_hashes,
    )

    dataset = load_dataset(entry, allow_download=False)
    meta = dataset.metadata
    task, n_rows = meta.task_type, len(dataset.frame)
    y = None if task == "regression" else target_values(dataset)
    inventory = notebook_inventory(meta.dataset_id)
    tables = {name: [] for name in TABLES}
    prepared = {}
    for provider in providers:
        groups = {}
        for mode in representations:
            selected = select_artifact(inventory, meta.dataset_id, provider, mode, pins)
            if selected is None:
                raise ValueError(f"Missing measured feature block: {meta.dataset_id}/{provider}/{mode}")
            path = Path(selected.feature_store)
            block = load_block(path, artifact_id=selected.artifact_id)
            manifest = block.manifest
            ident = manifest["identity"]
            if (ident["dataset_id"] != meta.dataset_id or ident["data_identity"] != dataset.source["data_identity"]
                    or ident["task_schema_sha256"] != meta.fingerprint or ident["representation"] != mode
                    or ident["provider"] != provider or manifest["artifact_id"] != selected.artifact_id
                    or manifest["text_columns"] != list(meta.text_columns) or manifest["class_labels"] != list(meta.classes)):
                raise ValueError("Feature block differs from the measured dataset, classes, or representation")
            question = (ident["question_bank_id"], ident["question_variant"])
            if question not in prepared:
                if prepared:
                    raise ValueError("Feature blocks use different question revisions")
                prepared[question] = request_lengths(dataset, *question)
            set_id, lengths, numbers, neutral_hashes = prepared[question]
            tables["inventory"].append({"dataset_id": meta.dataset_id, "provider": provider, "representation": mode,
                                        "artifact_id": selected.artifact_id, "input_set_id": set_id, "status": "available"})
            positions = block.values.row_id.str.removeprefix("csv:").astype(int).to_numpy()
            if not np.array_equal(np.sort(positions), np.arange(n_rows)):
                raise ValueError("Decision block rows differ from the frozen dataset rows")
            # The verified A1 comparison already checked every roster member's actual payload
            # hash against the first model on every row. Anchor that common mapping to the
            # prepared text once per mode, and reuse only the exact published artifacts.
            keys = block.requests.request_key.dropna().unique()
            if provider == providers[0]:
                hashes = verified_payload_hashes(path, keys) if selected.portable else payload_hashes(path, block)
            else:
                hashes = dict(zip(keys, keys, strict=True))
            names = (["all_text"] if mode == "joint" else [f"text_{i:03d}" for i in range(len(meta.text_columns))])
            for i, group in enumerate(names):
                slot = len(meta.text_columns) if mode == "joint" else i
                normalized = normalize_group(block, group, hashes)
                expected_numbers = numbers[positions, slot]
                available = expected_numbers >= 0
                if not np.array_equal(available, np.isfinite(normalized.probabilities).all(axis=1)):
                    raise ValueError("Decision features and prepared text differ in row availability")
                if provider == providers[0]:
                    expected_hashes = [neutral_hashes[n] for n in expected_numbers[available]]
                    if not np.array_equal(normalized.input_hashes[available], expected_hashes):
                        raise ValueError("Decision request hashes differ from the prepared row and text slot")
                matrix = np.empty_like(normalized.probabilities)
                matrix[positions] = normalized.probabilities
                groups[(mode, group)] = matrix
        index = {key: len(meta.text_columns) if key[0] == "joint" else int(key[1][5:]) for key in groups}
        records = dataset_records({"dataset_id": meta.dataset_id, "provider": provider}, task, groups, y,
                                  {k: lengths[:, s] for k, s in index.items()},
                                  {k: numbers[:, s] for k, s in index.items()})
        for name, rows in records.items():
            tables[name].extend(rows)
    return tables


def analysis_identity(cfg: dict, section: dict) -> str:
    """Binds the A1 scope (roster, pins, cohort) and this section's settings and code."""
    from decisionlift.evaluations.A.comparison_report import analysis_identity as a1_identity

    return digest({"schema": SCHEMA, "a1": a1_identity(cfg), "section": section,
                   "analysis": versions("A1/response_bias")})


def export_path(section: dict | None = None, cohort=None) -> Path:
    from decisionlift.evaluations.common.cohorts import cohort_key, cohort_name

    section = section or section_config()
    relative = Path(section["export"])
    if relative.parts[0] != "results":
        raise ValueError("The response-bias export lives under the A1 results tree")
    if cohort_name(cohort) != "open_weight":
        relative = relative.with_name(f"{relative.stem}.{cohort_key(cohort)}{relative.suffix}")
    return paths.results_dir(*relative.parts[1:], phase="A1")


def _reference(cfg, entries, modes):
    """Pin every block to the verified A1 comparison and reject any incomplete cohort."""
    from decisionlift.evaluations.A.comparison_report import read_tables

    frames, receipt = read_tables(cfg)
    if receipt["status"] != "verified_snapshot":
        raise ValueError("A current verified A1 comparison is required for response bias")
    inventory = frames["inventory"]
    keys = ["dataset_id", "provider", "representation"]
    measured = inventory[inventory.representation.isin(modes)].set_index(keys)
    expected = pd.MultiIndex.from_product(
        [[entry["id"] for entry in entries], cfg["comparison"]["providers"], modes], names=keys)
    if (not measured.index.is_unique or set(measured.index) != set(expected)
            or not measured.status.eq("available").all() or measured.artifact_id.isna().any()):
        raise ValueError("The A1 comparison does not cover every requested dataset, model, and mode")
    pins = {}
    for (dataset, provider, mode), artifact in measured.artifact_id.items():
        pins.setdefault(dataset, {}).setdefault(provider, {})[mode] = artifact
    return frames, receipt, pins


def _check_coverage(tables, reference, modes):
    """Each measurement must retain the group, source population and feature identity checked by A1."""
    keys = ["dataset_id", "provider", "representation"]
    expected = reference["inventory"].loc[lambda t: t.representation.isin(modes)].set_index(keys)
    actual = tables["inventory"].set_index(keys)
    if (not actual.index.is_unique or not actual.artifact_id.sort_index().equals(expected.artifact_id.sort_index())
            or not actual.status.eq("available").all() or actual.input_set_id.isna().any()
            or actual.groupby(level="dataset_id").input_set_id.nunique().ne(1).any()):
        raise ValueError("Response-bias feature inventory differs from the verified A1 comparison")
    keys += ["group"]
    shape = reference["output_shape"].loc[lambda t: t.weighting.eq("unique_inputs") & t.representation.isin(modes)]
    for table, count, source in [("length_sensitivity", "unique_inputs", shape),
                                 ("calibration", "rows", shape[shape.task.ne("regression")])]:
        target_count = "n" if table == "length_sensitivity" else "source_rows"
        counts = tables[table].set_index(keys)[count].sort_index() if not tables[table].empty else pd.Series(dtype=int)
        expected_counts = source.set_index(keys)[target_count].sort_index()
        if not (counts.empty and expected_counts.empty) and not counts.equals(expected_counts):
            raise ValueError(f"{table} group coverage differs from verified A1 {target_count}")
    coverage = reference["coverage"].query("representation == 'per_column'")
    expected_coherence = (set(coverage.groupby(keys[:2]).group.nunique().loc[lambda n: n >= 2].index)
                          if {"joint", "per_column"} <= set(modes) else set())
    coh = tables["coherence"]
    observed = list(coh.set_index(keys[:2]).index) if not coh.empty else []
    if len(set(observed)) != len(observed) or set(observed) != expected_coherence:
        raise ValueError("Coherence coverage differs from the multi-field A1 datasets")


def read_export(cfg=None, target=None, *, cohort=None):
    """Verified tables, or an explicit waiting/superseded state. Nothing is recomputed."""
    from decisionlift.core.registry import load_catalog, selected_entries
    from decisionlift.evaluations.A.comparison_report import _cohort_metadata, report_config

    section = section_config()
    cfg = cfg or report_config(cohort)
    frames, meta = study_export.read_export(target or export_path(section, cfg["decision_cohort"]), schema=SCHEMA, tables=TABLES)
    if meta["status"] == "verified_export":
        if meta.get("config_sha256") != analysis_identity(cfg, section):
            return {}, {**meta, "status": "superseded_configuration"}
        entries = selected_entries(load_catalog(cfg["catalog"]), cfg)
        reference, receipt, _ = _reference(cfg, entries, section["representations"])
        if (any(meta.get(k) != v for k, v in _cohort_metadata(cfg).items())
                or meta.get("comparison_sha256") != receipt["sha256"]
                or meta.get("uses_target_labels_for_scoring_only") is not True):
            raise ValueError("Response-bias export does not match the measured A1 comparison")
        _check_coverage(frames, reference, section["representations"])
    return frames, meta


def build(*, cohort=None, workers: int | None = None):
    from decisionlift.core.registry import load_catalog, selected_entries
    from decisionlift.evaluations.A.comparison_report import _cohort_metadata, report_config

    study_export.require_mindwell_cpu("A1 response bias")
    section = section_config()
    if section.get("uses_target_labels_for_scoring_only") is not True:
        raise ValueError("A1 response bias uses target labels for scoring only")
    cfg = report_config(cohort)
    options = cfg["comparison"]
    entries = selected_entries(load_catalog(cfg["catalog"]), cfg)
    representations = section.get("representations", options["representations"])
    providers = list(options["providers"])
    reference, receipt, pins = _reference(cfg, entries, representations)
    if workers is None:
        workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    if workers < 1:
        raise ValueError("The number of workers must be positive")
    work = partial(_dataset_tables, providers=providers, representations=representations,
                   pins=pins)
    parallel = workers > 1 and len(entries) > 1
    collected = {name: [] for name in TABLES}
    with ProcessPoolExecutor(max_workers=min(workers, len(entries))) if parallel else nullcontext() as pool:
        for number, (entry, one) in enumerate(zip(entries, (pool.map if parallel else map)(work, entries),
                                                  strict=True), 1):
            for name, rows in one.items():
                collected[name].extend(rows)
            print(f"[{number}/{len(entries)}] {entry['id']}: response bias complete", flush=True)
    tables = {name: pd.DataFrame(rows) for name, rows in collected.items()}
    _check_coverage(tables, reference, representations)
    target = export_path(section, cohort)
    study_export.write_export(target, tables, schema=SCHEMA, identity=analysis_identity(cfg, section),
                              origin=study_export.job_origin(),
                              extra={"uses_target_labels_for_scoring_only": True, "comparison_sha256": receipt["sha256"],
                                     **_cohort_metadata(cfg)},
                              run=run_identity("A1", "A1/response_bias"))
    print(f"{target}  SHA256 {file_sha256(target)}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", metavar="COHORT")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--verify", action="store_true", help="Validate the saved export against its A1 comparison")
    arguments = parser.parse_args(argv)
    if arguments.verify:
        tables, receipt = read_export(cohort=arguments.cohort)
        if receipt["status"] != "verified_export":
            parser.exit(1, f"{receipt['status']}: {receipt['path']}\n")
        print(f"{receipt['origin']}  SHA256 {receipt['sha256']}")
        print(", ".join(f"{name}={len(table)}" for name, table in tables.items()))
    else:
        build(cohort=arguments.cohort, workers=arguments.workers)


if __name__ == "__main__":
    main()

"""Label-free comparisons of complete, immutable, saved decision-model features.

Read only: no requests, model loads, target labels or cache writes.
Metrics use all aligned inputs; only illustrative scatter points are subsampled.
"""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, nullcontext
from dataclasses import dataclass, field
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loaders import load_catalog
from src.data.selection import selected_entries
from src.evaluation.portable_features import notebook_inventory, verified_payload_hashes
from src.jev.features import FeatureBlock, load_block
from src.jev.provider import ROUNDING_DECIMALS
from src.utils import paths
from src.utils.serialization import canonical_json, digest, write_json


@dataclass
class GroupFeatures:
    provider: str
    row_ids: np.ndarray
    probabilities: np.ndarray
    input_hashes: np.ndarray
    labels: tuple
    task: str
    signature: str


@dataclass
class Comparison:
    records: dict[str, list[dict]] = field(default_factory=dict)
    frames: dict[str, list[pd.DataFrame]] = field(default_factory=dict)

    def add(self, table: str, record: dict):
        self.records.setdefault(table, []).append(record)

    def table(self, name: str) -> pd.DataFrame:
        frames = self.frames.get(name, [])
        if frames:
            return pd.concat(frames, ignore_index=True)
        return pd.DataFrame(self.records.get(name, []))


def payload_hashes(path: Path, block: FeatureBlock) -> dict[str, str]:
    """Check raw cache identities and hash the provider-neutral state/question, in batches.

    Provider settings deliberately differ, but the actual semantic payload must match.
    Reading stored payloads also detects provider-specific shortening of a source row.
    """
    identity = block.manifest["identity"]
    keys = block.requests.request_key.dropna().unique().tolist()
    result = {}
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for offset in range(0, len(keys), 400):
            batch = keys[offset : offset + 400]
            query = (
                "SELECT request_key,payload_json,settings_json FROM responses "
                "WHERE kind='verified_response' AND request_key IN ("
                + ",".join("?" for _ in batch)
                + ")"
            )
            for key, payload_json, settings_json in db.execute(query, batch):
                payload, settings = json.loads(payload_json), json.loads(settings_json)
                if digest({"payload": payload, "settings": settings}) != key:
                    raise ValueError("Stored request checksum mismatch")
                for name in ("provider", "model", "version"):
                    if settings.get(name, "jev" if name == "provider" else None) != identity[name]:
                        raise ValueError("Feature artifact and cached provider settings differ")
                result[key] = digest(payload)
    if set(result) != set(keys):
        raise ValueError("Feature artifact is missing its source responses")
    return result


def normalize_group(block: FeatureBlock, group: str, hashes: dict[str, str]) -> GroupFeatures:
    """Normalize retained probabilities without silently renormalizing invalid output."""
    manifest, identity = block.manifest, block.manifest["identity"]
    labels = tuple(manifest["class_labels"])
    task = (
        "regression"
        if not labels
        else ("binary_classification" if len(labels) == 2 else "multiclass_classification")
    )
    columns = {c.rsplit("__", 1)[-1]: c for c in manifest["feature_columns"] if f"__{group}__" in c}
    refs = block.requests[block.requests.group.eq(group)].set_index("row_id")
    refs = refs.reindex(block.values.row_id)
    if refs.status.isna().any():
        raise ValueError("Incomplete row/group correspondence")
    missing = refs.status.eq("missing_text").to_numpy()
    suffixes = (
        ["p_positive"]
        if task == "binary_classification"
        else [f"p_c{i:03d}" for i in range(len(labels))]
        if labels
        else [f"p_{i}" for i in range(9)]
    )
    if not set(suffixes) <= set(columns):
        raise ValueError("Comparison requires complete retained probability vectors")
    p = block.values[[columns[s] for s in suffixes]].to_numpy(dtype=float, copy=True)
    if task == "binary_classification":
        p = np.column_stack([1 - p[:, 0], p[:, 0]])
    valid = p[~missing]
    totals = valid.sum(axis=1)
    if (
        not np.isnan(p[missing]).all()
        or not np.isfinite(valid).all()
        or (valid < 0).any()
        or (valid > 1).any()
    ):
        raise ValueError("Invalid or incomplete probability distribution")
    off_simplex = np.abs(totals - 1) > 1e-6
    if off_simplex.any():
        digits = ROUNDING_DECIMALS.get(identity["provider"])
        if digits is None or np.any(np.abs(totals[off_simplex] - 1) > 1e-5):
            raise ValueError("Invalid or incomplete probability distribution")
        rounded = valid[off_simplex]
        scale = 10**digits
        half_step = 0.5 / scale
        # The decoder may retain rounded vectors within its strict 1e-5 envelope.
        # Check that those entries could have come from a unit-mass distribution.
        if (
            not np.allclose(rounded * scale, np.rint(rounded * scale), atol=1e-8, rtol=0)
            or (np.maximum(rounded - half_step, 0).sum(axis=1) > 1 + 1e-12).any()
            or (np.minimum(rounded + half_step, 1).sum(axis=1) < 1 - 1e-12).any()
        ):
            raise ValueError("Invalid or incomplete probability distribution")
    if task == "regression":
        if manifest["regression_index_to_direction"] != {str(i): i - 4 for i in range(9)}:
            raise ValueError("Regression probability/score order differs")
        score = block.values[columns["expected_direction"]].to_numpy(dtype=float)
        # Compare with the decoder's saved 0..8 expectation shifted by four.
        if not np.allclose(score[~missing], valid @ np.arange(9) - 4, atol=1e-6, rtol=0):
            raise ValueError("Saved regression score differs from its retained probabilities")
    input_ids = refs.request_key.map(hashes).to_numpy()
    if pd.isna(input_ids[~missing]).any():
        raise ValueError("Missing source input hash")
    input_ids[missing] = None
    # A repeated identical request must reuse the identical cached vector.
    if len(valid):
        _, first, inverse = np.unique(input_ids[~missing], return_index=True, return_inverse=True)
        if not np.array_equal(valid, valid[first[inverse]]):
            raise ValueError("Repeated input has inconsistent cached features")
    # Probability distances require unit mass. Rescale only the analysis copy,
    # preserving exact rankings and the sealed feature and response bytes.
    p[~missing] = valid / totals[:, None]
    common = {
        k: identity.get(k)
        for k in (
            "dataset_id",
            "data_identity",
            "task_schema_sha256",
            "question",
            "question_bank_id",
            "question_variant",
            "documentary_definition",
            "representation",
            "include_non_text_features",
            "missing_text_policy",
            "text_policy",
        )
    }
    common.update(labels=labels, text_columns=manifest["text_columns"], group=group)
    return GroupFeatures(
        identity["provider"],
        block.values.row_id.to_numpy(),
        p,
        input_ids,
        labels,
        task,
        digest(common),
    )


def entropy(p: np.ndarray) -> np.ndarray:
    """Shannon entropy normalized by log(number of options); 0=certain, 1=uniform."""
    return -(p * np.log(np.maximum(p, np.finfo(float).tiny))).sum(axis=-1) / np.log(p.shape[-1])


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Jensen-Shannon divergence in bits: 0=identical, 1=disjoint support."""
    mid = (p + q) / 2
    tiny = np.finfo(float).tiny
    return np.maximum(
        0,
        0.5
        * (
            (p * np.log2(np.maximum(p, tiny) / np.maximum(mid, tiny))).sum(axis=-1)
            + (q * np.log2(np.maximum(q, tiny) / np.maximum(mid, tiny))).sum(axis=-1)
        ),
    )


TIED = -99  # An exact top-probability tie is no decision, never a vote for class order.
LEVELS = np.arange(-4, 5)
#: Averaged (consensus) vectors can differ from an exact tie only by float roundoff.
TIE_TOLERANCE = 1e-12


def top_answers(p: np.ndarray) -> np.ndarray:
    """Most probable option per row (all tasks, regression: modal level); a tie is TIED."""
    top = p.max(axis=-1, keepdims=True)
    tied = np.isclose(p, top, atol=TIE_TOLERANCE, rtol=0).sum(axis=-1) > 1
    return np.where(tied, TIED, p.argmax(axis=-1))


def earth_movers(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Earth mover's distance over ordered, unit-spaced levels: sum of |CDF_p - CDF_q|.

    For the nine regression levels −4…+4 it is in [0, 8] level units.
    """
    return np.abs(np.cumsum(p - q, axis=-1)[..., :-1]).sum(axis=-1)


def consensus_distance(p: np.ndarray, c: np.ndarray, task: str) -> dict[str, np.ndarray]:
    """Row-wise distance to a consensus distribution, chosen per task."""
    if task == "binary_classification":
        return {"distance": np.abs(p[..., 1] - c[..., 1])}
    if task == "multiclass_classification":
        return {"distance": np.abs(p - c).sum(axis=-1) / 2}
    return {"distance": earth_movers(p, c),
            "expected_level_difference": np.abs((p - c) @ LEVELS)}


def leave_one_out_consensus(ps: np.ndarray, present: np.ndarray, task: str, minimum_others: int):
    """Per model and row: equal-weight mean distribution of all OTHER available models.

    ``ps`` is (models, rows, options) with NaN where a model has no request; ``present``
    is (models, rows). Returns ``(consensus, eligible)``: rows with fewer than
    ``minimum_others`` other models are not eligible and their consensus is NaN.
    Consensus is not truth; correlated model families can dominate it.
    """
    if minimum_others < 1:
        raise ValueError("A consensus needs at least one other model")
    filled = np.where(present[..., None], ps, 0.0)
    total, counts = filled.sum(axis=0), present.sum(axis=0)
    others = counts[None, :] - present
    eligible = present & (others >= minimum_others)
    with np.errstate(invalid="ignore", divide="ignore"):
        consensus = (total[None] - filled) / others[..., None]
    consensus[~eligible] = np.nan
    return consensus, eligible


def output_shape(p: np.ndarray, task: str, threshold: float) -> dict:
    """Concentration of one model's distributions over the given rows."""
    top = p.max(axis=1)
    shape = {"mean_top_probability": float(top.mean()),
             "confident_share": float((top > threshold).mean()),
             "mean_normalized_entropy": float(entropy(p).mean())}
    if task == "regression":
        expected = p @ LEVELS
        spread = np.sqrt(np.maximum(p @ LEVELS ** 2 - expected ** 2, 0))
        quantiles = np.quantile(expected, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1])
        shape.update(mean_level_std=float(spread.mean()), expected_level_mean=float(expected.mean()),
                     expected_level_std=float(expected.std()),
                     **{f"expected_level_{k}": float(v) for k, v in
                        zip(("min", "p05", "q1", "median", "q3", "p95", "max"), quantiles)})
    return shape


def _choices(p: np.ndarray, task: str, neutral: float) -> np.ndarray:
    if task == "regression":
        score = p @ np.arange(-4, 5)
        return np.where(score > neutral, 1, np.where(score < -neutral, -1, 0))
    if task == "binary_classification":
        return np.where(p[:, 1] == 0.5, TIED, (p[:, 1] > 0.5).astype(int))
    top = p.max(axis=1, keepdims=True)
    return np.where((p == top).sum(axis=1) > 1, TIED, p.argmax(axis=1))


def _scalar(p: np.ndarray, task: str) -> np.ndarray:
    return (
        p @ np.arange(-4, 5)
        if task == "regression"
        else (p[..., 1] if task == "binary_classification" else p.max(axis=-1))
    )


def _correlation(x, y, *, rank=False):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    if rank:
        x, y = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(x, y)[0, 1])


def _weighting_indices(mask, hashes, weightings):
    rows = np.flatnonzero(mask)
    unique = rows[np.unique(hashes[rows], return_index=True)[1]] if len(rows) else rows
    for weighting in weightings:
        yield weighting, rows if weighting == "rows" else unique, len(rows), len(unique)


def add_loo_consensus(result, base, names, ps, present, hashes, tops, task, cfg):
    """Agreement with the leave-one-out consensus, per model; coverage is always reported."""
    minimum = cfg["consensus_minimum_other_models"]
    consensus, eligible = leave_one_out_consensus(ps, present, task, minimum)
    others = present.sum(axis=0)[None, :] - present
    for i, name in enumerate(names):
        for weighting, idx, n, u in _weighting_indices(present[i], hashes, cfg["weightings"]):
            if not len(idx):
                continue
            usable = idx[eligible[i, idx]]
            record = {**base, "provider": name, "weighting": weighting, "n": len(idx),
                      "source_rows": n, "unique_inputs": u, "models": len(names),
                      "minimum_other_models": minimum, "eligible": len(usable),
                      "coverage": len(usable) / len(idx),
                      "mean_other_models": float(others[i, idx].mean())}
            if len(usable):
                own, shared = tops[i, usable], top_answers(consensus[i, usable])
                decided = (own != TIED) & (shared != TIED)
                distances = consensus_distance(ps[i, usable], consensus[i, usable], task)
                record.update(
                    decided=int(decided.sum()), tied_either=int((~decided).sum()),
                    top_agreement=float((own[decided] == shared[decided]).mean())
                    if decided.any() else np.nan,
                    distance=float(distances["distance"].mean()),
                    expected_level_difference=float(distances["expected_level_difference"].mean())
                    if "expected_level_difference" in distances else np.nan,
                )
            result.add("loo_consensus", record)


def analyze_group(groups: list[GroupFeatures], context: dict, cfg: dict, result: Comparison):
    """Compare the same row/text/question. Reject any mismatched nonmissing input."""
    if not groups:
        return
    reference = groups[0]
    aligned = []
    for group in groups:
        if (
            group.signature != reference.signature
            or group.task != reference.task
            or group.labels != reference.labels
            or len(np.unique(group.row_ids)) != len(group.row_ids)
        ):
            raise ValueError("Cannot compare different data, questions, classes or text policies")
        order = pd.Index(group.row_ids).get_indexer(reference.row_ids)
        if len(group.row_ids) != len(reference.row_ids) or (order < 0).any():
            raise ValueError("Cannot compare different source row sets")
        aligned.append(
            GroupFeatures(
                group.provider,
                reference.row_ids,
                group.probabilities[order],
                group.input_hashes[order],
                group.labels,
                group.task,
                group.signature,
            )
        )
    names = [g.provider for g in aligned]
    if len(names) != len(set(names)):
        raise ValueError("Select one artifact per provider and representation")
    ps = np.stack([g.probabilities for g in aligned])
    present = np.isfinite(ps).all(axis=2)
    if not (present == present[0]).all():
        raise ValueError("Complete feature blocks disagree about which text inputs are missing")
    hashes = np.array([None] * len(reference.row_ids), dtype=object)
    for g, good in zip(aligned, present):
        both = good & pd.notna(hashes)
        if (hashes[both] != g.input_hashes[both]).any():
            raise ValueError("Providers received different text/question payloads for the same row")
        hashes[good] = g.input_hashes[good]
    base = {**context, "task": reference.task}
    neutral = cfg["regression_neutral_band"]
    tolerance = cfg["regression_agreement_tolerance"]
    choices = np.stack([_choices(p, reference.task, neutral) for p in ps])
    tops = np.stack([top_answers(p) for p in ps])
    scalars = np.stack([_scalar(p, reference.task) for p in ps])
    for i, g in enumerate(aligned):
        result.add(
            "coverage",
            {
                **base,
                "provider": g.provider,
                "rows": len(hashes),
                "available_rows": int(present[i].sum()),
                "missing_text_rows": int((~present[i]).sum()),
            },
        )
        for weighting, idx, n, u in _weighting_indices(present[i], hashes, cfg["weightings"]):
            if not len(idx):
                continue
            result.add("output_shape", {
                **base, "provider": g.provider, "weighting": weighting, "n": len(idx),
                "source_rows": n, "unique_inputs": u,
                **output_shape(ps[i, idx], reference.task, cfg["confident_threshold"]),
            })
            if reference.task == "regression" and weighting == "unique_inputs":
                width = cfg["expected_level_bin_width"]
                edges = np.linspace(-4, 4, int(round(8 / width)) + 1)
                counts, _ = np.histogram(np.clip(scalars[i, idx], -4, 4), bins=edges)
                for lower, upper, count in zip(edges[:-1], edges[1:], counts):
                    result.add("level_histogram", {
                        **base, "provider": g.provider, "weighting": weighting, "lower": float(lower),
                        "upper": float(upper), "count": int(count), "fraction": count / len(idx),
                        "n": len(idx)})
            for variable, values in {
                "main_scalar": scalars[i, idx],
                "entropy": entropy(ps[i, idx]),
                "max_probability": ps[i, idx].max(axis=1),
            }.items():
                q = np.quantile(values, [0, 0.01, 0.25, 0.5, 0.75, 0.99, 1])
                result.add(
                    "distributions",
                    {
                        **base,
                        "provider": g.provider,
                        "weighting": weighting,
                        "variable": variable,
                        "n": len(idx),
                        "source_rows": n,
                        "unique_inputs": u,
                        **dict(zip(("min", "p01", "q1", "median", "q3", "p99", "max"), q)),
                        "mean": float(values.mean()),
                        "std": float(values.std()),
                        "constant": bool(np.ptp(values) == 0),
                    },
                )
    # Multiclass correlations must compare matching options, not arbitrary class IDs
    # or just the largest probability. Rank once per model/option/weighting.
    from src.evaluation.decision_diagnostics import correlation_vectors, matching_correlations
    correlation_cache = {
        weight: correlation_vectors(ps[:, idx], reference.task)
        for weight, idx, _, _ in _weighting_indices(present[0], hashes, cfg["weightings"])
        if len(idx)
    }
    for i, j in combinations(range(len(aligned)), 2):
        mask = present[i] & present[j]
        for weighting, idx, n, u in _weighting_indices(mask, hashes, cfg["weightings"]):
            if not len(idx):
                continue
            p, q = ps[i, idx], ps[j, idx]
            delta = np.abs(scalars[i, idx] - scalars[j, idx])
            a, b = choices[i, idx], choices[j, idx]
            decided = (a != TIED) & (b != TIED)
            same = a[decided] == b[decided]
            options_seen = np.unique(np.concatenate([a[decided], b[decided]]))
            expected_agreement = sum(
                np.mean(a[decided] == option) * np.mean(b[decided] == option)
                for option in options_seen
            ) if decided.any() else np.nan
            record = {
                **base,
                "model_a": names[i],
                "model_b": names[j],
                "weighting": weighting,
                "n": len(idx),
                "source_rows": n,
                "unique_inputs": u,
                "agree_count": int(same.sum()),
                "disagree_count": int((~same).sum()),
                "tied_either_count": int((~decided).sum()),
                "agreement": float(same.mean()) if decided.any() else np.nan,
                "marginal_expected_agreement": float(expected_agreement),
                "cohen_kappa": float((same.mean() - expected_agreement) / (1 - expected_agreement))
                if decided.any() and expected_agreement < 1 else np.nan,
                "probability_mae": float(np.abs(p - q).mean()),
                "total_variation": float((np.abs(p - q).sum(axis=1) / 2).mean()),
                "js_divergence": float(js_divergence(p, q).mean()),
                "scalar_mae": float(delta.mean()),
                "scalar_difference_p95": float(np.quantile(delta, 0.95)),
                "pearson": _correlation(scalars[i, idx], scalars[j, idx]),
                "spearman": _correlation(scalars[i, idx], scalars[j, idx], rank=True),
                **matching_correlations(correlation_cache[weighting], i, j),
            }
            # Top answer for every task (regression: modal level); either tie abstains.
            ta, tb = tops[i, idx], tops[j, idx]
            top_decided = (ta != TIED) & (tb != TIED)
            record.update(
                top_agree_count=int((ta[top_decided] == tb[top_decided]).sum()),
                top_tied_either_count=int((~top_decided).sum()),
                top_agreement=float((ta[top_decided] == tb[top_decided]).mean())
                if top_decided.any() else np.nan,
                earth_movers=float(earth_movers(p, q).mean())
                if reference.task == "regression" else np.nan,
            )
            if reference.task == "regression":
                record.update(
                    within_tolerance_count=int((delta <= tolerance).sum()),
                    within_tolerance=float((delta <= tolerance).mean()),
                )
            result.add("pairs", record)
        idx = np.flatnonzero(mask)
        if len(idx):
            rng = np.random.default_rng(cfg["random_seed"])
            selected = rng.choice(idx, min(len(idx), cfg["scatter_rows_per_group"]), replace=False)
            for k in selected:
                result.add(
                    "scatter",
                    {
                        **base,
                        "model_a": names[i],
                        "model_b": names[j],
                        "row_id": str(reference.row_ids[k]),
                        "x": scalars[i, k],
                        "y": scalars[j, k],
                    },
                )
    roster_complete = set(names) == set(cfg["providers"])
    if roster_complete or not cfg["require_complete_roster_for_consensus"]:
        add_loo_consensus(result, base, names, ps, present, hashes, tops, reference.task, cfg)
    if len(names) < 2 or (cfg["require_complete_roster_for_consensus"] and not roster_complete):
        return
    common = present.all(axis=0)
    from src.evaluation.decision_diagnostics import add_diagnostics
    add_diagnostics(result, base, names, reference, ps, common, hashes, choices, cfg)
    for weighting, idx, n, u in _weighting_indices(common, hashes, cfg["weightings"]):
        if not len(idx):
            continue
        p = ps[:, idx]
        others = (p.sum(axis=0)[None, :, :] - p) / (len(names) - 1)
        tv = np.abs(p - others).sum(axis=2) / 2
        distances = (
            np.abs(scalars[:, idx] - _scalar(others, reference.task))
            if (reference.task == "regression")
            else tv
        )
        farthest = np.isclose(distances, distances.max(axis=0), atol=1e-12, rtol=0)
        tie_shares = farthest / farthest.sum(axis=0)
        tied = (p == p.max(axis=2, keepdims=True)).sum(axis=2) > 1
        for i, name in enumerate(names):
            result.add(
                "consensus",
                {
                    **base,
                    "provider": name,
                    "weighting": weighting,
                    "n": len(idx),
                    "source_rows": n,
                    "unique_inputs": u,
                    "roster": ", ".join(names),
                    "distance_to_others": float(distances[i].mean()),
                    "tv_to_others": float(tv[i].mean()),
                    "js_to_others": float(js_divergence(p[i], others[i]).mean()),
                    "farthest_share": float(tie_shares[i].mean()),
                    "farthest_tie_adjusted_count": float(tie_shares[i].sum()),
                    "tied_top_probability_count": int(tied[i].sum()),
                },
            )
        decisions = choices[:, idx]
        options = [c for c in np.unique(decisions) if c != TIED]
        max_votes = (
            np.max(np.stack([(decisions == c).sum(axis=0) for c in options]), axis=0)
            if options else np.zeros(decisions.shape[1], dtype=int)
        )
        for count in range(1, len(names) + 1):
            result.add(
                "votes",
                {
                    **base,
                    "weighting": weighting,
                    "models": len(names),
                    "largest_agreeing_group": count,
                    "count": int((max_votes == count).sum()),
                    "fraction": float((max_votes == count).mean()),
                    "n": len(idx),
                },
            )
        if weighting == "unique_inputs":
            disagreement = (
                scalars[:, idx].max(axis=0) - scalars[:, idx].min(axis=0)
                if reference.task == "regression"
                else tv.max(axis=0)
            )
            top = np.argsort(-disagreement, kind="stable")[: cfg["disagreement_examples_per_group"]]
            for k in top:
                result.add(
                    "examples",
                    {
                        **base,
                        "row_id": str(reference.row_ids[idx[k]]),
                        "input_hash": str(hashes[idx[k]]),
                        "disagreement": float(disagreement[k]),
                        "labels": canonical_json(
                            list(reference.labels) if reference.labels else list(range(-4, 5))
                        ),
                        "probabilities": canonical_json(
                            {name: p[i, k].tolist() for i, name in enumerate(names)}
                        ),
                    },
                )


def compare_saved_features(cfg: dict, *, progress=print, workers=1) -> Comparison:
    """Load one dataset/representation at a time; never pick a 'latest' model version."""
    options = cfg["comparison"]
    if (
        not options["providers"]
        or len(set(options["providers"])) != len(options["providers"])
        or set(options["weightings"]) != {"rows", "unique_inputs"}
        or options["regression_agreement_tolerance"] < 0
        or options["regression_neutral_band"] < 0
        or options["scatter_rows_per_group"] < 0
        or options["disagreement_examples_per_group"] < 0
        or not 0.5 <= options["confident_threshold"] < 1
        or options["consensus_minimum_other_models"] < 1
        or not (8 / options["expected_level_bin_width"]).is_integer()
    ):
        raise ValueError("Invalid comparison configuration")
    result = Comparison()
    entries = selected_entries(load_catalog(cfg["catalog"]), cfg)
    inventories = {e["id"]: notebook_inventory(e["id"]) for e in entries}
    ready_providers = set(options["providers"])
    if options.get("complete_providers_only"):
        ready_providers = {
            provider for provider in ready_providers
            if all(set(inv.loc[inv.provider.eq(provider), "representation"])
                   >= set(options["representations"]) for inv in inventories.values())
        }
    comparison_options = {**options, "providers": [
        provider for provider in options["providers"] if provider in ready_providers
    ]}
    work = partial(_compare_dataset, options=options, comparison_options=comparison_options)
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("Comparison workers must be a positive integer.")
    sources = [inventories[e["id"]] for e in entries]
    parallel = workers > 1 and len(entries) > 1
    with ProcessPoolExecutor(max_workers=min(workers, len(entries))) if parallel else nullcontext() as pool:
        dataset_results = (pool.map if parallel else map)(work, entries, sources)
        for number, (entry, one) in enumerate(zip(entries, dataset_results, strict=True), 1):
            for name, records in one.records.items():
                result.records.setdefault(name, []).extend(records)
            for name, frames in one.frames.items():
                result.frames.setdefault(name, []).extend(frames)
            if progress:
                progress(f"[{number}/{len(entries)}] {entry['id']}: comparison complete", flush=True)
    return result


def _compare_dataset(entry, inventory, *, options, comparison_options):
    result = Comparison()
    dataset_id = entry["id"]
    for representation in options["representations"]:
        blocks, hash_maps = [], []
        for provider in options["providers"]:
            matches = inventory[
                inventory.provider.eq(provider) & inventory.representation.eq(representation)
            ]
            pinned = (
                options.get("artifacts", {})
                .get(dataset_id, {})
                .get(provider, {})
                .get(representation)
            )
            if pinned and not matches.empty:
                matches = matches[matches.artifact_id.eq(pinned)]
                if len(matches) != 1:
                    raise ValueError(
                        f"Pinned artifact absent: {dataset_id}/{provider}/{representation}"
                    )
            if len(matches) > 1:
                raise ValueError(
                    f"Multiple versions: pin comparison.artifacts for {dataset_id}/{provider}/{representation}"
                )
            row = {
                "dataset_id": dataset_id,
                "dataset": entry.get("name", dataset_id),
                "provider": provider,
                "representation": representation,
                "status": ("available" if provider in comparison_options["providers"] else "provider_incomplete")
                if len(matches) else "not_created",
            }
            if len(matches):
                selected = matches.iloc[0]
                row.update(selected.drop(labels=["feature_store", "portable"]).to_dict())
                if provider not in comparison_options["providers"]:
                    result.add("inventory", row)
                    continue
                artifact_id = selected.artifact_id
                path = Path(selected.feature_store)
                block = load_block(path, artifact_id=artifact_id)
                if block.manifest["identity"]["dataset_id"] != dataset_id:
                    raise ValueError("Feature file belongs to a different dataset")
                blocks.append(block)
                hash_maps.append(
                    verified_payload_hashes(path, block.requests.request_key.dropna().unique())
                    if selected.portable else payload_hashes(path, block)
                )
            result.add("inventory", row)
        if not blocks:
            continue
        group_names = (
            [f"text_{i:03d}" for i in range(len(blocks[0].manifest["text_columns"]))]
            if (representation == "per_column")
            else ["all_text"]
        )
        for group in group_names:
            title = (
                blocks[0].manifest["text_columns"][int(group[5:])]
                if group != "all_text"
                else "All available text columns"
            )
            normalized = [
                normalize_group(block, group, hashes)
                for block, hashes in zip(blocks, hash_maps)
            ]
            analyze_group(
                normalized,
                {
                    "dataset_id": dataset_id,
                    "dataset": entry.get("name", dataset_id),
                    "representation": representation,
                    "group": group,
                    "text_column": title,
                },
                options,
                result,
            )
    return result


def dataset_balanced(table: pd.DataFrame, by: list[str], metrics: list[str]) -> pd.DataFrame:
    """Equal text-group weight within dataset, then equal dataset weight; tasks stay separate."""
    if table.empty:
        return table.copy()
    per_dataset = table.groupby([*by, "dataset_id"], dropna=False)[metrics].mean().reset_index()
    means = per_dataset.groupby(by, dropna=False)[metrics].mean()
    means["datasets"] = per_dataset.groupby(by, dropna=False).size()
    return means.reset_index()


def save_comparison(result: Comparison, cfg: dict, notebook: str):
    """Small reproducible analysis tables beside local notebook figures, never in data/."""
    folder = paths.notebook_artifacts(notebook, kind="results") / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    for name in (
        "inventory",
        "coverage",
        "pairs",
        "consensus",
        "votes",
        "distributions",
        "examples",
        "scatter",
        "row_summary",
        "vote_patterns",
        "cases",
        "confidence_density",
    ):
        result.table(name).to_csv(folder / f"{name}.csv", index=False)
    result.table("row_diagnostics").to_parquet(folder / "joint_rows.parquet", index=False)
    write_json(
        folder / "manifest.json",
        {
            "schema": "jevpfn.decision_feature_comparison.v2",
            "configuration": cfg["comparison"],
            "config_sha256": digest(cfg),
            "source_artifacts": result.table("inventory").fillna("").to_dict("records"),
            "target_labels_used": False,
            "all_rows_used_for_metrics": True,
            "scatter_only_sampled": True,
            "distance_is_not_accuracy": True,
            "classification_ties": "Exact tied maximum: separate ambiguous category; no strict consensus",
            "correlation": "Matching class probabilities, macro over defined options; binary positive probability; regression expected direction",
            "case_selection": "Label-free extreme unique inputs; illustrative, not representative",
            "row_export": "All joint-text rows including missing rows; Parquet is compressed and searchable",
        },
    )
    return folder


def probability_gap(left, right):
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or not a.size or not np.isfinite([a, b]).all():
        raise ValueError("Invalid paired Strands probability vectors")
    return float(np.max(np.abs(a - b)))

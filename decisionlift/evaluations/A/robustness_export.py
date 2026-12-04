"""A2: one compact export of the completed stability campaigns.

Reads completed robustness stores and the independently verified full-sample Strands study.
All presentation effects use the unchanged original from the same execution. Agreement with
the extraction archive is reported separately for each dataset. No model is called. The Mindwell
CPU job (`scripts/slurm/A2_export.slurm`) writes a ZIP keyed by the selected decision-model roster:

* ``release_evidence`` identifies the completed receipts examined for each selected
  provider and records the outcome of checking its release and settings.
* ``effects`` / ``coverage``: each run's own summary (one factor at a time; changes and their
  excess over the unchanged replays).
* ``mode_effects``: the same per request mode (per-column or joint request), with the paired
  excess over replay noise computed on requests that have both unchanged repeats.
* ``wording_averaging``: how much averaging over wordings reduces wording sensitivity — the
  distance between the averages of two disjoint pairs {original, p1} and {p2, p3}, against the
  mean distance between single versions across those pairs ({o,p1} × {p2,p3}).
* ``averaging_quality``: stand-alone quality on the sampled JOINT requests of three
  presentations per factor: the standard (``original``) presentation used in production, the
  ``average`` over the factor's presentations (four wordings; original and reversed option order,
  multiclass, realigned by class identity; original and reversed field order) and
  ``mean_single`` (each presentation scored on its own, then averaged). Target labels are used
  only for scoring, never for sampling or selection.

  Scores follow strictly proper scoring rules (Gneiting & Raftery 2007): log loss (primary) and
  Brier for classes; the ranked probability score over the nine ordered levels for regression
  (primary), with the observed level from nine equal-frequency bins of the dataset's targets.
  ROC-AUC (binary) / macro one-vs-rest AUC (multiclass) and Spearman of the expected level are
  rank measures. The primary contrast is ``average`` versus ``original``: nothing guarantees it.
  ``average`` versus ``mean_single`` is the Jensen gap; for the convex proper scores it is never
  negative and equals ensemble diversity (Wood et al., JMLR 2023), so it is reported as
  guaranteed and is not evidence that averaging helps. Rank measures are not convex, so no
  contrast on them is guaranteed (``CONTRASTS``/``METRIC_ROLES``).
* ``historical_0a`` / ``historical_0a_sources``: the dated Experiment 0 sensitivity probes (three real
  inputs) and their receipts (file name, SHA-256), so the notebook reads nothing else.

Within-dataset results are combined with equal dataset weight in the notebook.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from itertools import chain, product
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

from decisionlift.core.provenance import run_identity, versions
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import identity_view, load_yaml
from decisionlift.core.utils.serialization import digest, file_sha256
from decisionlift.evaluations.common import study_export
from decisionlift.evaluations.common.decision_comparison import earth_movers

SCHEMA = "jevpfn.rq1b.export.v5"
#: Ordered regression levels (lowest first) that the decision answers distribute over.
REGRESSION_LEVELS = 9
#: Scoring roles: lower_is_better, and convex in the probabilities (averaging gain guaranteed).
METRIC_ROLES = {
    "log_loss": {"role": "primary", "lower_is_better": True, "convex": True},
    "ranked_probability_score": {"role": "primary", "lower_is_better": True, "convex": True},
    "brier": {"role": "secondary_proper", "lower_is_better": True, "convex": True},
    "roc_auc": {"role": "secondary_rank", "lower_is_better": False, "convex": False},
    "roc_auc_ovr_macro": {"role": "secondary_rank", "lower_is_better": False, "convex": False},
    "spearman_expected_level": {"role": "secondary_rank", "lower_is_better": False, "convex": False},
    "ece": {"role": "descriptive", "lower_is_better": True, "convex": False},
}
#: (contrast, presentation, reference): ``average`` minus reference, per dataset.
CONTRASTS = (("average_vs_original", "average", "original"),
             ("average_vs_mean_single", "average", "mean_single"))
COLLECTED = ("sources", "release_evidence", "effects", "coverage", "mode_effects", "wording_averaging", "averaging_quality")
#: The dated Experiment 0 sensitivity receipts (DATA manifests), so the notebook reads only this ZIP.
HISTORICAL = ("historical_0a", "historical_0a_sources")
TABLES = COLLECTED + HISTORICAL
WORDINGS = ("original", "paraphrase_1", "paraphrase_2", "paraphrase_3")
REPEATS = ("repeat_1", "repeat_2")


def export_path(cohort=None) -> Path:
    from decisionlift.evaluations.common.cohorts import cohort_key

    return paths.results_dir("robustness", f"robustness.{cohort_key(cohort)}.paired-v1.zip", phase="A2")


def _release_selectors(roster=None):
    from decisionlift.evaluations.common.cohorts import cohort_record
    from decisionlift.evaluations.common.design import decision_versions
    from decisionlift.evaluations.common.qualification import decision_selector

    members = cohort_record()["decision_roster"] if roster is None else roster
    main = load_yaml("B1")
    out = {}
    for release in decision_versions(members):
        provider = release["provider"]
        selector = decision_selector(main, provider) if main["feature_selectors"].get(provider) else {}
        recorded = main["feature_selectors"].get(provider) or {}
        out[provider] = {**release, "settings_sha256": selector.get("settings_sha256"),
                         "settings_sha256_by_dataset": recorded.get("settings_sha256_by_dataset", {})}
    return out


def completed_runs(root: Path, *, roster=None, release_evidence=None):
    for file, body, _, _ in _selected_runs(root, roster=roster, release_evidence=release_evidence):
        yield file, body


def _selected_runs(root, *, roster, release_evidence):
    """Select one campaign for each exact release and retain the basis for selection."""
    expected = _release_selectors(roster)
    seen = set()
    for file in sorted(Path(root).glob("*/*/*.json")):
        body = json.loads(file.read_text(encoding="utf-8"))
        design = body["design"]
        if design["pilot"] or body.get("completed") is not True:
            continue
        provider = design["provider"]
        if provider not in expected:
            continue
        pin = expected[provider]
        settings = body.get("decision_settings")
        fingerprint = design.get("settings")
        known_hash = pin.get("settings_sha256_by_dataset", {}).get(design["dataset"], pin["settings_sha256"])
        if settings is None:
            status = ("matched_legacy_settings" if known_hash and fingerprint == known_hash
                      else "unidentified_release")
        elif not isinstance(settings, dict) or digest(settings) != fingerprint or settings.get("provider") != provider:
            status = "inconsistent_settings"
        elif any(settings.get(k) != pin[k] for k in ("model", "version")):
            status = "other_release"
        elif design.get("a0_review_sha256") or (known_hash and known_hash != fingerprint):
            status = "different_settings"
            bridge = body.get("extraction_comparison") or {}
            if (design.get("extraction_settings") == known_hash and design.get("a0_review_sha256")
                    and bridge.get("extraction_settings") == known_hash and bridge.get("passed") is True
                    and bridge.get("checked", 0) > 0 and bridge["checked"] == len(body.get("sample", {}))
                    and bridge["max_abs_difference"] <= design["parity_tolerance"]):
                from decisionlift.core.utils.structure import recorded_output_path
                from decisionlift.evaluations.A import replay_evidence

                approval = recorded_output_path(body["a0_review"])
                if file_sha256(approval) != design["a0_review_sha256"]:
                    raise ValueError("Scientific A2 review differs from the recorded approval")
                replay_evidence.approved_pilots(approval, provider, design, replay_evidence.qualifying_inputs(provider),
                                               known_hash)
                status = "reviewed_replay_parity"
        else:
            status = "recorded_settings"
        if release_evidence is not None:
            named = settings if isinstance(settings, dict) else {}
            release_evidence.append({
                "dataset": design["dataset"], "provider": provider, "file": file.name, "status": status,
                "settings_sha256": fingerprint, "recorded_model": named.get("model"),
                "recorded_version": named.get("version"), "selected_model": pin["model"],
                "selected_version": pin["version"],
            })
        if status not in {"recorded_settings", "matched_legacy_settings", "reviewed_replay_parity"}:
            continue
        identity = design["dataset"], provider
        if identity in seen:
            raise ValueError("Select one robustness campaign for each dataset and provider")
        seen.add(identity)
        yield file, body, pin, status


def _verified_paired_runs(policy, pin, datasets, review_path, manifests, stores, evidence):
    """Admit exactly the full-sample receipts and databases sealed by the native verifier."""
    if file_sha256(review_path) != policy["verification_sha256"]:
        raise ValueError("A2 within-run verification receipt checksum differs")
    review = json.loads(review_path.read_bytes())
    verified = review["valid"]
    if (review["status"] != "all_measurements_verified" or review["incomplete"]
            or not datasets or set(verified) != set(datasets)):
        raise ValueError("A2 within-run verification does not cover the selected datasets")
    provider = policy["provider"]
    for dataset, seal in sorted(verified.items()):
        receipts = (manifests / dataset / provider).glob("*.json")
        matches = [f for f in receipts if file_sha256(f) == seal["receipt_sha256"]]
        if len(matches) != 1:
            raise ValueError(f"{dataset}/{provider}: missing or ambiguous verified within-run receipt")
        file, = matches
        store = stores / dataset / provider / file.with_suffix(".sqlite3").name
        if file_sha256(store) != seal["sqlite_sha256"]:
            raise ValueError(f"{dataset}/{provider}: verified within-run database checksum differs")
        body = json.loads(file.read_bytes())
        design, settings, archive = body["design"], body["decision_settings"], body["extraction_comparison"]
        expected_settings = pin["settings_sha256_by_dataset"].get(dataset, pin["settings_sha256"])
        if (body["completed"] is not True or design["purpose"] != policy["purpose"] or design["pilot"] is not True
                or design["dataset"] != dataset or design["provider"] != provider or file.stem != digest(design)
                or any(settings[k] != pin[k] for k in ("provider", "model", "version"))
                or digest(settings) != design["settings"] or archive["extraction_settings"] != expected_settings
                or len(body["sample"]) != seal["originals"] or archive["checked"] != seal["originals"]
                or sum(c["count"] for c in body["counts"]) != seal["presentations"]
                or archive["above_tolerance"] != seal["out_of_tolerance"]
                or archive["max_abs_difference"] != seal["max_abs_difference"]):
            raise ValueError(f"{dataset}/{provider}: within-run identity or measurements differ from verification")
        status = "verified_within_run"
        evidence.append({"dataset": dataset, "provider": provider, "file": file.name, "status": status,
                         "settings_sha256": design["settings"], "recorded_model": settings["model"],
                         "recorded_version": settings["version"], "selected_model": pin["model"],
                         "selected_version": pin["version"], "store_sha256": seal["sqlite_sha256"],
                         "verification_sha256": policy["verification_sha256"]})
        yield file, store, body, pin, status


def stored_results(store: Path) -> dict[int, dict[str, dict]]:
    with closing(sqlite3.connect(Path(store).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT input_no,variant,data FROM results").fetchall()
    found: dict[int, dict[str, dict]] = {}
    for number, variant, data in rows:
        group = found.setdefault(number, {})
        if type(number) is not int or variant in group:
            raise ValueError("Invalid or duplicated stored replay identity")
        group[variant] = json.loads(data)
    return found


def _verify_trials(body, trials, *, task, class_count=None):
    """Reconcile the scientific receipt with the per-presentation SQLite evidence."""
    from decisionlift.evaluations.A import replay_batches
    from decisionlift.evaluations.A.robustness import effect

    sample = {int(n): entry for n, entry in body["sample"].items()}
    if (not sample or len(sample) != len(body["sample"]) or set(sample) != set(trials)
            or digest(sample) != body["design"]["sample"]):
        raise ValueError("Stored results differ from the frozen request sample")
    counts = Counter()
    changes = {}
    paired = {}
    contexts = replay_batches.verify_receipt(body)
    expected_width = {"binary_classification": 2, "regression": REGRESSION_LEVELS}.get(task, class_count)
    for number, variants in trials.items():
        planned = sample[number]["variants"]
        if set(planned) != set(variants) or len(planned) != len(variants) or "original" not in variants:
            raise ValueError("Stored presentations differ from the frozen variants for a request")
        original = variants["original"]
        ref = np.asarray(original["probabilities"], dtype=float)
        if ref.ndim != 1 or ref.size < 2 or (expected_width is not None and ref.size != expected_width):
            raise ValueError("Invalid original replay probability width")
        paired[number] = {}
        for name, item in variants.items():
            if item.get("batch_context_sha256") != contexts.get(number):
                raise ValueError("Stored presentation differs from its historical batch context")
            status = item["status"]
            counts[name, status] += 1
            same_input = item["native"] == original["native"]
            if status == "canonicalized_by_runtime" and name == "field_order" and same_input:
                continue
            if status != "measured" or same_input != (name == "original" or name in REPEATS):
                raise ValueError("Stored replay status disagrees with the observed native input")
            probs = np.asarray(item["probabilities"], dtype=float)
            if (probs.shape != ref.shape or not np.isfinite(probs).all()
                    or (probs < 0).any() or (probs > 1).any() or abs(probs.sum() - 1) > 1.01e-5):
                raise ValueError("Invalid stored replay probabilities")
            if name == "original":
                continue
            measured = effect(ref, probs, task == "regression")
            recorded = item["effect"]
            if (measured["flip"] is not recorded["flip"]
                    or not _same_summary({k: v for k, v in measured.items() if k != "flip"}, recorded)):
                raise ValueError("Stored replay effect differs from its paired probabilities")
            changes.setdefault(name, []).append(measured)
            paired[number][name] = measured["tv"]
    declared = {(c["variant"], c["status"]): c["count"] for c in body["counts"]}
    if declared != counts or len(declared) != len(body["counts"]) or set(changes) != set(body["effects"]):
        raise ValueError("Replay coverage differs from the observed trials")
    for name, items in changes.items():
        summary = body["effects"][name]
        tv = [v["tv"] for v in items]
        flips = [v["flip"] for v in items if v["flip"] is not None]
        signed = np.array([v["signed"] for v in items])
        expected = dict(measured=len(items), mean_tv=np.mean(tv), median_tv=np.median(tv),
                        mean_signed=signed.mean(axis=0), mean_absolute_shift=np.abs(signed).mean(axis=0),
                        unique_argmax_pairs=len(flips), flip_rate=np.mean(flips) if flips else None)
        if task == "regression":
            expected.update({key: np.mean([v[key] for v in items]) for key in ("mean_change", "variance_change")})
        if not _same_summary(expected, summary):
            raise ValueError("Replay summary differs from the paired probabilities")
    contrasts = body.get("replay_contrasts", {})
    if set(contrasts) != changes.keys() - set(REPEATS):
        raise ValueError("Incomplete replay-noise contrasts")
    for name, row in contrasts.items():
        excess = [values[name] - (values["repeat_1"] + values["repeat_2"]) / 2
                  for values in paired.values() if {name, *REPEATS} <= values.keys()]
        if not _same_summary(dict(matched_requests=len(excess), excess_tv=np.mean(excess) if excess else None), row):
            raise ValueError("Replay-noise contrast differs from its paired controls")


def _same_summary(expected, actual):
    return all(key in actual and (actual[key] is None if value is None else
               actual[key] is not None and np.shape(actual[key]) == np.shape(value)
               and np.allclose(actual[key], value, rtol=1e-12, atol=1e-14))
               for key, value in expected.items())


def request_links(question_path: Path, input_set_id: str, sample) -> pd.DataFrame:
    """Source rows and request modes (per_column/joint) of sampled distinct requests."""
    from decisionlift.features.stores.inputs import _read_set

    keys = {int(n): entry["key"] for n, entry in sample.items()}
    numbers = sorted(keys)
    with closing(sqlite3.connect(Path(question_path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        _, recipe, _, _ = _read_set(db, input_set_id)
        rows = []
        for start in range(0, len(numbers), 500):
            batch = numbers[start:start + 500]
            placeholders = ",".join("?" for _ in batch)
            frozen = dict(db.execute(
                "SELECT input_no,payload_sha256 FROM unique_inputs WHERE input_set_id=? AND input_no IN ("
                + placeholders + ")", [input_set_id, *batch]))
            if any(frozen.get(n) != keys[n] for n in batch):
                raise ValueError("Replay request key differs from the selected frozen question bank")
            rows += db.execute(
                "SELECT input_no,row_position,slot FROM row_map WHERE input_set_id=? AND input_no IN ("
                + placeholders + ")", [input_set_id, *batch]).fetchall()
    slots = recipe["slots"]
    return pd.DataFrame([{"input_no": n, "row_position": pos, "mode": slots[slot]["representation"]}
                         for n, pos, slot in rows], columns=["input_no", "row_position", "mode"])


def _probabilities(results, variant):
    item = results.get(variant)
    return np.asarray(item["probabilities"], float) if item and item.get("status") == "measured" else None


def _distance(p, q, regression):
    return {"tv": float(np.abs(p - q).sum() / 2), "emd": float(earth_movers(p, q)) if regression else np.nan}


def wording_records(trials: dict[int, dict], regression: bool) -> pd.DataFrame:
    """Per request: averaged-pair distance versus single-version distances, plus replay."""
    rows = []
    for number, results in trials.items():
        versions = [_probabilities(results, v) for v in WORDINGS]
        if any(v is None for v in versions):
            continue
        o, p1, p2, p3 = versions
        singles = [_distance(a, b, regression) for a, b in product((o, p1), (p2, p3))]
        averaged = _distance((o + p1) / 2, (p2 + p3) / 2, regression)
        record = {"input_no": number,
                  "single_tv": np.mean([s["tv"] for s in singles]), "averaged_tv": averaged["tv"],
                  "single_emd": np.mean([s["emd"] for s in singles]), "averaged_emd": averaged["emd"]}
        repeats = [_probabilities(results, v) for v in REPEATS]
        if all(r is not None for r in repeats):
            record["replay_tv"] = np.mean([_distance(o, r, regression)["tv"] for r in repeats])
        rows.append(record)
    return pd.DataFrame(rows, columns=["input_no", "single_tv", "averaged_tv", "single_emd",
                                       "averaged_emd", "replay_tv"])


def averaged_presentations(trials: dict[int, dict]) -> dict[str, dict[int, tuple]]:
    """(original, average, all versions) per factor and request; incomplete sets excluded."""
    factors = {"wording": WORDINGS, "option_order": ("original", "option_order"),
               "field_order": ("original", "field_order")}
    found: dict[str, dict[int, tuple]] = {factor: {} for factor in factors}
    for number, results in trials.items():
        for factor, variants in factors.items():
            if variants[-1] not in results:
                continue
            versions = [_probabilities(results, v) for v in variants]
            if all(v is not None for v in versions):
                found[factor][number] = (versions[0], np.mean(versions, axis=0), versions)
    return found


def outcome_levels(all_targets, y, levels=REGRESSION_LEVELS):
    """Observed ordered level 0..levels-1 of each target: equal-frequency bins of the dataset's
    targets (evaluation only). Tied cut-offs are kept, so some levels may stay empty."""
    reference = np.asarray(all_targets, float)
    reference = reference[np.isfinite(reference)]
    edges = np.quantile(reference, np.arange(1, levels) / levels)
    return np.searchsorted(edges, np.asarray(y, float), side="right")


def ranked_probability_score(observed_level, p):
    """Mean ranked probability score (Epstein 1969; strictly proper for ordered outcomes) in [0, 1]."""
    p = np.asarray(p, float)
    observed = np.arange(p.shape[1])[None, :] >= np.asarray(observed_level)[:, None]
    return float(np.mean(((np.cumsum(p, axis=1) - observed) ** 2).sum(axis=1) / (p.shape[1] - 1)))


def _scores(y, p, task, bins, observed_level):
    from decisionlift.evaluations.A.zero_shot import score_classification, score_regression

    p = p / p.sum(axis=1, keepdims=True)
    if task != "regression":
        return score_classification(y, p, task, bins)[0]
    return {**score_regression(y, p),
            "ranked_probability_score": ranked_probability_score(observed_level, p)}


def quality_records(found, links, targets, task, bins) -> list[dict]:
    """Stand-alone scores of the original, averaged and single presentations on joint rows."""
    joint = links[links["mode"].eq("joint")]
    rows = []
    for factor, sets in found.items():
        rows_used = joint[joint.input_no.isin(sets)]
        if rows_used.empty:
            continue
        y = targets[rows_used.row_position.to_numpy()]
        observed = outcome_levels(targets, y) if task == "regression" else None
        numbers = rows_used.input_no.tolist()

        stacks = {"original": [np.stack([sets[n][0] for n in numbers])],
                  "average": [np.stack([sets[n][1] for n in numbers])],
                  "mean_single": [np.stack([sets[n][2][i] for n in numbers])
                                  for i in range(len(sets[numbers[0]][2]))]}
        presentations = {name: [_scores(y, p, task, bins, observed) for p in stack]
                         for name, stack in stacks.items()}
        for presentation, scored in presentations.items():
            for metric in scored[0]:
                rows.append({"factor": factor, "presentation": presentation, "metric": metric,
                             "value": float(np.mean([s[metric] for s in scored])),
                             "requests": int(rows_used.input_no.nunique()), "rows": len(rows_used),
                             "versions": len(scored) if presentation == "mean_single" else 1})
    return rows


def _mode_effects(trials, links, base):
    modes = links.groupby("input_no")["mode"].agg(set)
    rows = []
    for mode in ("per_column", "joint"):
        numbers = [n for n in trials if mode in modes.get(n, set())]
        variants = sorted({v for n in numbers for v, r in trials[n].items() if r.get("effect")})
        for variant in variants:
            effects = [(n, trials[n][variant]["effect"]) for n in numbers
                       if trials[n].get(variant, {}).get("effect")]
            flips = [e["flip"] for _, e in effects if e["flip"] is not None]
            excess = [e["tv"] - np.mean([trials[n][r]["effect"]["tv"] for r in REPEATS])
                      for n, e in effects
                      if variant not in REPEATS and all(trials[n].get(r, {}).get("effect") for r in REPEATS)]
            rows.append({**base, "mode": mode, "variant": variant, "measured": len(effects),
                         "mean_tv": float(np.mean([e["tv"] for _, e in effects])),
                         "flip_rate": float(np.mean(flips)) if flips else np.nan,
                         "unique_argmax_pairs": len(flips), "matched_requests": len(excess),
                         "excess_tv": float(np.mean(excess)) if excess else np.nan})
    return rows


def collect(root: Path, cfg: dict, *, roster=None, load_targets=None, question_path=None,
            within_run=None) -> dict[str, pd.DataFrame]:
    """All export tables from completed campaigns (labels only for the quality scores)."""
    from decisionlift.evaluations.A.zero_shot import target_values

    load_targets = load_targets or _dataset_targets
    question_path = question_path or paths.dataset_question_path
    bins = cfg["averaging"]["calibration_bins"]
    tables = {name: [] for name in COLLECTED}
    targets_cache = {}
    shared_designs = {}
    evidence = tables["release_evidence"]
    runs = ((f, f.with_suffix(".sqlite3"), body, pin, status)
            for f, body, pin, status in _selected_runs(root, roster=roster, release_evidence=evidence))
    if within_run:
        runs = chain(runs, _verified_paired_runs(**within_run, evidence=evidence))
    seen = set()
    for file, store, body, pin, release_status in runs:
        design = body["design"]
        dataset, provider = design["dataset"], design["provider"]
        if (dataset, provider) in seen:
            raise ValueError(f"{dataset}/{provider}: multiple selected A2 campaigns")
        seen.add((dataset, provider))
        paired_design = (design["source"], design["sample"], design["wording"], design["config"])
        if design["config"] != digest(identity_view(cfg)) or shared_designs.setdefault(dataset, paired_design) != paired_design:
            raise ValueError("Selected A2 campaigns use different questions, samples or study configurations")
        base = {"dataset": dataset, "provider": provider}
        trials = stored_results(store)
        reported = set()
        for variants in trials.values():
            for trial in variants.values():
                if trial.get("status") != "measured":
                    continue
                model, version = trial.get("reported_model"), trial.get("reported_version")
                if ((model is not None and model != pin["model"]) or (version is not None and version != pin["version"])
                        or (release_status in {"recorded_settings", "reviewed_replay_parity", "verified_within_run"} and
                            (not model or (pin.get("delivery") == "self_hosted" and not version)))):
                    raise ValueError(f"{dataset}/{provider}: stored reply differs from its requested decision release")
                if model:
                    reported.add(model)
        if dataset not in targets_cache:
            targets_cache[dataset] = load_targets(dataset, target_values)
        task, targets = targets_cache[dataset]
        _verify_trials(body, trials, task=task,
                       class_count=len(np.unique(targets)) if task == "multiclass_classification" else None)
        links = request_links(question_path(dataset), design["source"], body["sample"])
        if (set(links.input_no) != set(trials) or not links.row_position.between(0, len(targets) - 1).all()
                or not links["mode"].isin(["per_column", "joint"]).all()
                or links.loc[links["mode"] == "joint", "row_position"].duplicated().any()):
            raise ValueError("Incomplete or invalid source-row links for the frozen replay sample")
        archive = body.get("extraction_comparison") or {}
        tables["sources"].append({**base, "file": file.name, "json_sha256": file_sha256(file),
                                  "design_sha256": digest(design), "requests": len(trials),
                                  "model": pin["model"], "version": pin["version"],
                                  "settings_sha256": design.get("settings"), "release_evidence": release_status,
                                  "reported_model": next(iter(reported), None),
                                  "task": task, "effect_reference": "fresh_original_same_run",
                                  "archive_checked": archive.get("checked"), "archive_exact": archive.get("exact"),
                                  "archive_above_tolerance": archive.get("above_tolerance"),
                                  "archive_max_difference": archive.get("max_abs_difference"),
                                  "archive_tolerance": design.get("parity_tolerance")})
        tables["coverage"] += [{**base, **row} for row in body["counts"]]
        tables["effects"] += [{**base, "variant": variant, **item,
                               **body.get("replay_contrasts", {}).get(variant, {})}
                              for variant, item in body["effects"].items()]
        tables["mode_effects"] += _mode_effects(trials, links, base)
        wording = wording_records(trials, task == "regression")
        modes = links.groupby("input_no")["mode"].agg(set)
        for mode in ("per_column", "joint"):
            members = {n for n, found in modes.items() if mode in found}
            subset = wording[wording.input_no.isin(members)]
            if subset.empty:
                continue
            tables["wording_averaging"].append({
                **base, "task": task, "mode": mode, "requests": len(subset),
                "single_tv": subset.single_tv.mean(), "averaged_tv": subset.averaged_tv.mean(),
                "averaged_to_single_tv": subset.averaged_tv.mean() / subset.single_tv.mean()
                if subset.single_tv.mean() > 0 else np.nan,
                "single_emd": subset.single_emd.mean(), "averaged_emd": subset.averaged_emd.mean(),
                "replay_requests": int(subset.replay_tv.notna().sum()),
                "replay_tv": subset.replay_tv.mean()})
        found = averaged_presentations(trials)
        canonicalized = sum(r.get("field_order", {}).get("status") == "canonicalized_by_runtime"
                            for r in trials.values())
        tables["averaging_quality"] += [
            {**base, "task": task, **row, "field_order_canonicalized": canonicalized}
            for row in quality_records(found, links, targets, task, bins)]
    columns = {"averaging_quality": ["dataset", "provider", "task", "factor", "presentation", "metric",
                                     "value", "requests", "rows", "versions",
                                     "field_order_canonicalized"]}
    return {name: pd.DataFrame(rows, columns=columns.get(name)) if rows or name in columns
            else pd.DataFrame(rows) for name, rows in tables.items()}


def historical_tables(evidence=None) -> dict[str, pd.DataFrame]:
    """The dated Experiment 0 sensitivity probes (three real inputs; not the 500-request study).

    Receipts are identified by file name and SHA-256; absolute local paths are not exported.
    """
    if evidence is None:
        from decisionlift.evaluations.A.diagnostic_reports import prompt_evidence

        evidence = prompt_evidence()
    changes, _, sources = evidence
    changes = changes.drop(columns=["source"], errors="ignore").reset_index(drop=True)
    sources = pd.DataFrame([{**item, "path": PureWindowsPath(item["path"]).name,  # handles / and \ on every OS
                             "input_sets": json.dumps(item.get("input_sets", []))}
                            for item in sources],
                           columns=["path", "sha256", "created_utc", "status", "scope", "input_sets"])
    return {"historical_0a": changes, "historical_0a_sources": sources}


def _dataset_targets(dataset_id, target_values):
    from decisionlift.core.registry import load_catalog, load_dataset, selected_entries

    entry = next(e for e in selected_entries(load_catalog(), load_yaml("B1"))
                 if e["id"] == dataset_id)
    dataset = load_dataset(entry, allow_download=False)
    return dataset.metadata.task_type, target_values(dataset)


def analysis_identity(cfg: dict, cohort=None) -> str:
    from decisionlift.evaluations.common.acceptance import EXECUTION_FIELDS
    from decisionlift.evaluations.common.cohorts import cohort_record

    settings = {k: v for k, v in identity_view(cfg).items() if k not in EXECUTION_FIELDS and k != "scientific_dispatch"}
    record = cohort_record(cohort)
    return digest({"behavior": settings, "schema": SCHEMA, "cohort": record, "reporting": load_yaml("A2/reporting"),
                   "selectors": _release_selectors(record["decision_roster"]),
                   "analysis": versions("A2")})


def read_export(target=None, *, cohort=None):
    cfg = load_yaml("A2")
    return study_export.read_export(target or export_path(cohort), schema=SCHEMA, tables=TABLES,
                                    identity=analysis_identity(cfg, cohort))


def build(*, cohort=None):
    from decisionlift.core.registry import load_catalog, selected_entries
    from decisionlift.evaluations.common.cohorts import cohort_record

    study_export.require_mindwell_cpu("A2 stability")
    cfg = load_yaml("A2")
    record = cohort_record(cohort)
    root = paths.results_dir("robustness", phase="A2")
    policy = load_yaml("A2/reporting")["within_run"]
    roster = record["decision_roster"]
    pins = _release_selectors(roster)
    review = None
    if policy["provider"] in pins:
        review = dict(policy=policy, pin=pins[policy["provider"]],
                      datasets=[e["id"] for e in selected_entries(load_catalog(), load_yaml("B1"))],
                      review_path=paths.manifests_dir("A2") / policy["verification"],
                      manifests=paths.manifests_dir("A0") / "robustness_archive_audit",
                      stores=paths.results_dir("robustness_archive_audit", phase="A0"))
    tables = collect(root, cfg, roster=roster, within_run=review)
    if tables["sources"].empty:
        raise ValueError("No completed scientific robustness campaign matches the selected releases")
    tables.update(historical_tables())
    receipts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(root.rglob("*.json"))]
    target = study_export.write_export(export_path(cohort), tables, schema=SCHEMA,
                                       identity=analysis_identity(cfg, cohort), origin=study_export.job_origin(),
                                       extra=record, run=run_identity("A2"),
                                       commits=study_export.input_commits(r for r in receipts if r.get("completed") is True))
    print(f"{target}  SHA256 {file_sha256(target)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", metavar="COHORT")
    build(cohort=parser.parse_args().cohort)

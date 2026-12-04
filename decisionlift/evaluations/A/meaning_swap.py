"""A2/meaning_swap. Paired answer-meaning reversals on the frozen A2 wording sample.

A2's four registered studies change the presentation and expect the probabilities to stay
the same. This section changes the meaning attached to the answers and expects the
probabilities to follow it:

- Binary: the question asks whether the evidence supports the *other* class rather than
  the positive class (the two quoted class names and the positive/other fields swap).
  A model that reads the target answers p' = 1 - p.
- Regression: every score keeps its position on the nine-level scale but receives the
  mirrored meaning (score v reads the description of -v). A model that reads the level
  meanings answers p'(v) = p(-v).
- Multiclass is excluded. Its answers are the original class names, which carry their own
  meaning, so attaching another class's meaning to a name would contradict it. Answer
  position is already A2's option-order study.

Every reversed request is paired with a fresh execution of the unchanged original in the
same run (and, for batch-sensitive models, in the same historical batch). This module
reuses the A2 sampler and runtime helpers without changing them, and its settings live in
the `A2/meaning_swap` section, so the published A2 identities and export stay valid.
"""

import argparse
import json
import os
import sqlite3
from contextlib import ExitStack, closing
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from decisionlift.core.provenance import run_identity, version_label
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import identity_view, load_yaml
from decisionlift.core.utils.locking import file_lock
from decisionlift.core.utils.serialization import canonical_json, digest, file_sha256, write_json
from decisionlift.evaluations.A import replay_batches, replay_evidence, robustness
from decisionlift.evaluations.common.research_questions import random_probe_requests
from decisionlift.features.questions.requests import IntendedRequest
from decisionlift.features.stores.inputs import iter_prepared_inputs

STUDY = "meaning_swap"
RESULT_KIND = "meaning_swap"
ELIGIBLE_KINDS = ("binary_probability", "ordered_choice")


def config():
    return load_yaml("A2/meaning_swap")


def swap(payload):
    """Return the request with reversed answer meanings; never touch text fields or the state."""
    out = deepcopy(payload)
    q = out["question"]
    if q["kind"] == "binary_probability":
        positive, other = q["positive_class"], q["other_class"]
        task = out["state"]["task"]
        definitions = task.get("documentary_definition", {}).get("class_definitions")
        if definitions is None:
            if not all(isinstance(value, str) for value in (positive, other)):
                raise ValueError("Binary class codes require documented names")
            names = [positive, other]
        else:
            labels = list(map(canonical_json, task["class_labels"]))
            codes = list(map(canonical_json, (positive, other)))
            if (len(labels) != 2 or len(set(codes)) != 2 or set(labels) != set(codes)
                    or set(definitions) != {"c000", "c001"}):
                raise ValueError("Binary class codes and documentary definitions disagree")
            names = [definitions[f"c{labels.index(code):03d}"] for code in codes]
        if not all(isinstance(name, str) and name.strip() for name in names):
            raise ValueError("Binary class names must be nonempty strings")
        a, b = map(canonical_json, names)
        comparison = f"{a} rather than {b}"
        if a == b or q["text"].count(a) != 1 or q["text"].count(b) != 1 or comparison not in q["text"]:
            raise ValueError("Binary question must name each class exactly once and unambiguously")
        q["text"] = q["text"].replace(comparison, f"{b} rather than {a}")
        q["positive_class"], q["other_class"] = other, positive
    elif q["kind"] == "ordered_choice":
        levels = q["allowed_answers"]
        meanings = {level["score"]: level["meaning"] for level in levels}
        if ([level["score"] for level in levels] != list(range(-4, 5))
                or not all(isinstance(label, str) and label.strip() for label in meanings.values())
                or len(set(meanings.values())) != 9):
            raise ValueError("Expected the agreed nine-level regression scale")
        q["allowed_answers"] = [{**level, "meaning": meanings[-level["score"]]} for level in levels]
    else:
        raise ValueError("Meaning reversal applies to binary and regression questions only")
    return out


def realign(probabilities, kind):
    """Map the reversed request's answer back onto the original answer meanings.

    Binary readouts are [P(other), P(positive)] for the request's own classes, regression
    readouts the nine scores from -4 to +4; in both cases the mapping is a reversal.
    """
    if kind not in ELIGIBLE_KINDS:
        raise ValueError("Unsupported question kind")
    values = list(probabilities)
    if len(values) != (2 if kind == "binary_probability" else 9):
        raise ValueError("Unexpected readout length")
    return values[::-1]


def effect(reference, swapped, kind, replay_tv=None):
    """Realigned distance (0 = follows the meaning) next to the unrealigned distance
    (what an answer that ignores the meaning would score: 0 = unchanged answer)."""
    p, raw = np.asarray(reference, float), np.asarray(swapped, float)
    q = np.asarray(realign(raw, kind))
    out = dict(
        tv_realigned=float(np.abs(q - p).sum() / 2),
        tv_unrealigned=float(np.abs(raw - p).sum() / 2),
        signed_realigned=(q - p).tolist(),
    )
    if replay_tv is not None:
        out["a2_replay_tv"] = replay_tv
        out["excess_over_a2_replay_tv"] = out["tv_realigned"] - replay_tv
    if kind == "ordered_choice":
        levels = np.arange(-4, 5)
        out.update(expected_level_reference=float(p @ levels),
                   expected_level_realigned=float(q @ levels),
                   expected_level_shift_realigned=float((q - p) @ levels))
    return out


def summarize(effects):
    """One denotes exact realignment with movement; zero denotes equal distances.

    An unchanged distribution in every pair leaves the ratio undefined.
    """
    if not effects:
        return dict(measured=0)
    realigned = np.array([e["tv_realigned"] for e in effects])
    unrealigned = np.array([e["tv_unrealigned"] for e in effects])
    total = unrealigned.sum()
    result = dict(
        measured=len(effects),
        mean_tv_realigned=float(realigned.mean()),
        median_tv_realigned=float(np.median(realigned)),
        mean_tv_unrealigned=float(unrealigned.mean()),
        meaning_following=float(1 - realigned.sum() / total) if total > 0 else None,
    )
    excess = [e["excess_over_a2_replay_tv"] for e in effects if "a2_replay_tv" in e]
    result.update(replay_matched=len(excess), excess_over_a2_replay_tv=float(np.mean(excess)) if excess else None)
    if "expected_level_shift_realigned" in effects[0]:
        shifts = [e["expected_level_shift_realigned"] for e in effects]
        result.update(mean_expected_level_shift_realigned=float(np.mean(shifts)),
                      mean_absolute_expected_level_shift_realigned=float(np.mean(np.abs(shifts))))
    return result


def _raw_receipts(roster, datasets=None):
    """Find current individual full-run receipts before native export."""
    cfg = config()
    expected_config = digest(identity_view(cfg))
    root = paths.results_dir(RESULT_KIND, phase="A2")
    seen = set()
    for path in sorted(root.glob("*/*/*.json")):
        dataset, provider = path.relative_to(root).parts[:2]
        if provider not in roster or (datasets is not None and dataset not in datasets):
            continue
        body = json.loads(path.read_text(encoding="utf-8"))
        design = body["design"]
        if (body.get("completed") is not True or design.get("pilot") is not False
                or design.get("config") != expected_config or design.get("experiment_code") != experiment_code()):
            continue
        if (design.get("study") != STUDY or design.get("observability") != "tokenizer_input"
                or (design.get("dataset"), design.get("provider")) != (dataset, provider)
                or path.stem != digest(design) or design.get("settings") != digest(body["decision_settings"])
                or not design.get("source") or not design.get("a2_receipt")
                or body.get("question_kind") not in ELIGIBLE_KINDS):
            raise ValueError(f"{path}: inconsistent meaning-reversal identity")
        sample = {int(n): t for n, t in body["sample"].items()}
        summary = body["summary"]
        if (digest(sample) != design.get("sample") or len(sample) != len(body["sample"])
                or len({t["key"] for t in sample.values()}) != len(sample)
                or any(t["variants"] != ["original", STUDY] for t in sample.values())
                or summary["measured"] != len(sample) or not 0 < len(sample) <= cfg["requests_per_dataset"]):
            raise ValueError(f"{path}: invalid paired meaning-reversal sample")
        distances = [summary[k] for k in ("mean_tv_realigned", "median_tv_realigned", "mean_tv_unrealigned")]
        if not all(0 <= value <= 1 + 1e-12 for value in distances):
            raise ValueError(f"{path}: invalid total variation distance")
        aligned, _, original = distances
        score = summary["meaning_following"]
        if (original == 0 and score is not None) or (original > 0 and
                (score is None or not np.isclose(score, 1 - aligned / original, rtol=1e-12, atol=1e-12))):
            raise ValueError(f"{path}: inconsistent meaning-following score")
        if (dataset, provider) in seen:
            raise ValueError(f"Several completed meaning reversals for {provider}/{dataset}")
        seen.add((dataset, provider))
        yield path, body


def _scope():
    from decisionlift.core.registry import datasets
    from decisionlift.evaluations.common.cohorts import cohort_record

    eligible = config()["eligible_tasks"]
    dataset_ids = sorted(n for n, d in datasets(selected=True).items() if d.meta.task_type in eligible)
    return cohort_record("open_weight")["decision_roster"], dataset_ids


def export_path():
    return paths.results_dir(RESULT_KIND, phase="A2") / Path(config()["export"]).name


def _export_identity():
    roster, datasets = _scope()
    return digest(dict(config=identity_view(config()), code=experiment_code(), roster=roster, datasets=datasets))


def read_export(target=None):
    """Read the compact native export after checking the version, membership and every table checksum."""
    from decisionlift.evaluations.common import study_export

    frames, receipt = study_export.read_export(
        target or export_path(), schema="decisionlift.meaning_swap.v2", tables=("cells", "sources"),
        identity=_export_identity())
    if frames:
        roster, datasets = _scope()
        expected = {(p, d) for p in roster for d in datasets}
        for frame in frames.values():
            if len(frame) != len(expected) or set(zip(frame.provider, frame.dataset)) != expected:
                raise ValueError("Incomplete or duplicated cell in compact meaning-swap export")
        cells = frames["cells"].set_index(["provider", "dataset"])
        for row in frames["sources"].itertuples(index=False):
            body = json.loads(row.receipt_json)
            cell = cells.loc[(row.provider, row.dataset)]
            if (body["design"]["provider"] != row.provider or body["design"]["dataset"] != row.dataset
                    or any(key not in cell or (not pd.isna(cell[key]) if value is None else cell[key] != value)
                           for key, value in body["summary"].items())):
                raise ValueError("Compact meaning-swap table differs from its source summary")
    return frames, receipt


def completed_receipts(roster, datasets=None):
    """Use the verified compact export when transferred, or the available individual full receipts."""
    target = export_path()
    if not target.is_file():
        sources = None
        pilots, frozen = {}, {}
        for path, body in _raw_receipts(roster, datasets):
            if sources is None:
                sources = _prior_export()
            _validate_scientific(path, body, *sources, pilots, frozen)
            yield path, body
        return
    frames, receipt = read_export(target)
    if receipt["status"] != "verified_export":
        raise ValueError(f"Unverified compact meaning-swap export: {receipt['status']}")
    for row in frames["sources"].itertuples(index=False):
        if row.provider in roster and (datasets is None or row.dataset in datasets):
            yield target, json.loads(row.receipt_json)


def _wording_sample(trials):
    return {int(n): {"key": t["key"], "variants": ["original", STUDY]}
            for n, t in trials.items() if "paraphrase_1" in t["variants"]}


def _pilot_sample(dataset, full_sample, limit):
    keys = {t["key"]: n for n, t in full_sample.items()}
    chosen = random_probe_requests(keys, dataset_id=dataset, limit=limit,
                                   seed=load_yaml("A2")["seed"], study="meaning_swap_pilot")
    return {keys[k]: full_sample[keys[k]] for k in chosen}


def trials_for(path, dataset, limit):
    """Draw the registered A2 wording sample. Each pilot checks members of that same sample."""
    identity, wording, trials = robustness.sample(path, dataset, config()["requests_per_dataset"])
    full_sample = _wording_sample(trials)
    chosen = _pilot_sample(dataset, full_sample, limit) if limit < len(full_sample) else full_sample
    return identity, wording, chosen


def experiment_code():
    """The meaning-reversal run-identity version (`A2/meaning_swap`), never a path or checksum."""
    return version_label("A2/meaning_swap")


def _admitted_a2_run(sources, dataset, provider, settings):
    """Resolve the exact full-sample source selected by the verified paired A2 export."""
    rows = sources[(sources.dataset == dataset) & (sources.provider == provider)]
    if len(rows) != 1 or rows.iloc[0].settings_sha256 != settings:
        raise ValueError(f"{provider}/{dataset}: require the selected full A2 sample and runtime")
    row = rows.iloc[0]
    if Path(row.file).name != row.file or row.file != row.design_sha256 + ".json":
        raise ValueError("Invalid source filename in paired A2 export")
    if row.release_evidence == "verified_within_run":
        policy = load_yaml("A2/reporting")["within_run"]
        review = paths.manifests_dir("A2") / policy["verification"]
        if provider != policy["provider"] or file_sha256(review) != policy["verification_sha256"]:
            raise ValueError("Unverified full-sample A2 within-run amendment")
        proof = json.loads(review.read_bytes())
        if proof["status"] != "all_measurements_verified" or proof["incomplete"]:
            raise ValueError("A2 within-run verification is incomplete")
        seal = proof["valid"][dataset]
        kind = "robustness_archive_audit"
        file = paths.manifests_dir("A0") / kind / dataset / provider / row.file
        store = paths.results_dir(kind, dataset, provider, phase="A0") / file.with_suffix(".sqlite3").name
        if seal["receipt_sha256"] != row.json_sha256 or file_sha256(store) != seal["sqlite_sha256"]:
            raise ValueError("Sealed A2 within-run source differs from the native verifier")
    else:
        file = paths.results_dir("robustness", dataset, provider, phase="A2") / row.file
        store = file.with_suffix(".sqlite3")
    if file_sha256(file) != row.json_sha256:
        raise ValueError("Selected A2 receipt differs from the paired export")
    body = json.loads(file.read_bytes())
    old = body["design"]
    amended = row.release_evidence == "verified_within_run"
    if (not body["completed"] or old.get("pilot") is not amended or old["provider"] != provider
            or old["dataset"] != dataset or old["settings"] != settings or digest(body["decision_settings"]) != settings
            or digest(old) != file.stem or old["sample"] != digest({int(n): t for n, t in body["sample"].items()})
            or (amended and old.get("purpose") != policy["purpose"])):
        raise ValueError("Selected A2 receipt does not identify the expected full-sample measurements")
    return body, store, dict(a2_receipt=file.name, a2_receipt_sha256=row.json_sha256,
                             a2_release_evidence=row.release_evidence)


def _a2_controls(store, old, sample):
    """Read the recorded native originals and the two old repeats on shared request IDs."""
    controls = {}
    with closing(sqlite3.connect(store.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for n in sample:
            variants = old["sample"][str(n)]["variants"]
            rows = {v: json.loads(raw) for v, raw in db.execute(
                "SELECT variant,data FROM results WHERE input_no=? AND variant IN ('original','repeat_1','repeat_2')",
                (n,))}
            expected = {"original", "repeat_1", "repeat_2"}.intersection(variants)
            if rows.keys() != expected or any(r["status"] != "measured" for r in rows.values()):
                raise ValueError("Selected A2 source is missing an unchanged control")
            original = rows["original"]
            repeats = [r for v, r in rows.items() if v != "original"]
            if any(r["native"] != original["native"] for r in repeats):
                raise ValueError("A2 repeats differ from the original native input")
            tv = [float(np.abs(np.subtract(r["probabilities"], original["probabilities"])).sum() / 2)
                  for r in repeats]
            controls[n] = (original["native"], float(np.mean(tv)) if tv else None)
    return controls


def _expected_swaps(dataset, source, sample, kind):
    """Rebuild the registered reversal from each immutable bank row for an independent readback."""
    bank = paths.dataset_question_path(dataset)
    original_text = robustness.catalogue()[dataset]["original"]
    expected = {}
    numbers = sorted(sample)
    for start in range(0, len(numbers), 500):
        for row in iter_prepared_inputs(bank, input_set_id=source, input_numbers=numbers[start:start + 500]):
            n, payload = row["input_no"], row["payload"]
            if (row["payload_sha256"] != sample[n]["key"] or payload["question"]["text"] != original_text
                    or payload["question"]["kind"] != kind):
                raise ValueError("Meaning-swap source differs from the frozen request bank")
            expected[n] = digest(swap(payload))
    if expected.keys() != sample.keys():
        raise ValueError("Missing selected meaning-swap request from the frozen bank")
    return expected


def _archive_summary(deviations, settings):
    tolerance = load_yaml("0/gpu_contracts")["batch_probability_tolerance"]
    return dict(checked=len(deviations), exact=sum(d == 0 for d in deviations), extraction_settings=settings,
                max_abs_difference=max(deviations), tolerance=tolerance, above_tolerance=sum(d > tolerance for d in deviations))


def _qualifying_pilots(cfg, provider, design, sources):
    """Bind the two native pilot databases, including their input, runtime and paired witnesses."""
    passed = {}
    for dataset in cfg["qualifying_datasets"]:
        prior, old_store, _ = _admitted_a2_run(sources, dataset, provider, design["settings"])
        expected = _pilot_sample(dataset, _wording_sample(prior["sample"]), cfg["pilot_requests"])
        for file in paths.manifests_dir("A0").joinpath(RESULT_KIND, dataset, provider).glob("*.json"):
            body = json.loads(file.read_bytes())
            tested = body["design"]
            if (tested.get("pilot") is not True or body.get("completed") is not True
                    or any(tested.get(k) != design[k] for k in ("settings", "experiment_code", "config", "provider"))
                    or tested.get("source") != prior["design"]["source"] or tested.get("dataset") != dataset):
                continue
            if (file.stem != digest(tested) or tested.get("study") != STUDY
                    or tested.get("observability") != "tokenizer_input"
                    or tested.get("sample") != digest(expected)
                    or {int(n): t for n, t in body["sample"].items()} != expected
                    or digest(body["decision_settings"]) != tested["settings"]
                    or body["summary"]["measured"] != len(expected)):
                raise ValueError(f"{dataset}: inconsistent A0 meaning-swap identity or sample")
            store = paths.results_dir(RESULT_KIND, dataset, provider, phase="A0") / file.with_suffix(".sqlite3").name
            if file_sha256(store) != body["store_sha256"]:
                raise ValueError(f"{dataset}: A0 meaning-swap measurements differ from receipt")
            contexts = replay_batches.verify_receipt(body)
            comparison = body["extraction_comparison"]
            if (comparison["checked"] != len(expected)
                    or comparison["extraction_settings"] != prior["extraction_comparison"]["extraction_settings"]):
                raise ValueError(f"{dataset}: incomplete frozen extraction control")
            original_inputs = {n: (native, None) for n, (native, _) in _a2_controls(old_store, prior, expected).items()}
            swaps = _expected_swaps(dataset, tested["source"], expected, body["question_kind"])
            jobs, deviations = set(), []
            observed = _verified_pairs(store, expected, body["decision_settings"], body["question_kind"],
                                       contexts, original_inputs, jobs=jobs, swaps=swaps, deviations=deviations)
            if (summarize(observed) != body["summary"] or sorted(jobs) != body["native_jobs"]
                    or comparison != _archive_summary(deviations, comparison["extraction_settings"])):
                raise ValueError(f"{dataset}: native pilot summary differs from its paired measurements")
            if dataset in passed:
                raise ValueError(f"{dataset}: multiple eligible meaning-swap pilots")
            passed[dataset] = file_sha256(file)
    if passed.keys() != set(cfg["qualifying_datasets"]):
        raise ValueError("Require matching native meaning-reversal pilots on both registered datasets")
    return passed


def _verified_pairs(store, sample, settings, kind, contexts, controls=None, *, jobs=None, swaps=None, deviations=None):
    """Recompute every contrast from the saved paired probabilities and native input witnesses."""
    with closing(sqlite3.connect(store.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = {}
        for n, variant, raw in db.execute("SELECT input_no, variant, data FROM results ORDER BY input_no"):
            rows.setdefault(n, {})[variant] = json.loads(raw)
    if rows.keys() != sample.keys():
        raise ValueError("Meaning-swap store differs from the registered sample")
    effects = []
    for n, pair in rows.items():
        if set(pair) != {"original", STUDY}:
            raise ValueError("Incomplete meaning-swap pair")
        original, changed = pair["original"], pair[STUDY]
        for result in (original, changed):
            probs = np.asarray(result["probabilities"], float)
            if (result["status"] != "measured" or result["reported_model"] != settings["model"]
                    or result["reported_version"] != settings["version"] or result["input_tokens"] < 1
                    or result.get("batch_context_sha256") != contexts.get(n)
                    or any(len(result[key]) != 64 for key in ("native", "response_sha256", "payload_sha256"))
                    or len(probs) != (2 if kind == "binary_probability" else 9)
                    or not (np.isfinite(probs) & (probs >= 0) & (probs <= 1)).all()
                    or not np.isclose(probs.sum(), 1, atol=1e-5, rtol=0)):
                raise ValueError("Invalid native meaning-swap readout")
        job = original["execution"]
        if (job != changed["execution"] or job["cluster"] != "mindwell" or job["partition"] != "gpu_b200"
                or not job["job_id"].isdigit() or original["payload_sha256"] != sample[n]["key"]
                or original["payload_sha256"] == changed["payload_sha256"] or original["native"] == changed["native"]):
            raise ValueError("Meaning-swap pair lacks a shared native execution or changed input")
        if jobs is not None:
            jobs.add(job["job_id"])
        if swaps is not None and changed["payload_sha256"] != swaps[n]:
            raise ValueError("Measured meaning-swap payload differs from the registered reversal")
        if deviations is not None:
            deviation = original["archive_max_abs_difference"]
            if not np.isfinite(deviation) or not 0 <= deviation <= 1:
                raise ValueError("Invalid archive comparison for a fresh original")
            deviations.append(deviation)
        if controls is not None and controls[n][0] != original["native"]:
            raise ValueError("Meaning-swap original differs from the selected A2 tokenizer input")
        noise = controls[n][1] if controls is not None else None
        expected = effect(original["probabilities"], changed["probabilities"], kind, noise)
        if changed.get("effect") != expected:
            raise ValueError("Meaning-swap effect differs from the paired probabilities or unchanged repeats")
        effects.append(expected)
    return effects


def _prior_export():
    from decisionlift.evaluations.A import robustness_export

    tables, receipt = robustness_export.read_export(cohort="open_weight")
    if receipt["status"] != "verified_export":
        raise ValueError("Require the verified paired A2 source export")
    return tables["sources"], receipt["sha256"]


def _measure_pair(db, n, payloads, native, client, batch, context, archive, record, kind, noise, execution):
    """Commit a complete pair atomically, recording each attempt even if its partner fails."""
    saved = {v: json.loads(raw) for v, raw in db.execute(
        "SELECT variant,data FROM results WHERE input_no=?", (n,))}
    if saved:
        if (set(saved) != set(payloads) or any(saved[v]["native"] != native[v]
                or saved[v].get("batch_context_sha256") != context for v in payloads)):
            raise ValueError("Saved meaning-swap pair has a different native input or batch context")
        deviation = archive.compare(record, saved["original"])
        if saved["original"]["archive_max_abs_difference"] != deviation:
            raise ValueError("Saved original differs from its archived extraction control")
        return deviation
    pair = {}
    for variant, payload in payloads.items():
        request = IntendedRequest(json.dumps(payload, ensure_ascii=False), canonical_json(client.settings), "{}")
        try:
            response = batch.evaluate(client, request, None) if batch else client.evaluate(request)
            probs = robustness.readout(request, response, "original")
            result = dict(status="measured", native=native[variant], probabilities=probs,
                          payload_sha256=digest(payload), response_sha256=digest(response),
                          reported_model=response["model"], reported_version=response["version"],
                          input_tokens=response["usage"]["input_tokens"], execution=execution,
                          batch_context_sha256=context)
            if variant == "original":
                deviation = archive.compare(record, result)
                result["archive_max_abs_difference"] = deviation
            else:
                result["effect"] = effect(pair["original"]["probabilities"], probs, kind, noise)
        except Exception as exc:
            with db:
                db.execute("INSERT INTO attempts VALUES(?,?,?,?)", (n, variant, "failed", type(exc).__name__))
            raise
        with db:
            db.execute("INSERT INTO attempts VALUES(?,?,?,?)", (n, variant, "measured", result["response_sha256"]))
        pair[variant] = result
    with db:
        db.executemany("INSERT INTO results VALUES(?,?,?)",
                       [(n, v, canonical_json(result)) for v, result in pair.items()])
    return deviation


def run(dataset, provider, *, pilot, client=None):
    from decisionlift.features.catalog import SELF_HOSTED
    from decisionlift.features.extraction.self_hosted import SelfHostedClient

    if provider not in SELF_HOSTED:
        raise ValueError("The meaning reversal covers the self-hosted cohort; hosted Jev needs its own budget")
    cfg = config()
    path = paths.dataset_question_path(dataset)
    limit = min(cfg["pilot_requests"], cfg["requests_per_dataset"]) if pilot else cfg["requests_per_dataset"]
    identity, wording, trials = trials_for(path, dataset, limit)
    if not trials:
        raise ValueError("No frozen requests for the meaning reversal")
    first = next(iter_prepared_inputs(path, input_set_id=identity, input_numbers=[min(trials)]))
    swap(first["payload"])  # Resolve documentary codes and eligibility before loading the model.
    kind = first["payload"]["question"]["kind"]
    client = client or SelfHostedClient(provider, allow_model_runs=True)
    native_signature = lambda payload: robustness.model_input(client.counter, payload)  # noqa: E731
    design = dict(
        study=STUDY,
        observability="tokenizer_input",
        dataset=dataset,
        provider=provider,
        settings=digest(client.settings),
        source=identity,
        experiment_code=experiment_code(),
        sample=digest(trials),
        pilot=pilot,
        config=digest(identity_view(cfg)),
    )
    controls = None
    if not pilot:
        sources, checksum = _prior_export()
        prior, old_store, evidence = _admitted_a2_run(sources, dataset, provider, design["settings"])
        if (prior["design"]["source"] != identity or _wording_sample(prior["sample"]) != trials
                or prior["design"]["wording"] != digest(wording)):
            raise ValueError("Different frozen A2 bank, wording or sampled requests")
        controls = _a2_controls(old_store, prior, trials)
        design.update(evidence, a2_export_sha256=checksum, a0_pilots=_qualifying_pilots(cfg, provider, design, sources))
    folder = paths.results_dir(RESULT_KIND, dataset, provider, phase="A0" if pilot else "A2")
    folder.mkdir(parents=True, exist_ok=True)
    store = folder / (digest(design) + ".sqlite3")
    execution = dict(job_id=os.environ.get("SLURM_JOB_ID", ""), cluster=os.environ.get("SLURM_CLUSTER_NAME"),
                     partition=os.environ.get("SLURM_JOB_PARTITION"))
    with file_lock(store.with_suffix(".lock"), timeout=1), closing(sqlite3.connect(store)) as db, \
            ExitStack() as stack:
        archive = replay_evidence.Archive(stack, dataset, identity, client.settings)
        deviations, expected_swaps = [], {}
        batches = (replay_batches.recover(archive, path, identity, dataset, trials, client.settings)
                   if provider in replay_batches.PROVIDERS else {})
        db.execute("CREATE TABLE IF NOT EXISTS attempts (input_no INTEGER, variant TEXT, status TEXT, detail TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS results (input_no INTEGER, variant TEXT, data TEXT, "
                   "PRIMARY KEY(input_no,variant))")
        db.commit()
        numbers = sorted(trials)
        for start in range(0, len(numbers), 500):
            for record in iter_prepared_inputs(path, input_set_id=identity, input_numbers=numbers[start:start + 500]):
                n = record["input_no"]
                if record["payload_sha256"] != trials[n]["key"]:
                    raise ValueError("Sample fingerprint changed")
                original = json.loads(canonical_json(record["payload"]))
                if original["question"]["text"] != wording["original"]:
                    raise ValueError("Reference sentence differs from its reviewed original")
                if original["question"]["kind"] != kind:
                    raise ValueError("Question kind changed within the frozen bank")
                payloads = {"original": original, STUDY: swap(original)}
                expected_swaps[n] = digest(payloads[STUDY])
                native = {v: native_signature(p) for v, p in payloads.items()}
                if native[STUDY] == native["original"]:
                    raise ValueError("Meaning reversal did not reach the tokenizer")
                if controls is not None and native["original"] != controls[n][0]:
                    raise ValueError("Original differs from the selected A2 tokenizer input")
                batch = batches.get(n)
                if batch:
                    batch.bind(client)
                context_id = digest(batch.evidence) if batch else None
                noise = controls[n][1] if controls is not None else None
                deviations.append(_measure_pair(db, n, payloads, native, client, batch, context_id,
                                                archive, record, kind, noise, execution))
        if len(deviations) != len(trials):
            raise ValueError("Incomplete frozen sample")
        receipt = store.with_suffix(".json")
        if pilot:
            receipt = paths.manifests_dir("A0") / RESULT_KIND / dataset / provider / receipt.name
        comparison = _archive_summary(deviations, archive.fingerprint)
        body = dict(
            design=design,
            decision_settings=client.settings,
            question_kind=kind,
            extraction_comparison=comparison,
            batch_contexts={str(n): b.evidence for n, b in batches.items()},
            completed=True,
            sample=trials,
            store_sha256=file_sha256(store),
            run=run_identity("A2/meaning_swap"),
        )
        contexts = replay_batches.verify_receipt(body)
        jobs = set()
        body["summary"] = summarize(_verified_pairs(store, trials, client.settings, kind, contexts, controls,
                                                  jobs=jobs, swaps=expected_swaps))
        body["native_jobs"] = sorted(jobs)
        return write_json(receipt, body)


def _validate_scientific(path, body, old_sources, old_checksum, pilots, frozen):
    """Reconcile a raw receipt with the selected old source, native pilot and physical paired store."""
    design = body["design"]
    dataset, provider = design["dataset"], design["provider"]
    prior, old_store, evidence = _admitted_a2_run(old_sources, dataset, provider, design["settings"])
    sample = {int(n): t for n, t in body["sample"].items()}
    key = (provider, design["settings"])
    if key not in pilots:
        pilots[key] = _qualifying_pilots(config(), provider, design, old_sources)
    store = path.with_suffix(".sqlite3")
    archive = body["extraction_comparison"]
    if (sample != _wording_sample(prior["sample"]) or design["source"] != prior["design"]["source"]
            or any(design.get(k) != v for k, v in evidence.items()) or design.get("a2_export_sha256") != old_checksum
            or design.get("a0_pilots") != pilots[key] or file_sha256(store) != body["store_sha256"]
            or archive["checked"] != len(sample)
            or archive["extraction_settings"] != prior["extraction_comparison"]["extraction_settings"]):
        raise ValueError(f"{provider}/{dataset}: meaning-swap source, native store or qualification differs")
    contexts = replay_batches.verify_receipt(body)
    sample_identity = (dataset, design["source"], design["sample"], body["question_kind"])
    if sample_identity not in frozen:
        frozen[sample_identity] = _expected_swaps(dataset, design["source"], sample, body["question_kind"])
    jobs, deviations = set(), []
    effects = _verified_pairs(store, sample, body["decision_settings"], body["question_kind"], contexts,
                              _a2_controls(old_store, prior, sample), jobs=jobs, swaps=frozen[sample_identity],
                              deviations=deviations)
    if (summarize(effects) != body["summary"] or sorted(jobs) != body["native_jobs"]
            or archive != _archive_summary(deviations, archive["extraction_settings"])):
        raise ValueError(f"{provider}/{dataset}: summary or job IDs differ from native measurements")


def build_export():
    """Reconcile every registered full result with its native pairs, A0 pilots and selected original A2 source."""
    from decisionlift.core.registry import dataset as dataset_plugin
    from decisionlift.evaluations.common import study_export

    study_export.require_mindwell_cpu("A2 meaning reversal")
    if os.environ.get("SLURM_JOB_PARTITION") != "batch_graniterapids":
        raise ValueError("Verify the meaning-swap export on the native GPFS CPU route")
    roster, datasets = _scope()
    expected = {(p, d) for p in roster for d in datasets}
    found = {(b["design"]["provider"], b["design"]["dataset"]): (path, b) for path, b in _raw_receipts(roster, datasets)}
    if set(found) != expected:
        raise ValueError(f"Require every registered meaning-swap cell; missing {len(expected - found.keys())}"
                         f" of {len(expected)}")
    old_sources, old_checksum = _prior_export()
    cells, sources, pilots, frozen = [], [], {}, {}
    for (provider, dataset), (path, body) in sorted(found.items()):
        _validate_scientific(path, body, old_sources, old_checksum, pilots, frozen)
        cells.append(dict(provider=provider, dataset=dataset, question_kind=body["question_kind"], **body["summary"]))
        compact = {key: body[key] for key in ("design", "summary", "question_kind", "completed",
                                              "store_sha256", "extraction_comparison", "native_jobs", "run")}
        sources.append(dict(provider=provider, dataset=dataset, dataset_revision=dataset_plugin(dataset).meta.revision,
                            model_revision=body["decision_settings"]["version"], receipt_sha256=file_sha256(path),
                            store_sha256=body["store_sha256"], receipt_json=canonical_json(compact)))
    target = study_export.write_export(
        export_path(), {"cells": pd.DataFrame(cells), "sources": pd.DataFrame(sources)},
        schema="decisionlift.meaning_swap.v2", identity=_export_identity(), origin=study_export.job_origin(),
        extra=dict(a2_export_sha256=old_checksum, providers=len(roster), datasets=len(datasets)),
        run=run_identity("A2/meaning_swap"), commits=study_export.input_commits(b for _, b in found.values()))
    read_export(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dataset")
    mode.add_argument("--pilot-suite", action="store_true")
    mode.add_argument("--export", action="store_true")
    parser.add_argument("--provider")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.export:
        if args.provider or args.pilot:
            parser.error("--export verifies the complete cohort")
        print(build_export(), flush=True)
    elif not args.provider:
        parser.error("--provider is required for native measurements")
    elif args.pilot_suite:
        from decisionlift.features.extraction.self_hosted import SelfHostedClient

        shared = SelfHostedClient(args.provider, allow_model_runs=True)
        for name in config()["qualifying_datasets"]:
            print(run(name, args.provider, pilot=True, client=shared), flush=True)
    else:
        print(run(args.dataset, args.provider, pilot=args.pilot))

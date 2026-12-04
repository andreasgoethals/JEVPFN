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
import sqlite3
from contextlib import ExitStack, closing
from copy import deepcopy

import numpy as np

from decisionlift.core.provenance import run_identity, version_label
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import identity_view, load_yaml
from decisionlift.core.utils.locking import file_lock
from decisionlift.core.utils.serialization import canonical_json, digest, write_json
from decisionlift.evaluations.A import replay_batches, replay_evidence, robustness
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
        a, b = canonical_json(positive), canonical_json(other)
        if a == b or q["text"].count(a) != 1 or q["text"].count(b) != 1 or a in b or b in a:
            raise ValueError("Binary question must name each class exactly once and unambiguously")
        marker = "\x00"
        if marker in q["text"]:
            raise ValueError("Unexpected control character in the question")
        q["text"] = q["text"].replace(a, marker).replace(b, a).replace(marker, b)
        q["positive_class"], q["other_class"] = other, positive
    elif q["kind"] == "ordered_choice":
        levels = q["allowed_answers"]
        meanings = {level["score"]: level["meaning"] for level in levels}
        if sorted(meanings) != list(range(-4, 5)):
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


def effect(reference, swapped, kind):
    """Realigned distance (0 = follows the meaning) next to the unrealigned distance
    (what an answer that ignores the meaning would score: 0 = unchanged answer)."""
    p, raw = np.asarray(reference, float), np.asarray(swapped, float)
    q = np.asarray(realign(raw, kind))
    out = dict(
        tv_realigned=float(np.abs(q - p).sum() / 2),
        tv_unrealigned=float(np.abs(raw - p).sum() / 2),
        signed_realigned=(q - p).tolist(),
    )
    if kind == "ordered_choice":
        levels = np.arange(-4, 5)
        out.update(expected_level_reference=float(p @ levels),
                   expected_level_realigned=float(q @ levels))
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
    return dict(
        measured=len(effects),
        mean_tv_realigned=float(realigned.mean()),
        median_tv_realigned=float(np.median(realigned)),
        mean_tv_unrealigned=float(unrealigned.mean()),
        meaning_following=float(1 - realigned.sum() / total) if total > 0 else None,
    )


def completed_receipts(roster, datasets=None):
    """Read the current full scientific receipts once for scoring and cross-study analysis."""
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


def trials_for(path, dataset, limit):
    """The A2 wording sample (one uniform draw of 500 distinct requests per dataset)."""
    identity, wording, trials = robustness.sample(path, dataset, limit)
    chosen = {n: {"key": t["key"], "variants": ["original", STUDY]}
              for n, t in trials.items() if "paraphrase_1" in t["variants"]}
    return identity, wording, chosen


def experiment_code():
    """The meaning-reversal run-identity version (`A2/meaning_swap`), never a path or checksum."""
    return version_label("A2/meaning_swap")


def _qualifying_pilots(cfg, provider, design):
    passed = set()
    for dataset_id in cfg["qualifying_datasets"]:
        for file in paths.manifests_dir("A0").joinpath(RESULT_KIND, dataset_id, provider).glob("*.json"):
            receipt = json.loads(file.read_text(encoding="utf-8"))
            tested = receipt.get("design", {})
            if (receipt.get("completed") is True and tested.get("pilot") is True
                    and tested.get("dataset") == dataset_id
                    and all(tested.get(k) == design[k] for k in ("settings", "experiment_code",
                                                                  "config", "provider"))):
                passed.add(dataset_id)
    return passed


def _admitted_a2_run(dataset, provider, settings, source):
    """The full A2 run of this model on this dataset proves its admitted runtime and sample."""
    folder = paths.results_dir("robustness", dataset, provider, phase="A2")
    for file in folder.glob("*.json"):
        receipt = json.loads(file.read_text(encoding="utf-8"))
        tested = receipt.get("design", {})
        if (receipt.get("completed") is True and tested.get("pilot") is False
                and tested.get("settings") == settings and tested.get("source") == source):
            return file
    return None


def run(dataset, provider, *, pilot, client=None):
    from decisionlift.features.catalog import SELF_HOSTED
    from decisionlift.features.extraction.self_hosted import SelfHostedClient

    if provider not in SELF_HOSTED:
        raise ValueError("The meaning reversal covers the self-hosted cohort; hosted Jev needs its own budget")
    cfg = config()
    path = paths.dataset_question_path(dataset)
    limit = min(cfg["pilot_requests"], cfg["requests_per_dataset"]) if pilot else cfg["requests_per_dataset"]
    identity, wording, trials = trials_for(path, dataset, limit)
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
    admitted = None
    if not pilot:
        admitted = _admitted_a2_run(dataset, provider, design["settings"], identity)
        if admitted is None:
            raise ValueError("Require this model's completed A2 run on the same frozen sample and runtime")
        if _qualifying_pilots(cfg, provider, design) != set(cfg["qualifying_datasets"]):
            raise ValueError("Require matching meaning-reversal pilots on the registered datasets")
        design["a2_receipt"] = admitted.name
    folder = paths.results_dir(RESULT_KIND, dataset, provider, phase="A0" if pilot else "A2")
    folder.mkdir(parents=True, exist_ok=True)
    store = folder / (digest(design) + ".sqlite3")
    with file_lock(store.with_suffix(".lock"), timeout=1), closing(sqlite3.connect(store)) as db, \
            ExitStack() as stack:
        archive, deviations = None, []
        if not pilot or provider in replay_batches.PROVIDERS:
            archive = replay_evidence.Archive(stack, dataset, identity, client.settings)
        batches = (replay_batches.recover(archive, path, identity, dataset, trials, client.settings)
                   if provider in replay_batches.PROVIDERS else {})
        db.execute("CREATE TABLE IF NOT EXISTS attempts (input_no INTEGER, variant TEXT, status TEXT, detail TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS results (input_no INTEGER, variant TEXT, data TEXT, "
                   "PRIMARY KEY(input_no,variant))")
        db.commit()
        kind = None
        numbers = sorted(trials)
        for start in range(0, len(numbers), 500):
            for record in iter_prepared_inputs(path, input_set_id=identity, input_numbers=numbers[start:start + 500]):
                n = record["input_no"]
                if record["payload_sha256"] != trials[n]["key"]:
                    raise ValueError("Sample fingerprint changed")
                original = json.loads(canonical_json(record["payload"]))
                if original["question"]["text"] != wording["original"]:
                    raise ValueError("Reference sentence differs from its reviewed original")
                kind = original["question"]["kind"]
                if kind not in ELIGIBLE_KINDS:
                    raise ValueError("Dataset is not eligible for the meaning reversal")
                reference_input = native_signature(original)
                batch = batches.get(n)
                if batch:
                    batch.bind(client)
                context_id = digest(batch.evidence) if batch else None
                reference = None
                for variant in trials[n]["variants"]:
                    found = db.execute("SELECT data FROM results WHERE input_no=? AND variant=?",
                                       (n, variant)).fetchone()
                    if found:
                        result = json.loads(found[0])
                        if result.get("batch_context_sha256") != context_id:
                            raise ValueError("Saved result uses a different historical batch context")
                    else:
                        payload = original if variant == "original" else swap(original)
                        native = native_signature(payload)
                        if variant == STUDY and native == reference_input:
                            raise ValueError("Meaning reversal did not reach the tokenizer")
                        request = IntendedRequest(json.dumps(payload, ensure_ascii=False),
                                                  canonical_json(client.settings), "{}")
                        try:
                            response = (batch.evaluate(client, request, None) if batch
                                        else client.evaluate(request))
                            probs = robustness.readout(request, response, "original")
                        except Exception as exc:
                            with db:
                                db.execute("INSERT INTO attempts VALUES(?,?,?,?)",
                                           (n, variant, "failed", type(exc).__name__))
                            raise
                        result = dict(status="measured", native=native, probabilities=probs,
                                      response_sha256=digest(response),
                                      reported_model=response.get("model"),
                                      reported_version=response.get("version"),
                                      input_tokens=response.get("usage", {}).get("input_tokens"))
                        if variant == STUDY:
                            result["effect"] = effect(reference, probs, kind)
                        if batch:
                            result["batch_context_sha256"] = context_id
                        with db:
                            db.execute("INSERT INTO results VALUES(?,?,?)", (n, variant, canonical_json(result)))
                            db.execute("INSERT INTO attempts VALUES(?,?,?,?)", (n, variant, "measured", None))
                    if variant == "original":
                        reference = result["probabilities"]
                        if archive is not None:
                            # Recorded, not gated: the paired contrast uses the fresh original.
                            deviations.append(archive.compare(record, result))
        effects = [json.loads(raw)["effect"] for (raw,) in
                   db.execute("SELECT data FROM results WHERE variant=?", (STUDY,))]
        if len(effects) != len(trials):
            raise ValueError("Incomplete frozen sample")
        receipt = store.with_suffix(".json")
        if pilot:
            receipt = paths.manifests_dir("A0") / RESULT_KIND / dataset / provider / receipt.name
        comparison = None
        if archive is not None and deviations:
            comparison = dict(checked=len(deviations), exact=sum(d == 0 for d in deviations),
                              max_abs_difference=max(deviations))
        return write_json(receipt, dict(
            design=design,
            decision_settings=client.settings,
            question_kind=kind,
            extraction_comparison=comparison,
            batch_contexts={str(n): b.evidence for n, b in batches.items()},
            completed=True,
            sample=trials,
            summary=summarize(effects),
            run=run_identity("A2/meaning_swap"),
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dataset")
    mode.add_argument("--pilot-suite", action="store_true")
    parser.add_argument("--provider", required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.pilot_suite:
        from decisionlift.features.extraction.self_hosted import SelfHostedClient

        shared = SelfHostedClient(args.provider, allow_model_runs=True)
        for name in config()["qualifying_datasets"]:
            print(run(name, args.provider, pilot=True, client=shared), flush=True)
    else:
        print(run(args.dataset, args.provider, pilot=args.pilot))

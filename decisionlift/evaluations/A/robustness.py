"""A2. Fresh, paired one-factor interventions on the frozen question bank."""

import argparse
import csv
import json
import sqlite3
from contextlib import ExitStack, closing
from copy import deepcopy
from pathlib import Path

import numpy as np

from decisionlift.core.provenance import run_identity, version_label
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import identity_view, load_yaml
from decisionlift.core.utils.locking import file_lock
from decisionlift.core.utils.serialization import canonical_json, digest, file_sha256, write_json
from decisionlift.evaluations.A import field_presentation, replay_batches, replay_evidence
from decisionlift.evaluations.common.research_questions import random_probe_requests
from decisionlift.features.questions.provider import response_features
from decisionlift.features.questions.requests import IntendedRequest
from decisionlift.features.stores.inputs import _read_set, iter_prepared_inputs


def a2_studies() -> dict:
    """The A2 study registry (config/A/A2.yaml `studies`), in declared order."""
    return load_yaml("A2")["studies"]


def _variants(name, study):
    """Reviewed paraphrases are `paraphrase_<k>`; a transformation is its own variant."""
    if study.get("reviewed_alternatives"):
        return tuple(f"paraphrase_{k}" for k in range(1, study["reviewed_alternatives"] + 1))
    return (name,)


#: A2 factors (the variants of each factor in A2 stores and exports): every study that changes the presentation (reviewed alternatives or
#: a transformation); the replay study is the baseline, not a factor.
A2_FACTORS = {name: _variants(name, study) for name, study in a2_studies().items()
              if study.get("reviewed_alternatives") or study.get("transformation")}
A2_VARIANT_FACTOR = {variant: factor for factor, variants in A2_FACTORS.items() for variant in variants}


def catalogue():
    with paths.config_file("A2_question_versions.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))
    by = {r["dataset"]: r for r in rows}
    if len(by) != len(rows):
        raise ValueError("Duplicate reviewed question")
    return by


def sample(path, dataset, limit):
    cfg = load_yaml("A2")
    wording = catalogue()[dataset]
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        identity, recipe, _, entry = _read_set(db, None)
        question = entry["variants"][recipe["question_variant"]]["question"]
        if (
            question["text"] != wording["original"]
            or len(
                {wording[k] for k in ("original", "paraphrase_1", "paraphrase_2", "paraphrase_3")}
            )
            != 4
        ):
            raise ValueError("Reviewed sentences differ from the frozen bank or each other")
        all_ids, field = {}, []
        for n, key, text in db.execute(
            "SELECT input_no,payload_sha256,text_json FROM unique_inputs WHERE input_set_id=?",
            (identity,),
        ):
            all_ids[key] = n
            if len(json.loads(text)) >= 2:
                field.append(key)

    def draw(keys, stream):
        return (
            set(
                random_probe_requests(
                    keys, dataset_id=dataset, limit=limit, seed=cfg["seed"], study=stream
                )
            )
            if keys
            else set()
        )

    words, fields = draw(all_ids, "wording"), draw(field, "field_order")
    replay = draw(words | fields, "replay")
    trials = {}
    for key in sorted(words | fields):
        variants = ["original"]
        if key in replay:
            variants += ["repeat_1", "repeat_2"]
        if key in words:
            variants += ["paraphrase_1", "paraphrase_2", "paraphrase_3"]
            if question["kind"] == "choice":
                variants += ["option_order"]
        if key in fields:
            variants += ["field_order"]
        trials[all_ids[key]] = {"key": key, "variants": variants}
    return identity, wording, trials


def intervene(original, variant, wording):
    payload = deepcopy(original)
    q = payload["question"]
    if q["text"] != wording["original"]:
        raise ValueError("Reference sentence differs from its reviewed original")
    if variant.startswith("paraphrase_"):
        q["text"] = wording[variant]
    elif variant == "field_order":
        text = payload["state"]["text"]
        if len(text) < 2:
            raise ValueError("Field order requires two observed fields")
        payload["state"]["text"] = dict(reversed(list(text.items())))
    elif variant == "option_order":
        if q["kind"] != "choice":
            raise ValueError("Option order requires multiclass")
        q["allowed_answers"].reverse()
        if "answer_descriptions" in q:
            q["answer_descriptions"].reverse()
    elif variant not in {"original", "repeat_1", "repeat_2"}:
        raise ValueError("Unknown intervention")
    return payload


def arena_inputs(counter, payload):
    from decisionlift.features.questions.provider import semantic_question
    from decisionlift.features.questions.requests import require_nonempty_text

    require_nonempty_text(payload)
    from decisionlift.features.questions.provider import QUESTION_ID

    state, q = payload["state"], semantic_question(payload["question"])
    questions = {QUESTION_ID: q}
    if counter.provider == "knowline":
        _, prompts, _ = counter.engine._render(state, questions, False)
        return [counter.tokenizer.encode(prompts[QUESTION_ID][0], add_special_tokens=False)]
    st, ins, opts, _ = counter.model_type.encode(counter.renderer, state, questions)
    inputs = []
    orders = [opts]
    if counter.policy["orders"] == 2 and q["type"] == "choice" and q.get("permute") is not False:
        n = len(opts[0]) // 2
        orders.append([opts[0][n:] + opts[0][:n]])
    for order in orders:
        units = counter.model_type.units(counter.renderer, st, ins, order,
                                      counter.policy["reads"], counter.policy["reread_max"])
        inputs.extend(u[0] for u in units)
    return inputs



def model_input(counter, payload):
    if getattr(counter, "provider", None) in {"knowline", "sieve"}:
        return digest(arena_inputs(counter, payload))
    if hasattr(counter, "prepare"):
        return digest(counter.prepare(payload)["ids"])
    if getattr(counter, "provider", None) in {"cloudflare", "intern"}:
        from decisionlift.features.questions.provider import QUESTION_ID, semantic_question

        body = {
            "state": payload["state"],
            "questions": {QUESTION_ID: semantic_question(payload["question"])},
        }
        if counter.provider == "cloudflare":
            import sys

            encoded = counter.renderer["encode_record"](
                counter.tokenizer, body, max_length=sys.maxsize
            )
            return digest(list(encoded.input_ids))
        compiled = counter.renderer["compile_row"](counter.renderer["validate_request"](body))
        ids = counter.tokenizer.apply_chat_template(
            compiled.messages,
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=False,
            add_vision_id=True,
            return_dict=False,
        )
        return digest(list(ids))
    parts = counter.render_parts(payload)
    return digest(
        [
            counter.tokenizer(s, add_special_tokens=special, truncation=False)["input_ids"]
            for s, special in parts
        ]
    )


def readout(request, response, variant):
    values = response_features(request, response)
    if "p_positive" in values:
        return [1 - values["p_positive"], values["p_positive"]]
    probabilities = [v for k, v in sorted(values.items()) if k.startswith("p_")]
    if variant == "option_order":
        probabilities.reverse()
    return probabilities


def effect(reference, result, regression):
    p, q = map(np.asarray, (reference, result))
    diff = q - p
    both_unique = (p == p.max()).sum() == 1 and (q == q.max()).sum() == 1
    out = dict(
        tv=float(np.abs(diff).sum() / 2),
        signed=diff.tolist(),
        flip=bool(np.argmax(p) != np.argmax(q)) if both_unique else None,
    )
    if regression:
        levels = np.arange(-4, 5)
        out.update(
            mean_change=float(diff @ levels),
            variance_change=float(diff @ (levels**2) - (q @ levels) ** 2 + (p @ levels) ** 2),
        )
    return out


def run(dataset, provider, *, pilot, acceptance, client=None, archive_audit=False):
    from decisionlift.evaluations.A.hosted_robustness import HostedReplay
    from decisionlift.features.catalog import SELF_HOSTED
    from decisionlift.features.extraction.self_hosted import SelfHostedClient

    hosted = provider == "jev" and isinstance(client, HostedReplay)
    if archive_audit and (not pilot or acceptance is not None or provider != "strands" or not paths.on_vsc()):
        raise ValueError("A full archive audit requires a native Strands diagnostic")
    if provider not in SELF_HOSTED and not hosted:
        raise ValueError("Use a separately budgeted hosted protocol for Jev")
    cfg = load_yaml("A2")
    limit = cfg["requests_per_dataset"]
    if pilot and not archive_audit:
        limit = min(3, limit)
    path = paths.dataset_question_path(dataset)
    identity, wording, trials = sample(path, dataset, limit)
    a0_review = False
    if not pilot and acceptance:
        from decisionlift.core.utils.structure import recorded_output_path

        acceptance = recorded_output_path(acceptance)
        a0_review = not hosted and json.loads(acceptance.read_text(encoding="utf-8")).get("stage") == "A0"
    if not pilot and not a0_review:
        from decisionlift.evaluations.common.qualification import benchmark_evidence

        benchmark_evidence(acceptance, {"phase": "B1", "dataset_id": dataset,
                                        "model": "linear", "feature_set": "non_text_plus_joint",
                                        "provider": provider})
    client = client or SelfHostedClient(provider, allow_model_runs=True)
    native_signature = (
        client.input_signature if hosted else lambda payload: model_input(client.counter, payload)
    )
    design = dict(
        observability="outbound_request_body" if hosted else "tokenizer_input",
        dataset=dataset,
        provider=provider,
        settings=digest(client.settings),
        source=identity,
        experiment_code=version_label("A2"),
        parity_tolerance=load_yaml("0/gpu_contracts")["batch_probability_tolerance"],
        wording=digest(wording),
        sample=digest(trials),
        pilot=pilot,
        config=digest(identity_view(cfg)),
    )
    if archive_audit:
        # Capture the registered paired measurements while investigating drift. The
        # primary exporter and the A0 review only consume their own stores and receipts.
        design["purpose"] = "strands_full_sample_archive_audit"
    if a0_review:
        from decisionlift.evaluations.common.qualification import decision_selector

        extraction_id = decision_selector(load_yaml("B1"), provider, dataset)["settings_sha256"]
        replay_evidence.approved_pilots(acceptance, provider, design, replay_evidence.qualifying_inputs(provider),
                                       extraction_id)
        design.update(extraction_settings=extraction_id, a0_review_sha256=file_sha256(acceptance))
    elif not pilot:
        from decisionlift.evaluations.common.qualification import decision_selector

        selector = decision_selector(load_yaml("B1"), provider, dataset)
        if selector["settings_sha256"] != design["settings"]:
            raise ValueError("Robustness settings differ from the frozen RQ2 extractor")
        passed = set()
        for dataset_id in cfg["qualifying_datasets"]:
            historical = (None if hosted else
                          decision_selector(load_yaml("B1"), provider, dataset_id)["settings_sha256"])
            with closing(
                sqlite3.connect(
                    paths.dataset_question_path(dataset_id).resolve().as_uri() + "?mode=ro",
                    uri=True,
                )
            ) as bank:
                frozen_id, _, _, _ = _read_set(bank, None)
            for file in paths.manifests_dir("A0").joinpath(
                "robustness", dataset_id, provider
            ).glob("*.json"):
                receipt = json.loads(file.read_text(encoding="utf-8"))
                tested = receipt.get("design", {})
                if (
                    tested.get("pilot") is True
                    and tested.get("dataset") == dataset_id
                    and receipt.get("completed") is True
                    and tested.get("source") == frozen_id
                    and tested.get("wording") == digest(catalogue()[dataset_id])
                    and all(
                        tested.get(k) == design[k]
                        for k in ("settings", "experiment_code", "config", "provider")
                    )
                    and (hosted or replay_evidence.native_pilot_matches(
                        receipt, historical, design["parity_tolerance"]))
                ):
                    passed.add(dataset_id)
        if passed != set(cfg["qualifying_datasets"]):
            raise ValueError(
                "Require matching real robustness pilots across the registered datasets"
            )
    if hosted:
        client.start(design)
    result_kind = "robustness_archive_audit" if archive_audit else "robustness"
    folder = paths.results_dir(result_kind, dataset, provider, phase="A0" if pilot else "A2")
    folder.mkdir(parents=True, exist_ok=True)
    store = folder / (digest(design) + ".sqlite3")
    with file_lock(store.with_suffix(".lock"), timeout=1), closing(sqlite3.connect(store)) as db, ExitStack() as stack:
        archive = None
        deviations = []
        if not hosted and (not pilot or archive_audit or provider in replay_batches.PROVIDERS
                           or (pilot and isinstance(client, SelfHostedClient) and paths.on_vsc())):
            archive = replay_evidence.Archive(stack, dataset, identity, client.settings)
        batches = (replay_batches.recover(archive, path, identity, dataset, trials, client.settings)
                   if provider in replay_batches.PROVIDERS else {})
        db.execute(
            "CREATE TABLE IF NOT EXISTS attempts (input_no INTEGER, variant TEXT, status TEXT, detail TEXT)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS results (input_no INTEGER, variant TEXT, data TEXT, PRIMARY KEY(input_no,variant))"
        )
        db.commit()
        numbers = sorted(trials)
        counts = {}
        for start in range(0, len(numbers), 500):
            records = iter_prepared_inputs(
                path, input_set_id=identity, input_numbers=numbers[start : start + 500]
            )
            for record in records:
                n = record["input_no"]
                if record["payload_sha256"] != trials[n]["key"]:
                    raise ValueError("Sample fingerprint changed")
                original = json.loads(canonical_json(record["payload"]))
                reference_input = native_signature(original)
                reference = None
                batch = batches.get(n)
                if batch:
                    batch.bind(client)
                context_id = digest(batch.evidence) if batch else None
                for variant in trials[n]["variants"]:
                    found = db.execute(
                        "SELECT data FROM results WHERE input_no=? AND variant=?", (n, variant)
                    ).fetchone()
                    if found:
                        result = json.loads(found[0])
                        if result.get("batch_context_sha256") != context_id:
                            raise ValueError("Saved replay uses a different historical batch context")
                    else:
                        payload = intervene(original, variant, wording)
                        presentation = None
                        if (variant == "field_order" and not hosted
                                and getattr(client.counter, "provider", None) in field_presentation.PROVIDERS):
                            if field_presentation.prepare(client, original).signature != reference_input:
                                raise ValueError("Ordered-state renderer changes the original native input")
                            presentation = field_presentation.prepare(client, payload)
                        native = presentation.signature if presentation else native_signature(payload)
                        if variant == "field_order" and native == reference_input:
                            result = dict(status="canonicalized_by_runtime", native=native)
                        else:
                            if (
                                variant
                                in {"option_order", "paraphrase_1", "paraphrase_2", "paraphrase_3"}
                                and native == reference_input
                            ):
                                raise ValueError(
                                    "Intended intervention did not reach the tokenizer"
                                )
                            # Preserve insertion order for the field intervention. No production response cache.
                            request = IntendedRequest(
                                json.dumps(payload, ensure_ascii=False),
                                canonical_json(client.settings),
                                "{}",
                            )
                            try:
                                if batch:
                                    response = batch.evaluate(client, request, presentation)
                                elif presentation:
                                    response = presentation.evaluate(client)
                                elif hosted:
                                    response = client.evaluate_trial(request, variant)
                                else:
                                    response = client.evaluate(request)
                                probs = readout(request, response, variant)
                            except Exception as exc:
                                with db:
                                    db.execute(
                                        "INSERT INTO attempts VALUES(?,?,?,?)",
                                        (n, variant, "failed", type(exc).__name__),
                                    )
                                raise
                            result = dict(
                                status="measured",
                                native=native,
                                probabilities=probs,
                                response_sha256=digest(response),
                                reported_model=response.get("model"),
                                reported_version=response.get("version"),
                                input_tokens=response.get("usage", {}).get("input_tokens"),
                            )
                            if variant != "original":
                                result["effect"] = effect(
                                    reference,
                                    probs,
                                    payload["question"]["kind"] == "ordered_choice",
                                )
                        if batch:
                            result["batch_context_sha256"] = context_id
                        with db:
                            db.execute(
                                "INSERT INTO results VALUES(?,?,?)",
                                (n, variant, canonical_json(result)),
                            )
                            db.execute(
                                "INSERT INTO attempts VALUES(?,?,?,?)",
                                (n, variant, result["status"], None),
                            )
                    if variant == "original":
                        reference = result["probabilities"]
                        if archive is not None:
                            deviation = archive.compare(record, result)
                            deviations.append(deviation)
                            if not pilot and deviation > design["parity_tolerance"]:
                                raise ValueError("Original replay exceeds the registered extraction parity tolerance")
                    label = (variant, result["status"])
                    counts[label] = counts.get(label, 0) + 1
        if sum(counts.values()) != sum(len(v["variants"]) for v in trials.values()):
            raise ValueError("Incomplete frozen sample")
        # Keep raw text out of analysis outputs. Native-equivalent interventions
        # have separate coverage and never enter effect averages as observed zeroes.
        measures, paired = {}, {}
        for number, var, raw in db.execute("SELECT input_no,variant,data FROM results"):
            e = json.loads(raw).get("effect")
            if e:
                measures.setdefault(var, []).append(e)
                paired.setdefault(number, {})[var] = e["tv"]
        summary = {}
        for var, items in measures.items():
            flips = [x["flip"] for x in items if x["flip"] is not None]
            summary[var] = dict(
                measured=len(items),
                mean_tv=float(np.mean([x["tv"] for x in items])),
                median_tv=float(np.median([x["tv"] for x in items])),
                unique_argmax_pairs=len(flips),
                flip_rate=float(np.mean(flips)) if flips else None,
                mean_absolute_shift=np.mean(np.abs([x["signed"] for x in items]), axis=0).tolist(),
                mean_signed=np.mean([x["signed"] for x in items], axis=0).tolist(),
            )
            for key in ("mean_change", "variance_change"):
                if key in items[0]:
                    summary[var][key] = float(np.mean([x[key] for x in items]))
        contrasts = {}
        for variant in sorted(measures.keys() - {"repeat_1", "repeat_2"}):
            differences = [item[variant] - (item["repeat_1"] + item["repeat_2"]) / 2
                           for item in paired.values() if {variant, "repeat_1", "repeat_2"} <= item.keys()]
            contrasts[variant] = dict(matched_requests=len(differences),
                                      excess_tv=float(np.mean(differences)) if differences else None)
        receipt = store.with_suffix(".json")
        if pilot:
            receipt = paths.manifests_dir("A0") / result_kind / dataset / provider / receipt.name
        comparison = None
        if archive:
            comparison = dict(extraction_settings=archive.fingerprint, changed_settings=archive.changes,
                              checked=len(deviations), exact=sum(d == 0 for d in deviations),
                              max_abs_difference=max(deviations),
                              passed=len(deviations) == len(trials) and max(deviations) <= design["parity_tolerance"])
        if archive_audit:
            if comparison is None or comparison["checked"] != len(trials):
                raise ValueError("Every sampled original must be compared with the extraction archive")
            comparison["above_tolerance"] = sum(d > design["parity_tolerance"] for d in deviations)
        return write_json(
            receipt,
            dict(
                design=design,
                decision_settings=client.settings,
                extraction_comparison=comparison,
                batch_contexts={str(n): b.evidence for n, b in batches.items()},
                a0_review=str(acceptance) if a0_review else None,
                completed=True,
                sample=trials,
                counts=[dict(variant=v, status=s, count=n) for (v, s), n in counts.items()],
                effects=summary,
                replay_contrasts=contrasts,
                run=run_identity("A2"),
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dataset")
    mode.add_argument("--pilot-suite", action="store_true")
    parser.add_argument("--provider", required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--archive-audit", action="store_true",
                        help="Measure the full frozen Strands sample in the separate A0 diagnostics store")
    parser.add_argument("--acceptance", type=Path)
    args = parser.parse_args()
    if args.archive_audit and (not args.dataset or args.pilot_suite or args.acceptance):
        parser.error("--archive-audit requires a dataset and writes diagnostic evidence only")
    if args.pilot_suite:
        from decisionlift.features.extraction.self_hosted import SelfHostedClient

        client = SelfHostedClient(args.provider, allow_model_runs=True)
        for dataset in load_yaml("A2")["qualifying_datasets"]:
            print(
                run(dataset, args.provider, pilot=True, acceptance=None, client=client), flush=True
            )
    else:
        print(run(args.dataset, args.provider, pilot=args.pilot or args.archive_audit,
                  acceptance=args.acceptance, archive_audit=args.archive_audit))

"""Reconstruct the native extraction batch around each A2 intervention."""

import json
import re
import sqlite3
from contextlib import closing
from copy import copy
from dataclasses import dataclass
from functools import partial

from decisionlift.core import registry
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.serialization import canonical_json, digest
from decisionlift.features.questions.requests import IntendedRequest
from decisionlift.features.stores.inputs import iter_prepared_inputs, prepared_request

#: Decision models with a verified multi-input batch adapter (declared by each plug-in).
PROVIDERS = {n for n, m in registry.decision_models().items() if m.resources.max_batch > 1}
_JOURNAL_SUFFIX = r"(?:__vsc_[0-9a-f]{12})?\.sqlite3"
# Both the publisher release and the extraction configuration pinned this value at launch.
GLIDE_TOKEN_BUDGET = 16384


def timing_journals(provider):
    for phase in ("0", "feature_creation"):
        folder = paths.large_outputs_dir() / paths.result_relative(phase) / "timings"
        yield from sorted(folder.glob(f"{provider}_*.sqlite3"))


def memberships(journals, dataset, settings, target_keys):
    """Only successful fits establish membership. Cache hits and failed batches are excluded."""
    provider = settings["provider"]
    fingerprint = digest(settings)
    maximum = settings["request_configuration"]["batch_size"]
    found = {}
    for path in journals:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            metadata = db.execute("SELECT value FROM metadata WHERE key='run'").fetchone()
            meta = json.loads(metadata[0]) if metadata else {}
            run = meta.get("run_id", "")
            if (meta.get("schema") != "jevpfn.timing.v1" or meta.get("name") != provider
                    or not re.fullmatch(r"[0-9a-f]{32}", run)
                    or not re.fullmatch(re.escape(f"{provider}_{run}") + _JOURNAL_SUFFIX, path.name)):
                raise ValueError(f"Inconsistent historical timing journal {path.name}")
            if meta["context"].get("settings_sha256") != fingerprint:
                continue
            rows = db.execute(
                "SELECT id,items,item_keys_json FROM measurements WHERE dataset_id=? "
                "AND stage='decision_inference' AND error_type IS NULL AND seconds IS NOT NULL ORDER BY id",
                (dataset,),
            )
            for measurement, size, encoded in rows:
                keys = json.loads(encoded)
                selected = target_keys.intersection(keys)
                if not selected:
                    continue
                if (not isinstance(keys, list) or size != len(keys) or not 1 <= size <= maximum
                        or len(set(keys)) != size or any(not re.fullmatch(r"[0-9a-f]{64}", k) for k in keys)):
                    raise ValueError("Malformed historical batch membership")
                for key in selected:
                    if key in found:
                        if found[key]["ordered_request_keys"] != keys:
                            raise ValueError("Conflicting successful historical batch memberships")
                        continue
                    found[key] = dict(ordered_request_keys=keys, target_position=keys.index(key), target_request_key=key,
                                      timing_journal=path.name, measurement_id=measurement)
    return found


@dataclass
class Batch:
    evidence: dict
    requests: tuple[IntendedRequest, ...]
    reconciliation: tuple | None = None

    def bind(self, client):
        """Record GLiDE's internal length-sort and token-budget packing behind the API batch."""
        if client.provider == "glide":
            counts = [client.counter(json.loads(r.payload_json)) for r in self.requests]
            budget = client.model.model.token_budget
            groups = _glide_groups(counts, budget)
            self.evidence.update(native_token_budget=budget, original_token_counts=counts, native_microbatches=groups)
        if self.reconciliation is not None:
            from decisionlift.evaluations.A.robustness import model_input, readout

            self.evidence.pop("verified_members", None)
            self.evidence.pop("replay_settings_sha256", None)
            archive, records = self.reconciliation
            proof = []
            # Exercise the unmodified publisher on the ORIGINAL group before changing its writer's
            # inputs. An interrupted journal cannot qualify itself, even for a plausible neighbour.
            responses = client.evaluate_many(list(self.requests))
            for request, record, response in zip(self.requests, records, responses, strict=True):
                trial = dict(native=model_input(client.counter, record["payload"]),
                             input_tokens=response["usage"]["input_tokens"],
                             probabilities=readout(request, response, "original"))
                if archive.compare(record, trial) != 0:
                    raise ValueError("Recovered batch did not exactly reproduce every archived member")
                proof.append(dict(input_no=record["input_no"], payload_sha256=record["payload_sha256"],
                                  native_sha256=trial["native"], input_tokens=trial["input_tokens"],
                                  probabilities_sha256=digest(trial["probabilities"])))
            self.evidence["verified_members"] = proof
            self.evidence["replay_settings_sha256"] = digest(client.settings)

    def evaluate(self, client, request, presentation):
        if "historical_record" in self.evidence and "verified_members" not in self.evidence:
            raise ValueError("Recovered batch requires fresh verification of every original member")
        position = self.evidence["target_position"]
        requests = list(self.requests)
        requests[position] = request
        if presentation is not None:
            from decisionlift.evaluations.A.field_presentation import evaluate_in_batch

            return evaluate_in_batch(client, requests, position, presentation)
        if client.provider == "glide" and len(requests) > 1:
            # Keep the sealed publisher's preparation, network and answer decoder. Limit the
            # per-call override to its length sorting and packing, which a paraphrase can change.
            groups = self.evidence["native_microbatches"]
            counts = list(self.evidence["original_token_counts"])
            counts[position] = client.counter(json.loads(request.payload_json))
            view = copy(client)
            view.model = copy(client.model)
            engine = view.model.model = copy(client.model.model)
            engine._logits = partial(_glide_text_logits, engine, view.model.publisher.left_pad, groups, counts)
            return view.evaluate_many(requests)[position]
        return client.evaluate_many(requests)[position]


def _glide_groups(counts, budget):
    if budget != GLIDE_TOKEN_BUDGET or any(type(v) is not int or v < 1 for v in counts):
        raise ValueError("GLiDE original tokens or native budget differ from the production contract")
    groups = []
    for i in sorted(range(len(counts)), key=counts.__getitem__):
        if not groups or (len(groups[-1]) + 1) * counts[i] > budget:
            groups.append([])
        groups[-1].append(i)
    return groups


def _glide_text_logits(engine, left_pad, groups, counts, seqs, vis):
    """Publisher's pinned text-only forward, in the historical physical row order."""
    if any(vis) or [len(ids) for ids in seqs] != counts:
        raise ValueError("GLiDE prepared batch differs from its witnessed text-only inputs")
    result = [None] * len(seqs)
    for batch in groups:
        if len(batch) > 1 and len(batch) * max(counts[i] for i in batch) > engine.token_budget:
            raise ValueError("GLiDE intervention cannot retain its original batch within the native token budget")
        tokens, mask = left_pad([seqs[i] for i in batch], engine.pad_id, engine.device)
        logits = engine.network(tokens, mask).float().cpu().tolist()
        for i, row in zip(batch, logits, strict=True):
            result[i] = row
    return result


def _recover_missing(archive, bank_path, bank_id, dataset, provider, missing):
    spec = load_yaml("A2").get("native_batch_recovery", {}).get(provider, {}).get(dataset, {})
    members = spec.get("members", [])
    keys = [member[1] for member in members]
    if (not missing.issubset(keys) or spec.get("bank") != bank_id
            or spec.get("settings") != digest(archive.settings)):
        raise ValueError(f"No successful historical batch for {len(missing)} sampled requests on {dataset}")
    for phase, name, seal in spec["receipts"]:
        path = paths.manifests_dir(phase) / name
        if digest(json.loads(path.read_text(encoding="utf-8"))) != seal:
            raise ValueError("Reviewed historical producer receipt changed")
    records = list(iter_prepared_inputs(bank_path, input_set_id=bank_id,
                                        input_numbers=[member[0] for member in members]))
    indexed = {record["input_no"]: record for record in records}
    ordered = []
    from decisionlift.evaluations.A.robustness import readout

    for n, key, sha, vector, tokens in members:
        record = indexed[n]
        req = prepared_request(record, settings=archive.settings, provenance={})
        row = archive.db.execute("SELECT response_json FROM responses WHERE request_key=? AND kind='verified_response'",
                                 (key,)).fetchone()
        if req.cache_key != key or row is None or digest(json.loads(row[0])) != sha:
            raise ValueError("Recovered request or response differs from its actual frozen extraction")
        response = json.loads(row[0])
        if digest(readout(req, response, "original")) != vector or response["usage"]["input_tokens"] != tokens:
            raise ValueError("Recovered token count or probability vector differs from the frozen extraction")
        ordered.append(record)
    evidence = {key: dict(ordered_request_keys=keys, target_position=keys.index(key),
                          target_request_key=key, historical_record=digest(spec), producer_job=spec["job"])
                for key in missing}
    return evidence, (archive, ordered)


def recover(archive, bank_path, bank_id, dataset, trials, current):
    """Bind all sampled targets and companions to one frozen bank and the selected extraction."""
    numbers = sorted(trials)
    targets = {}
    for start in range(0, len(numbers), 500):
        for record in iter_prepared_inputs(bank_path, input_set_id=bank_id, input_numbers=numbers[start:start + 500]):
            number = record["input_no"]
            if record["payload_sha256"] != trials[number]["key"]:
                raise ValueError("Historical batch target differs from the selected frozen request")
            request = prepared_request(record, settings=archive.settings, provenance={})
            targets[number] = request.cache_key
    if targets.keys() != trials.keys() or len(set(targets.values())) != len(targets):
        raise ValueError("Incomplete or duplicated target in historical batch replay")
    batches = memberships(timing_journals(current["provider"]), dataset, archive.settings, set(targets.values()))
    reconciliation = None
    missing = set(targets.values()) - batches.keys()
    if missing:
        extra, reconciliation = _recover_missing(archive, bank_path, bank_id, dataset, current["provider"], missing)
        companions = {k for group in extra.values() for k in group["ordered_request_keys"]} - set(targets.values())
        observed = {**batches, **memberships(timing_journals(current["provider"]), dataset, archive.settings,
                                             companions)} if companions else batches
        for group in extra.values():
            if any(k in observed and observed[k]["ordered_request_keys"] != group["ordered_request_keys"]
                   for k in group["ordered_request_keys"]):
                raise ValueError("Recovered group conflicts with a journaled member")
        batches.update(extra)
    current_json = canonical_json(current)
    requests = {}
    with closing(sqlite3.connect(bank_path.resolve().as_uri() + "?mode=ro", uri=True)) as bank:
        for key in {key for group in batches.values() for key in group["ordered_request_keys"]}:
            row = archive.db.execute(
                "SELECT payload_json,settings_json FROM responses WHERE request_key=? AND kind='verified_response'",
                (key,),
            ).fetchone()
            if row is None or json.loads(row[1]) != archive.settings:
                raise ValueError("Missing historical batch member with the selected extraction settings")
            old = IntendedRequest(row[0], row[1], "{}")
            payload = json.loads(old.payload_json)
            if old.cache_key != key or old.payload_json != canonical_json(payload):
                raise ValueError("Historical batch member has inconsistent payload bytes or identity")
            in_bank = bank.execute("SELECT input_no FROM unique_inputs WHERE input_set_id=? AND payload_sha256=?",
                                   (bank_id, digest(payload))).fetchone()
            if in_bank is None:
                raise ValueError("Historical batch member is absent from the frozen question bank")
            requests[key] = IntendedRequest(old.payload_json, current_json, "{}")
    return {n: Batch({**batches[k], "target_payload_sha256": trials[n]["key"]},
                     tuple(requests[m] for m in batches[k]["ordered_request_keys"]), reconciliation if k in missing else None)
            for n, k in targets.items()}


def verify_receipt(receipt):
    """Validate one complete, text-free context per sampled call before approving or exporting it."""
    provider = receipt["design"].get("provider")
    if provider not in PROVIDERS:
        return {}
    sample = {int(k): v for k, v in receipt["sample"].items()}
    contexts = {int(k): v for k, v in receipt.get("batch_contexts", {}).items()}
    maximum = receipt["decision_settings"]["request_configuration"]["batch_size"]
    if not contexts or contexts.keys() != sample.keys():
        raise ValueError("Incomplete historical batch contexts for the replay sample")
    for n, item in contexts.items():
        keys, i = item["ordered_request_keys"], item["target_position"]
        if (not isinstance(keys, list) or not 1 <= len(keys) <= maximum or len(set(keys)) != len(keys)
                or any(not re.fullmatch(r"[0-9a-f]{64}", k) for k in keys)
                or type(i) is not int or not 0 <= i < len(keys) or keys[i] != item["target_request_key"]
                or item["target_payload_sha256"] != sample[n]["key"]):
            raise ValueError("Inconsistent historical batch evidence for replay target")
        if "historical_record" in item:
            design = receipt["design"]
            spec = load_yaml("A2").get("native_batch_recovery", {}).get(provider, {}).get(design["dataset"])
            proof = item.get("verified_members", [])
            if (not spec or item["historical_record"] != digest(spec) or item.get("producer_job") != spec["job"]
                    or design.get("source") != spec["bank"]
                    or (receipt.get("extraction_comparison") or {}).get("extraction_settings") != spec["settings"]
                    or item.get("replay_settings_sha256") != digest(receipt["decision_settings"])
                    or [m[1] for m in spec["members"]] != keys
                    or [x.get("input_no") for x in proof] != [m[0] for m in spec["members"]]
                    or [x.get("probabilities_sha256") for x in proof] != [m[3] for m in spec["members"]]
                    or [x.get("input_tokens") for x in proof] != [m[4] for m in spec["members"]]
                    or proof[i]["input_no"] != n or proof[i].get("payload_sha256") != sample[n]["key"]
                    or any(type(x.get("input_tokens")) is not int or x["input_tokens"] < 1 or any(
                        not re.fullmatch(r"[0-9a-f]{64}", str(x.get(field))) for field in
                        ("native_sha256", "probabilities_sha256", "payload_sha256")) for x in proof)):
                raise ValueError("Incomplete or inconsistent historical batch recovery proof")
        elif (not re.fullmatch(re.escape(provider) + r"_[0-9a-f]{32}" + _JOURNAL_SUFFIX,
                               item.get("timing_journal", "")) or type(item.get("measurement_id")) is not int
              or item["measurement_id"] < 1):
            raise ValueError("Inconsistent historical batch journal evidence for replay target")
        if provider == "glide":
            groups = item.get("native_microbatches", [])
            counts, budget = item.get("original_token_counts", []), item.get("native_token_budget", 0)
            if len(counts) != len(keys) or groups != _glide_groups(counts, budget):
                raise ValueError("Inconsistent historical GLiDE microbatch evidence")
    return {n: digest(ctx) for n, ctx in contexts.items()}

"""Explicit local Jev pilot/full driver over frozen, deduplicated inputs.

Preview: python -m decisionlift.features.extraction.extraction
Execution additionally requires reviewed account/context/budget configuration and --execute.
"""

import argparse
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from uuid import uuid4

from decisionlift.core.utils import paths
from decisionlift.core.utils.acceptance import reviewed_acceptance
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.locking import file_lock
from decisionlift.core.utils.serialization import canonical_json, digest, write_json
from decisionlift.features.extraction.extraction import (
    DatasetExtractor,
    RateGate,
    TypeSafeTransport,
    campaign_limits,
)
from decisionlift.features.extraction.token_audit import selected_inputs
from decisionlift.features.questions.provider import MAPPING_VERSION, api_preview
from decisionlift.features.questions.templates import TEMPLATE_VERSION
from decisionlift.features.stores.cache import ResponseCache
from decisionlift.features.stores.inputs import _read_set, iter_prepared_inputs, prepared_request


class ReviewedContextEnvelope:
    """An explicitly verified request-size envelope, never a pretend exact tokenizer.

    Legacy reviewed_byte_envelope needs evidence for a byte/token upper envelope.
    provider_enforced uses the documented HTTP body ceiling and server context rejection.
    It makes no claim to count tokens locally; HTTP 400 stops without truncation or retry.
    """

    def __init__(self, cfg):
        self.contract = cfg["live_extraction"].get("context_envelope", {})
        c = self.contract
        if (
            c.get("verified") is not True
            or c.get("model") != cfg["jev"]["model"]
            or not c.get("evidence")
        ):
            raise ValueError("A reviewed model-specific context envelope and evidence are required")
        if type(c.get("max_request_utf8_bytes")) is not int or c["max_request_utf8_bytes"] < 1:
            raise ValueError("Set a verified positive complete-request byte ceiling")
        if (
            c.get("max_billed_input_tokens")
            != cfg["live_extraction"]["max_billed_input_tokens_per_attempt"]
        ):
            raise ValueError("Context and spending bounds disagree")
        mode = c.get("mode", "reviewed_byte_envelope")
        if mode not in {"reviewed_byte_envelope", "provider_enforced"}:
            raise ValueError("Unknown context policy")
        if mode == "provider_enforced" and (
            c["model"] not in {"jev-1.13.0", "jev-1.14.0"}
            or c["max_request_utf8_bytes"] != 32 * 1024 * 1024
            or c["max_billed_input_tokens"] != 64000
            or c.get("per_question_context_tokens") != 32000
        ):
            raise ValueError("Provider-enforced policy differs from the pinned documented limits")

    def __call__(self, request):
        wire = api_preview(request)
        if wire["model"] != self.contract["model"]:
            raise ValueError("Context envelope belongs to a different model")
        if len(canonical_json(wire).encode("utf-8")) > self.contract["max_request_utf8_bytes"]:
            raise ValueError("Request exceeds the reviewed body-size ceiling; no truncation")


def rate_gate(review, limits):
    """Separate the hard monetary reservation from optional server TPS enforcement.

    The faster mode caps client request rate and shares 429 backoff. It cannot
    promise to avoid every TPS rejection without an exact Jev tokenizer.
    """
    mode = review.get("token_rate_policy", "reserved_upper_bound")
    if mode not in {"reserved_upper_bound", "provider_enforced"}:
        raise ValueError("Unknown token rate policy")
    if mode == "provider_enforced":
        if review.get("account_limits_verified") is not True:
            raise ValueError("Provider-enforced pacing needs verified account limits")
        for requested, verified in (("requests_per_second", "verified_account_requests_per_second"),
                                    ("input_tokens_per_second", "verified_account_input_tokens_per_second")):
            bound = review.get(verified)
            if not isinstance(bound, (int, float)) or not 0 < review[requested] <= bound:
                raise ValueError("Requested pace exceeds the verified account limit")
        return RateGate(limits, provider_enforced_tokens=True)
    return RateGate(limits)


def pilot_input_numbers(path, input_set_id):
    """First/middle/last rows and the longest stored text group; no label access."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        _, recipe, _, _ = _read_set(db, input_set_id)
        positions = (0, recipe["row_count"] // 2, recipe["row_count"] - 1)
        numbers = {
            r[0]
            for r in db.execute(
                "SELECT input_no FROM row_map WHERE input_set_id=? AND row_position IN (?,?,?) AND input_no IS NOT NULL",
                (input_set_id, *positions),
            )
        }
        longest = db.execute(
            "SELECT input_no FROM unique_inputs WHERE input_set_id=? ORDER BY length(text_json) DESC,input_no LIMIT 1",
            (input_set_id,),
        ).fetchone()
        if longest:
            numbers.add(longest[0])
    return numbers


def run(cfg, *, execute=False, full=False, dataset_ids=None, transport_factory=TypeSafeTransport,
        prefix_policy=None):
    if not execute or not cfg["live_extraction"].get("enabled"):
        raise RuntimeError("Jev execution requires explicit opt-in and enabled live configuration")
    if paths.on_vsc():
        raise RuntimeError("The selected Jev workflow runs locally")
    from decisionlift.core.platform import check_if_present

    check_if_present()
    review = cfg["live_extraction"]
    if prefix_policy is not None:
        if full or review.get("workers") != 1 or review.get("full_feature_creation_enabled"):
            raise ValueError("Prefix validation requires one worker and full extraction disabled")
        if prefix_policy != load_yaml("0/jev_prefix_pilot"):
            raise ValueError("Prefix policy differs from the reviewed bounded configuration")
        if review["requests_per_second"] > review["verified_account_requests_per_second"]:
            raise ValueError("Pilot rate exceeds the verified account limit")
    if full and (
        review.get("full_feature_creation_enabled") is not True
        or review.get("pilot_accepted") is not True
    ):
        raise ValueError("Full Jev extraction requires accepted pilot evidence and its own switch")
    validator = ReviewedContextEnvelope(cfg)
    limits = campaign_limits(cfg)
    gate = rate_gate(review, next(iter(limits.values())))
    items = selected_inputs()
    if dataset_ids:
        if set(dataset_ids) - {i["dataset_id"] for i in items}:
            raise ValueError("Unselected dataset")
        items = [i for i in items if i["dataset_id"] in dataset_ids]
    if set(i["dataset_id"] for i in items) - limits.keys():
        raise ValueError("Every selected dataset needs an approved spending allocation")
    from decisionlift.features.extraction.prefix_pilot import (
        ledger_total,
        prefix_numbers,
        selected_records,
    )

    selection = {
        i["dataset_id"]: None
        if full
        else prefix_numbers(paths.dataset_question_path(i["dataset_id"]), i["input_set_id"], prefix_policy["rows"])
        if prefix_policy is not None
        else pilot_input_numbers(paths.dataset_question_path(i["dataset_id"]), i["input_set_id"])
        for i in items
    }
    request_ceiling = prefix_policy["maximum_unique_requests"] if prefix_policy else review["max_pilot_requests"]
    if not full and sum(map(len, selection.values())) > request_ceiling:
        raise ValueError("Pilot exceeds its approved request ceiling")
    settings = {
        "provider": "jev",
        "model": cfg["jev"]["model"],
        "version": cfg["jev"]["version"],
        "template_version": TEMPLATE_VERSION,
        "api_mapping_version": MAPPING_VERSION,
        "request_configuration": cfg["jev"]["request_configuration"],
    }
    if full:
        reviewed_acceptance(
            review.get("accepted_pilot_manifest"),
            stage="jev_pilot",
            expected={
                "settings_sha256": digest(settings),
                "input_sets": {i["dataset_id"]: i["input_set_id"] for i in items},
                "context_envelope_sha256": digest(review["context_envelope"]),
            },
        )
    phase, run_id = ("feature_creation" if full else "0"), uuid4().hex
    from decisionlift.core.utils.timing import TimingJournal

    timings = TimingJournal("jev", phase=phase, run_id=run_id,
                            context={"model": cfg["jev"]["model"], "settings_sha256": digest(settings)})
    report = {
        "run_id": run_id,
        "provider": "jev",
        "status": "running",
        "mode": "full" if full else "prefix_validation" if prefix_policy else "pilot",
        "prefix_policy": prefix_policy,
        "settings": settings,
        "configuration_sha256": digest(cfg),
        "datasets": [],
        "created_utc": datetime.now(UTC).isoformat(),
    }
    report.update(
        settings_sha256=digest(settings),
        input_sets={i["dataset_id"]: i["input_set_id"] for i in items},
        context_envelope_sha256=digest(review["context_envelope"]),
    )
    manifest = paths.manifests_dir(phase) / "hosted" / f"{run_id}.json"
    write_json(manifest, report)
    client = None
    # One local campaign owns the account rate gate; merges wait for dataset writers.
    try:
        with file_lock(paths.jev_cache_path() / ".jev_campaign.lock", timeout=1):
            from decisionlift.features.extraction.spending import (
                JEV_CEILING_USD,
                campaign_committed,
            )

            cache_folder = paths.jev_cache_path()
            total_usage = campaign_committed(cache_folder, replay_folder=paths.results_dir("hosted_ledgers", phase="A2"))
            ceiling = min(JEV_CEILING_USD, review["campaign_spending_limit_usd"])
            if prefix_policy:
                ceiling = min(ceiling, prefix_policy["cumulative_dataset_cost_limit_usd"])
            with timings.measure("client_setup", items=0):
                client = transport_factory(cfg, allow_network=True)
            for item in items:
                dataset_id = item["dataset_id"]
                with file_lock(
                    paths.dataset_cache_path(dataset_id).with_suffix(".extraction.lock"), timeout=1
                ):
                    cache = ResponseCache.for_dataset(dataset_id)
                    other_usage = total_usage - ledger_total(cache.path)
                    extractor = DatasetExtractor(
                        cache,
                        client,
                        limits[dataset_id],
                        gate=gate,
                        validate_context=validator,
                        phase=phase,
                        policy_revision_manifest=review.get("spending_policy_revision_manifest"),
                        campaign_available_usd=ceiling - other_usage,
                        timings=timings,
                    )
                    records = (
                        selected_records(paths.dataset_question_path(dataset_id), item["input_set_id"], selection[dataset_id])
                        if prefix_policy else iter_prepared_inputs(
                            paths.dataset_question_path(dataset_id), input_set_id=item["input_set_id"],
                            input_numbers=selection[dataset_id],
                        )
                    )
                    requests = (
                        prepared_request(
                            record, settings=settings, provenance={"dataset_id": dataset_id}
                        )
                        for record in records
                    )
                    counts = extractor.run(requests)
                    total_usage = other_usage + ledger_total(cache.path)
                    report["datasets"].append(
                        {
                            "dataset_id": dataset_id,
                            "input_set_id": item["input_set_id"],
                            "spending_policy_sha256": extractor.policy_sha256,
                            "counts": counts,
                            "observed_response_models": extractor.observed_response_models(),
                        }
                    )
                    write_json(manifest, report)
                    print(f"{dataset_id}: {counts}", flush=True)
                    if set(counts) - {"completed", "cache_hit", "recovered_response"}:
                        report["status"] = "stopped_requires_review"
                        if extractor.stop_details:
                            report["stop_details"] = {"dataset_id": dataset_id, **extractor.stop_details}
                            print(canonical_json(report["stop_details"]), flush=True)
                        if (full and review.get("continue_on_dataset_budget_stop") is True
                                and set(counts) - {"completed", "cache_hit", "recovered_response"} == {"budget_stop"}):
                            report.setdefault("budget_stopped_datasets", []).append(dataset_id)
                            report["status"] = "running"
                            continue
                        break
                    if full:
                        from decisionlift.features.extraction.self_hosted import _materialize

                        _materialize(dataset_id, settings, cache, item["input_set_id"])
                    elif prefix_policy:
                        from decisionlift.features.extraction.prefix_pilot import materialize

                        report["datasets"][-1]["features"] = materialize(
                            dataset_id, settings, cache, item["input_set_id"], prefix_policy["rows"]
                        )
                        write_json(manifest, report)
            else:
                report["status"] = ("stopped_requires_budget" if report.get("budget_stopped_datasets")
                                    else "completed_prefix_pilot_requires_review" if prefix_policy
                                    else "completed_requires_review")
    except BaseException as exc:
        report.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        report["timing"] = timings.write_summary()
        write_json(manifest, report)
        if client is not None and callable(getattr(client, "close", None)):
            client.close()
    return report


def budgeted_requests(requests, cache, other_usage, ceiling, limits, stopped):
    """Single-worker pre-dispatch cap; resume can still read already-paid responses."""
    from decisionlift.features.extraction.prefix_pilot import ledger_total

    reserve = limits.max_billed_input_tokens * limits.input_price_per_million / 1e6
    for request in requests:
        if (cache.get(request, kind="verified_response") is None
                and other_usage + ledger_total(cache.path) + reserve > ceiling + 1e-12):
            stopped.append(True)
            return
        yield request


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--dataset", action="append")
    parser.add_argument("--config", default="feature_creation")
    args = parser.parse_args(argv)
    if not args.execute:
        print(
            "Jev is disabled. Configure live_extraction account rates, budgets and verified context envelope; then --execute runs a bounded pilot. --full additionally requires pilot acceptance."
        )
        return 0
    result = run(load_yaml(args.config), execute=True, full=args.full, dataset_ids=args.dataset)
    return int(result["status"] != "completed_requires_review")


if __name__ == "__main__":
    raise SystemExit(main())

"""A2 must reproduce the extraction companions even for cache hits and interrupted runs."""

import json
import shutil
import sqlite3
from contextlib import closing, nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from decisionlift.core.utils.serialization import canonical_json, digest
from decisionlift.evaluations.A import (
    field_presentation,
    replay_batches,
    robustness,
    robustness_export,
)
from decisionlift.evaluations.common import qualification
from decisionlift.features.extraction.self_hosted import SelfHostedClient
from decisionlift.features.questions.provider import QUESTION_ID
from decisionlift.features.questions.requests import IntendedRequest
from decisionlift.features.stores.inputs import (
    iter_prepared_inputs,
    prepare_dataset_inputs,
    prepared_request,
)
from tests.test_prepared_inputs import preparation as preparation


def test_full_archive_audit_measures_drift_without_publishing_a2(preparation, tmp_path, monkeypatch):
    dataset, questions = preparation
    ds = dataset.metadata.dataset_id
    saved = prepare_dataset_inputs(dataset, questions, variant="accepted")
    bank = Path(saved["path"])
    sentence = questions["datasets"][ds]["variants"]["accepted"]["question"]["text"]
    wording = dict(original=sentence, paraphrase_1="First?", paraphrase_2="Second?", paraphrase_3="Third?")
    monkeypatch.setattr(robustness, "catalogue", lambda: {ds: wording})
    monkeypatch.setattr(robustness.paths, "dataset_question_path", lambda name: bank)
    monkeypatch.setattr(robustness.paths, "manifests_dir", lambda phase: tmp_path / phase / "manifests")
    monkeypatch.setattr(robustness.paths, "results_dir", lambda *p, phase: tmp_path.joinpath(phase, "results", *p))
    monkeypatch.setattr(robustness.paths, "on_vsc", lambda: True)
    monkeypatch.setattr(robustness, "model_input", lambda _, payload: digest(payload))
    plan = robustness.sample(bank, ds, robustness.load_yaml("A2")["requests_per_dataset"])[2]
    archive = SimpleNamespace(compare=lambda *args: .03, fingerprint="archived", changes=[])
    monkeypatch.setattr(robustness.replay_evidence, "Archive", lambda *args: archive)
    settings = dict(provider="strands", model="fixture", version="pinned",
                    api_mapping_version="strands-self-hosted-v1", request_configuration=dict(batch_size=1))
    def evaluate(request):
        return dict(provider="strands", model="fixture", version="pinned", settings_sha256=digest(settings),
                    usage={"input_tokens": 10}, answers={QUESTION_ID: {"type": "noul", "noul": .7}})
    client = SimpleNamespace(provider="strands", settings=settings, counter=None, evaluate=evaluate)
    with pytest.raises(ValueError, match="requires a native Strands diagnostic"):
        robustness.run(ds, "strands", pilot=False, acceptance=None, client=client, archive_audit=True)
    receipt = robustness.run(ds, "strands", pilot=True, acceptance=None, client=client, archive_audit=True)
    data = json.loads(receipt.read_text())
    assert data["design"]["sample"] == digest(plan)
    assert sum(row["count"] for row in data["counts"]) == sum(len(v["variants"]) for v in plan.values())
    assert data["extraction_comparison"]["above_tolerance"] == len(plan)
    assert data["extraction_comparison"]["passed"] is False
    assert data["design"]["pilot"] and data["design"]["purpose"] == "strands_full_sample_archive_audit"
    assert receipt.is_relative_to(tmp_path / "A0" / "manifests" / "robustness_archive_audit")
    assert not (tmp_path / "A2").exists()


def journal(root, settings, ds, groups, idx=1):
    provider = settings["provider"]
    run_id = f"{idx:032x}"
    path = root / f"{provider}_{run_id}.sqlite3"
    meta = dict(schema="jevpfn.timing.v1", name=provider, run_id=run_id, context={"settings_sha256": digest(settings)})
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("CREATE TABLE metadata(key, value); CREATE TABLE measurements("
                         "id INTEGER PRIMARY KEY, dataset_id, stage, error_type, seconds, items, item_keys_json);")
        db.execute("INSERT INTO metadata VALUES ('run', ?)", (canonical_json(meta),))
        for group, stage, error in groups:
            db.execute("INSERT INTO measurements VALUES(NULL,?,?,?,?,?,?)",
                       (ds, stage, error, 0.01, len(group), canonical_json(group)))
    return path


@pytest.mark.parametrize("provider", sorted(replay_batches.PROVIDERS))
def test_recover_every_unique_request_only_from_its_successful_batch(provider, preparation, monkeypatch, tmp_path):
    dataset, bank = preparation
    ds = dataset.metadata.dataset_id
    old = dict(provider=provider, request_configuration={"batch_size": 2}, model="fixed", version="v")
    current = {**old, "request_configuration": {"batch_size": 2, "counter_id": digest("new")}}
    saved = prepare_dataset_inputs(dataset, bank, variant="accepted")
    bank_path, bank_id = Path(saved["path"]), saved["input_set_id"]
    records = list(iter_prepared_inputs(bank_path))
    trials = {r["input_no"]: {"key": r["payload_sha256"]} for r in records}
    reqs = [prepared_request(r, settings=old, provenance={}) for r in records]
    keys = [r.cache_key for r in reqs]
    # The pilot made a noncontiguous batch. One member of a later pair was
    # already cached, so its neighbour actually ran alone. A failed batch
    # and a new release's measurements must never override the two successes.
    first = journal(tmp_path, old, ds, [
        ([keys[4], keys[0]], "decision_inference", None), ([keys[1], keys[2]], "decision_inference", "OOM"),
    ])
    full = journal(tmp_path, old, ds, [
        ([keys[0]], "cache_reuse", None), ([keys[1]], "decision_inference", None),
        ([keys[2], keys[3]], "decision_inference", None), ([keys[4]], "cache_reuse", None),
    ], 2)
    wrong = journal(tmp_path, current, ds, [([keys[0]], "decision_inference", None)], 3)
    candidates = [first, full, wrong]
    # Transfers can retain multiple snapshots of one run, including the only
    # copy of the original pilot. Identical successful memberships are benign.
    snapshot = first.with_name(first.stem + "__vsc_abc123def456.sqlite3")
    first.rename(snapshot)
    candidates[0] = snapshot
    shutil.copyfile(full, duplicate := full.with_name(full.stem + "__vsc_9876543210ab.sqlite3"))
    candidates.append(duplicate)
    monkeypatch.setattr(replay_batches, "timing_journals", lambda _: candidates)
    with closing(sqlite3.connect(":memory:")) as cache:
        cache.execute("CREATE TABLE responses(request_key,kind,payload_json,settings_json)")
        cache.executemany("INSERT INTO responses VALUES(?, 'verified_response', ?, ?)",
                          [(r.cache_key, r.payload_json, r.settings_json) for r in reqs])
        archive = SimpleNamespace(db=cache, settings=old)
        groups = replay_batches.recover(archive, bank_path, bank_id, ds, trials, current)
        assert list(groups) == list(trials)
        assert [x.evidence["target_position"] for x in groups.values()] == [1, 0, 0, 1, 0]
        assert [len(x.requests) for x in groups.values()] == [2, 1, 2, 2, 2]
        assert groups[0].requests[0].payload_json == reqs[4].payload_json
        assert all(r.settings_json == canonical_json(current) for g in groups.values() for r in g.requests)
        for g in groups.values():
            g.bind(SimpleNamespace(provider=provider, counter=lambda _: 52,
                                   model=SimpleNamespace(model=SimpleNamespace(token_budget=16384))))
        receipt = dict(design=dict(provider=provider), decision_settings=current, sample=trials,
                       batch_contexts={str(n): b.evidence for n, b in groups.items()})
        assert replay_batches.verify_receipt(receipt)[0] == digest(groups[0].evidence)
        mistyped = deepcopy(receipt)
        mistyped["batch_contexts"]["0"]["target_position"] = 0
        with pytest.raises(ValueError, match="Inconsistent historical batch evidence"):
            replay_batches.verify_receipt(mistyped)
        with pytest.raises(ValueError, match="Incomplete historical batch contexts"):
            replay_batches.verify_receipt({**receipt, "batch_contexts": {}})
        cache.execute("UPDATE responses SET payload_json='{}' WHERE request_key=?", (keys[4],))
        with pytest.raises(ValueError, match="inconsistent payload"):
            replay_batches.recover(archive, bank_path, bank_id, ds, {0: trials[0]}, current)
        candidates.append(journal(tmp_path, old, ds, [([keys[0]], "decision_inference", None)], 4))
        with pytest.raises(ValueError, match="Conflicting successful"):
            replay_batches.recover(archive, bank_path, bank_id, ds, trials, current)
        candidates[:] = [snapshot]
        with pytest.raises(ValueError, match="No successful historical batch"):
            replay_batches.recover(archive, bank_path, bank_id, ds, trials, current)


class NativeCounter:
    """A tiny deterministic native tokenizer whose field order can be inspected."""

    limit = 10000
    codes = {}

    def __init__(self, provider):
        self.provider = provider
        self.tokenizer = self
        self.renderer = {"decision_messages": lambda row, codes: row["state"],
                         "encode_record": lambda tok, body, max_length: SimpleNamespace(
                             input_ids=list(self.state_bytes(body)))}

    def __call__(self, item, **kwargs):
        if isinstance(item, str):
            return {"input_ids": list(item.encode())}
        return len(self.state_bytes(item))

    def state_bytes(self, row):
        state = row["state"]
        return (state if isinstance(state, str) else canonical_json(state)).encode()

    def _question(self, encoded):
        return json.loads(encoded)

    def apply_chat_template(self, messages, **kwargs):
        return messages


@pytest.mark.parametrize("provider", ["cloudflare", "perplexity", "glide"])
@pytest.mark.parametrize("position", [0, 1])
def test_every_presentation_calls_native_batch_at_same_position(provider, position):
    client = object.__new__(SelfHostedClient)
    settings = dict(provider=provider, model="fixed", version="v",
                    api_mapping_version=f"{provider}-self-hosted-v1", request_configuration=dict(batch_size=2))
    client.provider, client.settings, client.counter = provider, settings, NativeCounter(provider)
    client.torch = SimpleNamespace(inference_mode=nullcontext, cuda=SimpleNamespace(synchronize=lambda: None))
    native_rows = []

    def predict_many(rows):
        native_rows.append(rows)
        return [dict(usage=dict(input_tokens=len(client.counter.state_bytes(row)), output_tokens=0),
                     answers={QUESTION_ID: {"type": "noul", "noul": (i + 1) / 3}}) for i, row in enumerate(rows)]

    def predict(rows, batch_size):
        assert batch_size == len(rows)
        native_rows.append(rows)
        return [[1 - (i + 1) / 3, (i + 1) / 3] for i in range(len(rows))]

    client.model = SimpleNamespace(predict_many=predict_many, predict=predict, model=SimpleNamespace(token_budget=16384),
        publisher=SimpleNamespace(left_pad=None),
        prepare=lambda rows: SimpleNamespace(input_tokens=sum(len(client.counter.state_bytes(row)) for row in rows)))
    client.decode = lambda q, p: {"type": "noul", "noul": p[1]}
    original = dict(state={"task": "task", "text": {"A": "same", "Z": "café"}}, question={"kind": "binary_probability", "text": "Q?"})
    peer = dict(state={"task": "task", "text": {"Z": "other"}}, question=original["question"])
    def request(p):
        return IntendedRequest(json.dumps(p, ensure_ascii=False), canonical_json(settings), "{}")

    rows = [request(peer), request(peer)]
    rows[position] = request(original)
    batch = replay_batches.Batch({"target_position": position}, tuple(rows))
    batch.bind(client)
    wording = dict(original="Q?", paraphrase_1="Q1?", paraphrase_2="Q2?", paraphrase_3="Q3?")
    for name in ("original", "repeat_1", "repeat_2", "paraphrase_1", "paraphrase_2", "paraphrase_3", "field_order"):
        changed = robustness.intervene(original, name, wording)
        presentation = (field_presentation.prepare(client, changed)
                        if name == "field_order" and provider != "glide" else None)
        response = batch.evaluate(client, request(changed), presentation)
        assert response["answers"][QUESTION_ID]["noul"] == pytest.approx((position + 1) / 3)
        actual = native_rows[-1]
        assert len(actual) == 2 and actual[1-position] == native_rows[0][1-position]
        presented = actual[position]["state"]
        field_names = list((json.loads(presented) if isinstance(presented, str) else presented)["text"])
        assert field_names == (["Z", "A"] if name == "field_order" else ["A", "Z"])
        q = actual[position].get("question", actual[position].get("questions", {}).get(QUESTION_ID))
        assert q["instructions"] == changed["question"]["text"]


def test_glide_keeps_real_forward_slots_after_prompt_lengths_cross_or_a_microbatch_could_merge():
    forward = []

    def left_pad(seqs, pad_id, device):
        forward.append([s[0] for s in seqs])
        return seqs, None

    class Logits(list):
        def float(self):
            return self
        def cpu(self):
            return self
        def tolist(self):
            return list(self)

    engine = SimpleNamespace(pad_id=0, device="fixture", token_budget=16384,
                             network=lambda seqs, mask: Logits([i, seq[0]] for i, seq in enumerate(seqs)))
    original_group = replay_batches._glide_groups([10, 9], engine.token_budget)
    assert original_group == [[1, 0]]
    seqs = [[1]*8, [2]*9]  # The intervention made the formerly longer member shorter.
    actual = replay_batches._glide_text_logits(engine, left_pad, original_group, [8, 9], seqs, [None, None])
    assert forward == [[2, 1]] and actual == [[1, 1], [0, 2]]
    split = replay_batches._glide_groups([8201, 8000], engine.token_budget)
    assert split == [[1], [0]]
    replay_batches._glide_text_logits(engine, left_pad, split, [8, 9], seqs, [None, None])
    assert forward[-2:] == [[2], [1]]
    with pytest.raises(ValueError, match="retain its original batch"):
        replay_batches._glide_text_logits(engine, left_pad, original_group, [8200, 9], [[1]*8200, [2]*9], [None, None])
    with pytest.raises(ValueError, match="witnessed"):
        replay_batches._glide_text_logits(engine, left_pad, original_group, [8, 10], seqs, [None, None])


def test_real_replay_entry_point_binds_batch_to_archive_and_resume(preparation, tmp_path, monkeypatch):
    dataset, question_bank = preparation
    ds = dataset.metadata.dataset_id
    saved = prepare_dataset_inputs(dataset, question_bank, variant="accepted")
    bank = Path(saved["path"])
    provider = "cloudflare"
    settings = dict(provider=provider, model="fixture", version="pinned",
                    api_mapping_version="cloudflare-self-hosted-v1", request_configuration=dict(batch_size=2))
    selector = dict(provider=provider, settings_sha256=digest(settings))
    monkeypatch.setattr(qualification, "decision_selector", lambda *args: selector)
    sentence = question_bank["datasets"][ds]["variants"]["accepted"]["question"]["text"]
    wording = dict(original=sentence, paraphrase_1="First?", paraphrase_2="Second?", paraphrase_3="Third?")
    monkeypatch.setattr(robustness, "catalogue", lambda: {ds: wording})
    actual_cfg = robustness.load_yaml
    monkeypatch.setattr(robustness, "load_yaml", lambda name: (
        {**actual_cfg(name), "qualifying_datasets": [ds]} if name == "A2" else actual_cfg(name)))
    records = list(iter_prepared_inputs(bank))
    reqs = [prepared_request(r, settings=settings, provenance={}) for r in records]
    pairings = [[3, 0], [4, 2], [1]]
    cache = tmp_path / "responses.db"
    monkeypatch.setattr(robustness.paths, "dataset_cache_path", lambda ds: cache)
    monkeypatch.setattr(robustness.paths, "dataset_question_path", lambda ds: bank)
    monkeypatch.setattr(robustness.paths, "manifests_dir", lambda group: tmp_path / group / "manifests")
    monkeypatch.setattr(robustness.paths, "results_dir", lambda *parts, phase: tmp_path.joinpath(phase, *parts))
    timings = journal(tmp_path, settings, ds, [
        ([reqs[k].cache_key for k in group], "decision_inference", None) for group in pairings])
    monkeypatch.setattr(replay_batches, "timing_journals", lambda _: [timings])

    class Counter:
        def render_parts(self, payload):
            return [(json.dumps(payload, ensure_ascii=False), False)]
        def tokenizer(self, text, **kwargs):
            return {"input_ids": list(text.encode())}

    counter = Counter()
    def response(group, i):
        # Either a different companion, position or a singleton produces a different answer.
        p = (int(digest([json.loads(r.payload_json)["state"] for r in group])[:3], 16) / 4096 + i) / 2
        text = counter.render_parts(json.loads(group[i].payload_json))[0][0]
        return dict(provider=provider, model="fixture", version="pinned", settings_sha256=digest(settings),
                    usage=dict(input_tokens=len(text.encode())), answers={QUESTION_ID: {"type": "noul", "noul": p}})

    with closing(sqlite3.connect(cache)) as db, db:
        db.executescript("CREATE TABLE feature_artifacts(manifest_json); CREATE TABLE dataset_identity(dataset_id);"
                         "CREATE TABLE responses(request_key,kind,payload_json,settings_json,response_json);")
        db.execute("INSERT INTO dataset_identity VALUES (?)", (ds,))
        db.execute("INSERT INTO feature_artifacts VALUES (?)", (canonical_json(dict(identity={
            **settings, **selector, "representation": "per_column"})),))
        for indexes in pairings:
            group = [reqs[n] for n in indexes]
            for i, req in enumerate(group):
                db.execute("INSERT INTO responses VALUES(?, 'verified_response', ?, ?, ?)",
                           (req.cache_key, req.payload_json, req.settings_json, canonical_json(response(group, i))))
    forwarded = []
    def forward(group):
        forwarded.append(group)
        if len(forwarded) == 3:
            raise RuntimeError("interrupted")
        return [response(group, i) for i in range(len(group))]

    client = SimpleNamespace(provider=provider, settings=settings, counter=counter, evaluate_many=forward)
    with pytest.raises(RuntimeError, match="interrupted"):
        robustness.run(ds, provider, pilot=True, acceptance=None, client=client)
    receipt = robustness.run(ds, provider, pilot=True, acceptance=None, client=client)
    report = json.loads(receipt.read_text())
    assert report["extraction_comparison"]["passed"] and report["extraction_comparison"]["max_abs_difference"] == 0.
    contexts = replay_batches.verify_receipt(report)
    store = tmp_path / "A0" / "robustness" / ds / provider / (receipt.stem + ".sqlite3")
    trials = robustness_export.stored_results(store)
    robustness_export._verify_trials(report, trials, task="binary_classification")
    assert all(t["batch_context_sha256"] == contexts[n] for n, group in trials.items() for t in group.values())
    before = len(forwarded)
    robustness.run(ds, provider, pilot=True, acceptance=None, client=client)
    assert len(forwarded) == before
    monkeypatch.setattr(qualification, "benchmark_evidence", lambda *args: None)
    b0 = tmp_path / "review.json"
    b0.write_text('{"stage":"B0"}')
    tampered = deepcopy(report)
    tampered["extraction_comparison"]["max_abs_difference"] = 1
    receipt.write_text(canonical_json(tampered))
    with pytest.raises(ValueError, match="Require matching real robustness pilots"):
        robustness.run(ds, provider, pilot=False, acceptance=b0, client=client)
    assert len(forwarded) == before
    receipt.write_text(canonical_json(report))
    with closing(sqlite3.connect(store)) as db, db:
        db.execute("UPDATE results SET data=json_set(data, '$.batch_context_sha256','bad') WHERE variant='original'")
    with pytest.raises(ValueError, match="different historical batch context"):
        robustness.run(ds, provider, pilot=True, acceptance=None, client=client)
    with pytest.raises(ValueError, match="differs from its historical batch context"):
        robustness_export._verify_trials(report, robustness_export.stored_results(store), task="binary_classification")


def test_recovered_context_requires_verified_companion_and_frozen_producer(preparation, tmp_path, monkeypatch):
    from decisionlift.core.utils.serialization import write_json
    from decisionlift.evaluations.A.replay_evidence import Archive

    dataset, questions = preparation
    ds = dataset.metadata.dataset_id
    bank = prepare_dataset_inputs(dataset, questions, variant="accepted")
    records = list(iter_prepared_inputs(Path(bank["path"])))[:2]
    selected = records[1]
    settings = dict(provider="glide", request_configuration=dict(batch_size=2))
    requests = [prepared_request(r, settings=settings, provenance={}) for r in records]
    archived = [dict(vector=[v, 1-v], usage=dict(input_tokens=12)) for v in (0.3, 0.42)]
    producer = dict(job_id="123", source="fixture")
    write_json(tmp_path / "producer.json", producer)
    spec = dict(bank=bank["input_set_id"], job="123", settings=digest(settings),
                receipts=[["0", "producer.json", digest(producer)]], members=[
                    [r["input_no"], q.cache_key, digest(out), digest(out["vector"]), 12]
                    for r, q, out in zip(records, requests, archived, strict=True)])
    monkeypatch.setattr(replay_batches, "load_yaml", lambda _: {"native_batch_recovery": {"glide": {ds: spec}}})
    monkeypatch.setattr(replay_batches.paths, "manifests_dir", lambda _: tmp_path)
    monkeypatch.setattr(replay_batches, "timing_journals", lambda _: [])
    monkeypatch.setattr(robustness, "model_input", lambda _, p: digest(p))
    monkeypatch.setattr(robustness, "readout", lambda q, resp, variant: resp["vector"])
    live = deepcopy(archived)
    model = SimpleNamespace(provider="glide", settings=settings, counter=lambda p: 12,
                            model=SimpleNamespace(model=SimpleNamespace(token_budget=16384)),
                            evaluate_many=lambda items: deepcopy(live))
    with closing(sqlite3.connect(":memory:")) as db:
        archive = object.__new__(Archive)
        archive.settings, archive.db, archive.tokens = settings, db, None
        db.execute("CREATE TABLE responses(request_key,kind,payload_json,settings_json,response_json)")
        db.executemany("INSERT INTO responses VALUES(?, 'verified_response',?,?,?)", [
            (q.cache_key, q.payload_json, q.settings_json, canonical_json(out)) for q, out in zip(requests, archived)])
        n = selected["input_no"]
        sample = {n: {"key": selected["payload_sha256"]}}
        args = archive, Path(bank["path"]), bank["input_set_id"], ds, sample, settings
        group = replay_batches.recover(*args)[n]
        with pytest.raises(ValueError, match="requires fresh verification"):
            group.evaluate(model, requests[1], None)
        live[0]["vector"] = [0.2, 0.8]  # Target itself still matches.
        with pytest.raises(ValueError, match="exactly reproduce every archived member"):
            group.bind(model)
        assert "verified_members" not in group.evidence
        live[:] = archived
        group.bind(model)
        report = dict(sample=sample, batch_contexts={n: group.evidence}, decision_settings=settings,
                      design=dict(provider="glide", dataset=ds, source=bank["input_set_id"]),
                      extraction_comparison=dict(extraction_settings=digest(settings)))
        assert replay_batches.verify_receipt(report) == {n: digest(group.evidence)}
        invalid = deepcopy(report)
        invalid["batch_contexts"][n]["verified_members"][0]["probabilities_sha256"] = digest([0.2, 0.8])
        with pytest.raises(ValueError, match="recovery proof"):
            replay_batches.verify_receipt(invalid)
        write_json(tmp_path / "producer.json", {"job_id": "456"})
        with pytest.raises(ValueError, match="producer receipt changed"):
            replay_batches.recover(*args)
        write_json(tmp_path / "producer.json", producer)
        db.execute("UPDATE responses SET response_json='{}' WHERE request_key=?", (requests[0].cache_key,))
        with pytest.raises(ValueError, match="differs from its actual frozen extraction"):
            replay_batches.recover(*args)

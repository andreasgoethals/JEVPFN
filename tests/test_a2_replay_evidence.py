"""A changed runtime can only use measured references tied to the selected extraction."""

import json
import sqlite3
import zlib
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from types import SimpleNamespace

import pytest

from decisionlift.core.utils.serialization import canonical_json, digest, file_sha256, write_json
from decisionlift.evaluations.A import field_presentation as field
from decisionlift.evaluations.A import replay_evidence as evidence
from decisionlift.evaluations.A import robustness as replay
from decisionlift.features.stores.inputs import prepared_request
from decisionlift.models.decision.runtimes.registry import ExtendedCounter


def test_archive_comparison_requires_the_actual_selected_request_and_token_sequence(tmp_path, monkeypatch):
    ds, provider = "DATA", "h2o"
    settings = dict(provider=provider, model="M", version="v",
                    request_configuration=dict(counter_id=digest("old"), inference_adapter_sha256=digest("wrapper")))
    current = deepcopy(settings)
    current["request_configuration"]["counter_id"] = digest("new")
    pin = dict(provider=provider, settings_sha256=digest(settings))
    record = dict(input_no=8, input_set_id="bank", payload={"question": {}, "state": {"text": {"a": "test"}}})
    record["payload_sha256"] = digest(record["payload"])
    req = prepared_request(record, settings=settings, provenance={})
    store = tmp_path / "data.sqlite3"
    with sqlite3.connect(store) as db:
        db.executescript("CREATE TABLE feature_artifacts(manifest_json); CREATE TABLE dataset_identity(dataset_id);"
                         "CREATE TABLE responses(request_key,kind,payload_json,settings_json,response_json);")
        db.execute("INSERT INTO dataset_identity VALUES (?)", (ds,))
        db.execute("INSERT INTO feature_artifacts VALUES (?)", (canonical_json(dict(identity={
            **settings, **pin, "representation": "per_column"})),))
        db.execute("INSERT INTO responses VALUES (?,?,?,?,?)", (req.cache_key, "verified_response", req.payload_json,
                   req.settings_json, canonical_json(dict(usage=dict(input_tokens=2), probabilities=[0.25, 0.75]))))
    recipe = dict(provider=provider, counter=dict(counter_id=digest("old")),
                  inputs=[dict(dataset_id=ds, input_set_id="bank")])
    tokens = tmp_path / f"{provider}_{digest(recipe)}.sqlite3"
    with sqlite3.connect(tokens) as db:
        db.executescript("CREATE TABLE identity(id,recipe_json);"
                         "CREATE TABLE prepared_tokens(payload_sha256,prepared_sha256,content);")
        db.execute("INSERT INTO identity VALUES (1,?)", (canonical_json(recipe),))
        old = {"ids": [3, 5]}
        db.execute("INSERT INTO prepared_tokens VALUES (?,?,?)",
                   (record["payload_sha256"], digest(old), zlib.compress(canonical_json(old).encode())))
    from decisionlift.evaluations.common import qualification

    monkeypatch.setattr(qualification, "decision_selector", lambda *args: pin)
    monkeypatch.setattr(evidence.paths, "dataset_cache_path", lambda _: store)
    monkeypatch.setattr(evidence.paths, "token_audit_dir", lambda: tmp_path)
    monkeypatch.setattr(replay, "readout", lambda req, response, var: response["probabilities"])
    trial = dict(native=digest([3, 5]), input_tokens=2, probabilities=[0.26, 0.74])
    with ExitStack() as stack:
        archive = evidence.Archive(stack, ds, "bank", current)
        assert archive.compare(record, trial) == pytest.approx(0.01)
        with pytest.raises(ValueError, match="token IDs"):
            archive.compare(record, dict(trial, native=digest([5, 3])))
        with pytest.raises(ValueError, match="token count"):
            archive.compare(record, dict(trial, input_tokens=3))
    with pytest.raises(ValueError, match="Unqualified"):
        evidence.identified_changes(settings, {**current, "request_configuration": {
            **current["request_configuration"], "batch_size": 8}})


def test_review_needs_all_three_pairs_and_in_tolerance_controls(tmp_path):
    expected = {f"D{i}": (f"bank{i}", f"wording{i}", "old") for i in range(3)}
    settings = {"provider": "liquid", "model": "M", "version": "v"}
    design = dict(settings=digest(settings), config="config", experiment_code="code", parity_tolerance=0.001)
    receipt = tmp_path / "approval.json"
    items = []
    for ds, (bank, wording, _) in expected.items():
        sample = {15: {"variants": ["original", "repeat_1", "repeat_2"]}}
        report = dict(design={**design, "pilot": True, "dataset": ds, "source": bank, "wording": wording,
                              "sample": digest(sample), "observability": "tokenizer_input", "provider": "liquid"},
                      decision_settings=settings, completed=True, sample=sample,
                      counts=[dict(variant=v, status="measured", count=1) for v in sample[15]["variants"]],
                      extraction_comparison=dict(extraction_settings="old", checked=1, passed=True, max_abs_difference=0))
        path = write_json(tmp_path / f"{ds}.json", report)
        items.append(dict(path=path.name, sha256=file_sha256(path)))
    approval = dict(stage="A0", accepted=True, reviewed_by="fixture", evidence=items)
    write_json(receipt, approval)
    evidence.approved_pilots(receipt, "liquid", design, expected, "old")
    with pytest.raises(ValueError, match="historical settings"):
        evidence.approved_pilots(receipt, "liquid", design, expected, "different")
    write_json(receipt, {**approval, "evidence": items[:-1]})
    with pytest.raises(ValueError, match="three reviewed"):
        evidence.approved_pilots(receipt, "liquid", design, expected, "old")
    report["extraction_comparison"]["max_abs_difference"] = .002
    write_json(path, report)
    items[-1]["sha256"] = file_sha256(path)
    write_json(receipt, approval)
    with pytest.raises(ValueError, match="does not qualify"):
        evidence.approved_pilots(receipt, "liquid", design, expected, "old")
    # The exact-settings B0 path and reviewed A0 path use the same scientific checks.
    assert not evidence.native_pilot_matches(report, "old", .001)
    report["extraction_comparison"]["max_abs_difference"] = float("nan")
    assert not evidence.native_pilot_matches(report, "old", .001)
    report["extraction_comparison"]["max_abs_difference"] = 0
    assert evidence.native_pilot_matches(report, "old", .001)
    report["design"]["purpose"] = "strands_full_sample_archive_audit"
    assert not evidence.native_pilot_matches(report, "old", .001)
    del report["design"]["purpose"]
    report["counts"].pop()
    assert not evidence.native_pilot_matches(report, "old", .001)


@pytest.mark.parametrize("provider", sorted(field.PROVIDERS))
def test_field_control_matches_original_and_forwards_reversed_text_unchanged(provider):
    reference = json.loads(canonical_json(dict(state={"task": "X", "text": {"a": "café", "z": "line\n2"}},
                                               question={"kind": "binary_probability", "text": "Q?"})))
    changed = replay.intervene(reference, "field_order", {"original": "Q?"})
    calls = []

    class Tokenizer:
        bos_token = ""
        def __call__(self, text, **kwargs):
            return {"input_ids": list(text.encode())}
        def apply_chat_template(self, text, **kwargs):
            return text
        def encode(self, text, **kwargs):
            return list(text.encode())

    def compact(state):
        return json.dumps(state, ensure_ascii=False, separators=(",", ":"))

    def raw(state):
        calls.append(state)
        return dict(usage={"input_tokens": len(state.encode())}, answers={})

    t = Tokenizer()
    client = SimpleNamespace(provider=provider, settings=dict(model="M", version="v"),
                             torch=SimpleNamespace(inference_mode=nullcontext, cuda=SimpleNamespace(synchronize=lambda: None)))
    c = SimpleNamespace(provider=provider, tokenizer=t, limit=10000, _question=json.loads, lead="lead")
    if provider in field.ADDED:
        c = ExtendedCounter.__new__(ExtendedCounter)
        c.provider, c.tokenizer, c.cache_db, c.cache_writable, c.limit = provider, t, None, False, 10000
        c.candidate, c.labels = {"max_options": 30}, ["A", "B"]
        if provider == "sii":
            c.renderer = SimpleNamespace(prompt=lambda tok, row, labels:
                row["state"] if isinstance(row["state"], str) else json.dumps(row["state"], sort_keys=True, ensure_ascii=False))
        elif provider == "nimble":
            c.renderer = SimpleNamespace(prepare_prompts=lambda tok, text, schema, limit:
                                         SimpleNamespace(full_ids=[list(text.encode())], candidate_ids=[[3, 5]]))
        elif provider == "decision3":
            c.renderer = SimpleNamespace(render=lambda tok, state, q, labels: compact(state), encode_split=lambda *a: ([], 1))
        elif provider == "h2o":
            c.config = {"labels": c.labels, "prompt": dict(state_compact=True, layout="L", system="", prefill="")}
            c.renderer = SimpleNamespace(options_of=lambda q: (["false", "true"], ["no", "yes"]),
                render_state=lambda state, flag: compact(state), render_instr=str,
                user_turn=lambda state, *args: state, render_chat=lambda system, user, *args: user)
        else:
            c.api = SimpleNamespace(to_record=lambda req: (req.state, None))
            c.renderer = SimpleNamespace(encode=lambda tok, state: {"ids": list(compact(state).encode()), "state_tokens": 1})
        class Native:
            def predict_payload(self, payload):
                return raw(bytes(self.counter.prepare(payload)["ids"]).decode())

        client.model = Native()
        client.model.counter = c
    elif provider == "cloudflare":
        def encode(tok, body, **kwargs):
            state = body["state"]
            return SimpleNamespace(input_ids=list((state if isinstance(state, str) else canonical_json(state)).encode()))
        c.renderer = {"encode_record": encode}
        client.model = SimpleNamespace(predict=lambda body: raw(body["state"]))
    elif provider == "perplexity":
        c.codes, c.renderer = {}, {"decision_messages": lambda row, codes: row["state"]}
        c.render_parts = lambda payload: [(canonical_json(payload["state"]), True)]
        client.model = SimpleNamespace(prepare=lambda rows: SimpleNamespace(input_tokens=len(rows[0]["state"].encode())),
                                       predict=lambda rows, batch_size: [raw(rows[0]["state"])])
        client.decode = lambda q, probs: {}
    else:
        c.renderer = SimpleNamespace(render=lambda tokenizer, state, q, **kwargs: state)
        c.render_parts = lambda payload: [(canonical_json(payload["state"]), False)]
        client.model = SimpleNamespace(system_one=lambda state, **kwargs: raw(state))
    client.counter = c
    production = replay.model_input(c, reference)
    assert replay.model_input(c, changed) == production
    assert field.prepare(client, reference).signature == production
    flip = field.prepare(client, changed)
    assert flip.signature != production and not calls
    flip.evaluate(client)
    assert len(calls) == 1 and json.loads(calls[0]) == reference["state"]
    assert list(json.loads(calls[0])["text"]) == ["z", "a"]

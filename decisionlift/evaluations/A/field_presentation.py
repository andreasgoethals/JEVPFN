"""A2 field-order intervention at the publisher's text/token interface."""

import json
import sys
from collections.abc import Callable
from copy import copy
from dataclasses import dataclass
from functools import partial

from decisionlift.core.utils.serialization import canonical_json, digest
from decisionlift.features.questions.provider import (
    QUESTION_ID,
    response_features,
    semantic_question,
)
from decisionlift.features.questions.requests import require_nonempty_text
from decisionlift.models.decision.runtimes.registry import ADDED

PROVIDERS = {*ADDED, "cloudflare", "perplexity", "liquid", "liquid_lfm3"}


@dataclass
class Presentation:
    signature: str
    input_tokens: int
    predict: Callable[[], dict]
    batch_row: dict | None = None

    def evaluate(self, client):
        if self.input_tokens > client.counter.limit:
            raise ValueError("Field presentation exceeds the native context limit")
        with client.torch.inference_mode():
            raw = self.predict()
        client.torch.cuda.synchronize()
        if raw["usage"]["input_tokens"] != self.input_tokens:
            raise ValueError("Field presentation token count differs from inference")
        return dict(provider=client.provider, model=client.settings["model"],
                    version=client.settings["version"], settings_sha256=digest(client.settings),
                    answers=raw["answers"], usage=raw["usage"], publisher_response=raw)


def _perplexity_predict(client, row):
    count = client.model.prepare([row]).input_tokens
    probabilities = client.model.predict([row], batch_size=1)[0]
    return dict(answers={QUESTION_ID: client.decode(row["question"], probabilities)},
                usage=dict(input_tokens=count, output_tokens=0), raw_probabilities=probabilities)


def evaluate_in_batch(client, requests, position, presentation):
    """Use the same ordered state that produced the witness, at its historical padding position."""
    if client.provider not in {"cloudflare", "perplexity"} or presentation.batch_row is None:
        raise ValueError("Publisher has no verified ordered-field batch interface")
    if not 1 <= len(requests) <= client.settings["request_configuration"]["batch_size"]:
        raise ValueError("Ordered-field replay exceeds the pinned batch size")
    if any(json.loads(r.settings_json) != client.settings for r in requests):
        raise ValueError("Ordered-field batch differs from the loaded runtime")
    if len(requests) == 1:
        result = presentation.evaluate(client)
        response_features(requests[position], result)
        return result
    payloads = [json.loads(r.payload_json) for r in requests]
    questions = [semantic_question(p["question"]) for p in payloads]
    counts = [presentation.input_tokens if i == position else client.counter(p) for i, p in enumerate(payloads)]
    if any(n > client.counter.limit for n in counts):
        raise ValueError("Ordered-field batch exceeds the native context limit")
    with client.torch.inference_mode():
        if client.provider == "cloudflare":
            rows = [{"state": p["state"], "questions": {QUESTION_ID: q}}
                    for p, q in zip(payloads, questions, strict=True)]
            rows[position] = presentation.batch_row
            raw = client.model.predict_many(rows)
        else:
            rows = [{"state": canonical_json(p["state"]), "question": q}
                    for p, q in zip(payloads, questions, strict=True)]
            rows[position] = presentation.batch_row
            if client.model.prepare(rows).input_tokens != sum(counts):
                raise ValueError("Ordered-field batch token count differs from the native input")
            vectors = client.model.predict(rows, batch_size=len(rows))
            raw = [dict(answers={QUESTION_ID: client.decode(q, v)}, usage=dict(input_tokens=n, output_tokens=0),
                        raw_probabilities=v) for q, n, v in zip(questions, counts, vectors, strict=True)]
    client.torch.cuda.synchronize()
    responses = []
    for item, req, count in zip(raw, requests, counts, strict=True):
        if item["usage"]["input_tokens"] != count:
            raise ValueError("Ordered-field batch token count differs from the native input")
        response = dict(provider=client.provider, model=client.settings["model"], version=client.settings["version"],
                        settings_sha256=digest(client.settings), answers=item["answers"], usage=item["usage"],
                        publisher_response=item)
        response_features(req, response)
        responses.append(response)
    return responses[position]


def _extended_input(counter, payload):
    # The production memoization key sorts the fields. Its native renderer below the
    # cache preserves order for H2O, Decision3 and Kev. SII and Nimble accept raw JSON.
    data = counter._prepare(payload)
    state = json.dumps(payload["state"], ensure_ascii=False, allow_nan=False)
    if counter.provider == "sii":
        q, keys, descriptions = counter._question(json.dumps(semantic_question(payload["question"]), ensure_ascii=False))
        row = dict(state=state, question=q["instructions"],
                   options=[dict(key=k, desc=d) for k, d in zip(keys, descriptions, strict=True)])
        text = counter.renderer.prompt(counter.tokenizer, row, counter.labels)
        data["ids"] = counter.tokenizer.encode(text, add_special_tokens=False)
    elif counter.provider == "nimble":
        native = counter.renderer.prepare_prompts(counter.tokenizer, state, data["schema"], sys.maxsize)
        data.update(ids=native.full_ids[0], candidate_ids=native.candidate_ids[0])
    return data


def _extended_predict(client, payload, prepared):
    # A shallow runtime view shares every weight and the released readout. Only
    # its input source differs: use the already witnessed token sequence for this call.
    runtime = copy(client.model)
    runtime.counter = copy(client.counter)
    runtime.counter.prepare = lambda _: prepared
    return runtime.predict_payload(payload)


def prepare(client, payload):
    """Use one ordered state for the native-token witness and its actual forward pass."""
    require_nonempty_text(payload)
    counter, provider = client.counter, client.provider
    if provider in ADDED:
        data = _extended_input(counter, payload)
        return Presentation(digest(data["ids"]), len(data["ids"]),
                            partial(_extended_predict, client, payload, data))

    state = json.dumps(payload["state"], ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    q = semantic_question(payload["question"])
    questions = {QUESTION_ID: q}
    tokenizer = counter.tokenizer
    if provider == "cloudflare":
        body = {"state": state, "questions": questions}
        encoded = counter.renderer["encode_record"](tokenizer, body, max_length=sys.maxsize)
        ids = list(encoded.input_ids)
        return Presentation(digest(ids), len(ids), partial(client.model.predict, body), batch_row=body)

    rendered_question = counter._question(canonical_json(q))
    if provider in {"liquid", "liquid_lfm3"}:
        render_options = {"lead": counter.lead} if provider == "liquid_lfm3" else {}
        prompt = counter.renderer.render(tokenizer, state, rendered_question,
                                         bos=tokenizer.bos_token or "", **render_options)
        options = {"score_readout": "mean"} if provider == "liquid_lfm3" else {}
        predict = partial(client.model.system_one, state=state, questions=questions, **options)
        special_tokens = False
    elif provider == "perplexity":
        messages = counter.renderer["decision_messages"](
            {"state": state, "question": rendered_question}, counter.codes)
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
        row = {"state": state, "question": q}
        predict = partial(_perplexity_predict, client, row)
        special_tokens = True
    else:
        raise ValueError(f"No explicit ordered-state interface for {provider}")
    ids = tokenizer(prompt, add_special_tokens=special_tokens, truncation=False)["input_ids"]
    return Presentation(digest([ids]), len(ids), predict, batch_row=row if provider == "perplexity" else None)

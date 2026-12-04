"""Readable offline request cards and build summaries; no simulated predictions."""

import html
import json

import pandas as pd

from decisionlift.features.questions.provider import api_preview
from decisionlift.reporting.notebook_report import record


def show_request(request):
    from IPython.display import HTML, display

    body = api_preview(request)
    origin = json.loads(request.provenance_json)
    task = body["state"]["task"]
    question = body["questions"]["semantic"]
    escape = html.escape
    # Keep real column names, lengths, task wording and options in public notebooks.
    # Row text remains in its source dataset and frozen request store.
    body["state"]["text"] = {
        column: f"[Source text omitted: {len(value):,} characters]"
        for column, value in body["state"]["text"].items()
    }
    feature = {
        "noul": "One numeric feature: P(positive class), between 0 and 1.",
        "choice": "K numeric features: one probability for each target class. They sum to 1.",
        "score": "Nine numeric features: the probabilities of the ordered evidence levels from −4 to +4.",
    }[question["type"]]
    display(
        HTML(
            f"<h3>{escape(origin['dataset_id'])} · {escape(origin['representation'])}</h3>"
            f"<p><b>Source row:</b> {escape(str(origin['row_id']))} · <b>Target name:</b> {escape(str(task['target']))}</p>"
            + f"<p><b>Fixed question:</b> {escape(question['instructions'])}</p>"
            + f"<p><b>Output:</b> {feature} This preview performs no inference.</p>"
            + "<details><summary>Request structure, frozen question and answer options (row text omitted)</summary><pre>"
            + escape(json.dumps(body, ensure_ascii=False, indent=2))
            + "</pre></details>"
        )
    )
    record(
        {"dataset": origin["dataset_id"], "view": origin["representation"], "api_body_without_row_text": body,
         "expected_feature_schema": feature},
        "Frozen request with text lengths",
    )


def scope_table(audit, plan):
    widths = plan.pivot(index="dataset_id", columns="mode", values="main_numeric_columns")
    table = audit.summary.set_index("dataset_id").join(widths, how="inner")
    table["main_features_both"] = (table.per_column + table.joint).where(
        table.text_columns.ne(1), table.per_column
    )
    return table[
        [
            "dataset",
            "task_type",
            "rows",
            "text_columns",
            "per_column",
            "joint",
            "main_features_both",
            "combined_unique_inputs",
        ]
    ].reset_index(drop=True)


def dataset_budget(estimates, ratio=4):
    frame = estimates[estimates.characters_per_token.eq(ratio)]
    result = (
        frame.groupby("dataset", sort=False)[
            ["requests_for_combined_build", "wire_tokens_combined_approx"]
        ]
        .sum()
        .reset_index()
    )
    return result


def mode_budget(estimates, cfg, ratio=4):
    frame = estimates[estimates.characters_per_token.eq(ratio)]
    records = []
    for mode in ("per_column", "joint", "both"):
        group = frame if mode == "both" else frame[frame["mode"].eq(mode)]
        requests = (
            group.requests_for_combined_build.sum()
            if mode == "both"
            else group.unique_requests_within_group.sum()
        )
        tokens = (
            group.wire_tokens_combined_approx.sum()
            if mode == "both"
            else group.wire_tokens_unique_approx.sum()
        )
        records.append(
            {
                "mode": mode,
                "unique_requests": int(requests),
                "input_tokens_approx": int(tokens),
                "cost_usd": None
                if cfg["cost"]["input_price_per_million"] is None
                else tokens * cfg["cost"]["input_price_per_million"] / 1e6,
            }
        )
    return pd.DataFrame(records)


def throughput_table(requests, tokens, cfg):
    review = cfg["throughput_review"]
    tps = review["account_input_tokens_per_second"]
    rps = review["account_requests_per_second"]
    from decisionlift.core.utils.config import load_yaml

    bound = load_yaml("0/jev_smoke")["documented_request_context_tokens"]
    return pd.DataFrame(
        [
            {
                "scenario": label,
                "requests_per_second": request_rate,
                "input_tokens_per_second": token_rate,
                "request_bound_hours": requests / request_rate / 3600,
                "estimated_token_bound_hours": tokens / token_rate / 3600,
                "ideal_minimum_hours": max(requests / request_rate, tokens / token_rate) / 3600,
                "current_dispatcher_minimum_hours": requests
                * max(1 / request_rate, bound / token_rate)
                / 3600,
                "limitation": "Latency, workers, failures and other account traffic add time; token estimate is not exact",
            }
            for label, request_rate, token_rate in (
                ("Current owner-confirmed account", rps, tps),
                ("Hypothetical double RPS only", rps * 2, tps),
                ("Hypothetical 10x TPS only", rps, tps * 10),
            )
        ]
    )

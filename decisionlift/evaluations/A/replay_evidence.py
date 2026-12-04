"""Compare fresh A2 references with the actual extraction that supplied Group B."""

import json
import math
import re
import sqlite3
import zlib
from collections import Counter
from contextlib import closing

import numpy as np

from decisionlift.core.utils import paths
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.serialization import digest
from decisionlift.features.stores.inputs import prepared_request


def _readonly(path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


def identified_changes(old, new):
    """Only implementation fingerprints and a verified relocation may differ."""
    a, b = (dict(s["request_configuration"]) for s in (old, new))
    if ({k: v for k, v in old.items() if k != "request_configuration"}
            != {k: v for k, v in new.items() if k != "request_configuration"}):
        raise ValueError("Replay differs from the extracted model, version or question mapping")
    changes = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    for key in changes:
        if key in {"counter_id", "inference_adapter_sha256", "additional_runtime_sha256"}:
            if not all(re.fullmatch(r"[0-9a-f]{64}", str(x.get(key))) for x in (a, b)):
                raise ValueError("Missing replay implementation identity")
        elif key == "execution_container":
            containers = [dict(x[key]) for x in (a, b)]
            relocations = [dict(c.pop("relocation")) for c in containers]
            for c, r in zip(containers, relocations, strict=True):
                del c["container_id"], r["destination"]
                c["files"] = dict(c["files"])
                del c["files"]["share/conf.yaml"]
            if (containers[0] != containers[1] or relocations[0] != relocations[1]
                    or not relocations[0].get("source_container_id")):
                raise ValueError("Replay container changed beyond its relocation")
        else:
            raise ValueError(f"Unqualified change in extraction setting {key}")
    return changes


class Archive:
    def __init__(self, stack, dataset, bank, current):
        from decisionlift.evaluations.common.qualification import decision_selector

        provider = current["provider"]
        selector = decision_selector(load_yaml("B1"), provider, dataset)
        self.db = stack.enter_context(_readonly(paths.dataset_cache_path(dataset)))
        matches = [i for raw, in self.db.execute("SELECT manifest_json FROM feature_artifacts")
                   if (i := json.loads(raw)["identity"]).get("representation") == "per_column"
                   and all(i.get(k) == v for k, v in selector.items())]
        if len(matches) != 1 or self.db.execute("SELECT dataset_id FROM dataset_identity").fetchall() != [(dataset,)]:
            raise ValueError("Expected one selected historical extraction in this dataset store")
        self.settings = {k: matches[0][k] for k in current}
        self.fingerprint = digest(self.settings)
        if self.fingerprint != selector["settings_sha256"]:
            raise ValueError("Archived settings differ from the selected feature artifact")
        self.changes = identified_changes(self.settings, current)
        self.tokens = None
        if "counter_id" in self.changes:
            for path in paths.token_audit_dir().glob(provider + "_*.sqlite3"):
                if not re.fullmatch(re.escape(provider) + r"_[0-9a-f]{64}", path.stem):
                    continue
                db = stack.enter_context(_readonly(path))
                recipe = json.loads(db.execute("SELECT recipe_json FROM identity WHERE id=1").fetchone()[0])
                if (recipe["provider"] == provider and digest(recipe) == path.stem[len(provider) + 1:]
                        and recipe["counter"]["counter_id"] == self.settings["request_configuration"]["counter_id"]
                        and any(i["dataset_id"] == dataset and i["input_set_id"] == bank for i in recipe["inputs"])):
                    self.tokens = db
                    break
            if self.tokens is None:
                raise ValueError("No historical token-ID audit for this extractor and question bank")

    def compare(self, record, trial):
        from decisionlift.evaluations.A.robustness import readout

        request = prepared_request(record, settings=self.settings, provenance={})
        row = self.db.execute("SELECT payload_json,settings_json,response_json FROM responses "
                              "WHERE request_key=? AND kind='verified_response'", (request.cache_key,)).fetchone()
        if row is None or json.loads(row[0]) != record["payload"] or json.loads(row[1]) != self.settings:
            raise ValueError("Missing or inconsistent historical response for this unchanged request")
        response = json.loads(row[2])
        if response["usage"]["input_tokens"] != trial["input_tokens"]:
            raise ValueError("Unchanged request uses a different native token count")
        if self.tokens is not None:
            row = self.tokens.execute("SELECT prepared_sha256,content FROM prepared_tokens WHERE payload_sha256=?",
                                      (record["payload_sha256"],)).fetchone()
            if not row:
                raise ValueError("Missing historical prepared tokens")
            native = json.loads(zlib.decompress(row[1]))
            if digest(native) != row[0] or digest(native["ids"]) != trial["native"]:
                raise ValueError("Original native token IDs differ from the extraction audit")
        a, b = np.asarray(readout(request, response, "original")), np.asarray(trial["probabilities"])
        if a.shape != b.shape or not np.isfinite(b).all():
            raise ValueError("Unchanged request returned a different or invalid probability vector")
        return float(np.max(np.abs(a - b)))


def native_pilot_matches(report, extraction, tolerance):
    """Both native dispatch routes need an observed reference and every planned intervention."""
    from decisionlift.evaluations.A import replay_batches

    design = report["design"]
    sample = {int(k): v for k, v in report.get("sample", {}).items()}
    if (design.get("purpose") or not sample or design.get("sample") != digest(sample)
            or design.get("observability") != "tokenizer_input"
            or digest(report.get("decision_settings")) != design.get("settings")):
        return False
    replay_batches.verify_receipt(report)
    planned = Counter(v for row in sample.values() for v in row["variants"])
    measured = Counter()
    for row in report.get("counts", []):
        if row.get("status") != "measured" or type(row.get("count")) is not int or row["count"] < 1:
            return False
        measured[row["variant"]] += row["count"]
    bridge = report.get("extraction_comparison") or {}
    difference = bridge.get("max_abs_difference")
    return (planned == measured and planned["original"] == len(sample)
            and bridge.get("extraction_settings") == extraction and bridge.get("passed") is True
            and type(bridge.get("checked")) is int and bridge["checked"] == len(sample)
            and type(difference) in (float, int) and math.isfinite(difference)
            and 0 <= difference <= tolerance)


def approved_pilots(approval_file, provider, design, expected, old_settings):
    """Bind approval to all three complete native pilots, including the actual old/new pair."""
    from decisionlift.core.utils.acceptance import evidence_path, reviewed_acceptance

    approval = reviewed_acceptance(approval_file, stage="A0")
    covered, originals = set(), set()
    for item in approval["evidence"]:
        report = json.loads(evidence_path(approval_file, item).read_text(encoding="utf-8"))
        tested = report.get("design", {})
        ds = tested.get("dataset")
        if ds not in expected or tested.get("provider") != provider:
            continue
        if (tested.get("pilot") is not True or report.get("completed") is not True
                or any(tested.get(k) != design[k] for k in ("settings", "config", "experiment_code"))
                or (tested.get("source"), tested.get("wording")) != expected[ds][:2]
                or not native_pilot_matches(report, expected[ds][2], design["parity_tolerance"])):
            raise ValueError(f"Reviewed A0 pilot does not qualify the current replay on {ds}")
        covered.add(ds)
        originals.add(expected[ds][2])
    if covered != set(expected) or old_settings not in originals:
        raise ValueError("Require three reviewed native pilots covering the selected historical settings")


def qualifying_inputs(provider):
    from decisionlift.evaluations.A.robustness import catalogue
    from decisionlift.evaluations.common.qualification import decision_selector
    from decisionlift.features.stores.inputs import _read_set

    wording, selectors = catalogue(), load_yaml("B1")
    expected = {}
    for ds in load_yaml("A2")["qualifying_datasets"]:
        with _readonly(paths.dataset_question_path(ds)) as db:
            identity, _, _, _ = _read_set(db, None)
        expected[ds] = (identity, digest(wording[ds]), decision_selector(selectors, provider, ds)["settings_sha256"])
    return expected

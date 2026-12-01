"""Compute-time ledger from Slurm accounting: GPU-hours and CPU core-hours per stage.

Only compute time is reported (no token or API prices). Every terminal JEVPFN job is
counted once; failed, cancelled and timed-out attempts are kept separately so the paper
can report both the successful cost and the total spent. Run on a VSC login node:

    python -m src.cluster.compute_ledger --since 2026-10-01 --output PATH.json
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
from collections import defaultdict
from pathlib import Path

FIELDS = ("JobIDRaw", "JobName", "State", "ElapsedRaw", "AllocTRES", "Partition", "Start",
          "End", "Cluster", "SubmitLine")
# Job name -> stage. Names come from scripts/slurm/*.slurm and the dispatcher.
STAGES = (
    ("jevpfn-features", "decision_feature_creation"),
    ("jevpfn-scratch-release", "decision_feature_creation"),
    ("jevpfn-exp0-stage-gpfs", "decision_feature_creation"),
    ("jevpfn-feature-recovery-qa", "decision_feature_creation"),
    ("jevpfn-embeddings", "frozen_embedding_creation"),
    ("jevpfn-exp0-encoder-stage", "frozen_embedding_creation"),
    ("jevpfn-prepare-pca", "fold_pca"),
    ("jevpfn-tar-pca", "tar"),
    ("jevpfn-tar", "tar"),
    ("jevpfn-benchmark", "benchmark"),
    ("jevpfn-A", "label_free_studies"),  # A0 pilots and A1-A3 exports (26-11-2026 onwards)
    ("jevpfn-rq1", "label_free_studies"),  # Job names of Group A jobs before 26-11-2026.
    ("jevpfn-0b-replay", "label_free_studies"),
    ("jevpfn-exp0", "qualification"),
    ("jevpfn-control", "infrastructure"),
    ("jevpfn-container", "infrastructure"),
    ("jevpfn-migration", "infrastructure"),
    ("jevpfn-input-install", "infrastructure"),
    ("jevpfn-stage-tabstar", "infrastructure"),
    # Added 23-11-2026: Group B/C jobs previously fell through to "other".
    ("jevpfn-prepare-probe", "label_trained_classifier"),
    ("jevpfn-c1-hidden", "strands_hidden_states"),
    ("jevpfn-c0-pilot", "strands_qualification"),
    ("jevpfn-c0-hidden", "strands_qualification"),
    ("jevpfn-c2-adaptation", "strands_adaptation"),
    ("jevpfn-c2-finalize", "strands_adaptation"),
    ("jevpfn-c0-adapt", "strands_qualification"),
    ("jevpfn-group-b-export", "result_export"),
    ("jevpfn-group-c-export", "result_export"),
)
#: The study each stage serves, for per-experiment compute in the study audit.
STAGE_STUDY = {
    "decision_feature_creation": "Feature creation", "frozen_embedding_creation": "Feature creation",
    "qualification": "0 and B0 qualification", "infrastructure": "Infrastructure",
    "fold_pca": "B2 frozen embeddings", "tar": "B3 TAR",
    "label_trained_classifier": "B3 label-trained classifier", "benchmark": "Group B/C benchmark fits",
    "label_free_studies": "Group A", "strands_hidden_states": "C1 hidden states",
    "strands_qualification": "C0 Strands qualification", "strands_adaptation": "C2 adaptation", "result_export": "Result exports", "other": "Other",
}
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY",
            "PREEMPTED", "BOOT_FAIL", "DEADLINE"}


def stage_of(name: str) -> str | None:
    if not name.startswith("jevpfn"):
        return None
    return next((stage for prefix, stage in STAGES if name.lower().startswith(prefix.lower())), "other")


def _tres(value: str, key: str) -> int:
    match = re.search(rf"(?:^|,){re.escape(key)}=(\d+)", value or "")
    return int(match.group(1)) if match else 0


def _feature_job(submit_line: str) -> tuple[str | None, str | None]:
    """The extractor script takes the provider first and an optional dataset fourth."""
    try:
        tokens = shlex.split(submit_line or "")
    except ValueError:
        return None, None
    for i, token in enumerate(tokens):
        if token.rsplit("/", 1)[-1] == "feature_creation.slurm" and i + 1 < len(tokens):
            return tokens[i + 1], (tokens[i + 4] or None) if i + 4 < len(tokens) else None
    return None, None


def parse_sacct(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        parts = line.split("|")
        if len(parts) < len(FIELDS):
            continue
        # SubmitLine is last and may itself contain "|".
        record = dict(zip(FIELDS[:-1], parts[: len(FIELDS) - 1], strict=True))
        record["SubmitLine"] = "|".join(parts[len(FIELDS) - 1:])
        stage = stage_of(record["JobName"])
        if stage in {"strands_adaptation", "strands_hidden_states"}:
            try:
                tokens = shlex.split(record["SubmitLine"])
            except ValueError:
                tokens = []
            for index, token in enumerate(tokens):
                script, args = Path(token).name, tokens[index + 1:]
                if ((script in {"C2_adaptation.slurm", "C2_finalize.slurm"} and args
                     and args[0] in {"pilot", "wine-stress"})
                        or (script == "C1_strands_hidden.slurm" and len(args) >= 4 and args[3] == "pilot")):
                    stage = "strands_qualification"
                    break
        state = record["State"].split(" ")[0]
        if stage is None or state not in TERMINAL or not record["ElapsedRaw"].isdigit():
            continue
        seconds = int(record["ElapsedRaw"])
        gpus = _tres(record["AllocTRES"], "gres/gpu")
        cpus = _tres(record["AllocTRES"], "cpu")
        provider, dataset = _feature_job(record["SubmitLine"]) if stage == "decision_feature_creation" else (None, None)
        rows.append({
            "job_id": record["JobIDRaw"], "cluster": record["Cluster"], "job_name": record["JobName"],
            "stage": stage, "state": state, "partition": record["Partition"],
            "decision_model": provider, "dataset_id": dataset,
            "elapsed_seconds": seconds, "gpus": gpus, "cpus": cpus,
            "gpu_hours": seconds * gpus / 3600, "cpu_core_hours": seconds * cpus / 3600,
            "start": record["Start"], "end": record["End"],
        })
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    """Totals per stage and decision model; successful and all-attempt compute separately."""
    totals = defaultdict(lambda: {"jobs": 0, "successful_jobs": 0, "gpu_hours": 0.0,
                                  "cpu_core_hours": 0.0, "successful_gpu_hours": 0.0,
                                  "successful_cpu_core_hours": 0.0})
    for row in rows:
        item = totals[(row["stage"], row["decision_model"] or "")]
        ok = row["state"] == "COMPLETED"
        item["jobs"] += 1
        item["successful_jobs"] += ok
        for unit in ("gpu_hours", "cpu_core_hours"):
            item[unit] += row[unit]
            item["successful_" + unit] += row[unit] if ok else 0.0
    return [{"stage": stage, "decision_model": model or None, **values}
            for (stage, model), values in sorted(totals.items())]


def collect(since: str, clusters=("mindwell", "wice")) -> list[dict]:
    rows = []
    for cluster in clusters:
        text = subprocess.check_output(
            ["sacct", f"--clusters={cluster}", "--allocations", "--noheader", "--parsable2",
             f"--starttime={since}", "--format=" + ",".join(FIELDS)],
            text=True, timeout=300,
        )
        rows += parse_sacct(text)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", required=True, help="Earliest job start, e.g. 2026-10-01")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = collect(args.since)
    from src.utils.serialization import write_json

    write_json(args.output, {"schema": "jevpfn.compute-ledger.v2", "since": args.since,
                             "units": "elapsed wall-clock x allocated GPUs or CPU cores",
                             "summary": summarize(rows), "jobs": rows})
    print(json.dumps({"jobs": len(rows), "output": str(args.output)}))


if __name__ == "__main__":
    main()

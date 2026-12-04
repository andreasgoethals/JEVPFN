"""Bounded open-weight feature creation after reviewed Experiment 0; preview by default.

Each GPU allocation handles one dataset. The scheduling configuration sets both the
per-provider job limit and the number of resident workspaces. Workspace leases, quota
checks and publication protect the cached responses. Jev and predictive benchmarks are excluded.
Explicit --provider selections use their own receipt and exclude encoder jobs;
they never extend or overwrite the historical full-campaign receipt.
"""

import argparse
import copy
import json
import os
import re
import subprocess
import time
from contextlib import nullcontext

from decisionlift.core import registry
from decisionlift.core.registry import load_catalog, selected_entries
from decisionlift.core.utils import paths
from decisionlift.core.utils.acceptance import reviewed_acceptance
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.locking import file_lock
from decisionlift.core.utils.serialization import digest, write_json
from decisionlift.features.catalog import SELF_HOSTED
from decisionlift.platform.vsc.experiment_zero import scheduler_state
from decisionlift.platform.vsc.freeze import check_if_present, runtime_pins
from decisionlift.platform.vsc.job_graph import SubmissionDeferred, advance
from decisionlift.platform.vsc.maintenance import require_idle_vsc
from decisionlift.platform.vsc.scheduling import cpu_cluster, gpu_profile, project_export
from decisionlift.platform.vsc.workspace_graph import add_releases


def capacity_rejection(stdout, stderr):
    """Only named submission ceilings prove that sbatch accepted no allocation."""
    return not (stdout or "").strip() and any(
        code in (stderr or "")
        for code in (
            "QOSMaxSubmitJobPerUserLimit",
            "QOSMaxSubmitJobPerAccountLimit",
            "AssocMaxSubmitJobLimit",
        )
    )


def selected_providers(providers=None):
    """Canonicalize an explicit scope without changing the default historical order."""
    if providers is None:
        return tuple(SELF_HOSTED)
    if isinstance(providers, str):
        raise ValueError("Provider scope must be a nonempty sequence of selected providers")
    requested = tuple(providers)
    if not requested or any(p not in SELF_HOSTED for p in requested):
        raise ValueError("Provider scope must contain selected open-weight providers")
    return tuple(p for p in SELF_HOSTED if p in requested)


def campaign_receipt(providers=None):
    selected = selected_providers(providers)
    suffix = "" if providers is None else "_" + "-".join(selected)
    return paths.manifests_dir("feature_creation") / f"open_weight_campaign{suffix}.json"


def plan(providers=None):
    selected = selected_providers(providers)
    profile = gpu_profile()
    root = profile["durable_root"]
    export = project_export(root)
    ids = [e["id"] for e in selected_entries(load_catalog(), load_yaml("feature_creation"))]
    steps = []
    for provider in selected:
        native = gpu_profile(runtime=provider)["staging_root"]
        steps.append(
            dict(
                name=provider + "_scratch",
                cluster=cpu_cluster(),
                depends_on=[],
                command=[
                    "sbatch",
                    "--parsable",
                    export,
                    "--clusters=" + cpu_cluster(),
                    "--partition=" + ("batch_graniterapids" if cpu_cluster() == "mindwell" else "batch"),
                    "scripts/slurm/0_scratch_stage.slurm",
                    provider,
                ],
            )
        )
        for dataset in ids:
            large = registry.decision_model(provider).resources.large
            steps.append(
                dict(
                    name=provider + "_" + dataset,
                    cluster="mindwell",
                    pool=provider,
                    depends_on=[provider + "_scratch"],
                    command=[
                        "sbatch",
                        "--parsable",
                        export,
                        "--clusters=mindwell",
                        "--partition=gpu_b200",
                        "--time=2-00:00:00",
                        "--cpus-per-task=14" if large else "--cpus-per-task=4",
                        "scripts/slurm/feature_creation.slurm",
                        provider,
                        provider,
                        native,
                        dataset,
                    ],
                )
            )
        if provider == "cloudflare" and providers is None:
            for encoder in load_yaml("feature_creation/embedding_models")["models"]:
                steps.append(
                    dict(
                        name="embeddings_" + encoder,
                        cluster="mindwell",
                        pool="gpu",
                        depends_on=[provider + "_scratch"],
                        command=[
                            "sbatch",
                            "--parsable",
                            export,
                            "--clusters=mindwell",
                            "scripts/slurm/embedding_creation.slurm",
                            encoder,
                            provider,
                            native,
                        ],
                    )
                )
    return add_releases(steps, command_style=True)


def run(*, execute=False, recover=False, reviewed_by=None, providers=None):
    selected = selected_providers(providers)
    steps = plan() if providers is None else plan(selected)
    receipt = campaign_receipt(providers)
    if not execute:
        settings = load_yaml("0/scheduling")
        return dict(
            status="preview",
            providers=list(selected),
            receipt=str(receipt),
            decision_datasets=sum(s.get("pool") in selected for s in steps),
            encoders=sum(s["name"].startswith("embeddings_") for s in steps),
            max_resident_workspaces=settings["max_resident_workspaces"],
            decision_gpu_jobs_per_runtime=settings.get("feature_jobs_per_provider", 2),
            steps=steps,
        )
    if not paths.on_vsc() or os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run the open-weight campaign on VSC")
    frozen = check_if_present()
    if not frozen["frozen"]:
        raise ValueError("Freeze accepted extraction configuration before starting")
    cfg = load_yaml("0/self_hosted")
    if cfg["full_feature_creation_enabled"] is not True:
        raise ValueError("Full extraction is disabled")
    for provider in selected:
        reviewed_acceptance(
            cfg["accepted_before_extraction_manifests"].get(provider), stage="before_extraction",
            **({"expected": {"provider": provider}} if providers is not None else {}),
        )
    for encoder in (load_yaml("feature_creation/embedding_models")["models"] if providers is None else ()):
        from decisionlift.features.extraction.text_embeddings import encoder_config

        if encoder_config(encoder)["enabled"] is not True:
            raise ValueError("Enable the reviewed encoder configuration first")
    settings = load_yaml("0/scheduling")
    settings["test_pool_limits"] = {**settings["test_pool_limits"], **dict.fromkeys(selected, settings.get("feature_jobs_per_provider", 2))}
    identity = digest(
        dict(frozen=frozen, runtime_pins=runtime_pins(), steps=steps, settings=settings)
    )
    if receipt.exists():
        report = json.loads(receipt.read_text())
        if recover:
            if not reviewed_by or not reviewed_by.strip():
                raise ValueError("Recovery requires a named reviewer")
            require_idle_vsc()
            old_steps = report["steps"]
            if len(old_steps) != len(steps) or any(
                any(old.get(k) != new.get(k) for k in ("name", "cluster", "command"))
                for old, new in zip(old_steps, steps, strict=True)
            ):
                raise ValueError("Recovery cannot change the campaign plan")
            # Reconcile every known ID before allowing any new submission.
            for step in old_steps:
                if step.get("job_id"):
                    result = scheduler_state(step["job_id"], cluster=step["cluster"])
                    if result is None:
                        raise ValueError("Recovery requires terminal accounting for every job")
                    step.update(scheduler_state=result[0], exit_code=result[1],
                                status="completed" if result == ("COMPLETED", "0:0") else "failed")
                elif step.get("status") == "starting":
                    diagnostic = step.get("submission_diagnostics", {})
                    if diagnostic.get("error_type") != "CalledProcessError" or not capacity_rejection(
                        diagnostic.get("stdout"), diagnostic.get("stderr")
                    ):
                        raise ValueError("Unresolved ambiguous submission; recovery refused")
            from datetime import UTC, datetime

            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            previous = receipt.parent / "recovery_history" / f"campaign_{stamp}_{report['identity'][:12]}.json"
            write_json(previous, report)
            templates = copy.deepcopy(steps)
            for step in steps:
                old = next(s for s in old_steps if s["name"] == step["name"])
                if old.get("status") == "completed":
                    step.update(old)
                elif old.get("job_id") or old.get("submission_diagnostics"):
                    step["previous_attempt"] = old
            if providers is not None:
                # A terminal release can publish partial work and retire its scratch
                # workspace. Retrying a failed consumer must stage a new working set.
                for stage in steps:
                    runtime = stage.get("workspace_stage")
                    if not runtime:
                        continue
                    release = next(s for s in steps if s.get("workspace_release") == runtime)
                    consumers = [s for s in steps if stage["name"] in s.get("depends_on", [])]
                    if release.get("status") == "completed" and any(
                        s.get("status") != "completed" for s in consumers
                    ):
                        for step in (stage, release):
                            previous_attempt = copy.deepcopy(step)
                            template = next(s for s in templates if s["name"] == step["name"])
                            step.clear()
                            step.update(template, previous_attempt=previous_attempt)
            report = dict(identity=identity, steps=steps, recovery={
                "reviewed_by": reviewed_by.strip(), "previous_receipt": str(previous),
                "created_utc": datetime.now(UTC).isoformat(),
                "meaning": "Operational recovery; successful jobs reused, cached responses retained",
            })
            write_json(receipt, report)
        if report["identity"] != identity or any(
            s.get("status") == "starting" for s in report["steps"]
        ):
            raise ValueError("Campaign changed or submission is ambiguous; inspect before retrying")
        steps = report["steps"]
    else:
        if recover:
            raise ValueError("Recovery requires an existing campaign receipt")
        require_idle_vsc()
        report = dict(identity=identity, steps=steps)
    if providers is not None:
        report["provider_scope"] = list(selected)
    for phase in ("0", "feature_creation"):
        paths.logs_dir(phase).mkdir(parents=True, exist_ok=True)

    def save():
        write_json(receipt, report)

    def submit(step):
        step["status"] = "starting"
        save()
        try:
            result = subprocess.run(
                step["command"], cwd=paths.REPO_ROOT, capture_output=True,
                text=True, timeout=60, check=True,
            )
        except (subprocess.SubprocessError, OSError) as exc:
            step["submission_diagnostics"] = {
                "error_type": type(exc).__name__,
                **{key: str(getattr(exc, key, None) or "")[-4096:] for key in ("stdout", "stderr")},
            }
            diagnostic = step["submission_diagnostics"]
            if isinstance(exc, subprocess.CalledProcessError) and capacity_rejection(
                diagnostic["stdout"], diagnostic["stderr"]
            ):
                step["status"] = "pending"
                save()
                raise SubmissionDeferred("Account submission ceiling reached; retry next poll") from exc
            save()  # An uncertain submission stays 'starting'; never resubmit it blindly.
            raise
        step["submission_diagnostics"] = {
            key: str(getattr(result, key, None) or "")[-4096:] for key in ("stdout", "stderr")
        }
        save()
        value = result.stdout.strip()
        if not re.fullmatch(r"[0-9]+(?:;" + step["cluster"] + r")?", value):
            raise ValueError("Ambiguous sbatch receipt; inspect accounting")
        step.update(job_id=value.split(";")[0], status="submitted")
        save()

    report["summary"] = advance(
        steps, settings=settings, state=scheduler_state, submit=submit, save=save
    )
    report["status"] = (
        (
            "completed_requires_feature_validation"
            if not report["summary"]["failures"]
            else "completed_with_failures"
        )
        if report["summary"]["all_terminal"]
        else "running"
    )
    save()
    return dict(status=report["status"], **report["summary"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--recover", action="store_true",
                        help="Review terminal attempts and reuse successes across an operational repair")
    parser.add_argument("--reviewed-by")
    parser.add_argument("--provider", action="append", choices=SELF_HOSTED,
                        help="Run only named providers in a separate campaign receipt; excludes encoders")
    args = parser.parse_args()
    if args.watch and not args.execute:
        parser.error("--watch requires --execute")
    if args.recover and (not args.execute or not args.reviewed_by):
        parser.error("--recover requires --execute and --reviewed-by")
    if not args.execute:
        print(json.dumps(run(providers=args.provider)))
        return 0
    # The expanded original controller holds this lock for its whole lifetime.
    # A new scoped campaign cannot race its next admission during an idle queue gap.
    controller_lock = (
        file_lock(paths.manifests_dir("feature_creation") / ".parallel-controller.lock", timeout=1)
        if args.provider is not None else nullcontext()
    )
    with controller_lock:
        while True:
            with file_lock(paths.manifests_dir("feature_creation") / ".campaign.lock", timeout=1):
                report = run(execute=args.execute, recover=args.recover,
                             reviewed_by=args.reviewed_by, providers=args.provider)
            args.recover = False
            print(json.dumps(report), flush=True)
            if not args.watch or report["status"] != "running":
                return int(report["status"] == "completed_with_failures")
            time.sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())

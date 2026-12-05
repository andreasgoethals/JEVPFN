"""Seal and verify the CPU control image; bootstrap verification uses only stdlib.

Run this file directly with the host Python when activating the image. Imports of
project dependencies are deliberately confined to build/acceptance operations.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

MARKER = "_JEVPFN_CONTAINER.json"
LEAF = "control-v1"
HOST_VIEW = Path("/DECISIONLIFT_CONTROL_HOST")


def host_view(folder):
    """Use the read-only unmasked bind while running inside this image."""
    image = os.environ.get("DECISIONLIFT_CONTROL_IMAGE")
    if image and Path(folder).resolve() == Path(image).resolve() and HOST_VIEW.is_dir():
        return HOST_VIEW
    return Path(folder)


def child_environment():
    """Do not leak a parent image's Conda stack or automatic binds into a child image."""
    result = dict(os.environ)
    for key in list(result):
        if key.startswith(("CONDA_", "_CONDA_")) or key in {
            "_CE_M",
            "_CE_CONDA",
            "APPTAINER_BIND",
            "SINGULARITY_BIND",
        }:
            result.pop(key)
    return result


def child_command(command):
    """Reuse the current CPU interpreter rather than nesting the same CPU image again."""
    result = list(command)
    image = os.environ.get("DECISIONLIFT_CONTROL_IMAGE")
    if image and result and Path(result[0]) == Path(image) / "bin/python":
        result[0] = sys.executable
    return result


def host_step_command(command):
    """Probe an original model wrapper through the allocation's host, outside this image.

    New model images have not yet been relocated/resealed for nested execution.
    An explicit overlapping Slurm step starts their unchanged wrapper on the host;
    it never requests a new allocation or runs a build probe on a login node.
    """
    import socket

    result = list(command)
    image = os.environ.get("DECISIONLIFT_CONTROL_IMAGE")
    if (not image or Path(sys.executable) != Path(image) / "bin/python"
            or not result or Path(result[0]) == Path(image) / "bin/python"):
        return result
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Model-image probes from the CPU controller require a Slurm allocation")
    cores = os.environ.get("SLURM_CPUS_PER_TASK", "1")
    if not cores.isdecimal() or int(cores) < 1:
        raise ValueError("Invalid CPU budget for the model-image probe")
    return ["srun", "--overlap", "--exact", "--nodes=1", "--ntasks=1",
            "--cpus-per-task=" + cores, "--export=ALL",
            "--nodelist=" + os.environ.get("SLURMD_NODENAME", socket.gethostname()), *result]


def nested_model_probe(root):
    import shutil
    import tempfile

    from decisionlift.platform.vsc.containers import relocate

    source = root / "containers/blackwell-cu130/cloudflare"
    with tempfile.TemporaryDirectory(
        prefix="decisionlift-control-launch-", dir=os.environ[
            "VSC_SCRATCH_GPFS1" if os.environ.get("SLURM_CLUSTER_NAME") == "mindwell"
            else "VSC_SCRATCH_LUSTRE1"]
    ) as temp:
        target = Path(temp) / "cloudflare"
        shutil.copytree(source, target, symlinks=True)
        relocate(source, target)
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "decisionlift.platform.vsc.monitor",
                "--",
                str(target / "bin/python"),
                "-I",
                "-c",
                "import sys; assert sys.version_info[:2]==(3,12); print('NESTED_IMAGE_PASSED')",
            ],
            env=child_environment(),
            text=True,
            capture_output=True,
            timeout=120,
            check=False,
        )


def integration_test():
    from decisionlift.core.utils import paths
    from decisionlift.core.utils.serialization import write_json

    image = Path(os.environ["DECISIONLIFT_CONTROL_IMAGE"])
    cluster = os.environ["SLURM_CLUSTER_NAME"]
    manifest = verify(image)
    root = Path(os.environ["DECISIONLIFT_STAGING_ROOT"]) / "DecisionLift"
    commands = [
        [
            "sbatch",
            "--test-only",
            "--clusters=" + cluster,
            "--account=lp_verbekelab",
            "--partition=" + ("batch_graniterapids" if cluster == "mindwell" else "batch"),
            "--time=00:01:00",
            "--cpus-per-task=1",
            "--mem=1000M",
            "--wrap=true",
        ],
        [
            "sacct",
            "--clusters=" + cluster,
            "-j",
            os.environ["SLURM_JOB_ID"],
            "--noheader",
            "--format=JobID,State",
        ],
        [
            sys.executable,
            "-m",
            "decisionlift.platform.vsc.monitor",
            "--",
            str(root / "containers/blackwell-cu130/cloudflare/bin/python"),
            "-I",
            "-c",
            "import sys; assert sys.version_info[:2]==(3,12); print('NESTED_IMAGE_PASSED')",
        ],
        [sys.executable, "-I", "-c",
         "from decisionlift.platform.vsc.containers import probe; import sys; print(probe(sys.argv[1]))",
         str(root / "containers/blackwell-cu130/cloudflare/bin/python")],
    ]
    results = []
    for command in commands:
        run = (
            nested_model_probe(root)
            if "decisionlift.platform.vsc.monitor" in command
            else subprocess.run(
                command,
                env=child_environment(),
                text=True,
                capture_output=True,
                timeout=120,
                check=False,
            )
        )
        results.append(
            dict(
                command=run.args,
                returncode=run.returncode,
                stdout=run.stdout[-4000:],
                stderr=run.stderr[-2000:],
            )
        )
    result = dict(
        status="control_integration_passed"
        if all(r["returncode"] == 0 for r in results)
        else "control_integration_failed",
        container_id=manifest["container_id"],
        job_id=os.environ["SLURM_JOB_ID"],
        checks=results,
    )
    write_json(
        paths.manifests_dir("0")
        / "before_extraction"
        / ("control_" + os.environ["SLURM_JOB_ID"] + ".json"),
        result,
    )
    print(json.dumps(result, indent=2), flush=True)
    if result["status"] != "control_integration_passed":
        raise RuntimeError("Control integration failed; complete command diagnostics were saved")
    return result


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def file_hash(path):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def image_files(folder):
    result = {}
    for path in sorted(folder.rglob("*")):
        if path.name in {MARKER, "retired_source.json"}:
            continue
        if path.is_symlink():
            result[path.relative_to(folder).as_posix()] = digest(
                {"symlink": str(Path(os.readlink(path)))}
            )
        elif path.is_file():
            result[path.relative_to(folder).as_posix()] = file_hash(path)
    return result


def verify(folder, *, active=None):
    folder = Path(folder)
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("CPU image must be a real container directory")
    manifest = json.loads((folder / MARKER).read_text(encoding="utf-8"))
    if (
        manifest.get("provider") != "control"
        or manifest.get("runtime_profile") != "cpu-control-v1"
        or manifest.get("container_id")
        != digest({k: v for k, v in manifest.items() if k != "container_id"})
        or manifest.get("files") != image_files(host_view(folder))
    ):
        raise ValueError("CPU control image differs from its sealed identity")
    if not any(name.endswith(".sqfs") for name in manifest["files"]):
        raise ValueError("CPU dependency SquashFS is missing")
    if active:
        selected = json.loads(Path(active).read_text(encoding="utf-8"))
        accepted = selected.get("container_id")
        if accepted not in {
            manifest["container_id"],
            manifest.get("relocation", {}).get("source_container_id"),
        }:
            raise ValueError("Active CPU image is different from the reviewed cutover")
    return manifest


def activate(job_id):
    from decisionlift.core.utils import paths
    from decisionlift.core.utils.serialization import write_json
    from decisionlift.platform.vsc.maintenance import require_idle_vsc

    require_idle_vsc()
    root = paths.manifests_dir("0")
    before = root / "before_extraction"
    manifest = verify(paths.checkpoints_dir().parent / "containers" / LEAF)
    reports = []
    for files, status in (
        (before.glob("control_*.json"), "control_integration_passed"),
        (root.glob("preflight_*.json"), "preflight_passed"),
        (
            (before / "storage_contracts").glob("*.json"),
            "storage_contracts_passed_requires_quota_and_backup_review",
        ),
    ):
        matches = [
            p
            for p in files
            if (d := json.loads(p.read_text(encoding="utf-8"))).get("status") == status
            and str(d.get("job_id")) == job_id
        ]
        if len(matches) != 1:
            raise ValueError(
                "Cutover requires the successful integration, CPU and storage reports from one job"
            )
        reports.append(
            dict(
                path=str(matches[0]),
                sha256=file_hash(matches[0]),
                report=json.loads(matches[0].read_text(encoding="utf-8")),
            )
        )
    integration = json.loads(Path(reports[0]["path"]).read_text())
    if integration["container_id"] != manifest["container_id"]:
        raise ValueError("Control test belongs to another image")
    target = paths.checkpoints_dir().parent / "containers/control.active.json"
    if target.exists():
        raise ValueError("A control cutover is already recorded")
    write_json(
        target,
        dict(
            container_id=manifest["container_id"],
            validation_job_id=job_id,
            evidence=reports,
            legacy_environment_preserved_at_cutover=True,
        ),
    )
    return manifest


def gpu_test():
    """Validate a native controller/model launch before retiring its old bootstrap."""
    from decisionlift.core.utils import paths
    from decisionlift.core.utils.serialization import write_json
    from decisionlift.platform.vsc.runtime_profiles import gpu_check

    image = Path(os.environ["DECISIONLIFT_CONTROL_IMAGE"])
    if os.environ.get("SLURM_CLUSTER_NAME") != "mindwell" or "gpfs" not in str(image):
        raise ValueError("Migration GPU test requires the native Mindwell working set")
    control = verify(image)
    source_id = control.get("relocation", {}).get("source_container_id")
    if not source_id:
        raise ValueError("Native controller must identify its verified durable source")
    result = dict(
        status="control_b200_passed",
        container_id=control["container_id"],
        source_container_id=source_id,
        job_id=os.environ["SLURM_JOB_ID"],
        control_image=str(image),
        model_python=sys.executable,
        gpu=gpu_check(),
    )
    write_json(
        paths.manifests_dir("0")
        / "before_extraction"
        / ("control_gpu_" + result["job_id"] + ".json"),
        result,
    )
    return result


def retire_legacy(job_id):
    """Retire only this project's recorded DATA bootstrap after live GPU verification."""
    import shutil

    from decisionlift.core.utils import paths
    from decisionlift.core.utils.serialization import write_json
    from decisionlift.platform.vsc.maintenance import reject_links, require_idle_vsc

    require_idle_vsc()
    root = paths.checkpoints_dir().parent
    manifest = verify(root / "containers" / LEAF, active=root / "containers/control.active.json")
    evidence = (
        paths.manifests_dir("0")
        / "before_extraction"
        / ("control_gpu_" + job_id + ".json")
    )
    report = json.loads(evidence.read_text(encoding="utf-8"))
    if (
        report.get("status") != "control_b200_passed"
        or report.get("job_id") != job_id
        or report.get("source_container_id") != manifest["container_id"]
        or report.get("gpu", {}).get("basic_kernel_check") != "passed"
    ):
        raise ValueError("A matching real B200 control migration test is required")
    data = Path(os.environ["VSC_DATA"]).resolve(strict=True)
    target = reject_links(data / "conda_envs/DecisionLift")
    if target.resolve() != target or not target.is_relative_to(data / "conda_envs"):
        raise ValueError("Legacy environment escaped its exact DATA destination")
    if target.exists() and not (target / "conda-meta/history").is_file():
        raise ValueError("The expected legacy Conda environment is not identifiable")
    receipt = root / "containers/control.legacy-retired.json"
    result = dict(
        status="legacy_control_retired",
        path=str(target),
        container_id=manifest["container_id"],
        gpu_evidence=report,
        preserved=["shared miniconda", "other environments", "data", "weights", "containers"],
    )
    # Acceptance is recorded outside output before deleting only the exact old prefix.
    write_json(receipt, {**result, "status": "retiring_legacy_control"})
    if target.exists():
        shutil.rmtree(target)
    write_json(receipt, result)
    return result


def seal(folder):
    from datetime import UTC, datetime

    from decisionlift.core.utils.config import load_yaml
    from decisionlift.core.utils.serialization import write_json
    from decisionlift.platform.vsc.containers import files

    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Build/seal the CPU image in a Slurm allocation")
    folder = Path(folder)
    if (folder / MARKER).exists():
        raise ValueError("A sealed CPU image cannot be overwritten")
    cfg = load_yaml("0/control_runtime")
    code = (
        "import json,sys,importlib.metadata as m; import src; "
        "print('CONTROL_RUNTIME='+json.dumps({'python':sys.version.split()[0],"
        "'source':src.__file__,'packages':{d.metadata['Name'].lower().replace('_','-'):d.version "
        "for d in m.distributions() if d.metadata['Name']}}))"
    )
    output = subprocess.check_output(
        host_step_command([str(folder / "bin/python"), "-I", "-c", code]), text=True, timeout=180
    )
    records = [
        json.loads(s.split("=", 1)[1])
        for s in output.splitlines()
        if s.startswith("CONTROL_RUNTIME=")
    ]
    if len(records) != 1:
        raise ValueError("CPU image returned no unique runtime identity")
    runtime = records[0]
    expected = {k.lower().replace("_", "-"): v for k, v in cfg["packages"].items()}
    if runtime["python"] != cfg["python"] or any(
        runtime["packages"].get(k) != v for k, v in expected.items()
    ):
        raise ValueError("CPU image does not reproduce the recorded dependency versions")
    from decisionlift.core.utils.paths import REPO_ROOT

    if Path(runtime["source"]).resolve() != (REPO_ROOT / "src/__init__.py").resolve():
        raise ValueError("CPU image imports another checkout")
    subprocess.run(host_step_command([str(folder / "bin/python"), "-m", "pip", "check"]),
                   check=True, timeout=120)
    result = dict(
        schema="jevpfn.container.v1",
        provider="control",
        runtime_profile="cpu-control-v1",
        created_utc=datetime.now(UTC).isoformat(),
        runtime=runtime,
        files=files(folder),
        wrapper_module="hpc-container-wrapper/0.4.2",
    )
    result["container_id"] = digest(result)
    write_json(folder / MARKER, result)
    return verify(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("verify", "seal", "test", "gpu-test", "activate", "retire-legacy")
    )
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--active", type=Path)
    parser.add_argument("--test-job-id")
    args = parser.parse_args()
    if args.action in {"activate", "retire-legacy"} and not args.test_job_id:
        parser.error("This action requires --test-job-id")
    result = (
        gpu_test()
        if args.action == "gpu-test"
        else retire_legacy(args.test_job_id)
        if args.action == "retire-legacy"
        else (
            activate(args.test_job_id)
            if args.action == "activate"
            else (
                integration_test()
                if args.action == "test"
                else verify(args.folder, active=args.active)
                if args.action == "verify"
                else seal(args.folder)
            )
        )
    )
    print(result["container_id"])


if __name__ == "__main__":
    main()

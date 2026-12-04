"""Executors behind `decisionlift.core.platform.executor`: Slurm on VSC, a subprocess locally.

Both only run what they are given. Submission authority, scheduling policy and receipts stay
with the callers (feature admission, benchmark job plans); an ambiguous Slurm response is an
error, never a reason to resubmit.
"""

from __future__ import annotations

import re
import subprocess
import uuid
from pathlib import Path

from decisionlift.core.utils import paths


class SlurmExecutor:
    """`sbatch --parsable` with explicit resources; returns `<job id>[;<cluster>]`."""

    name = "slurm"

    def cell_job(self, command, name):
        """Pass plugin cell arguments to the native CPU image at execution time."""
        if list(command[1:3]) != ["-m", "decisionlift"]:
            raise ValueError("A suite cell must invoke the DecisionLift CLI")
        script = paths.REPO_ROOT / "scripts" / "slurm" / "framework_cell.slurm"
        log = paths.outputs_dir() / paths.layout().entry("framework_results").path / "logs" / "%x_%j.log"
        return [str(script), *command[3:]], {"job_name": name, "output": str(log), "error": str(log)}

    def command(self, command, *, resources=None, dependencies=None):
        flags = ["sbatch", "--parsable"]
        for key, value in sorted((resources or {}).items()):
            flags.append(f"--{key.replace('_', '-')}" + ("" if value is True else f"={value}"))
        if dependencies:
            cluster = (resources or {}).get("clusters")
            ids = []
            for receipt in dependencies:
                job, _, origin = str(receipt).partition(";")
                if not re.fullmatch(r"[0-9]+(?:_[0-9]+)?", job) or (origin and origin != cluster):
                    raise ValueError(f"Expected a Slurm dependency on the selected cluster: {receipt}")
                ids.append(job)
            flags.append("--dependency=afterok:" + ":".join(ids))
        return [*flags, *command]

    def submit(self, command, *, resources=None, dependencies=None):
        for key in ("output", "error"):
            if (value := (resources or {}).get(key)) is not None:
                (paths.REPO_ROOT / Path(value)).parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(self.command(command, resources=resources, dependencies=dependencies),
                                cwd=paths.REPO_ROOT, capture_output=True, text=True, check=False)
        receipt = result.stdout.strip()
        if result.returncode != 0 or not re.fullmatch(r"\d+(;[A-Za-z0-9_-]+)?", receipt):
            raise RuntimeError("Ambiguous or failed sbatch receipt; inspect Slurm before any retry")
        return receipt


class LocalExecutor:
    """Run a command to completion on this host; returns a local run identifier."""

    name = "local"

    def submit(self, command, *, resources=None, dependencies=None):
        if dependencies:
            raise ValueError("Local execution runs commands in order; it has no dependency graph")
        subprocess.run(command, cwd=paths.REPO_ROOT, check=True)
        return f"local-{uuid.uuid4().hex}"

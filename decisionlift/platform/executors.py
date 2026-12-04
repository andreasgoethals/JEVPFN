"""Executors behind `decisionlift.core.platform.executor`: Slurm on VSC, a subprocess locally.

Both only run what they are given. Submission authority, scheduling policy and receipts stay
with the callers (feature admission, benchmark job plans); an ambiguous Slurm response is an
error, never a reason to resubmit.
"""

from __future__ import annotations

import re
import subprocess
import uuid

from decisionlift.core.utils import paths


class SlurmExecutor:
    """`sbatch --parsable` with explicit resources; returns `<job id>[;<cluster>]`."""

    name = "slurm"

    def command(self, command, *, resources=None, dependencies=None):
        flags = ["sbatch", "--parsable"]
        for key, value in sorted((resources or {}).items()):
            flags.append(f"--{key.replace('_', '-')}" + ("" if value is True else f"={value}"))
        if dependencies:
            flags.append("--dependency=afterok:" + ":".join(dependencies))
        return [*flags, *command]

    def submit(self, command, *, resources=None, dependencies=None):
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

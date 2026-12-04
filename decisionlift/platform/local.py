"""A single-machine platform: every `decisionlift.core.platform` hook without a cluster.

Select it with `DECISIONLIFT_PLATFORM=decisionlift.platform.local`. It has no storage tiers
(outputs stay under the checkout), no accelerator policy, no containers and no frozen
execution sources; commands run as local subprocesses in order. It is meant for running the
framework on a workstation or a CI runner, not for reproducing the cluster campaign.
"""

from __future__ import annotations

import contextlib
import subprocess
from pathlib import Path


def on_cluster() -> bool:
    return False


def data_root() -> Path | None:
    return None


def scratch_root() -> Path | None:
    return None


def configured_root() -> Path | None:
    return None


def check_if_present():
    return {"frozen": False, "stage": "local"}


def storage_policy_failures(cluster: str | None = None) -> list[str]:
    return []


def reject_a100_allocation():
    return None


def require_cpu_staging():
    return None


def cpu_cluster() -> str:
    return "local"


def active_identity():
    return None


def current_identity():
    """The checkout's commit (or None outside Git); no container or runtime receipt exists."""
    from decisionlift.core.utils import paths

    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=paths.REPO_ROOT,
                            capture_output=True, text=True, check=False)
    return {"platform": "local", "git_head": result.stdout.strip() or None}


def staging_environment(root):
    return contextlib.nullcontext(root)


def control_runtime_marker() -> str:
    return ".decisionlift-local-runtime"


def require_export_allocation(study: str) -> None:
    return None


def executor(kind: str = "batch"):
    """Both kinds run a local subprocess: there is no batch system on one machine."""
    from decisionlift.platform.executors import LocalExecutor

    if kind not in {"batch", "local"}:
        raise ValueError(f"Unknown executor kind: {kind}")
    return LocalExecutor()

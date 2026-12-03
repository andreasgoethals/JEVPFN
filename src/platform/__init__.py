"""The VSC (KU Leuven) hardware platform: Slurm, storage tiers, containers, staging, ledgers.

Everything hardware or cluster specific lives here. The benchmark reaches it only through
`src.benchmark.platform`, whose `HOOKS` are the functions below; another site replaces this
package (or points `DECISIONLIFT_PLATFORM` at its own) and keeps these names. This module
imports only the standard library at load time: `src.utils.paths` asks it for storage roots.
"""

from __future__ import annotations

import os
from pathlib import Path


# -- storage roots (stdlib only; paths.py calls these while importing) ---------------------
def on_cluster() -> bool:
    """True on a VSC node. `$VSC_DATA` is set by the site and by nothing else."""
    return bool(os.environ.get("VSC_DATA"))


def data_root() -> Path | None:
    """Personal DATA (backed up; the repository lives here on VSC), None off-cluster."""
    value = os.environ.get("VSC_DATA")
    return Path(value) if value else None


def scratch_root() -> Path | None:
    """Native scratch (purged after 30 days without access), None off-cluster."""
    value = os.environ.get("VSC_SCRATCH")
    return Path(value) if value else None


def configured_root() -> Path | None:
    """The selected durable PROJECT allocation (environment or ignored local file)."""
    from src.platform.storage_config import configured_root as root

    return root()


# -- execution policy ----------------------------------------------------------------------
def check_if_present():
    from src.platform import freeze

    return freeze.check_if_present()


def storage_policy_failures(cluster: str | None = None) -> list[str]:
    from src.platform import preflight

    return preflight.storage_policy_failures(cluster)


def reject_a100_allocation():
    from src.platform import scheduling

    return scheduling.reject_a100_allocation()


def require_cpu_staging():
    from src.platform import scheduling

    return scheduling.require_cpu_staging()


def cpu_cluster() -> str:
    from src.platform import scheduling

    return scheduling.cpu_cluster()


def active_identity():
    from src.platform import containers

    return containers.active_identity()


def current_identity():
    from src.platform import evidence

    return evidence.current_identity()


def staging_environment(root):
    from src.platform import scratch_stage

    return scratch_stage.staging_environment(root)


def control_runtime_marker() -> str:
    from src.platform import control_runtime

    return control_runtime.MARKER


def require_export_allocation(study: str) -> None:
    """Exports read complete PROJECT stores, so they run only inside a Mindwell CPU job."""
    from src.utils import paths

    if (
        not paths.on_vsc()
        or os.environ.get("SLURM_CLUSTER_NAME") != "mindwell"
        or not os.environ.get("SLURM_JOB_ID")
        or not paths.native_gpfs_project(paths.durable_project_override())
        or paths.staging_root() != paths.durable_project_override()
    ):
        raise RuntimeError(
            f"Build the {study} export on a Mindwell CPU allocation reading native GPFS PROJECT"
        )


def executor(kind: str = "batch"):
    """`batch`: Slurm submission (`sbatch --parsable`); `local`: a subprocess on this host."""
    from src.platform.executors import LocalExecutor, SlurmExecutor

    if kind == "batch":
        return SlurmExecutor()
    if kind == "local":
        return LocalExecutor()
    raise ValueError(f"Unknown executor kind: {kind}")

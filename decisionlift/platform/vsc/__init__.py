"""The VSC (KU Leuven) hardware platform: Slurm, storage tiers, containers, staging, ledgers.

Everything hardware or cluster specific lives here. The benchmark reaches it only through
`decisionlift.core.platform`, whose `HOOKS` are the functions below; another site replaces this
package (or points `DECISIONLIFT_PLATFORM` at its own) and keeps these names. This module
imports only the standard library at load time: `decisionlift.core.utils.paths` asks it for storage roots.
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
    from decisionlift.platform.vsc.storage_config import configured_root as root

    return root()


# -- execution policy ----------------------------------------------------------------------
#: Variable naming the frozen execution-source worktree of a job (scripts/slurm/_execution_checkout.sh).
EXECUTION_ROOT_VARIABLE = "DECISIONLIFT_EXECUTION_ROOT"


def import_origin_failure(module_file: str | None = None, *, cwd: Path | None = None,
                          environ: dict | None = None) -> str | None:
    """Why the imported `decisionlift` is not the job's own checkout (None when it is).

    The package is imported from the working directory (flat layout, no PYTHONPATH). A job
    must run the checkout it was submitted from, or the frozen execution-source worktree named
    by `DECISIONLIFT_EXECUTION_ROOT`, never a stale installed copy or another checkout.
    """
    if module_file is None:
        import decisionlift

        module_file = decisionlift.__file__
    environ = os.environ if environ is None else environ
    origin = Path(module_file).resolve().parent
    roots = [Path.cwd() if cwd is None else Path(cwd)]
    if environ.get(EXECUTION_ROOT_VARIABLE):
        roots.append(Path(environ[EXECUTION_ROOT_VARIABLE]))
    roots = [root.resolve() for root in roots]
    if any(origin == root / "decisionlift" for root in roots):
        return None
    return (f"decisionlift was imported from {origin}, not from the job checkout "
            f"({', '.join(str(r) for r in roots)}); run from the checkout or its execution source")


def require_import_origin() -> None:
    """Fail loudly when `decisionlift` does not come from the job's checkout."""
    failure = import_origin_failure()
    if failure:
        raise RuntimeError(failure)


def check_if_present():
    from decisionlift.platform.vsc import freeze

    if on_cluster():  # Every VSC job passes here before scientific work.
        require_import_origin()
    return freeze.check_if_present()


def storage_policy_failures(cluster: str | None = None) -> list[str]:
    from decisionlift.platform.vsc import preflight

    return preflight.storage_policy_failures(cluster)


def reject_a100_allocation():
    from decisionlift.platform.vsc import scheduling

    return scheduling.reject_a100_allocation()


def require_cpu_staging():
    from decisionlift.platform.vsc import scheduling

    return scheduling.require_cpu_staging()


def cpu_cluster() -> str:
    from decisionlift.platform.vsc import scheduling

    return scheduling.cpu_cluster()


def active_identity():
    from decisionlift.platform.vsc import containers

    return containers.active_identity()


def current_identity():
    from decisionlift.platform.vsc import evidence

    return evidence.current_identity()


def staging_environment(root):
    from decisionlift.platform.vsc import scratch_stage

    return scratch_stage.staging_environment(root)


def control_runtime_marker() -> str:
    from decisionlift.platform.vsc import control_runtime

    return control_runtime.MARKER


def require_export_allocation(study: str) -> None:
    """Exports read complete PROJECT stores, so they run only inside a Mindwell CPU job."""
    from decisionlift.core.utils import paths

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
    from decisionlift.platform.executors import LocalExecutor, SlurmExecutor

    if kind == "batch":
        return SlurmExecutor()
    if kind == "local":
        return LocalExecutor()
    raise ValueError(f"Unknown executor kind: {kind}")

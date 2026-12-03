"""The small interface through which the benchmark reaches hardware-specific behaviour.

The benchmark never imports a platform package. Every hook below resolves, at call time, the
platform module named by `DECISIONLIFT_PLATFORM` (default `src.platform`, the VSC
implementation; see `src.utils.paths.platform_module`). Another site supplies a package with
the same hook names: storage roots, execution-source checks, accelerator policy, container
identity and job execution. Hooks are thin so that tests can replace either side.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.utils.paths import platform_module

#: Hook names a platform package must provide (checked by tests/test_import_boundaries.py).
HOOKS = (
    "on_cluster", "data_root", "scratch_root", "configured_root",
    "check_if_present", "storage_policy_failures", "reject_a100_allocation",
    "require_cpu_staging", "cpu_cluster", "active_identity", "current_identity",
    "staging_environment", "control_runtime_marker", "require_export_allocation", "executor",
)


@runtime_checkable
class Executor(Protocol):
    """Runs one command with declared resources; returns an identifier of the submitted work."""

    name: str

    def submit(self, command: list[str], *, resources: dict | None = None,
               dependencies: list[str] | None = None) -> str: ...


def check_if_present():
    """Refuse to run when a frozen execution-source receipt exists and the checkout differs."""
    return platform_module().check_if_present()


def storage_policy_failures(cluster: str | None = None) -> list[str]:
    """Storage-tier violations for scientific I/O on this allocation (empty when compliant)."""
    return platform_module().storage_policy_failures(cluster)


def reject_a100_allocation():
    """Enforce the owner's accelerator exclusions on the current allocation."""
    return platform_module().reject_a100_allocation()


def require_cpu_staging():
    """Allow weight staging only on a connected CPU allocation."""
    return platform_module().require_cpu_staging()


def cpu_cluster() -> str:
    """The CPU cluster native to the selected durable storage."""
    return platform_module().cpu_cluster()


def active_identity():
    """The verified execution-container identity, or None outside a container."""
    return platform_module().active_identity()


def current_identity():
    """Code, configuration and runtime identity of a live hardware check."""
    return platform_module().current_identity()


def staging_environment(root):
    """Context manager directing large I/O to a native working set under `root`."""
    return platform_module().staging_environment(root)


def control_runtime_marker() -> str:
    """File name that marks a sealed CPU control runtime."""
    return platform_module().control_runtime_marker()


def require_export_allocation(study: str) -> None:
    """Exports read complete durable stores: refuse outside the platform's export allocation."""
    return platform_module().require_export_allocation(study)


def executor(kind: str = "batch") -> Executor:
    """The platform's executor (`batch` cluster submission or `local` subprocess)."""
    return platform_module().executor(kind)

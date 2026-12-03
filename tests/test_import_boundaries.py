"""The package dependency rules of the layout (config/structure.yaml v5).

`src.benchmark` is hardware independent and study independent; `src.models` are plug-ins
that implement its interfaces; `src.platform` is the one hardware-specific package; `src.A`
and `src.B` are the study's two experiment groups and never import each other. Every import
statement counts, including imports inside functions.
"""

from __future__ import annotations

import ast
import importlib

import pytest

from src.utils import paths

SRC = paths.REPO_ROOT / "src"
#: Frozen trees: inspected, never edited or linted.
FROZEN = ("benchmark/data/upstream", "models/encoders/vendor", "models/decision/runtimes/upstream")
#: Package -> top-level packages it must not import.
FORBIDDEN = {
    "benchmark": {"A", "B", "stages", "platform", "reporting"},
    "models": {"A", "B", "stages", "platform", "reporting"},
    "A": {"B", "platform"},
    "B": {"A", "platform"},
    "reporting": {"platform"},
    "platform": {"A", "B", "stages", "reporting"},
    "utils": {"A", "B", "stages", "platform", "reporting", "benchmark", "models"},
}
PACKAGES = ("A", "B", "benchmark", "models", "platform", "reporting", "stages", "utils", "jev")


def _modules():
    for path in sorted(SRC.rglob("*.py")):
        relative = path.relative_to(SRC).as_posix()
        if relative.startswith(FROZEN):
            continue
        yield relative, path


def _imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module
            yield from (f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)


def _top(module: str) -> str | None:
    parts = module.split(".")
    return parts[1] if len(parts) > 1 and parts[0] == "src" else None


def test_src_has_only_the_registered_level_one_packages():
    found = {p.name for p in SRC.iterdir() if p.is_dir() and p.name != "__pycache__"}
    assert found == set(PACKAGES)
    for name in PACKAGES:
        assert (SRC / name / "__init__.py").is_file(), name


def test_no_package_imports_across_a_forbidden_boundary():
    violations = []
    for relative, path in _modules():
        package = relative.split("/")[0]
        forbidden = FORBIDDEN.get(package, set())
        for module in set(_imports(path)):
            if _top(module) in forbidden:
                violations.append(f"src/{relative} -> {module}")
    assert not violations, "\n".join(sorted(violations))


def test_only_the_frozen_tokenizers_live_in_src_jev():
    assert sorted(p.name for p in (SRC / "jev").glob("*.py")) == [
        "__init__.py", "decision_tokenization.py", "tokenization.py"]


def test_no_module_uses_a_pre_v5_package_name():
    old = ("src.cluster", "src.evaluation", "src.visualize", "src.data.", "src.jev.")
    allowed = {"jev/__init__.py", "jev/tokenization.py", "jev/decision_tokenization.py"}
    stale = [f"src/{relative} -> {module}" for relative, path in _modules() if relative not in allowed
             for module in set(_imports(path)) if module.startswith(old)
             and not module.startswith(("src.jev.tokenization", "src.jev.decision_tokenization"))]
    assert not stale, "\n".join(sorted(stale))


def test_the_platform_provides_every_benchmark_hook():
    from src.benchmark import platform as interface

    implementation = paths.platform_module()
    missing = [name for name in interface.HOOKS if not callable(getattr(implementation, name, None))]
    assert not missing


def test_the_frozen_tokenizers_import_through_their_declared_aliases():
    from src.jev import FROZEN_IMPORTS, decision_tokenization, tokenization

    assert tokenization.semantic_question is importlib.import_module(
        "src.benchmark.questions.provider").semantic_question
    assert decision_tokenization.legacy is tokenization
    for name, target in FROZEN_IMPORTS.items():
        assert importlib.import_module(name) is importlib.import_module(target)
    # The old parent package is a shim: binding `preflight` on it must never shadow the real
    # `src.platform.preflight` (that once recursed through the storage-policy hook).
    real = importlib.import_module("src.platform.preflight")
    importlib.import_module("src.cluster.preflight")
    platform_package = importlib.import_module("src.platform")
    assert platform_package.preflight is real
    assert importlib.import_module("src.cluster") is not platform_package


@pytest.mark.parametrize("relative", [r for r, _ in _modules()])
def test_every_module_imports(relative):
    module = "src." + relative[:-3].replace("/", ".").removesuffix(".__init__")
    importlib.import_module(module)

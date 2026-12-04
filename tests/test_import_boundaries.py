"""The package dependency rules of the DecisionLift layout (config/structure.yaml v6).

    core          imports nothing else in decisionlift
    datasets      core
    models        core
    features      core
    evaluations   core, features, models (through the registry), results
                  A and B never import each other
    reporting     never models or platform
    platform      core (and the framework it schedules), never evaluations.A/B or reporting
    anything      never `study` (the paper), never `src` (except the frozen-tokenizer shim)

Every import statement counts, including imports inside functions. `ALLOWED` lists the
remaining reviewed cross-edges module by module; it may shrink, never grow silently.
"""

from __future__ import annotations

import ast
import importlib

import pytest

from decisionlift.core.utils import paths

ROOT = paths.REPO_ROOT
PACKAGE = ROOT / "decisionlift"
SRC = ROOT / "src"
#: Frozen trees: inspected, never edited or linted.
FROZEN = ("datasets/upstream/", "models/encoders/vendor/", "models/decision/runtimes/upstream/")
#: Group -> groups it may import (besides itself).
MAY_IMPORT = {
    "core": set(),
    "datasets": {"core"},
    "models": {"core"},
    "features": {"core"},
    "evaluations.common": {"core", "features", "models", "results"},
    "evaluations.gates": {"core", "features", "models", "results", "evaluations.common"},
    "evaluations.A": {"core", "features", "models", "results", "evaluations.common"},
    "evaluations.B": {"core", "features", "models", "results", "evaluations.common"},
    "evaluations": {"core"},
    "results": {"core"},
    "suites": {"core"},
    "reporting": {"core", "datasets", "features", "results", "evaluations.common",
                  "evaluations.A", "evaluations.B", "evaluations.gates", "suites"},
    "platform": {"core", "datasets", "features", "models", "results", "evaluations.common",
                 "evaluations.gates"},
    "root": {"core", "suites", "results", "reporting"},
}
#: Reviewed exceptions: (importing module or package, imported module or package).
ALLOWED = {
    # Decision-model runtimes build the frozen decision requests and stores they answer.
    ("decisionlift.models", "decisionlift.features"),
    # Model adapters reuse the shared protocol (folds, metrics, PCA settings, predictions).
    ("decisionlift.models", "decisionlift.evaluations.common"),
    # Dataset preparation helpers feed question construction and store recipes.
    ("decisionlift.features", "decisionlift.datasets.support"),
    # Extraction drives decision-model and embedder runtimes it was written for.
    ("decisionlift.features", "decisionlift.models"),
    # PCA and extraction read shared protocol constants (folds, B2 grid, admission views).
    ("decisionlift.features", "decisionlift.evaluations.common"),
    # The shared gains table reuses the A2 robustness factors (one definition of the factors);
    # B6 moderators read A1/A2 compact exports as covariates, so they live in common, not B.
    ("decisionlift.evaluations.common.gains", "decisionlift.evaluations.A"),
    ("decisionlift.evaluations.common.moderators", "decisionlift.evaluations.A"),
    # Evaluations read dataset preparation facts (field types, text reuse, dimensions).
    ("decisionlift.evaluations", "decisionlift.datasets.support"),
}
#: The only modules that may import the `src` package: the frozen-tokenizer compatibility shim.
SRC_IMPORTERS = {"decisionlift/models/decision/runtimes/frozen_tokenizers.py",
                 "src/__init__.py", "src/jev/__init__.py", "src/jev/tokenization.py",
                 "src/jev/decision_tokenization.py"}


def _modules(base=PACKAGE):
    for path in sorted(base.rglob("*.py")):
        relative = path.relative_to(base).as_posix()
        if relative.startswith(FROZEN) or "__pycache__" in relative:
            continue
        yield relative, path


def _module_name(path) -> str:
    return path.relative_to(ROOT).with_suffix("").as_posix().replace("/", ".").removesuffix(".__init__")


def _imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module
            yield from (f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)


def _group(module: str) -> str | None:
    parts = module.split(".")
    if parts[0] != "decisionlift":
        return None
    if len(parts) == 1 or parts[1] in {"cli", "__main__"}:
        return "root"
    if parts[1] == "evaluations":
        if len(parts) == 2 or parts[2] == "__init__":
            return "evaluations"
        return f"evaluations.{parts[2]}" if parts[2] in {"A", "B", "common", "gates"} else "evaluations"
    return parts[1]


def _within(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(prefix + ".")


def _is_module(name: str) -> bool:
    relative = name.replace(".", "/")
    return (ROOT / f"{relative}.py").is_file() or (ROOT / relative / "__init__.py").is_file()


def test_the_framework_has_the_registered_level_one_packages():
    found = {p.name for p in PACKAGE.iterdir() if p.is_dir() and p.name != "__pycache__"}
    assert found == {"core", "datasets", "models", "features", "evaluations", "results",
                     "reporting", "platform", "suites"}
    for name in found:
        assert (PACKAGE / name / "__init__.py").is_file(), name


def test_no_package_imports_across_a_forbidden_boundary():
    violations = []
    for _relative, path in _modules():
        source = _module_name(path)
        group = _group(source)
        for imported in set(_imports(path)):
            target = _group(imported)
            if target is None or target == group or not _is_module(imported):
                continue
            if target in MAY_IMPORT[group]:
                continue
            if imported == "decisionlift":
                continue  # the root package itself (its docstring only), e.g. for `__file__`
            if any(_within(source, a) and _within(imported, b) for a, b in ALLOWED):
                continue
            violations.append(f"{source} -> {imported}")
    assert not violations, "\n".join(sorted(violations))


def test_group_a_and_group_b_never_import_each_other():
    crossing = [f"{_module_name(p)} -> {m}" for _r, p in _modules()
                for m in set(_imports(p))
                if {_group(_module_name(p)), _group(m)} == {"evaluations.A", "evaluations.B"}]
    assert not crossing, "\n".join(sorted(crossing))


def test_core_imports_nothing_else_in_the_framework():
    bad = [f"{_module_name(p)} -> {m}" for r, p in _modules() if r.startswith("core/")
           for m in set(_imports(p)) if _group(m) not in {None, "core"}]
    assert not bad, "\n".join(sorted(bad))


def test_reporting_imports_no_models_or_platform():
    bad = [f"{_module_name(p)} -> {m}" for r, p in _modules() if r.startswith("reporting/")
           for m in set(_imports(p)) if _group(m) in {"models", "platform"}]
    assert not bad, "\n".join(sorted(bad))


def test_nothing_in_the_framework_imports_the_study():
    bad = [f"{_module_name(p)} -> {m}" for _r, p in _modules()
           for m in set(_imports(p)) if m == "study" or m.startswith("study.")]
    assert not bad, "\n".join(sorted(bad))


def test_only_the_frozen_tokenizer_shim_imports_src():
    roots = [ROOT / "decisionlift", ROOT / "study", ROOT / "src", ROOT / "tests", ROOT / "scripts"]
    bad = []
    for base in roots:
        for path in sorted(base.rglob("*.py")):
            relative = path.relative_to(ROOT).as_posix()
            if "__pycache__" in relative or relative in SRC_IMPORTERS or relative.startswith(
                    tuple(f"decisionlift/{f}" for f in FROZEN)):
                continue
            if relative == "tests/test_import_boundaries.py":
                continue  # this file checks the shim itself
            for module in set(_imports(path)):
                if module == "src" or module.startswith("src."):
                    if relative.startswith("tests/") and module.startswith("src.jev"):
                        continue  # tests exercise the frozen tokenizers through their package
                    bad.append(f"{relative} -> {module}")
    assert not bad, "\n".join(sorted(bad))


def test_src_holds_only_the_frozen_tokenizers_and_their_shim():
    found = sorted(p.relative_to(SRC).as_posix() for p in SRC.rglob("*.py") if "__pycache__" not in p.parts)
    assert found == ["__init__.py", "jev/__init__.py", "jev/decision_tokenization.py", "jev/tokenization.py"]


def test_no_top_level_package_shadows_the_standard_library():
    import sys

    top = {p.name for p in ROOT.iterdir() if (p / "__init__.py").is_file()}
    assert not top & set(sys.stdlib_module_names)


def test_every_platform_provides_every_benchmark_hook():
    from decisionlift.core import platform as interface

    for implementation in (paths.platform_module(), importlib.import_module("decisionlift.platform.local")):
        missing = [name for name in interface.HOOKS if not callable(getattr(implementation, name, None))]
        assert not missing, (implementation.__name__, missing)


def test_the_frozen_tokenizers_import_through_their_declared_aliases():
    from src.jev import FROZEN_IMPORTS, decision_tokenization, tokenization

    assert tokenization.semantic_question is importlib.import_module(
        "decisionlift.features.questions.provider").semantic_question
    assert decision_tokenization.legacy is tokenization
    for name, target in FROZEN_IMPORTS.items():
        assert importlib.import_module(name) is importlib.import_module(target)
    # The old parent package is a shim: binding `preflight` on it must never shadow the real
    # `decisionlift.platform.vsc.preflight` (that once recursed through the storage-policy hook).
    real = importlib.import_module("decisionlift.platform.vsc.preflight")
    importlib.import_module("src.cluster.preflight")
    platform_package = importlib.import_module("decisionlift.platform.vsc")
    assert platform_package.preflight is real
    assert importlib.import_module("src.cluster") is not platform_package
    assert importlib.import_module("src.utils.paths").__spec__.name == "decisionlift.core.utils.paths"


def test_the_import_origin_guard_accepts_the_checkout_and_its_execution_source(tmp_path):
    from decisionlift.platform import vsc

    package = tmp_path / "checkout" / "decisionlift" / "__init__.py"
    assert vsc.import_origin_failure(str(package), cwd=tmp_path / "checkout", environ={}) is None
    release = tmp_path / "release"
    assert vsc.import_origin_failure(str(release / "decisionlift" / "__init__.py"), cwd=tmp_path / "checkout",
                                     environ={vsc.EXECUTION_ROOT_VARIABLE: str(release)}) is None
    stale = tmp_path / "site-packages" / "decisionlift" / "__init__.py"
    failure = vsc.import_origin_failure(str(stale), cwd=tmp_path / "checkout", environ={})
    assert failure and "site-packages" in failure
    assert vsc.import_origin_failure(cwd=ROOT, environ={}) is None  # this checkout, from its root


def test_jobs_fail_loudly_when_decisionlift_comes_from_elsewhere(monkeypatch, tmp_path):
    from decisionlift.platform import vsc

    monkeypatch.setenv("VSC_DATA", str(tmp_path))
    monkeypatch.delenv(vsc.EXECUTION_ROOT_VARIABLE, raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="not from the job checkout"):
        vsc.check_if_present()


@pytest.mark.parametrize("relative", [r for r, _ in _modules()] + [
    f"../study/{p.name}" for p in sorted((ROOT / "study").glob("*.py"))])
def test_every_module_imports(relative):
    path = (PACKAGE / relative).resolve()
    if path.name == "__main__.py":
        pytest.skip("__main__ runs the CLI on import")
    importlib.import_module(_module_name(path))

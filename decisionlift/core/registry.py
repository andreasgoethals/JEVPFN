"""Discovery of every plug-in (`decisionlift.core.interfaces`), with no hard-coded lists.

A plug-in is a module attribute; the attribute name says what it is:

    DATASET     datasets      built in: decisionlift.datasets
    MODEL       decision      built in: decisionlift.models.decision
    EMBEDDER    embedders     built in: decisionlift.models.embedders
    ENCODER     encoders      built in: decisionlift.models.encoders   (label-trained)
    PREDICTOR   predictors    built in: decisionlift.models.predictors
    SYSTEM      native        built in: decisionlift.models.native     (raw-text systems)
    EVALUATION  evaluations   built in: decisionlift.evaluations.{gates,A,B}
    SUITE       suites        built in: decisionlift/suites/*.yaml     (path or mapping)

Plug-ins come from three sources, so another project (for example DecisionSubtext) extends
DecisionLift without forking it:

1. the built-in packages above (`PACKAGES`; every public module, one plug-in per file);
2. installed distributions that declare entry points in the `decisionlift.plugins` group;
   each entry point names a module, which is imported with all its public submodules;
3. include paths: directories named by `DECISIONLIFT_PLUGINS` (os.pathsep-separated) or
   `include(...)` (the CLI's `--include <dir>`); every public `*.py` file in them is loaded.

External modules may define any of the attributes. Names must be unique per kind across all
sources: a collision fails loudly, naming both origins. Modules whose name starts with `_`
and built-in sub-packages (shared runtimes, vendored source) are not plug-ins. Order is the
declared `order`, then the name. Discovery happens on first use and imports nothing heavy.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import os
import pkgutil
import sys
from pathlib import Path

PACKAGES = {
    "datasets": ("decisionlift.datasets", "DATASET"),
    "decision": ("decisionlift.models.decision", "MODEL"),
    "embedders": ("decisionlift.models.embedders", "EMBEDDER"),
    "encoders": ("decisionlift.models.encoders", "ENCODER"),
    "predictors": ("decisionlift.models.predictors", "PREDICTOR"),
    "native": ("decisionlift.models.native", "SYSTEM"),
    "evaluations": (("decisionlift.evaluations.gates", "decisionlift.evaluations.A",
                     "decisionlift.evaluations.B"), "EVALUATION"),
}
#: Attribute of an external module -> kind (the built-in attributes plus suites).
ATTRIBUTES = {attribute: kind for kind, (_, attribute) in PACKAGES.items()} | {"SUITE": "suites"}
#: Kinds whose plug-ins are models (listed by `python -m decisionlift list`).
MODEL_KINDS = ("decision", "embedders", "encoders", "predictors", "native")
#: Capability kind name of each registry kind (`decisionlift.core.capabilities`).
CAPABILITY_KIND = {"decision": "decision", "embedders": "embedder", "encoders": "encoder",
                   "predictors": "predictor", "native": "native"}
ENTRY_POINT_GROUP = "decisionlift.plugins"
INCLUDE_ENV = "DECISIONLIFT_PLUGINS"
_CACHE: dict[str, dict] = {}
_ORIGINS: dict[tuple[str, str], str] = {}
_EXTERNAL: list | None = None
_INCLUDE: list[Path] = []


def _module(name: str):
    # `__import__` plus `sys.modules`, not `importlib.import_module`, so discovery survives
    # tests that replace `importlib.import_module` to fake third-party packages.
    __import__(name)
    return sys.modules[name]


def plugin_name(plugin) -> str:
    if isinstance(plugin, dict):
        return plugin["name"]
    return plugin.name if hasattr(plugin, "name") else plugin.meta.name


def _ordered(found: dict) -> dict:
    return dict(sorted(found.items(), key=lambda item: (getattr(item[1], "order", 1000), item[0])))


# -- external sources ------------------------------------------------------------------------
def include(*directories) -> None:
    """Add include-path directories (the CLI's `--include`); clears the discovery cache."""
    for directory in directories:
        path = Path(directory).resolve()
        if not path.is_dir():
            raise ValueError(f"Plug-in include path is not a directory: {path}")
        if path not in _INCLUDE:
            _INCLUDE.append(path)
    refresh()


def include_paths() -> list[Path]:
    """Explicit include paths, then those of `DECISIONLIFT_PLUGINS`, without duplicates."""
    found = list(_INCLUDE)
    for item in filter(None, os.environ.get(INCLUDE_ENV, "").split(os.pathsep)):
        path = Path(item).resolve()
        if not path.is_dir():
            raise ValueError(f"{INCLUDE_ENV} names a missing directory: {path}")
        if path not in found:
            found.append(path)
    return found


def _with_submodules(module) -> list:
    modules = [module]
    if hasattr(module, "__path__"):
        for info in pkgutil.walk_packages(module.__path__, module.__name__ + "."):
            if not info.name.rsplit(".", 1)[-1].startswith("_"):
                modules.append(_module(info.name))
    return modules


def _load_file(path: Path, root: Path):
    tag = hashlib.sha256(str(root).encode()).hexdigest()[:10]
    relative = path.relative_to(root).with_suffix("").parts
    name = ".".join(("decisionlift_include_" + tag, *relative))
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def external_modules() -> list[tuple[str, object]]:
    """`(origin, module)` of every entry-point and include-path plug-in module."""
    global _EXTERNAL
    if _EXTERNAL is None:
        found = []
        for entry in sorted(importlib.metadata.entry_points(group=ENTRY_POINT_GROUP), key=lambda e: e.name):
            origin = f"entry point {entry.name} ({entry.module})"
            found += [(origin, m) for m in _with_submodules(_module(entry.module))]
        for root in include_paths():
            for path in sorted(root.rglob("*.py")):
                parts = path.relative_to(root).parts
                if "__pycache__" in parts or any(p.startswith("_") for p in parts):
                    continue
                found.append((f"include path {root}", _load_file(path, root)))
        _EXTERNAL = found
    return _EXTERNAL


# -- discovery -------------------------------------------------------------------------------
def _add(found: dict, kind: str, plugin, origin: str) -> None:
    name = plugin_name(plugin)
    if name in found:
        raise ValueError(f"Two {kind} plug-ins share the name {name!r}: "
                         f"{_ORIGINS.get((kind, name), 'built in')} and {origin}")
    found[name] = plugin
    _ORIGINS[(kind, name)] = origin


def discover(kind: str, *, refresh: bool = False) -> dict:
    """`{name: plug-in}` of one kind from every source, in declared order; names are unique."""
    if refresh or kind not in _CACHE:
        found: dict = {}
        if kind in PACKAGES:
            packages, attribute = PACKAGES[kind]
            for package_name in (packages,) if isinstance(packages, str) else packages:
                package = _module(package_name)
                for info in pkgutil.iter_modules(package.__path__):
                    if info.ispkg or info.name.startswith("_"):
                        continue
                    module = _module(f"{package_name}.{info.name}")
                    plugin = getattr(module, attribute, None)
                    if plugin is not None:
                        _add(found, kind, plugin, f"built in ({module.__name__})")
        attributes = [a for a, k in ATTRIBUTES.items() if k == kind]
        for origin, module in external_modules():
            for attribute in attributes:
                plugin = getattr(module, attribute, None)
                if plugin is not None:
                    _add(found, kind, plugin, f"{origin}: {module.__name__}")
        _CACHE[kind] = _ordered(found)
    return _CACHE[kind]


def origin(kind: str, name: str) -> str:
    """Where a discovered plug-in came from (built in, entry point or include path)."""
    discover(kind)
    return _ORIGINS[(kind, name)]


def refresh() -> None:
    global _EXTERNAL
    _CACHE.clear()
    _ORIGINS.clear()
    _EXTERNAL = None


def _one(kind: str, name: str, label: str):
    try:
        return discover(kind)[name]
    except KeyError:
        raise ValueError(f"Unknown {label}: {name}") from None


# -- selection by capability -----------------------------------------------------------------
def select(*kinds: str, **flags) -> dict:
    """`{name: plug-in}` of the given kinds whose capability flags match (`training=...`,
    `access=...`, `hidden_states=True`), in declared order within each kind."""
    from decisionlift.core import capabilities

    selected = {}
    for kind in kinds:
        for name, plugin in discover(kind).items():
            if capabilities.matches(plugin, **flags):
                if name in selected:
                    raise ValueError(f"Component name {name!r} is used by two selected kinds")
                selected[name] = plugin
    return selected


def component(name: str, *kinds: str):
    """One model component by name among `kinds` (default: every model kind)."""
    for kind in kinds or MODEL_KINDS:
        found = discover(kind)
        if name in found:
            return found[name]
    raise ValueError(f"Unknown component: {name}")


# -- models ----------------------------------------------------------------------------------
def decision_models(kind: str | None = None) -> dict:
    models = discover("decision")
    return {n: m for n, m in models.items() if kind is None or m.kind == kind}


def decision_model(name: str):
    return _one("decision", name, "decision model")


def embedders() -> dict:
    """Every registered embedder (zero-shot and label-trained alike)."""
    return discover("embedders")


def embedder(name: str):
    return _one("embedders", name, "embedder")


def encoders() -> dict:
    """Registered label-trained encoders (the `encoders` package)."""
    return discover("encoders")


def encoder(name: str):
    return _one("encoders", name, "label-trained encoder")


def native_systems() -> dict:
    return discover("native")


def predictors(family: str | None = None) -> dict:
    """Structured predictors and raw-text systems (`family` main | text), in declared order."""
    found = _ordered({**discover("predictors"), **discover("native")})
    return {n: p for n, p in found.items() if family is None or p.family == family}


def predictor(name: str):
    found = predictors()
    if name not in found:
        raise ValueError(f"Unknown predictor: {name}")
    return found[name]


# -- evaluations and suites ------------------------------------------------------------------
def evaluations(group: str | None = None) -> dict:
    found = discover("evaluations")
    return {n: e for n, e in found.items() if group is None or e.group == group}


def evaluation(name: str):
    return _one("evaluations", name, "evaluation")


def external_suites() -> dict:
    """`{name: SUITE}` from external plug-ins (a YAML path or a mapping with a `name`)."""
    import yaml

    found = {}
    for origin_, module in external_modules():
        value = getattr(module, "SUITE", None)
        if value is None:
            continue
        if not isinstance(value, dict):
            path = Path(value)
            if not path.is_absolute():
                path = Path(module.__file__).parent / path
            value = yaml.safe_load(path.read_text(encoding="utf-8"))
        if value["name"] in found:
            raise ValueError(f"Two external suites share the name {value['name']!r} ({origin_})")
        found[value["name"]] = value
    return found


# -- datasets --------------------------------------------------------------------------------
def datasets(*, selected: bool | None = None) -> dict:
    """Registered datasets; `selected=True` keeps the default-suite members."""
    found = discover("datasets")
    return {n: d for n, d in found.items() if selected is None or d.meta.selected == selected}


def dataset(name: str):
    return _one("datasets", name, "dataset")


def _collection():
    collections = {id(d.collection): d.collection for d in discover("datasets").values()
                   if getattr(d, "collection", None) is not None}
    if len(collections) != 1:
        raise ValueError("Catalogue access needs exactly one registered dataset collection")
    return next(iter(collections.values()))


def load_catalog(name: str = "datasets") -> dict:
    """The dataset catalogue document (the former datasets.yaml), from registered datasets."""
    if name != "datasets":
        raise ValueError(f"Unknown dataset catalogue {name!r}; datasets are registered modules")
    return _collection().load_catalog()


def semantics_catalog() -> dict:
    """Source-backed dataset meanings (the former dataset_semantics.yaml)."""
    return _collection().semantics()


def load_dataset(entry: dict, *, allow_download: bool = False):
    """Load one catalogue entry through the collection of its registered dataset."""
    plugin = discover("datasets").get(entry.get("id"))
    collection = getattr(plugin, "collection", None) or _collection()
    return collection.load(entry, allow_download=allow_download)


def selected_entries(catalog: dict, cfg: dict) -> list[dict]:
    """Explicit cost/feasibility exclusions; exploration always retains the full catalog."""
    excluded = set(cfg.get("dataset_selection", {}).get("exclude", []))
    known = {entry["id"] for entry in catalog["datasets"]}
    if excluded - known:
        raise ValueError(f"Unknown excluded datasets: {sorted(excluded - known)}")
    return [entry for entry in catalog["datasets"] if entry["id"] not in excluded]

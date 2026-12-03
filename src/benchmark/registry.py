"""Discovery of the plug-in models (`src.benchmark.interfaces`), with no hard-coded lists.

Every public module of `src.models.decision`, `src.models.encoders` and
`src.models.predictors` that defines `MODEL`, `ENCODER` or `PREDICTOR` is one plug-in.
Modules whose name starts with `_` and sub-packages (shared runtimes, vendored source) are
not. Order is the declared `order`, then the name, so derived tuples stay stable.

The package names are data (`PACKAGES`), so a test or another study can register an extra
package without editing this module.
"""

from __future__ import annotations

import pkgutil
import sys

PACKAGES = {
    "decision": ("src.models.decision", "MODEL"),
    "encoders": ("src.models.encoders", "ENCODER"),
    "predictors": ("src.models.predictors", "PREDICTOR"),
}
_CACHE: dict[str, dict] = {}


def _module(name: str):
    # `__import__` plus `sys.modules`, not `importlib.import_module`, so discovery survives
    # tests that replace `importlib.import_module` to fake third-party packages.
    __import__(name)
    return sys.modules[name]


def discover(kind: str, *, refresh: bool = False) -> dict:
    """`{name: plug-in}` of one kind, in declared order; names must be unique."""
    if refresh or kind not in _CACHE:
        package_name, attribute = PACKAGES[kind]
        package = _module(package_name)
        found = {}
        for info in pkgutil.iter_modules(package.__path__):
            if info.ispkg or info.name.startswith("_"):
                continue
            module = _module(f"{package_name}.{info.name}")
            plugin = getattr(module, attribute, None)
            if plugin is None:
                continue
            if plugin.name in found:
                raise ValueError(f"Two {kind} plug-ins share the name {plugin.name!r}")
            found[plugin.name] = plugin
        _CACHE[kind] = dict(sorted(found.items(), key=lambda item: (getattr(item[1], "order", 1000), item[0])))
    return _CACHE[kind]


def refresh() -> None:
    _CACHE.clear()


def decision_models(kind: str | None = None) -> dict:
    models = discover("decision")
    return {n: m for n, m in models.items() if kind is None or m.kind == kind}


def decision_model(name: str):
    try:
        return discover("decision")[name]
    except KeyError:
        raise ValueError(f"Unknown decision model: {name}") from None


def encoders() -> dict:
    return discover("encoders")


def predictors(family: str | None = None) -> dict:
    found = discover("predictors")
    return {n: p for n, p in found.items() if family is None or p.family == family}


def predictor(name: str):
    try:
        return discover("predictors")[name]
    except KeyError:
        raise ValueError(f"Unknown predictor: {name}") from None

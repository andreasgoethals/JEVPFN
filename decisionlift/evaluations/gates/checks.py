"""Registry-parameterised qualification checks shared by gates 0, A0 and B0.

Each check takes the plug-ins to inspect (default: everything registered), so a new dataset
or model is checked the moment its module exists, without editing this file. The checks are
static: interface conformance, unique names, capability declarations and dataset metadata.
They load no data, no weights and call no service; the gates' real evidence (native
Experiment 0 reviews, pilots, predictor contracts) stays in their entry points.
"""

from __future__ import annotations

from collections import Counter

from decisionlift.core import capabilities, interfaces, registry

#: Registry kind -> the interface every plug-in of that kind must satisfy.
INTERFACES = {
    "datasets": interfaces.Dataset,
    "decision": interfaces.DecisionModel,
    "embedders": interfaces.Embedder,
    "encoders": interfaces.LabelTrainedEncoder,
    "predictors": interfaces.Predictor,
    "native": interfaces.NativeTextSystem,
    "evaluations": interfaces.Evaluation,
}
#: Plug-in kind name used by `capabilities.CAPABILITIES`.
CAPABILITY_KIND = {"decision": "decision", "embedders": "embedder", "encoders": "encoder",
                   "predictors": "predictor", "native": "native", "datasets": "dataset",
                   "evaluations": "evaluation"}


def _plugins(kind: str, plugins) -> list:
    return list(registry.discover(kind).values()) if plugins is None else list(plugins)


def conformance(kind: str, plugins=None) -> list[str]:
    """Plug-ins of `kind` that do not satisfy its interface."""
    interface = INTERFACES[kind]
    problems = []
    for plugin in _plugins(kind, plugins):
        if not isinstance(plugin, interface):
            missing = [a for a in _members(interface) if not hasattr(plugin, a)]
            problems.append(f"{kind}: {registry.plugin_name(plugin)} lacks {missing}")
    allowed = {"decision": ("kind", interfaces.KINDS),
               "encoders": ("source", interfaces.ENCODER_SOURCES),
               "predictors": ("family", interfaces.PREDICTOR_FAMILIES),
               "native": ("family", interfaces.PREDICTOR_FAMILIES)}.get(kind)
    if allowed:
        field, values = allowed
        for plugin in _plugins(kind, plugins):
            value = getattr(plugin, field, None)
            if hasattr(plugin, field) and value not in values:
                problems.append(f"{kind}: {registry.plugin_name(plugin)} has unknown {field} {value!r}")
    return problems


def _members(interface) -> list[str]:
    names = set(getattr(interface, "__annotations__", {}))
    names |= {n for n, v in vars(interface).items() if callable(v) and not n.startswith("_")}
    return sorted(names)


def unique_names(kind: str, plugins=None) -> list[str]:
    counts = Counter(registry.plugin_name(p) for p in _plugins(kind, plugins))
    return [f"{kind}: name {name!r} used {n} times" for name, n in counts.items() if n > 1]


def capability_declarations(kind: str, plugins=None) -> list[str]:
    problems = []
    for plugin in _plugins(kind, plugins):
        if hasattr(plugin, "name"):
            problems += capabilities.validate(plugin, CAPABILITY_KIND[kind])
    return problems


def dataset_metadata(plugins=None) -> list[str]:
    """DatasetMeta sanity: known task, a target, text columns and classes matching the task."""
    problems = []
    for plugin in _plugins("datasets", plugins):
        meta = plugin.meta
        label = meta.name
        if meta.task_type not in interfaces.TASK_TYPES:
            problems.append(f"{label}: unknown task type {meta.task_type!r}")
        if not meta.target or not meta.text_columns or not meta.source or not meta.revision:
            problems.append(f"{label}: target, text columns, source and revision are required")
        if len(set(meta.text_columns)) != len(meta.text_columns):
            problems.append(f"{label}: duplicate text columns")
        if meta.task_type == "regression" and meta.classes:
            problems.append(f"{label}: regression declares classes")
        if meta.task_type == "binary_classification" and meta.classes and len(meta.classes) != 2:
            problems.append(f"{label}: binary task with {len(meta.classes)} classes")
        values = [c.value for c in meta.classes]
        if len(set(map(str, values))) != len(values):
            problems.append(f"{label}: duplicate class values")
        if any(not c.description for c in meta.classes):
            problems.append(f"{label}: class without a sourced meaning")
    return problems


def run(kinds=None, *, plugins: dict | None = None) -> list[str]:
    """Every static check over `kinds` (default: all registry kinds); empty when all pass.

    `plugins` optionally overrides the plug-ins inspected per kind (tests, extra studies).
    """
    plugins = plugins or {}
    problems = []
    for kind in kinds or tuple(INTERFACES):
        found = plugins.get(kind)
        problems += conformance(kind, found)
        problems += unique_names(kind, found)
        problems += capability_declarations(kind, found)
        if kind == "datasets":
            problems += dataset_metadata(found)
    return problems

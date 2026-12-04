"""Shared helpers for the decision-model figures of Group A (labels, roster order, cell ink).

The earlier five label-free diagnostic views (similarity, model profile, peer majority,
all-model consensus, disputed cases) were retired on 23 November 2026: A1 now shows one model
profile strip (`outputs.model_profile_strip`) and clustered pairwise matrices from the
compact export. The evaluation tables they read remain in `decisionlift.evaluations.common.decision_diagnostics`.
"""

from __future__ import annotations

import numpy as np

from decisionlift.reporting import layout, style

TASKS = layout.TASK_LABELS


def short(name):
    return style.DECISION_SHORT.get(name, name)


def _models(names):
    """Canonical roster order, so a model keeps its row and colour in every figure."""
    names = set(names)
    return [n for n in style.DECISION_SHORT if n in names] + sorted(names - set(style.DECISION_SHORT))


def _ink(image, value):
    rgba = image.cmap(image.norm(value))
    return "white" if np.dot(rgba[:3], [0.2126, 0.7152, 0.0722]) < 0.5 else style.TEXT_COLOR


def label_color(name):
    """Family colour for text: light family shades are darkened (same hue) until legible on white."""
    from matplotlib.colors import to_rgb

    rgb = np.array(to_rgb(style.decision_color(name)))
    luminance = float(np.dot(rgb, [0.2126, 0.7152, 0.0722]))
    if luminance > 0.42:
        rgb = rgb * (0.42 / luminance)
    return tuple(rgb)


def model_ticks(ax, names, *, axis="y", fontsize=7.5, rotation=45):
    """Label decision-model rows (or columns) with display names in their family colour."""
    labels = [short(n) for n in names]
    if axis == "y":
        ax.set_yticks(range(len(names)), labels, fontsize=fontsize)
        ticks = ax.get_yticklabels()
    else:
        ax.set_xticks(range(len(names)), labels, fontsize=fontsize, rotation=rotation,
                      ha="right" if rotation else "center", rotation_mode="anchor")
        ticks = ax.get_xticklabels()
    for tick, name in zip(ticks, names):
        tick.set_color(label_color(name))
    ax.tick_params(axis=axis, length=0)


def data_order(values, metric, *, descending=True, roster=None):
    """Models ordered by their median `metric` over datasets (ties and missing: roster order)."""
    roster = list(roster) if roster is not None else _models(values.provider)
    medians = values[values.metric.eq(metric)].groupby("provider").value.median() if "metric" in values \
        else values.groupby("provider").value.median()
    rank = {p: i for i, p in enumerate(roster)}
    sign = -1 if descending else 1
    return sorted(roster, key=lambda p: (np.isnan(medians.get(p, np.nan)),
                                         sign * medians.get(p, 0.0) if np.isfinite(medians.get(p, np.nan)) else 0,
                                         rank[p]))


def annotated_map(ax, values, *, cmap, norm, fmt, fontsize=None):
    """Heatmap with every finite cell annotated in contrasting ink; NaN cells stay blank."""
    values = np.asarray(values, float)
    image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, norm=norm, aspect="auto",
                      interpolation="nearest")
    for i, j in zip(*np.isfinite(values).nonzero()):
        text = fmt(values[i, j])
        ax.text(j, i, text, ha="center", va="center", fontsize=fontsize or style.A_MAP_FONT,
                color=_ink(image, values[i, j]))
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    return image


def dataset_columns(ax, labels, tasks, *, fontsize=7, rules=True):
    """Dataset names on the x axis (rotated), coloured by task, with rules between task groups."""
    ax.set_xticks(range(len(labels)), labels, rotation=55, ha="right", rotation_mode="anchor", fontsize=fontsize)
    for tick, task in zip(ax.get_xticklabels(), tasks):
        tick.set_color(style.TASK_COLORS.get(task, style.TEXT_COLOR))
    if rules:
        for k in range(1, len(tasks)):
            if tasks[k] != tasks[k - 1]:
                ax.axvline(k - 0.5, color="white", lw=2.0)
    ax.tick_params(axis="x", length=0)


def compact(value, digits=2):
    """'.62', '−.12', '1.4': drop the leading zero so annotations fit narrow cells."""
    text = f"{value:.{digits}f}"
    if text.startswith("0."):
        text = text[1:]
    elif text.startswith("-0."):
        text = "−" + text[2:]
    elif text.startswith("-"):
        text = "−" + text[1:]
    return "0" if text in (".00", "−.00", ".0", "−.0") else text


def probability_gap(left, right):
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or not a.size or not np.isfinite([a, b]).all():
        raise ValueError("Invalid paired Strands probability vectors")
    return float(np.max(np.abs(a - b)))


def paired_card_summary(runs, tolerance):
    """Compare the same archived requests across a complete two-card, two-seed diagnostic."""
    cards = {r["gpu_uuid"] for r in runs}
    seeds = {r["seed"] for r in runs}
    pairs = {(r["gpu_uuid"], r["seed"]) for r in runs}
    if len(runs) != 4 or len(cards) != 2 or len(seeds) != 2 or len(pairs) != 4:
        raise ValueError("Expected one Strands run per physical GPU and seed")
    reference = runs[0]
    same = ("job_id", "plan_sha256", "settings", "archive_settings", "source_hashes")
    for r in runs:
        if (r["schema"] != "jevpfn.strands_same_gpu_diagnostic.v1"
                or any(r[k] != reference[k] for k in same)
                or not r["hooks_preserve_readout"] or not r["requests"]
                or r["requests"].keys() != reference["requests"].keys()):
            raise ValueError("Strands runs use different requests or inference settings")
    stable = within = 0
    largest = 0.0
    for key, original in reference["requests"].items():
        cases = [r["requests"][key] for r in runs]
        if any(c["number"] != original["number"] or c["source"] != original["source"]
               or c["observed"]["model_inputs"] != original["observed"]["model_inputs"] for c in cases):
            raise ValueError("Strands runs have different archived answers or model inputs")
        gaps = [probability_gap(c["ordinary"], original["source"]) for c in cases]
        stable += all(probability_gap(c["ordinary"], original["ordinary"]) == 0 for c in cases)
        within += max(gaps) <= tolerance
        largest = max(largest, max(gaps))
    return {
        "requests": len(reference["requests"]),
        "fresh runs": len(runs),
        "identical on all four runs": stable,
        "within archive tolerance on all runs": within,
        "largest archive gap (pp)": round(100 * largest, 4),
        "same weight hashes on all runs": all(r["parameter_counts"] == reference["parameter_counts"] for r in runs),
    }

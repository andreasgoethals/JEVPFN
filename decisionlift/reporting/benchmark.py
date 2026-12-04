"""Standard DecisionLift tables and figures, drawn from the summary tables ONLY (layer 3).

`report(suite)` loads `results/<suite>/summaries/` (never records or artifacts), saves every
figure whose data exist as a PDF through `FigureSaver` (styled by `reporting/style.py`) and
returns a printable text summary; `--site` adds the static results page (`reporting/site`).
A view whose data are not yet measured is named in the text and omitted from the figures,
never drawn as an empty panel. There is no composite score.

    leaderboard        primary utility with its 95% dataset-bootstrap interval
    behaviour_profile  one panel per measured behaviour axis (validity, stability, calibration)
    cost               measured GPU-seconds per 1,000 requests with the recorded hardware
    predictor_matrix   mean paired gain per decision model and predictor (robustness view)
    utility_vs_cost    utility against cost, with the Pareto front
    behaviour_vs_utility  each measured behaviour axis against utility
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from decisionlift.reporting import style

NOTEBOOK = "general/5_framework_results"
AXES = ("validity", "stability", "calibration")


def labels() -> dict:
    """Display name of every decision model (its reviewed model-properties entry), else its name."""
    from decisionlift.core import registry
    from decisionlift.evaluations.A import model_properties

    names = {name: name for name in registry.decision_models()}
    try:
        properties = model_properties.table()
    except (FileNotFoundError, KeyError, ValueError):
        return names
    names.update({row.provider: str(row.display_name) for row in properties.itertuples()
                  if isinstance(row.display_name, str) and row.display_name})
    return names


def _label(name, names):
    return names.get(name, name)


def measured(summaries: dict) -> dict:
    """Which views have data (the rest are reported as not yet measured)."""
    board, behaviour = summaries["leaderboard"], summaries["behaviour"]
    utility = "utility" in board and board.utility.notna().any()
    axes = [a for a in AXES if ((behaviour.axis == a) & (behaviour.status == "measured")).any()]
    cost = summaries["cost"]
    has_cost = not cost.empty and cost.filter(like="per_1000").notna().any().any()
    return {"utility": bool(utility), "axes": axes, "cost": bool(has_cost),
            "matrix": not summaries["predictor_matrix"].empty}


# -- figures ---------------------------------------------------------------------------------
def leaderboard_figure(board: pd.DataFrame, names: dict, status: str):
    import matplotlib.pyplot as plt

    part = board[board.utility.notna()].sort_values("utility")
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 0.9 + 0.22 * len(part))))
    y = np.arange(len(part))
    err = np.vstack([part.utility - part.ci_low, part.ci_high - part.utility]).clip(min=0)
    colors = [style.decision_color(c) for c in part.component]
    ax.errorbar(part.utility, y, xerr=err, fmt="none", ecolor=style.MEDIAN_COLOR, elinewidth=0.8, capsize=2)
    ax.scatter(part.utility, y, c=colors, s=22, zorder=3)
    ax.axvline(0, color=style.MISSING_COLOR, lw=0.8)
    ax.set_yticks(y, [_label(c, names) for c in part.component])
    ax.set_xlabel("Headroom-normalised gain over the same predictor without decision features")
    ax.grid(axis="x", color=style.GRID_COLOR, lw=0.5)
    caption = ("Primary utility per decision model: paired gain averaged over the strong predictors, then over "
               "datasets with equal weight; bars are 95% percentile bootstrap intervals over datasets. "
               f"Aggregate status: {status}.")
    return fig, "leaderboard", caption


def behaviour_figure(behaviour: pd.DataFrame, names: dict, axes: list[str]):
    import matplotlib.pyplot as plt

    behaviour = behaviour[behaviour.axis.isin(axes) & behaviour.status.eq("measured")]
    fig, panels = plt.subplots(1, len(axes), sharey=True, squeeze=False,
                               figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.0 + 0.2 * behaviour.component.nunique())))
    order = sorted(behaviour.component.unique(), key=lambda c: _label(c, names).lower(), reverse=True)
    y = {c: i for i, c in enumerate(order)}
    for ax, axis in zip(panels[0], axes):
        part = behaviour[(behaviour.axis == axis) & (behaviour.status == "measured")]
        ys = part.component.map(y).to_numpy()
        err = np.vstack([part.value - part.ci_low, part.ci_high - part.value])
        err = np.nan_to_num(err, nan=0.0).clip(min=0)
        ax.errorbar(part.value, ys, xerr=err, fmt="none", ecolor=style.MEDIAN_COLOR, elinewidth=0.8, capsize=2)
        ax.scatter(part.value, ys, c=[style.decision_color(c) for c in part.component], s=20, zorder=3)
        better = part.better.iloc[0] if len(part) else "higher"
        ax.set_xlabel(f"{part.label.iloc[0] if len(part) else axis}\n({better} is better)")
        ax.grid(axis="x", color=style.GRID_COLOR, lw=0.5)
    panels[0][0].set_yticks(list(y.values()), [_label(c, names) for c in order])
    for i, ax in enumerate(panels[0]):
        ax.set_title(f"({chr(97 + i)})", loc="left")
    caption = ("Each point averages the available datasets equally for one model. The bars show 95% "
               "intervals from resampling datasets. Only models with measured values appear.")
    return fig, "behaviour_profile", caption


def cost_figure(cost: pd.DataFrame, names: dict, metric: str):
    import matplotlib.pyplot as plt

    part = cost[cost[metric].notna()].sort_values(metric)
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 0.9 + 0.2 * len(part))))
    ax.barh(np.arange(len(part)), part[metric], color=[style.decision_color(c) for c in part.component])
    ax.set_yticks(np.arange(len(part)), [_label(c, names) for c in part.component])
    ax.set_xscale("log")
    hardware = ", ".join(sorted({str(h).upper() for h in part.hardware.dropna()})) or "unrecorded hardware"
    ax.set_xlabel(f"GPU-seconds per 1,000 requests ({hardware}, log scale)")
    ax.grid(axis="x", color=style.GRID_COLOR, lw=0.5)
    caption = ("Measured extraction cost per decision model: successful GPU time per 1,000 distinct requests on the "
               "recorded hardware. Cost is a separate axis, never combined with utility.")
    return fig, "cost", caption


def matrix_figure(matrix: pd.DataFrame, names: dict, strong: list[str]):
    import matplotlib.pyplot as plt

    table = matrix.pivot_table(index="component", columns="predictor", values="gain")
    table = table.loc[table.mean(axis=1).sort_values(ascending=False).index]
    columns = [p for p in style.MAIN_PREDICTORS if p in table.columns] + [p for p in table.columns
                                                                         if p not in style.MAIN_PREDICTORS]
    table = table[columns]
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.2 + 0.22 * len(table))))
    bound = float(np.nanmax(np.abs(table.to_numpy()))) or 1.0
    image = ax.imshow(table.to_numpy(), cmap=style.EFFECT_CMAP, vmin=-bound, vmax=bound, aspect="auto")
    ax.set_yticks(range(len(table)), [_label(c, names) for c in table.index])
    ax.set_xticks(range(len(columns)), [style.PREDICTOR_LABELS.get(p, p) + ("*" if p in strong else "")
                                        for p in columns], rotation=30, ha="right")
    fig.colorbar(image, ax=ax, label="Mean paired gain")
    caption = ("Mean paired gain of every decision model with every predictor, weak predictors included; an asterisk "
               "marks the strong predictors that define the primary utility.")
    return fig, "predictor_matrix", caption


def pareto(points: pd.DataFrame, x: str, y: str) -> pd.Series:
    """True for points not dominated by a cheaper-or-equal point with higher-or-equal utility."""
    keep = []
    for _, row in points.iterrows():
        dominated = ((points[x] <= row[x]) & (points[y] >= row[y]) & ((points[x] < row[x]) | (points[y] > row[y]))).any()
        keep.append(not dominated)
    return pd.Series(keep, index=points.index)


def utility_cost_figure(board: pd.DataFrame, names: dict):
    import matplotlib.pyplot as plt

    part = board.dropna(subset=["utility", "gpu_seconds_per_1000_requests"]).copy()
    part["front"] = pareto(part, "gpu_seconds_per_1000_requests", "utility")
    fig, ax = plt.subplots(figsize=style.figsize(style.WIDTH_FULL))
    ax.scatter(part.gpu_seconds_per_1000_requests, part.utility, c=[style.decision_color(c) for c in part.component],
               s=24, zorder=3)
    front = part[part.front].sort_values("gpu_seconds_per_1000_requests")
    ax.step(front.gpu_seconds_per_1000_requests, front.utility, where="post", color=style.MEDIAN_COLOR, lw=0.8)
    for _, row in part.iterrows():
        ax.annotate(_label(row.component, names), (row.gpu_seconds_per_1000_requests, row.utility), fontsize=6,
                    xytext=(3, 2), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("GPU-seconds per 1,000 requests (log scale)")
    ax.set_ylabel("Primary utility")
    ax.grid(color=style.GRID_COLOR, lw=0.5)
    return fig, "utility_vs_cost", "Primary utility against measured cost; the step line joins the Pareto front."


def behaviour_utility_figure(board: pd.DataFrame, behaviour: pd.DataFrame, names: dict, axes: list[str]):
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(1, len(axes), squeeze=False, sharey=True, figsize=style.figsize(style.WIDTH_FULL, 0.45))
    for i, (ax, axis) in enumerate(zip(panels[0], axes)):
        meta = behaviour[behaviour.axis == axis]
        part = board.dropna(subset=["utility", axis])
        ax.scatter(part[axis], part.utility, c=[style.decision_color(c) for c in part.component], s=18)
        ax.set_xlabel(f"{meta.label.iloc[0]} ({meta.better.iloc[0]} is better)")
        ax.set_title(f"({chr(97 + i)})", loc="left")
        ax.grid(color=style.GRID_COLOR, lw=0.5)
    panels[0][0].set_ylabel("Primary utility")
    return fig, "behaviour_vs_utility", "Primary utility against each measured behaviour axis, one dot per decision model."


def figures(summaries: dict):
    """Generator of (figure, name, caption) for every view with data."""
    names = labels()
    have = measured(summaries)
    board, behaviour = summaries["leaderboard"], summaries["behaviour"]
    status = summaries["_sources"]["headline"]["status"]
    if have["utility"]:
        yield leaderboard_figure(board, names, status)
    if have["axes"]:
        yield behaviour_figure(behaviour, names, have["axes"])
    if have["cost"]:
        metric = [c for c in summaries["cost"].columns if "per_1000" in c][0]
        yield cost_figure(summaries["cost"], names, metric)
    if have["matrix"]:
        yield matrix_figure(summaries["predictor_matrix"], names, summaries["_sources"]["headline"]["strong_predictors"])
    if have["utility"] and have["cost"]:
        yield utility_cost_figure(board, names)
    if have["utility"] and have["axes"]:
        yield behaviour_utility_figure(board, behaviour, names, have["axes"])


# -- text ------------------------------------------------------------------------------------
def text_summary(summaries: dict) -> str:
    sources, have = summaries["_sources"], measured(summaries)
    names = labels()
    head = sources["headline"]
    lines = [f"DecisionLift results: suite {sources['suite']} (version {sources['suite_version']}), "
             f"{sources['records']} score records.",
             f"Headline aggregate: {head['status']}; strong predictors {', '.join(head['strong_predictors'])} "
             f"({head['strong_predictor_rule']})."]
    board = summaries["leaderboard"]
    if have["utility"]:
        lines.append("Primary utility (95% dataset-bootstrap interval):")
        for row in board[board.utility.notna()].itertuples():
            lines.append(f"  {_label(row.component, names):<22} {row.utility:+.4f} [{row.ci_low:+.4f}, {row.ci_high:+.4f}] "
                         f"over {int(row.datasets)} datasets")
    else:
        lines.append("Primary utility: not yet measured (no B1 score records with out-of-fold predictions).")
    behaviour = summaries["behaviour"]
    for axis in AXES:
        part = behaviour[(behaviour.axis == axis) & (behaviour.status == "measured")]
        if part.empty:
            source = behaviour[behaviour.axis == axis].source.iloc[0] if (behaviour.axis == axis).any() else "-"
            lines.append(f"Behaviour {axis}: not yet measured ({source}).")
            continue
        best = part.sort_values("value", ascending=part.better.iloc[0] == "lower").iloc[0]
        lines.append(f"Behaviour {axis} ({part.label.iloc[0]}, {part.better.iloc[0]} is better): {len(part)} models, "
                     f"best {_label(best.component, names)} {best.value:.4f}, median {part.value.median():.4f}.")
    cost = summaries["cost"]
    if have["cost"]:
        metric = [c for c in cost.columns if "per_1000" in c][0]
        part = cost[cost[metric].notna()]
        lines.append(f"Cost ({metric}): {len(part)} models, median {part[metric].median():.1f}, range "
                     f"{part[metric].min():.1f}-{part[metric].max():.1f} on "
                     f"{', '.join(sorted({str(h) for h in part.hardware.dropna()}))}.")
    else:
        lines.append("Cost: not yet measured.")
    lines.append(f"Robustness: predictor matrix {'available' if have['matrix'] else 'not yet measured'}; "
                 f"mean Kendall tau {head['mean_kendall_tau'] if head['mean_kendall_tau'] is not None else 'n/a'}.")
    models = summaries["models"]
    gate = [c for c in models.columns if c.startswith("gate_")]
    if gate:
        counts = models[gate[0]].value_counts().to_dict()
        lines.append(f"Gate {gate[0][5:]}: {counts}.")
    return "\n".join(lines)


def report(suite, root: Path | None = None, *, site: Path | None = None, save=None, display: bool = False) -> str:
    """Save the standard figures (PDF via FigureSaver) and return the text summary.

    `save` is a `FigureSaver` (default: one for the framework results notebook); `site`
    additionally writes the static results page there.
    """
    import matplotlib.pyplot as plt

    from decisionlift.reporting import figures as figure_saving
    from decisionlift.results import summaries as summary_tables

    tables = summary_tables.load(suite.name, root)
    style.apply()
    save = save if save is not None else figure_saving.FigureSaver(NOTEBOOK)
    drawn = []
    for fig, name, caption in figures(tables):
        save(fig, name, caption=caption)
        if display:
            from decisionlift.reporting.notebook_display import display_local

            display_local(fig)
        plt.close(fig)
        drawn.append(name)
    text = text_summary(tables)
    text += f"\nFigures: {', '.join(drawn) if drawn else 'none (no measured view)'}."
    if site is not None:
        from decisionlift.reporting import site as site_page

        index = site_page.build(tables, Path(site), labels=labels())
        text += f"\nSite: {index}"
    return text

"""A static, offline results page in the style of MulTaBench: `index.html` plus `data/*.csv`.

Built from the summary tables only. The page has no external requests: CSS and the plain
JavaScript SVG charts are inline, and the same tables are embedded as JSON so the page opens
from `file://`; `data/*.csv` are the downloadable copies. Light and dark follow the reader's
`prefers-color-scheme`. Views: leaderboard with intervals, model profiles, per-dataset table,
utility-vs-cost Pareto front and behaviour-vs-utility (any two axes can be chosen; a view
whose data are not yet measured says so). Building the page never publishes it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from decisionlift.reporting import style

TABLES = ("leaderboard", "behaviour", "cost", "predictor_matrix", "site_per_dataset", "models", "paired_gains")


def _records(frame: pd.DataFrame) -> list[dict]:
    out = []
    for row in frame.to_dict("records"):
        clean = {}
        for key, value in row.items():
            if hasattr(value, "item"):
                value = value.item()
            if isinstance(value, float) and not math.isfinite(value):
                value = None
            clean[str(key)] = value
        out.append(clean)
    return out


def payload(summaries: dict, labels: dict) -> dict:
    sources = summaries["_sources"]
    components = sorted(set(summaries["leaderboard"].component) | set(summaries["behaviour"].component))
    return {"suite": sources["suite"], "suite_version": sources["suite_version"], "records": sources["records"],
            "headline": sources["headline"],
            "labels": {c: labels.get(c, c) for c in components},
            "colors": {c: style.decision_color(c) for c in components},
            "predictor_labels": dict(style.PREDICTOR_LABELS),
            **{name: _records(summaries[name]) for name in TABLES}}


def build(summaries: dict, out: Path, *, labels: dict | None = None) -> Path:
    """Write `<out>/index.html` and `<out>/data/*.csv`; returns the index path."""
    out = Path(out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        summaries[name].to_csv(out / "data" / f"{name}.csv", index=False, lineterminator="\n")
    card = out / "README.md"
    if not card.exists():
        card.write_text("---\ntitle: DecisionLift\nsdk: static\napp_file: index.html\n---\n\n"
                        "# DecisionLift\n\nBehaviour, held-out predictive utility and measured extraction cost. "
                        "Downloadable tables accompany each version.\n", encoding="utf-8")
    data = json.dumps(payload(summaries, labels or {}), sort_keys=True, allow_nan=False).replace("</", "<\\/")
    index = out / "index.html"
    index.write_text(PAGE.replace("__DATA__", data), encoding="utf-8")
    return index


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DecisionLift results</title>
<style>
:root { --bg:#ffffff; --fg:#1d2329; --muted:#5f6b76; --line:#d9e2e8; --panel:#f6f8fa; --accent:#2166ac; --front:#3d4248; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#14181c; --fg:#e4e8ec; --muted:#9aa5b0; --line:#2e363e; --panel:#1c2228; --accent:#6fa8dc; --front:#c9cdd2; }
}
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.45 "Source Sans 3","Segoe UI",Helvetica,Arial,sans-serif; }
header, main, footer { max-width:1100px; margin:0 auto; padding:0 20px; }
header { padding-top:28px; }
h1 { font-size:28px; margin:0 0 4px; } h2 { font-size:20px; margin:32px 0 6px; }
.muted { color:var(--muted); } .note { background:var(--panel); border:1px solid var(--line); padding:10px 14px; border-radius:6px; }
nav { display:flex; gap:6px; flex-wrap:wrap; margin:18px 0 6px; }
nav button { background:var(--panel); color:var(--fg); border:1px solid var(--line); border-radius:16px; padding:5px 14px; cursor:pointer; font:inherit; }
nav button.on { background:var(--accent); color:var(--bg); border-color:var(--accent); }
section { display:none; } section.on { display:block; }
svg { width:100%; height:auto; display:block; } svg text { fill:var(--fg); font-size:12px; }
svg .axis line, svg .axis path, svg .grid { stroke:var(--line); } svg .tick { fill:var(--muted); font-size:11px; }
table { border-collapse:collapse; width:100%; font-size:13px; } th, td { border-bottom:1px solid var(--line); padding:4px 8px; text-align:right; }
th:first-child, td:first-child { text-align:left; } th { cursor:pointer; position:sticky; top:0; background:var(--bg); }
.controls { display:flex; gap:14px; flex-wrap:wrap; align-items:center; margin:8px 0; }
select { background:var(--panel); color:var(--fg); border:1px solid var(--line); border-radius:4px; padding:3px 6px; font:inherit; }
.scroll { max-height:560px; overflow:auto; border:1px solid var(--line); border-radius:6px; }
.swatch { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; }
footer { padding:30px 20px 40px; font-size:13px; }
</style>
</head>
<body>
<header>
  <h1>DecisionLift results</h1>
  <div class="muted" id="subtitle"></div>
  <nav id="nav"></nav>
</header>
<main>
  <section id="leaderboard"><h2>Leaderboard</h2>
    <p class="muted">Primary utility: the paired, headroom-normalised gain of adding a model's decision features to the same predictor, averaged over the strong predictors and then over datasets with equal weight; bars are 95% bootstrap intervals over datasets. There is no composite score.</p>
    <div id="leaderboard-body"></div></section>
  <section id="profiles"><h2>Model profiles</h2>
    <div class="controls"><label>Model <select id="profile-model"></select></label></div>
    <p class="muted">Each strip shows every decision model on one axis (grey); the selected model is coloured. Arrows give the better direction.</p>
    <div id="profile-body"></div></section>
  <section id="datasets"><h2>Per-dataset results</h2>
    <div class="controls"><label>Measure <select id="dataset-measure"></select></label></div>
    <div class="scroll" id="dataset-body"></div></section>
  <section id="pareto"><h2>Utility versus cost</h2>
    <div class="controls"><label>x <select id="pareto-x"></select></label><label>y <select id="pareto-y"></select></label></div>
    <p class="muted">The step line joins the Pareto front: models no other model beats on both axes in their better directions.</p>
    <div id="pareto-body"></div></section>
  <section id="behaviour"><h2>Behaviour versus utility</h2>
    <div class="controls"><label>Behaviour axis <select id="behaviour-x"></select></label><label>versus <select id="behaviour-y"></select></label></div>
    <div id="behaviour-body"></div></section>
</main>
<footer class="muted" id="footer"></footer>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const NS = "http://www.w3.org/2000/svg";
const label = c => D.labels[c] || c;
const color = c => D.colors[c] || "var(--accent)";
const fmt = (v, d = 3) => v === null || v === undefined ? "–" : Number(v).toFixed(d);
function el(tag, attrs, parent, text) {
  const n = document.createElementNS(NS, tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  if (text !== undefined) n.textContent = text;
  if (parent) parent.appendChild(n);
  return n;
}
function html(tag, text, parent, cls) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  if (parent) parent.appendChild(n);
  return n;
}
function note(parent, text) { parent.innerHTML = ""; html("p", text, parent, "note"); }
function ticks(lo, hi, n = 5) {
  const step = Math.pow(10, Math.floor(Math.log10((hi - lo) / n || 1)));
  const m = [1, 2, 5, 10].find(f => (hi - lo) / (step * f) <= n) * step;
  const out = []; for (let t = Math.ceil(lo / m) * m; t <= hi + 1e-12; t += m) out.push(+t.toFixed(12));
  return out;
}
function scale(lo, hi, a, b, log) {
  if (log) { const L = Math.log10(lo), H = Math.log10(hi); return v => a + (Math.log10(v) - L) / (H - L || 1) * (b - a); }
  return v => a + (v - lo) / (hi - lo || 1) * (b - a);
}
function extent(values, pad = 0.05) {
  let lo = Math.min(...values), hi = Math.max(...values);
  if (lo === hi) { lo -= 0.5; hi += 0.5; }
  const p = (hi - lo) * pad; return [lo - p, hi + p];
}

// -- measures: one value per model for every axis ----------------------------------------
const MEASURES = {};
function addMeasure(key, name, better, values, log) {
  const has = Object.values(values).some(v => v !== null && v !== undefined);
  MEASURES[key] = { key, name, better, values, log: !!log, has };
}
(function () {
  const u = {}; D.leaderboard.forEach(r => { u[r.component] = r.utility; });
  addMeasure("utility", "Primary utility", "higher", u);
  const axes = {};
  D.behaviour.forEach(r => { (axes[r.axis] = axes[r.axis] || { name: r.label, better: r.better, values: {} }).values[r.component] = r.value; });
  for (const a in axes) addMeasure(a, axes[a].name, axes[a].better, axes[a].values);
  const metric = Object.keys(D.cost[0] || {}).find(k => k.includes("per_1000"));
  const c = {}; D.cost.forEach(r => { c[r.component] = metric ? r[metric] : null; });
  addMeasure("cost", "GPU-seconds per 1,000 requests", "lower", c, true);
})();
const COMPONENTS = Object.keys(D.labels).sort((a, b) => label(a).localeCompare(label(b)));

// -- leaderboard -------------------------------------------------------------------------
function drawLeaderboard() {
  const body = document.getElementById("leaderboard-body");
  const rows = D.leaderboard.filter(r => r.utility !== null).sort((a, b) => b.utility - a.utility);
  if (!rows.length) {
    note(body, "Not yet measured: the primary utility needs B1 score records written from out-of-fold predictions. " +
      "Status of the aggregate: " + D.headline.status + ". Behaviour and cost are shown in the other views.");
    return;
  }
  body.innerHTML = "";
  const W = 900, row = 24, top = 10, left = 190, right = 30, H = top + rows.length * row + 40;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Leaderboard" }, body);
  const [lo, hi] = extent([0, ...rows.flatMap(r => [r.ci_low ?? r.utility, r.ci_high ?? r.utility])]);
  const x = scale(lo, hi, left, W - right);
  ticks(lo, hi).forEach(t => { el("line", { x1: x(t), x2: x(t), y1: top, y2: H - 30, class: "grid" }, svg); el("text", { x: x(t), y: H - 12, "text-anchor": "middle", class: "tick" }, svg, t); });
  el("line", { x1: x(0), x2: x(0), y1: top, y2: H - 30, stroke: "var(--muted)" }, svg);
  rows.forEach((r, i) => {
    const y = top + i * row + row / 2;
    el("text", { x: left - 10, y: y + 4, "text-anchor": "end" }, svg, label(r.component));
    if (r.ci_low !== null) el("line", { x1: x(r.ci_low), x2: x(r.ci_high), y1: y, y2: y, stroke: "var(--front)" }, svg);
    const dot = el("circle", { cx: x(r.utility), cy: y, r: 5, fill: color(r.component) }, svg);
    el("title", {}, dot, `${label(r.component)}: ${fmt(r.utility, 4)} [${fmt(r.ci_low, 4)}, ${fmt(r.ci_high, 4)}], ${r.datasets} datasets`);
  });
  const t = html("table", undefined, body);
  const head = html("tr", undefined, html("thead", undefined, t));
  ["Model", "Utility", "95% interval", "Datasets", "Beats best structured", "Over frozen E5", "Share of TAR gain"].forEach(h => html("th", h, head));
  const tb = html("tbody", undefined, t);
  rows.forEach(r => {
    const tr = html("tr", undefined, tb);
    [label(r.component), fmt(r.utility, 4), `[${fmt(r.ci_low, 4)}, ${fmt(r.ci_high, 4)}]`, r.datasets,
     fmt(r.beats_best_structured_rate, 2), fmt(r.gain_over_frozen_embeddings, 4), fmt(r.tar_gain_share, 2)].forEach(v => html("td", v, tr));
  });
}

// -- model profiles ----------------------------------------------------------------------
function drawProfile() {
  const body = document.getElementById("profile-body"); body.innerHTML = "";
  const model = document.getElementById("profile-model").value;
  const measures = Object.values(MEASURES).filter(m => m.has);
  const W = 900, row = 58, left = 230, right = 40, H = measures.length * row + 10;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Model profile" }, body);
  measures.forEach((m, i) => {
    const y = 10 + i * row + 22;
    const vals = Object.entries(m.values).filter(([, v]) => v !== null && v !== undefined);
    const nums = vals.map(([, v]) => v);
    const [lo, hi] = m.log ? [Math.min(...nums) / 1.3, Math.max(...nums) * 1.3] : extent(nums);
    const x = scale(lo, hi, left, W - right, m.log);
    const arrow = m.better === "higher" ? "→ better" : "← better";
    el("text", { x: 0, y: y - 4 }, svg, m.name);
    el("text", { x: 0, y: y + 12, class: "tick" }, svg, arrow + (m.log ? " (log)" : ""));
    el("line", { x1: left, x2: W - right, y1: y, y2: y, class: "grid" }, svg);
    vals.forEach(([c, v]) => { if (c !== model) el("title", {}, el("circle", { cx: x(v), cy: y, r: 4, fill: "var(--muted)", opacity: 0.45 }, svg), `${label(c)}: ${fmt(v, 4)}`); });
    const mine = m.values[model];
    if (mine !== null && mine !== undefined) {
      el("circle", { cx: x(mine), cy: y, r: 7, fill: color(model), stroke: "var(--bg)", "stroke-width": 1.5 }, svg);
      const sorted = nums.slice().sort((a, b) => m.better === "higher" ? b - a : a - b);
      el("text", { x: x(mine), y: y - 12, "text-anchor": "middle" }, svg, `${fmt(mine, m.log ? 0 : 3)} (rank ${sorted.indexOf(mine) + 1}/${nums.length})`);
    } else {
      el("text", { x: W - right, y: y - 8, "text-anchor": "end", class: "tick" }, svg, "not measured for this model");
    }
  });
  const missing = Object.values(MEASURES).filter(m => !m.has).map(m => m.name);
  if (missing.length) html("p", "Not yet measured: " + missing.join(", ") + ".", body, "muted");
}

// -- per-dataset table -------------------------------------------------------------------
function drawDatasets() {
  const body = document.getElementById("dataset-body"); body.innerHTML = "";
  const measure = document.getElementById("dataset-measure").value;
  const rows = D.site_per_dataset.filter(r => r.measure === measure);
  if (!rows.length) { note(body, "Not yet measured."); return; }
  const models = [...new Set(rows.map(r => r.component))].sort((a, b) => label(a).localeCompare(label(b)));
  const datasets = [...new Set(rows.map(r => r.dataset))].sort();
  const cell = {}; rows.forEach(r => { cell[r.dataset + "|" + r.component] = r.value; });
  const t = html("table", undefined, body);
  const head = html("tr", undefined, html("thead", undefined, t));
  html("th", "Dataset", head); models.forEach(m => html("th", label(m), head));
  const tb = html("tbody", undefined, t);
  let sortCol = -1, asc = true;
  const render = () => {
    tb.innerHTML = "";
    const order = datasets.slice();
    if (sortCol >= 0) order.sort((a, b) => ((cell[a + "|" + models[sortCol]] ?? -Infinity) - (cell[b + "|" + models[sortCol]] ?? -Infinity)) * (asc ? 1 : -1));
    order.forEach(d => { const tr = html("tr", undefined, tb); html("td", d, tr); models.forEach(m => html("td", fmt(cell[d + "|" + m], 4), tr)); });
  };
  [...head.children].forEach((th, i) => th.addEventListener("click", () => { if (i === 0) return; asc = sortCol === i - 1 ? !asc : true; sortCol = i - 1; render(); }));
  render();
}

// -- scatter with Pareto front -----------------------------------------------------------
function scatter(bodyId, xKey, yKey, front) {
  const body = document.getElementById(bodyId); body.innerHTML = "";
  const X = MEASURES[xKey], Y = MEASURES[yKey];
  if (!X || !Y || !X.has || !Y.has) {
    note(body, "Not yet measured: " + [X, Y].filter(m => !m || !m.has).map(m => m ? m.name : "?").join(" and ") + ". Choose measured axes above.");
    return;
  }
  const pts = COMPONENTS.map(c => ({ c, x: X.values[c], y: Y.values[c] })).filter(p => p.x !== null && p.x !== undefined && p.y !== null && p.y !== undefined);
  if (!pts.length) { note(body, "No model is measured on both axes."); return; }
  const W = 900, H = 520, l = 70, r = 30, t = 20, b = 50;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${Y.name} versus ${X.name}` }, body);
  const [x0, x1] = X.log ? [Math.min(...pts.map(p => p.x)) / 1.3, Math.max(...pts.map(p => p.x)) * 1.3] : extent(pts.map(p => p.x));
  const [y0, y1] = extent(pts.map(p => p.y), 0.08);
  const x = scale(x0, x1, l, W - r, X.log), y = scale(y0, y1, H - b, t);
  const xt = X.log ? [1, 10, 100, 1e3, 1e4, 1e5, 1e6].filter(v => v >= x0 && v <= x1) : ticks(x0, x1);
  xt.forEach(v => { el("line", { x1: x(v), x2: x(v), y1: t, y2: H - b, class: "grid" }, svg); el("text", { x: x(v), y: H - b + 16, "text-anchor": "middle", class: "tick" }, svg, v); });
  ticks(y0, y1).forEach(v => { el("line", { x1: l, x2: W - r, y1: y(v), y2: y(v), class: "grid" }, svg); el("text", { x: l - 6, y: y(v) + 4, "text-anchor": "end", class: "tick" }, svg, v); });
  el("text", { x: (l + W - r) / 2, y: H - 10, "text-anchor": "middle" }, svg, `${X.name} (${X.better} is better${X.log ? ", log" : ""})`);
  el("text", { x: 14, y: (t + H - b) / 2, "text-anchor": "middle", transform: `rotate(-90 14 ${(t + H - b) / 2})` }, svg, `${Y.name} (${Y.better} is better)`);
  if (front) {
    const sx = X.better === "higher" ? -1 : 1, sy = Y.better === "higher" ? 1 : -1;
    const keep = pts.filter(p => !pts.some(q => sx * q.x <= sx * p.x && sy * q.y >= sy * p.y && (q.x !== p.x || q.y !== p.y)));
    keep.sort((a, b) => sx * a.x - sx * b.x);
    let d = ""; keep.forEach((p, i) => { d += i === 0 ? `M${x(p.x)},${y(p.y)}` : `H${x(p.x)}V${y(p.y)}`; });
    el("path", { d, fill: "none", stroke: "var(--front)", "stroke-width": 1.2 }, svg);
  }
  pts.forEach(p => {
    const g = el("g", {}, svg);
    el("circle", { cx: x(p.x), cy: y(p.y), r: 6, fill: color(p.c) }, g);
    el("text", { x: x(p.x) + 8, y: y(p.y) - 6, class: "tick" }, g, label(p.c));
    el("title", {}, g, `${label(p.c)}: ${X.name} ${fmt(p.x, 4)}, ${Y.name} ${fmt(p.y, 4)}`);
  });
}

// -- wiring ------------------------------------------------------------------------------
function options(id, keys, value) {
  const s = document.getElementById(id);
  keys.forEach(k => { const o = html("option", MEASURES[k] ? MEASURES[k].name + (MEASURES[k].has ? "" : " (not yet measured)") : k, s); o.value = k; });
  s.value = value; return s;
}
const VIEWS = [["leaderboard", "Leaderboard", drawLeaderboard], ["profiles", "Model profiles", drawProfile],
  ["datasets", "Per dataset", drawDatasets], ["pareto", "Utility vs cost", () => scatter("pareto-body", px.value, py.value, true)],
  ["behaviour", "Behaviour vs utility", () => scatter("behaviour-body", bx.value, by.value, false)]];
const keys = Object.keys(MEASURES);
const firstMeasured = (list, fallback) => list.find(k => MEASURES[k] && MEASURES[k].has) || fallback;
const px = options("pareto-x", keys, "cost");
const py = options("pareto-y", keys, firstMeasured(["utility", "stability", "calibration", "validity"], "utility"));
const behaviourKeys = keys.filter(k => !["utility", "cost"].includes(k));
const bx = options("behaviour-x", behaviourKeys, firstMeasured(behaviourKeys, behaviourKeys[0]));
const by = options("behaviour-y", keys, firstMeasured(["utility", "cost"], "utility"));
const pm = document.getElementById("profile-model");
COMPONENTS.forEach(c => { const o = html("option", label(c), pm); o.value = c; });
const ds = document.getElementById("dataset-measure");
[...new Set(D.site_per_dataset.map(r => r.measure))].forEach(m => { const o = html("option", MEASURES[m] ? MEASURES[m].name : m, ds); o.value = m; });
const nav = document.getElementById("nav");
function show(id) {
  VIEWS.forEach(([v, , draw]) => { document.getElementById(v).classList.toggle("on", v === id); if (v === id) draw(); });
  [...nav.children].forEach(b => b.classList.toggle("on", b.dataset.view === id));
}
VIEWS.forEach(([id, name]) => { const b = html("button", name, nav); b.dataset.view = id; b.addEventListener("click", () => { show(id); history.replaceState(null, "", "#" + id); }); });
[px, py].forEach(s => s.addEventListener("change", () => show("pareto")));
[bx, by].forEach(s => s.addEventListener("change", () => show("behaviour")));
pm.addEventListener("change", () => show("profiles"));
ds.addEventListener("change", () => show("datasets"));
document.getElementById("subtitle").textContent = `Suite ${D.suite} (version ${D.suite_version}) · ${D.records} score records · headline aggregate ${D.headline.status.replaceAll("_", " ")} · strong predictors ${D.headline.strong_predictors.map(p => D.predictor_labels[p] || p).join(", ")} (${D.headline.strong_predictor_rule.replaceAll("_", " ")})`;
document.getElementById("footer").innerHTML = "Built from the DecisionLift summary tables (<code>decisionlift report --site</code>). Download the tables: " +
  ["leaderboard", "behaviour", "cost", "predictor_matrix", "site_per_dataset", "models", "paired_gains"].map(n => `<a href="data/${n}.csv">${n}.csv</a>`).join(" · ") + ". No composite score: utility, behaviour and cost are separate axes.";
const requested = location.hash.slice(1);
const defaultView = MEASURES.utility.has ? "leaderboard" : "profiles";
show(VIEWS.some(([id]) => id === requested) ? requested : defaultView);
</script>
</body>
</html>
"""

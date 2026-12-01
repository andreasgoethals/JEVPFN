"""Shared JEVPFN figure style and named canvases.

Standard figures use final A4 print dimensions and embedded TrueType fonts.
Dense diagnostics are paginated at final print dimensions. Every notebook calls apply() and takes its visual
settings from this module.
"""

from __future__ import annotations

import matplotlib as mpl

# ---------------------------------------------------------------------------
# DEFAULT FIGURE SIZES — final A4 print dimensions.
#
# A4 is 210 x 297 mm. With 25 mm margins that leaves a 160 x 247 mm text block, and the numbers
# below are that block in inches.
#
# DRAW AT FINAL WIDTH, and never rescale a figure in the document. Rescaling carries the text with
# it: 9pt squeezed to 70% arrives as 6.3pt, under the ~7pt floor where small print stops being
# legible on paper. So the point sizes in `_RC` are the point sizes ON THE PRINTED PAGE.
# ---------------------------------------------------------------------------

WIDTH_FULL = 6.30  # 160 mm — the full A4 text width
WIDTH_HALF = 3.05  # two side by side, with a ~5 mm gutter
WIDTH_THIRD = 1.95  # three side by side. Label sparingly at this width.

#: The A4 text block is 247 mm tall, but a figure taking all of it leaves no room for its caption
#: and pushes every surrounding paragraph onto another page. Half a page is the practical ceiling,
#: and `figsize` clamps to it rather than letting a tall panel grid silently overflow.
MAX_HEIGHT = 4.80  # 122 mm

GOLDEN = 0.618  # height = width * GOLDEN, unless the data wants otherwise


def figsize(width: float = WIDTH_FULL, ratio: float = GOLDEN) -> tuple[float, float]:
    """(width, height) in inches, clamped to `MAX_HEIGHT`. `ratio` is height/width.

    Pass `WIDTH_FULL`, `WIDTH_HALF` or `WIDTH_THIRD` — never a number of your own, because the
    whole point is that the figure arrives on the page at exactly the width it was drawn at.
    """
    return (width, min(width * ratio, MAX_HEIGHT))


# ---------------------------------------------------------------------------
# What A4 output requires. Everything here is about the figure being correct on paper, so it is
# the same in every project.
# ---------------------------------------------------------------------------

#: Most preferred first. DejaVu Sans is LAST and is the one that matters: it ships with matplotlib,
#: so it is the only face guaranteed present both locally and on a compute node. A missing face
#: makes matplotlib fall back silently, which changes text metrics — moving every label and making
#: a cluster-drawn figure differ from the local one for no visible reason.
_FONT_STACK = ["Source Sans 3", "Segoe UI", "Helvetica", "Arial", "DejaVu Sans"]

_RC = {
    # A4 full text width by default, so a figure saved without thinking about it is already the
    # right size for the page.
    "figure.figsize": figsize(),
    "figure.dpi": 110,
    # constrained_layout, and NOT savefig.bbox="tight". Tight-bbox crops to the drawn content, so
    # two figures declared at the same width come out at different widths and the paper's font
    # sizes stop matching between them. constrained_layout fits the content INSIDE the declared
    # size instead. `None` is matplotlib's spelling for "use the declared figure size".
    "figure.constrained_layout.use": True,
    "savefig.bbox": None,
    "savefig.facecolor": "white",
    "savefig.transparent": False,
    # TrueType, not the default Type 3: Type 3 is rejected by several journal submission systems
    # and cannot be searched or copied out of the PDF.
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    # Point sizes ON THE PRINTED A4 PAGE, since the figure is drawn at final width. 9pt sits just
    # under a paper's own 10-11pt, which reads as "part of the document" rather than shrunken;
    # 7pt is the floor below which small print stops being legible on paper.
    "font.family": "sans-serif",
    "font.sans-serif": _FONT_STACK,
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "figure.titlesize": 10,
}

# ---------------------------------------------------------------------------
# JEVPFN visual conventions.
#
# Colours, grid, spines, line widths, marker shapes, colormaps: whatever this project's figures
# need. Put them here rather than in a notebook, so every figure changes together and a reader
# never has to re-learn a legend between two figures of the same paper.
#
# Two things worth deciding up front:
#   * Give a colour a MEANING and keep it. If a name means one thing in one figure and another
#     somewhere else, the legend has to be read twice.
#   * Check the palette is readable when printed, and in greyscale — a paper gets photocopied.
# ---------------------------------------------------------------------------

_PROJECT_RC: dict = {
    # Open frame, light horizontal reference grid behind the data, frameless legends: the ink
    # goes to the data rather than to boxes around it.
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#59636F",
    "axes.linewidth": 0.6,
    "axes.labelcolor": "#2B2F33",
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.titlepad": 4.0,
    "axes.axisbelow": True,
    "axes.grid": False,
    "grid.color": "#E3E8EC",
    "grid.linewidth": 0.5,
    "xtick.color": "#59636F",
    "ytick.color": "#59636F",
    "xtick.labelcolor": "#2B2F33",
    "ytick.labelcolor": "#2B2F33",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.frameon": False,
    "legend.handlelength": 1.4,
    "legend.borderaxespad": 0.3,
    "lines.linewidth": 1.2,
    "lines.markersize": 4.5,
    "patch.linewidth": 0.5,
    "image.cmap": "viridis",
}

# Audit plots: the same quantity always has the same visual meaning.
AUDIT_RATIO = 0.76
# Neutral ink for quantitative summaries. Category palettes below are deliberately
# separate: a task, encoder or extractor never borrows a quantile's color.
MEDIAN_COLOR = "#3D4248"
P95_COLOR = "#7C858E"
TOTAL_COLOR = "#59636F"
QUANTITY_COLOR = "#59636F"
MODE_COLORS = {"per_column": "#2166AC", "joint": "#B35806", "both": "#1B7837"}
DIRECTION_COLORS = {"lower": "#3274A1", "higher": "#AC5353"}
AUDIT_MARKER_SIZE = 18

# Named final-print canvases; paginate dense diagnostics instead of shrinking text.
DASHBOARD_SIZE = (WIDTH_FULL, MAX_HEIGHT)
COMPACT_FLOW_SIZE = (WIDTH_FULL, 3.4)
LONG_TEXT_SIZE = (WIDTH_FULL, MAX_HEIGHT)
LONG_TEXT_PAGE_SIZE = (WIDTH_FULL, MAX_HEIGHT)
REGRESSION_RUBRIC_SIZE = (WIDTH_FULL, MAX_HEIGHT)
RUBRIC_FONT = 9
LONG_TEXT_LABEL_FONT = 8
LONG_TEXT_PAGE_FONT = 7
OVERVIEW_FONT = 9
OVERVIEW_CMAP = "Blues"
OVERVIEW_TINT = "#4E79A7"  # Darkest shade of per-column ranks in tabular overview figures.
GRID_COLOR = "#D9E2E8"
WINDOW_COLOR = "#9C4A3C"  # Context-window reference lines; never a data series.
TEXT_COLOR = "black"
BACKGROUND_COLOR = "white"
MISSING_COLOR = "#B9BDC5"
REMOVED_COLOR = "#707070"
FAINT_COLOR = "#F1F4F6"
EVIDENCE_COLORS = {
    "observed": "#D9EBE3",
    "review": "#F6E4BE",
    "failed": "#F2D6D6",
    "unknown": "#F1F4F6",
    "not_applicable": "white",
}
METHOD_COLORS = ("#5A6E8C", "#987448", "#4F8075")
MAIN_PREDICTORS = ("catboost", "tabpfn_3_5", "tabicl_v2", "limix_2", "kumo_tabular", "linear",
                   "lightgbm")
PREDICTOR_LABELS = {"catboost": "CatBoost", "tabpfn_3_5": "TabPFN-3.5", "tabicl_v2": "TabICL v2",
                    "limix_2": "LimiX-2", "kumo_tabular": "Kumo", "linear": "Linear/logistic", "lightgbm": "LightGBM",
                    "tabstar": "TabSTAR v1.1", "contexttab": "ConTextTab", "ag_mm": "AG-MM"}
NATIVE_COLORS = {"tabstar": "#473B78", "contexttab": "#26736C", "ag_mm": "#9B6034"}
NATIVE_MARKERS = {"tabstar": "o", "contexttab": "s", "ag_mm": "^"}
FAMILY_COLORS = dict(zip(("B1", "B2", "B6"), METHOD_COLORS))
FAMILY_COLORS["B3"] = "#9467BD"
EMBEDDING_COLORS = {"e5_small_v2_tar": "#9467BD", "e5_small_v2": "#A64B72", "e5_large_v2": "#4E79A7",
                    "qwen3_embedding_0_6b": "#558B2F"}
EFFECT_CMAP = "BrBG"  # Positive effect means improvement in the explicitly named contrast.
# Predictors are distinguished by MARKER SHAPE in one ink; colour is reserved for the
# representation (decision view, encoder, label-trained route, native system).
PREDICTOR_MARKERS = dict(zip(MAIN_PREDICTORS, ("o", "s", "D", "^", "v", "P", "X")))
PREDICTOR_INK = "#3D4248"
PROBE_COLOR = "#D6604D"  # The label-trained classifier on E5-small (B3, B5).
TAR_COLOR = EMBEDDING_COLORS["e5_small_v2_tar"]
NON_TEXT_COLOR = "#8A8F96"  # The same predictor without text: the reference of every gain.
DECISION_POOL_COLOR = "#B4BAC1"  # One grey dot per decision model; never a provider colour.
# Group C: Strands arms as a lightness ramp of the Strands provider colour (zero-shot darkest).
STRANDS_COLORS = {"zero_shot": "#AF4C59", "hidden": "#C97A84", "head": "#7E2F3A",
                  "lora": "#D9A0A8", "lora_head": "#5A1F28"}
WTL_COLORS = {"win": "#1B7837", "tie": "#C9CDD2", "loss": "#B2182B"}
# Raw gains are never averaged across task families: AUC (binary and multiclass) and R^2.
TASK_FAMILIES = ("classification", "regression")
TASK_FAMILY_LABELS = {"classification": "Classification (ΔAUC, 9 datasets)",
                      "regression": "Regression (ΔR², 9 datasets)"}
EXCLUDED_HATCH = "////"  # Cells excluded by design (not missing results).
# Group B: decision both + E5-small PCA32 (B2), and label-free text-column field types (B4).
DECISION_EMBEDDING_COLOR = "#0B4F2A"
FIELD_TYPE_COLORS = {"numeric_text": "#8C6D31", "categorical": "#2166AC",
                     "identifier_or_code": "#7C858E", "short_text": "#C1447E",
                     "long_text": "#1B7837", "empty": "#D9E2E8"}
COHORT_COLORS = {"seen_joint": "#72518A", "unseen_joint": "#27878E",
                 "all_columns_unseen": "#BA7B28", "empty_text": "#777777"}
COHORT_MARKERS = {"seen_joint": "o", "unseen_joint": "s", "all_columns_unseen": "^", "empty_text": "x"}
STUDY_MAP_SIZE = (WIDTH_FULL, MAX_HEIGHT)
METHOD_MAP_SIZE = (WIDTH_FULL, 3.7)
PROMPT_SENSITIVITY_SIZE = (WIDTH_FULL, MAX_HEIGHT)
REGRESSION_CASE_SIZE = (WIDTH_FULL, 3.6)
EVIDENCE_MATRIX_SIZE = (WIDTH_FULL, MAX_HEIGHT)
COMPACT_TABLE_SIZE = (WIDTH_FULL, 3.3)
TASK_COLORS = {
    "binary_classification": "#6A51A3",
    "multiclass_classification": "#008B8B",
    "regression": "#B8860B",
}

# Decision models: colour MEANS architecture family (verified `model_properties.yaml`), one hue
# per family, and lightness orders the members within a family (darker = more parameters where
# stated, unstated sizes lightest). A reader can therefore see a family's members together
# without a legend lookup per model; direct labels or sorted axes identify the individual model.
DECISION_FAMILY = {
    "cloudflare": "decoder_pointer_head", "strands": "decoder_pointer_head", "kev": "decoder_pointer_head",
    "sii": "decoder_lm_head", "nimble": "decoder_lm_head", "intern": "decoder_lm_head",
    "liquid": "decoder_lm_head",
    "sieve": "bidirectional_encoder", "mammoth": "bidirectional_encoder",
    "drex_max": "bidirectional_encoder", "decision3": "bidirectional_encoder",
    "perplexity": "bidirectional_encoder", "h2o": "bidirectional_encoder",
    "glide": "other", "knowline": "not_stated", "liquid_lfm3": "not_stated", "jev": "undisclosed",
}
FAMILY_LABELS = {
    "decoder_pointer_head": "Decoder, pointer head", "decoder_lm_head": "Decoder, LM-head labels",
    "bidirectional_encoder": "Bidirectional backbone", "other": "Other backbone",
    "not_stated": "Architecture not stated", "undisclosed": "Hosted, undisclosed",
}
ARCHITECTURE_COLORS = {  # The family's anchor hue (legend swatch).
    "decoder_pointer_head": "#B2364A", "decoder_lm_head": "#2F65A8",
    "bidirectional_encoder": "#1E7B5C", "other": "#6A3D9A",
    "not_stated": "#8C6A2F", "undisclosed": "#4D5A66",
}
DECISION_COLORS = {  # Key order is the historical registry order (fixtures rely on it).
    "jev": "#4D5A66",
    "liquid": "#8FB8E6",  # LM head (blue ramp): SII 27B > Nimble 9B > Intern 4B > Liquid 3.1B
    "liquid_lfm3": "#C09A5E",  # not stated (brown ramp): KnowLine 31B > Liquid d1-2B
    "perplexity": "#64AE8C",  # bidirectional (green ramp): Sieve 31B ... H2O 4.7B
    "cloudflare": "#B2364A",  # pointer head (rose ramp): Kev 25.6B > Clef-flash 9.4B > Strands 2B
    "intern": "#5C90CF",
    "strands": "#D9677A",
    "h2o": "#98CDB0",
    "sii": "#173F73",
    "kev": "#7A1F33",
    "decision3": "#3C9472",
    "nimble": "#2F65A8",
    "glide": "#6A3D9A",
    "mammoth": "#14634C",
    "drex_max": "#1E7B5C",
    "knowline": "#7A5A26",
    "sieve": "#0B4A3A",
}
#: Order models are listed in whenever no data-driven order applies: by family, then size.
DECISION_FAMILY_ORDER = ("kev", "cloudflare", "strands", "sii", "nimble", "intern", "liquid",
                         "sieve", "mammoth", "drex_max", "decision3", "perplexity", "h2o",
                         "glide", "knowline", "liquid_lfm3", "jev")
#: Group C studies Strands 2B; elsewhere it is one cohort member. Use this colour when a figure
#: must single Strands out against the rest of the cohort (others then take COHORT_GREY).
STRANDS_HIGHLIGHT = "#C0263E"
COHORT_GREY = "#B4BAC1"


def decision_color(provider: str) -> str:
    """The provider's family-coded colour (text colour for anything unregistered)."""
    return DECISION_COLORS.get(provider, TEXT_COLOR)


def family_handles(providers=None, *, marker: str = "s", size: float = 6.0) -> list:
    """Legend handles, one per architecture family present among `providers` (all if None)."""
    from matplotlib.lines import Line2D

    present = [DECISION_FAMILY.get(p) for p in (providers or DECISION_FAMILY)]
    return [Line2D([], [], ls="", marker=marker, ms=size, mfc=ARCHITECTURE_COLORS[f], mec="none",
                   label=FAMILY_LABELS[f])
            for f in ARCHITECTURE_COLORS if f in present]
# One label per decision model in every figure: family plus size where the name has none.
DECISION_SHORT = {
    "jev": "Jev 1.14", "liquid": "Liquid d1-3B", "liquid_lfm3": "Liquid d1-2B",
    "perplexity": "Perplexity 27B", "cloudflare": "Clef-flash", "intern": "Intern 4B",
    "strands": "Strands 2B", "h2o": "H2O 4B", "sii": "SII 27B", "kev": "Kev 27B",
    "decision3": "D3-turbo", "nimble": "Nimble 9B", "glide": "GLiDE 27B", "mammoth": "Mammoth 27B", "drex_max": "Drex Max 27B",
    "knowline": "KnowLine 31B", "sieve": "Sieve 31B v3",
}
EVIDENCE_MARKS = {"observed": "#2E7D4F", "failed": "#B03A2E", "unknown": "#FFFFFF",
                  "not_applicable": "#E6E9EC", "review": "#D8A23A"}
AGREEMENT_DIVERGING = "RdBu"  # Rank agreement in [-1, 1]; 0 is white.
# B4 row-level views: benefit is centred at zero (EFFECT_CMAP); sparse cells are masked.
DATA_MAP_MIN_ROWS = 5
DATA_MAP_PANELS = (3, 3)  # Datasets per page (rows, columns) at full width.
POST_TREATMENT_COLOR = "#8A8F96"  # Prediction-shift cohorts: descriptive, post-treatment.
ARCHITECTURE_MARKERS = {"decoder_pointer_head": "o", "decoder_lm_head": "s",
                        "bidirectional_encoder": "D", "other": "^", "undisclosed": "x"}
COMPARISON_MATRIX_SIZE = (WIDTH_FULL, MAX_HEIGHT)
COMPARISON_COVERAGE_SIZE = (WIDTH_FULL, MAX_HEIGHT)
COMPARISON_PENDING_SIZE = (WIDTH_FULL, 3.6)
COMPARISON_SCATTER_FIGURE_SIZE = (WIDTH_FULL, 2.5)
COMPARISON_SCATTER_ALPHA = 0.3
COMPARISON_SCATTER_SIZE = 6
COMPARISON_MATRIX_FONT = 7
AGREEMENT_CMAP = "Blues"
DISTANCE_CMAP = "YlOrRd"


# Critical-difference diagrams (src/visualize/critical_difference.py): mean-rank axis, the
# descriptive Nemenyi CD bar, and the confirmatory Holm-adjusted Wilcoxon annotations.
CD_INK = MEDIAN_COLOR  # Axis, learner leader lines and labels.
CD_BAR_COLOR = "#59636F"  # Nemenyi critical difference (descriptive).
CD_GROUP_COLOR = "#2166AC"  # Bars joining learners without a Holm-significant difference.
CD_SIGNIFICANT_COLOR = "#B2182B"  # Holm-significant versus the control learner.
CD_FONT = 7.5
CD_NOTE_FONT = 7
CD_ROW_STEP = 0.17  # Inches between learner label rows.
CD_GROUP_STEP = 0.075  # Inches between stacked no-difference bars.


def cd_diagram_size(rows: int, groups: int = 0, *, title: bool = False) -> tuple[float, float]:
    """Full A4 width; height grows with the label rows per side and no-difference bars."""
    return WIDTH_FULL, min(MAX_HEIGHT, 1.15 + 0.22 * title + CD_ROW_STEP * rows + CD_GROUP_STEP * groups)


def comparison_size(rows: int, *, rotated_labels: bool = False) -> tuple[float, float]:
    """Keep sparse last pages compact without changing final-print label sizes."""
    margin = 1.95 if rotated_labels else 1.35
    return WIDTH_FULL, min(MAX_HEIGHT, margin + 0.23 * rows)


def native_reference_size(rows: int) -> tuple[float, float]:
    """Reserve title/legend space without stretching sparse native-system rows."""
    return WIDTH_FULL, min(MAX_HEIGHT, 2.1 + 0.25 * rows)


# ---------------------------------------------------------------------------
# Per-group additions (December 2026 figure revision). Each block is owned by one group's
# figures; add named constants only inside your own block.
# ---------------------------------------------------------------------------
# === general additions ===
#: Labels of the label-free B4 text-field taxonomy (`src.evaluation.field_types`).
FIELD_TYPE_LABELS = {"numeric_text": "Numeric as text", "categorical": "Categorical",
                     "identifier_or_code": "Identifier / code", "short_text": "Short text",
                     "long_text": "Long text", "empty": "Empty"}
#: Non-text columns beside a dataset's text columns (light companion of the task colour).
NON_TEXT_COLUMN_COLOR = "#CDD3D9"
#: Frozen encoders where no decision family applies (the B2 encoder colours).
ENCODER_INK = EMBEDDING_COLORS
#: Status of a piece of study evidence (study-status map, general/4_synthesis).
STUDY_STATUS_COLORS = {"verified": "#2E7D4F", "partial": "#D8A23A", "waiting": "#E6E9EC",
                       "not_applicable": "#FFFFFF"}
STUDY_STATUS_LABELS = {"verified": "receipt verified / complete", "partial": "partial or under review",
                       "waiting": "waiting for evidence", "not_applicable": "not part of this stage"}
# === end general additions ===
# === A additions ===
# Group A (RQ1) model x dataset maps: one colour scale per quantity, fixed across figures.
A_ENTROPY_CMAP = "YlGnBu_r"  # Normalized entropy: dark = concentrated answers, light = near uniform.
A_AUC_CMAP = "Greens"  # ROC-AUC from 0.5 (chance, white) upwards.
A_RHO_CMAP = "PuOr"  # Spearman rho, diverging at 0 (purple = positive rank association).
A_CALIBRATION_CMAP = "RdBu_r"  # Mean confidence - accuracy: red over-confident, blue under-confident.
A_PREFERENCE_CMAP = "BrBG"  # Answer lean, diverging at the neutral answer (p = 0.5, level 0).
A_SPREAD_CMAP = "Oranges"  # SD over the nine regression levels.
A_SHIFT_COLOR = "#59636F"  # Joint - per-column shifts (one ink; the request modes are in the label).
A_MAP_FONT = 7  # Cell annotations at final print size (the 7 pt floor).
A_DOT_SIZE = 11  # One model (or dataset) dot in Group A strip plots.
A_TOLERANCE_COLOR = "#9C4A3C"  # A registered numerical tolerance (A0); never a data series.
A_ENCODER_BAND = "#E8E1F0"  # Range of encoder-encoder agreement (A3 reference band).
A_ENCODER_INK = "#5B4A7A"
A_NULL_BAND = "#E3E8EC"  # Permutation / chance reference (A3).
# === end A additions ===
# === A_synthesis additions ===
#: Model fingerprint: cells with a better side are coloured by the model's standing among the
#: measured models (BrBG: green = better than most, brown = worse); descriptive cells (no better
#: side) by their value rank in one neutral purple ramp. Never the family hues: those stay on the
#: family strip and labels.
SYNTH_STANDING_CMAP = "BrBG"
SYNTH_VALUE_CMAP = "Purples"
SYNTH_CORRELATION_CMAP = "RdBu_r"  # Spearman rho between model-level measures; 0 is white.
SYNTH_DEVIATION_CMAP = "BrBG"  # Dataset x model quality minus the dataset's cohort median.
SYNTH_DEVIATION_LIMIT = 0.25
SYNTH_CELL_FONT = 7
SYNTH_FINGERPRINT_SIZE = (WIDTH_FULL, 4.3)
SYNTH_CORRELATION_SIZE = (WIDTH_FULL, 4.2)
SYNTH_MAP_SIZE = (WIDTH_FULL, 4.6)
SYNTH_DATASET_SIZE = (WIDTH_FULL, MAX_HEIGHT)
# === end A_synthesis additions ===
# === B additions ===
# === end B additions ===
# === C additions ===
# Group C (Strands 2B) figures, src/visualize/group_c.py. Arms keep STRANDS_COLORS; TAR and the
# label-trained classifier keep TAR_COLOR / PROBE_COLOR; the B1 zero-shot cohort is context only.
C_COHORT_BAND = "#E3E6EA"  # Range of the B1 decision-model cohort's mean gains (joint view).
C_COHORT_MEDIAN = "#7C858E"  # The cohort's median model (dashed).
C_LAYER_LINES = {12: "--", 24: "-"}  # Hidden-state layer: 12 dashed and open, 24 solid and filled.
C_PART_LINES = {0: "-", 1: "--", 2: ":"}  # C0 cross-fit parts.
C_MAP_CMAP = EFFECT_CMAP  # Headroom-share maps: diverging at zero, positive = better than no text.
C_MAP_FONT = 7
C_BEST_EDGE = "#1F2328"  # Outline of the best arm in a dataset row / CI excluding zero.
# === end C additions ===


def apply() -> None:
    """Install the style. Call once, at the top of every notebook and plotting script."""
    mpl.rcParams.update(_RC)
    mpl.rcParams.update(_PROJECT_RC)

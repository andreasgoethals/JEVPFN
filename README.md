# DecisionLift

DecisionLift is an evaluation framework for turning text in tables into numerical features with decision models. It connects two questions. When several models read the same text and answer the same question, what do their probabilities capture? When those probabilities are added to a table, do predictions on held-out rows improve? A versioned suite defines the datasets, models, comparisons and evidence required to answer both questions.

JEVPFN is the first study. Its open-weight release pairs 16 decision models with 18 text-rich MulTaBench datasets. Each model sees the task description and the available text, once per text column and once with the available fields together. Row labels and structured predictors stay outside the request. The stored features are the positive-class probability for binary tasks, the class probabilities for multiclass tasks and nine ordered probabilities for regression. Empty text leaves the corresponding block missing.

The [extractor registry](config/general/2_feature_creation/extractors.yaml) records the model repository, exact checkpoint revision and any separate base-model revision. Each published feature block also records the checksum of the staged checkpoint manifest and its inference settings. Hosted Jev is identified by its API model version.

## Running and verifying a release

From a checkout, install the evaluation and notebook extras with `python -m pip install -e ".[evaluation,notebooks]"`. Use the same environment for these commands.

```bash
python -m decisionlift list
python -m decisionlift run --suite decisionlift-v1 --component strands --plan
python -m decisionlift verify --suite decisionlift-v1
python -m decisionlift collect --suite decisionlift-v1
python -m decisionlift report --suite decisionlift-v1 --site output/site
python -m decisionlift report --notebooks
```

A suite pins its datasets, components, gates, metrics and aggregation rules. Planning a component checks its required cells, registered owners and scientific versions. Verification reproduces the published measurements from their named evidence. The study's production evaluations retain their own execution gates. `score --suite decisionlift-v1 --evaluation A2` validates the scientific export and reproduces its scores. A1 and A3 use the same command with their evaluation name. For B1, `score` joins saved outer-test predictions to local labels by row ID. Full verification checks the source evidence, reproduces the Group A records from their scientific exports and recomputes available predictive scores using the official folds. The spot re-execution command currently prints a sampling plan. Independently rerunning inference is a separate verification step. A compact evidence file produced on another platform can be supplied under `results/<suite>/artifacts/evidence/sha256/<digest>` to verify its record without installing it as a live runtime acceptance.

The provisional headline averages the paired gain across the selected structured predictors and then weights datasets equally. A structured baseline above 0.98 has too little remaining headroom for a stable relative gain. Its raw difference stays in the downloadable paired-gains table. A partial submission receives a coverage count while it awaits the common comparison panel.

The results have three layers. Bulk evidence stays on project storage. The small JSON records in `results/<suite>/<evaluation>/<component>/` describe each dataset, measured configuration, revision and artifact checksum. `collect` rebuilds the summary tables from these records. The [framework notebook](notebooks/general/5_framework_results.ipynb) and the static results site read those summaries. The generated directory contains a static Hugging Face Space and downloadable CSVs. Only release-approved tables belong there. Raw text, model weights, qualified runtime receipts and private deployment settings stay on their respective storage tiers. [Static Spaces documentation](https://huggingface.co/docs/hub/spaces-sdks-static)


## Layout

| Path | Contents |
|---|---|
| [`decisionlift/core`](decisionlift/core) | Interfaces, registry, capabilities, versions and provenance, shared utilities. Imports nothing else in the package. |
| [`decisionlift/datasets`](decisionlift/datasets) | One file per dataset (`DATASET`), plus the shared MulTaBench loader. |
| [`decisionlift/models`](decisionlift/models) | `decision/` (`MODEL`), `embedders/` (`EMBEDDER`), `encoders/` (label-trained, `ENCODER`), `predictors/` (`PREDICTOR`), `native/` (raw-text systems, `SYSTEM`). |
| [`decisionlift/features`](decisionlift/features) | Questions, decision requests, per-dataset SQLite stores, extraction and PCA. |
| [`decisionlift/evaluations`](decisionlift/evaluations) | `A/` (A1-A3), `B/` (B1-B6), `gates/` (0, A0, B0), `common/` (shared protocol). One `EVALUATION` per gate or experiment. |
| [`decisionlift/results`](decisionlift/results) | Prediction artifacts, versioned score records, scoring, verification and aggregate tables. |
| [`decisionlift/reporting`](decisionlift/reporting) | Style, `FigureSaver`, every figure, the notebook runner. |
| [`decisionlift/platform`](decisionlift/platform) | Executors: `local.py` and `vsc/` (Slurm, storage, containers, staging). |
| [`decisionlift/suites`](decisionlift/suites) | Named, versioned suites (`decisionlift-v1.yaml`). |
| [`study/`](study) | Study-specific audits, analysis and paper figures for JEVPFN. The framework runs independently of this package. |
| [`src/jev`](src/jev) | The two byte-frozen tokenizers only. |

[`tests/test_import_boundaries.py`](tests/test_import_boundaries.py) enforces the dependency rules. [`config/structure.yaml`](config/structure.yaml) (layout v6) maps every gate and experiment to its config, notebook and output folder.

## Adding a component

Add one module to the matching package and define its attribute. The registry discovers it, `python -m decisionlift list` shows it, and the gate checks (interface conformance, unique names, capability declarations, dataset metadata) cover it. No dispatch code changes.

Every model component declares uniform capability flags ([`capabilities.py`](decisionlift/core/capabilities.py)): `access` (`open_weight` or `api`), `training` (`zero_shot` or `label_trained`) and optional extras such as `hidden_states`. A label-trained representation exposes `fit(dataset, fold)` and is fitted inside each outer training partition. Evaluations select by these flags, never by name. B1 reads zero-shot decision models, B2 every zero-shot embedder, and B3 every label-trained representation, whether an encoder, an embedder or an adapted decision model.

- **Dataset**: `decisionlift/datasets/<name>.py` with `DATASET`, whose `meta` is a `DatasetMeta` (source and revision, task, target, text columns, original classes with sourced meanings, licence, split protocol) and whose `load()` returns the rows.
- **Decision model**: `decisionlift/models/decision/<name>.py` with `MODEL`, usually an instance of a shared runtime family in `_families.py`. The optional `hidden_states` capability (`decisionlift/core/capabilities.py`) declares exposed internal states; no release model declares it.
- **Embedder**: `decisionlift/models/embedders/<name>.py` with `EMBEDDER`. B2 plans every registered embedder, and B3 adds a label-trained classifier on each one.
- **Label-trained encoder**: `decisionlift/models/encoders/<name>.py` with `ENCODER` (`source` embedder or decision_model). B3 fits every registered one inside each outer training partition through its `fit` interface. TAR is the release encoder.
- **Predictor**: `decisionlift/models/predictors/<name>.py` with `PREDICTOR`, or `decisionlift/models/native/<name>.py` with `SYSTEM` for raw-text systems.

**Without forking.** Another project adds any of these, as well as evaluations (`EVALUATION`) and suites (`SUITE`), in its own repository. It can declare an entry point in the `decisionlift.plugins` group of its package; each entry point names a module, imported with its submodules. Or it can point `--include <dir>` / `DECISIONLIFT_PLUGINS` at a directory of plug-in files. Name collisions fail loudly, and `list` shows each external component's origin.

The reviewed release configs still fix which decision models and predictors a published run includes. Embedders must also be listed in [`embedding_models.yaml`](config/general/2_feature_creation/embedding_models.yaml). Production extraction for a new decision model requires its signed native Experiment 0 review.

## The JEVPFN study

Use the [study registry](config/structure.yaml) to find each experiment's configuration, notebook and output folder. The general notebooks cover [data and questions](notebooks/general/1_data_and_questions.ipynb), [feature creation](notebooks/general/2_feature_creation.ipynb), [study coverage](notebooks/general/3_study_audit.ipynb) and [synthesis](notebooks/general/4_synthesis.ipynb).

| Research question | Experiments |
|---|---|
| **A. What do the probabilities capture?** | [A1](notebooks/A/A1.ipynb) compares model outputs on identical text. [A2](notebooks/A/A2.ipynb) changes wording, field order or answer order one at a time, with unchanged replays as controls. [A3](notebooks/A/A3.ipynb) tests whether nearby texts in a frozen embedding also receive similar decisions. |
| **B. When do decision features improve prediction?** | Seven fixed predictors compare [decision features](notebooks/B/B1.ipynb), [frozen embeddings and combined inputs](notebooks/B/B2.ipynb) and [supervised text representations](notebooks/B/B3.ipynb). [B4](notebooks/B/B4.ipynb) compares three native-text systems. [B5](notebooks/B/B5.ipynb) varies the amount of labelled training data. [B6](notebooks/B/B6.ipynb) examines when and why gains occur. |

In B6, the structured baseline’s remaining headroom is also the denominator of the relative gain. Its association with that gain is descriptive. The within-task raw score differences give a separate check on whether text actually helps more where the baseline is weaker.

The former Group C (Strands hidden states and adaptation) lives in the separate DecisionSubtext repository.

## Evaluation design

All representations share five outer folds. Within each predictor, the structured baseline includes the same text-availability flags as the augmented arms. PCA fits only on training rows, either retaining 32 components per text column or 64 jointly. The frozen encoders are E5-small-v2, E5-large-v2 and Qwen3-Embedding-0.6B. TAR adapts E5-small-v2 on the training part of each outer fold. TabSTAR v1.1, ConTextTab and AutoGluon Multimodal provide whole-system references.

The headline scores are ROC-AUC for binary tasks, macro one-vs-rest ROC-AUC for multiclass tasks and R² for regression. The unit of comparison is a dataset. For each of seven predictors, the [analysis plan](config/general/4_synthesis/analysis.yaml) compares decision features with structured inputs alone, frozen E5-small and supervised E5-small. One Holm correction covers these 21 primary contrasts. The [release configuration](config/B/B1.yaml) fixes the participating decision models before scores are examined.

The open-weight design specifies 79,539 predictor configurations in B, or 397,695 outer fits before inner fits or qualification. A separately funded Jev 1.14 release would add 3,969 configurations and reuse shared controls. These counts describe the design. Completed scientific results require the corresponding saved exports.

## Available evidence

The open-weight cohort has joint and per-column features for all 288 model–dataset combinations and vectors from three encoders on all 18 datasets. Group A covers all 16 models. A2 measures each intervention against the unchanged request executed in the same run. For Strands 2B, 11 datasets reproduced the archived probabilities exactly. On seven datasets some fresh probabilities differed by up to 0.0192. The export retains those differences alongside the paired effects. The earlier B0 campaign was stopped. A fresh qualification run is pending, and the release has no Group B predictive scores yet. Full hosted Jev extraction is incomplete. Two separately versioned extensions measure response bias from the full feature stores (A1) and answer-meaning reversal on binary and regression tasks (A2). Their scores become available when their complete native exports pass verification. Published results from the earlier protocols retain their original identities. The [study-status figure](notebooks/general/4_synthesis.ipynb) shows which receipt supports each stage. Passing [0](notebooks/general/0.ipynb) qualifies extraction. [A0](notebooks/A/A0.ipynb) checks native replay, answer-meaning reversals and geometry, and [B0](notebooks/B/B0.ipynb) qualifies predictor fitting. For three models whose probabilities depend on the inference batch, A2 keeps the original companion requests and their order fixed during each intervention. Each scientific run uses the evidence required for its own inputs and runtime.

## Local setup

From the local repository root in Windows PowerShell, initialize the pinned submodules and create a Python 3.12 environment. The editable install (distribution `decisionlift`) reads configuration from the checkout; run commands from the repository root. Model runtimes are separate.

```powershell
git submodule update --init
py -3.12 -m venv --prompt DecisionLift .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,notebooks,control]"
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name decisionlift --display-name "DecisionLift"
```

Then pin every shared package to the exact version in the VSC CPU image, so a local pass
does not fail on the cluster because of the environment. Rerun it after any other install;
`tests/test_environment_parity.py` fails with the differing packages when the venv drifts.

```powershell
.\.venv\Scripts\python.exe -m pip install @(.\.venv\Scripts\python.exe -c "from decisionlift.core.utils.config import load_yaml; [print(f'{k}=={v}') for k,v in load_yaml('0/control_runtime')['packages'].items()]")
```

Prepare the pinned data and questions, audit the inputs, and run the notebooks.

```powershell
.\.venv\Scripts\python.exe -m decisionlift.datasets.support.prepare
.\.venv\Scripts\python.exe -m decisionlift.features.questions.preparation
.\.venv\Scripts\python.exe -m decisionlift.features.questions.question_audit
.\.venv\Scripts\python.exe -m decisionlift.reporting.run_notebooks
.\.venv\Scripts\python.exe -m pytest -q
```

Check `$LASTEXITCODE` after each command and stop on failure. These commands do not launch
paid API calls or VSC inference. Preparation reuses verified downloads.
`decisionlift.features.questions.preparation --rebuild` regenerates the question stores transactionally while
preserving paid responses and features. The [CPU runtime specification](config/general/0/control_runtime.yaml) records the shared dependencies.

## Results and storage

Each notebook opens with its research question and an index of sections and figures. Each `<letter>_synthesis` notebook combines its group's experiments. Decision models keep one colour family per architecture throughout, with darker shades for larger models; `decisionlift/reporting/style.py` defines every colour. The local notebook runner executes fresh kernels and ends each notebook with its full printed summary. Use `--only GROUP/NAME` to execute one notebook or `--summaries-only` to rebuild the aggregate from saved reports. Paper figures are under `output/figures/<group>/<name>/`. Captions are in `output/figures/CAPTIONS.md` and collected summaries in `output/All_Results.md`.

| Artifact | Location relative to the appropriate storage root |
|---|---|
| Pinned raw data and permanent question stores | `data/raw/`, `data/decision_inputs/` |
| Response and feature stores, portable snapshots and frozen vectors | `data/jev_cache/`, `data/decision_features/`, `data/text_embeddings/` |
| Operational logs and receipts | `output/<group>/<folder>/{logs,manifests}/` |
| Retained scientific records and compact exports | `output/<group>/<folder>/results/` |

VSC uses DATA for Git and compact records, GPFS PROJECT for persistent inputs, sealed runtimes and results, and native scratch for temporary working stores. Large joins and model runs execute on VSC. Local notebooks render verified results. [Transfer and validation tools](decisionlift/platform/vsc/transfer.py)

## Sources and citation

Prior work evaluates typed decisions on full table rows, and tab-jev already feeds Jev outputs to tabular predictors. This study isolates the contribution of text-derived decisions within fixed downstream predictors and examines how those decisions behave on common inputs. MulTaBench selected datasets on which supervised text adaptation added signal. The results describe this selected population. [Typed Decision Models on Tabular Data](https://arxiv.org/abs/2610.19536) · [tab-jev](https://github.com/edamame-labs/tab-jev) · [MulTaBench](https://arxiv.org/abs/2605.10616v3)

The pinned [decision-model](dm-library/SYNTHESIS.md) and [tabular-model](tfm-library/SYNTHESIS.md) libraries document the research sources. Cite the software using [CITATION.cff](CITATION.cff). The [MIT licence](LICENSE) covers project code. Datasets, weights and vendored code retain their own licences.

DecisionLift follows the [research project template](https://github.com/andreasgoethals/0.-Template).

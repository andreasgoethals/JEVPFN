# JEVPFN

A decision model reads a text field and answers a fixed question about the prediction task. Its answer probabilities can become columns in a table. JEVPFN studies what these numbers capture, how reliably they can be reproduced, and whether they help predict held-out outcomes.

The first release covers 18 text-rich MulTaBench datasets, 16 open-weight decision models and three frozen text encoders. Each decision model receives the same task description and available text, once per text column and once with all named text columns together. The questions contain no row labels or structured predictor values. Binary tasks produce one positive-class probability, multiclass tasks one probability per class, and regression tasks nine probabilities for ordered evidence levels. An empty input leaves its feature block missing.

The [extractor registry](config/general/2_feature_creation/extractors.yaml) records the model repository, exact checkpoint revision and any separate base-model revision. Each published feature block also records the checksum of the staged checkpoint manifest and its inference settings. Hosted Jev is identified by its API model version.

## Repository navigation

Use the [study registry](config/structure.yaml) to find each experiment's configuration, notebook and output folder. The general notebooks cover [data and questions](notebooks/general/1_data_and_questions.ipynb), [feature creation](notebooks/general/2_feature_creation.ipynb), [study coverage](notebooks/general/3_study_audit.ipynb) and [synthesis](notebooks/general/4_synthesis.ipynb).

| Research question | Experiments |
|---|---|
| **A. What do the probabilities capture?** | [A1](notebooks/A/A1.ipynb) compares model outputs on identical text. [A2](notebooks/A/A2.ipynb) changes wording, field order or answer order one at a time, with unchanged replays as controls. [A3](notebooks/A/A3.ipynb) tests whether nearby texts in a frozen embedding also receive similar decisions. |
| **B. When do decision features improve prediction?** | Seven fixed predictors compare [decision features](notebooks/B/B1.ipynb), [frozen embeddings and combined inputs](notebooks/B/B2.ipynb) and [supervised text representations](notebooks/B/B3.ipynb). [B4](notebooks/B/B4.ipynb) examines where gains occur. [B5](notebooks/B/B5.ipynb) varies the amount of labelled training data. [B6](notebooks/B/B6.ipynb) compares three native-text systems. |
| **C. What changes inside one decision model?** | [C1](notebooks/C/C1.ipynb) compares hidden states and answer probabilities from Strands 2B. [C2](notebooks/C/C2.ipynb) compares the released model with training its answer head, low-rank backbone adapters, or both. Conclusions from C apply to this model. |

## Evaluation design

All representations share five outer folds. Within each predictor, the structured baseline includes the same text-availability flags as the augmented arms. PCA fits only on training rows, either retaining 32 components per text column or 64 jointly. The frozen encoders are E5-small-v2, E5-large-v2 and Qwen3-Embedding-0.6B. TAR adapts E5-small-v2 on the training part of each outer fold. TabSTAR v1.1, ConTextTab and AutoGluon Multimodal provide whole-system references.

In C2, three copies of Strands are adapted inside each outer training fold. A training row with text receives decision probabilities from the copy that held it out. Test rows with text receive the average of all three copies. Rows with no text keep missing decision features. For regression, each copy learns its nine target bins using only the rows that update its weights. The resulting probabilities describe relative target levels. The [training recipe](config/C/C2.yaml) specifies how the checkpoint is chosen and what each model can see.

The headline scores are ROC-AUC for binary tasks, macro one-vs-rest ROC-AUC for multiclass tasks and R² for regression. The unit of comparison is a dataset. For each of seven predictors, the [analysis plan](config/general/4_synthesis/analysis.yaml) compares decision features with structured inputs alone, frozen E5-small and supervised E5-small. One Holm correction covers these 21 primary contrasts. The [release configuration](config/B/B1.yaml) fixes the participating decision models before scores are examined.

The open-weight design specifies 79,539 predictor configurations in B and 2,142 in C, or 408,405 outer fits before inner fits, adapter training or qualification. A separately funded Jev 1.14 release would add 3,969 configurations and reuse shared controls. These counts describe the design. Completed scientific results require the corresponding saved exports.

## Available evidence

The open-weight cohort has joint and per-column features for all 288 model–dataset combinations and vectors from three encoders on all 18 datasets. Group A covers all 16 models. A2 measures each intervention against the unchanged request executed in the same run. For Strands 2B, 11 datasets reproduced the archived probabilities exactly. On seven datasets some fresh probabilities differed by up to 0.0192. The export retains those differences alongside the paired effects. As of 2 December 2026 B0 qualification is in progress. Full hosted Jev extraction is incomplete. The [study-status figure](notebooks/general/4_synthesis.ipynb) shows which receipt supports each stage. Passing [0](notebooks/general/0.ipynb) qualifies extraction. [A0](notebooks/A/A0.ipynb) checks native replay and geometry, [B0](notebooks/B/B0.ipynb) qualifies predictor fitting, and [C0](notebooks/C/C0.ipynb) qualifies Strands hidden-state extraction and adaptation. For three models whose probabilities depend on the inference batch, A2 keeps the original companion requests and their order fixed during each intervention. Each scientific run uses the evidence required for its own inputs and runtime.

## Local setup

From the local repository root in Windows PowerShell, initialize the pinned submodules and create a Python 3.12 environment. The editable install reads configuration from the checkout. The Strands recipe tests also read publisher source from the pinned DM library. Model runtimes are separate.

```powershell
git submodule update --init
py -3.12 -m venv --prompt JEVPFN .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,notebooks,control]"
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name jevpfn --display-name "Python 3.12 (JEVPFN)"
```

Then pin every shared package to the exact version in the VSC CPU image, so a local pass
does not fail on the cluster because of the environment. Rerun it after any other install;
`tests/test_environment_parity.py` fails with the differing packages when the venv drifts.

```powershell
.\.venv\Scripts\python.exe -m pip install @(.\.venv\Scripts\python.exe -c "from src.utils.config import load_yaml; [print(f'{k}=={v}') for k,v in load_yaml('0/control_runtime')['packages'].items()]")
```

Prepare the pinned data and questions, audit the inputs, and run the notebooks.

```powershell
.\.venv\Scripts\python.exe -m src.data.prepare
.\.venv\Scripts\python.exe -m src.jev.preparation
.\.venv\Scripts\python.exe -m src.jev.question_audit
.\.venv\Scripts\python.exe -m src.utils.run_notebooks
.\.venv\Scripts\python.exe -m pytest -q
```

Check `$LASTEXITCODE` after each command and stop on failure. These commands do not launch
paid API calls or VSC inference. Preparation reuses verified downloads.
`src.jev.preparation --rebuild` regenerates the question stores transactionally while
preserving paid responses and features. The [CPU runtime specification](config/general/0/control_runtime.yaml) records the shared dependencies.

## Results and storage

Each notebook opens with its research question and an index of sections and figures. Each `<letter>_synthesis` notebook combines its group's experiments. Decision models keep one colour family per architecture throughout, with darker shades for larger models; `src/visualize/style.py` defines every colour. The local notebook runner executes fresh kernels and ends each notebook with its full printed summary. Use `--only GROUP/NAME` to execute one notebook or `--summaries-only` to rebuild the aggregate from saved reports. Paper figures are under `output_JEVPFN/figures/<group>/<name>/`. Captions are in `output_JEVPFN/figures/CAPTIONS.md` and collected summaries in `output_JEVPFN/All_Results.md`.

| Artifact | Location relative to the appropriate storage root |
|---|---|
| Pinned raw data and permanent question stores | `data/raw/`, `data/decision_inputs/` |
| Response and feature stores, portable snapshots and frozen vectors | `data/jev_cache/`, `data/decision_features/`, `data/text_embeddings/` |
| Operational logs and receipts | `output_JEVPFN/<group>/<folder>/{logs,manifests}/` |
| Retained scientific records and compact exports | `output_JEVPFN/<group>/<folder>/results/` |

VSC uses DATA for Git and compact records, GPFS PROJECT for persistent inputs, sealed runtimes and results, and native scratch for temporary working stores. Large joins and model runs execute on VSC. Local notebooks render verified results. [Transfer and validation tools](src/cluster/transfer.py)

## Sources and citation

Prior work evaluates typed decisions on full table rows, and tab-jev already feeds Jev outputs to tabular predictors. This study isolates the contribution of text-derived decisions within fixed downstream predictors and examines how those decisions behave on common inputs. MulTaBench selected datasets on which supervised text adaptation added signal. The results describe this selected population. [Typed Decision Models on Tabular Data](https://arxiv.org/abs/2610.19536) · [tab-jev](https://github.com/edamame-labs/tab-jev) · [MulTaBench](https://arxiv.org/abs/2605.10616v3)

The pinned [decision-model](dm-library/SYNTHESIS.md) and [tabular-model](tfm-library/SYNTHESIS.md) libraries document the research sources. Cite the software using [CITATION.cff](CITATION.cff). The [MIT licence](LICENSE) covers project code. Datasets, weights and vendored code retain their own licences.

## Template

JEVPFN uses the [research project template](https://github.com/andreasgoethals/0.-Template).

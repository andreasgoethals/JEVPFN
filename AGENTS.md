# Agent instructions — DecisionLift

Start with the [README](README.md) and [study configuration](config/). When working in the owner's local checkout, also consult the private manuals in `docs/` for the template, study design, literature and operational history. They are optional local references and must stay outside Git. Preserve unrelated local changes.

## Authorized work

- Since 28 October 2026, the owner permits committing and pushing reviewed DecisionLift changes.
  Later read-only/no-publication instructions take precedence. Publish only relevant
  changes; do not change branches, remotes or history without explicit instruction.
- The authorized campaign includes CPU-container cutover, verified output reset, fresh
  local/VSC Experiment 0 (then called 0A), review/acceptance and open-weight/encoder feature creation. The CPU and
  GPFS migrations passed; old DATA runtime and Lustre PROJECT copies were retired.
- Complete models may be downloaded as verified snapshots and merged locally, preserving
  existing Jev responses and the durable VSC copy. Partial models do not count as complete.
- Local Jev 1.14 may consume only the existing EUR 5 allowance authorized on 5 November,
  under the cumulative USD 5.50 ceiling and existing dataset allocations. Preserve all
  historical charges/reservations. No top-up or larger budget is approved. Test credit
  exhaustion and shared rate backoff before changing dispatch behavior.
- The current campaign covers the remaining Group A evaluations. Start a fresh B0 after
  both the A1 response-bias and A2 answer-meaning exports pass verification. Production
  Group B runs require a reviewed B0 and separate authorization.
- Environment setup applies to this project. Verify the actual interpreter. The owner permits
  this campaign to take priority over their own pending jobs on the same partition. Apply
  the smallest necessary increase to the competing job's Slurm nice value and record the
  job IDs and resulting priorities. Preserve running jobs, other users and shared environments.
- Plans and requested explanations belong in chat, not temporary planning documents.

## Scientific constraints

- The approved scope is A1 outputs/context, A2 controlled robustness, A3 geometry and B1–B6
  predictive utility, with general preparation and the qualification gates 0 (before feature
  creation), A0 and B0 (each before its group). Group C (Strands hidden states and adaptation)
  moved to the separate DecisionSubtext repository on 3 December 2026.
  Production extraction requires a signed native Experiment 0 review for each added provider.
  Compute full-store A1 reports on native Mindwell CPU and render their compact tables locally.
  Do not add grouped sensitivity,
  lexical baselines or selected-winner combinations. Microsoft remains excluded.
- Decision requests are deterministic and label-free: no generated questions, non-text
  row values, true row targets, class frequencies, target statistics or model feedback.
  Keep original class vocabularies and sourced meanings in each `decisionlift/datasets/` module.
  Regression uses all nine ordered probabilities; no mean-readout ablation is included.
  Empty text retains missing features. Never silently truncate decision inputs, drop
  rows/classes/features or cap training rows.
- Among precomputed representation arms, TAR fits the encoder to dataset labels only
  inside each outer training partition.
  Preserve its vendored source byte-for-byte and the exceptions documented in `docs/TAR.md`.
  Do not deploy future benchmark changes into active extraction consumers.
- Preserve `tokenization.py` and `decision_tokenization.py` byte-for-byte while audits
  use their fingerprints. Historical availability constants do not select active providers.
- Question, model and runtime contracts require actual evidence. Synthetic tests do not
  establish checkpoint/GPU compatibility, linguistic perfection or full-stage acceptance.

## Protected files and libraries

- Raw datasets, prepared inputs, permanent responses/features and checkpoints are protected.
  Never recursively clean them or a system temporary root; never force-add data/weights.
- Credentials must not enter tracked files, notebooks, reports or tool output. The owner
  authorized ignored `secrets/typesafe.local.json`; local Jev loads it automatically.
  Never transfer it to VSC. `TYPESAFE_API_KEY` takes precedence.
- `tfm-library/` and `dm-library/` are independent, pinned, read-only submodules. Read their
  instructions, summaries and source maps; do not edit, move, refresh, lint or test them.
  Their ignored `PROJECT_SPECIFIC.md` is the only permitted local-library exception.
- `vsc-library/` is entirely read-only, with no `PROJECT_SPECIFIC` exception. Use its guides
  and examples; keep project-specific choices in `docs/VSC.md`.
- Record library pins when evidence depends on them. Cite implementation snapshots by
  symbol. Shared corrections belong in the canonical libraries under `0. Literature`.
- Frozen data-source snapshots in `decisionlift/datasets/upstream/` are inspected, not executed.

## VSC access and campaign continuity

Reuse the owner's native Windows OpenSSH agent. If the certificate needs renewal, ask
once for `step ssh login --context VSC` and manual KU Leuven Authenticator approval.
Do not initiate login, install another agent, configure separate project credentials,
automate MFA or schedule authentication reminders.

Follow the bounded LF stdin-script method in TEMPLATE with `ssh.exe -F none -T`, strict
host-key verification, output markers and checked exit status. Empty output with exit 0
proves nothing. This project's verified gateway workaround starts the script with
`exec 2>&1`; the dated shell workaround is in `docs/VSC.md`. Inspect scoped remote
logs, files, quotas and Slurm state directly when relevant; run computational checks
through Slurm within the authorized scope.

Keep the DATA checkout frozen while any queued/running job or publisher consumes it.
Reconcile exact IDs, process identities, locks and recovery data before cutover. Deploy
reviewed local fixes only after validation and consumer-safe handover. Failed attempts
remain historical evidence; do not erase them to make a campaign look successful.

For parallel feature creation, use `feature_admission`, all ready datasets per staged
runtime, and dataset-partitioned encoders. Read workspace, byte and transfer limits from
[the scheduling configuration](config/general/0/scheduling.yaml). A reviewed scheduling
companion outside frozen source may replace the controller only with recorded hashes,
policy and original/execution identities. Never alter scientific inputs for admission.

The desktop progress monitor is disabled. Do not create an automation to watch a job
through completion. Use the current chat for requested checks; recurring reporting needs
an explicit request and grants no new execution or cleanup authority.

## Storage and repository layout

- Actual Git checkout and `.git`: DATA. Git operations remain there on VSC.
- Persistent inputs, models, sealed dependency containers, response stores, token counts,
  embeddings, predictions and large results: allocated GPFS PROJECT.
- Isolated mutable working stores and temporary build/compiler caches: native scratch.
  Share immutable GPFS PROJECT assets directly; avoid full working-set duplication.
- DATA also holds compact manifests and operational logs under the matching numbered
  `output` phases (`output_JEVPFN` before layout v5). Use validated export/import, never
  replace populated caches wholesale.

The durable allocation comes from ignored `.vsc-storage.local.json`,
`DECISIONLIFT_DURABLE_ROOT`, `DECISIONLIFT_PROJECT_ROOT` or `VSC_PROJECT_ROOT`.
`DECISIONLIFT_STAGING_ROOT` is an explicit working-set override, not durable authority. Never
silently fall back to DATA or stream bulk cross-mounted Lustre assets during B200 inference.
The owner excludes A100, including debug/MIG. Use Mindwell B200 and the validated native
CPU route. The controller image is selected by `control.active.json`; B200 model images
use `blackwell-cu130` and require staged-input, CUDA and real model contracts.

Retirement requires consumer checks, verified publication/recovery and scoped authorization.
Preserve resumable failures, referenced images and other projects. Check byte/file quotas;
never wipe shared scratch. Historical retention exceptions are documented in the VSC runbook.

Reusable Python belongs in the DecisionLift framework `decisionlift/` (layout v6,
owner-approved 4 December 2026; distribution `decisionlift`), whose dependency rules
`tests/test_import_boundaries.py` enforces: `core` (interfaces, registry, capabilities,
provenance, utilities; imports nothing else), `datasets` (one file per dataset with its
`DatasetMeta`; replaces datasets.yaml and dataset_semantics.yaml), `models` (one file per
decision model, embedder, label-trained encoder, predictor and native system), `features`
(questions, requests, stores, extraction, PCA), `evaluations` (`A`, `B` and `gates` modules
that never import across A/B, plus `common`), `results` (score schema), `reporting` (all
figures; no models or platform), `platform` (`local.py`, `vsc/`: Slurm, storage, containers,
staging, ledger, admission) and `suites`. Discovery is by registry only (built-in packages,
`decisionlift.plugins` entry points, `--include`/`DECISIONLIFT_PLUGINS` directories; name
collisions fail), so other projects extend DecisionLift without forking it. Every component
declares `access`, `training` and optional capabilities; evaluations select by capability,
never by name (B1 zero-shot decision models, B2 zero-shot embedders, B3 every label-trained
representation fitted inside outer training partitions). Never hard-code component lists. The study analysis lives in `study/`. It selects and arranges standard
reporting panels and holds the campaign audit; nothing in `decisionlift` imports it. `src/`
holds only the frozen tokenizers in `src/jev/`, imported solely through
`decisionlift/models/decision/runtimes/frozen_tokenizers.py`. Run modules as
`python -m decisionlift...` from the checkout root; never use PYTHONPATH or name a top-level
package after a standard-library module.
`config/structure.yaml` is the one layout registry (v6, 4 December 2026, after v5 of 3 December
and v4 owner-approved 26 November 2026). Every experiment and gate has exactly ONE name, used literally
as its phase ID, config file, output folder and notebook (`B3`: `config/B/B3.yaml`,
`output/B/B3/`, `notebooks/B/B3.ipynb`); the owner authorized renaming the earlier phase
IDs. Three top-level groups in study order: `general` (`0`, `1_data_and_questions`,
`2_feature_creation`, `3_study_audit`, `4_synthesis`, `5_framework_results`), `A` (A0–A3) and `B` (B0–B6),
each letter group with one `<letter>_synthesis`. The gates are 0 (before feature creation),
A0 and B0; 0B no longer exists. Notebooks live only in `notebooks/{general,A,B,paper}/`:
one per experiment or gate with its statistics inside. General stages keep descriptive phase IDs and a config folder
`config/general/<folder>/`; an experiment has one config file whose `sections:` hold further
named configurations (`B1/models`). Earlier names live only in the checksummed
`config/layout_aliases.yaml`, consulted for recorded paths, migration and re-keying; never
reintroduce them elsewhere or edit an alias version. Add folders and notebooks only through the
registry, and record paper placement under its `paper:` mapping, never in folder names. Move
existing output trees only with `decisionlift.platform.vsc.layout_migration` at a verified idle handover.
Do not create empty phase folders or duplicate question files. Permanent questions and
response/features use per-dataset SQLite stores. PowerShell must work on Windows
PowerShell 5.1; Bash/Slurm files use LF. Editable text is UTF-8.

## Notebooks, documentation and checks

- All notebooks run locally. Put functions/classes in source modules, not notebook cells.
  End each notebook with the complete printed report in section order.
- `decisionlift/reporting/style.py` owns colors/sizes. Use `FigureSaver`, PDF and inline display;
  inspect figures at final A4 widths and split dense views into readable panels.
  Captions describe the figure without repeating the title.
- Save figures to the one `output/figures/<notebook group>/<name>/` (grouping:
  `structure.figure_group`), captions to `figures/CAPTIONS.md`, the report to
  `output/All_Results.md` and other notebook records to `[<group>/]<folder>/<kind>/notebook/`;
  no per-folder copies. Previous-layout
  records go to the git-ignored `archive/` beside the output root (`paths.archive_dir`).
- Run `python -m pytest -q` before finishing. If notebooks or `decisionlift/reporting/` change,
  also run `python -m decisionlift.reporting.run_notebooks` and inspect every affected figure.
  Check lint and relevant shell syntax. Separate local checks from real VSC acceptance.
- Keep the README an orientation page; `docs/EXPERIMENTS.md` owns the scientific design,
  VSC the operational procedure, and AGENTS_MEMORY dated evidence. Link rather than repeat.
  Record substantive changes concisely in CHANGELOG, newest first, DD-MM-YYYY.
- Record cluster outcomes and reusable failure lessons with exact IDs/source identities.
  Submission is not completion. Keep docs uppercase, durable and concise; preserve historical
  evidence even when the current implementation changes.

## DecisionLift release evidence

Use the suite registry for components, dataset revisions and evaluation versions. Keep label-free
outer-fold predictions on PROJECT and compact score records on DATA. Read-only notebooks and
the offline site consume the same generated tables. Describe coverage and verification separately.
The frozen sources establish the input identities. The completed A exports establish behavioural
results. Predictive utility requires qualified Group B predictions. The headline rule awaits owner
confirmation before examining those outcomes.

#!/bin/bash -l
# Group C, C2: Strands learning from labels on ONE dataset x outer fold x trained cell
# (head_only | lora_only | lora_head): one fold, or --array=0-2 with argument 4 set to array.
# C0: `sbatch --job-name=jevpfn-c0-pilot C2_adaptation.slurm pilot TASK_TYPE CELL` qualifies three bounded cross-fits,
# scoring, fold assembly and durable readback on the smallest dataset of that task type.
# Size --time from the pilot: python -m src.evaluation.strands_adaptation --size-from PILOT.json
# Production requires training_enabled: true and reviewed pilot_acceptance. Head-only uses the complete C1 store.
#SBATCH --job-name=jevpfn-c2-adaptation
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=24:00:00
#SBATCH --output="output_JEVPFN/C/C2/logs/%x_%j.log"
#SBATCH --error="output_JEVPFN/C/C2/logs/%x_%j.log"
set -euo pipefail
source "${JEVPFN_EXECUTION_ROOT:-${VSC_DATA:?}/JEVPFN}/scripts/slurm/_execution_checkout.sh"
export JEVPFN_PHASE=C2 JEVPFN_STORAGE_MODE=strands_study
export JEVPFN_PROVIDER=strands
export JEVPFN_STAGING_ROOT="${JEVPFN_DURABLE_ROOT:?Select the allocated GPFS PROJECT root}"
export JEVPFN_CONDA_ENV="${JEVPFN_STAGING_ROOT}/JEVPFN/environments/strands"
MODE="${1:?Usage: sbatch C2_adaptation.slurm wine-stress | pilot | DATASET FOLD CELL}"
if [[ "$MODE" == pilot || "$MODE" == wine-stress ]]; then export JEVPFN_PHASE=C0 JEVPFN_STORAGE_MODE=native_fixture; fi
if [[ "$MODE" == wine-stress ]]; then
    ARGS=(--wine-stress --execute)
elif [[ "$MODE" == pilot ]]; then
    ARGS=(--pilot --execute)
    if [[ -n "${2:-}" ]]; then ARGS+=(--task-type "$2"); fi
    if [[ -n "${3:-}" ]]; then ARGS+=(--cell "$3"); fi
else
    FOLD="${2:?Outer fold 0-4}"
    CELL="${3:?Cell head_only | lora_only | lora_head}"
    case "$CELL" in head_only|lora_only|lora_head) ;; *) echo "Unknown cell: $CELL" >&2; exit 2 ;; esac
    ARGS=(--dataset "$MODE" --fold "$FOLD" --cell "$CELL" --execute)
fi
if [[ "$MODE" != wine-stress ]]; then
    case "${4:-}" in
        "") ;;
        0|1|2) ARGS+=(--part "$4") ;;
        array)
            case "${SLURM_ARRAY_TASK_ID:-}" in
                0|1|2) ARGS+=(--part "$SLURM_ARRAY_TASK_ID") ;;
                *) echo 'Submit array mode with --array=0-2' >&2; exit 2 ;;
            esac ;;
        finalize) ARGS+=(--finalize-only) ;;
        *) echo "Choose part 0, 1, 2, array or finalize" >&2; exit 2 ;;
    esac
fi
if [[ "${SLURM_JOB_PARTITION:-}" == batch_graniterapids ]]; then
    [[ "${4:-}" == finalize && "$MODE" != wine-stress ]] || { echo 'CPU workers only finalize completed parts' >&2; exit 2; }
    export JEVPFN_CONDA_ENV=JEVPFN
    unset JEVPFN_STORAGE_MODE
    source scripts/activate_conda.sh
    "${JEVPFN_PYTHON:?}" -m src.cluster.freeze
    exec "$JEVPFN_PYTHON" -m src.evaluation.strands_adaptation "${ARGS[@]}"
fi
source scripts/slurm/_provider_memory.sh
source scripts/slurm/_activate_env.sh
jevpfn_run "${JEVPFN_MONITOR_PYTHON:?}" -m src.cluster.monitor -- "${JEVPFN_PYTHON:?}" -m src.evaluation.strands_adaptation "${ARGS[@]}"

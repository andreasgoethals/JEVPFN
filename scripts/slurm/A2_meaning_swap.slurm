#!/bin/bash -l
#SBATCH --job-name=decisionlift-A2-meaning-swap
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --gpus-per-node=1
#SBATCH --time=06:00:00
#SBATCH --output="output/A/A2/logs/%x_%j.log"
#SBATCH --error="output/A/A2/logs/%x_%j.log"
# A2/meaning_swap (2 December 2026). Pass a dataset ID, or "pilots" for the registered
# qualifying datasets (writes A0 receipts). A full run requires this model's completed
# A2 run on the same frozen sample and runtime plus passing meaning-swap pilots.
set -euo pipefail
source "${DECISIONLIFT_EXECUTION_ROOT:-${VSC_DATA:?}/DecisionLift}/scripts/slurm/_execution_checkout.sh"
provider="${1:?Pass an open-weight provider}"
target="${2:?Pass pilots, an eligible dataset, or array followed by its datasets}"
if [[ "$target" == array ]]; then
    shift 2
    datasets=("$@")
    index="${SLURM_ARRAY_TASK_ID:?An array index is required}"
    if [[ ! "$index" =~ ^(0|[1-9][0-9]*)$ ]] || (( index >= ${#datasets[@]} )); then
        echo "Array index outside this submission's dataset list" >&2
        exit 2
    fi
    target="${datasets[index]}"
fi
export DECISIONLIFT_PHASE=A2 DECISIONLIFT_STORAGE_MODE=a2_replay DECISIONLIFT_PROVIDER="$provider" DECISIONLIFT_CONDA_ENV="$provider"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source scripts/slurm/_provider_memory.sh
source scripts/slurm/_activate_env.sh
if [[ "$target" == pilots ]]; then
  args=(--pilot-suite)
else
  args=(--dataset "$target")
fi
decisionlift_run "${DECISIONLIFT_MONITOR_PYTHON:?}" -m decisionlift.platform.vsc.monitor --host-step -- "${DECISIONLIFT_PYTHON:?}" -m decisionlift.evaluations.A.meaning_swap --provider "$provider" "${args[@]}"

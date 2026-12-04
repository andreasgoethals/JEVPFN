#!/bin/bash -l
#SBATCH --job-name=jevpfn-A2-meaning-swap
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
cd "${VSC_DATA:?}/JEVPFN"
provider="${1:?Pass an open-weight provider}"
target="${2:?Pass the dataset ID or pilots}"
source scripts/storage_environment.sh
export JEVPFN_PHASE=A2 JEVPFN_STORAGE_MODE=a2_replay JEVPFN_PROVIDER="$provider" JEVPFN_CONDA_ENV="$provider"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source scripts/slurm/_provider_memory.sh
source scripts/slurm/_activate_env.sh
if [[ "$target" == pilots ]]; then
  args=(--pilot-suite)
else
  args=(--dataset "$target")
fi
jevpfn_run "${JEVPFN_MONITOR_PYTHON:?}" -m decisionlift.platform.vsc.monitor --host-step -- "${JEVPFN_PYTHON:?}" -m decisionlift.evaluations.A.meaning_swap --provider "$provider" "${args[@]}"

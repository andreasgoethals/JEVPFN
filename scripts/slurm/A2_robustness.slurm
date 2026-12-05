#!/bin/bash -l
#SBATCH --job-name=decisionlift-A2-replay
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --gpus-per-node=1
#SBATCH --time=12:00:00
#SBATCH --output="output/A/A2/logs/%x_%j.log"
#SBATCH --error="output/A/A2/logs/%x_%j.log"
set -euo pipefail
cd "${VSC_DATA:?}/DecisionLift"
provider="${1:?Pass an open-weight provider}"
dataset="${2:?Pass the dataset ID}"
review="${3:?Pass the reviewed acceptance file}"
[[ -r "$review" ]] || { echo 'The replay acceptance file is unreadable.' >&2; exit 2; }
source scripts/storage_environment.sh
export DECISIONLIFT_PHASE=A2 DECISIONLIFT_STORAGE_MODE=a2_replay DECISIONLIFT_PROVIDER="$provider" DECISIONLIFT_CONDA_ENV="$provider"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source scripts/slurm/_provider_memory.sh
source scripts/slurm/_activate_env.sh
decisionlift_run "${DECISIONLIFT_MONITOR_PYTHON:?}" -m decisionlift.platform.vsc.monitor --host-step -- "${DECISIONLIFT_PYTHON:?}" -m decisionlift.evaluations.A.robustness --provider "$provider" --dataset "$dataset" --acceptance "$review"

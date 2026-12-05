#!/bin/bash -l
#SBATCH --job-name=decisionlift-A0-replay
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output="output/A/A0/logs/%x_%j.log"
#SBATCH --error="output/A/A0/logs/%x_%j.log"
set -euo pipefail
cd "${VSC_DATA:?}/DecisionLift"
source scripts/storage_environment.sh
export DECISIONLIFT_RUNTIME_PROFILE=blackwell-cu130 DECISIONLIFT_PHASE=A0 DECISIONLIFT_STORAGE_MODE=a0_pilot
export DECISIONLIFT_PROVIDER="${1:?Pass the qualified open-weight provider}"
export DECISIONLIFT_CONDA_ENV="$DECISIONLIFT_PROVIDER"
export DECISIONLIFT_STAGING_ROOT="${DECISIONLIFT_DURABLE_ROOT:?}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source scripts/slurm/_activate_env.sh
decisionlift_run "${DECISIONLIFT_MONITOR_PYTHON:?}" -m decisionlift.platform.vsc.monitor --host-step -- "${DECISIONLIFT_PYTHON:?}" -m decisionlift.evaluations.A.robustness --provider "$DECISIONLIFT_PROVIDER" --pilot-suite

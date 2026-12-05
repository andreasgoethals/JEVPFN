#!/bin/bash -l
# Stage checkpoints first. Independent bounded pilots use the Mindwell B200 partition.
# Pass PROVIDER and its optional environment prefix as script arguments.
#SBATCH --job-name=decisionlift-exp0-decision
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output="output/general/0/logs/%x_%j.log"
#SBATCH --error="output/general/0/logs/%x_%j.log"
set -euo pipefail
source "${VSC_DATA:?}/DecisionLift/scripts/storage_environment.sh"
export DECISIONLIFT_PHASE=0
# Arguments survive KU Leuven's clean batch environment; submitting-shell exports do not.
export DECISIONLIFT_PROVIDER="${1:?Usage: sbatch script.slurm PROVIDER [ENV_PREFIX] [PROJECT_ROOT]}"
export DECISIONLIFT_STAGING_ROOT="${3:-${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}}"
export DECISIONLIFT_CONDA_ENV="${2:-$DECISIONLIFT_STAGING_ROOT/DecisionLift/environments/$DECISIONLIFT_PROVIDER}"
cd "${VSC_DATA:?}/DecisionLift"
source scripts/slurm/_provider_memory.sh
source scripts/slurm/_activate_env.sh
python -m decisionlift.platform.vsc.preflight --gpu --stage before_extraction
decisionlift_run "${DECISIONLIFT_MONITOR_PYTHON:?}" -m decisionlift.platform.vsc.monitor -- "${DECISIONLIFT_PYTHON:?}" -m decisionlift.features.extraction.self_hosted --provider "$DECISIONLIFT_PROVIDER" --execute

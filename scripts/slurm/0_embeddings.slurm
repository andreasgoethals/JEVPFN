#!/bin/bash -l
# Reuse the compatible Clef environment without installing or changing any package.
#SBATCH --job-name=decisionlift-exp0-e5
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=00:15:00
#SBATCH --output="output/general/0/logs/%x_%j.log"
#SBATCH --error="output/general/0/logs/%x_%j.log"
set -euo pipefail
source "${VSC_DATA:?}/DecisionLift/scripts/storage_environment.sh"
export DECISIONLIFT_PHASE=0
export DECISIONLIFT_STAGING_ROOT="${2:-${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}}"
export DECISIONLIFT_CONDA_ENV="${1:-$DECISIONLIFT_STAGING_ROOT/DecisionLift/environments/cloudflare}"
cd "${VSC_DATA:?}/DecisionLift"
source scripts/slurm/_activate_env.sh
decisionlift_run "${DECISIONLIFT_MONITOR_PYTHON:?}" -m decisionlift.platform.vsc.monitor -- "${DECISIONLIFT_PYTHON:?}" -m decisionlift.platform.vsc.embedding_contracts --execute --encoder "${3:-e5_small_v2}"

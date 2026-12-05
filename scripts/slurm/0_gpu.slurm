#!/bin/bash -l
#SBATCH --job-name=decisionlift-exp0-gpu
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=00:10:00
#SBATCH --output="output/general/0/logs/%x_%j.log"
#SBATCH --error="output/general/0/logs/%x_%j.log"
set -euo pipefail
source "${VSC_DATA:?}/DecisionLift/scripts/storage_environment.sh"
export DECISIONLIFT_PHASE=0
export DECISIONLIFT_CONDA_ENV="${1:?Usage: sbatch script.slurm ENV_PREFIX [PROJECT_ROOT]}"
export DECISIONLIFT_STAGING_ROOT="${2:-${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}}"
cd "${VSC_DATA:?}/DecisionLift"
source scripts/slurm/_activate_env.sh
decisionlift_run python -m decisionlift.platform.vsc.preflight --gpu
echo 'GPU/import preflight finished; no model weights loaded and no modelling experiment run.'

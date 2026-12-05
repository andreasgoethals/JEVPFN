#!/bin/bash -l
#SBATCH --job-name=decisionlift-tar
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=24:00:00
#SBATCH --array=0-4
#SBATCH --output="output/B/B3/logs/%x_%A_%a.log"
#SBATCH --error="output/B/B3/logs/%x_%A_%a.log"
set -euo pipefail
source "${DECISIONLIFT_EXECUTION_ROOT:-${VSC_DATA:?}/DecisionLift}/scripts/slurm/_execution_checkout.sh"
export DECISIONLIFT_PHASE=B3
export DECISIONLIFT_STORAGE_MODE=tar_preparation
export DECISIONLIFT_CONDA_ENV=e5_tar
export DECISIONLIFT_RUNTIME_PROFILE=blackwell-cu130
export DECISIONLIFT_STAGING_ROOT="${DECISIONLIFT_DURABLE_ROOT:?Select the allocated GPFS PROJECT root}"
source scripts/slurm/_activate_env.sh
export TMPDIR="$XDG_CACHE_HOME/trainer"
mkdir -p "$TMPDIR"
decisionlift_run "${DECISIONLIFT_MONITOR_PYTHON:?}" -m decisionlift.platform.vsc.monitor --host-step -- "${DECISIONLIFT_PYTHON:?}" -m decisionlift.models.encoders.tar --dataset "${1:?Dataset ID}" --fold "${SLURM_ARRAY_TASK_ID:?}" --execute

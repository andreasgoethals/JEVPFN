#!/bin/bash -l
# One dataset, five outer-fold tasks; submit after its TAR training array succeeds.
#SBATCH --job-name=decisionlift-tar-pca
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output="output/B/B3/logs/%x_%A_%a.log"
#SBATCH --error="output/B/B3/logs/%x_%A_%a.log"
set -euo pipefail
source "${DECISIONLIFT_EXECUTION_ROOT:-${VSC_DATA:?}/DecisionLift}/scripts/slurm/_execution_checkout.sh"
export DECISIONLIFT_PHASE=B3
export DECISIONLIFT_CONDA_ENV=DecisionLift
export DECISIONLIFT_STAGING_ROOT="${DECISIONLIFT_DURABLE_ROOT:?Select allocated GPFS PROJECT}"
source scripts/slurm/_activate_env.sh
"${DECISIONLIFT_PYTHON:?}" -m decisionlift.models.encoders.tar --dataset "${1:?Pass dataset ID}" --fold "${SLURM_ARRAY_TASK_ID:?}" --pca --execute

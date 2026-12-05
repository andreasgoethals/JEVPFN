#!/bin/bash -l
# Submit independently for each dataset/encoder, before their GPU benchmark jobs.
#SBATCH --job-name=decisionlift-prepare-pca
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output="output/B/B2/logs/%x_%j.log"
#SBATCH --error="output/B/B2/logs/%x_%j.log"
set -euo pipefail
source "${DECISIONLIFT_EXECUTION_ROOT:-${VSC_DATA:?}/DecisionLift}/scripts/slurm/_execution_checkout.sh"
export DECISIONLIFT_PHASE=B2
export DECISIONLIFT_CONDA_ENV=DecisionLift
export DECISIONLIFT_STAGING_ROOT="${3:-${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}}"
source scripts/slurm/_activate_env.sh
python -m decisionlift.features.pca.prepare_pca --dataset "${1:?Pass dataset ID}" --encoder "${2:?Pass encoder ID}"

#!/bin/bash -l
#SBATCH --job-name=decisionlift-exp0-storage
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:05:00
#SBATCH --output="output/general/0/logs/%x_%j.log"
#SBATCH --error="output/general/0/logs/%x_%j.log"
set -euo pipefail
source "${VSC_DATA:?}/DecisionLift/scripts/storage_environment.sh"
export DECISIONLIFT_PHASE=0
export DECISIONLIFT_CONDA_ENV=DecisionLift
export DECISIONLIFT_STAGING_ROOT="${1:-${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}}"
cd "${VSC_DATA:?}/DecisionLift"
source scripts/slurm/_activate_env.sh
python -m decisionlift.platform.vsc.storage_contracts --execute

#!/bin/bash -l
# Submit from $VSC_DATA/DecisionLift after creating "output/general/0/logs".
#SBATCH --job-name=decisionlift-exp0-cpu
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
# Use the partition memory-per-core default.
#SBATCH --time=00:20:00
#SBATCH --output="output/general/0/logs/%x_%j.log"
#SBATCH --error="output/general/0/logs/%x_%j.log"
set -euo pipefail
source "${VSC_DATA:?}/DecisionLift/scripts/storage_environment.sh"
export DECISIONLIFT_PHASE=0
export DECISIONLIFT_CONDA_ENV=DecisionLift
export DECISIONLIFT_STAGING_ROOT="${1:-${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}}"
cd "${VSC_DATA:?}/DecisionLift"
source scripts/slurm/_activate_env.sh
decisionlift_failed=0
python -m decisionlift.core.utils.check_libraries || decisionlift_failed=1
python -m decisionlift.features.questions.question_audit --phase 0 || decisionlift_failed=1
python -m decisionlift.platform.vsc.preflight --verify-data --tests || decisionlift_failed=1
echo 'CPU preflight finished; this is not acceptance of the full experiment 0.'
exit "$decisionlift_failed"

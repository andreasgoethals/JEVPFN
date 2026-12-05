#!/bin/bash -l
#SBATCH --job-name=decisionlift-exp0-after
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=12:00:00
#SBATCH --output="output/B/B0/logs/%x_%j.log"
#SBATCH --error="output/B/B0/logs/%x_%j.log"
set -euo pipefail
source "${DECISIONLIFT_EXECUTION_ROOT:-${VSC_DATA:?}/DecisionLift}/scripts/slurm/_execution_checkout.sh"
export DECISIONLIFT_PHASE=B0 DECISIONLIFT_B0_WORKERS=3
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DECISIONLIFT_CONDA_ENV=DecisionLift
export DECISIONLIFT_STAGING_ROOT="${1:-${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}}"
source scripts/slurm/_activate_env.sh
python -m decisionlift.platform.vsc.preflight --stage B0 --verify-data --tests --cohort "${2:-open_weight}"

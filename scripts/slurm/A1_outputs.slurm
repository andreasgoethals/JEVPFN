#!/bin/bash -l
#SBATCH --job-name=decisionlift-A1-outputs
#SBATCH --clusters=mindwell
#SBATCH --account=lp_verbekelab
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --output="output/A/A1/logs/%x_%j.log"
#SBATCH --error="output/A/A1/logs/%x_%j.log"
set -euo pipefail
cd "${VSC_DATA:?}/DecisionLift"
source scripts/storage_environment.sh
export DECISIONLIFT_STAGING_ROOT="${DECISIONLIFT_DURABLE_ROOT:?}"
export DECISIONLIFT_CONDA_ENV=DecisionLift PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source scripts/activate_conda.sh
"${DECISIONLIFT_PYTHON:?}" -m decisionlift.evaluations.A.comparison_report "$@"

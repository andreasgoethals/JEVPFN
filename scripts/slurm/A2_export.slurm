#!/bin/bash -l
#SBATCH --job-name=decisionlift-A2-robustness-export
#SBATCH --clusters=mindwell
#SBATCH --account=lp_verbekelab
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output="output/A/A2/logs/%x_%j.log"
#SBATCH --error="output/A/A2/logs/%x_%j.log"
set -euo pipefail
source "${DECISIONLIFT_EXECUTION_ROOT:-${VSC_DATA:?}/DecisionLift}/scripts/slurm/_execution_checkout.sh"
export DECISIONLIFT_STAGING_ROOT="${DECISIONLIFT_DURABLE_ROOT:?}"
export DECISIONLIFT_CONDA_ENV=DecisionLift PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source scripts/activate_conda.sh
if [[ "${1:-}" == --meaning-swap ]]; then
    shift
    exec "${DECISIONLIFT_PYTHON:?}" -m decisionlift.evaluations.A.meaning_swap --export "$@"
fi
exec "${DECISIONLIFT_PYTHON:?}" -m decisionlift.evaluations.A.robustness_export "$@"

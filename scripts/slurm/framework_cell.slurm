#!/bin/bash -l
#SBATCH --clusters=mindwell
#SBATCH --account=lp_verbekelab
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
set -euo pipefail
source "${DECISIONLIFT_EXECUTION_ROOT:-${VSC_DATA:?}/DecisionLift}/scripts/slurm/_execution_checkout.sh"
export DECISIONLIFT_STAGING_ROOT="${DECISIONLIFT_DURABLE_ROOT:?}" DECISIONLIFT_CONDA_ENV=DecisionLift
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source scripts/activate_conda.sh
"${DECISIONLIFT_PYTHON:?}" -m decisionlift.platform.vsc.freeze
exec "${DECISIONLIFT_PYTHON:?}" -m decisionlift "$@"

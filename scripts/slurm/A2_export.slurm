#!/bin/bash -l
#SBATCH --job-name=jevpfn-A2-robustness-export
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
source "${JEVPFN_EXECUTION_ROOT:-${VSC_DATA:?}/JEVPFN}/scripts/slurm/_execution_checkout.sh"
export JEVPFN_STAGING_ROOT="${JEVPFN_DURABLE_ROOT:?}"
export JEVPFN_CONDA_ENV=JEVPFN PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source scripts/activate_conda.sh
if [[ "${1:-}" == --meaning-swap ]]; then
    shift
    exec "${JEVPFN_PYTHON:?}" -m decisionlift.evaluations.A.meaning_swap --export "$@"
fi
exec "${JEVPFN_PYTHON:?}" -m decisionlift.evaluations.A.robustness_export "$@"

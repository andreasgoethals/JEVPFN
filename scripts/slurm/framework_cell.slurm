#!/bin/bash -l
#SBATCH --clusters=mindwell
#SBATCH --account=lp_verbekelab
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
set -euo pipefail
source "${JEVPFN_EXECUTION_ROOT:-${VSC_DATA:?}/JEVPFN}/scripts/slurm/_execution_checkout.sh"
export JEVPFN_STAGING_ROOT="${JEVPFN_DURABLE_ROOT:?}" JEVPFN_CONDA_ENV=JEVPFN
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source scripts/activate_conda.sh
"${JEVPFN_PYTHON:?}" -m decisionlift.platform.vsc.freeze
exec "${JEVPFN_PYTHON:?}" -m decisionlift "$@"

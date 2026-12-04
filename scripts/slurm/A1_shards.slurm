#!/bin/bash -l
#SBATCH --job-name=jevpfn-A1-dataset
#SBATCH --clusters=mindwell
#SBATCH --account=lp_verbekelab
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --time=1-00:00:00
#SBATCH --output="output/A/A1/logs/%x_%A_%a.log"
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source scripts/storage_environment.sh
export JEVPFN_STAGING_ROOT="${JEVPFN_DURABLE_ROOT:?}" JEVPFN_CONDA_ENV=JEVPFN
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
source scripts/activate_conda.sh
if [[ "${1:-}" == --merge ]]; then
    "${JEVPFN_PYTHON:?}" -m decisionlift.evaluations.A.comparison_shards --merge
else
    "${JEVPFN_PYTHON:?}" -m decisionlift.evaluations.A.comparison_shards --index "${SLURM_ARRAY_TASK_ID:?}"
fi

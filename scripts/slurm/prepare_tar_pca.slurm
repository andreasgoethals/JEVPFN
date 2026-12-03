#!/bin/bash -l
# One dataset, five outer-fold tasks; submit after its TAR training array succeeds.
#SBATCH --job-name=jevpfn-tar-pca
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output="output_JEVPFN/B/B3/logs/%x_%A_%a.log"
#SBATCH --error="output_JEVPFN/B/B3/logs/%x_%A_%a.log"
set -euo pipefail
source "${JEVPFN_EXECUTION_ROOT:-${VSC_DATA:?}/JEVPFN}/scripts/slurm/_execution_checkout.sh"
export JEVPFN_PHASE=B3
export JEVPFN_CONDA_ENV=JEVPFN
export JEVPFN_STAGING_ROOT="${JEVPFN_DURABLE_ROOT:?Select allocated GPFS PROJECT}"
source scripts/slurm/_activate_env.sh
"${JEVPFN_PYTHON:?}" -m src.models.encoders.tar --dataset "${1:?Pass dataset ID}" --fold "${SLURM_ARRAY_TASK_ID:?}" --pca --execute

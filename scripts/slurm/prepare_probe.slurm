#!/bin/bash -l
# B3: prepare cross-fitted label-trained classifier features for one dataset/encoder
# (both views, five outer folds) before the predictor jobs that read them.
#SBATCH --job-name=jevpfn-prepare-probe
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output="output_JEVPFN/B/B3/logs/%x_%j.log"
#SBATCH --error="output_JEVPFN/B/B3/logs/%x_%j.log"
set -euo pipefail
source "${JEVPFN_EXECUTION_ROOT:-${VSC_DATA:?}/JEVPFN}/scripts/slurm/_execution_checkout.sh"
export JEVPFN_PHASE=B3
export JEVPFN_CONDA_ENV=JEVPFN
export JEVPFN_STAGING_ROOT="${3:-${JEVPFN_DURABLE_ROOT:-${JEVPFN_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${JEVPFN_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
source scripts/slurm/_activate_env.sh
args=()
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then args=(--fold "$SLURM_ARRAY_TASK_ID"); fi
python -m src.benchmark.utility.label_probe --dataset "${1:?Pass dataset ID}" --encoder "${2:?Pass encoder ID}" "${args[@]}"

#!/bin/bash -l
# B3: prepare cross-fitted label-trained classifier features for one dataset/encoder
# (both views, five outer folds) before the predictor jobs that read them.
#SBATCH --job-name=decisionlift-prepare-probe
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output="output/B/B3/logs/%x_%j.log"
#SBATCH --error="output/B/B3/logs/%x_%j.log"
set -euo pipefail
source "${DECISIONLIFT_EXECUTION_ROOT:-${VSC_DATA:?}/DecisionLift}/scripts/slurm/_execution_checkout.sh"
export DECISIONLIFT_PHASE=B3
export DECISIONLIFT_CONDA_ENV=DecisionLift
export DECISIONLIFT_STAGING_ROOT="${3:-${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
source scripts/slurm/_activate_env.sh
args=()
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then args=(--fold "$SLURM_ARRAY_TASK_ID"); fi
python -m decisionlift.evaluations.common.label_probe --dataset "${1:?Pass dataset ID}" --encoder "${2:?Pass encoder ID}" "${args[@]}"

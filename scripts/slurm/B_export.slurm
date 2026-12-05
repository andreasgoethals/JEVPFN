#!/bin/bash -l
# Group B: build ONE compact export ZIP for one experiment (B1, B2, B3, B4, B5 or B6).
#SBATCH --job-name=decisionlift-group-b-export
#SBATCH --clusters=mindwell
#SBATCH --account=lp_verbekelab
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output="output/%x_%j.log"
#SBATCH --error="output/%x_%j.log"
set -euo pipefail
STUDY="${1:?Pass B1, B2, B3, B4, B5 or B6}"
shift
case "$STUDY" in B1|B2|B3|B4|B5|B6) ;; *) echo "Unknown Group B study: $STUDY" >&2; exit 2 ;; esac
source "${DECISIONLIFT_EXECUTION_ROOT:-${VSC_DATA:?}/DecisionLift}/scripts/slurm/_execution_checkout.sh"
export DECISIONLIFT_STAGING_ROOT="${DECISIONLIFT_DURABLE_ROOT:?}"
export DECISIONLIFT_CONDA_ENV=DecisionLift PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source scripts/activate_conda.sh
"${DECISIONLIFT_PYTHON:?}" -m study.group_b_export --study "$STUDY" "$@"

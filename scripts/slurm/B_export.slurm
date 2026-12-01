#!/bin/bash -l
# Group B: build ONE compact export ZIP for one experiment (B1, B2, B3, B4, B5 or B6).
#SBATCH --job-name=jevpfn-group-b-export
#SBATCH --clusters=mindwell
#SBATCH --account=lp_verbekelab
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output="output_JEVPFN/%x_%j.log"
#SBATCH --error="output_JEVPFN/%x_%j.log"
set -euo pipefail
STUDY="${1:?Pass B1, B2, B3, B4, B5 or B6}"
shift
case "$STUDY" in B1|B2|B3|B4|B5|B6) ;; *) echo "Unknown Group B study: $STUDY" >&2; exit 2 ;; esac
source "${JEVPFN_EXECUTION_ROOT:-${VSC_DATA:?}/JEVPFN}/scripts/slurm/_execution_checkout.sh"
export JEVPFN_STAGING_ROOT="${JEVPFN_DURABLE_ROOT:?}"
export JEVPFN_CONDA_ENV=JEVPFN PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source scripts/activate_conda.sh
"${JEVPFN_PYTHON:?}" -m src.evaluation.benchmark_export --study "$STUDY" "$@"

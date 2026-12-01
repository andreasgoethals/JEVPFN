#!/bin/bash -l
# Group C: build ONE compact export ZIP for one experiment (C1 representations, C2 adaptation).
# The default log folder is C1's; submit C2 with its own folder (command-line options win):
#   sbatch --output=output_JEVPFN/C/C2/logs/%x_%j.log
#          --error=output_JEVPFN/C/C2/logs/%x_%j.log scripts/slurm/group_c_export.slurm C2
#SBATCH --job-name=jevpfn-group-c-export
#SBATCH --clusters=mindwell
#SBATCH --account=lp_verbekelab
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output="output_JEVPFN/C/C1/logs/%x_%j.log"
#SBATCH --error="output_JEVPFN/C/C1/logs/%x_%j.log"
set -euo pipefail
STUDY="${1:?Pass C1 or C2}"
case "$STUDY" in C1|C2) ;; *) echo "Unknown Group C study: $STUDY" >&2; exit 2 ;; esac
source "${JEVPFN_EXECUTION_ROOT:-${VSC_DATA:?}/JEVPFN}/scripts/slurm/_execution_checkout.sh"
export JEVPFN_STAGING_ROOT="${JEVPFN_DURABLE_ROOT:?}"
export JEVPFN_CONDA_ENV=JEVPFN PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source scripts/activate_conda.sh
"${JEVPFN_PYTHON:?}" -m src.evaluation.group_c --study "$STUDY"

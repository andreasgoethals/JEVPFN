#!/bin/bash -l
# After all three B200 cross-fits complete, verify and assemble their predictions on native GPFS.
# Arguments match C2_adaptation.slurm: DATASET FOLD CELL, or pilot TASK_TYPE CELL.
#SBATCH --job-name=jevpfn-c2-finalize
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output="output_JEVPFN/C/C2/logs/%x_%j.log"
#SBATCH --error="output_JEVPFN/C/C2/logs/%x_%j.log"
set -euo pipefail
[[ $# == 3 ]] || { echo 'Pass DATASET FOLD CELL or pilot TASK_TYPE CELL' >&2; exit 2; }
exec bash "${JEVPFN_EXECUTION_ROOT:-${VSC_DATA:?}/JEVPFN}/scripts/slurm/C2_adaptation.slurm" "$@" finalize

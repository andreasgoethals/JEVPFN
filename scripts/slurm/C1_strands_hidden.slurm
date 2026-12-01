#!/bin/bash -l
# Group C, C1: Strands hidden states (3 positions x layers 12/24, float16) for ONE dataset.
# Exactly the frozen feature-creation requests; resumable; publishes manifest.json when complete.
# Set extraction.enabled in C1 for production, or pass pilot as arg 4 for C0.
#SBATCH --job-name=jevpfn-c1-hidden
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=24:00:00
#SBATCH --output="output_JEVPFN/C/C1/logs/%x_%j.log"
#SBATCH --error="output_JEVPFN/C/C1/logs/%x_%j.log"
set -euo pipefail
source "${JEVPFN_EXECUTION_ROOT:-${VSC_DATA:?}/JEVPFN}/scripts/slurm/_execution_checkout.sh"
export JEVPFN_PHASE=C1 JEVPFN_STORAGE_MODE=strands_study
export JEVPFN_PROVIDER=strands
# Arguments survive KU Leuven's clean batch environment; submitting-shell exports do not.
DATASET="${1:?Usage: sbatch C1_strands_hidden.slurm DATASET [ENV_PREFIX] [PROJECT_ROOT] [pilot|LIMIT]}"
if [[ "${4:-}" == pilot ]]; then export JEVPFN_PHASE=C0 JEVPFN_STORAGE_MODE=native_fixture; fi
export JEVPFN_STAGING_ROOT="${JEVPFN_DURABLE_ROOT:?Select the allocated GPFS PROJECT root}"
if [[ -n "${3:-}" && "$3" != "$JEVPFN_DURABLE_ROOT" ]]; then
    echo 'C1 reads and publishes directly on the selected GPFS PROJECT allocation.' >&2; exit 2
fi
export JEVPFN_CONDA_ENV="${2:-$JEVPFN_STAGING_ROOT/JEVPFN/environments/strands}"
source scripts/slurm/_provider_memory.sh
source scripts/slurm/_activate_env.sh
ARGS=(--dataset "$DATASET" --execute)
if [[ "${4:-}" == pilot ]]; then
    ARGS+=(--pilot)
elif [[ -n "${4:-}" ]]; then
    ARGS+=(--limit "$4")  # development only, no qualification receipt
fi
jevpfn_run "${JEVPFN_MONITOR_PYTHON:?}" -m src.cluster.monitor -- "${JEVPFN_PYTHON:?}" -m src.jev.strands_hidden "${ARGS[@]}"

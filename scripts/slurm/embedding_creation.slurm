#!/bin/bash -l
# Full frozen encoding is disabled until the shared embedding config is enabled.
# Weights must already be staged; reuse the compatible Clef container.
#SBATCH --job-name=jevpfn-embeddings
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=24:00:00
#SBATCH --output="output/general/2_feature_creation/logs/%x_%j.log"
#SBATCH --error="output/general/2_feature_creation/logs/%x_%j.log"
set -euo pipefail
source "${VSC_DATA:?}/JEVPFN/scripts/storage_environment.sh"
export JEVPFN_PHASE=feature_creation
JEVPFN_ENCODER="${1:?Pass e5_small_v2|e5_large_v2|qwen3_embedding_0_6b}"
export JEVPFN_CONDA_ENV="${2:-cloudflare}"
export JEVPFN_STAGING_ROOT="${3:-${JEVPFN_DURABLE_ROOT:-${JEVPFN_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${JEVPFN_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}}"
cd "${VSC_DATA:?}/JEVPFN"
source scripts/slurm/_activate_env.sh
JEVPFN_EMBEDDING_ARGS=(--encoder "$JEVPFN_ENCODER" --execute)
if [[ -n "${4:-}" ]]; then JEVPFN_EMBEDDING_ARGS+=(--dataset "$4"); fi
jevpfn_run "${JEVPFN_MONITOR_PYTHON:?}" -m decisionlift.platform.vsc.monitor -- "${JEVPFN_PYTHON:?}" -m decisionlift.features.extraction.text_embeddings "${JEVPFN_EMBEDDING_ARGS[@]}"

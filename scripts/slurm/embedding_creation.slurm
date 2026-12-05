#!/bin/bash -l
# Full frozen encoding is disabled until the shared embedding config is enabled.
# Weights must already be staged; reuse the compatible Clef container.
#SBATCH --job-name=decisionlift-embeddings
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
source "${VSC_DATA:?}/DecisionLift/scripts/storage_environment.sh"
export DECISIONLIFT_PHASE=feature_creation
DECISIONLIFT_ENCODER="${1:?Pass e5_small_v2|e5_large_v2|qwen3_embedding_0_6b}"
export DECISIONLIFT_CONDA_ENV="${2:-cloudflare}"
export DECISIONLIFT_STAGING_ROOT="${3:-${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}}"
cd "${VSC_DATA:?}/DecisionLift"
source scripts/slurm/_activate_env.sh
DECISIONLIFT_EMBEDDING_ARGS=(--encoder "$DECISIONLIFT_ENCODER" --execute)
if [[ -n "${4:-}" ]]; then DECISIONLIFT_EMBEDDING_ARGS+=(--dataset "$4"); fi
decisionlift_run "${DECISIONLIFT_MONITOR_PYTHON:?}" -m decisionlift.platform.vsc.monitor -- "${DECISIONLIFT_PYTHON:?}" -m decisionlift.features.extraction.text_embeddings "${DECISIONLIFT_EMBEDDING_ARGS[@]}"

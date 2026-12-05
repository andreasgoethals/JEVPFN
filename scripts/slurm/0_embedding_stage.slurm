#!/bin/bash -l
# Shared encoder assets are prepared on CPU, then included in the Clef working set.
#SBATCH --job-name=decisionlift-exp0-encoder-stage
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output="output/general/0/logs/%x_%j.log"
#SBATCH --error="output/general/0/logs/%x_%j.log"
set -euo pipefail
source "${VSC_DATA:?}/DecisionLift/scripts/storage_environment.sh"
cd "${VSC_DATA:?}/DecisionLift"
export DECISIONLIFT_STAGING_ROOT="${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}" DECISIONLIFT_CONDA_ENV=DecisionLift
source scripts/activate_conda.sh
for encoder in e5_small_v2 e5_large_v2 qwen3_embedding_0_6b; do
    "${DECISIONLIFT_PYTHON:?}" -m decisionlift.features.extraction.text_embeddings --stage --encoder "$encoder"
done

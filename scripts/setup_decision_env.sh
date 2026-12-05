#!/bin/bash -l
decisionlift_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]//\\//}")" && pwd)"
# Historical native environments. Current B200 setup uses setup_extractors and sealed images.
set -euo pipefail
DECISIONLIFT_SETUP_PROVIDER="${1:?Usage: bash scripts/setup_decision_env.sh cloudflare|intern|liquid|strands|perplexity|h2o|sii|kev|decision3|nimble}"
case "$DECISIONLIFT_SETUP_PROVIDER" in
    glide|mammoth|drex_max|knowline|sieve) echo 'This provider requires its isolated Blackwell container. Use decisionlift.platform.vsc.setup_extractors with the selected provider after the idle handover.' >&2; exit 2 ;;
    liquid_lfm3) echo 'd1-2B requires its isolated Blackwell container. Use python -m decisionlift.platform.vsc.setup_extractors --provider liquid_lfm3 --execute --watch.' >&2; exit 2 ;;
    cloudflare) DECISIONLIFT_SETUP_EXTRA=clef ;;
    intern) DECISIONLIFT_SETUP_EXTRA=intern ;;
    liquid) DECISIONLIFT_SETUP_EXTRA=liquid ;;
    strands) DECISIONLIFT_SETUP_EXTRA=strands ;;
    perplexity) DECISIONLIFT_SETUP_EXTRA=perplexity ;;
    h2o|sii|kev|decision3|nimble) DECISIONLIFT_SETUP_EXTRA=decision-open ;;
    *) echo 'Unknown selected decision provider.' >&2; exit 2 ;;
esac
source "$decisionlift_script_dir/storage_environment.sh" || return 2 2>/dev/null || exit 2
cd "${VSC_DATA:?}/DecisionLift"
export DECISIONLIFT_STAGING_ROOT="${DECISIONLIFT_STAGING_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}"
export DECISIONLIFT_CONDA_ENV=DecisionLift
source scripts/activate_conda.sh
"${DECISIONLIFT_PYTHON:?}" -c 'from decisionlift.platform.vsc.maintenance import require_idle_vsc; require_idle_vsc()'
export CONDA_PKGS_DIRS="$DECISIONLIFT_STAGING_ROOT/DecisionLift/checkpoints/conda_packages"
export PIP_CACHE_DIR="$DECISIONLIFT_STAGING_ROOT/DecisionLift/checkpoints/pip_cache"
export HF_HOME="$DECISIONLIFT_STAGING_ROOT/DecisionLift/checkpoints/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
"$DECISIONLIFT_PYTHON" -m decisionlift.features.extraction.checkpoints --provider "$DECISIONLIFT_SETUP_PROVIDER"
export DECISIONLIFT_CONDA_ENV="$DECISIONLIFT_STAGING_ROOT/DecisionLift/environments/$DECISIONLIFT_SETUP_PROVIDER"
if [[ ! -x "$DECISIONLIFT_CONDA_ENV/bin/python" ]]; then
    conda create --yes --prefix "$DECISIONLIFT_CONDA_ENV" python=3.12 pip
fi
source scripts/activate_conda.sh
if [[ "$DECISIONLIFT_SETUP_PROVIDER" == perplexity ]]; then
    # Publisher requirements differ from other environments. Verify before installing.
    DECISIONLIFT_REQUIREMENTS="$DECISIONLIFT_STAGING_ROOT/DecisionLift/checkpoints/decision_models/perplexity/requirements.txt"
    # A fresh environment has no project dependencies yet: this check uses only stdlib.
    "$DECISIONLIFT_PYTHON" -c 'import hashlib,json,sys; from pathlib import Path; p=Path(sys.argv[1]); m=json.loads((p.parent/"_JEVPFN_CHECKPOINT.json").read_text()); actual=hashlib.sha256(p.read_bytes()).hexdigest(); sys.exit(0 if actual==m["files"]["requirements.txt"] else "Publisher requirements changed")' "$DECISIONLIFT_REQUIREMENTS"
    "${DECISIONLIFT_PYTHON:?}" -m pip install 'torch==2.14.0' 'torchvision==0.29.0' --index-url https://download.pytorch.org/whl/cu126
    "$DECISIONLIFT_PYTHON" -m pip install -r "$DECISIONLIFT_REQUIREMENTS" -e '.[dev,token-audit]'
else
    "${DECISIONLIFT_PYTHON:?}" -m pip install 'torch==2.12.1' 'torchvision==0.27.1' --index-url https://download.pytorch.org/whl/cu126
    "$DECISIONLIFT_PYTHON" -m pip install -e ".[dev,token-audit,$DECISIONLIFT_SETUP_EXTRA]"
fi
"$DECISIONLIFT_PYTHON" -m pip check
"$DECISIONLIFT_PYTHON" -m decisionlift.features.extraction.token_audit --check-only --provider "$DECISIONLIFT_SETUP_PROVIDER"
"$DECISIONLIFT_PYTHON" -m decisionlift.platform.vsc.runtime_setup "$DECISIONLIFT_SETUP_PROVIDER"
if [[ "$DECISIONLIFT_SETUP_PROVIDER" == strands ]]; then
    echo 'Strands: causal-conv1d acceleration is not compiled here. GPU contracts must verify the available kernel path and measure throughput; do not launch full extraction on an unprofiled fallback.'
fi
echo "Prepared environment: $DECISIONLIFT_CONDA_ENV"
echo 'No inference or job submission performed. Actual GPU compatibility still requires the contract job.'

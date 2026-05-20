#!/usr/bin/env bash
# Run an SGLang server with opscope capturing only the model's
# forward pass.
#
# SGLang does NOT use an entry-point plugin system like vLLM, so we boot
# the dumper via opscope.autoload (PYTHONSTARTUP). All
# OPSCOPE_* env vars are honored exactly the same as in the vLLM wrapper.
#
# Prereq (one-time, into the same venv that runs sglang):
#   pip install -e general-soln/opscope
#
# Usage:
#   bash general-soln/opscope/scripts/run_sglang_dsr1_dump.sh \
#       [MODEL_PATH] [ADDITIONAL ARGS...]

set -euo pipefail

MODEL_DIR=${1:-${MODEL_DIR:-"/data/deepseek-ai/DeepSeek-R1/"}}
shift || true

export OPSCOPE_RUN_ID="${OPSCOPE_RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
export OPSCOPE_DIR="${OPSCOPE_DIR:-/tmp/opscope_dumps/${OPSCOPE_RUN_ID}}"
export OPSCOPE_MODE="${OPSCOPE_MODE:-dedup}"
export OPSCOPE_SKIP_WARMUP_STEPS="${OPSCOPE_SKIP_WARMUP_STEPS:-2}"
export OPSCOPE_CALLSITE="${OPSCOPE_CALLSITE:-0}"
export OPSCOPE_FRAMEWORK="${OPSCOPE_FRAMEWORK:-sglang}"

# Set OPSCOPE_TARGET to the SGLang architecture name (the class shown in
# SGLang's startup log), or to "module.path:ClassName[.method]" for an
# explicit target. Leave unset to capture every dispatcher call globally.
# Example for DeepSeek-R1:
#   export OPSCOPE_TARGET="DeepseekV3ForCausalLM"

mkdir -p "${OPSCOPE_DIR}"

# Resolve the autoload module path so PYTHONSTARTUP can pre-install the
# dumper inside the server process before SGLang imports the model.
AUTOLOAD_PATH=$(python3 -c "import opscope.autoload as a, sys; sys.stdout.write(a.__file__)")
export PYTHONSTARTUP="${AUTOLOAD_PATH}"

echo "[opscope] writing rank dumps to ${OPSCOPE_DIR}"
echo "[opscope] mode=${OPSCOPE_MODE} skip_warmup=${OPSCOPE_SKIP_WARMUP_STEPS} target=${OPSCOPE_TARGET:-<global>} framework=${OPSCOPE_FRAMEWORK}"
echo "[opscope] PYTHONSTARTUP=${PYTHONSTARTUP}"

exec python3 -m sglang.launch_server \
    --model-path "${MODEL_DIR}" \
    --tp 8 \
    --trust-remote-code \
    --disable-cuda-graph \
    "$@"

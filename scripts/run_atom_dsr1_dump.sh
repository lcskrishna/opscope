#!/usr/bin/env bash
# Run ATOM (https://github.com/ROCm/ATOM) with opscope capturing every
# dispatcher op. ATOM is a lightweight vLLM-like AITER-optimized runtime;
# it does NOT expose an entry-point plugin system, so we wire opscope in
# via op_shape_dumper's PYTHONSTARTUP autoload module (same mechanism as
# the SGLang wrapper).
#
# Prereq (one-time, in the same venv as ATOM):
#   pip install -e general-soln/opscope
#
# ATOM lives in https://github.com/ROCm/ATOM and is normally installed
# inside the rocm/atom-dev:latest Docker image (or built from source with
# `pip install ./ATOM`).
#
# Usage:
#   bash general-soln/opscope/scripts/run_atom_dsr1_dump.sh \
#       [MODEL_PATH] [ADDITIONAL ARGS...]

set -euo pipefail

MODEL_DIR=${1:-${MODEL_DIR:-"deepseek-ai/DeepSeek-R1"}}
shift || true

export OPSCOPE_RUN_ID="${OPSCOPE_RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
export OPSCOPE_DIR="${OPSCOPE_DIR:-/tmp/opscope_dumps/${OPSCOPE_RUN_ID}}"
export OPSCOPE_MODE="${OPSCOPE_MODE:-dedup}"
export OPSCOPE_SKIP_WARMUP_STEPS="${OPSCOPE_SKIP_WARMUP_STEPS:-2}"
export OPSCOPE_CALLSITE="${OPSCOPE_CALLSITE:-0}"
export OPSCOPE_FRAMEWORK="${OPSCOPE_FRAMEWORK:-atom}"

# Set OPSCOPE_TARGET to one of ATOM's registered architectures (e.g.
# DeepseekV3ForCausalLM, Qwen3MoeForCausalLM, MiniMaxM2ForCausalLM) to
# scope capture to that model's forward only. Leave unset to capture
# every dispatcher call globally. Use `module.path:ClassName[.method]`
# for explicit targeting.
# Example for DeepSeek-R1 (uses ATOM's DeepseekV3ForCausalLM impl):
#   export OPSCOPE_TARGET="DeepseekV3ForCausalLM"

mkdir -p "${OPSCOPE_DIR}"

# Resolve the autoload module path so PYTHONSTARTUP can pre-install
# opscope inside the ATOM server process before any models are imported.
AUTOLOAD_PATH=$(python3 -c "import opscope.autoload as a, sys; sys.stdout.write(a.__file__)")
export PYTHONSTARTUP="${AUTOLOAD_PATH}"

echo "[opscope] writing rank dumps to ${OPSCOPE_DIR}"
echo "[opscope] mode=${OPSCOPE_MODE} skip_warmup=${OPSCOPE_SKIP_WARMUP_STEPS} target=${OPSCOPE_TARGET:-<global>} framework=${OPSCOPE_FRAMEWORK}"
echo "[opscope] PYTHONSTARTUP=${PYTHONSTARTUP}"

# IMPORTANT: --enforce-eager disables ATOM's piecewise torch.compile +
# CUDA graph capture. Without it, dispatcher calls inside compiled
# regions are replayed and won't appear in the dumps. (Same caveat as
# vLLM's --enforce-eager and SGLang's --disable-cuda-graph.)
exec python3 -m atom.entrypoints.openai_server \
    --model "${MODEL_DIR}" \
    --kv_cache_dtype fp8 \
    -tp 8 \
    --enforce-eager \
    "$@"

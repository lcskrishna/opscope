#!/usr/bin/env bash
# Wraps the existing DeepSeek-R1 TP8 vLLM serve command with the
# opscope plugin enabled. Each TP worker writes a per-rank
# JSONL dump into $OPSCOPE_DIR; merge + gen_tests CLIs convert those
# into a catalog and pytest skeletons.
#
# Prereq (one-time, into the same venv that runs vllm):
#   pip install -e general-soln/opscope
#
# Usage:
#   bash opscope/scripts/run_dsr1_tp8_aiter_dump.sh \
#       [/path/to/MODEL_DIR]
#
# After the server is up and you've sent at least one request,
# stop the server and run:
#   opscope-merge --in "$OPSCOPE_DIR" --out "$OPSCOPE_DIR/catalog.json"
#   opscope-gen-tests --catalog "$OPSCOPE_DIR/catalog.json" \
#                     --out "$OPSCOPE_DIR/generated_tests"

set -euo pipefail

export VLLM_PLUGINS="${VLLM_PLUGINS:-opscope}"
export OPSCOPE_RUN_ID="${OPSCOPE_RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
export OPSCOPE_DIR="${OPSCOPE_DIR:-/tmp/opscope_dumps/${OPSCOPE_RUN_ID}}"
export OPSCOPE_MODE="${OPSCOPE_MODE:-both}"
export OPSCOPE_SKIP_WARMUP_STEPS="${OPSCOPE_SKIP_WARMUP_STEPS:-2}"
export OPSCOPE_CALLSITE="${OPSCOPE_CALLSITE:-1}"

# Optional: scope capture to a single model class using ModelOpInspector
# instead of installing a global TorchDispatchMode. Two accepted forms:
#   - vLLM architecture name resolved via the model registry, e.g.
#       export OPSCOPE_TARGET="DeepseekV3ForCausalLM"
#   - explicit "module.path:ClassName[.method]", e.g.
#       export OPSCOPE_TARGET="vllm.model_executor.models.deepseek_v2:DeepseekV3ForCausalLM"
# Leave unset for the original behaviour (capture every dispatcher op).
# export OPSCOPE_TARGET="DeepseekV3ForCausalLM"

mkdir -p "${OPSCOPE_DIR}"
echo "[opscope] writing rank dumps to ${OPSCOPE_DIR}"
echo "[opscope] mode=${OPSCOPE_MODE} skip_warmup=${OPSCOPE_SKIP_WARMUP_STEPS} target=${OPSCOPE_TARGET:-<global>}"

MODEL_PATH="${MODEL_PATH:-/data/deepseek-ai/DeepSeek-R1/}"
export  VLLM_USE_V1=1
export  VLLM_ROCM_USE_AITER=1
export  VLLM_ROCM_USE_AITER_PAGED_ATTN=0
export  VLLM_ROCM_USE_AITER_RMSNORM=1
export  VLLM_USE_AITER_TRITON_SILU_MUL=0
export HSA_NO_SCRATCH_RECLAIM=1

tensor_parallel_size=8

vllm serve ${MODEL_PATH} \
    --host 127.0.0.1 \
    --port 2000 \
    --tensor-parallel-size 8 \
    --no-enable-prefix-caching \
    --gpu-memory-utilization 0.95 \
    --enforce-eager \

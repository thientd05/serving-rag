#!/usr/bin/env bash
# Dense control (user-approved 2026-10-16): is the CacheBlend quality loss on Qwen3-30B-A3B MoE-specific?
# Qwen3-4B-Instruct-2507 W4A16 (RedHat, same generation/tokenizer/quant recipe, dense, ~4B params vs 3.3B active).
# Same harness, separate ledgers (results/quality_dense4b, results/kvdebug_dense4b*). LMCache supports
# Qwen3ForCausalLM natively (lmcache/v1/compute/models/utils.py:28-32); the other blend/patch.py items still apply.
#   python3 infra/remote.py run dense -- bash bench/run_dense.sh
set -u
cd "$(dirname "$0")/.."
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH HF_HUB_ENABLE_HF_TRANSFER=1
export MODEL_ID=RedHatAI/Qwen3-4B-Instruct-2507-quantized.w4a16 TOKENIZER=Qwen/Qwen3-4B-Instruct-2507
export MODEL_DIR=/root/models/dense4b
/root/venv/bin/hf download $MODEL_ID --local-dir $MODEL_DIR >/dev/null || exit 1
DS="musique_paper6 wikimqa_paper6"
step() { echo "[dense $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
q() { step $PY bench/quality.py --exp quality_dense4b --ds $DS "$@"; }
step env BLEND_DEBUG_KV=results/kvdebug_dense4b_layers.jsonl BLEND_DEBUG_LAYERS=all \
  $PY bench/quality.py --exp kvdebug_dense4b --ds musique_paper6 --limit 2 --system blend --r 1.0
q --system full
q --system full_sep
q --system blend --r 0.16
q --system blend --r 0.05
q --system blend --r 0.3
q --system blend --r 1.0
echo "[dense] batch finished"

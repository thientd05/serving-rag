#!/usr/bin/env bash
# Control on the paper's own model, Mistral-7B-Instruct-v0.2 (§7.1), same harness: does our LMCache blend path
# reproduce the paper's <= 0.02 loss at r ~ 15%? If yes, the loss on Qwen3 (MoE and dense) is model-specific;
# if no, look for a remaining problem in the blend path / harness. Minimal: MuSiQue + 2Wiki top-6, r 0.16 & 1.0.
#   python3 infra/remote.py run mistral -- bash bench/run_mistral.sh
set -u
cd "$(dirname "$0")/.."
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH HF_HUB_ENABLE_HF_TRANSFER=1
export MODEL_ID=mistralai/Mistral-7B-Instruct-v0.2 TOKENIZER=mistralai/Mistral-7B-Instruct-v0.2
export MODEL_DIR=/root/models/mistral7b
/root/venv/bin/hf download $MODEL_ID --local-dir $MODEL_DIR --include "*.json" --include "*.safetensors" --include "tokenizer*" >/dev/null || exit 1
[ -f $MODEL_DIR/config.json ] || { echo "STEP FAILED: config.json missing in $MODEL_DIR"; exit 1; }
DS="musique_paper6 wikimqa_paper6"
step() { echo "[mistral $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
q() { step $PY bench/quality.py --exp quality_mistral7b --mistral --ds $DS "$@"; }
q --system full_sep
q --system blend --r 0.16 --chunk-ctx prefix   # chunks prefilled behind BOS+instruction, as CB (BOS) does
q --system blend --r 0.16
q --system blend --r 1.0
echo "[mistral] batch finished"

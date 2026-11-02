#!/usr/bin/env bash
# dev host after night3 (2026-10-16, user asleep, minimal; ~55 min):
#  0. A10b: MultiNews blend r=0.16 with a 40 GB LMCache store (see below).
#  1. Mistral-7B r=0.05: quality-vs-r on the paper's model (Fig. 16 range 5-18%), next to r=0.16/1.0 (quality_mistral7b).
#  2. Qwen3-30B-A3B r=0.8 with the B12 fix: Qwen3 misses G2 at r=0.5 (-0.048/-0.040) and meets it at r=1.0;
#     does any r < 1 meet it, and what TTFT is left then? Input for the phase-2 focus decision.
#   python3 infra/remote.py --id 56083610 run night4 -- bash bench/run_night4.sh
set -u
cd "$(dirname "$0")/.."
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
DS="musique_paper6 wikimqa_paper6"
step() { echo "[night4 $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
# A10b check: MultiNews blend went wrong from the 16th request on with the 20 GB LMCache store; same run with 40 GB
# (dev host: vLLM reports 59 GiB available RAM). If all 60 stay correct, store-full eviction is implicated.
step $PY bench/quality.py --ds multinews --system blend --r 0.16 --cpu-gb 40
step env MODEL_ID=mistralai/Mistral-7B-Instruct-v0.2 TOKENIZER=mistralai/Mistral-7B-Instruct-v0.2 \
  MODEL_DIR=/root/models/mistral7b $PY bench/quality.py --exp quality_mistral7b --mistral --ds $DS --system blend --r 0.05
step $PY bench/quality.py --ds $DS --system blend --r 0.8 --rope-gpu
echo "[night4] batch finished"

#!/usr/bin/env bash
# dev host after night2 (handoff.md §6.3, minimal): redo MultiNews blend r=1.0 and r=0.16 (old rows invalid: A10,
# results/quality/_invalid.jsonl), so Fig. 12's fourth dataset has a valid blend row. Then Fig. 15c (batch 2/6/10)
# for blend with the B12 fix: run_fill.sh measured LMCache's stock path, whose TTFT is dominated by B12.
# Resumes per request.
#   python3 infra/remote.py --id 56083610 run night3 -- bash bench/run_night3.sh
set -u
cd "$(dirname "$0")/.."
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
step() { echo "[night3 $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
# A11 on the paper's model: per-layer KV deviation profile of Mistral-7B-Instruct-v0.2 (same probe as
# results/kvdebug_layers.jsonl for Qwen3-MoE and results/kvdebug_dense4b_layers.jsonl for Qwen3-4B)
[ -s results/kvdebug_mistral7b_layers.jsonl ] || step env MODEL_ID=mistralai/Mistral-7B-Instruct-v0.2 \
  TOKENIZER=mistralai/Mistral-7B-Instruct-v0.2 MODEL_DIR=/root/models/mistral7b \
  BLEND_DEBUG_KV=results/kvdebug_mistral7b_layers.jsonl BLEND_DEBUG_LAYERS=all \
  $PY bench/quality.py --exp kvdebug_mistral7b --mistral --ds musique_paper6 --limit 2 --system blend --r 1.0
for r in 0.16 1.0; do
  step $PY bench/quality.py --ds multinews --system blend --r $r
done
for b in 2 6 10; do
  step $PY bench/quality.py --ds wikimqa_paper6 --limit 60 --system blend --r 0.16 --rope-gpu --batch $b
done
echo "[night3] batch finished"

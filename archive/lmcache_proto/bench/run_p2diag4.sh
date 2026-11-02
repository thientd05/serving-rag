#!/usr/bin/env bash
# Attention-sink hypothesis: Qwen3 has no BOS, so a chunk prefilled on its own has no sink and its KV deviates far
# from the in-context KV (median V deviation 0.85 at layer 24, results/kvdebug_layers.jsonl). CB prefills each
# chunk behind BOS (example/blend_musique.py:70-81); PromptCache prepends a buffer (paper §7.1).
# Test: prefill each chunk behind the instruction prefix (--chunk-ctx prefix), profile deviation, measure quality.
#   python3 infra/remote.py run p2diag4 -- bash bench/run_p2diag4.sh
set -u
cd "$(dirname "$0")/.."
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
DS="musique_paper6 wikimqa_paper6"
step() { echo "[p2diag4 $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
step env BLEND_DEBUG_KV=results/kvdebug_layers_cprefix.jsonl BLEND_DEBUG_LAYERS=all \
  $PY bench/quality.py --exp kvdebug --ds musique_paper6 --limit 2 --system blend --r 1.0 --chunk-ctx prefix
for r in 0.16 0.05; do
  step $PY bench/quality.py --ds $DS --system blend --r $r --chunk-ctx prefix
done
step $PY bench/quality.py --ds $DS --system reuse --chunk-ctx prefix
echo "[p2diag4] batch finished"

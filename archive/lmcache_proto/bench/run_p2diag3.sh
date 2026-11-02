#!/usr/bin/env bash
# (1) Per-layer deviation profile of independently computed chunk KV vs full-context KV (r=1.0, all 48 layers,
#     2 requests): where does cross-chunk deviation build up? (2) Check layer 4 / 12 instead of 1 at r=0.16
#     (paper §4.3 describes filtering over several layers; both codes use one early layer).
# (3) Resume the exact-mask runs (p2diag2).
#   python3 infra/remote.py run p2diag3 -- bash bench/run_p2diag3.sh
set -u
cd "$(dirname "$0")/.."
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
DS="musique_paper6 wikimqa_paper6"
step() { echo "[p2diag3 $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
step env BLEND_DEBUG_KV=results/kvdebug_layers.jsonl BLEND_DEBUG_LAYERS=all \
  $PY bench/quality.py --exp kvdebug --ds musique_paper6 --limit 2 --system blend --r 1.0
for cl in 4 12; do
  step $PY bench/quality.py --ds $DS --system blend --r 0.16 --check-layer $cl
done
bash bench/run_p2diag2.sh
echo "[p2diag3] batch finished"

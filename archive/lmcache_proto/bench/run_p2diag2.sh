#!/usr/bin/env bash
# H5 test: same blend with the exact causal mask for the selected queries (blend/patch.py item 7, BLEND_MASK=exact).
# If quality recovers at small r, the bottom-right-aligned mask (used by both CB and LMCache) is the main cause of
# the G2 failure (F1 -0.05..-0.08 at r=0.16 and r=0.3, results/quality 2026-10-15).
#   python3 infra/remote.py run p2diag2 -- bash bench/run_p2diag2.sh
set -u
cd "$(dirname "$0")/.."
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
DS="musique_paper6 wikimqa_paper6"
step() { echo "[p2diag2 $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
b() { step $PY bench/quality.py --ds $DS --system blend --mask exact "$@"; }
b --r 0.16
b --r 0.05
b --r 0.3
b --r 0.16 --gaps force
echo "[p2diag2] batch finished"

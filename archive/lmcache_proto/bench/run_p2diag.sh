#!/usr/bin/env bash
# P2 G2 diagnosis (G2 failed at r=0.16: F1 -0.05..-0.08, results/quality 2026-10-15). Fast top-6 sets only.
# Separates (a) implementation effects (gap tokens zero-filled; K vs V deviation) from (b) a larger r* for MoE.
#   python3 infra/remote.py run p2diag -- bash bench/run_p2diag.sh
set -u
cd "$(dirname "$0")/.."
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
DS="musique_paper6 wikimqa_paper6"
step() { echo "[p2diag $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
b() { step $PY bench/quality.py --ds $DS --system blend "$@"; }
b --r 0.16 --gaps force
b --r 0.16 --dev v
b --r 0.16 --gaps force --dev v
b --r 0.3
b --r 0.5
b --r 0.3 --gaps force
echo "[p2diag] batch finished"

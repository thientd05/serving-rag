#!/usr/bin/env bash
# dev host, last batch (2026-10-16 ~05:10, ~25 min): Fig. 12 TTFT with the B12 fix on the original repo's 10-ctx sets
# (MuSiQue/2Wiki ~6K tokens, SAMSum ~3.3K), next to the stock-path rows (blend r=0.16 1.18-1.20 s vs full_sep 0.58-1.13 s).
#   python3 infra/remote.py --id 56083610 run night5 -- bash bench/run_night5.sh
set -u
cd "$(dirname "$0")/.."
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
step() { echo "[night5 $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
step $PY bench/quality.py --ds musique wikimqa samsum --system blend --r 0.16 --rope-gpu
echo "[night5] batch finished"

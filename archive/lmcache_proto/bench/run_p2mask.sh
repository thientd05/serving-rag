#!/usr/bin/env bash
# dev host (2026-10-16 evening, ~1 h estimated): does the exact causal mask let Qwen3-30B-A3B keep quality at r < 0.8?
# Laptop diagnosis (reports/p2_diagnosis.md §11-12): on Qwen3-0.6B the bottom-right mask is ~37% of the KL at r = 0.16
# and most of it at r = 0.8; on the 30B the exact mask at r = 0.16 did not change F1. Never measured at r = 0.3/0.5.
# Pairs on the same requests: exact vs bottom-right, both with the B12 fix (-rg changes outputs a little, so the
# bottom-right baseline is re-run with -rg instead of reusing the stock-path rows). Exact first (the new information).
#   python3 infra/remote.py --id <id> run p2mask -- bash bench/run_p2mask.sh
set -u
cd "$(dirname "$0")/.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
step() { echo "[p2mask $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
DS="musique_paper6 wikimqa_paper6"
for r in 0.5 0.3; do
  step $PY bench/quality.py --ds $DS --system blend --r $r --mask exact --rope-gpu
done
for r in 0.5 0.3; do
  step $PY bench/quality.py --ds $DS --system blend --r $r --rope-gpu
done
echo "[p2mask] batch finished"

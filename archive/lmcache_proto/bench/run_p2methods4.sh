#!/usr/bin/env bash
# dev host, phase-2 round 4 (2026-10-17): ratio curve of ProphetKV vs HKVD on the engine (exact mask), after
# prophet r = 0.3 gave musique -0.034 vs LMCache-path HKVD r = 0.3 -0.058 (not paired on the engine). One process.
#   python3 infra/remote.py --id <id> run p2methods4 -- bash bench/run_p2methods4.sh
set -u
cd "$(dirname "$0")/.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
step() { echo "[p2methods4 $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
step $PY bench/quality.py --system blend --rope-gpu --ds musique_paper6 wikimqa_paper6 \
  --engine "hkvd:r=0.3,cl=1,dev=k;prophet:r=0.5;hkvd:r=0.5,cl=1,dev=k"
echo "[p2methods4] batch finished"

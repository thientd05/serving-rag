#!/usr/bin/env bash
# dev host, phase-2 round 5 (2026-10-17): the APE/PSR sweep of round 3 again. Round 3's sweep stopped when LMCache did not
# load one request (its "Double unpin" pin-count bug; bench/quality.py now skips such a request instead of stopping),
# so its selection fell back to T = S = 1. Same grid, same tuning split; rows already done are skipped by the Ledger.
#   python3 infra/remote.py --id <id> run p2methods5 -- bash bench/run_p2methods5.sh
set -u
cd "$(dirname "$0")/.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
step() { echo "[p2methods5 $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
B="--system blend --rope-gpu --chunk-ctx prefix"
SPECS="hkvd:r=0.16,cl=1,dev=k,gen=1"
for T in 1.0 0.9 0.8 0.7 0.6; do for S in 1.0 0.9 0.8; do
  [ "$T" = 1.0 ] && [ "$S" = 1.0 ] && continue
  SPECS="$SPECS;hkvd:r=0.16,cl=1,dev=k,T=$T,S=$S"
done; done
step $PY bench/quality.py --ds musique_paper6 --limit 50 $B --engine "$SPECS"
BEST=$($PY bench/ape_select.py | tee -a logs/p2methods5_select.log | tail -1)
echo "[p2methods5] chosen: $BEST"
APE0=$(echo "$BEST" | sed 's/r=0.16/r=0.0/')
step $PY bench/quality.py --ds musique_paper6 wikimqa_paper6 $B --engine "$BEST;$APE0"
echo "[p2methods5] batch finished"

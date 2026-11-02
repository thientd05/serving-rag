#!/usr/bin/env bash
# dev host, phase-2 round 2 (2026-10-16 night): sink removal before selection. Each reused chunk is computed behind the
# instruction prefix (--chunk-ctx prefix), the "P" of PSR (arXiv 2603.20218 §5) / Link0 / APE's shared prefix
# (arXiv 2502.05431): spurious per-chunk sinks distort both deviation- and query-driven scores (2609.31415 Result 5;
# our p2_diagnosis §10). Then gradual filtering [P §4.3] (ratios are our choice) and the ProphetKV ratio curve.
#   python3 infra/remote.py --id <id> run p2methods2 -- bash bench/run_p2methods2.sh
set -u
cd "$(dirname "$0")/.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
step() { echo "[p2methods2 $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
B="--system blend --rope-gpu --ds musique_paper6 wikimqa_paper6"
step $PY bench/quality.py $B --chunk-ctx prefix --engine "prophet:r=0.2"
step $PY bench/quality.py $B --chunk-ctx prefix --engine "hkvd:r=0.16,cl=1,dev=k"
step $PY bench/quality.py $B --engine "grad:1=0.24,4=0.2,8=0.16"
step $PY bench/quality.py $B --engine "prophet:r=0.3"
echo "[p2methods2] batch finished"

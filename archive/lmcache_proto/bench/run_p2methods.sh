#!/usr/bin/env bash
# dev host, phase-2 round 1 (2026-10-16 night): published methods beyond LMCache's HKVD on Qwen3-30B-A3B, through
# blend/engine.py (blend/patch.py item 11). Minimal first: ProphetKV (arXiv 2602.02579, default 20%) and EPIC/LegoLink
# (arXiv 2410.15332) against the engine's own HKVD control, MuSiQue + 2Wiki top-6 (350 requests per run).
# Engine runs use the exact mask unless "mask=br" (p2_diagnosis §13: exact helps ~0.02).
#   python3 infra/remote.py --id <id> run p2methods -- bash bench/run_p2methods.sh
set -u
cd "$(dirname "$0")/.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
step() { echo "[p2methods $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
B="--system blend --rope-gpu"
# 0. smoke: recomputing every context token through the engine must reproduce full_sep
step $PY bench/quality.py --ds musique_paper6 --limit 5 $B --engine full --exp quality_smoke
$PY bench/check_engine_smoke.py || { echo "[p2methods] SMOKE FAILED: engine does not reproduce full prefill, stop"; exit 1; }
for spec in "prophet:r=0.2" "prophet:r=0.16" "hkvd:r=0.16,cl=1,dev=k" "epic:r=0.16" "epic:k=32" \
            "hkvd:r=0.16,cl=1,dev=k,mask=br"; do
  step $PY bench/quality.py --ds musique_paper6 wikimqa_paper6 $B --engine "$spec"
done
echo "[p2methods] batch finished"

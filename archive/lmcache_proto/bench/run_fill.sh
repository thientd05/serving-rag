#!/usr/bin/env bash
# Minimal fill-in on the main model (user: minimal first, 2026-10-16):
#  Fig. 12/16: r=0.05 + the reuse and prefix baselines on the two top-6 sets (TTFT + quality per baseline).
#  Fig. 15c:  prefill TTFT at batch 2/6/10, full_sep vs blend r=0.16, 60 wikimqa_paper6 requests (B6: blend is
#             sequential per request inside start_load_kv, LMC vllm_v1_adapter.py:799-840).
#   python3 infra/remote.py run fill -- bash bench/run_fill.sh
set -u
cd "$(dirname "$0")/.."
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
DS="musique_paper6 wikimqa_paper6"
step() { echo "[fill $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
# B12 fix variant first: RoPE cos/sin table moved to GPU once (blend/patch.py item 9) -> TTFT, then a profile
step $PY bench/quality.py --ds $DS --system blend --r 0.16 --rope-gpu
step $PY bench/quality.py --ds $DS --system reuse --rope-gpu
HOSTID=$(grep -sE '^CONTAINER_ID=' /etc/environment | cut -d= -f2)
if [ ! -f results/nsys/blend_r0.16_rg_musique_paper6_${HOSTID}.nsys-rep ]; then
  step nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite true -o build/blend_r0.16_rg_musique_paper6_${HOSTID} \
    $PY bench/quality.py --exp p3_nsys_rg_${HOSTID} --limit 6 --system blend --r 0.16 --rope-gpu --ds musique_paper6
  cp build/blend_r0.16_rg_musique_paper6_${HOSTID}.nsys-rep results/nsys/ 2>/dev/null
fi
step $PY bench/quality.py --ds $DS --system blend --r 0.05
step $PY bench/quality.py --ds $DS --system reuse
step $PY bench/quality.py --ds $DS --system prefix
for b in 2 6 10; do
  step $PY bench/quality.py --ds wikimqa_paper6 --limit 60 --system full_sep --batch $b
  step $PY bench/quality.py --ds wikimqa_paper6 --limit 60 --system blend --r 0.16 --batch $b
done
echo "[fill] batch finished"

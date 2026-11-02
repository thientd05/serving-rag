#!/usr/bin/env bash
# Fig. 15 equivalents on 2WikiMQA (§7.3). (a)/(b): for each chunk count / length, full_sep + a ratio grid, so the
# analysis can pick the smallest r with F1 loss <= 0.015 vs full (the paper's criterion) and report its TTFT.
# The grid is OUR CHOICE: Fig. 16 range (5-18%) extended both ways to bracket the threshold.
# (c): prefill time at batch 2/6/10, full_sep vs blend r=0.15 (r* the paper reports, §5 / Fig. 16).
#   python3 infra/remote.py run fig15 -- bash bench/run_fig15.sh
set -u
cd "$(dirname "$0")/.."
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
step() { echo "[fig15 $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
SETS="wikimqa_k3_L512 wikimqa_paper6 wikimqa_k9_L512 wikimqa_k12_L512 wikimqa_k6_L300 wikimqa_k6_L600 wikimqa_k6_L900"
step $PY bench/quality.py --ds $SETS --system full_sep
for r in 0.02 0.05 0.10 0.15 0.20 0.30; do
  step $PY bench/quality.py --ds $SETS --system blend --r $r
done
for b in 2 6 10; do
  step $PY bench/quality.py --ds wikimqa_paper6 --system full_sep --batch $b
  step $PY bench/quality.py --ds wikimqa_paper6 --system blend --r 0.15 --batch $b
done
echo "[fig15] batch finished"

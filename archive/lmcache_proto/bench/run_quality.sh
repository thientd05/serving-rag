#!/usr/bin/env bash
# P1.3 + P2.1 + P2.2 quality/TTFT batch (Fig. 12 / Fig. 16 equivalents) on a `dev` L4. Resumable per request
# (results/quality keys); a failing step prints "STEP FAILED" and the batch continues with the next system.
#   python3 infra/remote.py run quality -- bash bench/run_quality.sh [datasets...]
set -u
cd "$(dirname "$0")/.."
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH  # ninja for FlashInfer JIT
DS=${*:-musique_paper6 wikimqa_paper6 musique wikimqa samsum multinews}
step() { echo "[quality $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
q() { step $PY bench/quality.py --ds $DS "$@"; }
step $PY bench/quality.py --ds musique_paper6 --limit 3 --system blend --r 0.16   # fail fast before long steps
q --system full
q --system full_sep
q --system blend --r 1.0                     # P2.1: must match full_sep (same tokens, everything recomputed)
for r in 0.16 0.05 0.10 0.15 0.18; do        # Fig. 16 range 5-18% + CB defaults 0.16 / 0.18
  q --system blend --r $r
done
q --system reuse
q --system prefix
echo "[quality] batch finished"

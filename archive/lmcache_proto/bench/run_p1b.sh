#!/usr/bin/env bash
# After p1a: similar-query generation (Qwen3 on the L4, user choice 2026-10-15), a 3-request blend smoke test
# that fails fast, then the full quality batch. Every step resumable.
#   python3 infra/remote.py run p1b -- bash bench/run_p1b.sh
set -u
cd "$(dirname "$0")/.."
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH  # ninja for FlashInfer JIT
step() { echo "[p1b $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
step $PY bench/gen_similar.py
for s in "full_sep" "blend --r 1.0" "blend --r 0.16" "reuse"; do
  step $PY bench/quality.py --ds musique_paper6 --limit 3 --system $s
done
bash bench/run_quality.sh
echo "[p1b] batch finished"

#!/usr/bin/env bash
# P1.1 + P1.2 batch on a `dev` L4: setup, then W4A16 vs W4A8-FP8 interleaved A/B (2 reps), then eager.
# Every step is resumable (results/p1_layers keys). A failing step prints "STEP FAILED" and the batch goes on:
# retrying the whole job (infra/job.sh) would not fix a deterministic error, it would only reload the model.
#   python3 infra/remote.py run p1a -- bash scripts/jobs/run_p1a.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH  # ninja for FlashInfer JIT
step() { echo "[p1a $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
for rep in 0 1; do
  step $PY bench/profiling/p1_layers.py --act w4a16 --rep $rep
  step env VLLM_MARLIN_INPUT_DTYPE=fp8 $PY bench/profiling/p1_layers.py --act fp8 --rep $rep
done
step $PY bench/profiling/p1_layers.py --act w4a16 --rep 0 --eager
echo "[p1a] batch finished"

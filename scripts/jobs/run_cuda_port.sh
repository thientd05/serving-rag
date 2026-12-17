#!/usr/bin/env bash
# Round 3 (user 2026-12-18): CUDA port of the TQGQA stage 1 (src/tqgqa/csrc/tq_decode_gqa.cu, decode_cuda.py) against
# the Triton kernel (decode.py, kept as the default) and vLLM's, same job, same machine. Kernel only: no model.
#   test    tests/tqgqa/test_decode.py: Triton + CUDA vs vLLM (3 cache dtypes x 4 length sets), CUDA graph capture
#   bench   src/tqgqa/bench_decode.py, all variants, batch 1..32 x 2 900 tokens, 4-bit (the tuned config) then k3v4
#           and 3-bit -> results/round3/bench_decode_<dtype>_cuda.json (the 2026-11-02 L4 file stays as it is)
#   python3 infra/remote.py --id <id> --tries 2 run cuda -- bash scripts/jobs/run_cuda_port.sh
set -u
cd "$(dirname "$0")/../.."
SKIP_MODEL=1 bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export PATH=/root/venv/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH
mkdir -p logs/r3 jobs results/round3
log() { echo "[cuda $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/cuda_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/r3/cuda_$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/cuda_$name.ok; log "STEP OK $name"
}
$PY -c "import pytest" 2>/dev/null || uv pip install -q -p /root/venv pytest
nvcc --version | tail -1
step test     $PY -m pytest -q tests/tqgqa/test_decode.py
step bench4   $PY src/tqgqa/bench_decode.py --dtype turboquant_4bit_nc --batches 1,4,8,12,16,24,32 --tag cuda
step benchk3  $PY src/tqgqa/bench_decode.py --dtype turboquant_k3v4_nc --batches 8,16,32 --splits 32 --tag cuda
step bench3   $PY src/tqgqa/bench_decode.py --dtype turboquant_3bit_nc --batches 8,16,32 --splits 32 --tag cuda
log "ALL DONE"

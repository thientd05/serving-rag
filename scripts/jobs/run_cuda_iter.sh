#!/usr/bin/env bash
# Round 3 (user 2026-12-18): fast iteration loop for the CUDA port of the TQGQA stage 1 on a kept instance: until the
# CUDA kernel beats the Triton one (reports/round3.md §15b). Kernel only, no model. One call = one iteration TAG:
#   test   tests/tqgqa/test_decode.py (Triton + CUDA v1/v2 vs vLLM, CUDA graph)
#   bench  src/tqgqa/bench_decode.py, DTYPES (default 4-bit), B 1/8/16/32 x 2 900, Triton fp16 kv16 (w4, w2) vs CUDA variants,
#          7 interleaved rounds in random order (rule of §15b: >= 5 % faster on sum B 8/16/32, wins >= 6/7 rounds)
#          -> results/round3/bench_decode_<dtype>_<TAG>.json (same job = same machine for every variant)
#   python3 infra/remote.py --id <id> run cuda_<TAG> -- bash scripts/jobs/run_cuda_iter.sh <TAG> [ONLY] [DTYPES]
set -u
TAG=$1; ONLY=${2:-gqa_fp16_kv16,cuda,mma}; DTYPES=${3:-turboquant_4bit_nc}
cd "$(dirname "$0")/../.."
SKIP_MODEL=1 bash infra/setup_remote.sh > /dev/null || exit 1
PY=/root/venv/bin/python
export PATH=/root/venv/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH
mkdir -p logs/r3 results/round3
$PY -c "import pytest" 2>/dev/null || uv pip install -q -p /root/venv pytest
$PY -m pytest -q tests/tqgqa/test_decode.py 2>&1 | tail -3 | tee logs/r3/cuda_${TAG}_test.log
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "TEST FAILED"; exit 1; }
nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv | tee logs/r3/cuda_${TAG}_clk.log
for DT in ${DTYPES//,/ }; do
  $PY src/tqgqa/bench_decode.py --dtype $DT --batches 1,8,16,32 --splits 32 --iters 50 --rounds 7 \
    --tag "$TAG" --only "$ONLY" 2>&1 | tee -a logs/r3/cuda_${TAG}_bench.log
done
nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader | tee -a logs/r3/cuda_${TAG}_clk.log

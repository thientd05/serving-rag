#!/usr/bin/env bash
# Round 3 (user 2026-12-17): is the decode-step MoE (Marlin W4A16) at the memory-bandwidth wall? One batch, two runs on
# the same machine, the tuned config's model path (TQ 4-bit KV + TQGQA fp16, no W4A8: results/r3_tune/combo_max_num_seqs_32.json),
# batch 16 x 2 900 tokens as reports/round3.md §4/§9:
#   test     tests/tqgqa/test_decode.py (first rental after the 2026-11-02 repo cleanup, docs/handoff.md §2.2)
#   prof     bench/profiling/profile_decode.py: MoE kernel ms per decode step (CUDA graphs, as served)
#   route    bench/profiling/moe_routing.py: distinct experts per decode step and layer (eager, router capture hook)
#            -> minimum weight bytes per step; bandwidth = bytes / prof's moe_marlin ms (computed on the laptop)
#   python3 infra/remote.py --id <id> --tries 2 run moe -- bash scripts/jobs/run_moe_routing.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$HOME/.local/bin:$PATH  # uv (setup_remote.sh) for pytest
mkdir -p logs/r3 jobs results/round3
log() { echo "[moe $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/moe_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/r3/moe_$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/moe_$name.ok; log "STEP OK $name"
}
$PY -c "import pytest" 2>/dev/null || uv pip install -q -p /root/venv pytest
C='{"gpu_memory_utilization": 0.98, "long_prefill_token_threshold": 1536, "max_num_batched_tokens": 2048, "max_num_seqs": 16}'
step test  $PY -m pytest -q tests/tqgqa/test_decode.py
step prof  env TQGQA=fp16 $PY bench/profiling/profile_decode.py --tag gqa_w4a16_moe --kv-dtype turboquant_4bit_nc --engine "$C"
step route env TQGQA=fp16 $PY bench/profiling/moe_routing.py --tag gqa_w4a16 --kv-dtype turboquant_4bit_nc --engine "$C"
log "ALL DONE"

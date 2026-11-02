#!/usr/bin/env bash
# Round 3, rung 4 check (reports/round3.md §3-4): the GQA-grouped TurboQuant decode (src/tqgqa/plugin.py, registered through
# vLLM's register_backend) end to end, before any throughput challenge (minimal first: no challenge in this job).
#   1. e2e      src/tqgqa/e2e_check.py: base / base_b4 (batching noise) / gqa, 200 short MuSiQue + 16 x 256-token greedy
#   2. profile  bench/profiling/profile_decode.py on 1.1 with TQGQA=fp16 (compare with r3's pc11 = vLLM kernel)
#   python3 infra/remote.py --id <id> --tries 2 run r3b -- bash scripts/jobs/run_round3b.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/r3 jobs results/round3
log() { echo "[r3b $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/r3b_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/r3/b_$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/r3b_$name.ok; log "STEP OK $name"
}
C11='{"gpu_memory_utilization": 0.98, "long_prefill_token_threshold": 1536, "max_num_batched_tokens": 2048, "max_num_seqs": 16}'
step e2e_base  $PY src/tqgqa/e2e_check.py --variant base
step e2e_gqa   $PY src/tqgqa/e2e_check.py --variant gqa
step e2e_b4    $PY src/tqgqa/e2e_check.py --variant base_b4
step e2e_cmp   $PY src/tqgqa/e2e_check.py --compare
step pc11gqa   env TQGQA=fp16 $PY bench/profiling/profile_decode.py --tag c11_gqa --kv-dtype turboquant_4bit_nc --marlin-input fp8 --engine "$C11"
log "ALL DONE"

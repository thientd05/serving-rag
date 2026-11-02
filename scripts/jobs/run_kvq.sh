#!/usr/bin/env bash
# KV-cache quantization, full recompute (no CacheBlend), quality on MuSiQue 150 + 2Wiki 200 (*_paper6), judged later
# by the LLM judge (results/judge/RUBRIC.md). Reference = full_sep with the default KV dtype, rerun in the same job on
# the same host (A/B on one machine). Variants in priority order; a variant that fails (dtype unsupported on sm_89 by
# every attention backend) is logged and skipped, not fatal. Time cap: no step starts after KVQ_BUDGET_MIN minutes
# (user: approved if the measurement takes <= 1 h, 2026-10-23).
#   python3 infra/remote.py --tries 1 run kvq -- bash scripts/jobs/run_kvq.sh
set -u
cd "$(dirname "$0")/../.."
T0=$(date +%s)
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/kvq jobs
log() { echo "[kvq $(date -u +%FT%TZ)] $*"; }
BUDGET=${KVQ_BUDGET_MIN:-50}
step() {  # name, command...
  local name=$1; shift
  [ -f jobs/kvq_$name.ok ] && { log "$name already passed"; return 0; }
  local el=$(( ($(date +%s) - T0) / 60 ))
  if [ "$el" -ge "$BUDGET" ]; then log "SKIP $name: ${el} min elapsed >= budget ${BUDGET}"; return 0; fi
  log "STEP $name (${el} min elapsed): $*"
  "$@" 2>&1 | tee -a logs/kvq/$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped, next variant)"; return 0; fi
  touch jobs/kvq_$name.ok
  log "STEP OK $name"
}
Q="$PY bench/quality/quality.py --system full_sep --ds musique_paper6 wikimqa_paper6 --exp quality_kvq"
step auto     $Q
step fp8      $Q --kv-dtype fp8
step int4_pth $Q --kv-dtype int4_per_token_head
step fp8_pth  $Q --kv-dtype fp8_per_token_head
step int8_pth $Q --kv-dtype int8_per_token_head
step tq_k8v4  $Q --kv-dtype turboquant_k8v4
step tq_4bit  $Q --kv-dtype turboquant_4bit_nc
grep -h "Using .*backend\|attention backend\|KV cache\|GPU KV cache size" logs/kvq/*.log | sort | uniq -c | head -40
log "ALL DONE ($(( ($(date +%s) - T0) / 60 )) min)"

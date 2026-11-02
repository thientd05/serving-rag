#!/usr/bin/env bash
# Round 1 (quality filter), batch A: lossy candidates that need no code, full recompute, MuSiQue 150 + 2Wiki 200
# (*_paper6), judged later (results/judge/RUBRIC.md) and passed through bench/quality/accept_table.py. Reference full_sep with
# the default KV dtype, rerun in the same job on the same host. A variant that fails to start is logged and skipped.
# Time cap: no step starts after R1A_BUDGET_MIN minutes (user: approved if the measurement takes <= 1 h).
#   python3 infra/remote.py --tries 1 run r1a -- bash scripts/jobs/run_r1a.sh
set -u
cd "$(dirname "$0")/../.."
T0=$(date +%s)
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/r1a jobs
log() { echo "[r1a $(date -u +%FT%TZ)] $*"; }
BUDGET=${R1A_BUDGET_MIN:-50}
step() {  # name, command...
  local name=$1; shift
  [ -f jobs/r1a_$name.ok ] && { log "$name already passed"; return 0; }
  local el=$(( ($(date +%s) - T0) / 60 ))
  if [ "$el" -ge "$BUDGET" ]; then log "SKIP $name: ${el} min elapsed >= budget ${BUDGET}"; return 0; fi
  log "STEP $name (${el} min elapsed): $*"
  "$@" 2>&1 | tee -a logs/r1a/$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped, next variant)"; return 0; fi
  touch jobs/r1a_$name.ok
  log "STEP OK $name"
}
Q="$PY bench/quality/quality.py --system full_sep --ds musique_paper6 wikimqa_paper6 --exp quality_r1a"
step auto     $Q
step a8fp8    $Q --marlin-input fp8
step topk6    $Q --topk 6
step a8int8   $Q --marlin-input int8
step topk7    $Q --topk 7
step tq_k3v4  $Q --kv-dtype turboquant_k3v4_nc
step tq_3bit  $Q --kv-dtype turboquant_3bit_nc
grep -h "attention backend\|MoE backend\|GPU KV cache size\|W4A8\|Marlin" logs/r1a/*.log | cut -c1-200 | sort | uniq -c | head -40
log "ALL DONE ($(( ($(date +%s) - T0) / 60 )) min)"

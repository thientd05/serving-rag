#!/usr/bin/env bash
# Why W4A8-INT8 gives garbage (reports/quality_accept.md §3b): INT8 activations only for the MoE experts vs only for
# the dense attention projections, 10 MuSiQue + 10 2Wiki questions each (bench/quality/quality.py --marlin-scope).
#   python3 infra/remote.py --tries 2 run int8diag -- bash scripts/jobs/run_int8diag.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/int8diag jobs
log() { echo "[int8diag $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/int8diag_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/int8diag/$name.log
  local rc=${PIPESTATUS[0]}
  [ "$rc" -ne 0 ] && { log "STEP FAILED $name rc=$rc"; return 0; }
  touch jobs/int8diag_$name.ok; log "STEP OK $name"
}
Q="$PY bench/quality/quality.py --system full_sep --ds musique_paper6 wikimqa_paper6 --limit 10 --exp quality_int8diag"
step full       $Q
step int8_moe   $Q --marlin-input int8 --marlin-scope moe
step int8_dense $Q --marlin-input int8 --marlin-scope dense
step int8_all   $Q --marlin-input int8
grep -h "marlin-scope" logs/int8diag/*.log | sort | uniq -c
log "ALL DONE"

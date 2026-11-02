#!/usr/bin/env bash
# Test of the async-scheduling hypothesis (reports/status.md 2026-10-23 05:0x): cbe r = 0.16 on Musique top-12 with
# vLLM's async scheduling off, same store and SLO as scripts/jobs/run_slo.sh s_cbe12 (which failed at 0.5 and 0.25 req/s),
# at most 2 probes (0.5, then 0.25 if 0.5 fails). Same step machinery as scripts/jobs/run_cbe_cal.sh.
#   python3 infra/remote.py --tries 1 run async -- bash scripts/jobs/run_async.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/async jobs
log() { echo "[async $(date -u +%FT%TZ)] $*"; }
step() {  # name, command...
  local name=$1; shift
  if [ -n "${STEPS:-}" ] && ! [[ " $STEPS " == *" $name "* ]]; then return 0; fi
  [ -f jobs/async_$name.ok ] && { log "$name already passed"; return 0; }
  local f=logs/async/$name.log
  local from; from=$(cat "$f" 2>/dev/null | wc -l)
  log "STEP $name: $* (cgroup $(cat /sys/fs/cgroup/memory.current 2>/dev/null) / $(cat /sys/fs/cgroup/memory.max 2>/dev/null) B, $(grep -h oom_kill /sys/fs/cgroup/memory.events 2>/dev/null | tr '\n' ' '))"
  "$@" 2>&1 | tee -a "$f"
  local rc=${PIPESTATUS[0]}
  log "END $name rc=$rc (cgroup peak $(cat /sys/fs/cgroup/memory.peak 2>/dev/null) B, $(grep -h oom_kill /sys/fs/cgroup/memory.events 2>/dev/null | tr '\n' ' '))"
  if [ "$rc" -eq 0 ]; then $PY bench/guard.py logscan "$f" --from-line "$from" || rc=3; fi
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc"; exit "$rc"; fi
  touch jobs/async_$name.ok
  log "STEP OK $name"
}
S="$PY bench/serving/serve2a.py"
CBE="env CBE_CPU_GB=44 CBE_DISK_GB=157 CBE_DISK_DIR=/root/cbe_kv"
fresh() { rm -rf /root/cbe_kv; "$@"; }
step a_cbe12 fresh $CBE CBE_MIN_LOAD=0 SERVE_ASYNC=0 $S --system cbe --ds musique --workload extended_top12 \
             --slo 2.0,0.2 --slo-q 0.99 --per 500 --search 0.5,2,0.1 --start 1000 --tag=-v2
rm -rf /root/cbe_kv
log "ALL DONE"

#!/usr/bin/env bash
# Round 1 re-measure (2026-10-23, user): TurboQuant K3V4 and 3-bit were compared with a full run on ANOTHER machine
# (quality_r1a: Texas vs Czechia 100181); under the 3.53 % threshold (reports/quality_accept.md §3d) they must be
# re-measured on one machine before elimination. Reference full_sep first, then both variants, same job, same host.
#   python3 infra/remote.py --tries 3 run r1c -- bash scripts/jobs/run_r1c.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/r1c jobs
log() { echo "[r1c $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/r1c_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/r1c/$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/r1c_$name.ok; log "STEP OK $name"
}
Q="$PY bench/quality/quality.py --system full_sep --ds musique_paper6 wikimqa_paper6 --exp quality_r1c"
step auto     $Q
step tq_k3v4  $Q --kv-dtype turboquant_k3v4_nc
step tq_3bit  $Q --kv-dtype turboquant_3bit_nc
log "ALL DONE"

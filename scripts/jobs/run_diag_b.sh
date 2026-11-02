#!/usr/bin/env bash
# Diagnosis step A, follow-up (2026-10-31, user: "SLO mới có giới hạn lỏng hơn là TTFT 10 s"): the tolerable TTFT bound
# of reports/slo_sources.md (p99 <= 10 s, same decode deadline 150 ms / 90 %), on the config that fixed the decode misses
# (max_num_batched_tokens 512). Not run for 2048: its misses are all on the decode criterion, which both SLOs share.
# Same flags as scripts/jobs/run_diag_a.sh mq6_512 except --slo; up to 4 probes (0.5, 1, 2, 4 while passing).
#   python3 infra/remote.py --tries 3 run diagb -- bash scripts/jobs/run_diag_b.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/diagb jobs
log() { echo "[diagb $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/diagb_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/diagb/$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/diagb_$name.ok; log "STEP OK $name"
}
step mq6_512_t10 $PY bench/serving/serve2a.py --system full --exp diag_a --slo 10,0.15,0.9 --per 300 --search 0.5,4,0.1 \
  --ds musique --engine '{"max_num_batched_tokens": 512}' --sched-log
log "ALL DONE"

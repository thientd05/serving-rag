#!/usr/bin/env bash
# full's run-to-run noise only (pre-registered in reports/quality_accept.md §1b): full_sep on the 350 quality questions,
# batch 1/4/8 and shuffled order, all on ONE machine (quality_noise). Same steps as the first part of
# scripts/jobs/run_screen.sh; decode curves dropped by the user (2026-10-23: only needed if the noise leaves many candidates).
#   python3 infra/remote.py run noise -- bash scripts/jobs/run_noise.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/noise jobs
log() { echo "[noise $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/noise_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/noise/$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/noise_$name.ok; log "STEP OK $name"
}
N="$PY bench/quality/quality.py --system full_sep --ds musique_paper6 wikimqa_paper6 --exp quality_noise"
step n_b1     $N
step n_b4     $N --batch 4
step n_b8     $N --batch 8
step n_b4s1   $N --batch 4 --shuffle 1
step n_b8s2   $N --batch 8 --shuffle 2
log "ALL DONE"

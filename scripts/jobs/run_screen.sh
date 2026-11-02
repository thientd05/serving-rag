#!/usr/bin/env bash
# Before round 2 (2026-10-23): (1) full's run-to-run noise, pre-registered in reports/quality_accept.md §1b: full_sep
# on the 350 quality questions with batch 1/4/8 and shuffled order (quality_noise); (2) decode step time vs batch at
# 5.5K context for full BF16 and the 7 round-1 candidates (bench/profiling/decode_curve.py). Priority order: noise, then curves.
#   python3 infra/remote.py --tries 3 run screen -- bash scripts/jobs/run_screen.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/screen jobs
log() { echo "[screen $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/screen_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/screen/$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/screen_$name.ok; log "STEP OK $name"
}
N="$PY bench/quality/quality.py --system full_sep --ds musique_paper6 wikimqa_paper6 --exp quality_noise"
step n_b1     $N
step n_b4     $N --batch 4
step n_b8     $N --batch 8
step n_b4s1   $N --batch 4 --shuffle 1
step n_b8s2   $N --batch 8 --shuffle 2
C="$PY bench/profiling/decode_curve.py --batches 1,4,6,12,20"
step c_bf16     $C --pool-tokens 38480
step c_a8fp8    $C --marlin-input fp8 --pool-tokens 38400
step c_tq4      $C --kv-dtype turboquant_4bit_nc --pool-tokens 117664
step c_tqk8     $C --kv-dtype turboquant_k8v4 --pool-tokens 88576
step c_tqk3     $C --kv-dtype turboquant_k3v4_nc --pool-tokens 129088
step c_tq3      $C --kv-dtype turboquant_3bit_nc --pool-tokens 143008
step c_tq4_a8   $C --kv-dtype turboquant_4bit_nc --marlin-input fp8 --pool-tokens 119552
step c_tqk8_a8  $C --kv-dtype turboquant_k8v4 --marlin-input fp8 --pool-tokens 90144
log "ALL DONE"

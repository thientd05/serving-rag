#!/usr/bin/env bash
# Round 3: (1) the grid point r3d could not measure (reports/round3.md §7): 1.1 + TQGQA at j = 14 (0.420 req/s), own
# exp (serve2a caches searches per configuration within an exp), same flags/probe as scripts/jobs/run_round3d.sh; (2) TQ noise.
#   python3 infra/remote.py --id <id> --tries 2 run r3e -- bash scripts/jobs/run_round3e.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/tune jobs results/r3_ab_gqa_j14
log() { echo "[r3e $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/r3e_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/tune/r3e_$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/r3e_$name.ok; log "STEP OK $name"
}
# (1) dropped 2026-11-02 07:45: max_num_seqs 32 superseded the max_num_seqs 16 incumbent (reports/round3.md §9)
# TQ noise reference for reports/round3.md §8: 1.1 with vLLM's kernel, batch 4 + shuffle 1 (as full's noise run
# full_sep-sA-b4-shuf1, reports/greedy.md §2b): how many answers change by batching alone under TurboQuant?
Q="$PY bench/quality/quality.py --system full_sep --ds musique_r15 wikimqa_r15 --exp quality_r15"
step tq_noise $Q --kv-dtype turboquant_4bit_nc --marlin-input fp8 --batch 4 --shuffle 1
log "ALL DONE"

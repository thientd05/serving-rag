#!/usr/bin/env bash
# Round 3: reproduce r3e's broken answers (reports/round3.md §8d) under r3e's exact settings on the 1 000-question subset:
# 1.1 (TQ 4-bit + W4A8 FP8), batch 4, shuffle 1, default token budget (8192). r3j found 0 broken answers with W4A8 +
# chunking (batch 1) and W4A8 + mixing (batch 4, budget 2048). If broken answers reappear here, the trigger needs the
# 8192 budget / shuffle; if not, r3e's 508 broken answers were not reproducible (transient).
#   python3 infra/remote.py --id <id> --tries 2 run r3k -- bash scripts/jobs/run_round3k.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/greedy jobs
log() { echo "[r3k $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/r3k_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/greedy/r3k_$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/r3k_$name.ok; log "STEP OK $name"
}
# own exp: the r3e rows (exp quality_r15, same tag) must not be reused
step repro $PY bench/quality/quality.py --system full_sep --ds musique_r15 wikimqa_r15 --exp quality_r3k --limit 500 \
  --kv-dtype turboquant_4bit_nc --marlin-input fp8 --batch 4 --shuffle 1
log "ALL DONE"

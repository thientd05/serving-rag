#!/usr/bin/env bash
# Round 3: factor the reproducible broken-answer bug (reports/round3.md §8d: 1.1, batch 4, shuffle 1, budget 8192 -> 100
# broken answers / 1 000). Which of {W4A8, shuffle, budget 8192} is needed, and does TQ alone (the tuned config's KV)
# break? Exp quality_r3k (separate ledger), first 500 MuSiQue + 500 2Wiki.
#   tqs     TQ 4-bit, batch 4, shuffle 1, budget 8192 (default)         -> does TQ alone break?
#   gqas    TQ 4-bit + TQGQA, batch 4, shuffle 1, budget 8192          -> the tuned config's kernel
#   a8ns    1.1 (TQ + W4A8), batch 4, NO shuffle, budget 8192          -> is the shuffle needed?
#   fulla8s full + W4A8 (no TQ), batch 4, shuffle 1, budget 8192       -> is TQ needed?
#   python3 infra/remote.py --id <id> --tries 2 run r3l -- bash scripts/jobs/run_round3l.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/greedy jobs
log() { echo "[r3l $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/r3l_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/greedy/r3l_$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/r3l_$name.ok; log "STEP OK $name"
}
Q="$PY bench/quality/quality.py --system full_sep --ds musique_r15 wikimqa_r15 --exp quality_r3k --limit 500 --batch 4"
step tqs     $Q --kv-dtype turboquant_4bit_nc --shuffle 1
step gqas    env TQGQA=fp16 $Q --kv-dtype turboquant_4bit_nc --shuffle 1
step a8ns    $Q --kv-dtype turboquant_4bit_nc --marlin-input fp8
step fulla8s $Q --marlin-input fp8 --shuffle 1
log "ALL DONE"

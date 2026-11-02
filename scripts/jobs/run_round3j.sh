#!/usr/bin/env bash
# Round 3: where do the 508 broken answers of r3e come from (reports/round3.md §8d)? Only r3e (1.1 = TQ 4-bit + W4A8
# FP8, batch 4 + shuffle, budget 8192) produced answers starting with "assistant\n" about another question; every run
# without W4A8, or with W4A8 but no chunked prefill (bdeca8), has none. Same 1 000 questions as r3h/r3i.
#   a8chunk  1.1, batch 1, max_num_batched_tokens 2048: W4A8 + chunked prefill, no batching
#   a8mix    1.1, batch 4, 2048: W4A8 + chunked prefill mixed with decode
#   a8full   full + W4A8 (no TQ), batch 1, 2048: is TurboQuant involved at all?
#   python3 infra/remote.py --id <id> --tries 2 run r3j -- bash scripts/jobs/run_round3j.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/greedy jobs
log() { echo "[r3j $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/r3j_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/greedy/r3j_$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/r3j_$name.ok; log "STEP OK $name"
}
Q="$PY bench/quality/quality.py --system full_sep --ds musique_r15 wikimqa_r15 --exp quality_r15 --limit 500"
step a8chunk $Q --kv-dtype turboquant_4bit_nc --marlin-input fp8 --mnbt 2048
step a8mix   $Q --kv-dtype turboquant_4bit_nc --marlin-input fp8 --batch 4 --mnbt 2048
step a8full  $Q --marlin-input fp8 --mnbt 2048
log "ALL DONE"

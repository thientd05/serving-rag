#!/usr/bin/env bash
# Round 3: hypothesis (d) for the 12.65 % F1 drop of TQ at batch 4 (reports/round3.md §8b-8c): steps that MIX chunked
# prefill of one request with decode of others (batch 4, small token budget). r3h ruled out chunking alone (chunk) and
# W4A8 per-batch scales (source); bdec tests batched decode without mixing. Same 1 000 questions as r3h.
#   mix     TQ 4-bit, batch 4, max_num_batched_tokens 2048: constant prefill/decode mixing (as when serving)
#   mixf    full, same: control
#   mixg    TQ 4-bit + TQGQA, same: the config being tuned, as served
#   bdeca8  1.1 (TQ 4-bit + W4A8), batch 4, budget 16384: W4A8 x batching without mixing
#   python3 infra/remote.py --id <id> --tries 2 run r3i -- bash scripts/jobs/run_round3i.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/greedy jobs
log() { echo "[r3i $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/r3i_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/greedy/r3i_$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/r3i_$name.ok; log "STEP OK $name"
}
Q="$PY bench/quality/quality.py --system full_sep --ds musique_r15 wikimqa_r15 --exp quality_r15 --limit 500"
TQ="--kv-dtype turboquant_4bit_nc"
step mix  $Q $TQ --batch 4 --mnbt 2048
step mixf $Q --batch 4 --mnbt 2048
step mixg env TQGQA=fp16 $Q $TQ --batch 4 --mnbt 2048
# W4A8 x batch without mixing (r3e had W4A8; bdec did not): 1.1, batch 4, budget 16384
step bdeca8 $Q $TQ --marlin-input fp8 --batch 4 --mnbt 16384
log "ALL DONE"

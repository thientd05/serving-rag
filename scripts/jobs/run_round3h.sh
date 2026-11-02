#!/usr/bin/env bash
# Round 3: why does TurboQuant lose 12.65 % F1 at batch 4 when full does not (reports/round3.md §8b)? Two candidate
# causes, isolated on the first 500 MuSiQue + 500 2Wiki questions (rows already in the ledger at batch 1, token budget
# 8192 = no prompt chunked, no batched decode):
#   chunk   TQ 4-bit (#1), batch 1, max_num_batched_tokens 2048: every ~3 K-token prompt prefilled in chunks, decode B = 1
#   chunkf  full, same: control (full showed no batching loss)
#   bdec    TQ 4-bit, batch 4, max_num_batched_tokens 16384: 4 x ~3 K < 16 K => no chunking, decode B = 4
#   chunkg  TQ 4-bit + TQGQA, batch 1, 2048: the config being tuned, as it is served
#   python3 infra/remote.py --id <id> --tries 2 run r3h -- bash scripts/jobs/run_round3h.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/greedy jobs
log() { echo "[r3h $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/r3h_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/greedy/r3h_$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/r3h_$name.ok; log "STEP OK $name"
}
Q="$PY bench/quality/quality.py --system full_sep --ds musique_r15 wikimqa_r15 --exp quality_r15 --limit 500"
# W4A8 dropped 2026-11-02 ~09:40 (reports/round3.md §11b): TQ 4-bit alone (= round-1 config #1, batch-1 rows exist)
TQ="--kv-dtype turboquant_4bit_nc"
step chunk  $Q $TQ --mnbt 2048
step chunkf $Q --mnbt 2048
step bdec   $Q $TQ --batch 4 --mnbt 16384
step chunkg env TQGQA=fp16 $Q $TQ --mnbt 2048
log "ALL DONE"

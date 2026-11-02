#!/usr/bin/env bash
# Round 3: same-job A/B of the prefill guard on the tuned config + repeat spread (reports/round3.md §8e, r3m goff:
# unguarded FAIL at j 19 after 38 requests; same behaviour in r3g noa8: 126). Interleaved, one exp per run (serve2a
# caches searches per configuration within an exp), each `tune.py --combo` = one probe at the incumbent's hi (j 19):
#   gon     guard on  (default)            gon2   guard on again
#   goff2   guard off (TQGQA_GUARD=0 = vLLM's behaviour)
# GPU SM clock / temperature / power logged before each run (hypothesis (b): the box got slower).
#   python3 infra/remote.py --id <id> --tries 2 run r3n -- bash scripts/jobs/run_round3n.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/tune jobs
log() { echo "[r3n $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/r3n_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  log "gpu $(nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,temperature.gpu,power.draw,clocks_throttle_reasons.active --format=csv,noheader 2>&1)"
  "$@" 2>&1 | tee -a logs/tune/r3n_$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/r3n_$name.ok; log "STEP OK $name"
}
mkexp() {  # as scripts/jobs/run_round3g.sh: tune_final.json = the incumbent
  mkdir -p results/$1
  [ -f results/$1/tune_final.json ] || $PY -c "
import json
c = json.load(open('results/r3_tune/combo_max_num_seqs_32.json'))
json.dump({'cfg': c['cfg'], 'lo': c['lo'], 'hi': c['hi'], 'from': 'results/r3_tune/combo_max_num_seqs_32.json'},
          open('results/$1/tune_final.json', 'w'), indent=1)"
}
SYS='["--kv-dtype", "turboquant_4bit_nc"]'
OFF='{"_env": {"TQGQA_GUARD": "0"}}'
for run in gon goff2 gon2; do
  mkexp r3_n_$run
  case $run in goff*) C=$OFF;; *) C='{}';; esac
  step $run bash -c "$PY bench/serving/tune.py --exp r3_n_$run --sys '$SYS' --combo '$C'"
done
log "ALL DONE"

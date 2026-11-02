#!/usr/bin/env bash
# Round 3: why does the tuned config now survive 38 requests at j 19 (r3m goff, r3n gon/goff2: 38, 38, 38) when r3f/r3g
# survived 124-127 on the same machine and command (reports/round3.md §8e)? The only change on the serve2a path is
# src/tqgqa/backend.py (prefill guard). One exp per run (serve2a caches searches per configuration within an exp):
#   oldcode  the r3g code, verbatim (TQGQA_MODULE=tqgqa.backend_r3g, commit 3917470) at j 19:
#            ~126 => my override changes behaviour even with the guard off (bug in the patch); 38 => box/state changed
#   gon18    current code with the guard, j 18 first (incumbent lo 17 / hi 18 in tune_final.json): does the
#            breakpoint of round 3 (pass j 18, fail j 19) still hold?
#   python3 infra/remote.py --id <id> --tries 2 run r3o -- bash scripts/jobs/run_round3o.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/tune jobs
log() { echo "[r3o $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/r3o_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  log "gpu $(nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,temperature.gpu,power.draw,clocks_throttle_reasons.active --format=csv,noheader 2>&1)"
  "$@" 2>&1 | tee -a logs/tune/r3o_$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/r3o_$name.ok; log "STEP OK $name"
}
mkexp() {  # mkexp <exp> <lo> <hi>: tune_final.json = the incumbent with the given lo / hi
  mkdir -p results/$1
  [ -f results/$1/tune_final.json ] || $PY -c "
import json
c = json.load(open('results/r3_tune/combo_max_num_seqs_32.json'))
json.dump({'cfg': c['cfg'], 'lo': $2, 'hi': $3, 'from': 'results/r3_tune/combo_max_num_seqs_32.json'},
          open('results/$1/tune_final.json', 'w'), indent=1)"
}
SYS='["--kv-dtype", "turboquant_4bit_nc"]'
mkexp r3_o_oldcode 18 19
step oldcode bash -c "$PY bench/serving/tune.py --exp r3_o_oldcode --sys '$SYS' --combo '{\"_env\": {\"TQGQA_MODULE\": \"tqgqa.backend_r3g\"}}'"
mkexp r3_o_gon18 17 18
step gon18 bash -c "$PY bench/serving/tune.py --exp r3_o_gon18 --sys '$SYS' --combo '{}'"
log "ALL DONE"

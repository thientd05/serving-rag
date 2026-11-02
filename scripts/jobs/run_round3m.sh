#!/usr/bin/env bash
# Round 3: check the prefill fast-path guard (src/tqgqa/backend.py, vLLM PR #46461; reports/round3.md §8e) on the L4.
#   test     tests/tqgqa/test_guard.py (CPU, real vLLM) + tests/tqgqa/test_decode.py (the decode kernel is unchanged)
#   tqfix    TQ 4-bit + guard only (TQGQA=vllm: vLLM's decode), r3e conditions: batch 4, shuffle 1, budget 8192
#            -> expect 0 broken answers (r3l tqs without guard: 102 / 1 000)
#   gqafix   the tuned config's attention (TQ 4-bit + TQGQA fp16 + guard), same conditions -> expect 0 broken
#   goff     throughput, one exp = same-job A/B: tune.py --combo first re-measures the incumbent (TQ 4-bit + TQGQA +
#            max_num_seqs 32, WITH the guard: the default) at j 18/19, then challenges it WITHOUT the guard
#            (TQGQA_GUARD=0 = vLLM's behaviour; r3g noa8 without guard: survived 126 at j 19). Serving has APC on
#            (#46461's case) => the guard may fire and cost prefill time.
# Quality: exp quality_r3m (separate ledger), first 500 MuSiQue + 500 2Wiki. Each tag line of the logs ends with
# "[tqgqa] prefill fast-path guard ...: continuation under the fast-path test N times".
#   python3 infra/remote.py --id <id> --tries 2 run r3m -- bash scripts/jobs/run_round3m.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/greedy logs/tune jobs
log() { echo "[r3m $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/r3m_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/greedy/r3m_$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/r3m_$name.ok; log "STEP OK $name"
}
mkexp() {  # as scripts/jobs/run_round3g.sh: tune_final.json = the incumbent (re-measured in this job)
  mkdir -p results/$1
  [ -f results/$1/tune_final.json ] || $PY -c "
import json
c = json.load(open('results/r3_tune/combo_max_num_seqs_32.json'))
json.dump({'cfg': c['cfg'], 'lo': c['lo'], 'hi': c['hi'], 'from': 'results/r3_tune/combo_max_num_seqs_32.json'},
          open('results/$1/tune_final.json', 'w'), indent=1)"
}
SYS='["--kv-dtype", "turboquant_4bit_nc"]'
Q="$PY bench/quality/quality.py --system full_sep --ds musique_r15 wikimqa_r15 --exp quality_r3m --limit 500 --batch 4"

step test   $PY -m pytest -q tests/tqgqa/test_guard.py tests/tqgqa/test_decode.py
step tqfix  env TQGQA=vllm $Q --kv-dtype turboquant_4bit_nc --shuffle 1
step gqafix env TQGQA=fp16 $Q --kv-dtype turboquant_4bit_nc --shuffle 1
mkexp r3_m_goff
step goff bash -c "$PY bench/serving/tune.py --exp r3_m_goff --sys '$SYS' --combo '{\"_env\": {\"TQGQA_GUARD\": \"0\"}}'"
log "ALL DONE"

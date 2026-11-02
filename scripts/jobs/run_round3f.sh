#!/usr/bin/env bash
# Round 3, flags on the new incumbent (reports/round3.md §9): 1.1 + TQGQA + max_num_seqs 32 (r3d: lo 18 / hi 19, failed
# j = 19 on the decode deadline after 127 requests). Each value challenges it at j 18/19 (bench/serving/tune.py --combo),
# exp r3_tune32. Then the best of these is the round-3 final; a same-machine full recheck is not repeated (r3d §7).
#   python3 infra/remote.py --id <id> --tries 2 run r3f -- bash scripts/jobs/run_round3f.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/tune jobs results/r3_tune32
log() { echo "[r3f $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/r3f_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/tune/r3f_$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/r3f_$name.ok; log "STEP OK $name"
}
[ -f results/r3_tune32/tune_final.json ] || $PY - <<'PYEOF'
import json
c = json.load(open("results/r3_tune/combo_max_num_seqs_32.json"))
json.dump({"cfg": c["cfg"], "lo": c["lo"], "hi": c["hi"], "inc": c["inc"], "from": "results/r3_tune/combo_max_num_seqs_32.json"},
          open("results/r3_tune32/tune_final.json", "w"), indent=1)
PYEOF
SYS='["--kv-dtype", "turboquant_4bit_nc", "--marlin-input", "fp8"]'
for kv in max_num_seqs:48 max_num_seqs:40 max_num_seqs:24 max_num_batched_tokens:3072 max_num_batched_tokens:1536 \
          long_prefill_token_threshold:1024; do
  k=${kv%%:*} v=${kv#*:}
  step "flag_${k}_$v" bash -c "$PY bench/serving/tune.py --exp r3_tune32 --sys '$SYS' --combo '{\"$k\": $v}' && \
    cp results/r3_tune32/combo_final.json results/r3_tune32/combo_${k}_$v.json"
done
log "ALL DONE"

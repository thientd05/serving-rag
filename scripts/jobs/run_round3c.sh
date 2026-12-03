#!/usr/bin/env bash
# Round 3, rung 4 throughput (reports/round3.md §5): config 1.1 after round 2 + the GQA-grouped TurboQuant decode
# (TQGQA=fp16, src/tqgqa/plugin.py) challenged with round 2's rules (bench/serving/tune.py --combo: challenge at the incumbent's
# lo/hi = j 7/8, digging up while it passes; tie rule). Exp r3_tqgqa starts from round 2's tune_final.json without
# its "inc", so the incumbent (vLLM kernel) is re-measured in this same job (A/B on the same machine in the same job).
# Run only after run_round3b.sh showed the kernel correct end to end.
#   python3 infra/remote.py --id <id> --tries 2 run r3c -- bash scripts/jobs/run_round3c.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/tune jobs results/r3_tqgqa
log() { echo "[r3c $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/r3c_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/tune/r3c_$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/r3c_$name.ok; log "STEP OK $name"
}
[ -f results/r3_tqgqa/tune_final.json ] || $PY - <<'EOF'
import json
d = json.load(open("results/tune_c11/tune_final.json"))
d.pop("inc", None)
json.dump(d, open("results/r3_tqgqa/tune_final.json", "w"), indent=1)
EOF
SYS='["--kv-dtype", "turboquant_4bit_nc", "--marlin-input", "fp8"]'
# A/B in one job: the incumbent (vLLM kernel) re-challenged at j 7/8 first (results/r3_tqgqa/cfg/<id>-c7_8.json; its
# combo_final.json is overwritten by the next step), then the GQA decode; compare the two -c7_8 files.
step base $PY bench/serving/tune.py --exp r3_tqgqa --sys "$SYS" --combo '{}'
step chal $PY bench/serving/tune.py --exp r3_tqgqa --sys "$SYS" --combo '{"_env": {"TQGQA": "fp16"}}'
log "ALL DONE"

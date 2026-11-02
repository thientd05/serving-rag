#!/usr/bin/env bash
# Round 3 follow-up of r3c (reports/round3.md §6), same machine:
#   1. ab       same-job A/B with full and the grid points r3c skipped: full (round-0 final) at j = 15, where 1.1 +
#               TQGQA passed; 1.1 + TQGQA at j = 13, 14, 12 (single probes: --grid J --challenge J-1,J --max-probes 1,
#               as the t11 recheck). Exp r3_ab.
#   2. quality  1.1 + TQGQA on the 5 000-question set (scripts/jobs/run_greedy.sh G_PARTS=q, tag ...-tqgqafp16), F1 now,
#               judge later (results/judge, user decides when)
#   3. flags    with decode no longer the bottleneck (TTFT fails at j = 16), challenge the scheduling flags again at
#               the new knee (j 15/16) from 1.1 + TQGQA: tune.py --combo per value, exp r3_tune (round-3 rung 1 on the
#               new bottleneck)
#   python3 infra/remote.py --id <id> --tries 2 run r3d -- bash scripts/jobs/run_round3d.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/tune jobs results/r3_ab results/r3_tune
log() { echo "[r3d $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/r3d_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/tune/r3d_$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/r3d_$name.ok; log "STEP OK $name"
}
ENG='{"gpu_memory_utilization": 0.98, "long_prefill_token_threshold": 1536, "max_num_batched_tokens": 2048, "max_num_seqs": 16}'
# NOTE: one exp per probe: within one exp serve2a returns the cached search of the same configuration (r3d's gqa_j14 /
# gqa_j12 came back as copies of gqa_j13, reports/round3.md §7)
S2="$PY bench/serving/serve2a.py --system full --ds ragpulse --slo 10,0.15,0.9 --per 300 --max-probes 1 --sched-log --apc on --engine"
probe() {  # probe <name> <j> <extra serve2a args...>
  local name=$1 j=$2; shift 2
  step "$name" $S2 "$ENG" --exp r3_ab_$name --grid $j --challenge $((j - 1)),$j --result-file results/r3_ab/$name.json "$@"
}
probe full_j15 15
probe gqa_j13 13 --kv-dtype turboquant_4bit_nc --marlin-input fp8 --env '{"TQGQA": "fp16"}'
probe gqa_j14 14 --kv-dtype turboquant_4bit_nc --marlin-input fp8 --env '{"TQGQA": "fp16"}'
probe gqa_j12 12 --kv-dtype turboquant_4bit_nc --marlin-input fp8 --env '{"TQGQA": "fp16"}'

step quality env G_PARTS=q bash scripts/jobs/run_greedy.sh

# 3. flags at the new knee: incumbent = 1.1 + TQGQA, lo 15 / hi 16, survived 74 requests at j = 16 (r3c)
[ -f results/r3_tune/tune_final.json ] || $PY - <<'EOF'
import json
c = json.load(open("results/r3_tqgqa/combo_final.json"))
json.dump({"cfg": c["cfg"], "lo": c["lo"], "hi": c["hi"], "inc": c["inc"], "from": "results/r3_tqgqa/combo_final.json"},
          open("results/r3_tune/tune_final.json", "w"), indent=1)
EOF
SYS='["--kv-dtype", "turboquant_4bit_nc", "--marlin-input", "fp8"]'
for kv in max_num_seqs:24 max_num_seqs:32 max_num_batched_tokens:3072 max_num_batched_tokens:4096 \
          max_num_batched_tokens:1536 long_prefill_token_threshold:1024; do
  k=${kv%%:*} v=${kv#*:}
  step "flag_${k}_$v" bash -c "$PY bench/serving/tune.py --exp r3_tune --sys '$SYS' --combo '{\"$k\": $v}' && \
    cp results/r3_tune/combo_final.json results/r3_tune/combo_${k}_$v.json"
done
log "ALL DONE"

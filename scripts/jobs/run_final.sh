#!/usr/bin/env bash
# Final measurement session (user 2026-12-31, report_word/STATE.md §8 "VIẾT LẠI KHI BỎ W4A8"): everything the report
# prints must be measured WITHOUT W4A8. One rental, one job, steps in priority order, each resumable.
#   smoke  pytest tests/tqgqa on the L4 (docs/handoff.md §2 item 2: first rental after the repo cleanup)
#   (a)    quality of the final config (TQ 4-bit + TQGQA fp16, batch 1) on the 5 000-question set, as every round-1
#          config (scripts/jobs/run_greedy.sh step q minus --marlin-input fp8), ledger quality_r15. The rental got
#          machine 139089 (instance 69168282), where every round-1 quality run was measured, so the paired reference
#          is the existing full_sep-sA there (plan: rerun full b1 only on another machine, CLAUDE.md rule 9).
#   (b)    knee of config #1 (TQ 4-bit, vLLM decode kernel, no TQGQA) on the round-0 final flags (max_num_seqs 16)
#   (c)    knee of TQ 4-bit + TQGQA fp16 with max_num_seqs 16 (middle rung of the report's ladder figure)
#   (d)    same-machine final comparison: round-0 full at j 12 (0.354 req/s) vs the final config at j 17 (0.545),
#          3 runs each, interleaved (docs/decisions.md "Luật so sánh thông lượng")
# One exp per probe: within one exp serve2a returns the cached search of the same configuration (reports/round3.md §7).
#   python3 infra/remote.py --id <id> --tries 2 run fin -- bash scripts/jobs/run_final.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/final jobs results/r4_fin
log() { echo "[fin $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/fin_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  log "gpu $(nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,temperature.gpu,power.draw,clocks_throttle_reasons.active --format=csv,noheader 2>&1)"
  "$@" 2>&1 | tee -a logs/final/$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/fin_$name.ok; log "STEP OK $name"
}

# the remote venv has no pytest (2026-12-31 run: "No module named pytest", step skipped): install it first
step smoke bash -c "$PY -m pip install -q pytest && $PY -m pytest -q tests/tqgqa"

# (a) quality, batch 1 (tag full_sep-sA-kvturboquant_4bit_nc-tqgqafp16)
Q="$PY bench/quality/quality.py --system full_sep --ds musique_r15 wikimqa_r15 --exp quality_r15"
step q_tq4_tqgqa env TQGQA=fp16 $Q --kv-dtype turboquant_4bit_nc

# serving probes: engine flags = round-0 final (reports/tune_full.md), max_num_seqs 16 unless stated
ENG16='{"gpu_memory_utilization": 0.98, "long_prefill_token_threshold": 1536, "max_num_batched_tokens": 2048, "max_num_seqs": 16}'
ENG32='{"gpu_memory_utilization": 0.98, "long_prefill_token_threshold": 1536, "max_num_batched_tokens": 2048, "max_num_seqs": 32}'
S2="$PY bench/serving/serve2a.py --system full --ds ragpulse --slo 10,0.15,0.9 --per 300 --max-probes 1 --sched-log --apc on"
probe() {  # probe <name> <j> <engine json> <extra serve2a args...>: one grid step, own exp, result in results/r4_fin/
  local name=$1 j=$2 eng=$3; shift 3
  step "${name}_j$j" $S2 --engine "$eng" --exp r4_fin_${name}_j$j --grid $j --challenge $((j - 1)),$j \
    --result-file results/r4_fin/${name}_j$j.json "$@"
}
passed() {  # passed <name> <j>: 0 if that probe passed (result lo == j), 1 if it failed, 2 if no result
  $PY - "$1" "$2" <<'EOF'
import json, sys
try:
    r = json.load(open(f"results/r4_fin/{sys.argv[1]}_j{sys.argv[2]}.json"))
except (OSError, ValueError):
    sys.exit(2)
sys.exit(0 if r.get("lo") == int(sys.argv[2]) else 1)
EOF
}
walk() {  # walk <name> <j0> <max probes> <engine json> <extra...>: one probe per grid step from j0, up while passing,
  # down while failing, until a pass and a fail are adjacent (same resolution as the grid search, one run per step)
  local name=$1 j=$2 left=$3 eng=$4; shift 4
  local dir=0 rc
  while [ "$left" -gt 0 ]; do
    probe "$name" "$j" "$eng" "$@"; left=$((left - 1))
    passed "$name" "$j"; rc=$?
    [ "$rc" -eq 2 ] && { log "walk $name: no result at j $j, stop"; return 0; }
    if [ "$rc" -eq 0 ]; then
      [ "$dir" -lt 0 ] && { log "walk $name: knee pass j $j / fail j $((j + 1))"; return 0; }
      dir=1; j=$((j + 1))
    else
      [ "$dir" -gt 0 ] && { log "walk $name: knee pass j $((j - 1)) / fail j $j"; return 0; }
      dir=-1; j=$((j - 1))
    fi
  done
  log "walk $name: probe budget used before a pass and a fail were adjacent"
}

# (b) config #1 with the vLLM decode kernel; start at j 8 = where config 1.1 failed in round 2 (reports/tune_c11.md §2)
walk tq4 8 4 "$ENG16" --kv-dtype turboquant_4bit_nc
# (c) + TQGQA, max_num_seqs 16; start at j 16 = where 1.1 + TQGQA failed (reports/round3.md §6)
walk tq4g16 16 4 "$ENG16" --kv-dtype turboquant_4bit_nc --env '{"TQGQA": "fp16"}'
# (d) interleaved, 3 runs each (the final config also re-confirms the max_num_seqs 32 rung)
for r in 1 2 3; do
  probe full_r$r 12 "$ENG16"
  probe final_r$r 17 "$ENG32" --kv-dtype turboquant_4bit_nc --env '{"TQGQA": "fp16"}'
done
log "ALL DONE"

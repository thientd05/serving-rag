#!/usr/bin/env bash
# Round 3: pass level of the final config (TQ 4-bit + TQGQA fp16 + max_num_seqs 32, NO W4A8). When W4A8 was dropped
# (reports/round3.md §11b) only j 19 (fail, r3g/r3n) and j 18 (fail once, r3o gon18) were probed; the "pass 0.545 req/s"
# in the report is the W4A8 incumbent's (r3d, j 17, pass_prob 0.978). User 2026-12-28: measure it.
# Comparison rule (docs/decisions.md, user 2026-11-02): pass / fail at one grid step, >= 3 runs per config, interleaved
# in one job. Order: noa8, a8, noa8, a8, noa8, a8 at j 17 (0.545 req/s). a8 = the W4A8 incumbent that passed j 17 on
# machine 139089: calibrates this machine against the earlier numbers (CLAUDE.md rule 9).
# One exp per probe: within one exp serve2a returns the cached search of the same configuration (reports/round3.md §7).
#   python3 infra/remote.py --id <id> --tries 2 run r3p -- bash scripts/jobs/run_round3p.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/tune jobs results/r3_p
log() { echo "[r3p $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/r3p_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  log "gpu $(nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,temperature.gpu,power.draw,clocks_throttle_reasons.active --format=csv,noheader 2>&1)"
  "$@" 2>&1 | tee -a logs/tune/r3p_$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/r3p_$name.ok; log "STEP OK $name"
}
# engine / apc / env = results/r3_tune/combo_max_num_seqs_32.json "cfg" (the incumbent of r3g / r3n / r3o)
ENG='{"gpu_memory_utilization": 0.98, "long_prefill_token_threshold": 1536, "max_num_batched_tokens": 2048, "max_num_seqs": 32}'
S2="$PY bench/serving/serve2a.py --system full --ds ragpulse --slo 10,0.15,0.9 --per 300 --max-probes 1 --sched-log --apc on --engine"
probe() {  # probe <name> <j> <extra serve2a args...>
  local name=$1 j=$2; shift 2
  step "$name" $S2 "$ENG" --exp r3_p_$name --grid $j --challenge $((j - 1)),$j --result-file results/r3_p/$name.json "$@"
}
NOA8=(--kv-dtype turboquant_4bit_nc --env '{"TQGQA": "fp16"}')
A8=(--kv-dtype turboquant_4bit_nc --marlin-input fp8 --env '{"TQGQA": "fp16"}')
for r in 1 2 3; do
  probe noa8_j17_r$r 17 "${NOA8[@]}"
  probe a8_j17_r$r 17 "${A8[@]}"
done
log "ALL DONE"

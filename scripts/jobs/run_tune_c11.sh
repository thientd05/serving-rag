#!/usr/bin/env bash
# Round 2 (PLAN.md): tune config 1.1 = TQ 4-bit + W4A8 FP8 to the maximum (user 2026-11-01 ~22:20: "chọn cấu hình 1.1
# đi tiếp vào vòng 2, tune tối đa"), same procedure as round 0 (reports/tune_full.md): RAGPulse trace, SLO 10 s level,
# grid search + challenges, tie rule, then the tie-combo and the refinement of the continuous flags.
#   1. recheck  round-0 final full config once at j = 13 on this rental (machine 139089, as round 0): it failed after
#               58 requests there (results/tune_full3/refine_final.json); same number => the two rounds compare.
#   2. tune     coordinate descent from the round-0 final config, + TQ 4-bit KV + W4A8 FP8 (bench/serving/tune.py --sys).
#               attention_backend left out: TurboQuant KV runs only on the TURBOQUANT backend
#               (vllm/v1/attention/backends/registry.py, platforms/cuda.py:165 in v0.31.0); block_size adds 128, which
#               that backend supports (turboquant_attn.py:164-165).
#   3. combo    tie-rule values of the sweeps folded in once (bench/serving/tune.py --combo auto)
#   4. refine   bisect the continuous flags (bench/serving/tune.py --refine)
#   python3 infra/remote.py --tries 2 run t11 -- bash scripts/jobs/run_tune_c11.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/tune jobs
log() { echo "[t11 $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/t11_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/tune/t11_$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/t11_$name.ok; log "STEP OK $name"
}
FULL='{"gpu_memory_utilization": 0.98, "long_prefill_token_threshold": 1536, "max_num_batched_tokens": 2048, "max_num_seqs": 16}'
START="{\"apc\": \"on\", \"engine\": $FULL, \"env\": {}}"
SYS='["--kv-dtype", "turboquant_4bit_nc", "--marlin-input", "fp8"]'
T="$PY bench/serving/tune.py --exp tune_c11 --sys $(printf %q "$SYS") --start $(printf %q "$START") --skip attention_backend --block-sizes 64,128"
step recheck $PY bench/serving/serve2a.py --system full --ds ragpulse --exp tune_full3_recheck2 --slo 10,0.15,0.9 --per 300 \
  --grid 13 --challenge 12,13 --max-probes 1 --sched-log --apc on --engine "$FULL" \
  --result-file results/tune_full3_recheck2/final_j13.json
step tune   bash -c "$T"
step combo  bash -c "$T --combo auto"
step refine bash -c "$T --refine"
log "ALL DONE"

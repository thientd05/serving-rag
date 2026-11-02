#!/usr/bin/env bash
# Round 1 (quality filter), batch B: combinations of the batch-A winners, W4A8-FP8 activations x each TurboQuant KV
# preset that passed alone (reports/quality_accept.md §3, §3b). Losses can add up, so each combination must pass
# round 1 again before round 2. Full recompute, MuSiQue 150 + 2Wiki 200, reference full_sep rerun in this job.
#   python3 infra/remote.py --tries 3 run r1b -- bash scripts/jobs/run_r1b.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/r1b jobs
log() { echo "[r1b $(date -u +%FT%TZ)] $*"; }
step() {  # name, command...  (a failing variant is logged and skipped)
  local name=$1; shift
  [ -f jobs/r1b_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/r1b/$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/r1b_$name.ok; log "STEP OK $name"
}
Q="$PY bench/quality/quality.py --system full_sep --ds musique_paper6 wikimqa_paper6 --exp quality_r1b"
step auto        $Q
step tq4_a8fp8   $Q --kv-dtype turboquant_4bit_nc --marlin-input fp8
step tqk8_a8fp8  $Q --kv-dtype turboquant_k8v4 --marlin-input fp8
step tqk3_a8fp8  $Q --kv-dtype turboquant_k3v4_nc --marlin-input fp8
step tq3_a8fp8   $Q --kv-dtype turboquant_3bit_nc --marlin-input fp8
# W4A8-INT8 diagnosis (reports/quality_accept.md §3b), 10 MuSiQue + 10 2Wiki: real INT8 kernels gave garbage both
# for MoE-only and attention-only scope. Same numerics with BF16 kernels (per-token fake quantization of the layer
# inputs, eager mode for the hooks): garbage => activation numerics at 30B (H2); coherent => Marlin INT8 kernel (H3).
D="$PY bench/quality/quality.py --system full_sep --ds musique_paper6 wikimqa_paper6 --limit 10 --exp quality_int8diag --eager"
step d_eager          $D
step d_fake_int8_dense $D --fake-act8 int8 --fake-scope dense
step d_fake_int8_moe   $D --fake-act8 int8 --fake-scope moe
step d_fake_fp8_dense  $D --fake-act8 fp8 --fake-scope dense
step d_fake8b          $PY src/ref/diag_act8.py --n 10 --model Qwen/Qwen3-8B --exp diag_act8_8b
# smoke of the new SLO logic of bench/serving/serve2a.py (per-token times, fluidity, bootstrap pass probability) before
# round 2: 2 small probes, numbers not used
step slo_smoke $PY bench/serving/serve2a.py --system full --ds musique --slo 2,0.15,0.9 --per 60 --search 0.25,2,1 --exp smoke_slo
grep -h "attention backend\|GPU KV cache size" logs/r1b/*.log | cut -c1-160 | sort | uniq -c
log "ALL DONE"

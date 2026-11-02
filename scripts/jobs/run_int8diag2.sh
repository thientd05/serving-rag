#!/usr/bin/env bash
# W4A8-INT8 garbage, round 2 (reports/quality_accept.md §3b): kernel bug (H3) or 30B-scale activation outliers (H2)?
#  - vLLM Marlin INT8 activations on small dense Qwen3 W4A16 checkpoints (0.6B, 8B) vs the same model with BF16 acts;
#  - PyTorch fake per-token INT8/FP8 activation quantization on Qwen3-8B BF16 (src/ref/diag_act8.py).
# 10 MuSiQue + 10 2Wiki questions; these thinking models only show coherent-vs-garbage text, not answer quality.
#   python3 infra/remote.py --tries 2 run int8diag2 -- bash scripts/jobs/run_int8diag2.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/int8diag2 jobs
log() { echo "[int8diag2 $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/int8diag2_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/int8diag2/$name.log
  local rc=${PIPESTATUS[0]}
  [ "$rc" -ne 0 ] && { log "STEP FAILED $name rc=$rc"; return 0; }
  touch jobs/int8diag2_$name.ok; log "STEP OK $name"
}
Q="$PY bench/quality/quality.py --system full_sep --ds musique_paper6 wikimqa_paper6 --limit 10 --exp quality_int8diag"
for m in RedHatAI/Qwen3-0.6B-quantized.w4a16 RedHatAI/Qwen3-8B-quantized.w4a16; do
  b=$(basename $m)
  step ${b}_bf16 $Q --model $m
  step ${b}_int8 $Q --model $m --marlin-input int8
done
step fake8b $PY src/ref/diag_act8.py --n 10 --model Qwen/Qwen3-8B --exp diag_act8_8b
log "ALL DONE"

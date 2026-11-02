#!/usr/bin/env bash
# Round 1.5 (682f7f0:reports/quality_accept.md §3i, pre-registered 2026-10-30): every config that passed or was inconclusive
# at 350 questions (§3h), re-measured on musique_r15 + wikimqa_r15 (bench/quality/data_r15.py, 5 000 questions), together
# with 3 full runs (noise m_full), ONE machine, ONE job. Verdicts: bench/quality/r15_table.py.
#   full x3 + 15 configs. Part B (the 8 CacheBlend configs on LMCache, R15_PARTS=AB) was removed with LMCache on
#   2026-11-02 (docs/decisions.md); its rows stay in results/quality_r15.
#   PUSH_R15=1 python3 infra/remote.py --tries 3 run r15 -- bash scripts/jobs/run_r15.sh
#   (PUSH_R15=1: code + data/quality/*_r15.jsonl, no results/, infra/remote.py)
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/r15 jobs
log() { echo "[r15 $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/r15_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/r15/$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/r15_$name.ok; log "STEP OK $name"
}
Q="$PY bench/quality/quality.py --system full_sep --ds musique_r15 wikimqa_r15 --exp quality_r15"
# part A: noise first (m_full needs all three), then the configs that passed at 350 questions, then the inconclusive
step full_b1      $Q
step full_b4s1    $Q --batch 4 --shuffle 1
step full_b8s2    $Q --batch 8 --shuffle 2
step tq4          $Q --kv-dtype turboquant_4bit_nc
step tqk8v4       $Q --kv-dtype turboquant_k8v4
step a8fp8        $Q --marlin-input fp8
step a8fp8_tq4    $Q --marlin-input fp8 --kv-dtype turboquant_4bit_nc
step kvfp8        $Q --kv-dtype fp8
step tqk3v4       $Q --kv-dtype turboquant_k3v4_nc
step tq3          $Q --kv-dtype turboquant_3bit_nc
step a8fp8_tqk8v4 $Q --marlin-input fp8 --kv-dtype turboquant_k8v4
step a8fp8_tqk3v4 $Q --marlin-input fp8 --kv-dtype turboquant_k3v4_nc
step a8fp8_tq3    $Q --marlin-input fp8 --kv-dtype turboquant_3bit_nc
step topk6        $Q --topk 6
step topk7        $Q --topk 7
step int8_pth     $Q --kv-dtype int8_per_token_head
step fp8_pth      $Q --kv-dtype fp8_per_token_head
step int4_pth     $Q --kv-dtype int4_per_token_head
log "ALL DONE"

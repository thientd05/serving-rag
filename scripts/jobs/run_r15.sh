#!/usr/bin/env bash
# Round 1.5 (reports/quality_accept.md §3i, pre-registered 2026-10-30): every config that passed or was inconclusive
# at 350 questions (§3h), re-measured on musique_r15 + wikimqa_r15 (bench/quality/data_r15.py, 5 000 questions), together
# with 3 full runs (noise m_full), ONE machine, ONE job. Verdicts: bench/quality/r15_table.py.
#   R15_PARTS=A  : full x3 + 15 configs without LMCache (default)
#   R15_PARTS=AB : + part B, the 8 CacheBlend configs (LMCache CPU store R15_LMC_GB, default 8 GB)
#   PUSH_R15=1 python3 infra/remote.py --tries 3 run r15 -- env R15_PARTS=AB bash scripts/jobs/run_r15.sh
#   (R15_PARTS must sit in the command: remote.py forwards only AUTOSTOP/AUTOSTOP_MIN/JOB_TRIES to the remote.
#    PUSH_R15=1: code + blend/ from archive/lmcache_proto + data/quality/*_r15.jsonl, no results/, infra/remote.py)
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
log "PART A DONE"
case "${R15_PARTS:-A}" in *B*) ;; *) log "ALL DONE (part B not requested)"; exit 0 ;; esac
# part B: CacheBlend, same flags as the 350-question runs (results/quality metadata: rope_gpu, check layer 1,
# LMCache CPU store 20 GB there; 8 GB here so that it fits hosts with 21-25 GB RAM: a question stores its
# 6 chunks right before it is asked, ~3.1K tokens x 96 KiB (docs/config.md:22) = ~0.3 GB, so 8 GB never evicts
# them; quality.py stops if a lookup hits 0 tokens); tags blend-r0.8-cl1-sA-rg, blend-r0.5-cl1-sA-rg, blend-r0.5-cl1-sA-mexact-rg,
# blend-r0.16-cl1-sA-rg-Ehkvd0.5cl1k, blend-r0.16-cl1-sA-rg-Eprophet0.5
B="$PY bench/quality/quality.py --system blend --rope-gpu --ds musique_r15 wikimqa_r15 --exp quality_r15"
export LMCACHE_MAX_LOCAL_CPU_SIZE=${R15_LMC_GB:-8}
step cb_r08       $B --r 0.8
step cb_r05       $B --r 0.5
step cb_r05_mex   $B --r 0.5 --mask exact
step cb_hkvd05    $B --r 0.16 --engine "hkvd:r=0.5,cl=1,dev=k"
step cb_proph05   $B --r 0.16 --engine "prophet:r=0.5"
# added 2026-10-31 (user: no config excluded beforehand): the three that failed outright at 350 questions (§3e), last
# because of that; flags as their 350-question runs (tags reuse-r0.0-cl0-sA-rg = r 0 via --system reuse,
# blend-r0.16-cl1-sA-rg, blend-r0.3-cl1-sA-rg; bench/quality/accept_table.py:25-26)
step cb_r0        $PY bench/quality/quality.py --system reuse --rope-gpu --ds musique_r15 wikimqa_r15 --exp quality_r15
step cb_r016      $B --r 0.16
step cb_r03       $B --r 0.3
log "ALL DONE"

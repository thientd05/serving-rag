#!/usr/bin/env bash
# Diagnosis step A, minimal (user 2026-10-31: "thí nghiệm tối thiểu" before fixing the full-tuning plan; memory
# pending-plan-full-diagnosis). Full BF16 only, untuned start point, SLO of 2026-10-23 with TTFT 2 s
# (reports/slo_sources.md), ONE machine, ONE job. Exploratory: --per 300 (p99 allows 3 misses), so the knees are
# coarse; not the official numbers of round 2.
#   1. mem      largest gpu_memory_utilization that starts + serves 16 top-12 prompts, and its KV pool (bench/serving/mem_probe.py)
#   2. mq6      binary search, MuSiQue top-6 (~3.2K tokens), scheduler log per probe (KV usage, preemptions, prefill share)
#   3. wq6      same, 2WikiMQA top-6 (~1.7K)
#   4. mq12     same, MuSiQue top-12 (~5.5K)
#   5. mq6a     MuSiQue top-6 with the async harness (AsyncLLM, as vllm serve): step vs async A/B, no scheduler log
# Start point (docs/decisions.md 2026-10-24): max_num_batched_tokens 2048 (vLLM's API-server default on GPUs < 70 GiB,
# engine/arg_utils.py:2878-2886), max_num_seqs 16 (bench/common.py LLM_DEFAULTS), gpu_memory_utilization 0.92, APC on.
#   python3 infra/remote.py --tries 3 run diaga -- bash scripts/jobs/run_diag_a.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/diaga jobs
log() { echo "[diaga $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/diaga_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/diaga/$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/diaga_$name.ok; log "STEP OK $name"
}
# Change 2026-10-31 ~00:55 (during the run, documented in reports/diag_a.md): mq6 failed at 0.5, 0.25 and 0.125 req/s
# on the decode deadline alone (KV usage <= 20 %, 0 preemptions); bisecting further would need probes of 300 / 0.0156 s
# = 5.3 h, so every search is capped at 3 probes (0.5 / 0.25 / 0.125 when they fail), and mq6_512 tests the hypothesis
# that the 2048-token prefill steps (p90 ~255 ms > 150 ms) cause the misses (Sarathi-Serve §4.3 token budget).
S="$PY bench/serving/serve2a.py --system full --exp diag_a --slo 2,0.15,0.9 --per 300 --search 0.5,3,0.1"
E='{"max_num_batched_tokens": 2048}'
step mem   $PY bench/serving/mem_probe.py
step mq6   $S --ds musique --engine "$E" --sched-log
step mq6_512 $S --ds musique --engine '{"max_num_batched_tokens": 512}' --sched-log
step wq6   $S --ds wikimqa --engine "$E" --sched-log
step mq12  $S --ds musique --workload extended_top12 --engine "$E" --sched-log
step mq6a  env VLLM_ENABLE_V1_MULTIPROCESSING=1 $S --ds musique --engine "$E" --harness async
log "ALL DONE"

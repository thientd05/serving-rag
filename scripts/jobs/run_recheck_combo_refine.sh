#!/usr/bin/env bash
# 2026-10-31 ~20:00, new rental of the SAME machine 139089 (instance 58530306) after 58495942 was destroyed by mistake:
#   1. recheck  the start configuration once at j = 13 (0.386 req/s), separate exp: does this rental reproduce the
#               old one (failed after 45 requests, TTFT q99 17.2 s)? Only a check, the decisions still use tune_full3.
#   2. combo    gmu 0.98 + long_prefill_token_threshold 1024 against the start configuration, tie rule (bench/serving/tune.py)
#   3. refine   continuous flags from the incumbent, tie rule
#   python3 infra/remote.py --tries 2 run combo2 -- bash scripts/jobs/run_recheck_combo_refine.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/tune
PY=/root/venv/bin/python
$PY bench/serving/serve2a.py --system full --ds ragpulse --exp tune_full3_recheck --slo 10,0.15,0.9 --per 300 --grid 13 \
  --challenge 12,13 --max-probes 1 --sched-log --engine '{"max_num_batched_tokens": 2048, "max_num_seqs": 16}' \
  --result-file results/tune_full3_recheck/start_j13.json 2>&1 | tee -a logs/tune/recheck.log
[ -f results/tune_full3/combo_final.json ] || \
  $PY bench/serving/tune.py --exp tune_full3 --combo '{"gpu_memory_utilization": 0.98, "long_prefill_token_threshold": 1024}' \
    2>&1 | tee -a logs/tune/combo.log
[ -f results/tune_full3/combo_final.json ] || exit 1
$PY bench/serving/tune.py --exp tune_full3 --refine 2>&1 | tee -a logs/tune/refine.log
exit ${PIPESTATUS[0]}

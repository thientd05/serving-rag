#!/usr/bin/env bash
# User 2026-10-31: first try the near-winners of sweep 1 together (gpu_memory_utilization 0.98 outlasted the
# incumbent 58 vs 45 requests, long_prefill_token_threshold 1024 46 vs 45; reports/tune_full.md §2), then finish the
# refinement of the continuous flags from the winner (resumes: 1792 / 3072 already measured).
#   python3 infra/remote.py --tries 2 run combo -- bash scripts/jobs/run_combo_refine.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/tune
PY=/root/venv/bin/python
[ -f results/tune_full3/combo_final.json ] || \
  $PY bench/serving/tune.py --exp tune_full3 --combo '{"gpu_memory_utilization": 0.98, "long_prefill_token_threshold": 1024}' \
    2>&1 | tee -a logs/tune/combo.log
$PY bench/serving/tune.py --exp tune_full3 --refine 2>&1 | tee -a logs/tune/refine.log
exit ${PIPESTATUS[0]}

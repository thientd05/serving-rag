#!/usr/bin/env bash
# Refinement of the continuous flags around the tuned configuration (bench/serving/tune.py --refine; user 2026-10-31), run
# after the tune job on the same machine (chain: infra/chain_next.sh ID tune refine scripts/jobs/run_refine.sh).
#   python3 infra/remote.py --tries 3 run refine -- bash scripts/jobs/run_refine.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/tune
/root/venv/bin/python bench/serving/tune.py --exp tune_full3 --refine 2>&1 | tee -a logs/tune/refine.log
exit ${PIPESTATUS[0]}

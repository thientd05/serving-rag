#!/usr/bin/env bash
# Random-token vs real-text speed A/B (bench/serving/text_ab.py), run after the tune job on the same machine (its first attempt
# inside scripts/jobs/run_tune.sh failed on an import path, 2026-10-31).
#   python3 infra/remote.py --tries 2 run textab -- bash scripts/jobs/run_textab.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/tune
/root/venv/bin/python bench/serving/text_ab.py 2>&1 | tee -a logs/tune/textab2.log
exit ${PIPESTATUS[0]}

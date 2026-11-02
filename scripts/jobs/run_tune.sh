#!/usr/bin/env bash
# Round 2, full BF16 tuning on the RAGPulse trace (user 2026-10-31: "thuê máy và tune đi"; docs/decisions.md):
#   1. textab   random-token vs real-text speed A/B (bench/serving/text_ab.py; RAGPulse text is random)
# exp tune_full3 (2026-10-31 ~16:30): English text (bench/serving/ragpulse.py TEXT); tune_full2 = random token ids (decode ~24 % fast, dropped); tune_full = biased windows
#   2. async    the start configuration with the async harness (AsyncLLM, as vllm serve): step vs async A/B
#   3. tune     coordinate descent over the round-2 flags, SLO 10 s level, grid search + challenges (bench/serving/tune.py)
# Every step resumes from its Ledger / cached search files; a failed step is logged and skipped.
#   python3 infra/remote.py --tries 3 run tune -- bash scripts/jobs/run_tune.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/tune jobs
log() { echo "[tune $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/tune_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/tune/$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/tune_$name.ok; log "STEP OK $name"
}
step textab $PY bench/serving/text_ab.py --exp text_ab2
# async before the sweeps (2026-10-31): step vs async on the start configuration is known ~1 h in, not at the end;
# bench/serving/tune.py's first search (step, same configuration) follows right after
step async  env VLLM_ENABLE_V1_MULTIPROCESSING=1 $PY bench/serving/serve2a.py --system full --ds ragpulse --exp tune_full3 \
  --slo 10,0.15,0.9 --per 300 --grid 16 --harness async --engine '{"max_num_batched_tokens": 2048, "max_num_seqs": 16}' \
  --result-file results/tune_full3/async_start.json
step tune   $PY bench/serving/tune.py --exp tune_full3
log "ALL DONE"

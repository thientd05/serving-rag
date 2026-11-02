#!/usr/bin/env bash
# Minimal Gemma 4 test (reports/cacheblend.md (phần C) §2, ~1 h L4 approved 2026-10-17): full recompute only, no CacheBlend.
# Same prompts / requests / commands as the Qwen3-30B-A3B full_sep baseline (vast 56083610), so F1 and the LLM judge
# pair per request. Qwen is not re-run: full-recompute TTFT differed by ~2% between two L4 hosts on the same 60
# requests (median ratio 1.02, p10-p90 1.01-1.03: dev 56083610 vs pcie 56133769), far below the 20% gate.
# Decision rules: model_survey.md §2.
#   python3 infra/remote.py run gemma --tries 2 -- bash scripts/jobs/run_gemma.sh
set -u
cd "$(dirname "$0")/../.."
export MODEL_ID=amd/gemma-4-26B-A4B-it-w4a16-llmcompressor TOKENIZER=amd/gemma-4-26B-A4B-it-w4a16-llmcompressor
export MODEL_DIR=/root/models/gemma4_w4a16
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
step() { echo "[gemma $(date -u +%FT%TZ)] $*"; "$@"; }
q() { step $PY bench/quality/quality.py --exp quality_gemma4 --gemma "$@"; }
# quality + single-request TTFT; stop on failure (a broken engine would fail every later step too)
q --ds musique_paper6 wikimqa_paper6 --system full_sep || exit 1
for b in 2 6 10; do  # batched TTFT, as the Qwen rows 20261015T1935..1945 (wikimqa_paper6, 60 requests)
  q --ds wikimqa_paper6 --limit 60 --system full_sep --batch $b || echo "STEP FAILED: batch $b"
done
echo "[gemma] batch finished"

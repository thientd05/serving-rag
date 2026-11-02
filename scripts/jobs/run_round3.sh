#!/usr/bin/env bash
# Round 3, first stage (no host access needed; PLAN.md, docs/decisions.md 2026-11-02): profile before optimizing.
#   1. test      tests/tqgqa/test_decode.py on the L4 against the real vLLM 0.31 kernels (correctness of the GQA stage 1)
#   2. bench     src/tqgqa/bench_decode.py: one-layer TurboQuant decode attention, vLLM vs tqgqa variants, batch sweep
#   3. profile   bench/profiling/profile_decode.py: GPU time per decode step by kernel group, full (round-0 final config) and
#                1.1 (round-2 final config, else its start config), with CUDA graphs and eager
#   python3 infra/remote.py --id <id> --tries 2 run r3 -- bash scripts/jobs/run_round3.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/r3 jobs results/round3
log() { echo "[r3 $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/r3_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/r3/$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/r3_$name.ok; log "STEP OK $name"
}
$PY -c "import pytest" 2>/dev/null || uv pip install -q -p /root/venv pytest
FULL='{"gpu_memory_utilization": 0.98, "long_prefill_token_threshold": 1536, "max_num_batched_tokens": 2048, "max_num_seqs": 16}'
# round-2 final engine flags of 1.1 (refine > combo > sweeps), else its start configuration
C11=$($PY - <<'EOF'
import json, pathlib
d = pathlib.Path("results/tune_c11")
for f in ("refine_final.json", "combo_final.json", "tune_final.json"):
    p = d / f
    if p.exists():
        print(json.dumps(json.loads(p.read_text())["cfg"]["engine"], sort_keys=True)); break
else:
    print('{"gpu_memory_utilization": 0.98, "long_prefill_token_threshold": 1536, "max_num_batched_tokens": 2048, "max_num_seqs": 16}')
EOF
)
log "1.1 engine flags: $C11"
step test    $PY -m pytest -q tests/tqgqa/test_decode.py
step bench   $PY src/tqgqa/bench_decode.py --dtype turboquant_4bit_nc
step pfull   $PY bench/profiling/profile_decode.py --tag full --engine "$FULL"
step pc11    $PY bench/profiling/profile_decode.py --tag c11 --kv-dtype turboquant_4bit_nc --marlin-input fp8 --engine "$C11"
step pc11tq  $PY bench/profiling/profile_decode.py --tag c11_tqonly --kv-dtype turboquant_4bit_nc --engine "$C11"
step pfulle  $PY bench/profiling/profile_decode.py --tag full_eager --eager --engine "$FULL"
step pc11e   $PY bench/profiling/profile_decode.py --tag c11_eager --eager --kv-dtype turboquant_4bit_nc --marlin-input fp8 --engine "$C11"
log "ALL DONE"

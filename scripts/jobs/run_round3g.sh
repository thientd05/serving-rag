#!/usr/bin/env bash
# Round 3, push to the limit on vast without ncu (user 2026-11-02 ~09:15, docs/decisions.md). Incumbent: 1.1 + TQGQA
# + max_num_seqs 32 (lo 18 / hi 19, reports/round3.md §9-10). Same job = same-machine A/B for everything below.
#   1. test     tests/tqgqa/test_decode.py on the L4 (the MSE_BITS == 4 one-load path of src/tqgqa/decode.py)
#   2. sweep    src/tqgqa/bench_decode.py --sweep: BLOCK_KV x warps x stages x splits at B 8/16/24/32
#   3. base     the incumbent re-challenged at j 18/19 (exp r3_g_base, combo {})
#   4. best     the sweep's best launch (sum of ms over B 16/24/32, max abs err <= 2e-3) challenged as env
#               TQGQA_KV/WARPS/STAGES/SPLITS, only if >= 10 % faster than the default kv16_w4_st1_s32 (timing noise
#               between two runs of one kernel was ~8 %, reports/round3.md §3)
#   5. noa8     the incumbent WITHOUT W4A8 FP8 (TQ 4-bit only) at j 18/19: user rule, a lossy technique that costs
#               quality and buys no throughput is dropped (docs/decisions.md 2026-11-02 ~09:15)
#   6. pmode    performance_mode interactivity (CUDA graphs for every batch 1..32) on the incumbent
#   python3 infra/remote.py --id <id> --tries 2 run r3g -- bash scripts/jobs/run_round3g.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/tune logs/r3 jobs results/round3
log() { echo "[r3g $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/r3g_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/tune/r3g_$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/r3g_$name.ok; log "STEP OK $name"
}
# one exp per challenge (serve2a caches searches per configuration within an exp, reports/round3.md §7)
mkexp() {  # mkexp <exp>: tune_final.json = the incumbent without "inc" (re-measured in this job)
  mkdir -p results/$1
  [ -f results/$1/tune_final.json ] || $PY -c "
import json
c = json.load(open('results/r3_tune/combo_max_num_seqs_32.json'))
json.dump({'cfg': c['cfg'], 'lo': c['lo'], 'hi': c['hi'], 'from': 'results/r3_tune/combo_max_num_seqs_32.json'},
          open('results/$1/tune_final.json', 'w'), indent=1)"
}
SYS='["--kv-dtype", "turboquant_4bit_nc", "--marlin-input", "fp8"]'
SYS_NOA8='["--kv-dtype", "turboquant_4bit_nc"]'

step test  $PY -m pytest -q tests/tqgqa/test_decode.py
step sweep $PY src/tqgqa/bench_decode.py --sweep --batches 8,16,24,32

mkexp r3_g_base
step base bash -c "$PY bench/serving/tune.py --exp r3_g_base --sys '$SYS' --combo '{}'"

BEST=$($PY - <<'EOF'
import json
d = json.load(open("results/round3/sweep_turboquant_4bit_nc.json"))
rows = [r for r in d["rows"] if r["B"] in (16, 24, 32)]
names = set.intersection(*(set(k for k, v in r["var"].items() if "ms" in v and v["max_abs_err"] <= 2e-3) for r in rows))
tot = {k: sum(r["var"][k]["ms"] for r in rows) for k in names}
best, default = min(tot, key=tot.get), "kv16_w4_st1_s32"
gain = 1 - tot[best] / tot[default]
kv, w, st, s = (int(x[2:] if x.startswith(("kv", "st")) else x[1:]) for x in best.split("_"))
print(json.dumps({"best": best, "gain": round(gain, 3),
                  "env": {"TQGQA_KV": kv, "TQGQA_WARPS": w, "TQGQA_STAGES": st, "TQGQA_SPLITS": s}}))
EOF
)
log "sweep best: $BEST"
export BEST
if $PY -c 'import json, os, sys; sys.exit(0 if json.loads(os.environ["BEST"])["gain"] >= 0.10 else 1)' 2>/dev/null; then
  ENV=$($PY -c 'import json, os; print(json.dumps({k: str(v) for k, v in json.loads(os.environ["BEST"])["env"].items()}))')
  mkexp r3_g_best
  step best bash -c "$PY bench/serving/tune.py --exp r3_g_best --sys '$SYS' --combo '{\"_env\": $ENV}'"
else
  log "best launch < 10 % faster than the default: no challenge"
fi

mkexp r3_g_noa8
step noa8 bash -c "$PY bench/serving/tune.py --exp r3_g_noa8 --sys '$SYS_NOA8' --combo '{}'"

mkexp r3_g_pmode
step pmode bash -c "$PY bench/serving/tune.py --exp r3_g_pmode --sys '$SYS' --combo '{\"performance_mode\": \"interactivity\"}'"
log "ALL DONE"

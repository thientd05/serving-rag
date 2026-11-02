#!/usr/bin/env bash
# Top-down search (docs/decisions.md, "Hướng dự án", user 2026-10-31): start from the "super" config = the strongest
# variant of every lossy category, measure quality on the 5 000-question set (musique_r15 + wikimqa_r15,
# 682f7f0:reports/quality_accept.md §3i), then replace / drop the worst offender step by step. One machine, one job.
#   G_PARTS=0 : super without CacheBlend (TQ 3-bit + top-k 6 + W4A8 FP8, plain vLLM) + full batch 1
#   G_PARTS=1 : super = the above + CacheBlend r 0.16 on cbe (smoke of 20 questions first)
#   G_PARTS=3 : TQ 3-bit alone (binary-search step #3, PLAN.md)
#   G_PARTS=n : full batch 4 shuffle 1 + batch 8 shuffle 2 (noise m_full, user 2026-11-01)
#   G_PARTS=2 / 4 : TQ K3V4 / TQ 3-bit + W4A8 FP8 (binary-search steps #2, #4); G_PARTS=24 runs both
#   G_PARTS=t / k : TQ 4-bit / TQ 3-bit + W4A8 FP8 + top-k 7 (steps #1, #5); letters, not 1/5: "1" is the CacheBlend part
#   G_PARTS=w : TQ 4-bit + W4A8 FP8 (config 1.1)
#   G_PARTS=x : TQ 4-bit + W4A8 FP8 + top-k 7 (config 1.2)
#   G_PARTS=c : configs 7-10 = #6 + CacheBlend r 0.8 / 0.5 / 0.16 / 0 on cbe (smoke 20 per r)
#   G_PARTS=z : sanity of cbe + TQ: r 1.0 + TQ and r 0.8 BF16 KV, 200 MuSiQue questions each
#   PUSH_R15=1 python3 infra/remote.py --tries 3 run g0 -- env G_PARTS=0 bash scripts/jobs/run_greedy.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/greedy jobs
log() { echo "[greedy $(date -u +%FT%TZ)] $*"; }
step() {
  local name=$1; shift
  [ -f jobs/g_$name.ok ] && { log "$name already passed"; return 0; }
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a logs/greedy/$name.log
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc (skipped)"; return 0; fi
  touch jobs/g_$name.ok; log "STEP OK $name"
}
# same results/ ledger and tags as scripts/jobs/run_r15.sh, so rows are shared with it
Q="$PY bench/quality/quality.py --system full_sep --ds musique_r15 wikimqa_r15 --exp quality_r15"
case "${G_PARTS:-0}" in *0*)
  # lossy first: this combination never ran together (W4A8 FP8 + TQ ran, top-k 6 alone ran)
  step super_nocb $Q --kv-dtype turboquant_3bit_nc --topk 6 --marlin-input fp8
  step full_b1    $Q ;;
esac
case "${G_PARTS:-0}" in *1*)
  # super: + CacheBlend r 0.16 on cbe (src/cbe/tq.py: TurboQuant paged layers; test tests/cbe/test_tq.py). CPU store 8 GB (hosts
  # with 25 GB RAM; a question stores ~0.3 GB right before it is asked, 682f7f0:reports/quality_accept.md §3i)
  S="--r 0.16 --kv-dtype turboquant_3bit_nc --topk 6 --marlin-input fp8"
  C="$PY bench/quality/quality.py --system cbe --cpu-gb 8 --exp quality_r15"
  # smoke = the first 20 questions of the same run (same ledger keys, nothing redone); broken => stop, no retry
  step super_smoke $C --ds musique_r15 --limit 20 $S
  [ -f jobs/g_super_smoke.ok ] || { log "super smoke failed: stopping (rc 3, no retry)"; exit 3; }
  step super $C --ds musique_r15 wikimqa_r15 $S ;;
esac
case "${G_PARTS:-0}" in *3*)
  # binary-search step #3 (PLAN.md, user 2026-11-01): TQ 3-bit alone; baseline full_sep-sA already on this machine
  step tq3 $Q --kv-dtype turboquant_3bit_nc ;;
esac
case "${G_PARTS:-0}" in *2*)
  # binary-search step #2 (PLAN.md, user 2026-11-01): TQ K3V4 alone (flag as scripts/jobs/run_r15.sh tqk3v4)
  step tqk3v4 $Q --kv-dtype turboquant_k3v4_nc ;;
esac
case "${G_PARTS:-0}" in *4*)
  # binary-search step #4: TQ 3-bit + W4A8 FP8 (flags as 682f7f0:scripts/jobs/run_r1b.sh tq3_a8fp8)
  step tq3_a8fp8 $Q --kv-dtype turboquant_3bit_nc --marlin-input fp8 ;;
esac
case "${G_PARTS:-0}" in *t*)
  # binary-search step #1 (user 2026-11-01: measure every config): TQ 4-bit alone (flag as scripts/jobs/run_r15.sh tq4)
  step tq4 $Q --kv-dtype turboquant_4bit_nc ;;
esac
case "${G_PARTS:-0}" in *k*)
  # binary-search step #5: TQ 3-bit + W4A8 FP8 + top-k 7 (flags as #4 + scripts/jobs/run_r15.sh topk7)
  step tq3_a8fp8_topk7 $Q --kv-dtype turboquant_3bit_nc --marlin-input fp8 --topk 7 ;;
esac
case "${G_PARTS:-0}" in *w*)
  # config 1.1 (user 2026-11-01 ~16:55): TQ 4-bit + W4A8 FP8 (flags as scripts/jobs/run_r15.sh a8fp8_tq4)
  step tq4_a8fp8 $Q --kv-dtype turboquant_4bit_nc --marlin-input fp8 ;;
esac
case "${G_PARTS:-0}" in *q*)
  # round 3 (reports/round3.md §6): config 1.1 + the GQA-grouped TurboQuant decode (TQGQA=fp16, src/tqgqa/plugin.py
  # registered by bench/common.py make_llm); tag suffix -tqgqafp16
  step tq4_a8fp8_tqgqa env TQGQA=fp16 $Q --kv-dtype turboquant_4bit_nc --marlin-input fp8 ;;
esac
case "${G_PARTS:-0}" in *x*)
  # config 1.2 (user 2026-11-01 ~17:55): TQ 4-bit + W4A8 FP8 + top-k 7 (flags as 1.1 + scripts/jobs/run_r15.sh topk7)
  step tq4_a8fp8_topk7 $Q --kv-dtype turboquant_4bit_nc --marlin-input fp8 --topk 7 ;;
esac
case "${G_PARTS:-0}" in *c*)
  # configs 7-10 (user 2026-11-01 ~18:40): #6 + CacheBlend r = 0.8 / 0.5 / 0.16 / 0 on cbe, same flags as the G_PARTS=1
  # super step (so r = 0.16 shares the g1 ledger tag cbe-r0.16-cl1-sA-cpu8-kvturboquant_3bit_nc-a8fp8-topk6 and its
  # 2 177 rows are reused once that ledger is copied to the instance). Smoke of 20 questions per r first; a broken smoke
  # skips that r (logged) and the chain goes on with the next r.
  C="$PY bench/quality/quality.py --system cbe --cpu-gb 8 --exp quality_r15"
  S6="--kv-dtype turboquant_3bit_nc --topk 6 --marlin-input fp8"
  for r in 0.8 0.5 0.16 0; do
    step cb${r}_smoke $C --ds musique_r15 --limit 20 --r $r $S6
    if [ -f jobs/g_cb${r}_smoke.ok ]; then step cb$r $C --ds musique_r15 wikimqa_r15 --r $r $S6
    else log "smoke r $r failed: skipping r $r"; fi
  done ;;
esac
case "${G_PARTS:-0}" in *z*)
  # sanity of cbe + TurboQuant (user 2026-11-01 ~21:35, after #7 = r 0.8 dropped 34 %; reports/greedy.md §2d):
  # (a) r = 1.0 recomputes every row after the check layer (src/cbe/blend.py budget) => must be ~ #6;
  # (b) r = 0.8 with BF16 KV (no TQ), other #6 flags kept => isolates TurboQuant. 200 MuSiQue questions each.
  C="$PY bench/quality/quality.py --system cbe --cpu-gb 8 --exp quality_r15"
  step cbz_r1_tq $C --ds musique_r15 --limit 200 --r 1.0 --kv-dtype turboquant_3bit_nc --topk 6 --marlin-input fp8
  step cbz_r08_bf16 $C --ds musique_r15 --limit 200 --r 0.8 --topk 6 --marlin-input fp8 ;;
esac
case "${G_PARTS:-0}" in *n*)
  # full-vs-full noise (m_full + flip noise), the two extra full runs pre-registered in 682f7f0:reports/quality_accept.md §3i
  # and scripts/jobs/run_r15.sh (same step names and ledger tags; bench/quality/r15_table.py FULLS); b1 is from g0 on machine 139089
  step full_b4s1 $Q --batch 4 --shuffle 1
  step full_b8s2 $Q --batch 8 --shuffle 2 ;;
esac
log "ALL DONE"

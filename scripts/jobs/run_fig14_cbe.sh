#!/usr/bin/env bash
# Fig. 14 (CacheBlend §7.1: MuSiQue / 2WikiMQA extended, Poisson request rates) and Fig. 15c (batch) on cbe, with full
# recompute on the SAME host for the A/B. Part a: full + E2 batch (no disk store); part b: E1a cbe without skip, E1b
# E3 top-12 Musique, E1b skip policy (priority order under the budget cap of credit_guard). Same step machinery as scripts/jobs/run_slo.sh.
#   python3 infra/remote.py --tries 1 run fig14a -- bash scripts/jobs/run_fig14_cbe.sh a   (part a: no KV store involved)
#   python3 infra/remote.py --tries 1 run fig14b -- bash scripts/jobs/run_fig14_cbe.sh b   (part b: cbe with the disk store)
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/fig14 jobs
log() { echo "[fig14 $(date -u +%FT%TZ)] $*"; }
step() {  # name, command...
  local name=$1; shift
  if [ -n "${STEPS:-}" ] && ! [[ " $STEPS " == *" $name "* ]]; then return 0; fi
  [ -f jobs/fig14_$name.ok ] && { log "$name already passed"; return 0; }
  local f=logs/fig14/$name.log
  local from; from=$(cat "$f" 2>/dev/null | wc -l)
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a "$f"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -eq 0 ]; then $PY bench/guard.py logscan "$f" --from-line "$from" || rc=3; fi
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc"; exit "$rc"; fi
  touch jobs/fig14_$name.ok
  log "STEP OK $name"
}
S="$PY bench/serving/serve2a.py"
R="--rates 0.6,0.9,1.2,1.5 --start 1000"
PART=${1:-ab}
T="$PY bench/quality/quality.py --exp ttft_cal"
if [[ $PART == *a* ]]; then
  # full recompute on this host (A/B with cbe below), then Fig. 15c: batch 2 / 6 / 10, 2WikiMQA top-6, 60 requests
  # (batch 1 = the C1 rows of the cal job; cbe here uses the CPU tier only, no disk)
  step full_mus  $S --system full --ds musique $R --tag=-cal
  step full_wiki $S --system full --ds wikimqa $R --tag=-cal
  for b in 2 6 10; do
    step e2_full_b$b $T --system full_sep --batch $b --ds wikimqa_paper6 --limit 60
    step e2_cbe_b$b  $T --system cbe --cpu-gb 20 --batch $b --ds wikimqa_paper6 --limit 60
  done
fi
if [[ $PART == *b* ]]; then
  # store CPU 47 GiB + disk 157 GiB, exclusive (a chunk is on disk only after it leaves the CPU tier, src/cbe/store.py;
  # 4 GiB of the CPU LRU tail are written ahead, on both tiers): 47 + 157 - 4 = 200 GiB of chunks, the capacity of the
  # earlier 16 + 200 GiB write-through runs (same chunk hit in simulation); this host has ~164 GiB free disk
  CBE="env CBE_CPU_GB=47 CBE_DISK_GB=157 CBE_DISK_DIR=/root/cbe_kv"
  fresh() { rm -rf /root/cbe_kv; "$@"; }   # every serving run starts from an empty store (paper: skip the first 1K)
  # E1a: cbe, no skip
  step e1a_mus   fresh $CBE CBE_MIN_LOAD=0 $S --system cbe --ds musique $R
  step e1a_wiki  fresh $CBE CBE_MIN_LOAD=0 $S --system cbe --ds wikimqa $R
  # E3: Musique extended with top-12 chunks (Fig. 15a's largest; context p50 5469 vs 2733 tokens; sim chunk hit
  # 88.9-90.4 % with this store), cbe then full on the same host (user decision 2026-10-23: throughput first)
  T12="--workload extended_top12"
  step e3_cbe12  fresh $CBE CBE_MIN_LOAD=0 $S --system cbe --ds musique $R $T12
  step e3_full12 $S --system full --ds musique $R $T12 --tag=-cal
  # E1b (if the budget lasts): the skip policy (blend only if >= 1500 tokens load, src/cbe/connector.py)
  step e1b_wiki  fresh $CBE $S --system cbe --ds wikimqa $R
  rm -rf /root/cbe_kv
fi
log "ALL DONE ($PART)"

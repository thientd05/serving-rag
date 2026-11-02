#!/usr/bin/env bash
# Maximum throughput under an SLO (user decision 2026-10-23): binary search of the Poisson rate until the TTFT / TPOT
# tail crosses the SLO (bench/serving/serve2a.py --slo; MLPerf Inference LLM Q&A limits), cbe r = 0.16 vs full on the SAME host,
# long requests first (Musique extended top-12, context p50 5469 tokens), then the top-6 sets (CacheBlend §7.1 Fig. 14)
# and Fig. 15c. Supersedes scripts/jobs/run_fig14_cbe.sh (its finished steps resume from the Ledger). Priority order under
# the budget cap of credit_guard. Each step stops the job on failure (3 = invariant, not retried), logscan I4.
#   python3 infra/remote.py --tries 1 run slo -- bash scripts/jobs/run_slo.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/slo jobs
log() { echo "[slo $(date -u +%FT%TZ)] $*"; }
step() {  # name, command...
  local name=$1; shift
  if [ -n "${STEPS:-}" ] && ! [[ " $STEPS " == *" $name "* ]]; then return 0; fi
  [ -f jobs/slo_$name.ok ] && { log "$name already passed"; return 0; }
  local f=logs/slo/$name.log
  local from; from=$(cat "$f" 2>/dev/null | wc -l)
  log "STEP $name: $* (cgroup $(cat /sys/fs/cgroup/memory.current 2>/dev/null) / $(cat /sys/fs/cgroup/memory.max 2>/dev/null) B, $(grep -h oom_kill /sys/fs/cgroup/memory.events 2>/dev/null | tr '\n' ' '))"
  "$@" 2>&1 | tee -a "$f"
  local rc=${PIPESTATUS[0]}
  log "END $name rc=$rc (cgroup peak $(cat /sys/fs/cgroup/memory.peak 2>/dev/null) B, $(grep -h oom_kill /sys/fs/cgroup/memory.events 2>/dev/null | tr '\n' ' '))"
  if [ "$rc" -eq 0 ]; then $PY bench/guard.py logscan "$f" --from-line "$from" || rc=3; fi
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc"; exit "$rc"; fi
  touch jobs/slo_$name.ok
  log "STEP OK $name"
}
S="$PY bench/serving/serve2a.py"
# SLO: MLPerf Inference datacenter LLM Q&A, Conversational: TTFT 2000 ms / TPOT 200 ms at the 99th percentile
# (github.com/mlcommons/inference_policies inference_rules.adoc §4.1.1, §3); binary search of the max Poisson rate,
# probes of 500 requests on disjoint windows after 1000 warm-up (10 probes fit the 6000 requests)
SLO="--slo 2.0,0.2 --slo-q 0.99 --per 500 --search 0.5,10,0.1 --start 1000"
T12="--workload extended_top12"
# store CPU 44 GiB + disk 157 GiB, exclusive (src/cbe/store.py; 4 GiB of the CPU LRU tail written ahead): 197 GiB of
# chunks, ~ the 200 GiB of the earlier runs. The CPU tier is pinned at its exact size (src/cbe/store.py pinned_empty:
# PyTorch's pinned allocator had rounded 36 and 47 GiB up to 64 GiB, OOM in this host's 67.7 GiB cgroup, 2026-10-23),
# so 44 GiB leaves ~22 GB of the cgroup for the process and the page cache; this host has ~164 GiB free disk.
# Disk copy kept on read (src/cbe/connector.py disk_move False): sim chunk hit top-6 84-90 %, top-12 ~81-82 %
CBE="env CBE_CPU_GB=44 CBE_DISK_GB=157 CBE_DISK_DIR=/root/cbe_kv"
fresh() { rm -rf /root/cbe_kv; "$@"; }   # every serving run starts from an empty store (paper: skip the first 1K)
T="$PY bench/quality/quality.py --exp ttft_cal"
# 1. long requests: Musique top-12 (context p50 5469 tokens), cbe r = 0.16 (no skip) then full
# -v2: after the fixes of 2026-10-23 (warm-up SamplingParams no longer shared: real TTFT; disk copy kept on read;
# 2 reader threads); the 8 rows of the first try (tag without -v2) are not comparable
step s_cbe12   fresh $CBE CBE_MIN_LOAD=0 $S --system cbe --ds musique $SLO $T12 --tag=-v2
step s_full12  $S --system full --ds musique $SLO $T12 --tag=-cal
# 2. Musique top-6 (2733 tokens), then 2WikiMQA top-6
step s_cbe6    fresh $CBE CBE_MIN_LOAD=0 $S --system cbe --ds musique $SLO
step s_full6   $S --system full --ds musique $SLO --tag=-cal
step s_cbe6w   fresh $CBE CBE_MIN_LOAD=0 $S --system cbe --ds wikimqa $SLO
step s_full6w  $S --system full --ds wikimqa $SLO --tag=-cal
# 3. Fig. 15c: batch 2 / 6 / 10, 2WikiMQA top-6, 60 requests (CPU tier only)
for b in 2 6 10; do
  step e2_full_b$b $T --system full_sep --batch $b --ds wikimqa_paper6 --limit 60
  step e2_cbe_b$b  $T --system cbe --cpu-gb 20 --batch $b --ds wikimqa_paper6 --limit 60
done
rm -rf /root/cbe_kv
log "ALL DONE"

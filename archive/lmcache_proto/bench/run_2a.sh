#!/usr/bin/env bash
# Phase 2a on the GPU (PLAN.md §2a.3, steps G2-G7), one `pcie` host.
#   python3 infra/remote.py --tries 1 run 2a -- bash bench/run_2a.sh (options BEFORE the job name)          STEPS="g3_mus g3_wiki" for a subset
# M4: stops at the first failing step and exits with its code (3 = invariant broken, bench/guard.py; infra/job.sh
# does not retry 3). Each step appends to logs/2a/<step>.log; bench/guard.py logscan (I4) must pass on the lines
# the step wrote before it counts as passed (jobs/2a_<step>.ok, skipped on reruns). Every result goes through
# infra/ckpt.py, so a rerun of a failed step only does what is missing.
set -u
cd "$(dirname "$0")/.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p logs/2a jobs results/nsys build
log() { echo "[2a $(date -u +%FT%TZ)] $*"; }

# LMCache CPU store for the serving runs (handoff_2a.md §1): 40 GB if the container keeps >= 12 GiB besides it,
# else 24 GB if >= 7 GiB stays free besides it, else stop. Measured 2026-10-18 on 56432932: a quality.py process
# with a 20 GB store had RSS 24.0 GB = shmem 20.0 GiB (store) + anon 2.3 GiB + file 0.5 GiB, plus a 0.7 GB
# inductor compile worker, so ~3.5 GiB besides the store. The vast listing can be wrong (CLAUDE.md): read the cgroup.
lim=$(cat /sys/fs/cgroup/memory.max 2>/dev/null)
case "$lim" in ''|max) lim=$(awk '/MemTotal/{print $2*1024}' /proc/meminfo);; esac
gib=$(( lim / 1073741824 ))
if [ $(( gib - 12 )) -ge 40 ]; then STORE=40; elif [ $(( gib - 7 )) -ge 24 ]; then STORE=24; else
  log "GUARD RAM: container limit ${gib} GiB < 31 GiB, no room for a 24 GB store + 7 GiB"; exit 3; fi
log "container RAM ${gib} GiB -> LMCache CPU store ${STORE} GB for serving runs"

step() {  # name, command...
  local name=$1; shift
  if [ -n "${STEPS:-}" ] && ! [[ " $STEPS " == *" $name "* ]]; then return 0; fi
  [ -f jobs/2a_$name.ok ] && { log "$name already passed"; return 0; }
  local f=logs/2a/$name.log
  local from; from=$(cat "$f" 2>/dev/null | wc -l)
  log "STEP $name: $* (cgroup: $(cat /sys/fs/cgroup/memory.current 2>/dev/null) B, $(grep -h oom_kill /sys/fs/cgroup/memory.events 2>/dev/null))"
  "$@" 2>&1 | tee -a "$f"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -eq 0 ]; then $PY bench/guard.py logscan "$f" --from-line "$from" || rc=3; fi
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc"; exit "$rc"; fi
  touch jobs/2a_$name.ok
  log "STEP OK $name"
}
Q="$PY bench/quality.py --exp quality2a"
S="$PY bench/serve2a.py"
B="--system blend --b2a"
HOST=${CONTAINER_ID:-$(grep -sE '^CONTAINER_ID=' /etc/environment | cut -d= -f2)}
prof() {  # name, command... (nsys CUDA + NVTX only; ncu and GPU metrics are blocked on vast, CLAUDE.md)
  local name=$1; shift
  local out=results/nsys/${name}_${HOST:-local}
  nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite true -o build/${name} "$@" || return $?
  cp build/${name}.nsys-rep $out.nsys-rep
  case $name in *blend*) $PY bench/nsys_win.py build/${name}.nsys-rep ${name} | tee $out.windows.txt;;  # no window in full
    *) nsys stats -q --force-export=true --report cuda_gpu_kern_sum --format csv -o $out build/${name}.nsys-rep >/dev/null || true;; esac
}

# G2: smoke of every fixed path on the 30B (small, exp smoke2a)
step g2_basic   $Q $B --ds musique_paper6 --limit 8 --exp smoke2a
step g2_partial $Q $B --store-only odd --ds musique_paper6 --limit 8 --exp smoke2a
step g2_batch   $Q $B --batch 6 --ds wikimqa_paper6 --limit 12 --exp smoke2a
# eviction + pins under queueing: 2 GB store (~40 chunks), 100 requests at 2 req/s
step g2_evict   env LMCACHE_MAX_LOCAL_CPU_SIZE=2 $S --system blend --ds musique --rates 2.0 --warm 30 --per 100 \
                --tag=-smokeevict --exp smoke2a
# G3: quality regression r = 0.16 vs phase 1 (blend-r0.16-cl1-sA-rg, full_sep-sA), Fig. 12 SAMSum / MultiNews,
#     partial hits (head + every other chunk stored, A5)
step g3_mus       $Q $B --ds musique_paper6
step g3_wiki      $Q $B --ds wikimqa_paper6
step g3_multinews $Q $B --ds multinews
step g3_samsum    $Q $B --ds samsum
step g3_partial   $Q $B --store-only odd --ds musique_paper6 wikimqa_paper6
# G4: serving smoke per system (I1-I5), 100 timed requests at 0.9 req/s each
export LMCACHE_MAX_LOCAL_CPU_SIZE=$STORE
step g4_full   $S --system full --ds musique --rates 0.9 --per 100 --tag=-smoke --exp smoke2a
step g4_prefix $S --system prefix --ds musique --rates 0.9 --per 100 --warm 50 --tag=-smoke --exp smoke2a
step g4_blend  $S --system blend --ds musique --rates 0.9 --per 100 --warm 100 --tag=-smoke --exp smoke2a
# G5: one-request TTFT by r + same-host full_sep; parts off for before/after; Fig. 15c. Own ledger (ttft2a): timing
# must come from a host without thermal throttling (56432932 throttled to 300-600 MHz, reports/status.md 2026-10-18)
T="$PY bench/quality.py --exp ttft2a"
step g5_full   $T --system full_sep --ds wikimqa_paper6 --limit 60
for r in 0.16 0.3 0.5 0.8; do step g5_r$r $T $B --r $r --ds wikimqa_paper6 --limit 60; done
step g5_nob1   env BLEND_2A_OFF=b1 $T $B --ds wikimqa_paper6 --limit 60 --exp ttft2a_nob1
for b in 2 6 10; do
  step g5_full_b$b $T --system full_sep --batch $b --ds wikimqa_paper6 --limit 60
  step g5_blend_b$b $T $B --batch $b --ds wikimqa_paper6 --limit 60
done
step g5_nob6_b6 env BLEND_2A_OFF=b6 $T $B --batch 6 --ds wikimqa_paper6 --limit 60 --exp ttft2a_nob6
# G6: nsys, one request at a time and under load
step g6_blend  prof g6_blend_r0.16 $Q $B --ds musique_paper6 --limit 6 --exp p3_nsys2a
step g6_full   prof g6_full_sep $Q --system full_sep --ds musique_paper6 --limit 6 --exp p3_nsys2a
step g6_load   prof g6_blend_load $S --system blend --ds musique --rates 1.2 --warm 60 --per 60 --tag=-nsys \
               --exp p3_nsys2a
# G7: Fig. 14 MuSiQue: full / prefix / blend at 0.6 / 0.9 / 1.2 req/s; 1.5 for blend only if its capacity > 1.0
step g7_full   $S --system full --ds musique --rates 0.6,0.9,1.2
step g7_prefix $S --system prefix --ds musique --rates 0.6,0.9,1.2
step g7_blend  $S --system blend --ds musique --rates 0.6,0.9,1.2
if $PY bench/analyze2a.py capacity_gt musique blend 1.0; then
  step g7_blend15 $S --system blend --ds musique --rates 0.6,0.9,1.2,1.5
fi
# nsys: host synchronizations left in the blend windows (B13s check), after the timed runs (CPU-heavy export)
step g6_sync bash -c "$PY bench/nsys_sync.py results/nsys/g6_blend_r0.16_${HOST}.nsys-rep g6sync > results/nsys/g6_sync_${HOST}.txt; \
  $PY bench/nsys_sync.py results/nsys/g6_blend_load_${HOST}.nsys-rep g6loadsync >> results/nsys/g6_sync_${HOST}.txt; cat results/nsys/g6_sync_${HOST}.txt"
# Fig. 14 2WikiMQA (handoff_2a.md §1: only when credit >= its estimate + $0.75; launched with STEPS)
step g7w_full   $S --system full --ds wikimqa --rates 0.6,0.9,1.2 --start 1000
step g7w_prefix $S --system prefix --ds wikimqa --rates 0.6,0.9,1.2 --start 1000
step g7w_blend  $S --system blend --ds wikimqa --rates 0.6,0.9,1.2 --start 1000
if [[ " ${STEPS:-} " == *" g7w_blend "* ]] && $PY bench/analyze2a.py capacity_gt wikimqa blend 1.0; then
  step g7w_blend15 $S --system blend --ds wikimqa --rates 0.6,0.9,1.2,1.5 --start 1000
fi
# G8 (added 2026-10-18 after the Fig. 14 nsys, reports/p2a.md): Python stacks of the host syncs left in the blend and
# store windows; the store path without LMCache's per-layer sync (blend/fix2a.py part st, opt-in BLEND_2A_ST=1):
# smoke, nsys under load, Fig. 14 blend again (tag -st) on both datasets
step g8_syncdbg  env BLEND_SYNC_DEBUG=1 BLEND_2A_ST=1 $Q $B --ds musique_paper6 --limit 3 --exp smoke2a_sync
step g8_st_smoke env BLEND_2A_ST=1 $S --system blend --ds musique --rates 0.9 --per 100 --warm 100 --tag=-smoke --exp smoke2a
step g8_st_nsys  prof g8_blend_load_st env BLEND_2A_ST=1 $S --system blend --ds musique --rates 1.2 --warm 60 --per 60 \
                 --tag=-nsys --exp p3_nsys2a
step g8_st_sync  bash -c "$PY bench/nsys_sync.py results/nsys/g8_blend_load_st_${HOST}.nsys-rep g8loadsync \
  > results/nsys/g8_sync_${HOST}.txt; $PY bench/nsys_ranges.py build/g8loadsync.sqlite >> results/nsys/g8_sync_${HOST}.txt; \
  $PY bench/nsys_ranges.py build/g6loadsync.sqlite > results/nsys/g6_ranges_${HOST}.txt; cat results/nsys/g8_sync_${HOST}.txt"
step g8_blend_st  env BLEND_2A_ST=1 $S --system blend --ds musique --rates 0.6,0.9,1.2,1.5
step g8w_blend_st env BLEND_2A_ST=1 $S --system blend --ds wikimqa --rates 0.6,0.9,1.2,1.5 --start 1000
log "batch finished"

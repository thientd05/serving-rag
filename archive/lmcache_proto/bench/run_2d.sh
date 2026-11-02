#!/usr/bin/env bash
# Fig. 14 with a CPU + disk KV store, as the paper's RAM + NVMe (CacheBlend §7.1; estimate and reasons in
# reports/p2a.md §10). Same host as the 2a full/prefix runs (vast machine 151023). Same step machinery as
# bench/run_2a.sh: stops at the first failing step (3 = invariant, not retried), logscan I4, jobs/2d_<step>.ok.
#   python3 infra/remote.py --tries 1 run 2d -- bash bench/run_2d.sh
set -u
cd "$(dirname "$0")/.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH BLEND_2A_ST=1
mkdir -p logs/2d jobs
log() { echo "[2d $(date -u +%FT%TZ)] $*"; }
step() {  # name, command...
  local name=$1; shift
  if [ -n "${STEPS:-}" ] && ! [[ " $STEPS " == *" $name "* ]]; then return 0; fi
  [ -f jobs/2d_$name.ok ] && { log "$name already passed"; return 0; }
  local f=logs/2d/$name.log
  local from; from=$(cat "$f" 2>/dev/null | wc -l)
  log "STEP $name: $* (cgroup: $(cat /sys/fs/cgroup/memory.current 2>/dev/null) B, $(grep -h oom_kill /sys/fs/cgroup/memory.events 2>/dev/null), disk free $(df -BG --output=avail /root | tail -1))"
  "$@" 2>&1 | tee -a "$f"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -eq 0 ]; then $PY bench/guard.py logscan "$f" --from-line "$from" || rc=3; fi
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc"; exit "$rc"; fi
  touch jobs/2d_$name.ok
  log "STEP OK $name"
}
S="$PY bench/serve2a.py"
fresh() { rm -rf /root/kv_disk; "$@"; }  # every serving run starts from an empty store (paper: skip the first 1K)
# the disk tier must really be read in the smoke run, else the numbers below would be CPU-only
disk_used() { $PY -c "
import sys; sys.path.insert(0, 'bench')
from analyze import rows
n = sum((r.get('b2a') or {}).get('disk_objs', 0) for r in rows('smoke2a') if '-smokedisk3' in r['_key'])
print(f'[2d] layer objects read from disk in the smoke run: {n}'); sys.exit(0 if n > 0 else 3)"; }

# D0: device read bandwidth in LMCache's file pattern; below 1.5 GB/s the run is not worth it (p2a.md §10: 2 GB/s case)
step d0_disk   $PY bench/disk_bench.py --dir /root/kv_disk_bench --gib 16 --min-gbs 1.5
# D1: smoke, small CPU tier (12 GB; 8 GB filled with pins during the stall of the first try) so that hits come from disk; 100 requests at 0.9 req/s after 100 warm-up
step d1_smoke  fresh env BLEND_DISK_GB=20 LMCACHE_MAX_LOCAL_CPU_SIZE=12 $S --system blend --ds musique --rates 0.9 \
               --per 100 --warm 100 --tag=-smokedisk3 --exp smoke2a
step d1_check  disk_used
# D2/D3: Fig. 14 blend, CPU 16 GB + disk 200 GiB (sim: chunk hit 91.4 % MuSiQue, 95.4 % 2Wiki), same requests as G8
export LMCACHE_MAX_LOCAL_CPU_SIZE=16 BLEND_DISK_GB=200
step d2_mus    fresh $S --system blend --ds musique --rates 0.6,0.9,1.2,1.5
step d3_wiki   fresh $S --system blend --ds wikimqa --rates 0.6,0.9,1.2,1.5 --start 1000
rm -rf /root/kv_disk
# D4: full on the SAME request indices as blend on MuSiQue (2a full used 0..2999, p2a.md §5) and at 1.5 req/s
step d4_full_mus $S --system full --ds musique --rates 0.6,0.9,1.2,1.5 --start 1000 --tag=-s1000
step d5_full_wiki15 $S --system full --ds wikimqa --rates 1.5 --start 4000 --tag=-r15
log "ALL DONE"

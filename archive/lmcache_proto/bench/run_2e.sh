#!/usr/bin/env bash
# 2e: disk reads overlapped with the blend (blend/fix2a.py part lazy, CacheBlend §5 loading controller for the
# storage tier), same host (vast machine 151023), store (CPU 16 GB + disk 200 GiB), requests and seeds as 2d, so the
# only change vs results/serve2a blend-r0.16-cpu16-disk200-st-* is lazy (tag -lz). Machinery as bench/run_2d.sh.
#   python3 infra/remote.py --tries 1 run 2e -- bash bench/run_2e.sh
set -u
cd "$(dirname "$0")/.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH BLEND_2A_ST=1
mkdir -p logs/2e jobs
log() { echo "[2e $(date -u +%FT%TZ)] $*"; }
step() {  # name, command...
  local name=$1; shift
  if [ -n "${STEPS:-}" ] && ! [[ " $STEPS " == *" $name "* ]]; then return 0; fi
  [ -f jobs/2e_$name.ok ] && { log "$name already passed"; return 0; }
  local f=logs/2e/$name.log
  local from; from=$(cat "$f" 2>/dev/null | wc -l)
  log "STEP $name: $* (cgroup: $(cat /sys/fs/cgroup/memory.current 2>/dev/null) B, $(grep -h oom_kill /sys/fs/cgroup/memory.events 2>/dev/null), disk free $(df -BG --output=avail /root | tail -1))"
  "$@" 2>&1 | tee -a "$f"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -eq 0 ]; then $PY bench/guard.py logscan "$f" --from-line "$from" || rc=3; fi
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc"; exit "$rc"; fi
  touch jobs/2e_$name.ok
  log "STEP OK $name"
}
S="$PY bench/serve2a.py"
fresh() { rm -rf /root/kv_disk; "$@"; }
# smoke gate: the reads must be both used and hidden, else stop before the long runs (2d smoke #3, sync reads:
# disk_s p50 0.018 s on 100 requests; lazy must block the host clearly less)
lazy_ok() { $PY -c "
import sys, statistics as s; sys.path.insert(0, 'bench')
from analyze import rows
d = [r['b2a'] for r in rows('smoke2a') if '-disk20-lz-st-smokedisk-' in r['_key'] and (r.get('b2a') or {}).get('disk_objs')]
w = s.median(x['disk_s'] for x in d) if d else 1.0
print(f'[2e] smoke: {len(d)} requests read disk, host blocked p50 {w * 1e3:.1f} ms (2d sync smoke: 18 ms)')
sys.exit(0 if d and w < 0.009 else 3)"; }

step e0_disk  $PY bench/disk_bench.py --dir /root/kv_disk_bench --gib 16 --min-gbs 1.5
step e1_smoke fresh env BLEND_DISK_GB=20 LMCACHE_MAX_LOCAL_CPU_SIZE=12 $S --system blend --ds musique --rates 0.9 \
              --per 100 --warm 100 --tag=-smokedisk --exp smoke2a
step e1_check lazy_ok
export LMCACHE_MAX_LOCAL_CPU_SIZE=16 BLEND_DISK_GB=200
step e2_mus   fresh $S --system blend --ds musique --rates 0.6,0.9,1.2,1.5
# e3 (2Wiki) left out: credit $1.45 with credit_guard at $0.75 leaves ~1.8 h, MuSiQue alone needs ~1.7 h (2026-10-19)
rm -rf /root/kv_disk
log "ALL DONE"

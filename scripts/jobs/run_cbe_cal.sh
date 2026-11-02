#!/usr/bin/env bash
# The one calibration run of the cbe engine (reports/cbe_mapping.md §4 = PLAN.md 2b.0): first run of src/cbe/ in a real
# vLLM 0.31, then the measurements that the LMCache-prototype numbers cannot be carried over without. Same step
# machinery as bench/run_2a.sh: stops at the first failing step (3 = invariant, not retried), logscan I4,
# jobs/cal_<step>.ok; A/B steps interleaved (cbe, prototype, cbe, prototype) on one host.
#   python3 infra/remote.py --tries 1 run cal -- bash scripts/jobs/run_cbe_cal.sh
set -u
cd "$(dirname "$0")/../.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH BLEND_2A_ST=1
mkdir -p logs/cal jobs
log() { echo "[cal $(date -u +%FT%TZ)] $*"; }
step() {  # name, command...
  local name=$1; shift
  if [ -n "${STEPS:-}" ] && ! [[ " $STEPS " == *" $name "* ]]; then return 0; fi
  [ -f jobs/cal_$name.ok ] && { log "$name already passed"; return 0; }
  local f=logs/cal/$name.log
  local from; from=$(cat "$f" 2>/dev/null | wc -l)
  log "STEP $name: $*"
  "$@" 2>&1 | tee -a "$f"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -eq 0 ]; then $PY bench/guard.py logscan "$f" --from-line "$from" || rc=3; fi
  if [ "$rc" -ne 0 ]; then log "STEP FAILED $name rc=$rc"; exit "$rc"; fi
  touch jobs/cal_$name.ok
  log "STEP OK $name"
}
HOST=${CONTAINER_ID:-$(grep -sE '^CONTAINER_ID=' /etc/environment | cut -d= -f2)}
prof() {  # name, command... (nsys CUDA + NVTX; the window is the NVTX range start_load_kv, same as the prototype)
  local name=$1; shift
  local out=results/nsys/${name}_${HOST:-local}
  nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite true -o build/${name} "$@" || return $?
  cp build/${name}.nsys-rep $out.nsys-rep
  $PY bench/profiling/nsys_win.py build/${name}.nsys-rep ${name} | tee $out.windows.txt
}
# vLLM's ops must be the ones used (src/cbe/vops.py): every blended request of the smoke has fast and fast_write
fast_used() { $PY -c "
import sys
from bench.analysis.analyze import rows
rs = [r['b2a'] for r in rows('smoke_cbe') if r.get('b2a') and not r['b2a'].get('skipped')]
bad = [r for r in rs if not (r.get('fast') and r.get('fast_write'))]
print(f'[cal] blended {len(rs)}, without vLLM ops {len(bad)}'); sys.exit(0 if rs and not bad else 3)"; }
Q="$PY bench/quality/quality.py"
S="$PY bench/serving/serve2a.py"
C="--system cbe --cpu-gb 20"
B="--system blend --b2a --cpu-gb 20"

# C0: first run of cbe in vLLM: all-hit, partial hit (A5), batch (B6), then serving with a small CPU tier + disk
step c0_basic   $Q $C --ds musique_paper6 --limit 8 --exp smoke_cbe
step c0_partial $Q $C --store-only odd --ds musique_paper6 --limit 8 --exp smoke_cbe
step c0_batch   $Q $C --batch 6 --ds wikimqa_paper6 --limit 12 --exp smoke_cbe
step c0_fast    fast_used
step c0_serve   env CBE_CPU_GB=12 CBE_DISK_GB=20 CBE_DISK_DIR=/root/cbe_kv_smoke $S --system cbe --ds musique \
                --rates 0.9 --per 100 --warm 100 --tag=-smoke --exp smoke_cbe
rm -rf /root/cbe_kv_smoke
# C1: one-request TTFT, A/B interleaved on this host with the prototype (2a path) and full_sep (ttft2a setting)
T="$PY bench/quality/quality.py --exp ttft_cal"
step c1_full    $T --system full_sep --ds wikimqa_paper6 --limit 60
for r in 0.16 0.8; do
  step c1_cbe_r$r   $T $C --r $r --ds wikimqa_paper6 --limit 60
  step c1_proto_r$r $T $B --r $r --ds wikimqa_paper6 --limit 60
done
# C3: nsys of the blend window of cbe (input of 2b.2)
step c3_nsys    prof cal_cbe_blend_r0.16 $Q $C --ds musique_paper6 --limit 6 --exp p3_nsys_cbe
# C4: Fig. 14 point MuSiQue 0.6 req/s, requests 1000..1999 after 1000 warm (the same requests as the prototype's 2d
# run at 0.6), CPU 16 + disk 150 GiB (this host's disk; sim: chunk hit 83.6 % vs the prototype's 84.0 % with 200 GiB,
# reports/cbe_mapping.md §5), no skip (the prototype's policy, for the bound of §2d)
# the prototype's 2d run read 5.6 GB/s from its disk (p2a.md §10b); on a much slower disk C4 would not compare
if $PY bench/profiling/disk_bench.py --dir /root/cbe_kv_bench --gib 4 --min-gbs 1.5 >> logs/cal/c4_disk.log 2>&1; then
  step c4_mus06 env CBE_CPU_GB=16 CBE_DISK_GB=150 CBE_MIN_LOAD=0 $S --system cbe --ds musique --rates 0.6
else
  log "C4 SKIPPED: disk read below 1.5 GB/s (logs/cal/c4_disk.log)"
fi
rm -rf /root/cbe_kv /root/cbe_kv_bench
# C2 (last: cheapest to lose): quality on cbe vs quality2a (MuSiQue, the set with the largest loss)
step c2_mus     $Q $C --ds musique_paper6 --exp quality_cbe
log "ALL DONE"

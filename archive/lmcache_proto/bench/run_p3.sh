#!/usr/bin/env bash
# P3: nsys timelines of the blend path (pcie profile). CUDA + NVTX only: ncu and GPU metrics are blocked on vast
# (CLAUDE.md). LMCache's own NVTX ranges need the `nvtx` package (lmcache/utils.py:21).
#   python3 infra/remote.py run p3 -- bash bench/run_p3.sh
set -u
cd "$(dirname "$0")/.."
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
mkdir -p results/nsys
HOST=${CONTAINER_ID:-$(grep -sE '^CONTAINER_ID=' /etc/environment | cut -d= -f2)}
prof() {  # name, quality.py args...  (file names carry the vast instance id: profiles from two hosts are compared)
  local name=${1}_${HOST:-local}; shift
  [ -f results/nsys/$name.nsys-rep ] && { echo "[p3] $name exists"; return; }
  echo "[p3 $(date -u +%FT%TZ)] $name"
  nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite true -o build/$name \
    $PY bench/quality.py --exp p3_nsys_${HOST:-local} --limit 6 "$@" || { echo "STEP FAILED: $name"; return; }
  nsys stats -q --report cuda_gpu_kern_sum,nvtx_sum --format csv -o build/$name build/$name.nsys-rep >/dev/null \
    && mv build/${name}_*.csv results/nsys/ && cp build/$name.nsys-rep results/nsys/
}
# minimal first (user preference 2026-10-16): the two profiles that split the blend overhead; more only if needed
prof blend_r0.16_musique_paper6 --system blend --r 0.16 --ds musique_paper6
prof full_sep_musique_paper6 --system full_sep --ds musique_paper6
# after the B12 fix (blend/patch.py item 9): what is left of the blend path
prof blend_r0.16_rg_musique_paper6 --system blend --r 0.16 --rope-gpu --ds musique_paper6
echo "[p3] batch finished"

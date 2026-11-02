#!/usr/bin/env bash
# `pcie` host after run_pcie_min.sh. Our choices (2026-10-16, user asleep, minimal):
#  1. P3 nsys on this host (bench/run_p3.sh), incl. the B12-fixed blend path.
#  2. Fig. 14 for blend with the B12 fix (--rope-gpu): on the dev host it cut blend TTFT 1.10 -> 0.32 s
#     (results/quality, tag -rg); run_pcie_min.sh measured LMCache's stock path only.
#  3. One higher rate for blend-rg only, 1.2 req/s: full already saturates at 0.9 req/s here (TTFT p50 2.9 s,
#     p90 11.2 s, results/serve), so full above 0.9 only measures an unbounded queue (an earlier draft had 1.5 for both).
#  Order = value per GPU-hour.
#   python3 infra/remote.py --id 56133769 run pcie2 -- bash bench/run_pcie2.sh
set -u
cd "$(dirname "$0")/.."
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
export LMCACHE_MAX_LOCAL_CPU_SIZE=8  # same as run_pcie_min.sh
step() { echo "[pcie2 $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
step bash bench/run_p3.sh
s() { step $PY bench/serve_sim.py --ds musique --n 2000 --skip 1000 "$@"; }
s --system blend --rope-gpu --rate 0.9
s --system blend --rope-gpu --rate 0.6
s --system blend --rope-gpu --rate 1.2
# LMCache CPU store capacity: 8 GB (above) holds ~170 chunks of 512 tokens x 96 KiB; 46% of chunk reuses in the
# timed window are <= 300 requests apart (data/workload/musique). Container cgroup limit is 54 GiB (memory.max),
# not the 25 GB the vast listing showed, so one point with a 24 GB store measures how much capacity limits blend.
LMCACHE_MAX_LOCAL_CPU_SIZE=24 s --system blend --rope-gpu --rate 0.9
# Not in this minimal batch (user 2026-10-16 08:00: minimal first, extend only if inconclusive): blend-rg at 0.3,
# stock blend at 0.3 (run_pcie_min.sh's attempt died on A12).
echo "[pcie2] batch finished"

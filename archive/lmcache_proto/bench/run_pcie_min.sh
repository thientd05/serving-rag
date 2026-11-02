#!/usr/bin/env bash
# `pcie` host (PCIe >= 20 GB/s), minimal (user preference 2026-10-16). Every number here depends on PCIe.
#  P2.3: LMCache CPU vs disk tier, blend r=0.16 + full_sep, 60 wikimqa_paper6 requests (Fig. 17 analogue; LMCache
#        has no GPU tier, lmcache/v1/config.py:91-113).
#  Fig. 14 (scaled down, OUR CHOICE; paper: 6000 requests x several rates): Musique extended only, first 1000
#        requests replayed as warm-up (paper skips the first 1K), 1000 timed Poisson requests per rate,
#        rates 0.3/0.6/0.9 req/s (blend serves a ~3K-token request in ~1.1 s and full in ~0.5 s on L4,
#        results/quality), systems full / prefix / blend r=0.16.
#   python3 infra/remote.py run pcie -- bash bench/run_pcie_min.sh
set -u
cd "$(dirname "$0")/.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
export LMCACHE_MAX_LOCAL_CPU_SIZE=8  # Utah pcie host lists 25 GB RAM (results/2026-10-15_vast_search.txt); default 20 would risk OOM
step() { echo "[pcie $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
step $PY bench/quality.py --exp quality_pcie --ds wikimqa_paper6 --limit 60 --system full_sep
for st in cpu disk; do
  step $PY bench/quality.py --exp quality_pcie --ds wikimqa_paper6 --limit 60 --system blend --r 0.16 --store $st
done
for rate in 0.3 0.6 0.9; do
  for s in full prefix blend; do
    step $PY bench/serve_sim.py --system $s --ds musique --rate $rate --n 2000 --skip 1000
  done
done
echo "[pcie] batch finished"

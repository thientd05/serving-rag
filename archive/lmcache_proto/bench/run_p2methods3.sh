#!/usr/bin/env bash
# dev host, phase-2 round 3 (2026-10-17): attention reshaping. PSR (arXiv 2603.20218 §5) = chunks behind a shared
# prefix (P) + APE scaling of the reused context's attention (S, arXiv 2502.05431 §4.4, Eq. 5) + CacheBlend recompute
# (R). APE needs the query and answer tokens through its own attention, so the engine generates the answer itself.
# (T, S) are tuned on the first 50 musique_paper6 requests (APE tunes on a small validation set; grid is our choice),
# then the chosen config and APE without recompute (R = 0) run on all 350 requests (report held-out = the rest).
#   python3 infra/remote.py --id <id> run p2methods3 -- bash bench/run_p2methods3.sh
set -u
cd "$(dirname "$0")/.."
bash infra/setup_remote.sh || exit 1
PY=/root/venv/bin/python
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/root/venv/bin:$PATH
step() { echo "[p2methods3 $(date -u +%FT%TZ)] $*"; "$@" || echo "STEP FAILED: $*"; }
# round-2 steps that failed on 2026-10-17 (engine ran on chunk-store prompts; OOM on a partial-hit query), fixed
B2="--system blend --rope-gpu --ds musique_paper6 wikimqa_paper6 --chunk-ctx prefix"
step $PY bench/quality.py $B2 --engine "prophet:r=0.2;hkvd:r=0.16,cl=1,dev=k"
step $PY bench/quality.py --ds musique_paper6 --limit 5 --system blend --rope-gpu --engine "full:gen=1" --exp quality_smoke
$PY bench/check_gen_smoke.py || { echo "[p2methods3] GEN SMOKE FAILED: engine generation != vLLM greedy, stop"; exit 1; }
B="--system blend --rope-gpu --chunk-ctx prefix"
SPECS="hkvd:r=0.16,cl=1,dev=k,gen=1"
for T in 1.0 0.9 0.8 0.7 0.6; do for S in 1.0 0.9 0.8; do
  [ "$T" = 1.0 ] && [ "$S" = 1.0 ] && continue
  SPECS="$SPECS;hkvd:r=0.16,cl=1,dev=k,T=$T,S=$S"
done; done
step $PY bench/quality.py --ds musique_paper6 --limit 50 $B --engine "$SPECS"
BEST=$($PY bench/ape_select.py | tee -a logs/p2methods3_select.log | tail -1)
echo "[p2methods3] chosen: $BEST"
APE0=$(echo "$BEST" | sed 's/r=0.16/r=0.0/')
step $PY bench/quality.py --ds musique_paper6 wikimqa_paper6 $B --engine "$BEST;$APE0"
echo "[p2methods3] batch finished"

#!/usr/bin/env bash
# dev host, after the interrupted `next` job: fill (B12 fix variant + minimal baselines + Fig. 15c), then Mistral control.
cd "$(dirname "$0")/.."
bash bench/run_fill.sh
bash bench/run_mistral.sh
echo "[night2] batch finished"

#!/usr/bin/env bash
# minimal nsys (P3) then the Mistral control
cd "$(dirname "$0")/.."
bash bench/run_p3.sh
bash bench/run_mistral.sh
bash bench/run_fill.sh
echo "[next] batch finished"

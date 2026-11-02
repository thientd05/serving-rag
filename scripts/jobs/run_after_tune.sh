#!/usr/bin/env bash
# Runs ON the GPU host, independent of the laptop (user 2026-10-31): waits for job 'tune' to finish, then, only if it
# ended with rc=0, runs the refinement (scripts/jobs/run_refine.sh). The laptop only pulls + destroys afterwards
# (infra/finish_and_destroy.sh ID refine); if the laptop is off, the instance autostop (infra/job.sh) stops it.
#   python3 infra/remote.py --tries 1 run refine -- bash scripts/jobs/run_after_tune.sh
set -u
cd "$(dirname "$0")/../.."
until [ -f jobs/tune.done ]; do sleep 60; done
echo "[after_tune $(date -u +%FT%TZ)] tune: $(cat jobs/tune.done)"
grep -q "rc=0" jobs/tune.done || { echo "[after_tune] tune failed: no refinement"; exit 1; }
exec bash scripts/jobs/run_refine.sh

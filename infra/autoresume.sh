#!/usr/bin/env bash
# Called from the vast onstart command (infra/rent.py ONSTART) on container start:
# relaunch every job that has a jobs/NAME.cmd but no jobs/NAME.done. Each job resumes from its
# results (infra/ckpt.py), so nothing finished is recomputed.
cd "$(dirname "$0")/.." || exit 0
mkdir -p logs
for c in jobs/*.cmd; do
  [ -e "$c" ] || continue
  n=$(basename "$c" .cmd)
  [ -f "jobs/$n.done" ] && continue
  echo "[autoresume $(date -u +%FT%TZ)] relaunch $n" >> "logs/$n.log"
  setsid nohup infra/job.sh "$n" >> "logs/$n.log" 2>&1 < /dev/null &
done

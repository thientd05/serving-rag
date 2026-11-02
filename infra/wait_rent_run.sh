#!/usr/bin/env bash
# Poll every 2 min until one of the given vast machines can be rented (first in the list wins), then launch job NAME
# on it with infra/remote.py and start infra/finish_and_destroy.sh for it. Gives up after MAX_MIN minutes.
#   setsid nohup bash infra/wait_rent_run.sh NAME MAX_MIN "151023 94602" -- bash 682f7f0:scripts/jobs/run_r1a.sh \
#       >> logs/wait_NAME.log 2>&1 < /dev/null &
NAME=$1; MAX_MIN=$2; MACHINES=$3; shift 3; [ "${1:-}" = "--" ] && shift
cd "$(dirname "$0")/.."
log() { echo "[wait $(date '+%F %T')] $*"; }
T0=$(date +%s)
while :; do
  out=$(timeout 1500 python3 infra/rent.py up dev --machine $MACHINES 2>&1)
  iid=$(echo "$out" | grep -oE "instance [0-9]+ created" | grep -oE "[0-9]+")
  if [ -n "$iid" ] && echo "$out" | grep -q "^ready:"; then
    log "rented instance $iid: $(echo "$out" | head -1)"
    break
  fi
  if [ -n "$iid" ]; then log "instance $iid created but not ready: $out"; vastai destroy instance "$iid" -y; fi
  if [ $(( ($(date +%s) - T0) / 60 )) -ge "$MAX_MIN" ]; then log "GIVE UP after $MAX_MIN min: $out"; exit 1; fi
  sleep 120
done
for t in 1 2 3; do
  timeout 600 python3 infra/remote.py --id "$iid" --tries 1 run "$NAME" -- "$@" && break
  log "launch try $t failed"; sleep 30
done
log "job $NAME launched on $iid"
exec bash infra/finish_and_destroy.sh "$iid" "$NAME"

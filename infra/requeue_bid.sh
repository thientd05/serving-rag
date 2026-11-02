#!/usr/bin/env bash
# Keep an interruptible (bid) instance queued for restart while its job is unfinished (2026-10-23: 57388389 on 151023
# was preempted twice; a stopped bid instance stays stopped until `vastai start` is issued again).
# Exits when the instance is gone or logs/finish.log says the job finished on it.
#   setsid nohup bash infra/requeue_bid.sh 57388389 screen >> logs/requeue.log 2>&1 < /dev/null &
ID=$1; NAME=$2
cd "$(dirname "$0")/.."
log() { echo "[requeue $(date '+%F %T')] $*"; }
log "start: $ID job $NAME"
while :; do
  grep -q "$NAME done on $ID" logs/finish.log 2>/dev/null && { log "job finished: exit"; exit 0; }
  st=$(timeout 60 vastai show instances --raw 2>/dev/null | python3 -c "
import json,sys
try: l=json.load(sys.stdin)
except Exception: print('api-error'); sys.exit()
i=[x for x in l if x['id']==$ID]
print(f\"{i[0]['actual_status']}/{i[0]['intended_status']}\" if i else 'GONE')")
  case "$st" in
    GONE) log "instance gone: exit"; exit 0;;
    */stopped) log "status $st: $(timeout 60 vastai start instance $ID 2>&1 | tail -1)";;
  esac
  sleep 60
done

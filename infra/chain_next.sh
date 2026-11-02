#!/usr/bin/env bash
# On instance ID: when job FIRST ends with rc=0, launch job NEXT (`bash SCRIPT`), then finish_and_destroy NEXT.
# FIRST failing (rc != 0) stops the chain (repair window; credit_guard and the instance autostop remain).
#   setsid nohup bash infra/chain_next.sh ID FIRST NEXT SCRIPT >> logs/finish.log 2>&1 &
ID=$1; FIRST=$2; NEXT=$3; SCRIPT=$4
cd "$(dirname "$0")/.."
log() { echo "[chain $(date '+%F %T')] $*"; }
until st=$(timeout 120 python3 infra/remote.py --id $ID status 2>/dev/null | grep "^== $FIRST: done"); do sleep 60; done
log "$st"
case "$st" in *"rc=0 "*) ;; *) log "$FIRST failed: chain stops"; exit 1;; esac
timeout 600 python3 infra/remote.py --id $ID pull >/dev/null 2>&1
timeout 900 python3 infra/remote.py --id $ID --tries 1 run $NEXT -- bash $SCRIPT && log "$NEXT launched" \
  || { log "$NEXT launch failed"; exit 1; }
exec bash infra/finish_and_destroy.sh $ID $NEXT --rc0

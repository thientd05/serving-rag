#!/usr/bin/env bash
# Last-resort destroy that needs no interactive session (added 2026-11-01 for job g3): once job NAME on instance ID is done,
# wait GRACE minutes for infra/finish_and_destroy.sh; if the instance still exists (e.g. finish refused because a file
# was missing, or hung), pull once with a time limit and destroy it anyway. Exits as soon as the instance is gone.
#   setsid nohup bash infra/fallback_destroy.sh 58530306 g3 20 >> logs/fallback_g3.log 2>&1 < /dev/null &
ID=$1; NAME=$2; GRACE=${3:-20}
cd "$(dirname "$0")/.."
log() { echo "[fallback $(date '+%F %T')] $*"; }
alive() { python3 -c "import sys; sys.path.insert(0,'infra'); import rent; sys.exit(0 if any(x['id']==$ID for x in rent.vast('show','instances')) else 1)" 2>/dev/null; }
until timeout 120 python3 infra/remote.py --id $ID status 2>/dev/null | grep -q "^== $NAME: done"; do
  alive || { log "$ID gone before $NAME done; nothing to do"; exit 0; }
  sleep 120
done
log "$NAME done; grace $GRACE min"; sleep $((GRACE * 60))
alive || { log "$ID already destroyed"; exit 0; }
log "$ID still exists after grace: pull (<= 15 min) then destroy"
timeout 900 python3 infra/remote.py --id $ID pull
vastai destroy instance $ID -y

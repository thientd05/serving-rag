#!/usr/bin/env bash
# Wait until job NAME on instance ID is done, pull results/ + logs/ (3 tries), check nothing remote is missing
# locally, then destroy the instance. Detached use:
#   setsid nohup bash infra/finish_and_destroy.sh 56133769 pcie2 >> logs/finish.log 2>&1 &
ID=$1; NAME=$2
cd "$(dirname "$0")/.."
log() { echo "[finish $(date '+%F %T')] $*"; }
until timeout 120 python3 infra/remote.py --id $ID status 2>/dev/null | grep -q "^== $NAME: done"; do sleep 120; done
log "$NAME done on $ID"
# --rc0: a job that ended with rc != 0 (e.g. 3 = invariant broken) keeps its instance for the repair window
# (handoff_2a.md §1: <= 30 min); the instance's own autostop and infra/credit_guard.py remain the safety net
if [ "${3:-}" = --rc0 ]; then
  st=$(timeout 120 python3 infra/remote.py --id $ID status 2>/dev/null | grep "^== $NAME: done")
  case "$st" in *"rc=0 "*) ;; *) log "NOT destroying: $st (repair window)"; exit 1;; esac
fi
for t in 1 2 3; do python3 infra/remote.py --id $ID pull >/dev/null 2>&1 && break; sleep 30; done
ssh_cmd=$(python3 -c "import sys; sys.path.insert(0,'infra'); import rent; print(rent.ssh_cmd($ID))")
missing=$($ssh_cmd "cd /root/serving-rag; find results -type f" 2>/dev/null | grep '^results/' | while read p; do [ -f "$p" ] || echo "$p"; done)
if [ -n "$missing" ]; then log "MISSING after pull, NOT destroying: $missing"; exit 1; fi
log "all remote results present locally; destroying $ID"
vastai destroy instance $ID -y
python3 infra/rent.py status

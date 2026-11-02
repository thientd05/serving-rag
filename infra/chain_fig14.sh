#!/usr/bin/env bash
# On instance ID: after job cal ends rc=0 -> job fig14a (full + Fig. 15c); after fig14a ends rc=0 AND the flag file
# jobs/fig14b.ready exists on the laptop (new store code tested) -> job fig14b (cbe Fig. 14) -> finish_and_destroy.
# Any rc != 0 stops the chain (repair window; credit_guard and the instance's autostop remain the safety net).
ID=$1
cd "$(dirname "$0")/.."
log() { echo "[chain $(date '+%F %T')] $*"; }
wait_ok() {  # job name
  local st
  until st=$(timeout 120 python3 infra/remote.py --id $ID status 2>/dev/null | grep "^== $1: done"); do sleep 60; done
  log "$st"
  case "$st" in *"rc=0 "*) return 0;; *) log "$1 failed: chain stops"; return 1;; esac
}
launch() { timeout 600 python3 infra/remote.py --id $ID pull >/dev/null 2>&1
  timeout 900 python3 infra/remote.py --id $ID --tries 1 run $1 -- bash scripts/jobs/run_fig14_cbe.sh $2 && log "$1 launched" \
    || { log "$1 launch failed"; exit 1; }; }
wait_ok cal || exit 1
launch fig14a a
wait_ok fig14a || exit 1
until [ -f jobs/fig14b.ready ]; do sleep 60; done
launch fig14b b
exec bash infra/finish_and_destroy.sh $ID fig14b --rc0

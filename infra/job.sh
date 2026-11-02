#!/usr/bin/env bash
# Remote job supervisor, launched detached by `infra/remote.py run` (survives the SSH session /
# the laptop going away) and relaunched by /root/autoresume.sh when the container restarts.
#
#   infra/job.sh NAME     runs jobs/NAME.cmd (one bash line) from the repo root;
#                         jobs/NAME.env (optional) sets JOB_TRIES / AUTOSTOP / AUTOSTOP_MIN
#
# The command must be resumable (results via infra/ckpt.py), so re-running it after a crash only
# does the remaining work. Retries up to JOB_TRIES times (never after exit code 3 = invariant broken), then writes jobs/NAME.done ("rc=<code>").
# When no job has been running for AUTOSTOP_MIN minutes, runs `vastai <AUTOSTOP> instance
# $CONTAINER_ID` with the per-instance key, so an idle machine does not keep billing while the
# laptop is off.
#   AUTOSTOP=stop (default: GPU billing ends, disk + results kept, storage still billed)
#           destroy (only if the laptop pulled after this job finished, i.e. jobs/.pulled is
#                    newer than jobs/NAME.done; otherwise falls back to stop)
#           none
set -u
cd "$(dirname "$0")/.."
NAME=$1
J=jobs/$NAME
log() { echo "[job $NAME $(date -u +%FT%TZ)] $*"; }

exec 9>"$J.lock"
flock -w 5 9 || { log "already running, exiting"; exit 0; }
[ -f "$J.done" ] && { log "already finished ($(cat "$J.done"))"; exit 0; }

# vast exposes CONTAINER_ID/CONTAINER_API_KEY to onstart, not always to SSH sessions;
# rent.py's onstart copies them into /etc/environment.
# Only those two: sourcing the whole file would also reset PATH.
while IFS='=' read -r k v; do
  [ -z "${!k:-}" ] && export "$k=$v"
done < <(grep -sE '^CONTAINER_(ID|API_KEY)=' /etc/environment)
set -a; [ -f "$J.env" ] && . "$J.env"; set +a
TRIES=${JOB_TRIES:-3}
AUTOSTOP=${AUTOSTOP:-stop}
AUTOSTOP_MIN=${AUTOSTOP_MIN:-20}

rc=1
for try in $(seq 1 "$TRIES"); do
  log "start try $try/$TRIES: $(cat "$J.cmd")"
  bash -c "$(cat "$J.cmd")"
  rc=$?
  log "exit rc=$rc"
  [ "$rc" -eq 0 ] && break
  # rc 3 = an invariant broke (bench/guard.py, PLAN.md §2a.2): retrying would only repeat it
  [ "$rc" -eq 3 ] && { log "GUARD exit (rc=3): not retrying"; break; }
  sleep 10
done
echo "rc=$rc tries=$try utc=$(date -u +%FT%TZ)" > "$J.done.tmp" && mv "$J.done.tmp" "$J.done"
flock -u 9

[ "$AUTOSTOP" = none ] && exit 0
deadline=$(( $(date +%s) + AUTOSTOP_MIN * 60 ))
while :; do
  # another job still running (or started since) -> it owns the autostop decision
  for l in jobs/*.lock; do
    flock -n "$l" true || { log "another job active, skip autostop"; exit 0; }
  done
  [ "$(date +%s)" -ge "$deadline" ] && break
  sleep 30
done
if [ "$AUTOSTOP" = destroy ] && ! [ jobs/.pulled -nt "$J.done" ]; then
  log "results not pulled yet, stop instead of destroy"; AUTOSTOP=stop
fi
if [ -z "${CONTAINER_ID:-}" ]; then log "CONTAINER_ID unknown, cannot autostop"; exit 0; fi
log "autostop: vastai $AUTOSTOP instance $CONTAINER_ID"
args=("$AUTOSTOP" instance "$CONTAINER_ID")
[ "$AUTOSTOP" = destroy ] && args+=(-y)
[ -n "${CONTAINER_API_KEY:-}" ] && args+=(--api-key "$CONTAINER_API_KEY")
vastai "${args[@]}"

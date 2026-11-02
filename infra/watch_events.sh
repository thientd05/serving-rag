#!/usr/bin/env bash
# Emit each new important line of a remote job log once (for Claude's Monitor tool / a terminal).
#   bash infra/watch_events.sh NAME [interval_s]     WATCH_ID=<instance id> when several instances exist
# Prints errors, step boundaries and completion; also "INSTANCE <status>" when the instance is not running.
NAME=$1; EVERY=${2:-120}
cd "$(dirname "$0")/.."
SEEN=$(mktemp)
FIRST=${WATCH_REPLAY:-0}  # 0: lines already in the log at start are recorded silently (re-arm without repeats)
PAT='GUARD|STEP OK|^\[serve2a\]|STEP FAILED|Traceback|Error|error:|Killed|OOM|out of memory|batch finished|^\[[a-z0-9]+ 20[0-9-]+T|^\[setup .*(packages|done)|^results/env|exit rc=|autostop|already finished'
while true; do
  st=$(python3 infra/rent.py status 2>/dev/null | grep -E "^${WATCH_ID:-[0-9]+} " | head -1)
  case "$st" in *running*) ;; "") ;; *) echo "INSTANCE $st";; esac
  ssh_cmd=$(python3 -c "import sys; sys.path.insert(0,'infra'); import rent, json; import os; i=[x for x in rent.vast('show','instances') if not os.environ.get('WATCH_ID') or str(x['id'])==os.environ['WATCH_ID']]; print(rent.ssh_cmd(i[0]['id']) if i else '')" 2>/dev/null)
  if [ -n "$ssh_cmd" ]; then
    $ssh_cmd -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new "tail -n 400 /root/serving-rag/logs/$NAME.log 2>/dev/null; cat /root/serving-rag/jobs/$NAME.done 2>/dev/null | sed 's/^/JOBDONE /'" 2>/dev/null \
      | grep -E "$PAT|JOBDONE" | while IFS= read -r line; do
          h=$(printf '%s' "$line" | md5sum | cut -c1-16)
          grep -q "$h" "$SEEN" || { echo "$h" >> "$SEEN"; [ "$FIRST" = 1 ] && echo "$line" | cut -c1-300; }
        done
  fi
  FIRST=1
  sleep "$EVERY"
done

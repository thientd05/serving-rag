#!/usr/bin/env bash
# Monitor events of jobs gx + gcb on 58622084: prints each new matching status line once; exits when gcb is done or the
# instance is gone.
cd /home/thienta/code/serving-rag
SEEN=/tmp/claude-1000/-home-thienta-code-serving-rag/b74ae23f-b668-4a80-962d-431caa222359/scratchpad/mon_t11.seen
touch "$SEEN"; fails=0
while true; do
  out=$(timeout 150 python3 infra/remote.py --id 58622084 status 2>&1)
  if [ -z "$out" ]; then fails=$((fails+1)); [ $fails -ge 5 ] && { echo "status empty 5x in a row (proxy/instance?)"; fails=0; }
  else fails=0; fi
  echo "$out" | grep -E "^== (t11):|STEP OK|STEP FAILED|ALL DONE|Traceback|smoke|not running|Error|exit rc=" \
    | grep -vE "amdsmi|vllm\._C|vllm\._rocm_C" | while IFS= read -r l; do
      grep -qxF -- "$l" "$SEEN" || { echo "$l" >> "$SEEN"; echo "$l"; }
    done
  # status shows only a log tail; .ok/.done markers catch steps that scrolled out
  timeout 60 ssh -i ~/.ssh/vast -o IdentitiesOnly=yes -o ConnectTimeout=20 -p 21848 root@ssh8.vast.ai \
    'cd /root/serving-rag/jobs && ls t11_*.ok t11.done 2>/dev/null' 2>/dev/null | sed 's/^/marker /' \
    | while IFS= read -r l; do grep -qxF -- "$l" "$SEEN" || { echo "$l" >> "$SEEN"; echo "$l"; }; done
  echo "$out" | grep -q "^== t11: done" && { echo "t11 done — monitor exits"; exit 0; }
  python3 -c "import sys; sys.path.insert(0,'infra'); import rent; sys.exit(0 if any(x['id']==58622084 for x in rent.vast('show','instances')) else 1)" 2>/dev/null \
    || { echo "instance 58622084 gone"; exit 0; }
  sleep 120
done

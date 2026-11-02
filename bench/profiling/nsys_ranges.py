"""Total time per NVTX range name in an nsys sqlite export (bench/profiling/nsys_sync.py writes build/<tag>.sqlite):
  python bench/profiling/nsys_ranges.py build/g6loadsync.sqlite
Used to split TTFT of the blend system into load (start_load_kv), store (save_kv_layer / wait_for_save) and the rest."""
import collections
import sqlite3
import sys

c = sqlite3.connect(sys.argv[1])
names = dict(c.execute("select id, value from StringIds"))
tot, cnt = collections.Counter(), collections.Counter()
for s, e, t, tid in c.execute("select start, end, text, textId from NVTX_EVENTS where end is not null"):
    n = t if t is not None else names.get(tid, "")
    tot[n] += e - s
    cnt[n] += 1
for n, v in tot.most_common(25):
    print(f"{v / 1e6:10.1f} ms  {cnt[n]:7d} x  {n[:90]}")

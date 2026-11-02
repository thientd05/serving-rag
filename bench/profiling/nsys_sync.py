"""Count host-side CUDA API calls (synchronizations, memcpys, launches) inside the blend windows of an nsys report
(NVTX range start_load_kv > 20 ms), with the calling Python-visible kernel names around each synchronization.

  python bench/profiling/nsys_sync.py <report.nsys-rep> <tag>      (on a host with a matching nsys; writes build/<tag>.sqlite)
B13s check (PLAN.md §2a.1): blend/fix2a.py builds every index on the host, so the synchronizations left in a window
come from other code (vLLM ops, LMCache store); this lists which kernel ran right before each one.
"""
import collections
import sqlite3
import subprocess
import sys

rep, tag = sys.argv[1], sys.argv[2]
db = f"build/{tag}.sqlite"
subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite", "true", "-o", db, rep],
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
c = sqlite3.connect(db)
names = dict(c.execute("select id, value from StringIds"))
wins = []
for s, e, t, tid in c.execute("select start, end, text, textId from NVTX_EVENTS"):
    txt = t if t is not None else names.get(tid, "")
    if txt and "start_load_kv" in txt and e is not None and e - s > 20e6:
        wins.append((s, e))
wins.sort()
api = c.execute("select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME").fetchall()
kern = sorted(c.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL").fetchall())
starts = [k[0] for k in kern]
import bisect
print(f"{tag}: {len(wins)} windows {[round((e - s) / 1e6) for s, e in wins]} ms")
for s0, e0 in wins:
    cnt, tm, before = collections.Counter(), collections.Counter(), collections.Counter()
    for s, e, n in api:
        if s0 <= s < e0:
            nm = names[n]
            cnt[nm] += 1
            tm[nm] += e - s
            if "Synchronize" in nm:
                i = bisect.bisect_left(starts, s) - 1
                if i >= 0:
                    before[names.get(kern[i][2], str(kern[i][2]))[:60]] += 1
    keep = {k: (cnt[k], round(tm[k] / 1e6, 1)) for k in cnt if any(x in k for x in ("Sync", "Memcpy", "Launch"))}
    print(f" window {round((e0 - s0) / 1e6)} ms: {keep}")
    print(f"   last kernel before each sync: {dict(before.most_common(6))}")

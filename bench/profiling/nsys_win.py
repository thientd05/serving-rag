"""Break down GPU/CPU time inside the blend windows (start_load_kv > 20 ms) of an nsys report.

  python bench/profiling/nsys_win.py <report.nsys-rep> <tag>     (on a host with nsys; writes build/<tag>_*.csv)

Windows without any GPU op are dropped: the last requests of a profiled run end up with no GPU trace (the process
leaves with os._exit before nsys flushes them; seen 2026-10-16, 2 of 6 windows in both 56083610 profiles)."""
import csv, glob, subprocess, sys, collections
rep = sys.argv[1]; tag = sys.argv[2]
for r in ("nvtx_pushpop_trace", "cuda_gpu_trace", "cuda_api_trace"):
    subprocess.run(["nsys", "stats", "-q", "--report", r, "--format", "csv", "-o", f"build/{tag}", rep],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
nv = list(csv.DictReader(open(f"build/{tag}_nvtx_pushpop_trace.csv")))
wins = sorted((int(r["Start (ns)"]), int(r["End (ns)"])) for r in nv
              if "start_load_kv" in r["Name"] and int(r["Duration (ns)"]) > 20e6)
def inwin(s, e):
    for a, b in wins:
        if s < b and e > a:
            return max(0, min(e, b) - max(s, a))
    return 0
gpu = list(csv.DictReader(open(f"build/{tag}_cuda_gpu_trace.csv")))
starts = sorted(int(r["Start (ns)"]) for r in gpu)
import bisect
n_all = len(wins)
wins = [(a, b) for a, b in wins if bisect.bisect_left(starts, b) > bisect.bisect_left(starts, a)]
print(f"{tag}: dropped {n_all - len(wins)} of {n_all} windows with no GPU op (truncated trace)")
print(" window ms:", [round((b - a) / 1e6) for a, b in wins])
tot = sum(b - a for a, b in wins)
kern = collections.Counter(); busy_iv = []; mem = collections.Counter(); membytes = collections.Counter()
for r in gpu:
    s = int(r["Start (ns)"]); d = int(r["Duration (ns)"]); o = inwin(s, s + d)
    if not o: continue
    name = r["Name"]
    busy_iv.append((max(s, 0), s + d))
    if name.startswith("[CUDA memcpy") or name.startswith("[CUDA memset"):
        mem[name] += o
        try: membytes[name] += float(r.get("Bytes (MB)") or 0)
        except ValueError: pass
    else:
        kern[name[:80]] += o
busy_iv.sort(); busy = 0; cur = None
for s, e in busy_iv:
    if cur is None or s > cur[1]:
        if cur: busy += cur[1] - cur[0]
        cur = [s, e]
    else:
        cur[1] = max(cur[1], e)
if cur: busy += cur[1] - cur[0]
api = list(csv.DictReader(open(f"build/{tag}_cuda_api_trace.csv")))
apis = collections.Counter()
for r in api:
    s = int(r["Start (ns)"]); d = int(r["Duration (ns)"]); o = inwin(s, s + d)
    if o: apis[r["Name"]] += o
n = len(wins)
print(f"{tag}: {n} blend windows, mean {tot/n/1e6:.0f} ms; GPU busy {busy/tot*100:.0f}% of window time")
print(" memcpy/memset per window:", {k: f"{v/n/1e6:.1f} ms, {membytes[k]/n:.0f} MB" for k, v in mem.items()})
print(" top kernels (ms/window):")
for k, v in kern.most_common(12): print(f"   {v/n/1e6:7.1f}  {k}")
print(" top CUDA API (ms/window, CPU side):")
for k, v in apis.most_common(8): print(f"   {v/n/1e6:7.1f}  {k}")

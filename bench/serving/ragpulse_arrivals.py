"""Inter-arrival statistics of the RAGPulse trace timestamps (is the trace Poisson?). Usage: python bench/serving/ragpulse_arrivals.py data/raw/ragpulse/0_trace.jsonl
The benchmark itself does not use these timestamps: serve2a draws Poisson arrivals at the probed rate (bench/serving/ragpulse.py:26)."""
import json, sys, numpy as np
t = np.array([float(json.loads(l)["timestamp"]) for l in open(sys.argv[1])])
print("n", len(t), "sorted", bool(np.all(np.diff(t) >= 0)), "span_s", t.max()-t.min(), "span_days", (t.max()-t.min())/86400)
t = np.sort(t); g = np.diff(t)
print("mean gap", g.mean(), "median", np.median(g), "CV (Poisson=1)", g.std()/g.mean(), "frac gap==0", (g==0).mean())
# exponential check: P(gap < mean) should be 1-e^-1 = 0.632
print("P(gap<mean)", (g<g.mean()).mean(), "(exp: 0.632)")
for w in (60, 600, 3600):
    c = np.bincount(((t-t.min())//w).astype(int))
    print(f"window {w}s: index of dispersion var/mean = {c.var()/c.mean():.2f} (Poisson=1)")
h = ((t % 86400)//3600).astype(int); print("by hour-of-day (UTC?)", np.bincount(h, minlength=24).tolist())

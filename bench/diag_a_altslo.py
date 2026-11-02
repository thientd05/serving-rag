"""Re-score results/diag_a decode criterion under alternative SLO definitions (offline, no GPU).
Etalon@t_first = current serve2a definition; TPOT-mean = MLPerf-style per-request mean > 150 ms;
Etalon@D_p = Etalon §4.1 anchored at the prefill deadline (arrival + TTFT SLO); new = serve2a rule of
2026-10-31; viol(new) = requests failing TTFT or the new decode rule. Probes were cut early,
so counts are over completed requests only. Usage: python3 bench/diag_a_altslo.py results/diag_a/*.jsonl"""
import json, sys, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from serve2a import fluidity  # noqa: E402  rule of 2026-10-31 (2 s slack, 150 -> 200 ms ramp)
D = 0.15
def flu(tok_t, t0):
    # Etalon §4.1 deadlines with carried slack and reset on miss; token 0 due at t0
    anchor, ta, ok = 0, t0, 0
    if tok_t[0] > t0 + 1e-9: ta = tok_t[0]
    for i in range(1, len(tok_t)):
        if tok_t[i] <= ta + (i - anchor) * D + 1e-9: ok += 1
        else: anchor, ta = i, tok_t[i]
    return ok / (len(tok_t) - 1)
for f in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f)]
    meta = rows[0]["_meta"]["argv"]
    if "bench/serve2a.py" not in meta: continue
    slo = float(meta[meta.index("--slo")+1].split(",")[0])
    eng = meta[meta.index("--engine")+1]; ds = meta[meta.index("--ds")+1]
    wl = "top12" if "--workload" in meta else "top6"
    by = collections.defaultdict(list)
    for r in rows[1:]:
        if "tok_t" in r and len(r["tok_t"]) >= 2: by[r["rate"]].append(r)
    print(f"== {ds} {wl} {eng} TTFT{slo:g}s")
    for rate, rs in sorted(by.items()):
        cur = sum(r["fluidity"] < 0.9 for r in rs)
        tpot = sum(r["tpot_s"] > D for r in rs)
        dp2 = sum(flu(r["tok_t"], r["arrive_s"] + slo) < 0.9 for r in rs)
        ttft = sum(r["ttft_s"] > slo for r in rs)
        new = sum(fluidity(r["tok_t"], D, r["arrive_s"]) < 0.9 for r in rs)
        vnew = sum(r["ttft_s"] > slo or fluidity(r["tok_t"], D, r["arrive_s"]) < 0.9 for r in rs)
        maxgap = max(max(b - a for a, b in zip(r["tok_t"], r["tok_t"][1:])) for r in rs)
        print(f"  rate {rate:5}: n={len(rs):3}  decode-miss: Etalon@t_first={cur:3}  TPOT-mean>150ms={tpot:3}  Etalon@D_p={dp2:3}  new={new:3}  | TTFT miss={ttft:3}  max gap={maxgap:.2f}s  viol(new)={vnew:3}")

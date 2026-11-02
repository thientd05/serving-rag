"""Round-2 screening by dominance (2026-10-23): from results/decode_curve (one machine, one job), per configuration
the decode step time at each batch (median over reps of the step p50, with p10/p90), the batch prefill time at
batch 1 (single-request TTFT at 5.5K context) and the KV pool. Configuration A is dominated by B (A may be dropped)
only if, beyond measurement spread, B is at least as good on every measured axis:
  - decode: for every batch both ran, B's p90 step <= A's p10 step (B faster even in its worst steps),
  - prefill: B's batch-1 prefill <= A's (p90 of B <= p10 of A over reps),
  - pool: B's KV pool >= A's,
and B ran at least every batch A ran. Overlapping or crossing curves keep both (user: no wrongful elimination).
Also prints B150 = largest measured batch whose median decode step is <= 150 ms (the SLO's per-token deadline).
  python3 bench/decode_dominance.py
"""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import rows  # noqa: E402

DEADLINE = 0.15


def load():
    cfg = {}
    for r in rows("decode_curve"):
        if r.get("skipped"):
            cfg.setdefault(r["tag"], {"pool": r.get("pool_tokens"), "b": {}})
            continue
        c = cfg.setdefault(r["tag"], {"pool": r.get("pool_tokens"), "b": {}})
        c["pool"] = r.get("pool_tokens") or c["pool"]
        c["b"].setdefault(r["batch"], []).append(r)
    out = {}
    for tag, c in cfg.items():
        curve = {}
        for b, rs in sorted(c["b"].items()):
            ok = [x for x in rs if x.get("step_p50") is not None]
            if ok:
                curve[b] = {"p50": statistics.median(x["step_p50"] for x in ok), "p10": min(x["step_p10"] for x in ok),
                            "p90": max(x["step_p90"] for x in ok), "prefill": [x.get("prefill_all_s") for x in ok]}
        pre = [p for p in curve.get(1, {}).get("prefill", []) if p is not None]
        out[tag] = {"pool": c["pool"], "curve": curve, "prefill_lo": min(pre, default=None),
                    "prefill_hi": max(pre, default=None)}
    return out


def dominates(B, A):
    if not A["curve"] or not B["curve"] or not set(A["curve"]) <= set(B["curve"]):
        return False
    if any(B["curve"][b]["p90"] > A["curve"][b]["p10"] for b in A["curve"]):
        return False
    if None in (A["prefill_lo"], B["prefill_hi"]) or B["prefill_hi"] > A["prefill_lo"]:
        return False
    return (B["pool"] or 0) >= (A["pool"] or 0)


def main():
    cfg = load()
    print("# python3 bench/decode_dominance.py")
    for tag, c in sorted(cfg.items()):
        b150 = max((b for b, v in c["curve"].items() if v["p50"] <= DEADLINE), default=None)
        pts = "  ".join(f"b{b}:{1000*v['p50']:.0f}ms[{1000*v['p10']:.0f}-{1000*v['p90']:.0f}]" for b, v in c["curve"].items())
        pre = f"{c['prefill_lo']:.3f}-{c['prefill_hi']:.3f}s" if c["prefill_lo"] is not None else "n/a"
        print(f"{tag:34s} pool {c['pool']}  prefill(b1) {pre}  B150 {b150}\n    {pts}")
    print("\n# dominance (A dropped only if B is at least as good on every axis beyond spread)")
    any_dom = False
    for a in sorted(cfg):
        by = [b for b in sorted(cfg) if b != a and dominates(cfg[b], cfg[a])]
        if by:
            any_dom = True
            print(f"{a:34s} dominated by {', '.join(by)}")
    if not any_dom:
        print("no configuration is dominated")


if __name__ == "__main__":
    main()
